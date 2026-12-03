/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kind_reduction.cuh"

#include <cuda/std/type_traits>

namespace cudf::reduction::detail {

namespace {

/**
 * @brief Call reduce with the bitwise leaf and return a scalar of type matching the input column.
 */
struct bitwise_dispatcher {
  template <typename ElementType>
    requires algebra::supported<aggregation::BITWISE_AGG, ElementType, ElementType>
  std::unique_ptr<scalar> operator()(column_view const& col,
                                     bitwise_op bit_op,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr) const
  {
    if (!cudf::is_dictionary(col.type())) {
      using Leaf = algebra::algebra_for_t<aggregation::BITWISE_AGG, ElementType, ElementType>;
      return simple::detail::simple_reduction(col, std::nullopt, Leaf{bit_op}, stream, mr);
    }
    // TODO: This is not a bitwise reduction: a dictionary column gets the maximum of its
    // values, whichever the operation. It is what this function has always returned
    // (through the min/max path for dictionaries), kept until it is fixed in its own change.
    return std::move(cudf::reduction::detail::minmax(col, stream, mr).second);
  }

  template <typename ElementType>
  std::unique_ptr<scalar> operator()(column_view const&,
                                     bitwise_op,
                                     cuda::stream_ref,
                                     cudf::memory_resources) const
  {
    CUDF_FAIL("Reduction operator not supported for this type");
  }
};

}  // namespace

/// Every column: the reduction does not look at the requested output type, and its result
/// has the type of the elements.
template <>
struct reduce_special_case<aggregation::BITWISE_AGG> {
  static std::unique_ptr<scalar> reduce(column_view const& col,
                                        data_type,
                                        std::optional<std::reference_wrapper<scalar const>>,
                                        reduce_aggregation const& agg,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources const& mr)
  {
    if (col.size() == col.null_count()) { return nullptr; }
    auto const dtype =
      cudf::is_dictionary(col.type()) ? dictionary_column_view(col).keys().type() : col.type();
    auto const bit_op = static_cast<cudf::detail::bitwise_aggregation const&>(agg).bit_op;
    return cudf::type_dispatcher(dtype, bitwise_dispatcher{}, col, bit_op, stream, mr);
  }
};

template std::unique_ptr<scalar> reduce_kind<aggregation::BITWISE_AGG>(
  column_view const&,
  data_type,
  std::optional<std::reference_wrapper<scalar const>>,
  reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);

}  // namespace cudf::reduction::detail

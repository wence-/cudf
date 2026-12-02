/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "simple.cuh"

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

std::unique_ptr<scalar> bitwise_reduction(bitwise_op bit_op,
                                          column_view const& col,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  auto const dtype =
    cudf::is_dictionary(col.type()) ? dictionary_column_view(col).keys().type() : col.type();

  return cudf::type_dispatcher(dtype, bitwise_dispatcher{}, col, bit_op, stream, mr);
}

}  // namespace cudf::reduction::detail

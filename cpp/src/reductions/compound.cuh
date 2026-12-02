/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/dictionary/detail/iterator.cuh>
#include <cudf/reduction/detail/reduction.cuh>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/iterator>
#include <cuda/std/type_traits>

#include <stdexcept>
#include <type_traits>

namespace cudf {
namespace reduction {
namespace compound {
namespace detail {
/**
 * @brief Multi-step reduction for operations such as mean, variance, and standard deviation.
 *
 * @tparam Aggregation The aggregation of `cudf::detail::algebra`. The `value_type` of its
 *                     leaf is the input column data-type, and its `result_type` the output
 *                     data-type.
 *
 * @param col input column view
 * @param output_dtype data type of return type and typecast elements of input column
 * @param aggregation the aggregation
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Output scalar in device memory
 */
template <algebra::aggregation Aggregation>
std::unique_ptr<scalar> compound_reduction(column_view const& col,
                                           data_type const output_dtype,
                                           Aggregation const& aggregation,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr)
{
  using Leaf        = algebra::single_leaf_t<Aggregation>;
  using ElementType = typename Leaf::value_type;

  auto const valid_count = col.size() - col.null_count();

  // All null input produces all null output, as do too few valid elements for the aggregation
  if (not algebra::is_valid(aggregation, valid_count)) {
    auto result = cudf::make_fixed_width_scalar(output_dtype, stream, mr);
    result->set_valid_async(false, stream);
    return result;
  }
  // reduction by iterator
  auto dcol       = cudf::column_device_view::create(col, stream);
  auto const leaf = Leaf{};

  if (!cudf::is_dictionary(col.type())) {
    if (col.has_nulls()) {
      auto it = cuda::transform_iterator(dcol->pair_begin<ElementType, true>(),
                                         algebra::lift_fn<Leaf>{leaf});
      return cudf::reduction::detail::reduce(it, col.size(), aggregation, valid_count, stream, mr);
    } else {
      auto it = cuda::transform_iterator(dcol->begin<ElementType>(), algebra::lift_fn<Leaf>{leaf});
      return cudf::reduction::detail::reduce(it, col.size(), aggregation, valid_count, stream, mr);
    }
  } else {
    auto it = cuda::transform_iterator(
      cudf::dictionary::detail::make_dictionary_pair_iterator<ElementType>(*dcol, col.has_nulls()),
      algebra::lift_fn<Leaf>{leaf});
    return cudf::reduction::detail::reduce(it, col.size(), aggregation, valid_count, stream, mr);
  }
};

// @brief result type dispatcher for compound reduction (a.k.a. mean, var, std)
template <typename ElementType, aggregation::Kind K>
struct result_type_dispatcher {
 private:
  template <typename ResultType>
  static constexpr bool is_supported_v()
  {
    // the operator `mean`, `var`, `std` only accepts
    // floating points as output dtype
    return std::is_floating_point_v<ResultType>;
  }

 public:
  template <typename ResultType>
  std::unique_ptr<scalar> operator()(column_view const& col,
                                     cudf::data_type const output_dtype,
                                     size_type ddof,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
    requires(is_supported_v<ResultType>())
  {
    using Aggregation = algebra::algebra_for_t<K, ElementType, ResultType>;
    if constexpr (requires { Aggregation{ddof}; }) {
      return compound_reduction(col, output_dtype, Aggregation{ddof}, stream, mr);
    } else {
      return compound_reduction(col, output_dtype, Aggregation{}, stream, mr);
    }
  }

  template <typename ResultType>
  std::unique_ptr<scalar> operator()(column_view const& col,
                                     cudf::data_type const output_dtype,
                                     size_type ddof,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
    requires(not is_supported_v<ResultType>())
  {
    CUDF_FAIL("Unsupported output data type");
  }
};

// @brief input column element dispatcher for compound reduction (a.k.a. mean, var, std)
template <aggregation::Kind K>
struct element_type_dispatcher {
 private:
  // return true if ElementType is arithmetic type
  template <typename ElementType>
  static constexpr bool is_supported_v()
  {
    return cuda::std::is_arithmetic_v<ElementType>;
  }

 public:
  template <typename ElementType>
  std::unique_ptr<scalar> operator()(column_view const& col,
                                     cudf::data_type const output_dtype,
                                     size_type ddof,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
    requires(is_supported_v<ElementType>())
  {
    CUDF_EXPECTS(ddof >= 0, "ddof must be non-negative", std::domain_error);
    return cudf::type_dispatcher(
      output_dtype, result_type_dispatcher<ElementType, K>(), col, output_dtype, ddof, stream, mr);
  }

  template <typename ElementType>
  std::unique_ptr<scalar> operator()(column_view const& col,
                                     cudf::data_type const output_dtype,
                                     size_type ddof,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
    requires(not is_supported_v<ElementType>())
  {
    CUDF_FAIL(
      "Reduction operators other than `min` and `max`"
      " are not supported for non-arithmetic types");
  }
};

}  // namespace detail
}  // namespace compound
}  // namespace reduction
}  // namespace cudf

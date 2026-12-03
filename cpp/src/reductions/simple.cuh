/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "nested_types_extrema_utils.cuh"

#include <cudf/detail/aggregation/algebra/kinds.cuh>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/dictionary/detail/iterator.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/reduction/detail/reduction.cuh>
#include <cudf/reduction/detail/reduction_functions.hpp>
#include <cudf/scalar/scalar_device_view.cuh>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/iterator>
#include <cuda/std/concepts>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <thrust/reduce.h>

namespace cudf {
namespace reduction {
namespace simple {
namespace detail {
/**
 * @brief Reduction for 'sum', 'product', 'min', 'max', 'sum of squares', and bitwise AND/OR/XOR
 * which directly compute the reduction by a single step reduction call
 *
 * @tparam Leaf The leaf of `cudf::detail::algebra` to reduce with. Its `value_type` is the
 *              input column data-type, or that of the keys of a dictionary column, and
 *              its `state_type` the output data-type.
 * @tparam ScalarElementType The element type of the optional `init` scalar (e.g. a fixed-point
 *                           type when `Leaf::value_type` is its representation type).
 *
 * @param col Input column of data to reduce
 * @param init Optional initial value of the reduction
 * @param leaf The leaf monoid instance
 * @param stream Used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Output scalar in device memory
 */
template <algebra::commutative_monoid Leaf, typename ScalarElementType = typename Leaf::value_type>
std::unique_ptr<scalar> simple_reduction(column_view const& col,
                                         std::optional<std::reference_wrapper<scalar const>> init,
                                         Leaf const& leaf,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  using ElementType = typename Leaf::value_type;
  using ResultType  = typename Leaf::state_type;

  CUDF_EXPECTS(!init.has_value() or !cudf::is_dictionary(col.type()),
               "Initial value not supported for dictionary reductions");

  // reduction by iterator
  auto dcol = cudf::column_device_view::create(col, stream);

  // The initial value is a state, supplied as a scalar of the element type
  std::optional<ResultType> const initial_value = [&] {
    if (init.has_value() && init.value().get().is_valid(stream)) {
      using ScalarType = cudf::scalar_type_t<ScalarElementType>;
      auto input_value = static_cast<ScalarType const*>(&init.value().get())->value(stream);
      return std::optional<ResultType>(static_cast<ResultType>(input_value));
    } else {
      return std::optional<ResultType>(std::nullopt);
    }
  }();

  auto result = [&] {
    if (col.has_nulls() or cudf::is_dictionary(col.type())) {
      auto it = cudf::reduction::detail::make_row_state_iterator(col, *dcol, leaf);
      return cudf::reduction::detail::reduce(it, col.size(), leaf, initial_value, stream, mr);
    } else {
      auto it = cuda::transform_iterator(dcol->begin<ElementType>(), algebra::lift_fn<Leaf>{leaf});
      return cudf::reduction::detail::reduce(it, col.size(), leaf, initial_value, stream, mr);
    }
  }();

  // set scalar is valid
  result->set_valid_async(algebra::is_valid(leaf, col.size() - col.null_count()) &&
                            (!init.has_value() || init.value().get().is_valid(stream)),
                          stream);
  return result;
}

/**
 * @brief Reduction of decimal types with the leaf of an aggregation kind
 *
 * @tparam DecimalXX  The `decimal32`, `decimal64` or `decimal128` type
 * @tparam K          The aggregation kind
 *
 * @param col         Input column of data to reduce
 * @param init        Optional initial value of the reduction
 * @param stream      Used for device memory operations and kernel launches
 * @param mr          Device memory resource used to allocate the returned scalar's device memory
 * @return            Output scalar in device memory
 */
template <typename DecimalXX, aggregation::Kind K>
std::unique_ptr<scalar> fixed_point_reduction(
  column_view const& col,
  std::optional<std::reference_wrapper<scalar const>> init,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  using Type = device_storage_type_t<DecimalXX>;
  using Leaf = algebra::algebra_for_t<K, Type, Type>;

  auto result = simple_reduction<Leaf, DecimalXX>(col, init, Leaf{}, stream, mr);

  // The number of combined elements, on which the scale of a product depends
  auto const element_type =
    cudf::is_dictionary(col.type()) ? dictionary_column_view(col).keys().type() : col.type();
  auto const count = col.size() - col.null_count() + (init.has_value() ? 1 : 0);
  auto const scale =
    numeric::scale_type{algebra::result_scale(Leaf{}, element_type.scale(), count)};

  auto const val = static_cast<cudf::scalar_type_t<Type>*>(result.get());
  auto result_scalar =
    cudf::make_fixed_point_scalar<DecimalXX>(val->value(stream), scale, stream, mr);
  result_scalar->set_valid_async(algebra::is_valid(Leaf{}, col.size() - col.null_count()) &&
                                   (!init.has_value() || init.value().get().is_valid(stream)),
                                 stream);
  return result_scalar;
}

/**
 * @brief Convert a numeric scalar to another numeric scalar.
 *
 * The input value and validity are cast to the output scalar.
 *
 * @tparam InputType The type of the input scalar to copy from
 * @tparam OutputType The output scalar type to copy to
 */
template <typename InputType, typename OutputType>
struct assign_scalar_fn {
  __device__ void operator()()
  {
    d_output.set_value(static_cast<OutputType>(d_input.value()));
    d_output.set_valid(d_input.is_valid());
  }

  cudf::numeric_scalar_device_view<InputType> d_input;
  cudf::numeric_scalar_device_view<OutputType> d_output;
};

/**
 * @brief A type-dispatcher functor for converting a numeric scalar.
 *
 * The InputType is known and the dispatch is on the ResultType
 * which is the output numeric scalar type.
 *
 * @tparam InputType The scalar type to convert from
 */
template <typename InputType>
struct cast_numeric_scalar_fn {
 private:
  template <typename ResultType>
  static constexpr bool is_supported()
  {
    return cuda::std::is_convertible_v<InputType, ResultType> && cudf::is_numeric<ResultType>();
  }

 public:
  template <typename ResultType>
  std::unique_ptr<scalar> operator()(numeric_scalar<InputType>* input,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
    requires(is_supported<ResultType>())
  {
    auto d_input  = cudf::get_scalar_device_view(*input);
    auto result   = std::make_unique<numeric_scalar<ResultType>>(ResultType{}, true, stream, mr);
    auto d_output = cudf::get_scalar_device_view(*result);
    cudf::detail::device_single_thread(assign_scalar_fn<InputType, ResultType>{d_input, d_output},
                                       stream);
    return result;
  }

  template <typename ResultType>
  std::unique_ptr<scalar> operator()(numeric_scalar<InputType>*,
                                     cuda::stream_ref,
                                     cudf::memory_resources)
  {
    CUDF_FAIL("input data type is not convertible to output data type");
  }
};

}  // namespace detail
}  // namespace simple
}  // namespace reduction
}  // namespace cudf

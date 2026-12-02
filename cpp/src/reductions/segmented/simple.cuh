/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "counts.hpp"
#include "update_validity.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/gather.hpp>
#include <cudf/detail/unary.hpp>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/valid_if.cuh>
#include <cudf/reduction/detail/segmented_reduction.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/concepts>
#include <cuda/stream>
#include <thrust/reduce.h>

#include <optional>
#include <type_traits>

namespace cudf {
namespace reduction {
namespace simple {
namespace detail {

/**
 * @brief Segment reduction for 'sum', 'product', 'min', 'max', 'sum of squares', etc
 * which directly compute the reduction by a single step reduction call.
 *
 * @tparam Leaf The leaf of `cudf::detail::algebra` to reduce with. Its `value_type` is the
 *              input column data-type and its `state_type` the output data-type.
 *
 * @param col Input column of data to reduce
 * @param offsets Indices to segment boundaries
 * @param null_handling How null entries are processed within each segment
 * @param init Optional initial value of the reduction
 * @param stream Used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return Output column in device memory
 */
template <algebra::commutative_monoid Leaf>
std::unique_ptr<column> simple_segmented_reduction(
  column_view const& col,
  device_span<size_type const> offsets,
  null_policy null_handling,
  std::optional<std::reference_wrapper<scalar const>> init,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  using InputType  = typename Leaf::value_type;
  using ResultType = typename Leaf::state_type;

  auto dcol               = cudf::column_device_view::create(col, stream);
  auto const leaf         = Leaf{};
  auto const num_segments = offsets.size() - 1;

  // The initial value is a state, supplied as a scalar of the element type
  ResultType initial_value = [&] {
    if (init.has_value() && init.value().get().is_valid(stream)) {
      using ScalarType = cudf::scalar_type_t<InputType>;
      auto input_value = static_cast<ScalarType const*>(&init.value().get())->value(stream);
      return static_cast<ResultType>(input_value);
    } else {
      return leaf.identity();
    }
  }();

  auto const result_type =
    cudf::is_fixed_point(col.type()) ? col.type() : data_type{type_to_id<ResultType>()};
  auto result =
    make_fixed_width_column(result_type, num_segments, mask_state::UNALLOCATED, stream, mr);
  auto outit = result->mutable_view().template begin<ResultType>();

  if (col.has_nulls()) {
    auto it =
      cuda::transform_iterator(dcol->pair_begin<InputType, true>(), algebra::lift_fn<Leaf>{leaf});
    cudf::reduction::detail::segmented_reduce(it,
                                              offsets.begin(),
                                              offsets.end(),
                                              outit,
                                              leaf,
                                              initial_value,
                                              stream,
                                              cudf::get_current_device_resource_ref());
  } else {
    auto it = cuda::transform_iterator(dcol->begin<InputType>(), algebra::lift_fn<Leaf>{leaf});
    cudf::reduction::detail::segmented_reduce(it,
                                              offsets.begin(),
                                              offsets.end(),
                                              outit,
                                              leaf,
                                              initial_value,
                                              stream,
                                              cudf::get_current_device_resource_ref());
  }

  // Compute the output null mask
  cudf::reduction::detail::segmented_update_validity(
    *result, col, offsets, null_handling, init, stream, mr);

  return result;
}

template <typename T>
struct reduce_argminmax_fn {
  column_device_view const d_col;  // column data
  bool const arg_min;              // true if argmin, otherwise argmax
  null_policy null_handler;        // include or exclude nulls

  __device__ inline auto operator()(size_type const& lhs_idx, size_type const& rhs_idx) const
  {
    // CUB segmented reduce calls with OOB indices
    if (lhs_idx < 0 || lhs_idx >= d_col.size()) { return rhs_idx; }
    if (rhs_idx < 0 || rhs_idx >= d_col.size()) { return lhs_idx; }
    if (d_col.is_null(lhs_idx)) { return null_handler == null_policy::INCLUDE ? lhs_idx : rhs_idx; }
    if (d_col.is_null(rhs_idx)) { return null_handler == null_policy::INCLUDE ? rhs_idx : lhs_idx; }
    auto const less = d_col.element<T>(lhs_idx) < d_col.element<T>(rhs_idx);
    return less == arg_min ? lhs_idx : rhs_idx;
  }
};

// Both operations use the same comparator type; one CUDA owner avoids duplicate device kernels.
std::unique_ptr<column> string_segmented_minmax(column_view const& col,
                                                device_span<size_type const> offsets,
                                                bool is_argmin,
                                                null_policy null_handling,
                                                cuda::stream_ref stream,
                                                cudf::memory_resources mr);

/**
 * @brief String segmented reduction for 'min', 'max'.
 *
 * This algorithm uses argmin/argmax as a custom comparator to build a gather
 * map, then builds the output.
 *
 * @tparam InputType    the input column data-type
 * @tparam K            the aggregation kind, MIN or MAX
 *
 * @param col Input column of data to reduce
 * @param offsets Indices to segment boundaries
 * @param null_handling How null entries are processed within each segment
 * @param stream Used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return Output column in device memory
 */
template <typename InputType, aggregation::Kind K>
  requires(K == aggregation::MIN or K == aggregation::MAX)
std::unique_ptr<column> string_segmented_reduction(column_view const& col,
                                                   device_span<size_type const> offsets,
                                                   null_policy null_handling,
                                                   cuda::stream_ref stream,
                                                   cudf::memory_resources mr)
{
  bool constexpr is_argmin = K == aggregation::MIN;
  return string_segmented_minmax(col, offsets, is_argmin, null_handling, stream, mr);
}

template <typename InputType, aggregation::Kind K>
std::unique_ptr<column> string_segmented_reduction(column_view const& col,
                                                   device_span<size_type const> offsets,
                                                   null_policy null_handling,
                                                   cuda::stream_ref stream,
                                                   cudf::memory_resources mr)
{
  CUDF_FAIL("Segmented reduction on string column only supports min and max reduction.");
}

/**
 * @brief Specialization for fixed-point segmented reduction
 *
 * @tparam InputType    the input column data-type
 * @tparam K            the aggregation kind
 *
 * @param col Input column of data to reduce
 * @param offsets Indices to segment boundaries
 * @param null_handling How null entries are processed within each segment
 * @param init Optional initial value for the reduction
 * @param stream Used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return Output column in device memory
 */
template <typename InputType, aggregation::Kind K>
std::unique_ptr<column> fixed_point_segmented_reduction(
  column_view const& col,
  device_span<size_type const> offsets,
  null_policy null_handling,
  std::optional<std::reference_wrapper<scalar const>> init,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  using RepType = device_storage_type_t<InputType>;
  auto result   = simple_segmented_reduction<algebra::algebra_for_t<K, RepType, RepType>>(
    col, offsets, null_handling, init, stream, mr);
  auto const scale = [&] {
    if constexpr (K == aggregation::PRODUCT) {
      // The product aggregation requires updating the scale of the fixed-point output column.
      // The output scale needs to be the maximum count of all segments multiplied by
      // the input scale value.
      cuda::device_buffer<size_type> const counts =
        cudf::reduction::detail::segmented_counts(col.null_mask(),
                                                  col.has_nulls(),
                                                  offsets,
                                                  null_policy::EXCLUDE,  // do not count nulls
                                                  stream,
                                                  cudf::get_current_device_resource_ref());

      auto const max_count =
        thrust::reduce(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                       counts.begin(),
                       counts.end(),
                       size_type{0},
                       cuda::maximum<size_type>{});

      auto const new_scale = numeric::scale_type{col.type().scale() * max_count};

      // adjust values in each segment to match the new scale
      auto const d_col = column_device_view::create(col, stream);
      thrust::transform(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                        d_col->begin<InputType>(),
                        d_col->end<InputType>(),
                        d_col->begin<InputType>(),
                        cuda::proclaim_return_type<InputType>(
                          [new_scale] __device__(auto fp) { return fp.rescaled(new_scale); }));
      return new_scale;
    }

    if constexpr (K == aggregation::SUM_OF_SQUARES) {
      return numeric::scale_type{col.type().scale() * 2};
    }

    return numeric::scale_type{col.type().scale()};
  }();

  auto const size       = result->size();        // get these before
  auto const null_count = result->null_count();  // release() is called
  auto contents         = result->release();

  return std::make_unique<column>(data_type{type_to_id<InputType>(), scale},
                                  size,
                                  std::move(*(contents.data)),
                                  std::move(*(contents.null_mask)),
                                  null_count);
}

/**
 * @brief Call reduce and return a column of type bool.
 *
 * This is used by operations `any()` and `all()`.
 *
 * @tparam K The aggregation kind to execute on the column.
 */
template <aggregation::Kind K>
struct bool_result_column_dispatcher {
  template <cudf::concepts::arithmetic ElementType>
  std::unique_ptr<column> operator()(column_view const& col,
                                     device_span<size_type const> offsets,
                                     null_policy null_handling,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    return simple_segmented_reduction<algebra::algebra_for_t<K, ElementType, bool>>(
      col, offsets, null_handling, init, stream, mr);
  }

  template <typename ElementType>
  std::unique_ptr<column> operator()(column_view const&,
                                     device_span<size_type const>,
                                     null_policy,
                                     std::optional<std::reference_wrapper<scalar const>>,
                                     cuda::stream_ref,
                                     cudf::memory_resources)
  {
    CUDF_FAIL("Reduction operator not supported for this type");
  }
};

/**
 * @brief Call reduce and return a column of type matching the input column.
 *
 * This is used by operations `min()` and `max()`.
 *
 * @tparam K The aggregation kind to execute on the column.
 */
template <aggregation::Kind K>
struct same_column_type_dispatcher {
 private:
  template <typename ElementType>
  static constexpr bool is_supported()
  {
    return !(cudf::concepts::dictionary<ElementType> || cudf::concepts::nested<ElementType>);
  }

 public:
  template <typename ElementType>
    requires(is_supported<ElementType>() and not cudf::concepts::string_view<ElementType> and
             not cudf::concepts::fixed_point<ElementType>)
  std::unique_ptr<column> operator()(column_view const& col,
                                     device_span<size_type const> offsets,
                                     null_policy null_handling,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    return simple_segmented_reduction<algebra::algebra_for_t<K, ElementType, ElementType>>(
      col, offsets, null_handling, init, stream, mr);
  }

  template <cudf::concepts::string_view ElementType>
    requires(is_supported<ElementType>())
  std::unique_ptr<column> operator()(column_view const& col,
                                     device_span<size_type const> offsets,
                                     null_policy null_handling,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    CUDF_EXPECTS(!init.has_value(), "Initial value not supported for strings");

    return string_segmented_reduction<ElementType, K>(col, offsets, null_handling, stream, mr);
  }

  template <cudf::concepts::fixed_point ElementType>
    requires(is_supported<ElementType>())
  std::unique_ptr<column> operator()(column_view const& col,
                                     device_span<size_type const> offsets,
                                     null_policy null_handling,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    return fixed_point_segmented_reduction<ElementType, K>(
      col, offsets, null_handling, init, stream, mr);
  }

  template <typename ElementType>
  std::unique_ptr<column> operator()(column_view const&,
                                     device_span<size_type const>,
                                     null_policy,
                                     std::optional<std::reference_wrapper<scalar const>>,
                                     cuda::stream_ref,
                                     cudf::memory_resources)
  {
    CUDF_FAIL("Reduction operator not supported for this type");
  }
};

/**
 * @brief Call reduce and return a column of the type specified.
 *
 * This is used by operations such as sum(), product(), sum_of_squares(), etc
 * It only supports numeric types. If the output type is not the
 * same as the input type, an extra cast operation may occur.
 *
 * @tparam K The aggregation kind to execute on the column.
 */
template <aggregation::Kind K>
struct column_type_dispatcher {
  /**
   * @brief Specialization for reducing floating-point column types to any output type.
   *
   * This is called when the output_type does not match the ElementType.
   * The input values are promoted to double (via transform-iterator) for the
   * reduce calculation. The result is then cast to the specified output_type.
   */
  template <cuda::std::floating_point ElementType>
  std::unique_ptr<column> reduce_numeric(column_view const& col,
                                         device_span<size_type const> offsets,
                                         data_type const output_type,
                                         null_policy null_handling,
                                         std::optional<std::reference_wrapper<scalar const>> init,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
  {
    // Floats are computed in double precision and then cast to the output type
    auto result = simple_segmented_reduction<algebra::algebra_for_t<K, ElementType, double>>(
      col, offsets, null_handling, init, stream, mr);
    if (output_type == result->type()) { return result; }
    return cudf::detail::cast(*result, output_type, stream, mr);
  }

  /**
   * @brief Specialization for reducing integer column types to any output type.
   *
   * This is called when the output_type does not match the ElementType.
   * The input values are promoted to int64_t (via transform-iterator) for the
   * reduce calculation. The result is then cast to the specified output_type.
   *
   * For uint64_t case, the only reasonable output_type is also UINT64 and
   * this is not called when the input/output types match.
   */
  template <cuda::std::integral ElementType>
  std::unique_ptr<column> reduce_numeric(column_view const& col,
                                         device_span<size_type const> offsets,
                                         data_type const output_type,
                                         null_policy null_handling,
                                         std::optional<std::reference_wrapper<scalar const>> init,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
  {
    // Integers are computed in int64 precision and then cast to the output type.
    auto result = simple_segmented_reduction<algebra::algebra_for_t<K, ElementType, int64_t>>(
      col, offsets, null_handling, init, stream, mr);
    if (output_type == result->type()) { return result; }
    return cudf::detail::cast(*result, output_type, stream, mr);
  }

  /**
   * @brief Called by the type-dispatcher to reduce the input column `col` using
   * the `K` aggregation.
   *
   * @tparam ElementType The input column type or key type
   * @param col Input column (must be numeric)
   * @param offsets Indices to segment boundaries
   * @param output_type Requested type of the output column
   * @param null_handling How null entries are processed within each segment
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the returned scalar's device memory
   */
  template <cudf::concepts::arithmetic ElementType>
  std::unique_ptr<column> operator()(column_view const& col,
                                     device_span<size_type const> offsets,
                                     data_type const output_type,
                                     null_policy null_handling,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    // If the output type matches the input type, then reduce using that type
    if (output_type.id() == cudf::type_to_id<ElementType>()) {
      return simple_segmented_reduction<algebra::algebra_for_t<K, ElementType, ElementType>>(
        col, offsets, null_handling, init, stream, mr);
    }
    // otherwise, reduce and map to output type
    return reduce_numeric<ElementType>(col, offsets, output_type, null_handling, init, stream, mr);
  }

  template <cudf::concepts::fixed_point ElementType>
  std::unique_ptr<column> operator()(column_view const& col,
                                     device_span<size_type const> offsets,
                                     data_type const output_type,
                                     null_policy null_handling,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    CUDF_EXPECTS(output_type == col.type(), "Output type must be same as input column type.");
    return fixed_point_segmented_reduction<ElementType, K>(
      col, offsets, null_handling, init, stream, mr);
  }

  template <typename ElementType>
  std::unique_ptr<column> operator()(column_view const&,
                                     device_span<size_type const>,
                                     data_type const,
                                     null_policy,
                                     std::optional<std::reference_wrapper<scalar const>>,
                                     cuda::stream_ref,
                                     cudf::memory_resources)
  {
    CUDF_FAIL("Reduction operator not supported for this type");
  }
};

}  // namespace detail
}  // namespace simple
}  // namespace reduction
}  // namespace cudf

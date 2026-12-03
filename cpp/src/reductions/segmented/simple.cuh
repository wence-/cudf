/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "counts.hpp"
#include "update_validity.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/aggregation/algebra/kinds.cuh>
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
 * @tparam ScalarElementType The element type of the optional `init` scalar (e.g. a fixed-point
 *                           type when `Leaf::value_type` is its representation type).
 *
 * @param col Input column of data to reduce
 * @param offsets Indices to segment boundaries
 * @param null_handling How null entries are processed within each segment
 * @param init Optional initial value of the reduction
 * @param stream Used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return Output column in device memory
 */
template <algebra::commutative_monoid Leaf, typename ScalarElementType = typename Leaf::value_type>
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
      using ScalarType = cudf::scalar_type_t<ScalarElementType>;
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
 * @brief The columns whose segmented MIN or MAX is not reduced with the `min` or `max`
 * leaf: string columns, for which the row indices are reduced with a comparator of the
 * strings and the selected rows gathered.
 *
 * @tparam K MIN or MAX
 */
template <aggregation::Kind K>
  requires(K == aggregation::MIN or K == aggregation::MAX)
struct string_minmax_special_case {
  static std::unique_ptr<column> reduce(column_view const& col,
                                        device_span<size_type const> offsets,
                                        data_type output_dtype,
                                        null_policy null_handling,
                                        std::optional<std::reference_wrapper<scalar const>> init,
                                        segmented_reduce_aggregation const&,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources const& mr)
  {
    if (col.type().id() != type_id::STRING) { return nullptr; }
    CUDF_EXPECTS(col.type() == output_dtype,
                 "MIN and MAX require the output type to match the column type");
    CUDF_EXPECTS(!init.has_value(), "Initial value not supported for strings");
    return string_segmented_minmax(col, offsets, K == aggregation::MIN, null_handling, stream, mr);
  }
};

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
  using Algebra = algebra::algebra_for_t<K, RepType, RepType>;
  auto result =
    simple_segmented_reduction<Algebra, InputType>(col, offsets, null_handling, init, stream, mr);
  auto const input_scale = col.type().scale();
  auto const scale       = [&] {
    auto const leaf = Algebra{};
    if constexpr (algebra::scale_depends_on_count<Algebra>) {
      // The segments' results have different scales (a product). The scale of the output
      // column is that of the segment with the most combined elements.
      cuda::device_buffer<size_type> const counts =
        cudf::reduction::detail::segmented_counts(col.null_mask(),
                                                  col.has_nulls(),
                                                  offsets,
                                                  null_policy::EXCLUDE,  // do not count nulls
                                                  stream,
                                                  cudf::get_current_device_resource_ref());

      auto const init_count = size_type{init.has_value() ? 1 : 0};
      auto const max_count =
        thrust::reduce(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                       counts.begin(),
                       counts.end(),
                       size_type{0},
                       cuda::maximum<size_type>{}) +
        init_count;

      auto const new_scale =
        numeric::scale_type{algebra::result_scale(leaf, input_scale, max_count)};

      // Rescale each segment's reduced value from its own element-count scale to `new_scale`.
      auto const num_segments = result->size();
      auto* out_data          = result->mutable_view().template data<RepType>();
      thrust::transform(
        rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
        cuda::counting_iterator<size_type>{0},
        cuda::counting_iterator<size_type>{num_segments},
        out_data,
        [out_data, counts = counts.data(), init_count, input_scale, new_scale, leaf] __device__(
          size_type idx) {
          auto const seg_count = counts[idx] + init_count;
          if (seg_count == 0) { return out_data[idx]; }
          auto const seg_scale =
            numeric::scale_type{algebra::result_scale(leaf, input_scale, seg_count)};
          return InputType{numeric::scaled_integer<RepType>{out_data[idx], seg_scale}}
            .rescaled(new_scale)
            .value();
        });
      return new_scale;
    } else {
      return numeric::scale_type{algebra::result_scale(leaf, input_scale, 0)};
    }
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

}  // namespace detail
}  // namespace simple
}  // namespace reduction
}  // namespace cudf

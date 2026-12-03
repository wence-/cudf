/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "counts.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/null_mask.cuh>
#include <cudf/detail/valid_if.cuh>
#include <cudf/reduction/detail/segmented_reduction.cuh>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/type_traits>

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
 * @param col Input column view
 * @param offsets Indices identifying segments
 * @param null_handling Indicates if null elements should be included in the reduction
 * @param aggregation The aggregation
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Segmented reduce result
 */
template <algebra::aggregation Aggregation>
std::unique_ptr<column> compound_segmented_reduction(column_view const& col,
                                                     device_span<size_type const> offsets,
                                                     null_policy null_handling,
                                                     Aggregation const& aggregation,
                                                     cuda::stream_ref stream,
                                                     cudf::memory_resources mr)
{
  using Leaf       = algebra::single_leaf_t<Aggregation>;
  using InputType  = typename Leaf::value_type;
  using ResultType = algebra::result_t<Aggregation>;

  auto d_col              = cudf::column_device_view::create(col, stream);
  auto const leaf         = Leaf{};
  auto const num_segments = offsets.size() - 1;

  auto result = make_fixed_width_column(
    data_type{type_to_id<ResultType>()}, num_segments, mask_state::UNALLOCATED, stream, mr);
  auto out_itr = result->mutable_view().template begin<ResultType>();

  // Compute counts
  cuda::device_buffer<size_type> counts =
    cudf::reduction::detail::segmented_counts(col.null_mask(),
                                              col.has_nulls(),
                                              offsets,
                                              null_handling,
                                              stream,
                                              cudf::get_current_device_resource_ref());

  // Run segmented reduction
  if (col.has_nulls()) {
    auto itr =
      cuda::transform_iterator(d_col->pair_begin<InputType, true>(), algebra::lift_fn<Leaf>{leaf});
    cudf::reduction::detail::segmented_reduce(itr,
                                              offsets.begin(),
                                              offsets.end(),
                                              out_itr,
                                              aggregation,
                                              counts.data(),
                                              stream,
                                              cudf::get_current_device_resource_ref());
  } else {
    auto itr = cuda::transform_iterator(d_col->begin<InputType>(), algebra::lift_fn<Leaf>{leaf});
    cudf::reduction::detail::segmented_reduce(itr,
                                              offsets.begin(),
                                              offsets.end(),
                                              out_itr,
                                              aggregation,
                                              counts.data(),
                                              stream,
                                              cudf::get_current_device_resource_ref());
  }

  // Compute the output null mask honoring both null_handling and the aggregation's validity rule.
  auto [output_null_mask, output_null_count] = [&] {
    auto const seg_begin = cuda::counting_iterator<size_type>{0};
    auto const seg_end   = cuda::counting_iterator<size_type>{static_cast<size_type>(num_segments)};
    if (col.has_nulls() and null_handling == null_policy::INCLUDE) {
      auto const valid_bits =
        cudf::detail::segmented_count_bits(col.null_mask(),
                                           offsets.begin(),
                                           offsets.end() - 1,
                                           offsets.begin() + 1,
                                           cudf::detail::count_bits_policy::SET_BITS,
                                           stream,
                                           mr.as_temporary());
      return cudf::detail::valid_if(
        seg_begin,
        seg_end,
        [valid_bits = valid_bits.data(), counts = counts.data(), aggregation] __device__(
          size_type idx) {
          return valid_bits[idx] == counts[idx] and algebra::is_valid(aggregation, counts[idx]);
        },
        stream,
        mr);
    }
    return cudf::detail::valid_if(
      seg_begin,
      seg_end,
      [counts = counts.data(), aggregation] __device__(size_type idx) {
        return algebra::is_valid(aggregation, counts[idx]);
      },
      stream,
      mr);
  }();
  result->set_null_mask(std::move(output_null_mask), output_null_count);

  return result;
};

}  // namespace detail
}  // namespace compound
}  // namespace reduction
}  // namespace cudf

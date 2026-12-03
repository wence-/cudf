/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/aggregation/algebra/concepts.cuh>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/reduction/detail/reduction_policy.cuh>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/exec_policy.hpp>

#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/buffer>
#include <cuda/execution.tune.h>
#include <cuda/iterator>
#include <cuda/std/execution>
#include <cuda/stream>
#include <thrust/transform.h>

#include <type_traits>

namespace cudf {
namespace reduction {

namespace algebra = cudf::detail::algebra;

namespace detail {

/**
 * @brief Compute the specified simple reduction over each of the segments in the
 * input range of elements
 *
 * @tparam InputIterator    Input iterator type
 * @tparam OffsetIterator   Offset iterator type
 * @tparam OutputIterator   Output iterator type
 * @tparam BinaryOp         Binary operator used for reduce
 * @tparam OutputType       The output type derived from the OutputIterator
 *
 * @param d_in           Input data iterator
 * @param d_offset_begin Begin iterator to segment indices
 * @param d_offset_end   End iterator to segment indices
 * @param d_out          Output data iterator
 * @param op             The reduction operator
 * @param initial_value  Initial value of the reduction
 * @param stream         CUDA stream used for device memory operations and kernel launches
 * @param mr             Memory resources whose temporary resource is used for scratch allocations
 *
 */
template <typename InputIterator,
          typename OffsetIterator,
          typename OutputIterator,
          typename BinaryOp,
          cudf::concepts::fixed_width OutputType = cuda::std::iter_value_t<OutputIterator>>
void segmented_reduce(InputIterator d_in,
                      OffsetIterator d_offset_begin,
                      OffsetIterator d_offset_end,
                      OutputIterator d_out,
                      BinaryOp op,
                      OutputType initial_value,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
  requires(not cudf::concepts::fixed_point<OutputType> and not algebra::monoid<BinaryOp>)
{
  auto const num_segments = static_cast<size_type>(std::distance(d_offset_begin, d_offset_end)) - 1;
  auto const binary_op    = cudf::detail::cast_functor<OutputType>(op);
  CUDF_CUDA_TRY(
    cub::DeviceSegmentedReduce::Reduce(d_in,
                                       d_out,
                                       num_segments,
                                       d_offset_begin,
                                       d_offset_begin + 1,
                                       binary_op,
                                       initial_value,
                                       cudf::detail::make_env(stream, mr.get_temporary_mr())));
}

/**
 * @brief Combine the states of a leaf in each of the segments of the input range.
 *
 * The reduction folds over a permutation of each segment, so the leaf must be commutative.
 *
 * @tparam Leaf            The leaf of `cudf::detail::algebra` whose states are combined
 * @tparam InputIterator   Input iterator type, yielding lifted states
 * @tparam OffsetIterator  Offsets iterator type
 * @tparam OutputIterator  Output iterator type, accepting states
 *
 * @param d_in           Input data iterator
 * @param d_offset_begin Begin iterator to segment indices
 * @param d_offset_end   End iterator to segment indices
 * @param d_out          Output data iterator
 * @param leaf           The leaf
 * @param initial_value  The state each segment starts from
 * @param stream         CUDA stream used for device memory operations and kernel launches
 * @param mr             Memory resources whose temporary resource is used for scratch allocations
 */
template <algebra::commutative_monoid Leaf,
          typename InputIterator,
          typename OffsetIterator,
          typename OutputIterator>
void segmented_reduce(InputIterator d_in,
                      OffsetIterator d_offset_begin,
                      OffsetIterator d_offset_end,
                      OutputIterator d_out,
                      Leaf const& leaf,
                      typename Leaf::state_type const& initial_value,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  using BinaryOp          = algebra::combine_fn<Leaf>;
  auto const num_segments = static_cast<size_type>(std::distance(d_offset_begin, d_offset_end)) - 1;
  auto const binary_op    = BinaryOp{leaf};

  auto const env = [&] {
    if constexpr (algebra::prefers_raking_block_reduce<Leaf>) {
      return cudf::detail::make_env(
        stream,
        mr.get_temporary_mr(),
        cuda::execution::tune(segmented_block_reduce_policy<typename Leaf::state_type,
                                                            cuda::std::iter_value_t<OffsetIterator>,
                                                            BinaryOp,
                                                            cub::BLOCK_REDUCE_RAKING>{}));
    } else {
      return cudf::detail::make_env(stream, mr.get_temporary_mr());
    }
  }();
  CUDF_CUDA_TRY(cub::DeviceSegmentedReduce::Reduce(
    d_in, d_out, num_segments, d_offset_begin, d_offset_begin + 1, binary_op, initial_value, env));
}

/**
 * @brief Compute reduction by an aggregation that finalizes the state of its leaf (reduce
 * and transform)
 *
 * @tparam Aggregation     The aggregation of `cudf::detail::algebra`
 * @tparam InputIterator   Input iterator type, yielding lifted states of the aggregation's leaf
 * @tparam OffsetIterator  Offsets iterator type
 * @tparam OutputIterator  Output iterator type
 *
 * @param d_in           Input data iterator
 * @param d_offset_begin Begin iterator to segment indices
 * @param d_offset_end   End iterator to segment indices
 * @param d_out          Output data iterator
 * @param aggregation    The aggregation
 * @param d_valid_counts Number of valid values per segment
 * @param stream         CUDA stream used for device memory operations and kernel launches
 * @param mr             Memory resources whose temporary resource is used for scratch allocations
 */
template <algebra::aggregation Aggregation,
          typename InputIterator,
          typename OffsetIterator,
          typename OutputIterator>
  requires(not algebra::finalizes_to_state<Aggregation>)
void segmented_reduce(InputIterator d_in,
                      OffsetIterator d_offset_begin,
                      OffsetIterator d_offset_end,
                      OutputIterator d_out,
                      Aggregation const& aggregation,
                      size_type* d_valid_counts,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  using Leaf        = algebra::single_leaf_t<Aggregation>;
  using OutputType  = algebra::result_t<Aggregation>;
  auto num_segments = static_cast<size_type>(std::distance(d_offset_begin, d_offset_end)) - 1;
  auto const leaf   = Leaf{};

  cuda::device_buffer<typename Leaf::state_type> states{
    stream, mr.get_temporary_mr(), static_cast<std::size_t>(num_segments), cuda::no_init};
  segmented_reduce(
    d_in, d_offset_begin, d_offset_end, states.data(), leaf, leaf.identity(), stream, mr);

  // compute the result value from the state in device
  thrust::transform(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                    cuda::counting_iterator<size_type>{0},
                    cuda::counting_iterator<size_type>{num_segments},
                    d_out,
                    [states = states.data(), aggregation, d_valid_counts] __device__(auto idx) {
                      auto const count = d_valid_counts[idx];
                      return algebra::is_valid(aggregation, count)
                               ? algebra::finalize(aggregation, states[idx], count)
                               : OutputType{0};
                    });
}

}  // namespace detail
}  // namespace reduction
}  // namespace cudf

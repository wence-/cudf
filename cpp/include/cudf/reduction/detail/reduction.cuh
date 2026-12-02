/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/aggregation/algebra.cuh>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/reduction/detail/reduction_policy.cuh>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cub/device/device_reduce.cuh>
#include <cuda/execution.tune.h>
#include <cuda/std/execution>
#include <cuda/std/iterator>
#include <cuda/stream>
#include <thrust/for_each.h>

#include <cstdint>
#include <optional>
#include <type_traits>

namespace cudf {
namespace reduction {

namespace algebra = cudf::detail::algebra;

namespace detail {

/**
 * @brief Combine a range of states of a leaf into one state.
 *
 * The reduction folds over a permutation of the input, so the leaf must be commutative.
 *
 * @tparam Leaf           the leaf of `cudf::detail::algebra` whose states are combined
 * @tparam InputIterator  the input iterator, yielding lifted states
 *
 * @param d_in          the begin iterator
 * @param num_items     the number of items
 * @param leaf          the leaf
 * @param initial_value the state to start from
 * @param d_result      device pointer to the state to write the result to
 * @param stream        CUDA stream used for device memory operations and kernel launches
 */
template <algebra::commutative_monoid Leaf, typename InputIterator>
void reduce_states(InputIterator d_in,
                   cudf::size_type num_items,
                   Leaf const& leaf,
                   typename Leaf::state_type const& initial_value,
                   typename Leaf::state_type* d_result,
                   cuda::stream_ref stream)
{
  using BinaryOp       = algebra::combine_fn<Leaf>;
  auto const binary_op = BinaryOp{leaf};
  auto const env       = [&] {
    if constexpr (requires { Leaf::block_reduce_algorithm; }) {
      return cudf::detail::make_env(
        stream,
        cudf::get_current_device_resource_ref(),
        cuda::execution::tune(block_reduce_policy<typename Leaf::state_type,
                                                        BinaryOp,
                                                        Leaf::block_reduce_algorithm>{}));
    } else {
      return cudf::detail::make_env(stream, cudf::get_current_device_resource_ref());
    }
  }();
  CUDF_CUDA_TRY(
    cub::DeviceReduce::Reduce(d_in, d_result, num_items, binary_op, initial_value, env));
}

/**
 * @brief Reduce the input range of lifted states with an aggregation whose result is the
 * state of its leaf.
 *
 * @tparam Leaf           the leaf of `cudf::detail::algebra` to reduce with
 * @tparam InputIterator  the input iterator, yielding lifted states
 *
 * @param d_in      the begin iterator
 * @param num_items the number of items
 * @param leaf      the leaf
 * @param init      Optional initial state of the reduction
 * @param stream    CUDA stream used for device memory operations and kernel launches
 * @param mr        Device memory resource used to allocate the returned scalar's device memory
 * @returns Output scalar in device memory
 */
template <algebra::commutative_monoid Leaf, typename InputIterator>
  requires algebra::finalizes_to_state<Leaf>
std::unique_ptr<scalar> reduce(InputIterator d_in,
                               cudf::size_type num_items,
                               Leaf const& leaf,
                               std::optional<typename Leaf::state_type> init,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  using OutputType         = typename Leaf::state_type;
  auto const initial_value = init.value_or(leaf.identity());

  if constexpr (cudf::concepts::string_view<OutputType>) {
    auto dev_result = cudf::detail::device_scalar<OutputType>{
      initial_value, stream, cudf::get_current_device_resource_ref()};
    reduce_states(d_in, num_items, leaf, initial_value, dev_result.data(), stream);
    return std::make_unique<cudf::string_scalar>(dev_result.value(stream), true, stream, mr);
  } else {
    using ScalarType = cudf::scalar_type_t<OutputType>;
    auto result      = std::make_unique<ScalarType>(initial_value, true, stream, mr);
    reduce_states(d_in, num_items, leaf, initial_value, result->data(), stream);
    return result;
  }
}

/**
 * @brief Reduce the input range of lifted states with an aggregation that finalizes the
 * state of its leaf (reduce and transform).
 *
 * @tparam Aggregation    the aggregation of `cudf::detail::algebra`
 * @tparam InputIterator  the input iterator, yielding lifted states of the aggregation's leaf
 *
 * @param d_in        the begin iterator
 * @param num_items   the number of items
 * @param aggregation the aggregation
 * @param valid_count Number of valid items
 * @param stream      CUDA stream used for device memory operations and kernel launches
 * @param mr          Device memory resource used to allocate the returned scalar's device memory
 * @returns Output scalar in device memory
 */
template <algebra::aggregation Aggregation, typename InputIterator>
  requires(not algebra::finalizes_to_state<Aggregation>)
std::unique_ptr<scalar> reduce(InputIterator d_in,
                               cudf::size_type num_items,
                               Aggregation const& aggregation,
                               cudf::size_type valid_count,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  using Leaf       = algebra::single_leaf_t<Aggregation>;
  using OutputType = algebra::result_t<Aggregation>;

  auto const leaf          = Leaf{};
  auto const initial_value = leaf.identity();
  cudf::detail::device_scalar<typename Leaf::state_type> state{
    initial_value, stream, cudf::get_current_device_resource_ref()};
  reduce_states(d_in, num_items, leaf, initial_value, state.data(), stream);

  // compute the result value from the state in device
  using ScalarType = cudf::scalar_type_t<OutputType>;
  auto result      = std::make_unique<ScalarType>(OutputType{0}, true, stream, mr);
  thrust::for_each_n(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     state.data(),
                     1,
                     [dres = result->data(), aggregation, valid_count] __device__(auto const& s) {
                       *dres = algebra::finalize(aggregation, s, valid_count);
                     });
  return result;
}

}  // namespace detail
}  // namespace reduction
}  // namespace cudf

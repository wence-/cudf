/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scan.cuh"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/scan.h>

namespace cudf {
namespace detail {
namespace {

/**
 * @brief Dispatcher for running a scan operation on an input column
 *
 * @tparam K The aggregation kind (e.g. MIN, MAX, SUM)
 */
template <aggregation::Kind K>
struct scan_dispatcher {
 public:
  /**
   * @brief Creates a new column from input column by applying exclusive scan operation
   *
   * @tparam T type of input column
   *
   * @param input  Input column view
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param mr Device memory resource used to allocate the returned column's device memory
   * @return Output column with scan results
   */
  template <cudf::concepts::arithmetic T>
  std::unique_ptr<column> operator()(column_view const& input,
                                     bitmask_type const* mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    if constexpr (K == aggregation::COUNT_VALID) {
      auto output_column = make_numeric_column(data_type{type_to_id<size_type>()},
                                               input.size(),
                                               cudf::mask_state::UNALLOCATED,
                                               stream,
                                               mr);
      auto output        = output_column->mutable_view();
      auto const begin   = make_counting_transform_iterator(
        0, cuda::proclaim_return_type<size_type>([mask] __device__(auto idx) -> size_type {
          return static_cast<size_type>(mask == nullptr || bit_is_set(mask, idx));
        }));
      thrust::exclusive_scan(
        rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
        begin,
        begin + input.size(),
        output.data<size_type>(),
        size_type{0});
      CUDF_CHECK_CUDA(stream.get());
      return output_column;
    } else {
      auto output_column =
        detail::allocate_like(input, input.size(), mask_allocation_policy::NEVER, stream, mr);
      mutable_column_view output = output_column->mutable_view();

      auto d_input = column_device_view::create(input, stream);
      // A scan accumulates in the type of its input, and its output is the states of the leaf.
      using Leaf      = algebra::algebra_for_t<K, T, T>;
      auto const leaf = Leaf{};
      auto const begin =
        cuda::transform_iterator(d_input->optional_begin<T>(nullate::DYNAMIC{input.has_nulls()}),
                                 algebra::lift_fn<Leaf>{leaf});
      thrust::exclusive_scan(
        rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
        begin,
        begin + input.size(),
        output.data<T>(),
        leaf.identity(),
        algebra::combine_fn<Leaf>{leaf});

      CUDF_CHECK_CUDA(stream.get());
      return output_column;
    }
  }

  template <typename T, typename... Args>
  std::unique_ptr<column> operator()(Args&&...)
    requires(not cudf::concepts::arithmetic<T>)
  {
    CUDF_FAIL("Non-arithmetic types not supported for exclusive scan");
  }
};

}  // namespace

std::unique_ptr<column> scan_exclusive(column_view const& input,
                                       scan_aggregation const& agg,
                                       null_policy null_handling,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  auto [mask, null_count] = [&] {
    if (null_handling == null_policy::EXCLUDE) {
      return std::make_pair(std::move(detail::copy_bitmask(input, stream, mr)), input.null_count());
    } else if (input.nullable()) {
      return mask_scan(input, scan_type::EXCLUSIVE, stream, mr);
    }
    return std::make_pair(cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), size_type{0});
  }();

  auto output = scan_agg_dispatch<scan_dispatcher>(input, agg, mask.data(), stream, mr);
  output->set_null_mask(std::move(mask), null_count);

  return output;
}

}  // namespace detail

}  // namespace cudf

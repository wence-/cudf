/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "reductions/nested_types_extrema_utils.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/aggregation/algebra.cuh>
#include <cudf/detail/gather.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/structs/detail/scan.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/scan.h>

#include <vector>

namespace cudf {
namespace structs {
namespace detail {
namespace {

/**
 * @brief Whether the struct at a row replaces the one at an earlier row as the minimum, or
 * as the maximum, of a scan. Of two structs that compare equal, the minimum keeps the
 * later row and the maximum the earlier one.
 *
 * Null structs are ordered by the comparator: after every other struct for the minimum and
 * before for the maximum, so that they are never selected over a valid row.
 */
template <aggregation::Kind K, typename Less>
struct struct_precedes_fn {
  Less less;

  // This function is explicitly prevented from inlining, because it calls to
  // `Less::operator()` which is inlined and very heavy-weight. Inlining this would result
  // in huge code and significantly compile time when instantiated and used with
  // `thrust::inclusive_scan`.
  __attribute__((noinline)) __device__ bool operator()(size_type later, size_type earlier) const
  {
    return K == aggregation::MIN ? !less(earlier, later) : less(earlier, later);
  }
};

}  // namespace

template <aggregation::Kind K>
std::unique_ptr<column> scan_inclusive(column_view const& input,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  // Create a gather map containing indices of the prefix min/max elements.
  cuda::device_buffer<size_type> gather_map(
    stream, cudf::get_current_device_resource_ref(), input.size(), cuda::no_init);
  cudf::memory_resources mrs(mr);
  auto const comparator = cudf::reduction::detail::arg_minmax_binop_generator::create<K>(
    input, stream, mrs.as_temporary());

  // The state of the scan is the row index of the minimum (or maximum) struct so far
  using Precedes  = struct_precedes_fn<K, decltype(comparator.less())>;
  using Leaf      = cudf::detail::algebra::arg_extremum<Precedes>;
  auto const leaf = Leaf{input.size(), Precedes{comparator.less()}};
  auto const rows = cuda::transform_iterator(cuda::counting_iterator<size_type>{0},
                                             cudf::detail::algebra::lift_fn<Leaf>{leaf});
  thrust::inclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         rows,
                         rows + input.size(),
                         gather_map.begin(),
                         cudf::detail::algebra::combine_fn<Leaf>{leaf});

  // Gather the children columns of the input column. Must use `get_sliced_child` to properly
  // handle input in case it is a sliced view.
  auto const structs_view   = structs_column_view{input};
  auto const input_children = [&] {
    auto const it = cudf::detail::make_counting_transform_iterator(
      0, [&structs_view, &stream](auto const child_idx) {
        return structs_view.get_sliced_child(child_idx, stream);
      });
    return std::vector<column_view>(it, it + input.num_children());
  }();

  // Gather the children elements of the prefix min/max struct elements for the output.
  auto scanned_children = cudf::detail::gather(table_view{input_children},
                                               gather_map,
                                               cudf::out_of_bounds_policy::DONT_CHECK,
                                               cudf::negative_index_policy::NOT_ALLOWED,
                                               stream,
                                               mr)
                            ->release();

  // Don't need to set a null mask because that will be handled at the caller.
  return make_structs_column(input.size(),
                             std::move(scanned_children),
                             0,
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
                             stream,
                             mr);
}

template std::unique_ptr<column> scan_inclusive<aggregation::MIN>(column_view const& input_view,
                                                                  cuda::stream_ref stream,
                                                                  cudf::memory_resources mr);

template std::unique_ptr<column> scan_inclusive<aggregation::MAX>(column_view const& input_view,
                                                                  cuda::stream_ref stream,
                                                                  cudf::memory_resources mr);

}  // namespace detail
}  // namespace structs
}  // namespace cudf

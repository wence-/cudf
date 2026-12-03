/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/aggregation/algebra/monoids.cuh>
#include <cudf/detail/gather.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/strings/detail/scan.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/scan.h>
#include <thrust/scatter.h>

namespace cudf {
namespace strings {
namespace detail {
namespace {

/**
 * @brief Whether the string at a row replaces the one at an earlier row as the minimum, or
 * as the maximum, of a scan. Equal strings keep the earlier row.
 */
template <aggregation::Kind K>
struct string_precedes_fn {
  column_device_view col;  ///< strings column device view

  __device__ inline bool operator()(size_type later, size_type earlier) const
  {
    auto const d_later   = col.element<string_view>(later);
    auto const d_earlier = col.element<string_view>(earlier);
    return K == aggregation::MIN ? d_later < d_earlier : d_earlier < d_later;
  }
};

/**
 * @brief A row index of a strings column and whether the row is valid: what an index leaf
 * lifts.
 */
struct row_and_validity_fn {
  column_device_view col;
  bool has_nulls;

  __device__ inline cudf::detail::value_and_validity<size_type> operator()(size_type row) const
  {
    return {row, !(has_nulls && col.is_null_nocheck(row))};
  }
};

struct null_iterator {
  bitmask_type const* mask;
  __device__ bool operator()(size_type idx) const { return !bit_is_set(mask, idx); }
};

}  // namespace

template <aggregation::Kind K>
std::unique_ptr<column> scan_inclusive(column_view const& input,
                                       bitmask_type const* mask,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  auto d_input = column_device_view::create(input, stream);

  // verify validity bitmask is non-null, otherwise, is_null_nocheck() will crash
  if (input.has_nulls()) {
    CUDF_EXPECTS(input.nullable(), "column with nulls must have a validity bitmask");
  }

  // The state of the scan is the row index of the minimum (or maximum) string so far
  using Leaf      = cudf::detail::algebra::arg_extremum<string_precedes_fn<K>>;
  auto const leaf = Leaf{input.size(), string_precedes_fn<K>{*d_input}};
  auto const rows = cuda::transform_iterator(cudf::detail::make_counting_transform_iterator(
                                               0, row_and_validity_fn{*d_input, input.has_nulls()}),
                                             cudf::detail::algebra::lift_fn<Leaf>{leaf});

  // build indices of the scan operation results
  cuda::device_buffer<size_type> result_map(
    stream, cudf::get_current_device_resource_ref(), input.size(), cuda::no_init);
  thrust::inclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         rows,
                         rows + input.size(),
                         result_map.begin(),
                         cudf::detail::algebra::combine_fn<Leaf>{leaf});

  if (input.has_nulls()) {
    // fill the null rows with out-of-bounds values so gather records them as null;
    // this prevents un-sanitized null entries in the output
    auto null_itr = cudf::detail::make_counting_transform_iterator(0, null_iterator{mask});
    auto oob_val  = cuda::constant_iterator<size_type>(input.size());
    thrust::scatter_if(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                       oob_val,
                       oob_val + input.size(),
                       cuda::counting_iterator<size_type>{0},
                       null_itr,
                       result_map.data());
  }

  // call gather using the indices to build the output column
  auto result_table = cudf::detail::gather(cudf::table_view({input}),
                                           result_map,
                                           cudf::out_of_bounds_policy::NULLIFY,
                                           cudf::negative_index_policy::NOT_ALLOWED,
                                           stream,
                                           mr);
  return std::move(result_table->release().front());
}

template std::unique_ptr<column> scan_inclusive<aggregation::MIN>(column_view const& input,
                                                                  bitmask_type const* mask,
                                                                  cuda::stream_ref stream,
                                                                  cudf::memory_resources mr);

template std::unique_ptr<column> scan_inclusive<aggregation::MAX>(column_view const& input,
                                                                  bitmask_type const* mask,
                                                                  cuda::stream_ref stream,
                                                                  cudf::memory_resources mr);

}  // namespace detail
}  // namespace strings
}  // namespace cudf

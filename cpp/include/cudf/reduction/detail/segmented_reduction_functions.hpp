/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/reduction/detail/reduction_functions.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <optional>

namespace cudf {
namespace reduction::detail {

/**
 * @brief Reduces each segment of a column with aggregation kind `K`, one of the kinds with
 * an entry in `cudf::detail::algebra::algebra_for` other than BITWISE_AGG
 *
 * The result of an empty segment is null.
 *
 * If `null_handling==null_policy::INCLUDE`, all elements in a segment must be valid
 * for the reduced value to be valid.
 * If `null_handling==null_policy::EXCLUDE`, the reduced value is valid if any element
 * in the segment is valid, and for a variance or standard deviation if the valid
 * elements are more than `ddof`.
 *
 * The definition is in `reductions/segmented/kind_reduction.cuh`. Each kind is
 * instantiated in a translation unit of its own.
 *
 * @throw cudf::logic_error if the kind cannot produce `output_dtype` from the column type
 *
 * @tparam K The aggregation kind
 * @param col Input column data
 * @param offsets Indices to identify segment boundaries within input `col`
 * @param output_dtype Data type of the output column. A sum is accumulated in this type
 * if it is the column type, and otherwise in `int64_t` or `double` and then cast to it
 * @param null_handling Specifies how null elements are processed for each segment
 * @param init An initial value for each segment, for the kinds whose result is their state
 * @param agg The requested aggregation, which holds any parameters of the kind
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned column's device memory
 * @return The reductions of the segments as a column of type `output_dtype`
 */
template <aggregation::Kind K>
std::unique_ptr<column> segmented_reduce_kind(
  column_view const& col,
  device_span<size_type const> offsets,
  data_type output_dtype,
  null_policy null_handling,
  std::optional<std::reference_wrapper<scalar const>> init,
  segmented_reduce_aggregation const& agg,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

/**
 * @brief Counts the number of unique values within each segment of a column
 *
 * Unique entries are counted by comparing adjacent values so the column segments
 * are expected to be sorted before calling this function otherwise the results
 * are undefined.
 *
 * If any input segment is empty, that segment's result is null.
 *
 * If `null_handling==null_policy::INCLUDE`, the segment count is the number of
 * unique values +1 which includes all the null entries in that segment.
 * If `null_handling==null_policy::EXCLUDE`, the segment count does not include nulls.
 *
 * @throw cudf::logic_error if input column type is a nested type
 *
 * @param col Input column data
 * @param offsets Indices to identify segment boundaries within input `col`
 * @param null_handling Specifies how null elements are processed for each segment
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return Column of unique counts per segment
 */
std::unique_ptr<column> segmented_nunique(column_view const& col,
                                          device_span<size_type const> offsets,
                                          null_policy null_handling,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr);

}  // namespace reduction::detail
}  // namespace cudf

/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/aggregation/algebra/kinds.cuh>
#include <cudf/reduction.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/stream>

#include <utility>

namespace cudf {
namespace detail {

// logical-and scan of the null mask of the input view
std::pair<cuda::device_buffer<cudf::bitmask_type>, size_type> mask_scan(
  column_view const& input_view,
  scan_type inclusive,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

// exponentially weighted moving average of the input
std::unique_ptr<column> exponentially_weighted_moving_average(column_view const& input,
                                                              scan_aggregation const& agg,
                                                              cuda::stream_ref stream,
                                                              cudf::memory_resources mr);

/**
 * @brief Dispatch a scan on the kind of its aggregation and the type of its input
 *
 * @tparam DispatchFn A type-dispatched functor for each aggregation kind. The counts are
 *                    both dispatched as `aggregation::COUNT_VALID`: COUNT_ALL is the count
 *                    of valid rows under no mask.
 */
template <template <aggregation::Kind> typename DispatchFn>
std::unique_ptr<column> scan_agg_dispatch(column_view const& input,
                                          scan_aggregation const& agg,
                                          bitmask_type const* output_mask,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  switch (agg.kind) {
    case aggregation::SUM:
      return type_dispatcher<dispatch_storage_type>(
        input.type(), DispatchFn<aggregation::SUM>(), input, output_mask, stream, mr);
    case aggregation::MIN:
      return type_dispatcher<dispatch_storage_type>(
        input.type(), DispatchFn<aggregation::MIN>(), input, output_mask, stream, mr);
    case aggregation::MAX:
      return type_dispatcher<dispatch_storage_type>(
        input.type(), DispatchFn<aggregation::MAX>(), input, output_mask, stream, mr);
    case aggregation::PRODUCT:
      // a product scan on a decimal type with non-zero scale would result in each element having
      // a different scale, and because scale is stored once per column, this is not possible
      CUDF_EXPECTS(!is_fixed_point(input.type()), "decimal32/64/128 cannot support product scan");
      return type_dispatcher<dispatch_storage_type>(
        input.type(), DispatchFn<aggregation::PRODUCT>(), input, output_mask, stream, mr);
    case aggregation::EWMA: return exponentially_weighted_moving_average(input, agg, stream, mr);
    case aggregation::COUNT_VALID:
      return type_dispatcher<dispatch_storage_type>(
        input.type(), DispatchFn<aggregation::COUNT_VALID>(), input, output_mask, stream, mr);
    case aggregation::COUNT_ALL:
      return type_dispatcher<dispatch_storage_type>(
        input.type(), DispatchFn<aggregation::COUNT_VALID>(), input, nullptr, stream, mr);
    default: CUDF_FAIL("Unsupported aggregation operator for scan");
  }
}

}  // namespace detail
}  // namespace cudf

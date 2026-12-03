/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kind_reduction.cuh"

#include <cudf/reduction/detail/segmented_reduction_functions.hpp>
#include <cudf/utilities/memory_resource.hpp>

namespace cudf::reduction::simple::detail {

std::unique_ptr<column> string_segmented_minmax(column_view const& col,
                                                device_span<size_type const> offsets,
                                                bool is_argmin,
                                                null_policy null_handling,
                                                cuda::stream_ref stream,
                                                cudf::memory_resources mr)
{
  auto device_col         = cudf::column_device_view::create(col, stream);
  auto it                 = cuda::counting_iterator<cudf::size_type>{0};
  auto const num_segments = static_cast<size_type>(offsets.size()) - 1;
  auto string_comparator  = reduce_argminmax_fn<string_view>{*device_col, is_argmin, null_handling};
  auto const identity = is_argmin ? cudf::detail::ARGMIN_SENTINEL : cudf::detail::ARGMAX_SENTINEL;

  auto gather_map = make_fixed_width_column(
    data_type{type_to_id<size_type>()}, num_segments, mask_state::UNALLOCATED, stream, mr);
  auto gather_map_it = gather_map->mutable_view().begin<size_type>();

  cudf::reduction::detail::segmented_reduce(it,
                                            offsets.begin(),
                                            offsets.end(),
                                            gather_map_it,
                                            string_comparator,
                                            identity,
                                            stream,
                                            cudf::get_current_device_resource_ref());

  auto result = std::move(cudf::detail::gather(table_view{{col}},
                                               *gather_map,
                                               cudf::out_of_bounds_policy::NULLIFY,
                                               cudf::negative_index_policy::NOT_ALLOWED,
                                               stream,
                                               mr)
                            ->release()[0]);
  cudf::reduction::detail::segmented_update_validity(
    *result, col, offsets, null_handling, std::nullopt, stream, mr);
  return result;
}

}  // namespace cudf::reduction::simple::detail

namespace cudf::reduction::detail {

template <>
struct segmented_reduce_special_case<aggregation::MIN>
  : simple::detail::string_minmax_special_case<aggregation::MIN> {};

template std::unique_ptr<column> segmented_reduce_kind<aggregation::MIN>(
  column_view const&,
  device_span<size_type const>,
  data_type,
  null_policy,
  std::optional<std::reference_wrapper<scalar const>>,
  segmented_reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);

}  // namespace cudf::reduction::detail

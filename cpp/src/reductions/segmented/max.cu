/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kind_reduction.cuh"

namespace cudf::reduction::detail {

template <>
struct segmented_reduce_special_case<aggregation::MAX>
  : simple::detail::string_minmax_special_case<aggregation::MAX> {};

template std::unique_ptr<column> segmented_reduce_kind<aggregation::MAX>(
  column_view const&,
  device_span<size_type const>,
  data_type,
  null_policy,
  std::optional<std::reference_wrapper<scalar const>>,
  segmented_reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);

}  // namespace cudf::reduction::detail

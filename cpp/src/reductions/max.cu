/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kind_reduction.cuh"
#include "minmax_special_case.cuh"

namespace cudf::reduction::detail {

template <>
struct reduce_special_case<aggregation::MAX> : minmax_special_case<aggregation::MAX> {};

template std::unique_ptr<scalar> reduce_kind<aggregation::MAX>(
  column_view const&,
  data_type,
  std::optional<std::reference_wrapper<scalar const>>,
  reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);

}  // namespace cudf::reduction::detail

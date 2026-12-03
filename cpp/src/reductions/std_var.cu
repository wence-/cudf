/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kind_reduction.cuh"

namespace cudf::reduction::detail {

// VARIANCE is intentionally co-located with STD in this translation unit. Both reductions use
// the same `moments` leaf and CUB reduction shape; keeping them together avoids emitting
// duplicate device kernel instantiations.
template std::unique_ptr<scalar> reduce_kind<aggregation::STD>(
  column_view const&,
  data_type,
  std::optional<std::reference_wrapper<scalar const>>,
  reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);
template std::unique_ptr<scalar> reduce_kind<aggregation::VARIANCE>(
  column_view const&,
  data_type,
  std::optional<std::reference_wrapper<scalar const>>,
  reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);

}  // namespace cudf::reduction::detail

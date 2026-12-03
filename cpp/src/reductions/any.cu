/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kind_reduction.cuh"

namespace cudf::reduction::detail {

/// ANY of a column without a valid element, which is false and not null
template <>
struct reduce_special_case<aggregation::ANY> {
  static std::unique_ptr<scalar> reduce(column_view const& col,
                                        data_type,
                                        std::optional<std::reference_wrapper<scalar const>>,
                                        reduce_aggregation const&,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources const& mr)
  {
    if (col.size() == col.null_count()) {
      return std::make_unique<numeric_scalar<bool>>(false, true, stream, mr);
    }
    return nullptr;
  }
};

template std::unique_ptr<scalar> reduce_kind<aggregation::ANY>(
  column_view const&,
  data_type,
  std::optional<std::reference_wrapper<scalar const>>,
  reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);

}  // namespace cudf::reduction::detail

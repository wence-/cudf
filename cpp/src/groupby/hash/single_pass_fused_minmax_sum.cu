/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "single_pass_reductions.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/tuple>

#include <algorithm>
#include <cstddef>
#include <utility>

namespace cudf::groupby::detail::hash {

/// The minimum and maximum of a column and whether any row was valid, in one state. Extrema
/// retain the input representation.
template <typename Source>
using fused_minmax = algebra::direct_product<algebra::min<Source, Source>,
                                             algebra::max<Source, Source>,
                                             algebra::any_valid<Source>>;

/// As `fused_minmax`, with the sum in its promoted result type. The sum comes first so that
/// narrow `Source` types leave no padding between the components.
template <typename Source, typename Result>
using fused_minmax_sum = algebra::direct_product<algebra::sum<Source, Result>,
                                                 algebra::min<Source, Source>,
                                                 algebra::max<Source, Source>,
                                                 algebra::any_valid<Source>>;

/// Stores each group's reduced values and validity in the requested outputs.
template <typename Source, typename Result>
struct store_fused_minmax_sum_fn {
  Source* minimum;
  Source* maximum;
  Result* sum;
  bool* valid;

  __device__ void operator()(cuda::std::ptrdiff_t group,
                             typename fused_minmax<Source>::state_type const& value) const
  {
    if (minimum != nullptr) { minimum[group] = cuda::std::get<0>(value); }
    if (maximum != nullptr) { maximum[group] = cuda::std::get<1>(value); }
    if (valid != nullptr) { valid[group] = cuda::std::get<2>(value); }
  }

  __device__ void operator()(
    cuda::std::ptrdiff_t group,
    typename fused_minmax_sum<Source, Result>::state_type const& value) const
  {
    if (minimum != nullptr) { minimum[group] = cuda::std::get<1>(value); }
    if (maximum != nullptr) { maximum[group] = cuda::std::get<2>(value); }
    if (sum != nullptr) { sum[group] = cuda::std::get<0>(value); }
    if (valid != nullptr) { valid[group] = cuda::std::get<3>(value); }
  }
};

/// Reduces consecutive MIN/MAX/SUM requests on one input with one value load per row.
/// MIN/MAX pairs reduce without allocating or computing an unrequested SUM.
/// The common accumulator is retained when an extremum output is not requested.
struct fused_minmax_sum_fn {
  template <typename T>
    requires(is_reduction_supported<T>(aggregation::SUM) &&
             is_reduction_supported<T>(aggregation::MIN) &&
             is_reduction_supported<T>(aggregation::MAX))
  std::vector<std::unique_ptr<column>> operator()(reduction_context const& ctx,
                                                  host_span<aggregation::Kind const> kinds,
                                                  std::span<int8_t const> is_intermediate,
                                                  cuda::stream_ref stream,
                                                  cudf::memory_resources mr) const
  {
    using Source           = rep_type_t<T>;
    using Result           = rep_type_t<cudf::detail::target_type_t<T, aggregation::SUM>>;
    auto const make_output = [&](aggregation::Kind kind) -> std::unique_ptr<column> {
      auto const it = std::find(kinds.begin(), kinds.end(), kind);
      if (it == kinds.end()) { return nullptr; }
      auto const requested = !is_intermediate[it - kinds.begin()];
      return make_fixed_width_column(cudf::detail::target_type(ctx.values_type, kind),
                                     ctx.num_groups,
                                     mask_state::UNALLOCATED,
                                     stream,
                                     requested ? mr.get_output_mr() : mr.get_temporary_mr());
    };
    auto minimum = make_output(aggregation::MIN);
    auto maximum = make_output(aggregation::MAX);
    auto sum     = make_output(aggregation::SUM);
    auto const needs_validity =
      ctx.values.has_nulls() &&
      std::ranges::any_of(is_intermediate, [](auto intermediate) { return !intermediate; });
    cuda::device_buffer<bool> group_valid(
      stream, mr.get_temporary_mr(), needs_validity ? ctx.num_groups : 0, cuda::no_init);
    if (ctx.num_groups > 0) {
      auto const values = cudf::detail::make_counting_transform_iterator(
        0,
        grouped_value_fn<Source>{
          ctx.grouped.rows.data(), ctx.accessor<Source>(), ctx.values.has_nulls()});
      auto const outputs = cuda::tabulate_output_iterator{store_fused_minmax_sum_fn<Source, Result>{
        minimum ? minimum->mutable_view().template begin<Source>() : nullptr,
        maximum ? maximum->mutable_view().template begin<Source>() : nullptr,
        sum ? sum->mutable_view().template begin<Result>() : nullptr,
        group_valid.data()}};
      if (sum != nullptr) {
        reduce_groups(ctx.grouped, values, outputs, fused_minmax_sum<Source, Result>{}, stream, mr);
      } else {
        reduce_groups(ctx.grouped, values, outputs, fused_minmax<Source>{}, stream, mr);
      }
    }
    std::vector<std::unique_ptr<column>> results;
    column const* masked = nullptr;
    for (std::size_t i = 0; i < kinds.size(); ++i) {
      auto result = kinds[i] == aggregation::MIN   ? std::move(minimum)
                    : kinds[i] == aggregation::MAX ? std::move(maximum)
                                                   : std::move(sum);
      if (!is_intermediate[i] && ctx.values.has_nulls() && ctx.num_groups > 0) {
        if (masked == nullptr) {
          auto [null_mask, null_count] = make_mask_from_validity(
            group_valid.data(), group_valid.data() + group_valid.size(), stream, mr);
          if (null_count > 0) { result->set_null_mask(std::move(null_mask), null_count); }
          masked = result.get();
        } else if (masked->has_nulls()) {
          // Every extremum and sum of the column shares the validity of the first one.
          result->set_null_mask(
            cudf::detail::copy_bitmask(
              masked->view().null_mask(), 0, ctx.num_groups, stream, mr.get_output_mr()),
            masked->null_count());
        }
      }
      results.push_back(std::move(result));
    }
    return results;
  }

  template <typename T>
    requires(!(is_reduction_supported<T>(aggregation::SUM) &&
               is_reduction_supported<T>(aggregation::MIN) &&
               is_reduction_supported<T>(aggregation::MAX)))
  std::vector<std::unique_ptr<column>> operator()(reduction_context const&,
                                                  host_span<aggregation::Kind const>,
                                                  std::span<int8_t const>,
                                                  cuda::stream_ref,
                                                  cudf::memory_resources) const
  {
    CUDF_FAIL("Unsupported type for fused hash groupby extrema and sum");
  }
};

std::vector<std::unique_ptr<column>> compute_fused_minmax_sum(
  reduction_context const& ctx,
  host_span<aggregation::Kind const> kinds,
  std::span<int8_t const> is_intermediate,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  return type_dispatcher(
    ctx.values_type, fused_minmax_sum_fn{}, ctx, kinds, is_intermediate, stream, mr);
}

}  // namespace cudf::groupby::detail::hash

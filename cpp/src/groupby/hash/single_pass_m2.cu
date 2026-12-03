/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "grouped_reductions.cuh"
#include "single_pass_reductions.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/aggregation/algebra/monoids.cuh>
#include <cudf/detail/iterator.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/iterator>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/tuple>

namespace cudf::groupby::detail::hash {
namespace {

template <typename T>
concept count_type = cudf::is_integral_not_bool<T>() || cudf::is_floating_point<T>();

/// The leaf of M2: count, mean and M2 in double precision. A group made of one non-finite
/// value has an undefined M2.
template <typename T, count_type CountT>
using m2_leaf = algebra::moments<T, double, CountT, true>;

template <count_type T>
struct split_m2 {
  __device__ cuda::std::tuple<double, T> operator()(
    algebra::moments_state<double, T> const& state) const
  {
    return {state.m2, state.count};
  }
};

template <count_type CountT>
struct m2_dispatch {
  template <typename T>
  void operator()(reduction_context const& ctx,
                  double* m2,
                  CountT* count,
                  cuda::stream_ref stream,
                  cudf::memory_resources mr) const
  {
    if constexpr (cudf::is_numeric<T>() && !cudf::is_fixed_point<T>()) {
      // A thread folds single values into its state; collective reductions combine states.
      auto const values = cudf::detail::make_counting_transform_iterator(
        0,
        grouped_value_fn<T>{
          ctx.grouped.rows.data(), value_accessor<T>{ctx.d_values}, ctx.values.has_nulls()});
      auto const output =
        cuda::transform_output_iterator{cuda::make_zip_iterator(m2, count), split_m2<CountT>{}};
      reduce_groups(ctx.grouped, values, output, m2_leaf<T, CountT>{}, stream, mr);
    } else {
      CUDF_FAIL("Invalid source type for M2 aggregation.");
    }
  }
};

}  // namespace

std::pair<std::unique_ptr<column>, std::unique_ptr<column>> compute_m2_and_count(
  reduction_context const& ctx,
  bool m2_intermediate,
  bool count_intermediate,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  using count_type = size_type;
  // Both results are non-nullable, including zero M2/count for all-null groups.
  auto m2    = make_numeric_column(data_type{type_id::FLOAT64},
                                ctx.num_groups,
                                mask_state::UNALLOCATED,
                                stream,
                                m2_intermediate ? mr.get_temporary_mr() : mr.get_output_mr());
  auto count = make_numeric_column(data_type{cudf::type_to_id<count_type>()},
                                   ctx.num_groups,
                                   mask_state::UNALLOCATED,
                                   stream,
                                   count_intermediate ? mr.get_temporary_mr() : mr.get_output_mr());
  if (ctx.num_groups > 0) {
    type_dispatcher(ctx.values_type,
                    m2_dispatch<count_type>{},
                    ctx,
                    m2->mutable_view().begin<double>(),
                    count->mutable_view().begin<count_type>(),
                    stream,
                    mr);
  }
  return {std::move(m2), std::move(count)};
}

}  // namespace cudf::groupby::detail::hash

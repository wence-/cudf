/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "compute_single_pass_aggs.hpp"
#include "grouped_reductions.cuh"
#include "single_pass_argminmax.hpp"
#include "single_pass_reductions.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/aggregation/algebra.cuh>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction/detail/sum_overflow.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace cudf::groupby::detail::hash {

template <typename T>
value_accessor<T> reduction_context::accessor() const
{
  return value_accessor<T>{d_values};
}

/// Splits the reduced state of a product into its components. For a state with validity these
/// are the value and whether any of the reduced rows was valid, so that a nullable aggregation
/// and its null mask come out of one pass.
template <typename Product>
struct split_product_fn {
  __device__ auto operator()(typename Product::state_type const& state) const
  {
    return Product::components(state);
  }
};

/// Splits a reduced accumulator into the sum and overflow-flag children of the output struct.
template <typename DeviceType>
struct split_sum_overflow_fn {
  __device__ cuda::std::tuple<DeviceType, bool> operator()(
    cudf::reduction::detail::sum_overflow_result<DeviceType> const& accumulator) const
  {
    return {accumulator.sum, accumulator.wraps != 0};
  }
};

/// Representation used to share reduction instantiations across column types.
/// `device_storage_type_t` unwraps decimals but leaves chrono wrappers intact, so chrono columns
/// additionally use `T::rep` to reduce as their underlying integers.
template <typename T>
struct rep_type {
  using type = device_storage_type_t<T>;
};

template <cudf::concepts::chrono T>
struct rep_type<T> {
  using type = typename T::rep;
};

template <typename T>
using rep_type_t = typename rep_type<T>::type;

template <aggregation::Kind K>
struct grouped_reduction_fn {
  template <typename T>
    requires(is_reduction_supported<T>(K) &&
             (K == aggregation::SUM || K == aggregation::MEAN || K == aggregation::PRODUCT ||
              K == aggregation::SUM_OF_SQUARES || K == aggregation::MIN || K == aggregation::MAX))
  std::unique_ptr<column> operator()(reduction_context const& ctx,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr) const
  {
    using Source = rep_type_t<T>;
    using Result = rep_type_t<cudf::detail::target_type_t<T, K>>;
    // The leaf that accumulates in the result type. For MEAN it is the sum, which dividing by
    // the count finalizes later.
    using Leaf = algebra::single_leaf_t<algebra::algebra_for_t<K, Source, Result>>;

    auto result = make_fixed_width_column(cudf::detail::target_type(ctx.values_type, K),
                                          ctx.num_groups,
                                          mask_state::UNALLOCATED,
                                          stream,
                                          mr.get_output_mr());
    if (ctx.num_groups == 0) { return result; }

    auto const leaf   = Leaf{};
    auto const output = result->mutable_view().begin<Result>();
    if (!ctx.nullable) {
      // No validity is needed, so reduce the states of the rows.
      auto const states = cudf::detail::make_counting_transform_iterator(
        0,
        grouped_state_fn<Leaf>{ctx.grouped.rows.data(),
                               ctx.accessor<Source>(),
                               leaf.identity(),
                               ctx.values.has_nulls(),
                               leaf});
      reduce_groups(ctx.grouped, states, output, states_of<Leaf>{{}, leaf}, stream, mr);
      return result;
    }
    auto const values = cudf::detail::make_counting_transform_iterator(
      0,
      grouped_value_fn<Source>{
        ctx.grouped.rows.data(), ctx.accessor<Source>(), ctx.values.has_nulls()});

    // The validity of a group (any valid row) rides along with its value in one pass.
    cuda::device_buffer<bool> group_valid(
      stream, mr.get_temporary_mr(), ctx.num_groups, cuda::no_init);
    auto const outputs =
      cuda::transform_output_iterator{cuda::make_zip_iterator(output, group_valid.data()),
                                      split_product_fn<algebra::with_validity<Leaf>>{}};
    reduce_groups(
      ctx.grouped, values, outputs, algebra::with_validity<Leaf>{{leaf, {}}}, stream, mr);
    auto [null_mask, null_count] = make_mask_from_validity(
      group_valid.data(), group_valid.data() + group_valid.size(), stream, mr);
    result->set_null_mask(std::move(null_mask), null_count);
    return result;
  }

  template <typename T>
    requires(is_reduction_supported<T>(K) && K == aggregation::SUM_OVERFLOW)
  std::unique_ptr<column> operator()(reduction_context const& ctx,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr) const
  {
    using Source = rep_type_t<T>;
    using Leaf   = algebra::sum_overflow<Source>;

    auto sum_child = make_fixed_width_column(
      ctx.values_type, ctx.num_groups, mask_state::UNALLOCATED, stream, mr.get_output_mr());
    auto overflow_child = make_fixed_width_column(data_type{type_id::BOOL8},
                                                  ctx.num_groups,
                                                  mask_state::UNALLOCATED,
                                                  stream,
                                                  mr.get_output_mr());
    auto null_mask = cudf::create_null_mask(0, mask_state::UNALLOCATED, stream, mr.get_output_mr());
    size_type null_count{0};
    if (ctx.num_groups > 0) {
      auto const leaf   = Leaf{};
      auto const values = cudf::detail::make_counting_transform_iterator(
        0,
        grouped_value_fn<Source>{
          ctx.grouped.rows.data(), ctx.accessor<Source>(), ctx.values.has_nulls()});
      if (ctx.nullable) {
        null_mask =
          cudf::create_null_mask(ctx.num_groups, mask_state::ALL_VALID, stream, mr.get_output_mr());
        auto const mask   = null_mask.data();
        auto const output = cuda::tabulate_output_iterator{
          [sums      = sum_child->mutable_view().begin<Source>(),
           overflows = overflow_child->mutable_view().begin<bool>(),
           mask] __device__(cuda::std::ptrdiff_t group,
                            typename algebra::with_validity<Leaf>::state_type const& result) {
            auto const [sum, valid] = algebra::with_validity<Leaf>::components(result);
            sums[group]             = sum.sum;
            overflows[group]        = sum.wraps != 0;
            if (!valid) { cudf::clear_bit(mask, static_cast<size_type>(group)); }
          }};
        reduce_groups(
          ctx.grouped, values, output, algebra::with_validity<Leaf>{{leaf, {}}}, stream, mr);
        null_count = count_group_nulls(mask, ctx.num_groups, stream, mr);
      } else {
        auto const children = cuda::transform_output_iterator{
          cuda::make_zip_iterator(sum_child->mutable_view().begin<Source>(),
                                  overflow_child->mutable_view().begin<bool>()),
          split_sum_overflow_fn<Source>{}};
        reduce_groups(ctx.grouped, values, children, leaf, stream, mr);
      }
    }

    std::vector<std::unique_ptr<column>> children;
    children.push_back(std::move(sum_child));
    children.push_back(std::move(overflow_child));
    return create_structs_hierarchy(ctx.num_groups,
                                    std::move(children),
                                    null_count,
                                    std::move(null_mask),
                                    stream,
                                    mr.get_output_mr());
  }

  template <typename T>
    requires(!is_reduction_supported<T>(K))
  std::unique_ptr<column> operator()(reduction_context const&,
                                     cuda::stream_ref,
                                     cudf::memory_resources) const
  {
    CUDF_FAIL("Unsupported type for hash groupby aggregation");
  }
};

/// Prepares compatible columns together, retaining each output's allocation resource.
template <aggregation::Kind K>
struct grouped_reductions_fn {
  template <typename T>
    requires(is_reduction_supported<T>(K))
  std::vector<std::unique_ptr<column>> operator()(host_span<reduction_context const> contexts,
                                                  std::span<int8_t const> is_intermediate,
                                                  cuda::stream_ref stream,
                                                  cudf::memory_resources mr) const
  {
    using Source = rep_type_t<T>;
    using Result = rep_type_t<cudf::detail::target_type_t<T, K>>;
    // The leaf that accumulates in the result type. For MEAN it is the sum.
    using Leaf             = algebra::single_leaf_t<algebra::algebra_for_t<K, Source, Result>>;
    auto const& first      = contexts.front();
    auto const num_columns = static_cast<size_type>(contexts.size());
    auto const temp_mr     = mr.get_temporary_mr();
    auto const leaf        = Leaf{};
    std::vector<std::unique_ptr<column>> results;
    results.reserve(num_columns);
    for (size_type i = 0; i < num_columns; ++i) {
      results.push_back(
        make_fixed_width_column(cudf::detail::target_type(contexts[i].values_type, K),
                                first.num_groups,
                                mask_state::UNALLOCATED,
                                stream,
                                is_intermediate[i] ? temp_mr : mr.get_output_mr()));
    }
    if (first.num_groups == 0) { return results; }

    auto const reduce = [&]<bool Nullable>() {
      // Without validity to produce, reduce the states of the rows.
      using ValueFn =
        cuda::std::conditional_t<Nullable, grouped_value_fn<Source>, grouped_state_fn<Leaf>>;
      auto const make_values = [&](reduction_context const& ctx) {
        if constexpr (Nullable) {
          return cudf::detail::make_counting_transform_iterator(
            0, ValueFn{ctx.grouped.rows.data(), ctx.accessor<Source>(), ctx.values.has_nulls()});
        } else {
          return cudf::detail::make_counting_transform_iterator(0,
                                                                ValueFn{ctx.grouped.rows.data(),
                                                                        ctx.accessor<Source>(),
                                                                        leaf.identity(),
                                                                        ctx.values.has_nulls(),
                                                                        leaf});
        }
      };
      using ValueIterator =
        decltype(cudf::detail::make_counting_transform_iterator(0, std::declval<ValueFn>()));
      auto const make_output = [](Result* data, bool* validity) {
        if constexpr (Nullable) {
          return cuda::transform_output_iterator{cuda::make_zip_iterator(data, validity),
                                                 split_product_fn<algebra::with_validity<Leaf>>{}};
        } else {
          return data;
        }
      };
      using OutputIterator = decltype(make_output(nullptr, nullptr));
      using Descriptor     = column_reduction<ValueIterator, OutputIterator>;
      static_assert(cuda::std::is_trivially_copyable_v<Descriptor>);
      auto columns = cudf::detail::make_empty_host_vector<Descriptor>(num_columns, stream);
      cuda::device_buffer<bool> group_valid(
        stream,
        temp_mr,
        Nullable ? static_cast<std::size_t>(num_columns) * first.num_groups : 0,
        cuda::no_init);
      for (size_type i = 0; i < num_columns; ++i) {
        auto const& ctx   = contexts[i];
        auto const values = make_values(ctx);
        auto* validity =
          Nullable ? group_valid.data() + static_cast<std::size_t>(i) * first.num_groups : nullptr;
        columns.push_back(
          {values, make_output(results[i]->mutable_view().template begin<Result>(), validity)});
      }
      cuda::device_buffer<Descriptor> device_columns(
        stream, temp_mr, columns.size(), cuda::no_init);
      cudf::detail::cuda_memcpy(
        device_span<Descriptor>{device_columns.data(), device_columns.size()},
        host_span<Descriptor const>{columns},
        stream);
      auto const columns_leaf = [&] {
        if constexpr (Nullable) {
          return algebra::with_validity<Leaf>{{leaf, {}}};
        } else {
          return states_of<Leaf>{{}, leaf};
        }
      }();
      reduce_group_columns(first.grouped,
                           reduction_columns{device_columns.data(), num_columns},
                           columns_leaf,
                           stream,
                           mr);
      if constexpr (Nullable) {
        for (size_type i = 0; i < num_columns; ++i) {
          auto const begin = group_valid.data() + static_cast<std::size_t>(i) * first.num_groups;
          auto const resources = is_intermediate[i] ? mr.as_temporary() : mr;
          auto [mask, null_count] =
            make_mask_from_validity(begin, begin + first.num_groups, stream, resources);
          results[i]->set_null_mask(std::move(mask), null_count);
        }
      }
    };
    if (first.nullable) {
      reduce.template operator()<true>();
    } else {
      reduce.template operator()<false>();
    }
    return results;
  }

  template <typename T>
  std::vector<std::unique_ptr<column>> operator()(host_span<reduction_context const>,
                                                  std::span<int8_t const>,
                                                  cuda::stream_ref,
                                                  cudf::memory_resources) const
  {
    CUDF_FAIL("Unsupported type for batched hash groupby aggregation");
  }
};

template <aggregation::Kind K>
std::vector<std::unique_ptr<column>> compute_reductions(host_span<reduction_context const> contexts,
                                                        std::span<int8_t const> is_intermediate,
                                                        cuda::stream_ref stream,
                                                        cudf::memory_resources mr)
{
  return type_dispatcher(contexts.front().values_type,
                         grouped_reductions_fn<K>{},
                         contexts,
                         is_intermediate,
                         stream,
                         mr);
}

template <aggregation::Kind K>
std::unique_ptr<column> compute_reduction(reduction_context const& ctx,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  if constexpr (K == aggregation::ARGMIN || K == aggregation::ARGMAX) {
    return compute_argminmax(ctx, K == aggregation::ARGMIN, stream, mr);
  } else {
    return type_dispatcher(ctx.values_type, grouped_reduction_fn<K>{}, ctx, stream, mr);
  }
}

}  // namespace cudf::groupby::detail::hash

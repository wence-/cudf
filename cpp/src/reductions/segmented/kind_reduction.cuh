/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "compound.cuh"
#include "simple.cuh"

#include <cudf/detail/aggregation/algebra/kinds.cuh>
#include <cudf/detail/unary.hpp>
#include <cudf/reduction/detail/segmented_reduction_functions.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/std/concepts>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <functional>
#include <optional>
#include <stdexcept>
#include <type_traits>

/**
 * @file kind_reduction.cuh
 * @brief The definition of `segmented_reduce_kind`: the reduction of the segments of a
 * column with an aggregation kind, written once over the kind's struct in
 * `cudf::detail::algebra`.
 *
 * The translation unit of a kind includes this file and instantiates
 * `segmented_reduce_kind` for the kind. Nothing here names a kind.
 */

namespace cudf::reduction::detail {

/**
 * @brief Whether kind `K` over `Source` elements can accumulate in `int64_t` and `double`
 * states (to widen before casting to the requested output type).
 */
template <aggregation::Kind K, typename Source>
concept widens_in_arithmetic_state =
  algebra::supported_leaf<K, Source, int64_t> and algebra::supported_leaf<K, Source, double>;

/**
 * @brief The columns that kind `K` reduces by other means than its struct in the algebra
 *
 * `segmented_reduce_kind<K>` calls `reduce` first, and reduces the column itself only if
 * that returns no column. A kind with such columns (string columns for MIN and MAX)
 * specialises this in its translation unit, before it instantiates
 * `segmented_reduce_kind<K>`.
 */
template <aggregation::Kind K>
struct segmented_reduce_special_case {
  static std::unique_ptr<column> reduce(column_view const&,
                                        device_span<size_type const>,
                                        data_type,
                                        null_policy,
                                        std::optional<std::reference_wrapper<scalar const>>,
                                        segmented_reduce_aggregation const&,
                                        cuda::stream_ref,
                                        cudf::memory_resources const&)
  {
    return nullptr;
  }
};

/// Reduces the segments of a column with kind `K`. Dispatched on the column type.
template <aggregation::Kind K>
struct segmented_kind_reduction_fn {
  column_view const& col;
  device_span<size_type const> offsets;
  data_type output_dtype;
  null_policy null_handling;
  std::optional<std::reference_wrapper<scalar const>> init;
  segmented_reduce_aggregation const& agg;
  cuda::stream_ref stream;
  cudf::memory_resources mr;

  /// Reduces with the leaf of `K` that accumulates in `State`
  template <typename ElementType, typename State>
  [[nodiscard]] std::unique_ptr<column> reduce_leaf() const
  {
    return simple::detail::simple_segmented_reduction<
      algebra::algebra_for_t<K, ElementType, State>>(col, offsets, null_handling, init, stream, mr);
  }

  /// Reduces to results of the requested type, which is neither the column type nor one to
  /// cast accumulated states to. Dispatched on the requested type.
  template <typename ElementType>
  struct result_type_fn {
    segmented_kind_reduction_fn const& self;

    template <typename ResultType>
    [[nodiscard]] std::unique_ptr<column> operator()() const
    {
      if constexpr (cudf::concepts::arithmetic<ResultType> and
                    algebra::supported_leaf<K, ElementType, ResultType>) {
        return self.template reduce_leaf<ElementType, ResultType>();
      } else if constexpr (algebra::supported<K, ElementType, ResultType> and
                           not algebra::supported_leaf<K, ElementType, ResultType> and
                           (cuda::std::floating_point<ResultType> or
                            (cudf::concepts::duration<ElementType> and
                             cuda::std::same_as<ElementType, ResultType>))) {
        // An aggregation that finalizes its state is reduced to floating-point results,
        // or to the input duration type for duration MEAN.
        auto const aggregation =
          algebra::from_request<algebra::algebra_for_t<K, ElementType, ResultType>>(self.agg);
        if constexpr (requires { aggregation.ddof; }) {
          CUDF_EXPECTS(aggregation.ddof >= 0, "ddof must be non-negative", std::domain_error);
        }
        return compound::detail::compound_segmented_reduction(
          self.col, self.offsets, self.null_handling, aggregation, self.stream, self.mr);
      } else {
        CUDF_FAIL("Unsupported output data type");
      }
    }
  };

  template <typename ElementType>
  [[nodiscard]] std::unique_ptr<column> operator()() const
  {
    if constexpr (not cudf::is_fixed_width<ElementType>()) {
      CUDF_FAIL("Reduction operator not supported for this type");
    } else if constexpr (cudf::is_fixed_point<ElementType>()) {
      using Rep = device_storage_type_t<ElementType>;
      if constexpr (algebra::supported_leaf<K, Rep, Rep> and
                    algebra::supported_leaf<K, double, double>) {
        CUDF_EXPECTS(output_dtype == col.type(), "Output type must be same as input column type.");
        return simple::detail::fixed_point_segmented_reduction<ElementType, K>(
          col, offsets, null_handling, init, stream, mr);
      } else {
        CUDF_FAIL("Reduction operator not supported for this type");
      }
    } else if constexpr (not algebra::supported_for<K, ElementType>) {
      CUDF_FAIL("Reduction operator not supported for this type");
    } else {
      if constexpr (algebra::supported_leaf<K, ElementType, ElementType>) {
        if (output_dtype.id() == cudf::type_to_id<ElementType>()) {
          return reduce_leaf<ElementType, ElementType>();
        }
      }
      if constexpr (cudf::concepts::arithmetic<ElementType> and
                    widens_in_arithmetic_state<K, ElementType>) {
        // Accumulate in the widest type of the elements' family, then cast to the output type.
        using Wide  = std::conditional_t<cuda::std::is_integral_v<ElementType>, int64_t, double>;
        auto result = reduce_leaf<ElementType, Wide>();
        if (output_dtype == result->type()) { return result; }
        return cudf::detail::cast(*result, output_dtype, stream, mr);
      } else {
        return cudf::type_dispatcher(output_dtype, result_type_fn<ElementType>{*this});
      }
    }
  }
};

template <aggregation::Kind K>
std::unique_ptr<column> segmented_reduce_kind(
  column_view const& col,
  device_span<size_type const> offsets,
  data_type output_dtype,
  null_policy null_handling,
  std::optional<std::reference_wrapper<scalar const>> init,
  segmented_reduce_aggregation const& agg,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  if (auto result = segmented_reduce_special_case<K>::reduce(
        col, offsets, output_dtype, null_handling, init, agg, stream, mr)) {
    return result;
  }
  return cudf::type_dispatcher(col.type(),
                               segmented_kind_reduction_fn<K>{
                                 col, offsets, output_dtype, null_handling, init, agg, stream, mr});
}

}  // namespace cudf::reduction::detail

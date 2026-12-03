/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "compound.cuh"
#include "simple.cuh"

#include <cudf/detail/aggregation/algebra/kinds.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/reduction/detail/reduction_functions.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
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
 * @brief The definition of `reduce_kind`: the reduction of a column with an aggregation
 * kind, written once over the kind's struct in `cudf::detail::algebra`.
 *
 * The translation unit of a kind includes this file and instantiates `reduce_kind` for
 * the kind. A kind is then defined by its struct and its entry in `algebra_for`; nothing
 * here names a kind.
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
 * `reduce_kind<K>` calls `reduce` first, and reduces the column itself only if that
 * returns no scalar. A kind with such columns (nested columns for MIN and MAX, which
 * reduce row indices) specialises this in its translation unit, before it
 * instantiates `reduce_kind<K>`.
 */
template <aggregation::Kind K>
struct reduce_special_case {
  static std::unique_ptr<scalar> reduce(column_view const&,
                                        data_type,
                                        std::optional<std::reference_wrapper<scalar const>>,
                                        reduce_aggregation const&,
                                        cuda::stream_ref,
                                        cudf::memory_resources const&)
  {
    return nullptr;
  }
};

/// Reduces a column with kind `K`. Dispatched on the element type of the column.
template <aggregation::Kind K>
struct kind_reduction_fn {
  column_view const& col;
  data_type element_type;
  data_type output_dtype;
  std::optional<std::reference_wrapper<scalar const>> init;
  reduce_aggregation const& agg;
  cuda::stream_ref stream;
  cudf::memory_resources mr;

  /// Reduces with the leaf of `K` that accumulates in `State`
  template <typename ElementType, typename State>
  [[nodiscard]] std::unique_ptr<scalar> reduce_leaf() const
  {
    using Leaf = algebra::algebra_for_t<K, ElementType, State>;
    return simple::detail::simple_reduction(
      col, init, algebra::from_request<Leaf>(agg), stream, mr);
  }

  /// Reduces to a result of the requested type, which is neither the element type nor one
  /// to cast an accumulated state to. Dispatched on the requested type.
  template <typename ElementType>
  struct result_type_fn {
    kind_reduction_fn const& self;

    template <typename ResultType>
    [[nodiscard]] std::unique_ptr<scalar> operator()() const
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
        return compound::detail::compound_reduction(
          self.col, self.output_dtype, aggregation, self.stream, self.mr);
      } else {
        CUDF_FAIL("Unsupported output data type");
      }
    }
  };

  template <typename ElementType>
  [[nodiscard]] std::unique_ptr<scalar> operator()() const
  {
    if constexpr (cudf::is_fixed_point<ElementType>()) {
      using Rep = device_storage_type_t<ElementType>;
      if constexpr (algebra::supported_leaf<K, Rep, Rep> and
                    algebra::supported_leaf<K, double, double>) {
        CUDF_EXPECTS(output_dtype == element_type,
                     "Output type must be same as input column type.");
        return simple::detail::fixed_point_reduction<ElementType, K>(col, init, stream, mr);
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
        using Wide = std::conditional_t<cuda::std::is_integral_v<ElementType>, int64_t, double>;
        auto const result = reduce_leaf<ElementType, Wide>();
        return cudf::type_dispatcher(output_dtype,
                                     simple::detail::cast_numeric_scalar_fn<Wide>{},
                                     static_cast<numeric_scalar<Wide>*>(result.get()),
                                     stream,
                                     mr);
      } else {
        return cudf::type_dispatcher(output_dtype, result_type_fn<ElementType>{*this});
      }
    }
  }
};

template <aggregation::Kind K>
std::unique_ptr<scalar> reduce_kind(column_view const& col,
                                    data_type output_dtype,
                                    std::optional<std::reference_wrapper<scalar const>> init,
                                    reduce_aggregation const& agg,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr)
{
  if (auto result = reduce_special_case<K>::reduce(col, output_dtype, init, agg, stream, mr)) {
    return result;
  }
  // No element to reduce: a null of the output type
  if (col.size() == col.null_count()) {
    return cudf::is_nested(output_dtype)
             ? make_empty_scalar_like(col, stream, mr)
             : make_default_constructed_scalar(output_dtype, stream, mr);
  }
  auto const element_type =
    cudf::is_dictionary(col.type()) ? dictionary_column_view(col).keys().type() : col.type();
  return cudf::type_dispatcher(
    element_type, kind_reduction_fn<K>{col, element_type, output_dtype, init, agg, stream, mr});
}

}  // namespace cudf::reduction::detail

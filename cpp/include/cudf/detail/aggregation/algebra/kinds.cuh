/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file
 * @brief Aggregations and the `algebra_for` kind map of libcudf's aggregation state algebra.
 */

#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/aggregation/algebra/concepts.cuh>
#include <cudf/detail/aggregation/algebra/monoids.cuh>

#include <cuda/std/cmath>
#include <cuda/std/concepts>

namespace cudf::detail::algebra {

/// MEAN
template <typename Source, typename Result>
  requires device_operator_for<DeviceSum, Source, Result> and
           requires(Result const& sum, size_type count) { static_cast<Result>(sum / count); }
struct mean {
  using leaves      = leaf_list<sum<Source, Result>>;
  using result_type = Result;

  CUDF_HOST_DEVICE constexpr result_type finalize(Result const& sum, size_type valid_count) const
  {
    return static_cast<result_type>(sum / valid_count);
  }
};

/// VARIANCE
template <typename Source, cuda::std::floating_point Result>
  requires requires { typename moments<Source, Result>; }
struct variance {
  using leaves      = leaf_list<moments<Source, Result>>;
  using result_type = Result;

  size_type ddof;  ///< Delta degrees of freedom: the divisor is `count - ddof`

  static variance from(cudf::aggregation const& request)
  {
    return {dynamic_cast<var_aggregation const&>(request)._ddof};
  }

  CUDF_HOST_DEVICE constexpr result_type finalize(moments_state<Result> const& state) const
  {
    return state.m2 / (state.count - ddof);
  }

  CUDF_HOST_DEVICE constexpr bool is_valid(size_type valid_count) const
  {
    return valid_count > 0 and valid_count > ddof;
  }
};

/// STD
template <typename Source, cuda::std::floating_point Result>
  requires requires { typename moments<Source, Result>; }
struct standard_deviation {
  using leaves      = leaf_list<moments<Source, Result>>;
  using result_type = Result;

  size_type ddof;  ///< Delta degrees of freedom: the divisor is `count - ddof`

  static standard_deviation from(cudf::aggregation const& request)
  {
    return {dynamic_cast<std_aggregation const&>(request)._ddof};
  }

  CUDF_HOST_DEVICE result_type finalize(moments_state<Result> const& state) const
  {
    return static_cast<Result>(cuda::std::sqrt(variance<Source, Result>{ddof}.finalize(state)));
  }

  CUDF_HOST_DEVICE constexpr bool is_valid(size_type valid_count) const
  {
    return variance<Source, Result>{ddof}.is_valid(valid_count);
  }
};

// ---------------------------------------------------------------------------------------
// The map from aggregation kinds

/**
 * @brief The struct for an aggregation kind over `Source` elements, accumulated in
 * `State`.
 *
 * `State` is the state of the leaf for the aggregations that are their own leaf, and the
 * result type for the others. Where a kind leaves it open a consumer chooses it:
 * whole-column reduce accumulates a sum in the requested output type, a scan in the
 * source type. MIN and MAX select an element, so their state is the source type, as
 * is that of the bitwise kinds, and ANY and ALL combine `bool`.
 *
 * There is no member `type` when the combination is not supported; `supported` tests for
 * that.
 */
template <cudf::aggregation::Kind K, typename Source, typename State>
struct algebra_for;

namespace impl {
// Has a member `type` only if `Algebra<Source, State>` satisfies the constraints of `Algebra`.
template <template <typename, typename> typename Algebra, typename Source, typename State>
struct instance_of {};

template <template <typename, typename> typename Algebra, typename Source, typename State>
  requires requires { typename Algebra<Source, State>; }
struct instance_of<Algebra, Source, State> {
  using type = Algebra<Source, State>;
};
}  // namespace impl

// clang-format off
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::SUM, Source, State> : impl::instance_of<sum, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::PRODUCT, Source, State> : impl::instance_of<product, Source, State> {};
template <typename Source, cuda::std::same_as<Source> State>
struct algebra_for<cudf::aggregation::MIN, Source, State> : impl::instance_of<min, Source, State> {};
template <typename Source, cuda::std::same_as<Source> State>
struct algebra_for<cudf::aggregation::MAX, Source, State> : impl::instance_of<max, Source, State> {};
template <typename Source, cuda::std::same_as<bool> State>
struct algebra_for<cudf::aggregation::ANY, Source, State> : impl::instance_of<max, Source, State> {};
template <typename Source, cuda::std::same_as<bool> State>
struct algebra_for<cudf::aggregation::ALL, Source, State> : impl::instance_of<min, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::SUM_OF_SQUARES, Source, State> : impl::instance_of<sum_of_squares, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::MEAN, Source, State> : impl::instance_of<mean, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::VARIANCE, Source, State> : impl::instance_of<variance, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::STD, Source, State> : impl::instance_of<standard_deviation, Source, State> {};
template <typename Source, cuda::std::same_as<Source> State>
struct algebra_for<cudf::aggregation::BITWISE_AGG, Source, State> : impl::instance_of<bitwise, Source, State> {};
// clang-format on

template <cudf::aggregation::Kind K, typename Source, typename State>
using algebra_for_t = typename algebra_for<K, Source, State>::type;

/**
 * @brief Whether aggregation kind `K` is defined for `Source` elements accumulated in
 * `State`.
 */
template <cudf::aggregation::Kind K, typename Source, typename State>
concept supported = requires { typename algebra_for<K, Source, State>::type; };

/// Whether aggregation kind `K` over `Source` elements is a leaf with state `State`: its
/// result is its state.
template <cudf::aggregation::Kind K, typename Source, typename State>
concept supported_leaf =
  supported<K, Source, State> and finalizes_to_state<algebra_for_t<K, Source, State>>;

/// Whether aggregation kind `K` is defined for `Source` elements in at least one standard state
/// type (the source type itself, `bool`, or `double`).
template <cudf::aggregation::Kind K, typename Source>
concept supported_for =
  supported<K, Source, Source> or supported<K, Source, bool> or supported<K, Source, double>;

/// Whether aggregation kind `K` has an entry in `algebra_for`.
template <cudf::aggregation::Kind K>
concept has_algebra = supported_for<K, int32_t>;

/// Whether aggregation kind `K` is a leaf (result equals state) in `algebra_for`.
template <cudf::aggregation::Kind K>
concept is_leaf_kind = supported_leaf<K, int32_t, int32_t> or supported_leaf<K, int32_t, bool>;

}  // namespace cudf::detail::algebra

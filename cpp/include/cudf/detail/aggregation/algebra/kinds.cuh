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
#include <cudf/utilities/concepts.hpp>

#include <cuda/std/cmath>
#include <cuda/std/concepts>
#include <cuda/std/type_traits>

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

namespace impl {
/// A leaf kind whose state type is chosen by the consumer (defaulting to `Source`).
template <template <typename, typename> typename Leaf, bool FixedPoint = false>
struct open_leaf_kind {
  static constexpr bool is_leaf              = true;
  static constexpr bool supports_fixed_point = FixedPoint;

  template <typename Source>
  using default_state = Source;

  template <typename Source, typename State>
  using algebra_type = Leaf<Source, State>;
};

/// A leaf kind whose state type is fixed to `Source`.
template <template <typename, typename> typename Leaf, bool FixedPoint = false>
struct same_state_leaf_kind {
  static constexpr bool is_leaf              = true;
  static constexpr bool supports_fixed_point = FixedPoint;

  template <typename Source>
  using default_state = Source;

  template <typename Source, cuda::std::same_as<Source> State>
  using algebra_type = Leaf<Source, State>;
};

/// A leaf kind whose state type is fixed to `FixedState` regardless of `Source`.
template <template <typename, typename> typename Leaf, typename FixedState>
struct fixed_state_leaf_kind {
  static constexpr bool is_leaf              = true;
  static constexpr bool supports_fixed_point = false;

  template <typename Source>
  using default_state = FixedState;

  template <typename Source, cuda::std::same_as<FixedState> State>
  using algebra_type = Leaf<Source, State>;
};

/// A compound aggregation kind that finalizes its leaf state to a result.
template <template <typename, typename> typename Aggregation,
          template <typename> typename DefaultResult>
struct compound_kind {
  static constexpr bool is_leaf              = false;
  static constexpr bool supports_fixed_point = false;

  template <typename Source>
  using default_state = DefaultResult<Source>;

  template <typename Source, typename State>
  using algebra_type = Aggregation<Source, State>;
};

template <typename Source>
using floating_result = double;

template <typename Source>
using mean_result = cuda::std::conditional_t<cudf::concepts::duration<Source>, Source, double>;
}  // namespace impl

/**
 * @brief Descriptor for an aggregation kind in the state algebra.
 *
 * Specialized once per algebra-backed `cudf::aggregation::Kind`. `algebra_for`, `has_algebra`,
 * `is_leaf_kind`, `supports_fixed_point`, and `supported_for` are all derived from this table.
 */
template <cudf::aggregation::Kind K>
struct kind_traits {};

// clang-format off
template <> struct kind_traits<cudf::aggregation::SUM>            : impl::open_leaf_kind<sum, true> {};
template <> struct kind_traits<cudf::aggregation::PRODUCT>        : impl::open_leaf_kind<product, true> {};
template <> struct kind_traits<cudf::aggregation::MIN>            : impl::same_state_leaf_kind<min, true> {};
template <> struct kind_traits<cudf::aggregation::MAX>            : impl::same_state_leaf_kind<max, true> {};
template <> struct kind_traits<cudf::aggregation::ANY>            : impl::fixed_state_leaf_kind<max, bool> {};
template <> struct kind_traits<cudf::aggregation::ALL>            : impl::fixed_state_leaf_kind<min, bool> {};
template <> struct kind_traits<cudf::aggregation::SUM_OF_SQUARES> : impl::open_leaf_kind<sum_of_squares, true> {};
template <> struct kind_traits<cudf::aggregation::MEAN>           : impl::compound_kind<mean, impl::mean_result> {};
template <> struct kind_traits<cudf::aggregation::VARIANCE>       : impl::compound_kind<variance, impl::floating_result> {};
template <> struct kind_traits<cudf::aggregation::STD>            : impl::compound_kind<standard_deviation, impl::floating_result> {};
template <> struct kind_traits<cudf::aggregation::BITWISE_AGG>    : impl::same_state_leaf_kind<bitwise, false> {};
// clang-format on

/// Whether aggregation kind `K` has an entry in `kind_traits`.
template <cudf::aggregation::Kind K>
concept has_algebra = requires { kind_traits<K>::is_leaf; };

/// Whether aggregation kind `K` is a leaf (result equals state) in the algebra.
template <cudf::aggregation::Kind K>
concept is_leaf_kind = has_algebra<K> and kind_traits<K>::is_leaf;

/// Whether aggregation kind `K` supports fixed-point inputs (accumulated via their storage type).
template <cudf::aggregation::Kind K>
concept supports_fixed_point = has_algebra<K> and kind_traits<K>::supports_fixed_point;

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
struct algebra_for {};

template <cudf::aggregation::Kind K, typename Source, typename State>
  requires has_algebra<K> and
           requires { typename kind_traits<K>::template algebra_type<Source, State>; }
struct algebra_for<K, Source, State> {
  using type = typename kind_traits<K>::template algebra_type<Source, State>;
};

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

/// Whether aggregation kind `K` is defined for `Source` elements in its default state type.
template <cudf::aggregation::Kind K, typename Source>
concept supported_for =
  has_algebra<K> and supported<K, Source, typename kind_traits<K>::template default_state<Source>>;

}  // namespace cudf::detail::algebra

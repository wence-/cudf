/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file
 * @brief The state algebra shared by libcudf's aggregation paths.
 *
 * The algebra is modeled by two concepts: *leaves* (`monoid`) and *aggregations*
 * (`aggregation`).
 *
 * A *leaf* is a monoid over the elements of a column.
 *
 * @code{.cpp}
 * struct some_leaf {
 *   using value_type = ...;  // The type of the column elements
 *   // The type of the aggregated state. Must be trivially copyable and fixed size.
 *   using state_type = ...;
 *
 *   // Whether `combine(a, b) == combine(b, a)`.
 *   static constexpr bool commutative = ...;
 *
 *   state_type identity() const;  // The monoid's identity element.
 *   state_type lift(value_type const&) const;  // Function to turn a value into state.
 *   // An associative binary operator combining two states.
 *   state_type combine(state_type const&, state_type const&) const;
 * };
 * @endcode
 *
 * An *aggregation* is a request for an output. It consists of some non-zero number of
 * unique *leaves* that are combined to provide the final aggregation.
 *
 * @code{.cpp}
 * struct some_aggregation {
 *   using leaves      = leaf_list<...>;
 *   using result_type = ...;  // type of the resulting aggregation
 *
 *   // Projection from the state to the aggregation. Either form can be provided, the
 *   // second is for aggregations that read the number of valid elements. The consumer
 *   // supplies this using whichever route it has.
 *   result_type finalize(state_type const&) const;
 *   result_type finalize(state_type const&, size_type valid_count) const;
 *
 *   // Optional. Whether the result is valid. Defaults to `valid_count > 0`.
 *   bool is_valid(size_type valid_count) const;
 * };
 * @endcode
 *
 * Every leaf is also an aggregation, with itself as its only leaf and its state as its result.
 *
 * Members are non-static so that a leaf can close over a column, and an aggregation over
 * its parameters. Consumers call the free functions `finalize` and `is_valid` rather than
 * the members, so that the defaults apply.
 *
 * A null element lifts to the identity (`lift_fn`). The validity of a result is not part
 * of the state: it follows from the valid count, through `is_valid`.
 */

#include <cudf/aggregation.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/utilities/device_operators.cuh>
#include <cudf/types.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda/std/cmath>
#include <cuda/std/concepts>
#include <cuda/std/limits>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <nv/target>

namespace cudf::detail::algebra {

/**
 * @brief The leaves of an aggregation.
 */
template <typename... Leaves>
struct leaf_list {};

namespace impl {
template <typename Aggregation>
struct leaves_of {
  using type = leaf_list<Aggregation>;
};

template <typename Aggregation>
  requires requires { typename Aggregation::leaves; }
struct leaves_of<Aggregation> {
  using type = typename Aggregation::leaves;
};

template <typename Leaves>
struct single_leaf;

template <typename Leaf>
struct single_leaf<leaf_list<Leaf>> {
  using type = Leaf;
};
}  // namespace impl

/**
 * @brief The leaves of `Aggregation`: its `leaves` member, or itself if it is a leaf.
 */
template <typename Aggregation>
using leaves_t = typename impl::leaves_of<Aggregation>::type;

/**
 * @brief The leaf of an aggregation that has exactly one.
 */
template <typename Aggregation>
using single_leaf_t = typename impl::single_leaf<leaves_t<Aggregation>>::type;

/**
 * @brief A monoid over the elements of a column.
 */
template <typename Leaf>
concept monoid = requires(Leaf const& leaf,
                          typename Leaf::value_type const& value,
                          typename Leaf::state_type const& state) {
  { Leaf::commutative } -> cuda::std::convertible_to<bool>;
  { leaf.identity() } -> cuda::std::convertible_to<typename Leaf::state_type>;
  { leaf.lift(value) } -> cuda::std::convertible_to<typename Leaf::state_type>;
  { leaf.combine(state, state) } -> cuda::std::convertible_to<typename Leaf::state_type>;
};

/**
 * @brief A monoid that reduce-shaped consumers accept: they fold over a permutation of
 * the input.
 */
template <typename Leaf>
concept commutative_monoid = monoid<Leaf> and Leaf::commutative;

/**
 * @brief The result of an aggregation, from the state of its leaf.
 *
 * @param aggregation The aggregation
 * @param state The combined state of the aggregation's leaf
 * @param valid_count The number of valid elements that were combined into `state`
 */
template <typename Aggregation, typename State>
CUDF_HOST_DEVICE constexpr auto finalize(Aggregation const& aggregation,
                                         State const& state,
                                         size_type valid_count)
{
  if constexpr (requires { aggregation.finalize(state, valid_count); }) {
    return aggregation.finalize(state, valid_count);
  } else if constexpr (requires { aggregation.finalize(state); }) {
    return aggregation.finalize(state);
  } else {
    return state;
  }
}

/**
 * @brief Whether the result of an aggregation over `valid_count` valid elements is valid.
 */
template <typename Aggregation>
CUDF_HOST_DEVICE constexpr bool is_valid(Aggregation const& aggregation, size_type valid_count)
{
  if constexpr (requires { aggregation.is_valid(valid_count); }) {
    return aggregation.is_valid(valid_count);
  } else {
    return valid_count > 0;
  }
}

namespace impl {
template <typename Aggregation>
struct result_of {
  using type = typename Aggregation::state_type;
};

template <typename Aggregation>
  requires requires { typename Aggregation::result_type; }
struct result_of<Aggregation> {
  using type = typename Aggregation::result_type;
};
}  // namespace impl

/**
 * @brief The result type of `Aggregation`: its `result_type` member, or its state if it is
 * a leaf.
 */
template <typename Aggregation>
using result_t = typename impl::result_of<Aggregation>::type;

/**
 * @brief An aggregation: a leaf, and a projection from the state of that leaf (and the
 * number of valid elements combined into it) to a result that may be null.
 *
 * Every leaf is an aggregation. No aggregation has more than one leaf yet, so this
 * requires exactly one.
 */
template <typename Aggregation>
concept aggregation =
  requires {
    typename single_leaf_t<Aggregation>;
    typename result_t<Aggregation>;
  } and monoid<single_leaf_t<Aggregation>> and
  requires(Aggregation const& agg,
           typename single_leaf_t<Aggregation>::state_type const& state,
           size_type valid_count) {
    { finalize(agg, state, valid_count) } -> cuda::std::convertible_to<result_t<Aggregation>>;
    { is_valid(agg, valid_count) } -> cuda::std::same_as<bool>;
  };

/**
 * @brief An aggregation whose result is the state of its leaf, unchanged: one without a
 * `finalize` member.
 */
template <typename Aggregation>
concept finalizes_to_state =
  aggregation<Aggregation> and
  not requires(Aggregation const& agg,
               typename single_leaf_t<Aggregation>::state_type const& state,
               size_type valid_count) { agg.finalize(state, valid_count); } and
  not requires(Aggregation const& agg,
               typename single_leaf_t<Aggregation>::state_type const& state) {
    agg.finalize(state);
  };

/**
 * @brief Unary functor: lifts a value to state, or a missing value to the identity.
 *
 * It accepts what the iterators over a column yield, so a consumer chooses the iterator
 * and not the functor: a value (`begin`), a value and its validity (`pair_begin`, the
 * dictionary pair iterator) or an optional value (`optional_begin`).
 */
template <monoid Leaf>
struct lift_fn {
  using value_type = typename Leaf::value_type;
  using state_type = typename Leaf::state_type;

  Leaf leaf;

  CUDF_HOST_DEVICE constexpr state_type operator()(value_type const& value) const
  {
    return leaf.lift(value);
  }

  CUDF_HOST_DEVICE constexpr state_type operator()(
    value_and_validity<value_type> const& input) const
  {
    return input.is_valid ? leaf.lift(input.value) : leaf.identity();
  }

  CUDF_HOST_DEVICE constexpr state_type operator()(
    cuda::std::pair<value_type, bool> const& input) const
  {
    return input.second ? leaf.lift(input.first) : leaf.identity();
  }

  CUDF_HOST_DEVICE constexpr state_type operator()(
    cuda::std::optional<value_type> const& input) const
  {
    return input.has_value() ? leaf.lift(*input) : leaf.identity();
  }
};

/**
 * @brief Binary functor: `leaf.combine`.
 */
template <monoid Leaf>
struct combine_fn {
  Leaf leaf;

  CUDF_HOST_DEVICE typename Leaf::state_type operator()(typename Leaf::state_type const& lhs,
                                                        typename Leaf::state_type const& rhs) const
  {
    return leaf.combine(lhs, rhs);
  }
};

// ---------------------------------------------------------------------------------------
// Leaves

/**
 * @brief Whether `Operator`, one of the `Device*` operators, combines states of type
 * `State` lifted by a cast from `Source`.
 */
template <typename Operator, typename Source, typename State>
concept device_operator_for = cuda::std::is_invocable_v<Operator, State, State> and
                              requires(Source const& value) { static_cast<State>(value); };

/**
 * @brief A commutative monoid whose lift is a cast to `State` and whose combine and
 * identity are those of a `Device*` operator on `State`.
 *
 * The state may be wider than the source (an integer sum accumulated in `int64_t`),
 * narrower (ANY and ALL combine `bool`), or the same.
 */
template <typename Operator, typename Source, typename State>
struct device_operator_monoid {
  using value_type = Source;
  using state_type = State;

  static constexpr bool commutative = true;

  CUDF_HOST_DEVICE constexpr state_type identity() const
  {
    return Operator::template identity<State>();
  }

  CUDF_HOST_DEVICE constexpr state_type lift(value_type const& value) const
  {
    return static_cast<State>(value);
  }

  CUDF_HOST_DEVICE state_type combine(state_type const& lhs, state_type const& rhs) const
  {
    return static_cast<State>(Operator{}(lhs, rhs));
  }
};

/// SUM
template <typename Source, typename State>
  requires device_operator_for<DeviceSum, Source, State>
struct sum : device_operator_monoid<DeviceSum, Source, State> {};

/// PRODUCT
template <typename Source, typename State>
  requires device_operator_for<DeviceProduct, Source, State>
struct product : device_operator_monoid<DeviceProduct, Source, State> {};

/// MIN. ALL is `min<Source, bool>`.
template <typename Source, typename State>
  requires device_operator_for<DeviceMin, Source, State>
struct min : device_operator_monoid<DeviceMin, Source, State> {};

/// MAX. ANY is `max<Source, bool>`.
template <typename Source, typename State>
  requires device_operator_for<DeviceMax, Source, State>
struct max : device_operator_monoid<DeviceMax, Source, State> {};

/**
 * @brief BITWISE_AGG: the bitwise AND, OR or XOR of the elements.
 *
 * This is the one kind whose operation is a parameter of the aggregation (`bitwise_op`)
 * and not part of the kind, so the leaf holds the operation and selects on it.
 */
template <cuda::std::integral Source, cuda::std::integral State>
struct bitwise {
  using value_type = Source;
  using state_type = State;

  static constexpr bool commutative = true;

  bitwise_op op;  ///< The operation that combines states

  CUDF_HOST_DEVICE constexpr state_type identity() const
  {
    return op == bitwise_op::AND ? DeviceBitAnd::identity<State>() : State{0};
  }

  CUDF_HOST_DEVICE constexpr state_type lift(value_type const& value) const
  {
    return static_cast<State>(value);
  }

  CUDF_HOST_DEVICE state_type combine(state_type const& lhs, state_type const& rhs) const
  {
    switch (op) {
      case bitwise_op::AND: return static_cast<State>(DeviceBitAnd{}(lhs, rhs));
      case bitwise_op::OR: return static_cast<State>(DeviceBitOr{}(lhs, rhs));
      default: return static_cast<State>(DeviceBitXor{}(lhs, rhs));
    }
  }
};

/// SUM_OF_SQUARES
template <typename Source, typename State>
  requires device_operator_for<DeviceSum, Source, State>
struct sum_of_squares : device_operator_monoid<DeviceSum, Source, State> {
  CUDF_HOST_DEVICE constexpr State lift(Source const& value) const
  {
    auto const x = static_cast<State>(value);
    return static_cast<State>(x * x);
  }
};

/**
 * @brief The state of `moments`: the count, mean and sum of squared deviations from the
 * mean of the elements combined so far.
 */
template <typename Result>
struct moments_state {
  Result mean;
  Result m2;
  size_type count;
};

/**
 * @brief The leaf of VARIANCE and STD.
 *
 * Uses the pairwise approach of Chan, Golub, and LeVeque, _Algorithms for computing the
 * sample variance: analysis and recommendations_ (1983),
 * https://doi.org/10.1080/00031305.1983.10483115. Also
 * http://www.cs.yale.edu/publications/techreports/tr222.pdf
 *
 * We track the running mean, rather than the running sum so that columns whose sum
 * overflows, but whose mean does not, produce finite variance. This is algebraically
 * equivalent to the CGL algorithm in exact arithmetic, and has similar small-step
 * backward error bounds.
 */
template <typename Source, cuda::std::floating_point Result>
struct moments {
  using value_type = Source;
  using state_type = moments_state<Result>;

  static constexpr bool commutative = true;

  // Combining states is expensive. Raking block reductions use significantly less
  // collective floating-point arithmetic than CUB's default.
  static constexpr auto block_reduce_algorithm = cub::BLOCK_REDUCE_RAKING;

  CUDF_HOST_DEVICE constexpr state_type identity() const { return {Result{0}, Result{0}, 0}; }

  CUDF_HOST_DEVICE constexpr state_type lift(value_type const& value) const
  {
    return {static_cast<Result>(value), Result{0}, 1};
  }

  CUDF_HOST_DEVICE state_type combine(state_type const& lhs, state_type const& rhs) const
  {
    auto const m = lhs.count;
    auto const n = rhs.count;
    // Empty states are identities, including when the other state is non-finite.
    if (m == 0) { return rhs; }
    if (n == 0) { return lhs; }
    if (!cuda::std::isfinite(lhs.mean) || !cuda::std::isfinite(rhs.mean)) {
      auto constexpr nan = cuda::std::numeric_limits<Result>::quiet_NaN();
      return {nan, nan, m + n};
    }
    auto const delta         = rhs.mean - lhs.mean;
    auto const inverse_count = [&]() -> Result {
      if constexpr (cuda::std::is_same_v<Result, float>) {
        // Counts up to 2^24 are exact in float, and rounding the double reciprocal to float
        // gives the same result as a float reciprocal (53 >= 2 * 24 + 2), so skip the
        // low-throughput fp64 path for FLOAT32 outputs.
        NV_IF_TARGET(NV_IS_DEVICE,
                     (if (m + n <= (1 << 24)) { return __frcp_rn(static_cast<float>(m + n)); }))
      }
      NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                        (return __drcp_rn(static_cast<double>(m + n));),
                        (return 1.0 / static_cast<double>(m + n);))
    }();
    auto const delta_n = delta * inverse_count;
    return {lhs.mean + delta_n * n, lhs.m2 + rhs.m2 + delta * delta_n * m * n, m + n};
  }
};

/**
 * @brief A leaf over the row indices of a column: the state is the index of the row
 * selected so far. MIN and MAX on types whose elements are not fixed-size states use it,
 * and gather the selected rows afterwards.
 *
 * `Precedes` closes over the column and decides between two of its rows:
 * `precedes(later, earlier)` is true when row `later` replaces row `earlier` as the
 * selection, where `earlier` was combined first. Any index outside `[0, num_rows)` is an
 * identity. A consumer lifts a null row to `identity()`, or leaves the ordering of null rows
 * to `Precedes`.
 *
 * Which of two rows that `Precedes` does not distinguish is selected depends on the order
 * of combination, so the leaf is not commutative.
 */
template <typename Precedes>
struct arg_extremum {
  using value_type = size_type;
  using state_type = size_type;

  static constexpr bool commutative = false;

  size_type num_rows;
  Precedes precedes;

  CUDF_HOST_DEVICE constexpr state_type identity() const { return num_rows; }

  CUDF_HOST_DEVICE constexpr state_type lift(value_type const& row) const { return row; }

  __device__ state_type combine(state_type const& lhs, state_type const& rhs) const
  {
    if (lhs < 0 || lhs >= num_rows) { return rhs; }
    if (rhs < 0 || rhs >= num_rows) { return lhs; }
    return precedes(rhs, lhs) ? rhs : lhs;
  }
};

/**
 * @brief The monoid of affine maps under composition: the leaf of EWMA.
 *
 * The state `(a, b)` is the map `x -> a * x + b`, and `combine(f, g)` is "f, then g". It
 * is not commutative. A recurrence `y[i] = a[i] * y[i - 1] + b[i]` is solved by a scan of
 * the maps `(a[i], b[i])` (G. E. Blelloch, _Prefix sums and their applications_, Technical
 * Report CMU-CS-90-190, Nov. 1990, section 1.4).
 *
 * An element is already a map, so `lift` returns it unchanged. How a row becomes a map is
 * up to the aggregation.
 */
template <typename T>
struct affine {
  using state_type = cuda::std::pair<T, T>;
  using value_type = state_type;

  static constexpr bool commutative = false;

  CUDF_HOST_DEVICE constexpr state_type identity() const { return {T{1}, T{0}}; }

  CUDF_HOST_DEVICE constexpr state_type lift(value_type const& map) const { return map; }

  CUDF_HOST_DEVICE constexpr state_type combine(state_type const& lhs, state_type const& rhs) const
  {
    return {lhs.first * rhs.first, lhs.second * rhs.first + rhs.second};
  }
};

// ---------------------------------------------------------------------------------------
// Aggregations over those leaves

/// MEAN
template <typename Source, typename Result>
  requires device_operator_for<DeviceSum, Source, Result>
struct mean {
  using leaves      = leaf_list<sum<Source, Result>>;
  using result_type = Result;

  CUDF_HOST_DEVICE constexpr result_type finalize(Result const& sum, size_type valid_count) const
  {
    return sum / valid_count;
  }
};

/// VARIANCE
template <typename Source, cuda::std::floating_point Result>
struct variance {
  using leaves      = leaf_list<moments<Source, Result>>;
  using result_type = Result;

  size_type ddof;  ///< Delta degrees of freedom: the divisor is `count - ddof`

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
struct standard_deviation {
  using leaves      = leaf_list<moments<Source, Result>>;
  using result_type = Result;

  size_type ddof;  ///< Delta degrees of freedom: the divisor is `count - ddof`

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
 * result type for the others. A consumer chooses it: whole-column reduce accumulates
 * in the requested output type, a scan in the source type.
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
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::MIN, Source, State> : impl::instance_of<min, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::MAX, Source, State> : impl::instance_of<max, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::ANY, Source, State> : impl::instance_of<max, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::ALL, Source, State> : impl::instance_of<min, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::SUM_OF_SQUARES, Source, State> : impl::instance_of<sum_of_squares, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::MEAN, Source, State> : impl::instance_of<mean, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::VARIANCE, Source, State> : impl::instance_of<variance, Source, State> {};
template <typename Source, typename State>
struct algebra_for<cudf::aggregation::STD, Source, State> : impl::instance_of<standard_deviation, Source, State> {};
template <typename Source, typename State>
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

}  // namespace cudf::detail::algebra

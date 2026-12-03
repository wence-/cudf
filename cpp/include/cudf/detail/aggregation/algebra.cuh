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
 *
 *   // Optional. A cheaper form of `combine(state, lift(value))`, with exactly the same
 *   // result. Consumers call the free function `fold`.
 *   state_type fold(state_type const&, value_type const&) const;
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
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/utilities/device_operators.cuh>
#include <cudf/reduction/detail/sum_overflow.cuh>
#include <cudf/types.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda/std/array>
#include <cuda/std/cmath>
#include <cuda/std/concepts>
#include <cuda/std/limits>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <cstddef>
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

/**
 * @brief Appends a value to a state.
 *
 * This is `leaf.combine(state, leaf.lift(value))`, computed by the `fold` member of the
 * leaf if it has one. A leaf provides `fold` only as a cheaper way to the same state: the
 * two are equal exactly (bitwise, treating all NaNs as equal), so a consumer may use
 * either for any element.
 *
 * Consumers that walk elements one at a time (a thread folding its share of a group) call
 * this; those that combine lifted states call `combine`.
 */
template <monoid Leaf>
CUDF_HOST_DEVICE typename Leaf::state_type fold(Leaf const& leaf,
                                                typename Leaf::state_type const& state,
                                                typename Leaf::value_type const& value)
{
  if constexpr (requires { leaf.fold(state, value); }) {
    return leaf.fold(state, value);
  } else {
    return leaf.combine(state, leaf.lift(value));
  }
}

/**
 * @brief Appends a value that may be missing to a state. A missing value leaves the state
 * unchanged.
 */
template <monoid Leaf>
CUDF_HOST_DEVICE typename Leaf::state_type fold(
  Leaf const& leaf,
  typename Leaf::state_type const& state,
  value_and_validity<typename Leaf::value_type> const& value)
{
  return value.is_valid ? fold(leaf, state, value.value) : state;
}

/**
 * @brief Whether the decimal scale of a state of `Leaf` depends on how many elements were
 * combined into it: the leaf has a member `result_scale(scale, count)`.
 *
 * A product does. Its consumer must then know the count to give the result a scale, and
 * states that combine different numbers of elements have different scales.
 */
template <typename Leaf>
concept scale_depends_on_count = requires(Leaf const& leaf, int32_t scale, size_type count) {
  { leaf.result_scale(scale, count) } -> cuda::std::same_as<int32_t>;
};

/**
 * @brief The decimal scale of a state that combines `count` lifted elements of scale
 * `scale`.
 *
 * It is the scale of the elements, unless the leaf says otherwise with a member
 * `result_scale(scale)` (a sum of squares has twice the scale) or, if the scale depends
 * on the count, `result_scale(scale, count)` (a product of `count` elements has `count`
 * times the scale).
 */
template <monoid Leaf>
constexpr int32_t result_scale(Leaf const& leaf, int32_t scale, size_type count)
{
  if constexpr (scale_depends_on_count<Leaf>) {
    return leaf.result_scale(scale, count);
  } else if constexpr (requires { leaf.result_scale(scale); }) {
    return leaf.result_scale(scale);
  } else {
    return scale;
  }
}

/**
 * @brief The struct `Algebra` for a requested aggregation.
 *
 * The parameters of a kind (`ddof`, the bitwise operation) are members of its struct,
 * which has a static member `from` to read them from the request. A struct without
 * parameters is default constructed.
 */
template <typename Algebra>
Algebra from_request(cudf::aggregation const& request)
{
  if constexpr (requires { Algebra::from(request); }) {
    return Algebra::from(request);
  } else {
    return Algebra{};
  }
}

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
struct product : device_operator_monoid<DeviceProduct, Source, State> {
  static constexpr int32_t result_scale(int32_t scale, size_type count) { return scale * count; }
};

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

  static bitwise from(cudf::aggregation const& request)
  {
    return {dynamic_cast<bitwise_aggregation const&>(request).bit_op};
  }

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

  static constexpr int32_t result_scale(int32_t scale) { return scale * 2; }
};

/**
 * @brief The state of `moments`: the count, mean and sum of squared deviations from the
 * mean of the elements combined so far.
 */
template <typename Result, typename Count = size_type>
struct moments_state {
  Result mean;
  Result m2;
  Count count;
};

/**
 * @brief The leaf of M2, VARIANCE and STD.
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
 *
 * @tparam Source The type of the elements
 * @tparam Result The type of the mean and of the sum of squared deviations
 * @tparam Count The type of the count. Merging partial states whose counts were summed
 * elsewhere needs one wider than `size_type`.
 * @tparam NonFiniteM2IsNaN Whether a single non-finite element has an undefined (NaN) sum
 * of squared deviations, or zero.
 * TODO: The two differ only for a state made of one non-finite element: its variance with
 * `ddof == 0` is NaN in a groupby and zero in a reduction. The parameter keeps both until one
 * is chosen, in its own change.
 */
template <typename Source,
          cuda::std::floating_point Result,
          typename Count        = size_type,
          bool NonFiniteM2IsNaN = false>
struct moments {
  using value_type = Source;
  using state_type = moments_state<Result, Count>;

  static constexpr bool commutative = true;

  // Combining states is expensive. Raking block reductions use significantly less
  // collective floating-point arithmetic than CUB's default. Although this operator is
  // commutative, cub::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY benchmarked as slower on B200.
  static constexpr auto block_reduce_algorithm = cub::BLOCK_REDUCE_RAKING;

  CUDF_HOST_DEVICE constexpr state_type identity() const
  {
    return {Result{0}, Result{0}, Count{0}};
  }

  CUDF_HOST_DEVICE state_type lift(value_type const& value) const
  {
    auto const x = static_cast<Result>(value);
    if constexpr (NonFiniteM2IsNaN) {
      return {x,
              cuda::std::isfinite(x) ? Result{0} : cuda::std::numeric_limits<Result>::quiet_NaN(),
              Count{1}};
    } else {
      return {x, Result{0}, Count{1}};
    }
  }

  CUDF_HOST_DEVICE state_type combine(state_type const& lhs, state_type const& rhs) const
  {
    auto const m = lhs.count;
    auto const n = rhs.count;
    // Empty states are identities, including when the other state is non-finite. This also
    // avoids inf * 0 for empty partials and retains the M2 of a single non-finite element.
    if (m == 0) { return rhs; }
    if (n == 0) { return lhs; }
    // Make non-finite results independent of the order in which states are merged.
    if (!cuda::std::isfinite(lhs.mean) || !cuda::std::isfinite(rhs.mean)) {
      auto constexpr nan = cuda::std::numeric_limits<Result>::quiet_NaN();
      return {nan, nan, m + n};
    }
    auto const delta   = rhs.mean - lhs.mean;
    auto const delta_n = delta * reciprocal(m + n);
    return {lhs.mean + delta_n * n, lhs.m2 + rhs.m2 + delta * delta_n * m * n, m + n};
  }

  /**
   * @brief `combine(state, lift(value))`, simplified for a right-hand state of one element.
   *
   * As well as avoiding some work compared to the full merge, this avoids the problem that
   * subtracting the updated mean from the value would lose small deviations when the
   * rounded mean equals the value.
   */
  CUDF_HOST_DEVICE state_type fold(state_type const& state, value_type const& value) const
  {
    if (state.count == 0) { return lift(value); }
    auto const delta = static_cast<Result>(value) - state.mean;
    // Preserve the general merge's non-finite/overflow behavior.
    if (!cuda::std::isfinite(delta)) { return combine(state, lift(value)); }
    auto const count   = state.count + Count{1};
    auto const delta_n = delta * reciprocal(count);
    return {state.mean + delta_n, state.m2 + delta * delta_n * state.count, count};
  }

 private:
  // A rounded reciprocal avoids both full division and a count-dependent lookup, including
  // when merging partials across chunks.
  CUDF_HOST_DEVICE static Result reciprocal(Count count)
  {
    if constexpr (cuda::std::is_same_v<Result, float>) {
      // Counts up to 2^24 are exact in float, and rounding the double reciprocal to float
      // gives the same result as a float reciprocal (53 >= 2 * 24 + 2), so skip the
      // low-throughput fp64 path for FLOAT32 outputs.
      NV_IF_TARGET(NV_IS_DEVICE,
                   (if (count <= (1 << 24)) { return __frcp_rn(static_cast<float>(count)); }))
    }
    NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                      (return __drcp_rn(static_cast<double>(count));),
                      (return 1.0 / static_cast<double>(count);))
  }
};

/**
 * @brief SUM_OVERFLOW: the wrapping sum of the elements and the net number of times it
 * has wrapped.
 */
template <typename Source>
struct sum_overflow {
  using value_type = Source;
  using state_type = cudf::reduction::detail::sum_overflow_result<Source>;

  static constexpr bool commutative = true;

  CUDF_HOST_DEVICE state_type identity() const { return state_type{Source{0}, 0}; }

  CUDF_HOST_DEVICE state_type lift(value_type const& value) const { return state_type{value, 0}; }

  __device__ state_type combine(state_type const& lhs, state_type const& rhs) const
  {
    return cudf::reduction::detail::overflow_sum_op<Source>{}(lhs, rhs);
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

/**
 * @brief Whether any element was combined into the state. As elements are lifted only if
 * they are valid, this is whether any element was valid.
 *
 * A component of a `direct_product`, for a consumer that has no cheaper way to the validity of
 * a result.
 */
template <typename Source>
struct any_valid {
  using value_type = Source;
  using state_type = bool;

  static constexpr bool commutative = true;

  CUDF_HOST_DEVICE constexpr state_type identity() const { return false; }
  CUDF_HOST_DEVICE constexpr state_type lift(value_type const&) const { return true; }
  CUDF_HOST_DEVICE constexpr state_type combine(state_type lhs, state_type rhs) const
  {
    return lhs || rhs;
  }
};

/**
 * @brief The number of elements combined into the state: the valid count.
 *
 * A component of a `direct_product`, for a consumer that has no cheaper way to the valid count.
 */
template <typename Source>
struct count_valid {
  using value_type = Source;
  using state_type = size_type;

  static constexpr bool commutative = true;

  CUDF_HOST_DEVICE constexpr state_type identity() const { return 0; }
  CUDF_HOST_DEVICE constexpr state_type lift(value_type const&) const { return 1; }
  CUDF_HOST_DEVICE constexpr state_type combine(state_type lhs, state_type rhs) const
  {
    return lhs + rhs;
  }
};

// ---------------------------------------------------------------------------------------
// Adaptors

namespace impl {
/// The number of bytes of padding that follow the members of a struct with members `Ts`.
template <typename... Ts>
constexpr std::size_t tail_padding()
{
  std::size_t offset    = 0;
  std::size_t alignment = 1;
  ((offset    = (offset + alignof(Ts) - 1) / alignof(Ts) * alignof(Ts) + sizeof(Ts),
    alignment = alignment > alignof(Ts) ? alignment : alignof(Ts)),
   ...);
  return (alignment - offset % alignment) % alignment;
}

/// Whether a struct with members `Ts`, in this order, has no padding between them.
template <typename... Ts>
constexpr bool is_packed()
{
  std::size_t offset = 0;
  ((offset = (offset + alignof(Ts) - 1) / alignof(Ts) * alignof(Ts) + sizeof(Ts)), ...);
  return offset == (sizeof(Ts) + ...);
}

// The states of the components and, when padding follows them, the padding as a last element,
// so that every byte of a stored state is written and a state is stored at full width.
template <std::size_t Padding, typename... Ts>
struct padded_tuple {
  using type = cuda::std::tuple<Ts..., cuda::std::array<unsigned char, Padding>>;
};

template <typename... Ts>
struct padded_tuple<0, Ts...> {
  using type = cuda::std::tuple<Ts...>;
};
}  // namespace impl

/**
 * @brief The state of `direct_product`: a tuple of one state per component, in order.
 *
 * Components are ordered so that there is no padding between them (wider alignment
 * first). If padding follows them, it is the last element of the tuple.
 */
template <typename... States>
  requires(impl::is_packed<States...>())
using direct_product_state =
  typename impl::padded_tuple<impl::tail_padding<States...>(), States...>::type;

/**
 * @brief Several leaves over the same elements, computed together: the state is one state
 * per leaf and every operation is component-wise.
 *
 * A consumer uses it to compute several results in one pass over a column. It is a monoid
 * whenever its components are, and commutative when they all are. `cuda::std::get<I>` of
 * a state is the state of component `I`.
 */
template <monoid... Leaves>
  requires(sizeof...(Leaves) >= 2)
struct direct_product {
  using value_type = cuda::std::common_type_t<typename Leaves::value_type...>;
  using state_type = direct_product_state<typename Leaves::state_type...>;

  static_assert((cuda::std::same_as<value_type, typename Leaves::value_type> and ...),
                "The leaves of a direct product lift the same elements");
  static_assert(sizeof(state_type) == (sizeof(typename Leaves::state_type) + ...) +
                                        impl::tail_padding<typename Leaves::state_type...>(),
                "The state stores its components in order, without padding between them");

  static constexpr bool commutative = (Leaves::commutative and ...);

  cuda::std::tuple<Leaves...> leaves{};

  CUDF_HOST_DEVICE state_type identity() const { return identity(indices{}); }

  CUDF_HOST_DEVICE state_type lift(value_type const& value) const { return lift(value, indices{}); }

  CUDF_HOST_DEVICE state_type combine(state_type const& lhs, state_type const& rhs) const
  {
    return combine(lhs, rhs, indices{});
  }

  CUDF_HOST_DEVICE state_type fold(state_type const& state, value_type const& value) const
  {
    return fold(state, value, indices{});
  }

  /**
   * @brief The states of the components: the state without its padding.
   */
  CUDF_HOST_DEVICE static cuda::std::tuple<typename Leaves::state_type...> components(
    state_type const& state)
  {
    return components(state, indices{});
  }

 private:
  using indices = cuda::std::index_sequence_for<Leaves...>;

  static constexpr std::size_t padding = impl::tail_padding<typename Leaves::state_type...>();

  CUDF_HOST_DEVICE static state_type make_state(typename Leaves::state_type const&... states)
  {
    if constexpr (padding == 0) {
      return state_type{states...};
    } else {
      return state_type{states..., cuda::std::array<unsigned char, padding>{}};
    }
  }

  template <std::size_t... I>
  CUDF_HOST_DEVICE state_type identity(cuda::std::index_sequence<I...>) const
  {
    return make_state(cuda::std::get<I>(leaves).identity()...);
  }

  template <std::size_t... I>
  CUDF_HOST_DEVICE state_type lift(value_type const& value, cuda::std::index_sequence<I...>) const
  {
    return make_state(cuda::std::get<I>(leaves).lift(value)...);
  }

  template <std::size_t... I>
  CUDF_HOST_DEVICE state_type combine(state_type const& lhs,
                                      state_type const& rhs,
                                      cuda::std::index_sequence<I...>) const
  {
    return make_state(
      cuda::std::get<I>(leaves).combine(cuda::std::get<I>(lhs), cuda::std::get<I>(rhs))...);
  }

  template <std::size_t... I>
  CUDF_HOST_DEVICE state_type fold(state_type const& state,
                                   value_type const& value,
                                   cuda::std::index_sequence<I...>) const
  {
    return make_state(
      cudf::detail::algebra::fold(cuda::std::get<I>(leaves), cuda::std::get<I>(state), value)...);
  }

  template <std::size_t... I>
  CUDF_HOST_DEVICE static cuda::std::tuple<typename Leaves::state_type...> components(
    state_type const& state, cuda::std::index_sequence<I...>)
  {
    return {cuda::std::get<I>(state)...};
  }
};

/**
 * @brief A leaf whose state also records whether any of its elements was valid, for a
 * consumer that has no cheaper way to the validity of a result.
 *
 * The state is that of the leaf, then the flag.
 */
template <monoid Leaf>
using with_validity = direct_product<Leaf, any_valid<typename Leaf::value_type>>;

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

/**
 * @brief Whether the state type of the leaf of kind `K` over `Source` elements is its
 * consumer's choice: an `int32_t` SUM may be accumulated in `int64_t`.
 *
 * It is not if the source type fixes it (MIN) or the kind does (ANY).
 */
template <cudf::aggregation::Kind K, typename Source>
concept accumulates_in_any_state =
  supported_leaf<K, Source, int64_t> and supported_leaf<K, Source, double>;

}  // namespace cudf::detail::algebra

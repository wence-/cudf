/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file
 * @brief Leaf monoids of libcudf's aggregation state algebra.
 */

#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/aggregation/algebra/concepts.cuh>
#include <cudf/detail/utilities/device_operators.cuh>
#include <cudf/reduction/detail/sum_overflow.cuh>
#include <cudf/utilities/concepts.hpp>

#include <cuda/std/cmath>
#include <cuda/std/concepts>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <nv/target>

namespace cudf::detail::algebra {

/**
 * @brief Whether `Operator`, one of the `Device*` operators, combines states of type
 * `State` lifted by a conversion from `Source`.
 *
 * Leaves operate on unpacked storage/element types: `dictionary32` (keys must be looked up)
 * and `fixed_point` (consumers unwrap to the representation type, since `Device*::identity`
 * does not support `fixed_point`) are excluded.
 */
template <typename Operator, typename Source, typename State>
concept device_operator_for =
  not cudf::concepts::nested<Source> and not cudf::concepts::nested<State> and
  not cudf::concepts::dictionary<Source> and not cudf::concepts::dictionary<State> and
  not cudf::concepts::fixed_point<Source> and not cudf::concepts::fixed_point<State> and
  cuda::std::convertible_to<Source, State> and cuda::std::is_invocable_v<Operator, State, State> and
  requires {
    { Operator::template identity<State>() } -> cuda::std::convertible_to<State>;
  };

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
  requires device_operator_for<DeviceSum, Source, State> and
           requires(State const& x) { static_cast<State>(x * x); }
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
 */
template <typename Source,
          cuda::std::floating_point Result,
          typename Count        = size_type,
          bool NonFiniteM2IsNaN = false>
  requires(not cudf::concepts::nested<Source> and not cudf::concepts::dictionary<Source> and
           not cudf::concepts::fixed_point<Source> and cuda::std::convertible_to<Source, Result>)
struct moments {
  using value_type = Source;
  using state_type = moments_state<Result, Count>;

  static constexpr bool commutative = true;

  // Combining states is expensive. Raking block reductions use significantly less
  // collective floating-point arithmetic than CUB's default. Although this operator is
  // commutative, cub::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY benchmarked as slower on B200.
  static constexpr bool prefer_raking_block_reduce = true;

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
template <cuda::std::signed_integral Source>
struct sum_overflow {
  using value_type = Source;
  using state_type = cudf::reduction::detail::sum_overflow_result<Source>;

  static constexpr bool commutative = true;

  CUDF_HOST_DEVICE state_type identity() const { return state_type{Source{0}, 0}; }

  CUDF_HOST_DEVICE state_type lift(value_type const& value) const { return state_type{value, 0}; }

  CUDF_HOST_DEVICE state_type combine(state_type const& lhs, state_type const& rhs) const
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
 * selection, where `earlier` was combined first. Any index outside `[0, num_rows)` (including
 * negative sentinels such as `ARGMIN_SENTINEL` / `ARGMAX_SENTINEL` and uninitialised
 * temporaries from thrust/issues/1525) is treated as an identity. A consumer lifts a null
 * row to `identity()`, or leaves the ordering of null rows to `Precedes`.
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

}  // namespace cudf::detail::algebra

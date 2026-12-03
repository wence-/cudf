/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file
 * @brief Monoid combinators (`direct_product`, `with_validity`) of libcudf's aggregation state
 * algebra.
 */

#include <cudf/detail/aggregation/algebra/concepts.cuh>
#include <cudf/detail/aggregation/algebra/monoids.cuh>

#include <cuda/std/concepts>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <cstddef>

namespace cudf::detail::algebra {

/**
 * @brief Minimal aggregate tuple with guaranteed forward member layout.
 *
 * Used for `direct_product`'s state and leaf storage instead of `cuda::std::tuple` to avoid
 * heavy tuple template instantiation overhead in CUDA translation units and to guarantee
 * forward field order with any trailing padding array.
 */
template <typename... Ts>
struct product_tuple;

template <typename T0, typename T1>
struct product_tuple<T0, T1> {
  T0 v0;
  T1 v1;
};

template <typename T0, typename T1, typename T2>
struct product_tuple<T0, T1, T2> {
  T0 v0;
  T1 v1;
  T2 v2;
};

template <typename T0, typename T1, typename T2, typename T3>
struct product_tuple<T0, T1, T2, T3> {
  T0 v0;
  T1 v1;
  T2 v2;
  T3 v3;
};

template <typename T0, typename T1, typename T2, typename T3, typename T4>
struct product_tuple<T0, T1, T2, T3, T4> {
  T0 v0;
  T1 v1;
  T2 v2;
  T3 v3;
  T4 v4;
};

template <typename T0, typename T1, typename T2, typename T3, typename T4, typename T5>
struct product_tuple<T0, T1, T2, T3, T4, T5> {
  T0 v0;
  T1 v1;
  T2 v2;
  T3 v3;
  T4 v4;
  T5 v5;
};

template <std::size_t I, typename... Ts>
  requires(I < sizeof...(Ts))
CUDF_HOST_DEVICE constexpr auto const& get(product_tuple<Ts...> const& t) noexcept
{
  if constexpr (I == 0) {
    return t.v0;
  } else if constexpr (I == 1) {
    return t.v1;
  } else if constexpr (I == 2) {
    return t.v2;
  } else if constexpr (I == 3) {
    return t.v3;
  } else if constexpr (I == 4) {
    return t.v4;
  } else {
    return t.v5;
  }
}

template <std::size_t I, typename... Ts>
  requires(I < sizeof...(Ts))
CUDF_HOST_DEVICE constexpr auto& get(product_tuple<Ts...>& t) noexcept
{
  if constexpr (I == 0) {
    return t.v0;
  } else if constexpr (I == 1) {
    return t.v1;
  } else if constexpr (I == 2) {
    return t.v2;
  } else if constexpr (I == 3) {
    return t.v3;
  } else if constexpr (I == 4) {
    return t.v4;
  } else {
    return t.v5;
  }
}

namespace impl {
/// Explicit trailing padding bytes so every byte of a stored state is written.
template <std::size_t N>
struct tail_pad {
  unsigned char bytes[N]{};
};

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
  using type = product_tuple<Ts..., tail_pad<Padding>>;
};

template <typename... Ts>
struct padded_tuple<0, Ts...> {
  using type = product_tuple<Ts...>;
};
}  // namespace impl

/**
 * @brief The state of `direct_product`: a tuple of one state per component, in order.
 *
 * Components must be ordered (checked at compile time) so that there is no padding
 * between them (wider alignment first). If padding follows them, it is the last element
 * of the tuple.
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
 * whenever its components are, and commutative when they all are. `algebra::get<I>` of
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

  product_tuple<Leaves...> leaves{};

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
      return state_type{states..., impl::tail_pad<padding>{}};
    }
  }

  template <std::size_t... I>
  CUDF_HOST_DEVICE state_type identity(cuda::std::index_sequence<I...>) const
  {
    return make_state(get<I>(leaves).identity()...);
  }

  template <std::size_t... I>
  CUDF_HOST_DEVICE state_type lift(value_type const& value, cuda::std::index_sequence<I...>) const
  {
    return make_state(get<I>(leaves).lift(value)...);
  }

  template <std::size_t... I>
  CUDF_HOST_DEVICE state_type combine(state_type const& lhs,
                                      state_type const& rhs,
                                      cuda::std::index_sequence<I...>) const
  {
    return make_state(get<I>(leaves).combine(get<I>(lhs), get<I>(rhs))...);
  }

  template <std::size_t... I>
  CUDF_HOST_DEVICE state_type fold(state_type const& state,
                                   value_type const& value,
                                   cuda::std::index_sequence<I...>) const
  {
    return make_state(cudf::detail::algebra::fold(get<I>(leaves), get<I>(state), value)...);
  }

  template <std::size_t... I>
  CUDF_HOST_DEVICE static cuda::std::tuple<typename Leaves::state_type...> components(
    state_type const& state, cuda::std::index_sequence<I...>)
  {
    return {get<I>(state)...};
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

}  // namespace cudf::detail::algebra

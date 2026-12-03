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

#include <cuda/std/array>
#include <cuda/std/concepts>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <cstddef>

namespace cudf::detail::algebra {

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

}  // namespace cudf::detail::algebra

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
 *   // supplies the valid count using whichever route it has.
 *   result_type finalize(state_type const&) const;
 *   result_type finalize(state_type const&, size_type valid_count) const;
 *
 *   // Optional. Whether the result is valid. Defaults to `valid_count > 0`.
 *   bool is_valid(size_type valid_count) const;
 * };
 * @endcode
 *
 * Every leaf satisfies the aggregation concept with itself as its only leaf and its state
 * as its result.
 *
 * Members are non-static so that a leaf can close over a column, and an aggregation over
 * its parameters. Consumers of the algebra should, however, call the matching free
 * functions that dispatch appropriately and apply defaults.
 */

#include <cudf/detail/aggregation/algebra/compose.cuh>
#include <cudf/detail/aggregation/algebra/concepts.cuh>
#include <cudf/detail/aggregation/algebra/kinds.cuh>
#include <cudf/detail/aggregation/algebra/monoids.cuh>

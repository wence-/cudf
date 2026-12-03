/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/aggregation.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/std/concepts>
#include <cuda/stream>

#include <optional>

namespace cudf {
namespace reduction::detail {
/// The element types that reduce and segmented reduce accept for an aggregation kind
enum class reduced_types : int8_t {
  NONE,                   ///< The kind is not reduced with `reduce_kind`
  ARITHMETIC,             ///< Numeric and boolean types
  ARITHMETIC_OR_DECIMAL,  ///< Numeric, boolean and fixed-point types
  INTEGRAL,               ///< Integer and boolean types
  ANY                     ///< Any type its struct in `cudf::detail::algebra` is defined for
};

/**
 * @brief The element types that `reduce_kind` and `segmented_reduce_kind` accept for
 * aggregation kind `k`, `reduced_types::NONE` for a kind they do not reduce.
 *
 * These kinds are reduced with their struct in `cudf::detail::algebra`.
 *
 * TODO: The types accepted here are fewer than that struct is defined for (it sums
 * durations, which a grouped SUM accepts), because they are the types these two
 * reductions have always accepted. Once they agree this function is the `supported`
 * concept of the algebra.
 */
constexpr reduced_types reduced_types_of(aggregation::Kind k)
{
  switch (k) {
    case aggregation::SUM:
    case aggregation::PRODUCT:
    case aggregation::SUM_OF_SQUARES: return reduced_types::ARITHMETIC_OR_DECIMAL;
    case aggregation::MIN:
    case aggregation::MAX: return reduced_types::ANY;
    case aggregation::ANY:
    case aggregation::ALL:
    case aggregation::MEAN:
    case aggregation::VARIANCE:
    case aggregation::STD: return reduced_types::ARITHMETIC;
    case aggregation::BITWISE_AGG: return reduced_types::INTEGRAL;
    default: return reduced_types::NONE;
  }
}

/// Whether `reduce_kind` and `segmented_reduce_kind` accept `Source` elements for kind `k`
template <typename Source>
constexpr bool is_reduced_type(aggregation::Kind k)
{
  switch (reduced_types_of(k)) {
    case reduced_types::ARITHMETIC: return cudf::concepts::arithmetic<Source>;
    case reduced_types::ARITHMETIC_OR_DECIMAL:
      return cudf::concepts::arithmetic<Source> or cudf::concepts::fixed_point<Source>;
    case reduced_types::INTEGRAL: return cuda::std::integral<Source>;
    case reduced_types::ANY: return true;
    default: return false;
  }
}

/**
 * @brief Reduces a column with aggregation kind `K`, one of the kinds that
 * `reduced_types_of` names
 *
 * The result is null if no element of the column is valid, or if the valid elements are
 * too few for the aggregation (a variance of fewer than `ddof + 1` elements).
 *
 * The definition is in `reductions/kind_reduction.cuh`. Each kind is instantiated in a
 * translation unit of its own.
 *
 * @throw cudf::logic_error if the kind cannot produce `output_dtype` from the column type
 *
 * @tparam K The aggregation kind
 * @param col The column to reduce
 * @param output_dtype The type of the result. A sum is accumulated in this type if it is
 * the column type, and otherwise in `int64_t` or `double` and then cast to it
 * @param init An initial value to combine with the elements, for the kinds whose result
 * is their state
 * @param agg The requested aggregation, which holds any parameters of the kind
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned scalar's device memory
 * @return The reduction as a scalar of type `output_dtype`
 */
template <aggregation::Kind K>
std::unique_ptr<scalar> reduce_kind(column_view const& col,
                                    data_type output_dtype,
                                    std::optional<std::reference_wrapper<scalar const>> init,
                                    reduce_aggregation const& agg,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr);

/**
 * @brief Computes sum with overflow detection of signed integer or decimal elements in input column
 *
 * Returns a struct scalar with {sum: same type as input, overflow: bool} fields.
 * Supported input types: signed integers (int8/16/32/64) and decimals (decimal32/64/128).
 *
 * @throw std::invalid_argument if input column type is not a supported signed integer or decimal
 * @throw std::invalid_argument if `output_type` is not STRUCT
 *
 * @param col input column to compute sum with overflow detection
 * @param output_type data type of return type (must be STRUCT)
 * @param init initial value of the sum
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Struct scalar with sum and overflow flag
 */
std::unique_ptr<scalar> sum_overflow(column_view const& col,
                                     data_type const output_type,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr);

/**
 * @brief Computes index of the minimum element in the input column.
 *
 * If all elements in input column are null, output scalar is null.
 *
 * @param col input column to compute reduction
 * @param dispatch_type The type to dispatch on. For dictionary columns this must be the keys type;
 *                      for all other columns it must equal `col.type()`.
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Index of the minimum element as scalar of type `output_dtype`
 */
std::unique_ptr<scalar> argmin(column_view const& col,
                               data_type dispatch_type,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr);

/**
 * @brief Computes index of the maximum element in the input column.
 *
 * If all elements in input column are null, output scalar is null.
 *
 * @param col input column to compute reduction
 * @param dispatch_type The type to dispatch on. For dictionary columns this must be the keys type;
 *                      for all other columns it must equal `col.type()`.
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Index of the maximum element as scalar of type `output_dtype`
 */
std::unique_ptr<scalar> argmax(column_view const& col,
                               data_type dispatch_type,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr);

/**
 * @brief Computes the minimum and maximum values of the input column
 *
 * @param col input column to compute minmax
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return A pair consisting of the minimum value and the maximum value
 */
std::pair<std::unique_ptr<scalar>, std::unique_ptr<scalar>> minmax(cudf::column_view const& col,
                                                                   cuda::stream_ref stream,
                                                                   cudf::memory_resources mr);

/**
 * @brief Compute frequency for each unique element in the input column.
 *
 * The result histogram is stored in structs column having two children. The first child contains
 * unique elements from the input, and the second child contains their corresponding frequencies.
 *
 * @param input The column to compute histogram
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return A list_scalar storing a structs column as the result histogram
 */
std::unique_ptr<scalar> histogram(column_view const& input,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr);

/**
 * @brief Merge multiple histograms together.
 *
 * @param input The input given as multiple histograms concatenated together
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return A list_scalar storing the result histogram
 */
std::unique_ptr<scalar> merge_histogram(column_view const& input,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr);

/**
 * @brief Returns nth element in input column
 *
 * A negative value `n` is interpreted as `n+count`, where `count` is the number of valid
 * elements in the input column if `null_handling` is `null_policy::EXCLUDE`, else `col.size()`.
 *
 * If all elements in input column are null, output scalar is null.
 *
 * @warning This function is expensive (invokes a kernel launch). So, it is not
 * recommended to be used in performance sensitive code or inside a loop.
 * It takes O(`col.size()`) time and space complexity for nullable column with
 * `null_policy::EXCLUDE` as input.
 *
 * @throw cudf::logic_error if n falls outside the range `[-count, count)` where `count` is the
 * number of valid * elements in the input column if `null_handling` is `null_policy::EXCLUDE`,
 * else `col.size()`.
 *
 * @param col input column to get nth element from
 * @param n index of element to get
 * @param null_handling Indicates if null values will be counted while indexing
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return nth element as scalar
 */
std::unique_ptr<scalar> nth_element(column_view const& col,
                                    size_type n,
                                    null_policy null_handling,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr);

/**
 * @brief Collect input column into a (list) scalar
 *
 * @param col input column to collect from
 * @param null_handling Indicates if null values will be counted while collecting
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return collected list as scalar
 */
std::unique_ptr<scalar> collect_list(column_view const& col,
                                     null_policy null_handling,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr);

/**
 * @brief Merge a bunch of list scalars into single list scalar
 *
 * @param col input list column representing numbers of list scalars to be merged
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return merged list as scalar
 */
std::unique_ptr<scalar> merge_lists(lists_column_view const& col,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr);

/**
 * @brief Collect input column into a (list) scalar without duplicated elements
 *
 * @param col input column to collect from
 * @param null_handling Indicates if null values will be counted while collecting
 * @param nulls_equal Indicates if null values will be considered as equal values
 * @param nans_equal Indicates if nan values will be considered as equal values
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return collected list with unique elements as scalar
 */
std::unique_ptr<scalar> collect_set(column_view const& col,
                                    null_policy null_handling,
                                    null_equality nulls_equal,
                                    nan_equality nans_equal,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr);

/**
 * @brief Merge a bunch of list scalars into single list scalar then drop duplicated elements
 *
 * @param col input list column representing numbers of list scalars to be merged
 * @param nulls_equal Indicates if null values will be considered as equal values
 * @param nans_equal Indicates if nan values will be considered as equal values
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return collected list with unique elements as scalar
 */
std::unique_ptr<scalar> merge_sets(lists_column_view const& col,
                                   null_equality nulls_equal,
                                   nan_equality nans_equal,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr);

/**
 * @brief Computes quantile value of the elements in the input column
 *
 * @see cudf::quantile for additional details
 *
 * @throw std::invalid_argument if the input column type is not an arithmetic type
 *
 * @param col Input column to compute quantile
 * @param quantile_value Quantile value in range [0,1]
 * @param interpolation Interpolation method
 * @param output_type Data type of return type
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Quantile as scalar of type `output_type`
 */
std::unique_ptr<cudf::scalar> quantile(column_view const& col,
                                       double quantile_value,
                                       cudf::interpolation interpolation,
                                       cudf::data_type const output_type,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr);

/**
 * @brief Computes the number of unique elements in the input column
 *
 * @param col Input column to compute the number of unique elements
 * @param null_handling Indicates if null values will be counted while computing the number of
 * unique elements
 * @param output_dtype Data type of return type
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Number of unique elements as scalar of type `output_dtype`
 */
std::unique_ptr<scalar> nunique(column_view const& col,
                                null_policy null_handling,
                                data_type const output_dtype,
                                cuda::stream_ref stream,
                                cudf::memory_resources mr);

/**
 * @brief Returns the number of elements in the input column
 *
 * Returns `col.size()` or `col.size() - col.null_count()` depending on `null_handling`
 *
 * @param col Input column to compute the number of elements
 * @param null_handling Indicates if null values will be included in the count
 * @param output_type Data type of return type
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Number of elements as scalar of type `output_type`
 */
std::unique_ptr<scalar> count(column_view const& col,
                              null_policy null_handling,
                              data_type const output_type,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr);

}  // namespace reduction::detail
}  // namespace cudf

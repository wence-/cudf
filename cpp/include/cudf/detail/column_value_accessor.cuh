/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_view.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <cstdint>

namespace cudf::detail {

/**
 * @brief Device accessor for column elements that also reads dictionary keys directly.
 *
 * For dictionary columns, the host constructor extracts raw pointers to the indices and
 * fixed-width keys so that device lookups avoid `element<dictionary32>`'s full type
 * dispatcher, keeping both runtime and CUDA compile time low.
 *
 * @tparam T Element type of the column, or of its keys for a dictionary column.
 */
template <typename T>
struct column_value_accessor {
  column_device_view col;
  void const* indices{nullptr};  ///< Dictionary indices data (offset-adjusted), or nullptr
  void const* keys{nullptr};     ///< Fixed-width dictionary keys data (offset-adjusted), or nullptr
  type_id index_type{type_id::EMPTY};  ///< Dictionary index type, or EMPTY for non-dictionary

  column_value_accessor(column_view const& host_col, column_device_view const& device_col)
    : col{device_col}
  {
    if (not cudf::is_dictionary(host_col.type()) or host_col.is_empty() or
        host_col.num_children() < 2) {
      return;
    }
    auto const dict     = dictionary_column_view(host_col);
    auto const idx_view = dict.get_indices_annotated();  // sliced as `host_col` is
    auto const key_view = dict.keys();
    index_type          = idx_view.type().id();
    indices = idx_view.head<uint8_t>() + idx_view.offset() * cudf::size_of(idx_view.type());
    if (cudf::is_fixed_width(key_view.type()) and not key_view.is_empty()) {
      keys = key_view.head<uint8_t>() + key_view.offset() * cudf::size_of(key_view.type());
    }
  }

  [[nodiscard]] __device__ T value(size_type row) const
  {
    if (index_type == type_id::EMPTY) { return col.element<T>(row); }
    auto const index = [&]() -> size_type {
      switch (index_type) {
        case type_id::INT8: return static_cast<int8_t const*>(indices)[row];
        case type_id::INT16: return static_cast<int16_t const*>(indices)[row];
        case type_id::INT32: return static_cast<int32_t const*>(indices)[row];
        default: return static_cast<size_type>(static_cast<int64_t const*>(indices)[row]);
      }
    }();
    if constexpr (cudf::is_fixed_width<T>()) {
      return static_cast<T const*>(keys)[index];
    } else {
      return col.child(dictionary_column_view::keys_column_index).template element<T>(index);
    }
  }

  [[nodiscard]] __device__ T operator()(size_type row) const { return value(row); }
};

}  // namespace cudf::detail

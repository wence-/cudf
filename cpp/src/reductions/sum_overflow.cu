/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/aggregation/algebra/monoids.cuh>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/reduction/detail/reduction.cuh>
#include <cudf/reduction/detail/reduction_functions.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/iterator>
#include <cuda/stream>

namespace cudf::reduction::detail {

namespace {

template <typename Source>
std::unique_ptr<cudf::scalar> make_sum_overflow_struct_scalar(
  device_storage_type_t<Source> sum_value,
  bool overflow_value,
  bool sum_is_valid,
  cudf::data_type const& source_type,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto const temp_mr = cudf::get_current_device_resource_ref();

  std::unique_ptr<cudf::scalar> sum_scalar;
  if constexpr (cudf::is_fixed_point<Source>()) {
    sum_scalar = cudf::make_fixed_point_scalar<Source>(
      sum_value, numeric::scale_type{source_type.scale()}, stream, temp_mr);
  } else {
    sum_scalar =
      cudf::make_fixed_width_scalar<Source>(static_cast<Source>(sum_value), stream, temp_mr);
  }
  sum_scalar->set_valid_async(sum_is_valid, stream);
  auto overflow_scalar = cudf::make_fixed_width_scalar<bool>(overflow_value, stream, temp_mr);

  std::vector<std::unique_ptr<cudf::column>> children;
  children.push_back(cudf::make_column_from_scalar(*sum_scalar, 1, stream, temp_mr));
  children.push_back(cudf::make_column_from_scalar(*overflow_scalar, 1, stream, temp_mr));

  std::vector<cudf::column_view> child_views{children[0]->view(), children[1]->view()};
  return cudf::make_struct_scalar(
    cudf::host_span<cudf::column_view const>{child_views}, stream, mr);
}

template <typename Source>
std::unique_ptr<cudf::scalar> sum_overflow_impl(
  column_view const& col,
  std::optional<std::reference_wrapper<scalar const>> init,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  using DeviceType = device_storage_type_t<Source>;

  if (init.has_value() && !init.value().get().is_valid(stream)) {
    return make_sum_overflow_struct_scalar<Source>(
      DeviceType{0}, false, false, col.type(), stream, mr);
  }

  if (col.size() == 0 || col.size() == col.null_count()) {
    return make_sum_overflow_struct_scalar<Source>(
      DeviceType{0}, false, false, col.type(), stream, mr);
  }

  using Leaf      = algebra::sum_overflow<DeviceType>;
  using State     = typename Leaf::state_type;
  auto const leaf = Leaf{};

  auto dcol          = cudf::column_device_view::create(col, stream);
  auto initial_value = leaf.identity();
  if (init.has_value()) {
    auto const& init_scalar = static_cast<cudf::scalar_type_t<Source> const&>(init.value().get());
    initial_value           = leaf.lift(static_cast<DeviceType>(init_scalar.value(stream)));
  }

  cudf::detail::device_scalar<State> dev_result{
    initial_value, stream, cudf::get_current_device_resource_ref()};
  if (col.has_nulls()) {
    reduce_states(make_row_state_iterator(col, *dcol, leaf),
                  col.size(),
                  leaf,
                  initial_value,
                  dev_result.data(),
                  stream);
  } else {
    reduce_states(cuda::transform_iterator(dcol->begin<DeviceType>(), algebra::lift_fn<Leaf>{leaf}),
                  col.size(),
                  leaf,
                  initial_value,
                  dev_result.data(),
                  stream);
  }
  auto const result = dev_result.value(stream);

  // On overflow the sum value is unspecified; the boolean flag is the source of truth.
  return make_sum_overflow_struct_scalar<Source>(
    result.sum, result.wraps != 0, true, col.type(), stream, mr);
}

struct sum_overflow_dispatcher {
  template <cudf::detail::sum_overflow_supported Source>
  std::unique_ptr<cudf::scalar> operator()(column_view const& col,
                                           std::optional<std::reference_wrapper<scalar const>> init,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr) const
  {
    return sum_overflow_impl<Source>(col, init, stream, mr);
  }

  template <typename Source>
    requires(!cudf::detail::sum_overflow_supported<Source>)
  std::unique_ptr<cudf::scalar> operator()(column_view const&,
                                           std::optional<std::reference_wrapper<scalar const>>,
                                           cuda::stream_ref,
                                           cudf::memory_resources) const
  {
    CUDF_FAIL("SUM_OVERFLOW reduction supports only signed integer and decimal types.",
              std::invalid_argument);
  }
};

}  // namespace

std::unique_ptr<cudf::scalar> sum_overflow(column_view const& col,
                                           cudf::data_type const output_dtype,
                                           std::optional<std::reference_wrapper<scalar const>> init,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(output_dtype.id() == type_id::STRUCT,
               "SUM_OVERFLOW output dtype must be STRUCT.",
               std::invalid_argument);
  return cudf::type_dispatcher(col.type(), sum_overflow_dispatcher{}, col, init, stream, mr);
}

}  // namespace cudf::reduction::detail

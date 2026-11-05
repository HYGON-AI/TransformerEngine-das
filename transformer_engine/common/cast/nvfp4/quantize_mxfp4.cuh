/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 * 
 * Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
 * 
 * SPDX-License-Identifier: Apache-2.0
 * Modified by Hygon Information Technology Co., Ltd., 2026.
 ************************************************************************/

/*! \file quantize_mxfp4.cuh
 *  \brief MXFP4 rowwise quantize kernels for HIP.
 */

#ifndef TRANSFORMER_ENGINE_QUANTIZE_MXFP4_CUH_
#define TRANSFORMER_ENGINE_QUANTIZE_MXFP4_CUH_

#if defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#include "core_mxfp4.cuh"

namespace transformer_engine {
namespace dispatch {
namespace mxfp4 {
namespace detail {

using core::compact_to_gemm_swizzled_scale_index;
using core::compute_mxfp4_block_scale;
using core::generate_mxfp4_rng;
using core::kBlockScalingSize;
using core::pack_mxfp4_e2m1x2_scaled;

inline const size_t* get_mxfp4_rng_state(const QuantizationConfig* quant_config) {
  if (quant_config == nullptr || !quant_config->stochastic_rounding) {
    return nullptr;
  }
  NVTE_CHECK(quant_config->rng_state != nullptr,
             "Enabled stochastic rounding without providing RNG state.");
  const Tensor* rng_tensor = convertNVTETensorCheck(quant_config->rng_state);
  NVTE_CHECK(rng_tensor->dtype() == DType::kInt64, "RNG state should contain 2 64-bit values.");
  NVTE_CHECK(rng_tensor->data.shape == std::vector<size_t>{2},
             "Shape of the RNG state should be [2], but got ", rng_tensor->data.shape);
  return reinterpret_cast<const size_t*>(rng_tensor->data.dptr);
}

template <typename InputType, bool kApplyStochasticRounding>
__global__ void quantize_mxfp4_rowwise_kernel(const InputType* __restrict__ input,
                                              uint8_t* __restrict__ output,
                                              e8m0_t* __restrict__ scales, const size_t num_rows,
                                              const size_t row_length, const size_t scale_stride,
                                              const bool swizzled_scales,
                                              const size_t* rng_state) {
  constexpr size_t kScaleDim = kBlockScalingSize;
  const size_t row = blockIdx.y;
  const size_t block_x = blockIdx.x;
  const size_t col_base = block_x * kScaleDim;
  const size_t tid = threadIdx.x;

  if (row >= num_rows || col_base >= row_length) {
    return;
  }

  __shared__ float block_values[kScaleDim];
  __shared__ float encode_scale;

  const size_t col = col_base + tid;
  float value = 0.0f;
  if (col < row_length) {
    value = static_cast<float>(input[row * row_length + col]);
  }
  block_values[tid] = fabsf(value);
  __syncthreads();

  for (int stride = kScaleDim / 2; stride > 0; stride >>= 1) {
    if (tid < static_cast<size_t>(stride)) {
      block_values[tid] = fmaxf(block_values[tid], block_values[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    const auto block_scale = compute_mxfp4_block_scale(block_values[0]);
    const size_t scale_index =
        swizzled_scales ? compact_to_gemm_swizzled_scale_index(row, block_x, scale_stride)
                        : row * scale_stride + block_x;
    scales[scale_index] = block_scale.decode_scale;
    encode_scale = block_scale.encode_scale;
  }
  __syncthreads();

  const size_t rng_sequence =
      tid + (blockIdx.x + blockIdx.y * gridDim.x) * static_cast<size_t>(blockDim.x);
  const uint4 random_uint4 =
      kApplyStochasticRounding ? generate_mxfp4_rng(rng_state, rng_sequence) : uint4{0, 0, 0, 0};

  if (tid < kScaleDim / 2) {
    const size_t col0 = col_base + tid * 2;
    const size_t col1 = col0 + 1;
    float x = 0.0f;
    float y = 0.0f;
    if (col0 < row_length) {
      x = static_cast<float>(input[row * row_length + col0]) * encode_scale;
    }
    if (col1 < row_length) {
      y = static_cast<float>(input[row * row_length + col1]) * encode_scale;
    }
    output[(row * row_length + col0) / 2] =
        pack_mxfp4_e2m1x2_scaled<kApplyStochasticRounding>(x, y, random_uint4.x, random_uint4.y);
  }
}

template <typename InputType>
void launch_mxfp4_rowwise_kernel(const InputType* input, uint8_t* output, e8m0_t* scales,
                                 const size_t num_rows, const size_t row_length,
                                 const size_t scale_stride, const bool swizzled_scales,
                                 const bool use_stochastic_rounding, const size_t* rng_state,
                                 cudaStream_t stream) {
  const dim3 block(kBlockScalingSize);
  const dim3 grid(DIVUP(row_length, static_cast<size_t>(kBlockScalingSize)), num_rows);
  TRANSFORMER_ENGINE_SWITCH_CONDITION(
      use_stochastic_rounding, kApplyStochasticRounding,
      quantize_mxfp4_rowwise_kernel<InputType, kApplyStochasticRounding>
          <<<grid, block, 0, stream>>>(input, output, scales, num_rows, row_length, scale_stride,
                                       swizzled_scales, rng_state););
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace detail

inline void quantize_rowwise(const Tensor& input, const Tensor* noop, Tensor* output,
                             cudaStream_t stream, QuantizationConfig* quant_config = nullptr) {
  (void)noop;

  NVTE_CHECK(output->has_data(), "MXFP4 output tensor must be allocated.");
  NVTE_CHECK(input.has_data(), "Cannot quantize tensor without rowwise data.");
  NVTE_CHECK(is_fp4_dtype(output->data.dtype), "Output must have FP4 type.");
  NVTE_CHECK(output->scale_inv.dptr != nullptr, "Scaling tensor must be allocated");
  NVTE_CHECK(!output->has_columnwise_data(),
             "MXFP4 rowwise-only quantize does not support columnwise output.");

  const size_t rows = input.flat_first_dim();
  const size_t cols = input.flat_last_dim();
  NVTE_CHECK(cols % core::kBlockScalingSize == 0, "Last dim must be divisible by ",
             core::kBlockScalingSize);
  NVTE_CHECK(rows % core::kBlockScalingSize == 0, "First dim must be divisible by ",
             core::kBlockScalingSize);

  const bool use_stochastic_rounding =
      quant_config != nullptr && quant_config->stochastic_rounding;
  const size_t* rng_state = detail::get_mxfp4_rng_state(quant_config);

  if (output->with_gemm_swizzled_scales) {
    NVTE_CHECK_CUDA(cudaMemsetAsync(output->scale_inv.dptr, 0, output->scale_inv.numel(), stream));
  }

  TRANSFORMER_ENGINE_TYPE_SWITCH_INPUT(
      input.data.dtype, InputType,
      detail::launch_mxfp4_rowwise_kernel<InputType>(
          reinterpret_cast<const InputType*>(input.data.dptr),
          reinterpret_cast<uint8_t*>(output->data.dptr),
          reinterpret_cast<e8m0_t*>(output->scale_inv.dptr), rows, cols, output->scale_inv.shape[1],
          output->with_gemm_swizzled_scales, use_stochastic_rounding, rng_state, stream););
}

}  // namespace mxfp4
}  // namespace dispatch
}  // namespace transformer_engine

#endif  // defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#endif  // TRANSFORMER_ENGINE_QUANTIZE_MXFP4_CUH_

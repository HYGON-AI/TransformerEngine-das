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

/*! \file quantize_transpose_mxfp4.cuh
 *  \brief MXFP4 quantize + transpose kernels for HIP.
 */

#ifndef TRANSFORMER_ENGINE_QUANTIZE_TRANSPOSE_MXFP4_CUH_
#define TRANSFORMER_ENGINE_QUANTIZE_TRANSPOSE_MXFP4_CUH_

#if defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#include "core_mxfp4.cuh"
#include "quantize_mxfp4.cuh"

namespace transformer_engine {
namespace dispatch {
namespace mxfp4 {
namespace detail {

using core::compact_to_gemm_swizzled_scale_index;
using core::compute_mxfp4_block_scale;
using core::generate_mxfp4_rng;
using core::kBlockScalingSize;
using core::pack_mxfp4_e2m1x2_scaled;

template <typename InputType, bool kTranspose, bool kApplyStochasticRounding>
__global__ void quantize_transpose_mxfp4_kernel(const InputType* __restrict__ input,
                                                uint8_t* __restrict__ output,
                                                e8m0_t* __restrict__ scales, const size_t num_rows,
                                                const size_t row_length, const size_t scale_stride,
                                                const bool swizzled_scales,
                                                const size_t* rng_state) {
  constexpr size_t kScaleDim = kBlockScalingSize;
  const size_t out_rows = kTranspose ? row_length : num_rows;
  const size_t out_cols = kTranspose ? num_rows : row_length;
  const size_t row = blockIdx.y;
  const size_t block_x = blockIdx.x;
  const size_t col_base = block_x * kScaleDim;
  const size_t tid = threadIdx.x;

  if (row >= out_rows || col_base >= out_cols) {
    return;
  }

  __shared__ float block_values[kScaleDim];
  __shared__ float encode_scale;

  const size_t col = col_base + tid;
  float value = 0.0f;
  if (col < out_cols) {
    const size_t input_row = kTranspose ? col : row;
    const size_t input_col = kTranspose ? row : col;
    value = static_cast<float>(input[input_row * row_length + input_col]);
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
    if (col0 < out_cols) {
      const size_t input_row = kTranspose ? col0 : row;
      const size_t input_col = kTranspose ? row : col0;
      x = static_cast<float>(input[input_row * row_length + input_col]) * encode_scale;
    }
    if (col1 < out_cols) {
      const size_t input_row = kTranspose ? col1 : row;
      const size_t input_col = kTranspose ? row : col1;
      y = static_cast<float>(input[input_row * row_length + input_col]) * encode_scale;
    }
    output[(row * out_cols + col0) / 2] =
        pack_mxfp4_e2m1x2_scaled<kApplyStochasticRounding>(x, y, random_uint4.x, random_uint4.y);
  }
}

template <typename InputType, bool kTranspose, bool kApplyStochasticRounding>
__global__ void quantize_mxfp4_2d_kernel(const InputType* __restrict__ input,
                                         uint8_t* __restrict__ output,
                                         e8m0_t* __restrict__ scales,
                                         const size_t num_rows, const size_t row_length,
                                         const size_t scale_stride, const bool swizzled_scales,
                                         const size_t* rng_state) {
  constexpr size_t kTileDim = kBlockScalingSize;
  const size_t out_rows = kTranspose ? row_length : num_rows;
  const size_t out_cols = kTranspose ? num_rows : row_length;
  const size_t row_base = blockIdx.y * kTileDim;
  const size_t col_base = blockIdx.x * kTileDim;
  const size_t row = row_base + threadIdx.y;
  const size_t col = col_base + threadIdx.x;

  if (row_base >= out_rows || col_base >= out_cols) {
    return;
  }

  __shared__ float block_values[kTileDim * kTileDim];
  __shared__ float encode_scale;
  __shared__ e8m0_t decode_scale;

  const size_t tid = threadIdx.y * blockDim.x + threadIdx.x;
  float value = 0.0f;
  if (row < out_rows && col < out_cols) {
    const size_t input_row = kTranspose ? col : row;
    const size_t input_col = kTranspose ? row : col;
    value = static_cast<float>(input[input_row * row_length + input_col]);
  }
  block_values[tid] = fabsf(value);
  __syncthreads();

  for (int stride = (kTileDim * kTileDim) / 2; stride > 0; stride >>= 1) {
    if (tid < static_cast<size_t>(stride)) {
      block_values[tid] = fmaxf(block_values[tid], block_values[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    const auto block_scale = compute_mxfp4_block_scale(block_values[0]);
    decode_scale = block_scale.decode_scale;
    encode_scale = block_scale.encode_scale;
  }
  __syncthreads();

  if (threadIdx.x == 0 && row < out_rows) {
    const size_t scale_index =
        swizzled_scales ? compact_to_gemm_swizzled_scale_index(row, blockIdx.x, scale_stride)
                        : row * scale_stride + blockIdx.x;
    scales[scale_index] = decode_scale;
  }

  const size_t rng_sequence =
      tid + (blockIdx.x + blockIdx.y * gridDim.x) * static_cast<size_t>(blockDim.x * blockDim.y);
  const uint4 random_uint4 =
      kApplyStochasticRounding ? generate_mxfp4_rng(rng_state, rng_sequence) : uint4{0, 0, 0, 0};

  if (threadIdx.x < kTileDim / 2 && row < out_rows) {
    const size_t col0 = col_base + threadIdx.x * 2;
    const size_t col1 = col0 + 1;
    float x = 0.0f;
    float y = 0.0f;
    if (col0 < out_cols) {
      const size_t input_row = kTranspose ? col0 : row;
      const size_t input_col = kTranspose ? row : col0;
      x = static_cast<float>(input[input_row * row_length + input_col]) * encode_scale;
    }
    if (col1 < out_cols) {
      const size_t input_row = kTranspose ? col1 : row;
      const size_t input_col = kTranspose ? row : col1;
      y = static_cast<float>(input[input_row * row_length + input_col]) * encode_scale;
    }
    output[(row * out_cols + col0) / 2] =
        pack_mxfp4_e2m1x2_scaled<kApplyStochasticRounding>(x, y, random_uint4.x, random_uint4.y);
  }
}

template <typename InputType, bool kTranspose>
void launch_mxfp4_transpose_or_2d_kernel(
    const InputType* input, uint8_t* output, e8m0_t* scales, const size_t num_rows,
    const size_t row_length, const size_t scale_stride, const bool swizzled_scales,
    const bool use_2d_quantization, const bool use_stochastic_rounding, const size_t* rng_state,
    cudaStream_t stream) {
  if (use_2d_quantization) {
    const dim3 block(kBlockScalingSize, kBlockScalingSize);
    const size_t out_rows = kTranspose ? row_length : num_rows;
    const size_t out_cols = kTranspose ? num_rows : row_length;
    const dim3 grid(DIVUP(out_cols, static_cast<size_t>(kBlockScalingSize)),
                    DIVUP(out_rows, static_cast<size_t>(kBlockScalingSize)));
    TRANSFORMER_ENGINE_SWITCH_CONDITION(
        use_stochastic_rounding, kApplyStochasticRounding,
        quantize_mxfp4_2d_kernel<InputType, kTranspose, kApplyStochasticRounding>
            <<<grid, block, 0, stream>>>(input, output, scales, num_rows, row_length, scale_stride,
                                         swizzled_scales, rng_state););
  } else if constexpr (kTranspose) {
    const dim3 block(kBlockScalingSize);
    const dim3 grid(DIVUP(num_rows, static_cast<size_t>(kBlockScalingSize)), row_length);
    TRANSFORMER_ENGINE_SWITCH_CONDITION(
        use_stochastic_rounding, kApplyStochasticRounding,
        quantize_transpose_mxfp4_kernel<InputType, true, kApplyStochasticRounding>
            <<<grid, block, 0, stream>>>(input, output, scales, num_rows, row_length, scale_stride,
                                         swizzled_scales, rng_state););
  } else {
    detail::launch_mxfp4_rowwise_kernel<InputType>(
        input, output, scales, num_rows, row_length, scale_stride, swizzled_scales,
        use_stochastic_rounding, rng_state, stream);
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace detail

inline void quantize_transpose_mxfp4(const Tensor& input, const Tensor* noop, Tensor* output,
                                     cudaStream_t stream, bool use_2d_quantization = false,
                                     QuantizationConfig* quant_config = nullptr) {
  (void)noop;

  NVTE_CHECK(input.has_data(), "Cannot quantize tensor without rowwise data.");
  NVTE_CHECK(output->has_data() || output->has_columnwise_data(),
             "At least one of rowwise or columnwise output must be allocated.");

  const size_t rows = input.flat_first_dim();
  const size_t cols = input.flat_last_dim();
  NVTE_CHECK(cols % core::kBlockScalingSize == 0, "Last dim must be divisible by ",
             core::kBlockScalingSize);
  NVTE_CHECK(rows % core::kBlockScalingSize == 0, "First dim must be divisible by ",
             core::kBlockScalingSize);

  const bool use_stochastic_rounding =
      quant_config != nullptr && quant_config->stochastic_rounding;
  const size_t* rng_state = detail::get_mxfp4_rng_state(quant_config);

  TRANSFORMER_ENGINE_TYPE_SWITCH_INPUT(
      input.data.dtype, InputType,
      if (output->has_data()) {
        NVTE_CHECK(is_fp4_dtype(output->data.dtype), "Output must have FP4 type.");
        NVTE_CHECK(output->scale_inv.dptr != nullptr, "Scaling tensor must be allocated");
        if (output->with_gemm_swizzled_scales) {
          NVTE_CHECK_CUDA(cudaMemsetAsync(output->scale_inv.dptr, 0, output->scale_inv.numel(), stream));
        }
        detail::launch_mxfp4_transpose_or_2d_kernel<InputType, false>(
            reinterpret_cast<const InputType*>(input.data.dptr),
            reinterpret_cast<uint8_t*>(output->data.dptr),
            reinterpret_cast<e8m0_t*>(output->scale_inv.dptr), rows, cols, output->scale_inv.shape[1],
            output->with_gemm_swizzled_scales, use_2d_quantization, use_stochastic_rounding,
            rng_state, stream);
      }
      if (output->has_columnwise_data()) {
        NVTE_CHECK(is_fp4_dtype(output->columnwise_data.dtype),
                   "Transposed output must have FP4 type.");
        NVTE_CHECK(output->columnwise_scale_inv.dptr != nullptr,
                   "Transposed scaling tensor must be allocated");
        if (output->with_gemm_swizzled_scales) {
          NVTE_CHECK_CUDA(cudaMemsetAsync(output->columnwise_scale_inv.dptr, 0,
                                         output->columnwise_scale_inv.numel(), stream));
        }
        detail::launch_mxfp4_transpose_or_2d_kernel<InputType, true>(
            reinterpret_cast<const InputType*>(input.data.dptr),
            reinterpret_cast<uint8_t*>(output->columnwise_data.dptr),
            reinterpret_cast<e8m0_t*>(output->columnwise_scale_inv.dptr), rows, cols,
            output->columnwise_scale_inv.shape[1], output->with_gemm_swizzled_scales,
            use_2d_quantization, use_stochastic_rounding, rng_state, stream);
      });
}

}  // namespace mxfp4
}  // namespace dispatch
}  // namespace transformer_engine

#endif  // defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#endif  // TRANSFORMER_ENGINE_QUANTIZE_TRANSPOSE_MXFP4_CUH_

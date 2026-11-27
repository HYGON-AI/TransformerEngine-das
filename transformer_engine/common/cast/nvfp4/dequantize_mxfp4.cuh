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

/*! \file dequantize_mxfp4.cuh
 *  \brief MXFP4 rowwise dequantize kernels for HIP.
 */

#ifndef TRANSFORMER_ENGINE_DEQUANTIZE_MXFP4_CUH_
#define TRANSFORMER_ENGINE_DEQUANTIZE_MXFP4_CUH_

#if defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#include <hip/hip_fp4.h>

#include "core_mxfp4.cuh"

namespace transformer_engine {
namespace dispatch {
namespace mxfp4 {
namespace detail {

using core::kBlockScalingSize;

template <typename OType>
__global__ void dequantize_mxfp4_rowwise_kernel(const uint8_t* __restrict__ input,
                                                OType* __restrict__ output,
                                                const e8m0_t* __restrict__ scales,
                                                const size_t num_rows, const size_t row_length,
                                                const size_t scale_stride) {
  const size_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t row = blockIdx.y;
  const size_t num_pairs = row_length / 2;

  if (row >= num_rows || pair_idx >= num_pairs) {
    return;
  }

  const size_t col0 = pair_idx * 2;
  const size_t col1 = col0 + 1;
  const size_t block0 = col0 / kBlockScalingSize;
  const size_t block1 = col1 / kBlockScalingSize;
  const float decode_scale0 = ptx::exp2f(scales[row * scale_stride + block0]);
  const float decode_scale1 = ptx::exp2f(scales[row * scale_stride + block1]);

  const uint8_t packed = input[row * num_pairs + pair_idx];
  const float2 vals = fp4e2m1x2_from_storage(packed);

  output[row * row_length + col0] = static_cast<OType>(vals.x * decode_scale0);
  output[row * row_length + col1] = static_cast<OType>(vals.y * decode_scale1);
}

template <typename OType>
void launch_mxfp4_dequantize_rowwise_kernel(const uint8_t* input, OType* output,
                                            const e8m0_t* scales, const size_t num_rows,
                                            const size_t row_length, const size_t scale_stride,
                                            cudaStream_t stream) {
  constexpr size_t kThreads = 256;
  const size_t num_pairs = row_length / 2;
  const dim3 grid(DIVUP(num_pairs, kThreads), num_rows);
  dequantize_mxfp4_rowwise_kernel<OType><<<grid, kThreads, 0, stream>>>(
      input, output, scales, num_rows, row_length, scale_stride);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace detail

inline void dequantize_rowwise(const Tensor& input, Tensor* output, cudaStream_t stream) {
  CheckInputTensor(input, "input");
  CheckOutputTensor(*output, "output");
  NVTE_CHECK(input.data.dtype == DType::kFloat4E2M1, "Input must have FP4 type.");
  NVTE_CHECK(!input.with_gemm_swizzled_scales, "Input must have scales in compact format.");
  NVTE_CHECK(is_high_precision_dtype(output->data.dtype), "Output must be in higher precision.");
  NVTE_CHECK(output->data.shape == input.data.shape, "Input and output shapes need to match.");
  NVTE_CHECK(input.scale_inv.dptr != nullptr, "Scaling tensor must be allocated");

  const size_t num_rows = input.flat_first_dim();
  const size_t row_length = input.flat_last_dim();
  NVTE_CHECK(row_length % core::kBlockScalingSize == 0,
             "Last dimension of FP4 tensors needs to be divisible by ", core::kBlockScalingSize,
             ", but got ", input.data.shape, ".");
  NVTE_CHECK(num_rows % core::kBlockScalingSize == 0,
             "First dimension of FP4 tensors needs to be divisible by ", core::kBlockScalingSize,
             ", but got ", input.data.shape, ".");

  const size_t scale_stride = input.scale_inv.shape.back();
  const uint8_t* input_ptr = reinterpret_cast<const uint8_t*>(input.data.dptr);
  const e8m0_t* scales_ptr = reinterpret_cast<const e8m0_t*>(input.scale_inv.dptr);

  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      output->data.dtype, OType,
      detail::launch_mxfp4_dequantize_rowwise_kernel<OType>(
          input_ptr, reinterpret_cast<OType*>(output->data.dptr), scales_ptr, num_rows, row_length,
          scale_stride, stream););
}

}  // namespace mxfp4
}  // namespace dispatch
}  // namespace transformer_engine

#endif  // defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#endif  // TRANSFORMER_ENGINE_DEQUANTIZE_MXFP4_CUH_

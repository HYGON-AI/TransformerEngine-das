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

/*! \file dequantize_transpose_mxfp4.cuh
 *  \brief MXFP4 columnwise (transposed layout) dequantize kernels for HIP.
 */

#ifndef TRANSFORMER_ENGINE_DEQUANTIZE_TRANSPOSE_MXFP4_CUH_
#define TRANSFORMER_ENGINE_DEQUANTIZE_TRANSPOSE_MXFP4_CUH_

#if defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#include <hip/hip_fp4.h>

#include "core_mxfp4.cuh"

namespace transformer_engine {
namespace dispatch {
namespace mxfp4 {
namespace detail {

using core::kBlockScalingSize;

template <typename OType>
__global__ void dequantize_transpose_mxfp4_kernel(const uint8_t* __restrict__ input,
                                                  OType* __restrict__ output,
                                                  const e8m0_t* __restrict__ scales,
                                                  const size_t num_rows, const size_t row_length,
                                                  const size_t scale_stride) {
  const size_t n = blockIdx.y;
  const size_t m_pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t num_m_pairs = num_rows / 2;

  if (n >= row_length || m_pair_idx >= num_m_pairs) {
    return;
  }

  const size_t m0 = m_pair_idx * 2;
  const size_t m1 = m0 + 1;
  const size_t block_m0 = m0 / kBlockScalingSize;
  const size_t block_m1 = m1 / kBlockScalingSize;
  const float decode_scale0 = ptx::exp2f(scales[n * scale_stride + block_m0]);
  const float decode_scale1 = ptx::exp2f(scales[n * scale_stride + block_m1]);

  const uint8_t packed = input[n * num_m_pairs + m_pair_idx];
  const float2 vals = fp4e2m1x2_from_storage(packed);

  output[m0 * row_length + n] = static_cast<OType>(vals.x * decode_scale0);
  output[m1 * row_length + n] = static_cast<OType>(vals.y * decode_scale1);
}

template <typename OType>
void launch_mxfp4_dequantize_transpose_kernel(const uint8_t* input, OType* output,
                                            const e8m0_t* scales, const size_t num_rows,
                                            const size_t row_length, const size_t scale_stride,
                                            cudaStream_t stream) {
  constexpr size_t kThreads = 256;
  const size_t num_m_pairs = num_rows / 2;
  const dim3 grid(DIVUP(num_m_pairs, kThreads), row_length);
  dequantize_transpose_mxfp4_kernel<OType><<<grid, kThreads, 0, stream>>>(
      input, output, scales, num_rows, row_length, scale_stride);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace detail

inline void dequantize_transpose_mxfp4(const Tensor& input, Tensor* output, cudaStream_t stream) {
  CheckInputTensor(input, "input");
  CheckOutputTensor(*output, "output");
  NVTE_CHECK(input.has_columnwise_data(), "MXFP4 columnwise dequantize requires columnwise data.");
  NVTE_CHECK(is_fp4_dtype(input.columnwise_data.dtype), "Input must have FP4 type.");
  NVTE_CHECK(!input.with_gemm_swizzled_scales, "Input must have scales in compact format.");
  NVTE_CHECK(is_high_precision_dtype(output->data.dtype), "Output must be in higher precision.");
  NVTE_CHECK(input.columnwise_scale_inv.dptr != nullptr, "Scaling tensor must be allocated");

  const size_t num_rows = input.flat_first_dim();
  const size_t row_length = input.flat_last_dim();
  NVTE_CHECK(num_rows % core::kBlockScalingSize == 0,
             "First dimension of FP4 tensors needs to be divisible by ", core::kBlockScalingSize,
             ", but got ", num_rows, ".");
  NVTE_CHECK(row_length % core::kBlockScalingSize == 0,
             "Last dimension of FP4 tensors needs to be divisible by ", core::kBlockScalingSize,
             ", but got ", row_length, ".");
  NVTE_CHECK(output->shape() == input.shape(), "Input and output shapes need to match.");

  const size_t scale_stride = input.columnwise_scale_inv.shape.back();
  const uint8_t* input_ptr = reinterpret_cast<const uint8_t*>(input.columnwise_data.dptr);
  const e8m0_t* scales_ptr = reinterpret_cast<const e8m0_t*>(input.columnwise_scale_inv.dptr);

  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      output->data.dtype, OType,
      detail::launch_mxfp4_dequantize_transpose_kernel<OType>(
          input_ptr, reinterpret_cast<OType*>(output->data.dptr), scales_ptr, num_rows, row_length,
          scale_stride, stream););
}

}  // namespace mxfp4
}  // namespace dispatch
}  // namespace transformer_engine

#endif  // defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#endif  // TRANSFORMER_ENGINE_DEQUANTIZE_TRANSPOSE_MXFP4_CUH_

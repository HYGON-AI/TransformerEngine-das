/*************************************************************************
 * Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_AMD_DETAIL_MATH_H_
#define TRANSFORMER_ENGINE_COMMON_AMD_DETAIL_MATH_H_

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>

#include <cstdint>

namespace transformer_engine {
namespace amd_detail {

// DTK's strict FP32 division sequence; preserve it under reciprocal/fast-math flags.
// Requires round-to-nearest-even and preserved FP32 denormals, as in TE kernels.
__device__ __forceinline__ float fdiv_rn(const float numerator, const float denominator) {
  float result, denominator_scaled, numerator_scaled, reciprocal, quotient, residual;
  uint64_t denominator_scale_flag;
  asm volatile(
      "v_div_scale_f32 %1, %6, %8, %8, %7\n"
      "v_div_scale_f32 %2, vcc, %7, %8, %7\n"
      "v_rcp_f32 %3, %1\n"
      "v_fma_f32 %5, -%1, %3, 1.0\n"
      "v_fmac_f32 %3, %5, %3\n"
      "v_mul_f32 %4, %2, %3\n"
      "v_fma_f32 %5, -%1, %4, %2\n"
      "v_fmac_f32 %4, %5, %3\n"
      "v_fma_f32 %1, -%1, %4, %2\n"
      "v_div_fmas_f32 %1, %1, %3, %4\n"
      "v_div_fixup_f32 %0, %1, %8, %7\n"
      : "=&v"(result), "=&v"(denominator_scaled), "=&v"(numerator_scaled), "=&v"(reciprocal),
        "=&v"(quotient), "=&v"(residual), "=&s"(denominator_scale_flag)
      : "v"(numerator), "v"(denominator)
      : "vcc");
  return result;
}

}  // namespace amd_detail
}  // namespace transformer_engine
#endif  // __HIP_PLATFORM_AMD__

#endif  // TRANSFORMER_ENGINE_COMMON_AMD_DETAIL_MATH_H_

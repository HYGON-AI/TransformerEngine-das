/*************************************************************************
 * Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 ************************************************************************/

#pragma once

#ifdef __HIP_PLATFORM_AMD__

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#define TE_USE_FP4_FALLBACK 1

namespace transformer_engine {
namespace amd_detail {

__host__ __device__ __forceinline__ uint8_t float_to_e2m1(float value) {
  union FloatBits {
    float f;
    uint32_t u;
  };
  const FloatBits bits = {value};

  if ((bits.u & 0x7FFFFFFFu) > 0x7F800000u) {
    return 0x7;
  }

  const bool sign = (bits.u & 0x80000000u) != 0;
  float abs_value = fabsf(value);
  if (abs_value == 0.0f) {
    return sign ? 0x8 : 0x0;
  }

  abs_value = fminf(abs_value, 6.0f);
  const float candidates[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  uint8_t best_code = 0;
  float best_distance = INFINITY;

  for (uint8_t code = 0; code < 8; ++code) {
    const float distance = fabsf(abs_value - candidates[code]);
    const bool candidate_even = (code % 2) == 0;
    if (distance < best_distance || (distance == best_distance && candidate_even)) {
      best_code = code;
      best_distance = distance;
    }
  }

  return static_cast<uint8_t>(best_code | (sign ? 0x8 : 0x0));
}

struct __te_fp4_e2m1 {
  uint8_t data;

  __host__ __device__ __te_fp4_e2m1() = default;
  __host__ __device__ __te_fp4_e2m1(uint8_t value) : data(value) {}
  __host__ __device__ __te_fp4_e2m1(float value) : data(float_to_e2m1(value)) {}
  __host__ __device__ operator uint8_t() const { return data; }
};

struct __te_fp4x2_e2m1 {
  uint8_t data;

  __host__ __device__ __te_fp4x2_e2m1() = default;
  __host__ __device__ explicit __te_fp4x2_e2m1(uint8_t value) : data(value) {}
  __host__ __device__ explicit __te_fp4x2_e2m1(float2 values)
      : data(static_cast<uint8_t>((float_to_e2m1(values.y) << 4) | float_to_e2m1(values.x))) {}
};

struct __te_fp4x4_e2m1 {
  uint16_t data;

  __host__ __device__ __te_fp4x4_e2m1() = default;
  __host__ __device__ explicit __te_fp4x4_e2m1(uint16_t value) : data(value) {}
  __host__ __device__ explicit __te_fp4x4_e2m1(float4 values)
      : data(static_cast<uint16_t>(float_to_e2m1(values.x) | (float_to_e2m1(values.y) << 4) |
                                   (float_to_e2m1(values.z) << 8) |
                                   (float_to_e2m1(values.w) << 12))) {}
};

__host__ __device__ __forceinline__ float decode_e2m1_hip(const uint8_t value) {
  const bool sign = (value & 0x8) != 0;
  const uint8_t magnitude = value & 0x7;
  float decoded = 0.0f;
  switch (magnitude) {
    case 0:
      decoded = 0.0f;
      break;
    case 1:
      decoded = 0.5f;
      break;
    case 2:
      decoded = 1.0f;
      break;
    case 3:
      decoded = 1.5f;
      break;
    case 4:
      decoded = 2.0f;
      break;
    case 5:
      decoded = 3.0f;
      break;
    case 6:
      decoded = 4.0f;
      break;
    case 7:
      decoded = 6.0f;
      break;
  }
  return sign ? -decoded : decoded;
}

__host__ __device__ __forceinline__ float4 fp4e2m1x4_to_float4_hip(const __te_fp4x4_e2m1 value) {
  const uint16_t packed = value.data;
  return make_float4(decode_e2m1_hip(static_cast<uint8_t>(packed & 0xF)),
                     decode_e2m1_hip(static_cast<uint8_t>((packed >> 4) & 0xF)),
                     decode_e2m1_hip(static_cast<uint8_t>((packed >> 8) & 0xF)),
                     decode_e2m1_hip(static_cast<uint8_t>((packed >> 12) & 0xF)));
}

static_assert(sizeof(__te_fp4_e2m1) == 1);
static_assert(sizeof(__te_fp4x2_e2m1) == 1);
static_assert(sizeof(__te_fp4x4_e2m1) == 2);

}  // namespace amd_detail
}  // namespace transformer_engine

#endif  // __HIP_PLATFORM_AMD__

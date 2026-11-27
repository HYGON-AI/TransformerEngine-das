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

/*! \file core_mxfp4.cuh
 *  \brief MXFP4 block scaling helpers.
 */

#ifndef TRANSFORMER_ENGINE_CORE_MXFP4_CUH_
#define TRANSFORMER_ENGINE_CORE_MXFP4_CUH_

#if defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#include <hip/hip_fp4.h>

#include "../../common.h"
#include "../../util/curanddx.hpp"
#include "../../util/ptx.cuh"
#include "../../utils.cuh"

namespace transformer_engine {
namespace dispatch {
namespace mxfp4 {
namespace core {

constexpr int kBlockScalingSize = 32;
constexpr int kScaleTileRows = 128;
constexpr int kScaleTileCols = 4;
constexpr int kScaleSwizzledTileRows = 32;
constexpr int kScaleSwizzledTileCols = 16;

struct Mxfp4BlockScale {
  e8m0_t decode_scale;
  float encode_scale;
};

__device__ __forceinline__ e8m0_t mxfp4_float_to_e8m0(float val) {
  if (isnan(val)) {
    return 0xFF;
  }
  if (isinf(val)) {
    return 0xFE;
  }
  if (val == 0.0f) {
    return 0x00;
  }
  uint32_t val_u32 = *reinterpret_cast<uint32_t*>(&val);
  e8m0_t exponent = (val_u32 >> ptx::FP32_MANTISSA_BITS);
  uint32_t mantissa = val_u32 & 0x7FFFFF;
  if ((mantissa > 0 && exponent != 0xFE) && !(exponent == 0 && mantissa <= 0x400000)) {
    ++exponent;
  }
  return exponent;
}

__device__ __forceinline__ Mxfp4BlockScale compute_mxfp4_block_scale(const float block_amax) {
  using namespace detail;
  constexpr float fp4_max = TypeExtrema<fp4e2m1>::max;
  float decode_scale_val = block_amax / fp4_max;
  if (block_amax == 0.0f) {
    decode_scale_val = 0.0f;
  }
  const e8m0_t decode_scale_e8m0 = mxfp4_float_to_e8m0(decode_scale_val);
  const float decode_scale = ptx::exp2f(decode_scale_e8m0);
  const float encode_scale = decode_scale == 0.0f ? 0.0f : 1.0f / decode_scale;
  return {decode_scale_e8m0, encode_scale};
}

__device__ __forceinline__ uint8_t pack_mxfp4_e2m1x2(const float x, const float y) {
  return fp4e2m1x2_storage(__hip_fp4x2_e2m1(make_float2(x, y)));
}

__device__ __forceinline__ uint8_t float_to_e2m1_stochastic(const float value,
                                                            const uint32_t rbits) {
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
  if (abs_value >= 6.0f) {
    return static_cast<uint8_t>(0x7 | (sign ? 0x8 : 0x0));
  }

  constexpr float candidates[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  uint8_t upper_code = 1;
  while (upper_code < 7 && abs_value > candidates[upper_code]) {
    ++upper_code;
  }
  const uint8_t lower_code = upper_code - 1;
  const float lower = candidates[lower_code];
  const float upper = candidates[upper_code];
  if (abs_value == lower) {
    return static_cast<uint8_t>(lower_code | (sign ? 0x8 : 0x0));
  }
  if (abs_value == upper) {
    return static_cast<uint8_t>(upper_code | (sign ? 0x8 : 0x0));
  }

  const float probability_upper = (abs_value - lower) / (upper - lower);
  const float random = static_cast<float>(rbits) * 0x1.0p-32f;
  const uint8_t magnitude = random < probability_upper ? upper_code : lower_code;
  return static_cast<uint8_t>(magnitude | (sign ? 0x8 : 0x0));
}

template <bool kApplyStochasticRounding>
__device__ __forceinline__ uint8_t pack_mxfp4_e2m1x2_scaled(float x, float y, uint32_t rbits_x,
                                                          uint32_t rbits_y) {
  if constexpr (kApplyStochasticRounding) {
    return static_cast<uint8_t>((float_to_e2m1_stochastic(y, rbits_y) << 4) |
                                float_to_e2m1_stochastic(x, rbits_x));
  }
  return pack_mxfp4_e2m1x2(x, y);
}

__device__ __forceinline__ uint4 generate_mxfp4_rng(const size_t* rng_state,
                                                    const size_t rng_sequence) {
  if (rng_state == nullptr) {
    return uint4{0, 0, 0, 0};
  }
  transformer_engine::curanddx::detail::philox4x32_native_state<10> rng;
  rng.init(rng_state[0], rng_sequence, rng_state[1]);
  return rng.generate4();
}

__device__ __forceinline__ size_t compact_to_gemm_swizzled_scale_index(const size_t row,
                                                                       const size_t scale_col,
                                                                       const size_t scale_stride) {
  const size_t tile_row = row / kScaleTileRows;
  const size_t tile_col = scale_col / kScaleTileCols;
  const size_t row_in_tile = row - tile_row * kScaleTileRows;
  const size_t col_in_tile = scale_col - tile_col * kScaleTileCols;
  const size_t row_in_swizzled_tile = row_in_tile % kScaleSwizzledTileRows;
  const size_t col_in_swizzled_tile =
      (row_in_tile / kScaleSwizzledTileRows) * kScaleTileCols + col_in_tile;
  return tile_row * kScaleTileRows * scale_stride +
         tile_col * kScaleTileRows * kScaleTileCols +
         row_in_swizzled_tile * kScaleSwizzledTileCols + col_in_swizzled_tile;
}

}  // namespace core
}  // namespace mxfp4
}  // namespace dispatch
}  // namespace transformer_engine

#endif  // defined(__HIP_PLATFORM_AMD__) && MXFP4_TYPE_SUPPORTED

#endif  // TRANSFORMER_ENGINE_CORE_MXFP4_CUH_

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

#ifndef TRANSFORMER_ENGINE_HADAMARD_TRANSFORM_UTILS_CUH_
#define TRANSFORMER_ENGINE_HADAMARD_TRANSFORM_UTILS_CUH_

#ifdef __HIP_PLATFORM_AMD__
#include <cfloat>

#include "../cast/nvfp4/core_nvfp4.cuh"

namespace transformer_engine {
namespace detail {
namespace hadamard {

constexpr float k16x16HadamardScale = 0.25f;

__device__ __forceinline__ float hadamard_value(int row, int col, uint16_t sign_mask) {
  const int base_sign = __popc(static_cast<unsigned>(row & col)) & 1;
  const int sign = ((sign_mask >> row) ^ base_sign) & 1;
  return sign ? -k16x16HadamardScale : k16x16HadamardScale;
}

__device__ __forceinline__ bf16 float_to_bf16_rne(float value) {
  union {
    float f;
    uint32_t u32;
  } in = {value};
  const uint32_t lsb = (in.u32 >> 16) & 1u;
  const uint32_t rounded = in.u32 + 0x7fffu + lsb;
  union {
    uint16_t u16;
    bf16 b;
  } out = {static_cast<uint16_t>(rounded >> 16)};
  return out.b;
}

#if TE_USE_FP4_FALLBACK
struct Nvfp4BlockScaleHip {
  fp8e4m3 decode_scale;
  float scale_reciprocal;
};

__device__ __forceinline__ fp8e4m3 cast_nvfp4_scale_to_fp8e4m3_hip(float value) {
  value = fminf(fmaxf(value, 0.0f), TypeExtrema<fp8e4m3>::max);

  uint8_t best_code = 0;
  float best_distance = FLT_MAX;
  for (uint8_t code = 0; code <= 0x7e; ++code) {
    const uint8_t exponent = (code >> 3) & 0x0f;
    const uint8_t mantissa = code & 0x07;
    float candidate = 0.0f;
    if (exponent == 0) {
      candidate = static_cast<float>(mantissa) * 0x1p-9f;
    } else {
      candidate =
          ldexpf(1.0f + static_cast<float>(mantissa) * 0.125f, static_cast<int>(exponent) - 7);
    }
    const float distance = fabsf(value - candidate);
    if (distance < best_distance || (distance == best_distance && (code % 2) == 0)) {
      best_code = code;
      best_distance = distance;
    }
  }

  fp8e4m3 out;
  *reinterpret_cast<uint8_t*>(&out) = best_code;
  return out;
}

__device__ __forceinline__ Nvfp4BlockScaleHip
compute_nvfp4_block_scale_hip(const float block_amax, const float* global_amax_ptr) {
  constexpr float fp4_max_inv = 1.0f / TypeExtrema<fp4e2m1>::max;
  const float global_amax = global_amax_ptr == nullptr ? 0.0f : *global_amax_ptr;
  const float global_encode_scale =
      global_amax_ptr == nullptr
          ? 1.0f
          : dispatch::nvfp4::core::compute_global_encode_scaling_factor_FP4(global_amax);
  const volatile float global_encode_scale_multiplier = global_encode_scale * fp4_max_inv;
  const float scaled_block_decode_scale = block_amax * global_encode_scale_multiplier;
  const fp8e4m3 block_decode_scale_fp8 = cast_nvfp4_scale_to_fp8e4m3_hip(scaled_block_decode_scale);
  const float decode_scale = static_cast<float>(block_decode_scale_fp8);
  const volatile float global_decode_scale = 1.0f / global_encode_scale;
  const volatile float denominator = decode_scale * global_decode_scale;
  const float scale_reciprocal = decode_scale == 0.0f ? 0.0f : 1.0f / denominator;
  return {block_decode_scale_fp8, scale_reciprocal};
}

__device__ __forceinline__ uint8_t float_to_e2m1_stochastic_hip(const float value,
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
__device__ __forceinline__ fp4e2m1x2 pack_fp4e2m1x2_hip(float x, float y, uint32_t rbits_x,
                                                        uint32_t rbits_y) {
  if constexpr (kApplyStochasticRounding) {
    const uint8_t packed =
        static_cast<uint8_t>((float_to_e2m1_stochastic_hip(y, rbits_y) << 4) |
                             float_to_e2m1_stochastic_hip(x, rbits_x));
    return fp4e2m1x2_from_storage(packed);
  } else {
    return fp4e2m1x2(make_float2(x, y));
  }
}

template <bool kEnableSwizzleSFOutput>
__device__ __forceinline__ size_t nvfp4_scale_index_hip(size_t row, size_t scale_col,
                                                        size_t scale_stride) {
  if constexpr (!kEnableSwizzleSFOutput) {
    return row * scale_stride + scale_col;
  }
  // Match the scale permutation [R/128,4,32,C/4,4] -> [R/128,C/4,32,4,4].
  return (row / 128) * 128 * scale_stride + (scale_col / 4) * 512 +
         (row % 32) * 16 + ((row % 128) / 32) * 4 + scale_col % 4;
}

struct GraphSafeGroupNVFP4Scale {
  fp8e4m3 decode_scale;
  float reciprocal;
};

__device__ __forceinline__ GraphSafeGroupNVFP4Scale graph_safe_group_nvfp4_scale(
    const float block_amax, const float global_amax) {
  using transformer_engine::detail::TypeExtrema;
  constexpr float kFP4MaxInv = 1.0f / TypeExtrema<fp4e2m1>::max;
  const float global_encode_scale =
      dispatch::nvfp4::core::compute_global_encode_scaling_factor_FP4(global_amax);
  const volatile float global_encode_scale_multiplier = global_encode_scale * kFP4MaxInv;
  const fp8e4m3 decode_scale =
      static_cast<fp8e4m3>(block_amax * global_encode_scale_multiplier);
  const float decode_scale_float = static_cast<float>(decode_scale);
  const volatile float global_decode_scale = 1.0f / global_encode_scale;
  const volatile float denominator = decode_scale_float * global_decode_scale;
  const float reciprocal = decode_scale_float == 0.0f ? 0.0f : 1.0f / denominator;
  return {decode_scale, reciprocal};
}

template <bool kUseStochasticRounding>
__device__ __forceinline__ uint8_t graph_safe_group_pack_fp4(float first, float second,
                                                             uint32_t first_random_bits,
                                                             uint32_t second_random_bits) {
  if constexpr (kUseStochasticRounding) {
    return static_cast<uint8_t>(
        (float_to_e2m1_stochastic_hip(second, second_random_bits) << 4) |
        float_to_e2m1_stochastic_hip(first, first_random_bits));
  } else {
    return fp4e2m1x2_storage(fp4e2m1x2(make_float2(first, second)));
  }
}

__device__ __forceinline__ size_t graph_safe_group_swizzled_scale_offset(
    const size_t row, const size_t column, const size_t columns) {
  constexpr size_t kRowsPerBaseBlock = 128;
  constexpr size_t kRowsPerColumnBlock = 32;
  constexpr size_t kColumnsPerBlock = 4;
  const size_t row_block = row / kRowsPerBaseBlock;
  const size_t row_remainder = row % kRowsPerBaseBlock;
  const size_t row_quadrant = row_remainder / kRowsPerColumnBlock;
  const size_t row_in_quadrant = row_remainder % kRowsPerColumnBlock;
  const size_t column_block = column / kColumnsPerBlock;
  const size_t column_in_block = column % kColumnsPerBlock;
  const size_t column_block_count = DIVUP(columns, kColumnsPerBlock);
  return ((row_block * column_block_count + column_block) * kRowsPerColumnBlock +
          row_in_quadrant) *
             16 +
         row_quadrant * kColumnsPerBlock + column_in_block;
}

#endif  // TE_USE_FP4_FALLBACK

}  // namespace hadamard
}  // namespace detail
}  // namespace transformer_engine
#else
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "common/common.h"
#include "common/util/ptx.cuh"
#include "common/utils.cuh"

namespace transformer_engine {

constexpr float k16x16HadamardScale = 0.25f;

template <bool kTranspose>
__device__ __forceinline__ void ldmatrix_x4_m8n8_shared_b16(uint32_t& a0, uint32_t& a1,
                                                            uint32_t& a2, uint32_t& a3,
                                                            void* addr) {
  auto smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
  if constexpr (kTranspose) {
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(smem_addr));
  } else {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(smem_addr));
  }
}

template <bool kTranspose>
__device__ __forceinline__ void load_matrix_16x16_from_shared(uint32_t& a0, uint32_t& a1,
                                                              uint32_t& a2, uint32_t& a3,
                                                              void* addr, uint32_t stride) {
  if constexpr (kTranspose) {
    asm volatile(
        "wmma.load.a.sync.aligned.col.m16n16k16.shared::cta.bf16 "
        "{%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "l"(addr), "r"(stride));
  } else {
    asm volatile(
        "wmma.load.a.sync.aligned.row.m16n16k16.shared::cta.bf16 "
        "{%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "l"(addr), "r"(stride));
  }
}

template <bool kTranspose>
__device__ __forceinline__ void store_matrix_16x16_to_global(uint32_t& a0, uint32_t& a1,
                                                             uint32_t& a2, uint32_t& a3, void* addr,
                                                             uint32_t stride) {
  if constexpr (kTranspose) {
    asm volatile("wmma.store.d.sync.aligned.col.m16n16k16.global.f16 [%0], {%1, %2, %3, %4}, %5;\n"
                 :
                 : "l"(addr), "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(stride));
  } else {
    asm volatile("wmma.store.d.sync.aligned.row.m16n16k16.global.f16 [%0], {%1, %2, %3, %4}, %5;\n"
                 :
                 : "l"(addr), "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(stride));
  }
}

__device__ __forceinline__ void matrix_transpose_m8_n8_b16_inplace(uint32_t& a0) {
  asm volatile(
      "movmatrix.sync.aligned.m8n8.trans.b16 "
      "%0, %1;\n\t"
      : "=r"(a0)
      : "r"(a0));
}

__device__ __forceinline__ void unpack_max_of_packed_bf16(uint32_t& packed_bf16, float& float_dst) {
  __nv_bfloat162 bf16x2 = *reinterpret_cast<__nv_bfloat162*>(&packed_bf16);
  float f_a = __bfloat162float(bf16x2.x);
  float f_b = __bfloat162float(bf16x2.y);
  asm volatile("max.xorsign.abs.f32 %0, %1, %2;\n\t" : "=f"(float_dst) : "f"(f_a), "f"(f_b));
  float_dst = fabsf(float_dst);
}

template <bool kCalculateAmax>
__device__ __forceinline__ void mma_m16_n16_k16_b16_b16_b16_noacc(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t& b0, uint32_t& b1,
    uint32_t& b2, uint32_t& b3, uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
    uint32_t& amax_result) {
  uint32_t zero = 0;
  uint32_t temp0, temp1, temp2, temp3, temp4, temp5, temp6, temp7;
  asm volatile(
      "wmma.mma.sync.aligned.row.row.m16n16k16.f32.bf16.bf16.f32 \n"
      "{%0, %1, %2, %3, %4, %5, %6, %7}, \n"
      "{%8, %9, %10, %11}, \n"
      "{%12, %13, %14, %15}, \n"
      "{%16, %17, %18, %19, %20, %21, %22, %23};\n\t"
      : "=r"(temp0), "=r"(temp1), "=r"(temp2), "=r"(temp3), "=r"(temp4), "=r"(temp5), "=r"(temp6),
        "=r"(temp7)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(zero),
        "r"(zero), "r"(zero), "r"(zero), "r"(zero), "r"(zero), "r"(zero), "r"(zero));
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n\t" : "=r"(c0) : "r"(temp1), "r"(temp0));
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n\t" : "=r"(c1) : "r"(temp3), "r"(temp2));
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n\t" : "=r"(c2) : "r"(temp5), "r"(temp4));
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n\t" : "=r"(c3) : "r"(temp7), "r"(temp6));
  if constexpr (kCalculateAmax) {
    uint32_t max_even;
    uint32_t max_odd;
    // Reduction tree to amax(abs(result)) into bf16x2 reg outparam.
    asm volatile("max.xorsign.abs.bf16x2 %0, %1, %2;\n\t" : "=r"(max_even) : "r"(c0), "r"(c2));
    asm volatile("max.xorsign.abs.bf16x2 %0, %1, %2;\n\t" : "=r"(max_odd) : "r"(c1), "r"(c3));
    // N.B. mma is only called up to once per thread for identity and transpose respectively, so
    // we don't have to accumulate into amax_result and can directly store into it.
    asm volatile("max.xorsign.abs.bf16x2 %0, %1, %2;\n\t"
                 : "=r"(amax_result)
                 : "r"(max_even), "r"(max_odd));
  }
}

template <bool kReturnIdentity, bool kReturnTransposed, bool kInverseHadamardIdentity,
          bool kInverseHadamardTransposed>
__device__ __forceinline__ void get_hadamard_matrix_fragment(uint32_t* had_frag_i,
                                                             uint16_t random_sign_mask,
                                                             uint32_t* had_frag_t,
                                                             uint16_t random_sign_mask_t) {
  int32_t tid = threadIdx.x % 32;  // Local tid
  float temp_i[2];
  float temp_t[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    // i is the vertical fragment index.
    // For a 16x16 matrix matrix fragment, 4 threads fill a fragment of 8 BF16 vals.
    uint32_t r = i * 8 + tid / 4;

#pragma unroll
    for (int j = 0; j < 2; j++) {
#pragma unroll
      for (int k = 0; k < 2; k++) {
        // k is column position [0, 1] within a quad of 2 BF16s  stored together in 32 bits.
        // j is the column fragment idx selecting between even and odd fragments.
        // j increments 8 columns by switching fragments.
        uint32_t c = j * 8 + k + tid % 4 * 2;
        // 1 -> -1.0f, 0 -> 1.0f
        int32_t base_sign = __popc(r & c);
        if constexpr (kReturnIdentity) {
          int32_t sign_i;
          // Because tensor cores want the dot product dimension,
          // contiguous, the regular, non-inverse hadamard swaps
          // signs of columns and rows for inverse. In a simple reference,
          // x.reshape(-1, 16) @ sign @ H16, this would be opposite but
          // (sign @ H16) is transposed in this fragment.
          if constexpr (kInverseHadamardIdentity) {
            sign_i = ((random_sign_mask >> r) ^ base_sign);
          } else {
            sign_i = ((random_sign_mask >> c) ^ base_sign);
          }
          temp_i[k] = copysignf(k16x16HadamardScale, __int_as_float(sign_i << 31));
        }
        if constexpr (kReturnTransposed) {
          int32_t sign_t;
          if constexpr (kInverseHadamardTransposed) {
            sign_t = ((random_sign_mask_t >> r) ^ base_sign);
          } else {
            sign_t = ((random_sign_mask_t >> c) ^ base_sign);
          }
          temp_t[k] = copysignf(k16x16HadamardScale, __int_as_float(sign_t << 31));
        }
      }

      if constexpr (kReturnIdentity) {
        asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n\t"
                     : "=r"(had_frag_i[i * 2 + j])
                     : "f"(temp_i[1]), "f"(temp_i[0]));
      }
      if constexpr (kReturnTransposed) {
        asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n\t"
                     : "=r"(had_frag_t[i * 2 + j])
                     : "f"(temp_t[1]), "f"(temp_t[0]));
      }
    }
  }
}

__device__ __forceinline__ uint32_t swizzle_128B_atom_32B(uint32_t gmem_row_idx,
                                                          uint32_t gmem_col_idx) {
  uint32_t smem_row_idx = gmem_row_idx;
  uint32_t xor_factor = (smem_row_idx * 2) % 8;
  uint32_t smem_col_idx = gmem_col_idx ^ xor_factor;
  return smem_row_idx * 8 + smem_col_idx;
}

}  // namespace transformer_engine

#endif  // __HIP_PLATFORM_AMD__

#endif  // TRANSFORMER_ENGINE_HADAMARD_TRANSFORM_UTILS_CUH_

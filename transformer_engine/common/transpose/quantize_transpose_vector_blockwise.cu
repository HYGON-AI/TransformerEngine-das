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

#include <cuda.h>
#ifndef __HIP_PLATFORM_AMD__
#include <cudaTypedefs.h>
#endif
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#ifdef __HIP_PLATFORM_AMD__
#include <condition_variable>
#include <type_traits>
#else
#include <cuda/barrier>
#endif
#include <utility>

#include "common/common.h"
#include "common/recipe/recipe_common.cuh"
#include "common/transpose/cast_transpose.h"
#include "common/util/cuda_runtime.h"
#include "common/utils.cuh"
#ifdef __HIP_PLATFORM_AMD__
#include "common/intrinsic_mls_ds.h"
#endif
#include <cassert> 

namespace transformer_engine {
namespace {

using transformer_engine::detail::FP8BlockwiseColumnwiseOption;
using transformer_engine::detail::FP8BlockwiseRowwiseOption;

// clang-format off
/*

Step 1: Load input to shared memory
* shard memory: 128x128 elements with type=InputType (below graph doesn't consider padding)
* 8 warps
* Loop 8 times
* What each thread does in each loop:
    * 8 elements are read from the input at a time
    * 2 elements are written to the shared memory at a time, for a total of 4 times
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|  T0   |  T1   |  T2   |  T3   |  T4   |  T5   |  T6   |  T7   |  T8   |  T9   |  T10  |  T11  |  T12  |  T13  |  T14  |  T15  |
|  T16  |  T17  |  T18  |  T19  |  T20  |  T21  |  T22  |  T23  |  T24  |  T25  |  T26  |  T27  |  T28  |  T29  |  T30  |  T31  |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                             Warp 1                                                            |
|                                                                                                                               |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                             Warp 7                                                            |
|                                                                                                                               |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                          Loop 8 times                                                         |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+

Step 2: Cast and store to output_c
* shard memory: 128x128 elements with type=InputType (below graph doesn't consider padding)
* 8 warps
* Loop 4 times
* What each thread does in each loop:
    * 2 elements are read from the shared memory at a time, for a total of 8 times
    * Every 8 consecutive threads do reduction and calculate the amax of each row
    * 16 elements are quantized and wsrite to output_c at a time
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|      T0       |      T1       |      T2       |      T3       |      T4       |      T5       |      T6       |      T7       |
|      T8       |      T9       |      T10      |      T11      |      T12      |      T13      |      T14      |      T15      |
|      T16      |      T17      |      T18      |      T19      |      T20      |      T21      |      T22      |      T23      |
|      T24      |      T25      |      T26      |      T27      |      T28      |      T29      |      T30      |      T31      |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                                                                                               |
|                                                             Warp 1                                                            |
|                                                                                                                               |
|                                                                                                                               |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                                                                                               |
|                                                             Warp 7                                                            |
|                                                                                                                               |
|                                                                                                                               |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                          Loop 4 times                                                         |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+

Step 3 (if columnwise transpose is True, GEMM_READY): Transpose, cast and store to output_t
* shard memory: 128x128 elements with type=InputType (below graph doesn't consider padding)
* 8 warps
* Loop 2 times
* What each thread does in each loop:
    * 2 elements (in a row) are read from the shared memory at a time, for a total of 16 times
    * Every 8 consecutive threads do reduction and calculate the amax of each column
    * 16 elements are quantized and write to output_t at a time, for a total of 2 times
+------8 elements-------+------8 elements-------+-----40 elements-------+------8 elements-------+------8 elements-------+------8 elements-------+-----40 elements-------+------8 elements-------+
| T0  | T8  | T16 | T24 |                       |                       |                       | T0  | T8  | T16 | T24 |                       |                       |                       |
| T1  | T9  | T17 | T25 |                       |                       |                       | T1  | T9  | T17 | T25 |                       |                       |                       |
| T2  | T10 | T18 | T26 |                       |                       |                       | T2  | T10 | T18 | T26 |                       |                       |                       |
| T3  | T11 | T19 | T27 |        Warp 1         |         ...           |        Warp 7         | T3  | T11 | T19 | T27 |        Warp 1         |         ...           |        Warp 7         |
| T4  | T12 | T20 | T28 |                       |                       |                       | T4  | T12 | T20 | T28 |                       |                       |                       |
| T5  | T13 | T21 | T29 |                       |                       |                       | T5  | T13 | T21 | T29 |                       |                       |                       |
| T6  | T14 | T22 | T30 |                       |                       |                       | T6  | T14 | T22 | T30 |                       |                       |                       |
| T7  | T15 | T23 | T31 |                       |                       |                       | T7  | T15 | T23 | T31 |                       |                       |                       |
+-----------------------+-----------------------+-----------------------+-----------------------+-----------------------+-----------------------+-----------------------+-----------------------+

Step 3 (if columnwise transpose is False, COMPACT format): Skip Transpose, cast and store to output_t
* shard memory: 128x128 elements with type=InputType (below graph doesn't consider padding)
* 8 warps
* Loop 1 times
* What each thread does in each loop:
    * 16 elements (in a row) are read from the shared memory, for a total of 4 rows,
    * it needs 8 reads in smem to get 16 elements in a row, thread tile shape is 16x4
    * Every 32 consecutive threads in a warp do reduction and calculate the amax of each column,
    * so each thread will do warp shuffle 16 times to get the amax of each column
    * 16 elements are quantized and write to output_t at a time, for a total of 4 times
+------16 elements-------+------16 elements-------+-----80 elements-----+------16 elements------+
|           T0          |                       |                       |                       |
|           T1          |                       |                       |                       |
|           T2          |                       |                       |                       |
|           T3          |                       |                       |                       |
|           T4          |                       |                       |                       |
|           T5          |                       |                       |                       |
|           T6          |                       |                       |                       |
|           T7          |                       |                       |                       |
|           ...         |                       |                       |                       |
|           T31         |                       |                       |                       |
+-----------------------+-----------------------+-----------------------+-----------------------+

*/
// clang-format on

constexpr size_t kThreadsPerWarp = 32;

// Hyperparameters for performance tuning
constexpr int kTileDim64 = 64;
constexpr int kTileDim = 128;  // Fixed to 128 beacause we are using 1x128 and 128x1 quantization
constexpr int kNVecIn = 8;     // The number of elements each LDG touches
constexpr int kNVecOut = 16;   // The number of elements each STG touches
constexpr int kNVecSMem = 2;   // The number of elements each LDS/STS touches 
constexpr int kThreadsPerBlock = 256;  // Thread block size, 8 warps in total

// Auto-calculated constants, do not modify directly)
static_assert(kNVecIn % kNVecSMem == 0, "kNVecIn must be divisible by kNVecSMem");
static_assert(kNVecOut % kNVecSMem == 0, "kNVecOut must be divisible by kNVecSMem");
constexpr int kSMemRow = kTileDim;
constexpr int kSMemCol = (kTileDim / kNVecSMem);  //+1 for bank conflict avoidance
constexpr int kSMemSize = kSMemRow * kSMemCol * kNVecSMem;
constexpr int kNumThreadsLoad = kTileDim / kNVecIn;
constexpr int kNumThreadsStore = kTileDim / kNVecOut;
static_assert(kNumThreadsLoad <= kThreadsPerWarp, "kNumThreadsLoad must be <= kThreadsPerWarp");
static_assert(kNumThreadsStore <= kThreadsPerWarp, "kNumThreadsStore must be <= kThreadsPerWarp");
constexpr int kNumWarps = kThreadsPerBlock / kThreadsPerWarp;

constexpr int kSMemRow64 = kTileDim64;
constexpr int kSMemCol64 = (kTileDim64 / kNVecSMem) + 1;
constexpr int kSMemSize64 = kSMemRow64 * kSMemCol64 * kNVecSMem;
constexpr int kNumThreadsLoad64 = kTileDim64 / kNVecIn;
constexpr int kNumThreadsStore64 = kTileDim64 / kNVecOut;
static_assert(kNumThreadsLoad64 <= kThreadsPerWarp, "kNumThreadsLoad64 must be <= kThreadsPerWarp");
static_assert(kNumThreadsStore64 <= kThreadsPerWarp,
              "kNumThreadsStore64 must be <= kThreadsPerWarp");

#if defined(__HIP_PLATFORM_AMD__)
// tile_major: one uint16 word per MLS b16 lane; layout matches
// inline_matrix_load_32x32_b16_lds<R=0,T=1> into LDS (see Step 1 MLS).
template <typename SMemVec, typename IType>
__forceinline__ __device__ SMemVec te_load_smem_vec(const SMemVec* smem, const IType* smem_scalar,
                                                    int r, int c, bool tile_major_layout) {
  if (!tile_major_layout) {
    return smem[r * kSMemCol + c];
  }
  constexpr int kMlsTile = 32;
  constexpr int kTilesPerDimMls = kTileDim / kMlsTile;
  constexpr int kElementBytes = sizeof(IType);
  constexpr int kWordsPerElem = kElementBytes / sizeof(uint16_t);
  constexpr int kPartCols = kMlsTile / kWordsPerElem;
  const int col0 = c * kNVecSMem;
  const int tile_row = r / kMlsTile;
  const int in_tile_row = r % kMlsTile;
  const uint16_t* words = reinterpret_cast<const uint16_t*>(smem_scalar);
  SMemVec out;
  if constexpr (sizeof(IType) == 2 && kNVecSMem == 2) {
    const int tile_row_fast = r >> 5;
    const int in_tile_row_fast = r & 31;
    const int tile_col0 = col0 >> 5;
    const int in_tile_col0 = col0 & 31;
    const int tile_id0 = tile_row_fast * kTilesPerDimMls + tile_col0;
    const int word_idx0 = tile_id0 * kMlsTile * kMlsTile + in_tile_row_fast * kMlsTile + in_tile_col0;

    union {
      uint16_t u16;
      IType v;
    } cvt0, cvt1;
    cvt0.u16 = words[word_idx0];
    cvt1.u16 = words[word_idx0 + 1];
    out.data.elt[0] = cvt0.v;
    out.data.elt[1] = cvt1.v;
    return out;
  }
  if constexpr (sizeof(IType) == 4 && kNVecSMem == 2) {
    const int tile_row_fast = r >> 5;
    const int in_tile_row_fast = r & 31;
    const int tile_col0 = col0 >> 5;
    const int in_tile_col0 = col0 & 31;
    const int tile_id0 = tile_row_fast * kTilesPerDimMls + tile_col0;
    const int part0 = in_tile_col0 >> 4;
    const int c_in_part0 = in_tile_col0 & 15;
    const int word_idx0 =
        ((tile_id0 << 1) + part0) * kMlsTile * kMlsTile + in_tile_row_fast * kMlsTile +
        (c_in_part0 << 1);

    const int elem_col1 = col0 + 1;
    const int tile_col1 = elem_col1 >> 5;
    const int in_tile_col1 = elem_col1 & 31;
    const int tile_id1 = tile_row_fast * kTilesPerDimMls + tile_col1;
    const int part1 = in_tile_col1 >> 4;
    const int c_in_part1 = in_tile_col1 & 15;
    const int word_idx1 =
        ((tile_id1 << 1) + part1) * kMlsTile * kMlsTile + in_tile_row_fast * kMlsTile +
        (c_in_part1 << 1);

    union {
      uint32_t u32;
      IType v;
    } cvt0, cvt1;
    cvt0.u32 = static_cast<uint32_t>(words[word_idx0]) |
               (static_cast<uint32_t>(words[word_idx0 + 1]) << 16);
    cvt1.u32 = static_cast<uint32_t>(words[word_idx1]) |
               (static_cast<uint32_t>(words[word_idx1 + 1]) << 16);
    out.data.elt[0] = cvt0.v;
    out.data.elt[1] = cvt1.v;
    return out;
  }
  #pragma unroll
  for (int j = 0; j < kNVecSMem; ++j) {
    const int elem_col = col0 + j;
    const int tile_col = elem_col / kMlsTile;
    const int in_tile_col = elem_col % kMlsTile;
    const int tile_id = tile_row * kTilesPerDimMls + tile_col;
    const int part = in_tile_col / kPartCols;
    const int c_in_part = in_tile_col % kPartCols;
    const int word_idx = (tile_id * kWordsPerElem + part) * kMlsTile * kMlsTile +
                         in_tile_row * kMlsTile + c_in_part * kWordsPerElem;
    if constexpr (sizeof(IType) == 2) {
      union {
        uint16_t u16;
        IType v;
      } cvt;
      cvt.u16 = words[word_idx];
      out.data.elt[j] = cvt.v;
    } else {
      union {
        uint32_t u32;
        IType v;
      } cvt;
      cvt.u32 = static_cast<uint32_t>(words[word_idx]) |
                (static_cast<uint32_t>(words[word_idx + 1]) << 16);
      out.data.elt[j] = cvt.v;
    }
  }
  return out;
}

#endif

template <bool kAligned, typename CType, typename IType, typename OType>
__global__ void __launch_bounds__(kThreadsPerBlock) block_scaled_1d_cast_transpose_kernel(
    const IType* const input, OType* const output_c, OType* const output_t,
    CType* const tile_scales_inv_c, CType* const tile_scales_inv_t, const size_t row_length,
    const size_t num_rows, const size_t scale_stride_x, const size_t scale_stride_y,
    const size_t scale_t_stride_x, const size_t scale_t_stride_y, const float epsilon,
    FP8BlockwiseRowwiseOption rowwise_option, FP8BlockwiseColumnwiseOption columnwise_option,
    const bool pow_2_scaling, const float* noop_ptr) {
  // skip execution if noop
  if (noop_ptr != nullptr && noop_ptr[0] == 1.0f) {
    return;
  }

  bool return_rowwise = rowwise_option != FP8BlockwiseRowwiseOption::NONE;
  bool return_columnwise_gemm_ready =
      columnwise_option == FP8BlockwiseColumnwiseOption::COLUMNWISE_GEMM_READY;
  bool return_columnwise_compact =
      columnwise_option == FP8BlockwiseColumnwiseOption::COLUMNWISE_COMPACT;

  using SMemVec = Vec<IType, kNVecSMem>;
  using OVec = Vec<OType, kNVecOut>;
  union IVec {
    Vec<IType, kNVecIn> input_type;
    Vec<SMemVec, kNVecIn / kNVecSMem> smem_type;
  };

  extern __shared__ char smem_base[];
  SMemVec* smem = reinterpret_cast<SMemVec*>(&smem_base[0]);
  IType* smem_scalar = reinterpret_cast<IType*>(smem);
  bool smem_tile_major_layout = false;

  // Step 1: Load input to shared memory
  {
    bool used_mls_fastpath = false;
#if defined(__gfx938__)
    // MLS is a 16-bit granularity load. We support both 2-byte and 4-byte inputs
    // using the same word-granularity formula.
    // NOTE: inline_matrix_load_32x32_b16_lds is only available on gfx938
    if constexpr (sizeof(IType) == 2 || sizeof(IType) == 4) {
        {
          constexpr int kWaveSizeMls = 64;
          constexpr int kWavesPerBlockMls = kThreadsPerBlock / kWaveSizeMls;
          constexpr int kMlsTile = 32;
          constexpr int kMlsTileElems = kMlsTile * kMlsTile;
          constexpr int kElementBytesMls = sizeof(IType);
          constexpr int kWordsPerElemMls = kElementBytesMls / sizeof(uint16_t);
          constexpr int kPartsMls = kWordsPerElemMls;
          constexpr int kPartColsMls = kMlsTile / kPartsMls;
          constexpr int kTilesPerDimMls = kTileDim / kMlsTile;
          constexpr int kTotalTilesMls = kTilesPerDimMls * kTilesPerDimMls;
          constexpr int kNumItersMls =
              (kTotalTilesMls + kWavesPerBlockMls - 1) / kWavesPerBlockMls;
          static_assert(kTileDim % kMlsTile == 0, "kTileDim must be divisible by 32 for MLS tiling");
          static_assert(kThreadsPerBlock % kWaveSizeMls == 0,
                        "kThreadsPerBlock must be divisible by 64 for MLS");

          const int tid = static_cast<int>(threadIdx.x);
          // const int wave_id = tid / kWaveSizeMls;
          const int wave_id = __builtin_amdgcn_readfirstlane(tid / kWaveSizeMls);

          vec4_uint global_ptr;
          *(uint64_t*)&global_ptr = reinterpret_cast<uint64_t>(input);
          uint16_t* mls_words = reinterpret_cast<uint16_t*>(smem_base);
          // With correct m_filter/nm_filter for R=0,T=1, bf16 single 32×32 MLS
          // on column-tail blocks can still fault on gfx938; keep scalar Step1
          // for ragged bf16 until a 32×16 MLS path matches LDS/layout.
          const bool bf16_skip_mls_ragged =
              !kAligned && sizeof(IType) == 2;
          if (!bf16_skip_mls_ragged) {
          #pragma unroll
          for (int iter = 0; iter < kNumItersMls; ++iter) {
            const int tile_gid = iter * kWavesPerBlockMls + wave_id;
            if (tile_gid < kTotalTilesMls) {
              const int tile_row = tile_gid / kTilesPerDimMls;
              const int tile_col = tile_gid % kTilesPerDimMls;
              const int tile_row0 = tile_row * kMlsTile;
              const int tile_col0 = tile_col * kMlsTile;
              const size_t global_row0 = static_cast<size_t>(blockIdx.y) * kTileDim + tile_row0;
              const size_t global_col0 = static_cast<size_t>(blockIdx.x) * kTileDim + tile_col0;

              vec4_uint srsrc;
              srsrc[2] = static_cast<uint32_t>(row_length * kWordsPerElemMls);
              if constexpr (kAligned) {
                srsrc[3] = 0u;
                #pragma unroll
                for (int p = 0; p < kPartsMls; ++p) {
                  const size_t part_col0 = global_col0 + p * kPartColsMls;
                  const size_t part_element_offset = global_row0 * row_length + part_col0;
                  *(uint64_t*)&srsrc = *(uint64_t*)&global_ptr + part_element_offset * sizeof(IType);
                  const int lds_word_offset = (tile_gid * kPartsMls + p) * kMlsTileElems;
                  int lds_offset = __builtin_amdgcn_readfirstlane(
                      lds_word_offset * static_cast<int>(sizeof(uint16_t)));
                  inline_matrix_load_32x32_b16_lds<0, 1>(mls_words, srsrc, lds_offset, 0);
                }
              } else {
                // Row-major buffer: logical M×N with M = num_rows, N = row_length.
                // We use inline_matrix_load_32x32_b16_lds<R=0, T=1> (same meaning
                // as docs: R=0, T=1). Then vs matrix axes:
                //   - Tail past **N** (columns)  -> m_filter  in srsrc[3][7:0]
                //   - Tail past **M** (rows)     -> nm_filter in srsrc[3][15:8]
                // Units: pad counts in **IType elements** (slides: pad to full
                // tile; e.g. 32×32). May need one or both filters.
                //
                // HW MLS bug: if this wave’s tile is fully outside the tensor,
                // read from **this iter’s wave0 tile** (tile_gid = iter*4+0) so
                // the address is in-range; if wave0 is also fully OOB, use
                // tile 0 of the 128×128 block.
                const int wave0_tile_gid = iter * kWavesPerBlockMls;
                const int nm_before = static_cast<int>(global_row0 + kMlsTile - num_rows);
                const bool row_fully_oob = nm_before >= 32;
                const bool col_fully_oob = global_col0 >= row_length;
                const int orig_tile_row = tile_gid / kTilesPerDimMls;
                const int orig_tile_col = tile_gid % kTilesPerDimMls;
                int real_tile_gid = tile_gid;
                if (row_fully_oob && col_fully_oob) {
                  real_tile_gid = (wave_id != 0) ? wave0_tile_gid : 0;
                } else if (row_fully_oob) {
                  real_tile_gid = orig_tile_col;
                } else if (col_fully_oob) {
                  real_tile_gid = orig_tile_row * kTilesPerDimMls;
                }
                const int real_tile_row = real_tile_gid / kTilesPerDimMls;
                const int real_tile_col = real_tile_gid % kTilesPerDimMls;
                const size_t safe_global_row0 =
                    static_cast<size_t>(blockIdx.y) * kTileDim + real_tile_row * kMlsTile;
                const size_t safe_global_col0 =
                    static_cast<size_t>(blockIdx.x) * kTileDim + real_tile_col * kMlsTile;
                const int nm_filter = inline_min_max<0, 32>(
                    static_cast<int>(safe_global_row0 + kMlsTile - num_rows));

                #pragma unroll
                for (int p = 0; p < kPartsMls; ++p) {
                  const size_t part_col0 = safe_global_col0 + p * kPartColsMls;
                  const int valid_part_cols = inline_min_max<0, kPartColsMls>(
                      static_cast<int>(row_length > part_col0 ? row_length - part_col0 : 0));
                  const int m_filter =
                      inline_min_max<0, 32>(kPartColsMls - valid_part_cols);
                  const size_t part_element_offset = safe_global_row0 * row_length + part_col0;
                  *(uint64_t*)&srsrc = VA_LIMIT_BITS(
                      *(uint64_t*)&global_ptr + part_element_offset * sizeof(IType));
                  srsrc[2] = static_cast<uint32_t>(row_length * kWordsPerElemMls);
                  srsrc[3] = static_cast<uint32_t>(m_filter) |
                             (static_cast<uint32_t>(nm_filter) << 8);
                  const int lds_word_offset = (tile_gid * kPartsMls + p) * kMlsTileElems;
                  int lds_offset = __builtin_amdgcn_readfirstlane(
                      lds_word_offset * static_cast<int>(sizeof(uint16_t)));
                  inline_matrix_load_32x32_b16_lds<0, 1>(mls_words, srsrc, lds_offset, 0);
                }
              }
            }
          }
          }  // if (!bf16_skip_mls_ragged)

          if (!bf16_skip_mls_ragged) {
            smem_tile_major_layout = true;
            used_mls_fastpath = true;
          }
        }
// #endif
    }
#endif
    if (!used_mls_fastpath) 
      {
      constexpr int r_stride = kThreadsPerBlock / kNumThreadsLoad;  // stride in rows of shared memory
      constexpr int num_iterations = kTileDim / r_stride;
      const int c_s =
          (threadIdx.x % kNumThreadsLoad) * (kNVecIn / kNVecSMem);  // Column in shared memory
      int r_s = threadIdx.x / kNumThreadsLoad;                      // Row in shared memory
      const size_t c_g =
          static_cast<size_t>(blockIdx.x) * kTileDim + c_s * kNVecSMem;    // Column in global memory
      size_t r_g = static_cast<size_t>(blockIdx.y) * kTileDim + r_s;       // Row in global memory
      const size_t stride_g = static_cast<size_t>(r_stride) * row_length;  // Stride in global memory
      const size_t num_ele = c_g < row_length ? min(static_cast<size_t>(kNVecIn), row_length - c_g)
                                              : 0;            // For not aligned case
      const IType* input_g = &input[r_g * row_length + c_g];  // Input address in global memory
  #pragma unroll
      for (int iter = 0; iter < num_iterations; ++iter) {
        IVec input_vec;
        // Step 1.1: Load from global memory (input) to registers
        if constexpr (kAligned) {
          input_vec.input_type.load_from(input_g);
        } else {
          if (r_g < num_rows) {
            input_vec.input_type.load_from_elts(input_g, 0, num_ele);
          } else {
            input_vec.input_type.clear();
          }
        }
        // Step 1.2: Write to shared memory
  #pragma unroll
        for (int i = 0; i < kNVecIn / kNVecSMem; ++i) {
          int c = c_s + i;
          int r = r_s;
          smem[r * kSMemCol + c] = input_vec.smem_type.data.elt[i];
        }
        // Step 1.3: Update input address, row index of shared memory, (and row index of global memory for not aligned case)
        input_g += stride_g;
        r_s += r_stride;
        if constexpr (!kAligned) {
          r_g += r_stride;
        }
      }
    }

  }

#if defined(__HIP_PLATFORM_AMD__)
asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
#endif
__syncthreads();

  // Step 2: Cast and store to output_c
  if (return_rowwise) {
    constexpr int r_stride =
        kThreadsPerBlock / kNumThreadsStore;  // stride in rows of shared memory
    constexpr int num_iterations = kTileDim / r_stride;
    const int c_s =
        (threadIdx.x % kNumThreadsStore) * (kNVecOut / kNVecSMem);  // Column in shared memory
    int r_s = threadIdx.x / kNumThreadsStore;                       // Row in shared memory
    const size_t c_g =
        static_cast<size_t>(blockIdx.x) * kTileDim + c_s * kNVecSMem;    // Column in global memory
    size_t r_g = static_cast<size_t>(blockIdx.y) * kTileDim + r_s;       // Row in global memory
    const size_t stride_g = static_cast<size_t>(r_stride) * row_length;  // Stride in global memory
    const size_t num_ele = c_g < row_length ? min(static_cast<size_t>(kNVecOut), row_length - c_g)
                                            : 0;          // For not aligned case
    OType* output_g = &output_c[r_g * row_length + c_g];  // Output address in global memory
    // Each kNumThreadsStore threads form a warp process one row, we need to find the lane id of
    // the first thread to do the reduction.
    const unsigned src_lane = (threadIdx.x % kThreadsPerWarp) / kNumThreadsStore * kNumThreadsStore;
    // This mask represents which threads should do the reduction together.
    const unsigned mask = ((1 << kNumThreadsStore) - 1) << src_lane;
    const bool is_src_lane = (threadIdx.x % kNumThreadsStore) == 0;
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      SMemVec smem_vec[kNVecOut / kNVecSMem];
      // Step 2.1: Load from shared memory to registers
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
        int c = c_s + i;
        int r = r_s;
        smem_vec[i] =
            te_load_smem_vec<SMemVec, IType>(smem, smem_scalar, r, c,
                                             smem_tile_major_layout);
      }
      if constexpr (!kAligned) {
        #pragma unroll
        for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
          #pragma unroll
          for (int j = 0; j < kNVecSMem; ++j) {
            const size_t logical_col = static_cast<size_t>(i * kNVecSMem + j);
            if ((r_g >= num_rows) || (logical_col >= num_ele)) {
              smem_vec[i].data.elt[j] = static_cast<IType>(0);
            }
          }
        }
      }
      // Step 2.2: Compute local amax
      CType amax = 0;
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
#pragma unroll
        for (int j = 0; j < kNVecSMem; ++j) {
          __builtin_assume(amax >= 0);
          amax = fmaxf(amax, fabsf(smem_vec[i].data.elt[j]));
        }
      }
      // Step 2.3: Reduce amax
#pragma unroll
      for (int delta = kNumThreadsStore / 2; delta > 0; delta /= 2) {
#ifdef __HIP_PLATFORM_AMD__
        const float other_amax =
            __shfl_down_sync((unsigned long long)(mask), amax, delta, kThreadsPerWarp);
#else
        const float other_amax = __shfl_down_sync(mask, amax, delta);
#endif
        __builtin_assume(amax >= 0);
        __builtin_assume(other_amax >= 0);
        amax = fmaxf(amax, other_amax);
      }
#ifdef __HIP_PLATFORM_AMD__
      amax = __shfl_sync((unsigned long long)(mask), amax, src_lane, kThreadsPerWarp);
#else
      amax = __shfl_sync(mask, amax, src_lane);
#endif
      CType scale;
      // Step 2.4: Compute scale
      scale = compute_scale_from_types<IType, OType>(amax, epsilon, pow_2_scaling);
      // Step 2.5: Write scale_inv
      bool write_scale_inv = is_src_lane;
      if constexpr (!kAligned) {
        write_scale_inv &= (r_g < num_rows);
      }
      if (write_scale_inv) {
        CType scale_inv = 1.0 / scale;
        size_t row_idx = static_cast<size_t>(blockIdx.y) * kTileDim + r_s;
        size_t col_idx = static_cast<size_t>(blockIdx.x);
        tile_scales_inv_c[row_idx * scale_stride_y + col_idx * scale_stride_x] = scale_inv;
      }
      // Step 2.6: Quantize
      OVec output_vec;
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
#pragma unroll
        for (int j = 0; j < kNVecSMem; ++j) {

            #if defined(__gfx938__)
            if constexpr(std::is_same<OType, fp8e5m2>::value && std::is_same<CType, float>::value){
                output_vec.data.elt[i * kNVecSMem + j].__x = DownCast_to_fp8(static_cast<CType>(smem_vec[i].data.elt[j]) * scale, __HIP_E5M2);
            } else if constexpr(std::is_same<OType, fp8e4m3>::value && std::is_same<CType, float>::value) {
                output_vec.data.elt[i * kNVecSMem + j].__x = DownCast_to_fp8(static_cast<CType>(smem_vec[i].data.elt[j]) * scale, __HIP_E4M3);
            } else {
                output_vec.data.elt[i * kNVecSMem + j] =
                static_cast<OType>(static_cast<CType>(smem_vec[i].data.elt[j]) * scale);
            }
            #else
                output_vec.data.elt[i * kNVecSMem + j] =
                 static_cast<OType>(static_cast<CType>(smem_vec[i].data.elt[j]) * scale);
            #endif
            

        }
      }
      // Step 2.7: Store output_c
      if constexpr (kAligned) {
        output_vec.store_to(output_g);
      } else {
        if (r_g < num_rows) {
          output_vec.store_to_elts(output_g, 0, num_ele);
        }
      }
      // Step 2.8: Update output address, row index of shared memory (and row index of global memory for not aligned case)
      output_g += stride_g;
      r_s += r_stride;
      if constexpr (!kAligned) {
        r_g += r_stride;
      }
    }
  }  // rowwise path

  // Step 3 (return_columnwise_gemm_ready): Transpose, cast and store to output_t
  if (return_columnwise_gemm_ready) {
    constexpr int c_stride =
        kThreadsPerBlock / kNumThreadsStore;  // Stride in columns of shared memory
    constexpr int num_iterations = kTileDim / (c_stride * kNVecSMem);
    const int r_s = (threadIdx.x % kNumThreadsStore) * kNVecOut;  // Row in shared memory
    int c_s = threadIdx.x / kNumThreadsStore;                     // Column in shared memory
    size_t r_g =
        static_cast<size_t>(blockIdx.x) * kTileDim + c_s * kNVecSMem;     // Row in global memory
    const size_t c_g = static_cast<size_t>(blockIdx.y) * kTileDim + r_s;  // Column in global memory
    const size_t stride_g =
        static_cast<size_t>(c_stride) * kNVecSMem * num_rows;  // Stride in global memory
    const size_t num_ele = c_g < num_rows ? min(static_cast<size_t>(kNVecOut), num_rows - c_g)
                                          : 0;          // For not aligned case
    OType* output_g = &output_t[r_g * num_rows + c_g];  // Output address in global memory
    // Each kNumThreadsStore threads form a warp process one row, we need to find the lane id of
    // the first thread to do the reduction.
    const unsigned src_lane = (threadIdx.x % kThreadsPerWarp) / kNumThreadsStore * kNumThreadsStore;
    // This mask represents which threads should do the reduction together.
    const unsigned mask = ((1 << kNumThreadsStore) - 1) << src_lane;
    const bool is_src_lane = (threadIdx.x % kNumThreadsStore) == 0;
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      SMemVec smem_vec[kNVecOut];
      // Step 3.1: Load from shared memory to registers
#pragma unroll
      for (int i = 0; i < kNVecOut; ++i) {
        int r = r_s + i;
        int c = c_s;
        smem_vec[i] =
            te_load_smem_vec<SMemVec, IType>(smem, smem_scalar, r, c,
                                             smem_tile_major_layout);
      }
      if constexpr (!kAligned) {
        #pragma unroll
        for (int i = 0; i < kNVecOut; ++i) {
          #pragma unroll
          for (int smem_idx = 0; smem_idx < kNVecSMem; ++smem_idx) {
            const size_t input_row = static_cast<size_t>(blockIdx.y) * kTileDim + r_s + i;
            const size_t input_col =
                static_cast<size_t>(blockIdx.x) * kTileDim + c_s * kNVecSMem + smem_idx;
            if ((input_row >= num_rows) || (input_col >= row_length)) {
              smem_vec[i].data.elt[smem_idx] = static_cast<IType>(0);
            }
          }
        }
      }
#pragma unroll
      for (int smem_idx = 0; smem_idx < kNVecSMem; ++smem_idx) {
        // Step 3.2: Compute local amax
        CType amax = 0;
#pragma unroll
        for (int i = 0; i < kNVecOut; ++i) {
          amax = fmaxf(amax, fabsf(smem_vec[i].data.elt[smem_idx]));
        }
        // Step 3.3: Reduce amax
#pragma unroll
        for (int delta = kNumThreadsStore / 2; delta > 0; delta /= 2) {
#ifdef __HIP_PLATFORM_AMD__
          const float other_amax =
              __shfl_down_sync((unsigned long long)(mask), amax, delta, kThreadsPerWarp);
#else
          const float other_amax = __shfl_down_sync(mask, amax, delta);
#endif
          __builtin_assume(amax >= 0);
          __builtin_assume(other_amax >= 0);
          amax = fmaxf(amax, other_amax);
        }
#ifdef __HIP_PLATFORM_AMD__
        amax = __shfl_sync((unsigned long long)(mask), amax, src_lane, kThreadsPerWarp);
#else
        amax = __shfl_sync(mask, amax, src_lane);
#endif
        // Step 3.4: Compute scale
        CType scale;
        scale = compute_scale_from_types<IType, OType>(amax, epsilon, pow_2_scaling);
        // Step 3.5: Write scale_inv_t
        bool write_scale_inv = is_src_lane;
        if constexpr (!kAligned) {
          write_scale_inv &= (r_g + smem_idx < row_length);
        }
        if (write_scale_inv) {
          CType scale_inv = 1.0 / scale;
          size_t row_idx = static_cast<size_t>(blockIdx.x) * kTileDim + c_s * kNVecSMem + smem_idx;
          size_t col_idx = static_cast<size_t>(blockIdx.y);
          tile_scales_inv_t[row_idx * scale_t_stride_y + col_idx * scale_t_stride_x] = scale_inv;
        }
        // Step 3.6: Quantize
        OVec output_vec;
#pragma unroll
        for (int i = 0; i < kNVecOut; ++i) {

            #if defined(__gfx938__)
            if constexpr(std::is_same<OType, fp8e5m2>::value && std::is_same<CType, float>::value){
                output_vec.data.elt[i].__x = DownCast_to_fp8(static_cast<CType>(smem_vec[i].data.elt[smem_idx]) * scale, __HIP_E5M2);
            } else if constexpr(std::is_same<OType, fp8e4m3>::value && std::is_same<CType, float>::value) {
                output_vec.data.elt[i].__x = DownCast_to_fp8(static_cast<CType>(smem_vec[i].data.elt[smem_idx]) * scale, __HIP_E4M3);
            } else {
                output_vec.data.elt[i] =
                  static_cast<OType>(static_cast<CType>(smem_vec[i].data.elt[smem_idx]) * scale);
            }
            #else
                output_vec.data.elt[i] =
                  static_cast<OType>(static_cast<CType>(smem_vec[i].data.elt[smem_idx]) * scale);
            #endif
            

        }
        // Step 3.7: Store output_t
        if constexpr (kAligned) {
          output_vec.store_to(output_g + smem_idx * num_rows);
        } else {
          if (r_g + smem_idx < row_length) {
            output_vec.store_to_elts(output_g + smem_idx * num_rows, 0, num_ele);
          }
        }
      }
      // Step 3.8: Update output address, column index of shared memory (and row index of global memory for not aligned case)
      output_g += stride_g;
      c_s += c_stride;
      if constexpr (!kAligned) {
        r_g += c_stride * kNVecSMem;
      }
    }
  }

  // Step 4 (return_columnwise_compact): cast in 128x1 style and store to output, skip transpose
  if (return_columnwise_compact) {
    // thread tile should be 4x16, 16 means 8 smem reads
    constexpr int kThreadTileRow = kTileDim / kThreadsPerWarp;
    constexpr int kThreadTileCol = kNVecOut;
    using RegVec = Vec<IType, kThreadTileCol>;
    using RegScaleVec = Vec<CType, kThreadTileCol>;
    constexpr int num_smem_reads = kNVecOut / kNVecSMem;
    // c_stride will not be used here because we only have one iteration
    // constexpr int c_stride = kThreadTileCol * kNumWarps / kNVecSMem;
    constexpr int num_iterations =
        kTileDim / (kNumWarps * kThreadTileCol);  // should be only one iteration
    static_assert(num_iterations == 1,
                  "num_iterations should be 1 for columnwise non-transpose case");
    const int thr_idx_in_warp = threadIdx.x % kThreadsPerWarp;
    const int warp_idx = threadIdx.x / kThreadsPerWarp;
    const int r_s = thr_idx_in_warp * kThreadTileRow;               // Row in shared memory
    int c_s = warp_idx * num_smem_reads;                            // Column in shared memory
    size_t r_g = static_cast<size_t>(blockIdx.y) * kTileDim + r_s;  // Row in global memory
    const size_t c_g =
        static_cast<size_t>(blockIdx.x) * kTileDim + c_s * kNVecSMem;  // Column in global memory
    const size_t num_ele = c_g < row_length
                               ? min(static_cast<size_t>(kThreadTileCol), row_length - c_g)
                               : 0;  // For not aligned case
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      RegVec reg_vec[kThreadTileRow];
      RegScaleVec thr_scale;

      // Step 3.1: Load from shared memory to registers
#pragma unroll
      for (int i = 0; i < kThreadTileRow; ++i) {
        int r = r_s + i;
#pragma unroll
        for (int j = 0; j < num_smem_reads; ++j) {
          int c = c_s + j;
          SMemVec smem_vec =
              te_load_smem_vec<SMemVec, IType>(smem, smem_scalar, r, c,
                                               smem_tile_major_layout);
          // copy smem_vec to reg vec with its elements
#pragma unroll
          for (int k = 0; k < kNVecSMem; ++k) {
            reg_vec[i].data.elt[j * kNVecSMem + k] = smem_vec.data.elt[k];
          }
        }
      }
      if constexpr (!kAligned) {
        #pragma unroll
        for (int i = 0; i < kThreadTileRow; ++i) {
          #pragma unroll
          for (int reg_idx = 0; reg_idx < kThreadTileCol; ++reg_idx) {
            const size_t input_row = static_cast<size_t>(blockIdx.y) * kTileDim + r_s + i;
            const size_t input_col =
                static_cast<size_t>(blockIdx.x) * kTileDim + c_s * kNVecSMem + reg_idx;
            if ((input_row >= num_rows) || (input_col >= row_length)) {
              reg_vec[i].data.elt[reg_idx] = static_cast<IType>(0);
            }
          }
        }
      }
#pragma unroll
      for (int reg_idx = 0; reg_idx < kThreadTileCol; ++reg_idx) {
        // Step 3.2: Compute local amax
        CType amax = 0;
#pragma unroll
        for (int i = 0; i < kThreadTileRow; ++i) {
          amax = fmaxf(amax, fabsf(reg_vec[i].data.elt[reg_idx]));
        }
        // Step 3.3: Reduce amax
        const bool is_src_lane = thr_idx_in_warp == 0;
        amax = warp_reduce_max<kThreadsPerWarp>(amax);
        constexpr int lane_zero = 0;
#ifdef __HIP_PLATFORM_AMD__
        amax = __shfl_sync((unsigned long long)(0xFFFFFFFF), amax, lane_zero, kThreadsPerWarp);
#else
        amax = __shfl_sync(0xFFFFFFFF, amax, lane_zero);
#endif
        // Step 3.4: Compute scale
        CType scale;
        scale = compute_scale_from_types<IType, OType>(amax, epsilon, pow_2_scaling);
        thr_scale.data.elt[reg_idx] = scale;
        // Step 3.5: Write scale_inv_t
        bool write_scale_inv = is_src_lane;
        if constexpr (!kAligned) {
          write_scale_inv &= (c_g + reg_idx < row_length);
        }
        if (write_scale_inv) {
          CType scale_inv = 1.0 / scale;
          size_t row_idx = static_cast<size_t>(blockIdx.y);
          size_t col_idx = static_cast<size_t>(blockIdx.x) * kTileDim + c_s * kNVecSMem + reg_idx;
          tile_scales_inv_t[row_idx * scale_t_stride_y + col_idx * scale_t_stride_x] = scale_inv;
        }
      }
      // Step 3.6: Quantize
      for (int row_idx = 0; row_idx < kThreadTileRow; ++row_idx) {
        OType* output_g =
            &output_t[(r_g + row_idx) * row_length + c_g];  // Output address in global memory
        OVec output_vec;
#pragma unroll
        for (int i = 0; i < kThreadTileCol; ++i) {

            #if defined(__gfx938__)
            if constexpr(std::is_same<OType, fp8e5m2>::value && std::is_same<CType, float>::value){
                output_vec.data.elt[i].__x = DownCast_to_fp8(static_cast<CType>(reg_vec[row_idx].data.elt[i]) * thr_scale.data.elt[i], __HIP_E5M2);
            } else if constexpr(std::is_same<OType, fp8e4m3>::value && std::is_same<CType, float>::value) {
                output_vec.data.elt[i].__x = DownCast_to_fp8(static_cast<CType>(reg_vec[row_idx].data.elt[i]) * thr_scale.data.elt[i], __HIP_E4M3);
            } else {

                output_vec.data.elt[i] = static_cast<OType>(static_cast<CType>(reg_vec[row_idx].data.elt[i]) * thr_scale.data.elt[i]);
            }
            #else
                output_vec.data.elt[i] = static_cast<OType>(static_cast<CType>(reg_vec[row_idx].data.elt[i]) * thr_scale.data.elt[i]);

            #endif

        }
        // Step 3.7: Store output_t
        if constexpr (kAligned) {
          output_vec.store_to(output_g);
        } else {
          if (r_g + row_idx < num_rows) {
            output_vec.store_to_elts(output_g, 0, num_ele);
          }
        }
      }
      // Step 3.8: Update output address, column index of shared memory
      // this section shouldn't matter since we only have one iteration
    }
  }
}

template <bool kAligned, typename CType, typename IType, typename OType>
__global__ void __launch_bounds__(kThreadsPerBlock)
    block_scaled_block_len64_1d_cast_transpose_kernel(
        const IType* const input, OType* const output_c, OType* const output_t,
        CType* const tile_scales_inv_c, CType* const tile_scales_inv_t, const size_t row_length,
        const size_t num_rows, const size_t scale_stride_x, const size_t scale_stride_y,
        const size_t scale_t_stride_x, const size_t scale_t_stride_y, const float epsilon,
        FP8BlockwiseRowwiseOption rowwise_option, FP8BlockwiseColumnwiseOption columnwise_option,
        const bool pow_2_scaling, const float* noop_ptr) {
  if (noop_ptr != nullptr && noop_ptr[0] == 1.0f) {
    return;
  }
  bool return_rowwise = rowwise_option != FP8BlockwiseRowwiseOption::NONE;
  bool return_columnwise_gemm_ready =
      columnwise_option == FP8BlockwiseColumnwiseOption::COLUMNWISE_GEMM_READY;
  bool return_columnwise_compact =
      columnwise_option == FP8BlockwiseColumnwiseOption::COLUMNWISE_COMPACT;

  using SMemVec = Vec<IType, kNVecSMem>;
  using OVec = Vec<OType, kNVecOut>;
  union IVec {
    Vec<IType, kNVecIn> input_type;
    Vec<SMemVec, kNVecIn / kNVecSMem> smem_type;
  };

  extern __shared__ char smem_base[];
  SMemVec* smem = reinterpret_cast<SMemVec*>(&smem_base[0]);

  // Step 1: Load input to shared memory
  {
    constexpr int r_stride =
        kThreadsPerBlock / kNumThreadsLoad64;  // stride in rows of shared memory
    constexpr int num_iterations = kTileDim64 / r_stride;
    const int c_s =
        (threadIdx.x % kNumThreadsLoad64) * (kNVecIn / kNVecSMem);  // Column in shared memory
    int r_s = threadIdx.x / kNumThreadsLoad64;                      // Row in shared memory
    const size_t c_g =
        static_cast<size_t>(blockIdx.x) * kTileDim64 + c_s * kNVecSMem;  // Column in global memory
    size_t r_g = static_cast<size_t>(blockIdx.y) * kTileDim64 + r_s;     // Row in global memory
    const size_t stride_g = static_cast<size_t>(r_stride) * row_length;  // Stride in global memory
    const size_t num_ele = c_g < row_length ? min(static_cast<size_t>(kNVecIn), row_length - c_g)
                                            : 0;            // For not aligned case
    const IType* input_g = &input[r_g * row_length + c_g];  // Input address in global memory
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      IVec input_vec;
      // Step 1.1: Load from global memory (input) to registers
      if constexpr (kAligned) {
        input_vec.input_type.load_from(input_g);
      } else {
        if (r_g < num_rows) {
          input_vec.input_type.load_from_elts(input_g, 0, num_ele);
        } else {
          input_vec.input_type.clear();
        }
      }
      // Step 1.2: Write to shared memory
#pragma unroll
      for (int i = 0; i < kNVecIn / kNVecSMem; ++i) {
        int c = c_s + i;
        int r = r_s;
        smem[r * kSMemCol64 + c] = input_vec.smem_type.data.elt[i];
      }
      // Step 1.3: Update input address, row index of shared memory, (and row index of global memory for not aligned case)
      input_g += stride_g;
      r_s += r_stride;
      if constexpr (!kAligned) {
        r_g += r_stride;
      }
    }
  }

  __syncthreads();

// If not return columnwise, we trigger the next kernel here so that it's load from global memory
// can overlap with this kernel's return rowwise.
#if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (!return_columnwise_gemm_ready && !return_columnwise_compact) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif

  // Step 2: Cast and store to output_c
  if (return_rowwise) {
    constexpr int r_stride =
        kThreadsPerBlock / kNumThreadsStore64;  // stride in rows of shared memory
    constexpr int num_iterations = kTileDim64 / r_stride;
    const int c_s =
        (threadIdx.x % kNumThreadsStore64) * (kNVecOut / kNVecSMem);  // Column in shared memory
    int r_s = threadIdx.x / kNumThreadsStore64;                       // Row in shared memory
    const size_t c_g =
        static_cast<size_t>(blockIdx.x) * kTileDim64 + c_s * kNVecSMem;  // Column in global memory
    size_t r_g = static_cast<size_t>(blockIdx.y) * kTileDim64 + r_s;     // Row in global memory
    const size_t stride_g = static_cast<size_t>(r_stride) * row_length;  // Stride in global memory
    const size_t num_ele = c_g < row_length ? min(static_cast<size_t>(kNVecOut), row_length - c_g)
                                            : 0;          // For not aligned case
    OType* output_g = &output_c[r_g * row_length + c_g];  // Output address in global memory
    // Each kNumThreadsStore threads form a warp process one row, we need to find the lane id of
    // the first thread to do the reduction.
    const unsigned src_lane =
        (threadIdx.x % kThreadsPerWarp) / kNumThreadsStore64 * kNumThreadsStore64;
    // This mask represents which threads should do the reduction together.
    const unsigned mask = ((1 << kNumThreadsStore64) - 1) << src_lane;
    const bool is_src_lane = (threadIdx.x % kNumThreadsStore64) == 0;
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      SMemVec smem_vec[kNVecOut / kNVecSMem];
      // Step 2.1: Load from shared memory to registers
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
        int c = c_s + i;
        int r = r_s;
        smem_vec[i] = smem[r * kSMemCol64 + c];
      }
      // Step 2.2: Compute local amax
      CType amax = 0;
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
#pragma unroll
        for (int j = 0; j < kNVecSMem; ++j) {
          __builtin_assume(amax >= 0);
          amax = fmaxf(amax, fabsf(smem_vec[i].data.elt[j]));
        }
      }
      // Step 2.3: Reduce amax
#pragma unroll
      for (int delta = kNumThreadsStore64 / 2; delta > 0; delta /= 2) {
#ifdef __HIP_PLATFORM_AMD__
        const float other_amax =
            __shfl_down_sync((unsigned long long)(mask), amax, delta, kThreadsPerWarp);
#else
        const float other_amax = __shfl_down_sync(mask, amax, delta);
#endif
        __builtin_assume(amax >= 0);
        __builtin_assume(other_amax >= 0);
        amax = fmaxf(amax, other_amax);
      }
#ifdef __HIP_PLATFORM_AMD__
      amax = __shfl_sync((unsigned long long)(mask), amax, src_lane, kThreadsPerWarp);
#else
      amax = __shfl_sync(mask, amax, src_lane);
#endif
      CType scale;
      // Step 2.4: Compute scale
      scale = compute_scale_from_types<IType, OType>(amax, epsilon, pow_2_scaling);
      // Step 2.5: Write scale_inv
      bool write_scale_inv = is_src_lane;
      if constexpr (!kAligned) {
        write_scale_inv &= (r_g < num_rows);
      }
      if (write_scale_inv) {
        CType scale_inv = 1.0 / scale;
        size_t row_idx = static_cast<size_t>(blockIdx.y) * kTileDim64 + r_s;
        size_t col_idx = static_cast<size_t>(blockIdx.x);
        tile_scales_inv_c[row_idx * scale_stride_y + col_idx * scale_stride_x] = scale_inv;
      }
      // Step 2.6: Quantize
      OVec output_vec;
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
#pragma unroll
        for (int j = 0; j < kNVecSMem; ++j) {

            output_vec.data.elt[i * kNVecSMem + j] =
                static_cast<OType>(static_cast<CType>(smem_vec[i].data.elt[j]) * scale);

        }
      }
      // Step 2.7: Store output_c
      if constexpr (kAligned) {
        output_vec.store_to(output_g);
      } else {
        if (r_g < num_rows) {
          output_vec.store_to_elts(output_g, 0, num_ele);
        }
      }
      // Step 2.8: Update output address, row index of shared memory (and row index of global memory for not aligned case)
      output_g += stride_g;
      r_s += r_stride;
      if constexpr (!kAligned) {
        r_g += r_stride;
      }
    }
  }

// If return columnwise, we trigger the next kernel here so that it's load from global memory
// can overlap with this kernel's return columnwise.
#if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (return_columnwise_gemm_ready || return_columnwise_compact) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif

  // Step 3: Transpose, cast and store to output_t
  if (return_columnwise_gemm_ready) {
    constexpr int c_stride =
        kThreadsPerBlock / kNumThreadsStore64;  // Stride in columns of shared memory
    constexpr int total_smem_cols = kTileDim64 / kNVecSMem;
    constexpr int num_iterations = (total_smem_cols + c_stride - 1) / c_stride;
    const int r_s = (threadIdx.x % kNumThreadsStore64) * kNVecOut;  // Row in shared memory
    int c_s = threadIdx.x / kNumThreadsStore64;                     // Column in shared memory
    size_t r_g =
        static_cast<size_t>(blockIdx.x) * kTileDim64 + c_s * kNVecSMem;  // Row in global memory
    const size_t c_g =
        static_cast<size_t>(blockIdx.y) * kTileDim64 + r_s;  // Column in global memory
    const size_t stride_g =
        static_cast<size_t>(c_stride) * kNVecSMem * num_rows;  // Stride in global memory
    const size_t num_ele = c_g < num_rows ? min(static_cast<size_t>(kNVecOut), num_rows - c_g)
                                          : 0;          // For not aligned case
    OType* output_g = &output_t[r_g * num_rows + c_g];  // Output address in global memory
    // Each kNumThreadsStore threads form a warp process one row, we need to find the lane id of
    // the first thread to do the reduction.
    const unsigned src_lane =
        (threadIdx.x % kThreadsPerWarp) / kNumThreadsStore64 * kNumThreadsStore64;
    // This mask represents which threads should do the reduction together.
    const unsigned mask = ((1 << kNumThreadsStore64) - 1) << src_lane;
    const bool is_src_lane = (threadIdx.x % kNumThreadsStore64) == 0;
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      if (c_s < total_smem_cols) {
        SMemVec smem_vec[kNVecOut];
        // Step 3.1: Load from shared memory to registers
#pragma unroll
        for (int i = 0; i < kNVecOut; ++i) {
          int r = r_s + i;
          int c = c_s;
          smem_vec[i] = smem[r * kSMemCol64 + c];
        }
#pragma unroll
        for (int smem_idx = 0; smem_idx < kNVecSMem; ++smem_idx) {
          // Step 3.2: Compute local amax
          CType amax = 0;
#pragma unroll
          for (int i = 0; i < kNVecOut; ++i) {
            amax = fmaxf(amax, fabsf(smem_vec[i].data.elt[smem_idx]));
          }
          // Step 3.3: Reduce amax
#pragma unroll
          for (int delta = kNumThreadsStore64 / 2; delta > 0; delta /= 2) {
#ifdef __HIP_PLATFORM_AMD__
            const float other_amax =
                __shfl_down_sync((unsigned long long)(mask), amax, delta, kThreadsPerWarp);
#else
            const float other_amax = __shfl_down_sync(mask, amax, delta);
#endif
            __builtin_assume(amax >= 0);
            __builtin_assume(other_amax >= 0);
            amax = fmaxf(amax, other_amax);
          }
#ifdef __HIP_PLATFORM_AMD__
          amax = __shfl_sync((unsigned long long)(mask), amax, src_lane, kThreadsPerWarp);
#else
          amax = __shfl_sync(mask, amax, src_lane);
#endif
          // Step 3.4: Compute scale
          CType scale;
          scale = compute_scale_from_types<IType, OType>(amax, epsilon, pow_2_scaling);
          // Step 3.5: Write scale_inv_t
          bool write_scale_inv = is_src_lane;
          if constexpr (!kAligned) {
            write_scale_inv &= (r_g + smem_idx < row_length);
          }
          if (write_scale_inv) {
            CType scale_inv = 1.0 / scale;
            size_t row_idx =
                static_cast<size_t>(blockIdx.x) * kTileDim64 + c_s * kNVecSMem + smem_idx;
            size_t col_idx = static_cast<size_t>(blockIdx.y);
            tile_scales_inv_t[row_idx * scale_t_stride_y + col_idx * scale_t_stride_x] = scale_inv;
          }
          // Step 3.6: Quantize
          OVec output_vec;
#pragma unroll
          for (int i = 0; i < kNVecOut; ++i) {

              output_vec.data.elt[i] =
                  static_cast<OType>(static_cast<CType>(smem_vec[i].data.elt[smem_idx]) * scale);

          }
          // Step 3.7: Store output_t
          if constexpr (kAligned) {
            output_vec.store_to(output_g + smem_idx * num_rows);
          } else {
            if (r_g + smem_idx < row_length) {
              output_vec.store_to_elts(output_g + smem_idx * num_rows, 0, num_ele);
            }
          }
        }
      }
      // Step 3.8: Update output address, column index of shared memory (and row index of global memory for not aligned case)
      output_g += stride_g;
      c_s += c_stride;
      if constexpr (!kAligned) {
        r_g += c_stride * kNVecSMem;
      }
    }
  }
  // Step 4 (return_columnwise_compact): cast in 128x1 style and store to output, skip transpose
  if (return_columnwise_compact) {
    // thread tile should be 4x16, 16 means 8 smem reads
    constexpr int kThreadTileRow = kTileDim64 / kThreadsPerWarp;
    constexpr int kThreadTileCol = kNVecOut;
    using RegVec = Vec<IType, kThreadTileCol>;
    using RegScaleVec = Vec<CType, kThreadTileCol>;
    constexpr int num_smem_reads = kNVecOut / kNVecSMem;
    // c_stride will not be used here because we only have one iteration
    // constexpr int c_stride = kThreadTileCol * kNumWarps / kNVecSMem;
    constexpr int kNumColBlocks = kTileDim64 / kThreadTileCol;
    constexpr int num_iterations = 1;  // should be only one iteration
    static_assert(num_iterations == 1,
                  "num_iterations should be 1 for columnwise non-transpose case");
    const int thr_idx_in_warp = threadIdx.x % kThreadsPerWarp;
    const int warp_idx = threadIdx.x / kThreadsPerWarp;
    if (warp_idx >= kNumColBlocks) {
      return;  // No work to do
    }
    const int r_s = thr_idx_in_warp * kThreadTileRow;                 // Row in shared memory
    int c_s = warp_idx * num_smem_reads;                              // Column in shared memory
    size_t r_g = static_cast<size_t>(blockIdx.y) * kTileDim64 + r_s;  // Row in global memory
    const size_t c_g =
        static_cast<size_t>(blockIdx.x) * kTileDim64 + c_s * kNVecSMem;  // Column in global memory
    const size_t num_ele = c_g < row_length
                               ? min(static_cast<size_t>(kThreadTileCol), row_length - c_g)
                               : 0;  // For not aligned case
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      RegVec reg_vec[kThreadTileRow];
      RegScaleVec thr_scale;

      // Step 3.1: Load from shared memory to registers
#pragma unroll
      for (int i = 0; i < kThreadTileRow; ++i) {
        int r = r_s + i;
#pragma unroll
        for (int j = 0; j < num_smem_reads; ++j) {
          int c = c_s + j;
          SMemVec smem_vec = smem[r * kSMemCol64 + c];
          // copy smem_vec to reg vec with its elements
#pragma unroll
          for (int k = 0; k < kNVecSMem; ++k) {
            reg_vec[i].data.elt[j * kNVecSMem + k] = smem_vec.data.elt[k];
          }
        }
      }
#pragma unroll
      for (int reg_idx = 0; reg_idx < kThreadTileCol; ++reg_idx) {
        // Step 3.2: Compute local amax
        CType amax = 0;
#pragma unroll
        for (int i = 0; i < kThreadTileRow; ++i) {
          amax = fmaxf(amax, fabsf(reg_vec[i].data.elt[reg_idx]));
        }
        // Step 3.3: Reduce amax
        const bool is_src_lane = thr_idx_in_warp == 0;
        amax = warp_reduce_max<kThreadsPerWarp>(amax);
        constexpr int lane_zero = 0;
#ifdef __HIP_PLATFORM_AMD__
        amax = __shfl_sync((unsigned long long)(0xFFFFFFFF), amax, lane_zero, kThreadsPerWarp);
#else
        amax = __shfl_sync(0xFFFFFFFF, amax, lane_zero);
#endif
        // Step 3.4: Compute scale
        CType scale;
        scale = compute_scale_from_types<IType, OType>(amax, epsilon, pow_2_scaling);
        thr_scale.data.elt[reg_idx] = scale;
        // Step 3.5: Write scale_inv_t
        bool write_scale_inv = is_src_lane;
        if constexpr (!kAligned) {
          write_scale_inv &= (c_g + reg_idx < row_length);
        }
        if (write_scale_inv) {
          CType scale_inv = 1.0 / scale;
          size_t row_idx = static_cast<size_t>(blockIdx.y);
          size_t col_idx = static_cast<size_t>(blockIdx.x) * kTileDim64 + c_s * kNVecSMem + reg_idx;
          tile_scales_inv_t[row_idx * scale_t_stride_y + col_idx * scale_t_stride_x] = scale_inv;
        }
      }
      // Step 3.6: Quantize
      for (int row_idx = 0; row_idx < kThreadTileRow; ++row_idx) {
        OType* output_g =
            &output_t[(r_g + row_idx) * row_length + c_g];  // Output address in global memory
        OVec output_vec;
#pragma unroll
        for (int i = 0; i < kThreadTileCol; ++i) {

            output_vec.data.elt[i] = static_cast<OType>(
                static_cast<CType>(reg_vec[row_idx].data.elt[i]) * thr_scale.data.elt[i]);

        }
        // Step 3.7: Store output_t
        if constexpr (kAligned) {
          output_vec.store_to(output_g);
        } else {
          if (r_g + row_idx < num_rows) {
            output_vec.store_to_elts(output_g, 0, num_ele);
          }
        }
      }
      // Step 3.8: Update output address, column index of shared memory
      // this section shouldn't matter since we only have one iteration
    }
  }
}  // block_scaled_block_len64_1d_cast_transpose_kernel

}  // namespace
}  // namespace transformer_engine

namespace transformer_engine::detail {

void quantize_transpose_vector_blockwise(const SimpleTensor& input, SimpleTensor& scale_inv,
                                         SimpleTensor& scale_inv_t, SimpleTensor& output,
                                         SimpleTensor& output_t, const float epsilon,
                                         FP8BlockwiseRowwiseOption rowwise_option,
                                         FP8BlockwiseColumnwiseOption columnwise_option,
                                         const bool pow2_scale, const SimpleTensor& noop_tensor,
                                         cudaStream_t stream) {
  NVTE_API_CALL(quantize_transpose_vector_blockwise);

  if (transformer_engine::cuda::sm_arch() >= 100) {
    NVTE_CHECK(pow2_scale, "On Blackwell and newer, the FP8 block scaling recipe is emulated ",
               "with MXFP8, which requires using power of two scaling factors.");
  }

  const size_t row_length = input.shape.size() > 0 ? input.shape.at(input.shape.size() - 1) : 1u;
  size_t num_elements = row_length;
  size_t num_rows = 1;
  for (size_t i = 0; (i < input.shape.size() - 1) && (input.shape.size() > 0); ++i) {
    num_rows *= input.shape.at(i);
    num_elements *= input.shape.at(i);
  }

  // Early return if the input tensor is empty
  if (num_elements == 0) {
    return;
  }

  // Options for scale layout of cuBLAS GEMM kernel.
  size_t scale_stride_x = 0;
  size_t scale_stride_y = 0;
  size_t scale_t_stride_x = 0;
  size_t scale_t_stride_y = 0;

  // rowwise scale: GEMM_READY use GEMM format ，compact use native format 
  if (rowwise_option != FP8BlockwiseRowwiseOption::NONE) {
    NVTE_CHECK(rowwise_option == FP8BlockwiseRowwiseOption::ROWWISE_GEMM_READY ||
                   rowwise_option == FP8BlockwiseRowwiseOption::ROWWISE_COMPACT,
               "Unexpected rowwise enum value");
    NVTE_CHECK(input.shape == output.shape, "Input and output must have the same shape.");
    NVTE_CHECK(scale_inv.shape.size() == 2, "Scale dimension must be 2.");
    size_t scale_k = scale_inv.shape[1];
    bool rowwise_compact = rowwise_option == FP8BlockwiseRowwiseOption::ROWWISE_COMPACT;
    scale_stride_x = rowwise_compact ? 1 : scale_k;
    scale_stride_y = rowwise_compact ? scale_k : 1;
  }

  if (columnwise_option != FP8BlockwiseColumnwiseOption::NONE) {
    NVTE_CHECK(output_t.shape.size() == input.shape.size(),
               "output_t must have same number of dimensions as input.");

    if (output_t.shape.size() > 0) {
      if (columnwise_option == FP8BlockwiseColumnwiseOption::COLUMNWISE_GEMM_READY) {
        NVTE_CHECK(output_t.shape[0] == row_length, "Wrong dimension 0 of output_t.");
        for (size_t i = 1; i < output_t.shape.size(); ++i) {
          NVTE_CHECK(output_t.shape.at(i) == input.shape.at(i - 1), "Wrong dimension in output_t");
        }
      } else {
        NVTE_CHECK(columnwise_option == FP8BlockwiseColumnwiseOption::COLUMNWISE_COMPACT,
                   "Unexpected columnwise option enum value");
        NVTE_CHECK(output_t.shape[0] == input.shape[0], "Wrong dimension 0 of output_t.");
        NVTE_CHECK(
            input.shape == output_t.shape,
            "Input and output_t must have the same shape for columnwise non-transpose case.");
      }
    }
    if (rowwise_option != FP8BlockwiseRowwiseOption::NONE) {
      // output may not be defined if rowwise quantization is not needed.
      NVTE_CHECK(output.dtype == output_t.dtype,
                 "output and output_t need to have the same dtype.");
    }
    NVTE_CHECK(scale_inv_t.shape.size() == 2, "Scale_t dimension must be 2.");
    bool columnwise_compact = columnwise_option == FP8BlockwiseColumnwiseOption::COLUMNWISE_COMPACT;
    size_t scale_t_k = scale_inv_t.shape[1];
    scale_t_stride_x = columnwise_compact ? 1 : scale_t_k;
    scale_t_stride_y = columnwise_compact ? scale_t_k : 1;
  }
  auto output_dtype =
      rowwise_option != FP8BlockwiseRowwiseOption::NONE ? output.dtype : output_t.dtype;

  #ifdef __HIP_PLATFORM_AMD__    
    const size_t block_len = blockwise_fp8_block_len();
    const size_t num_blocks_x = DIVUP(row_length, (size_t)block_len);
    const size_t num_blocks_y = DIVUP(num_rows, (size_t)block_len);

    const float* noop_ptr = reinterpret_cast<const float*>(noop_tensor.dptr);
  #else
    const size_t num_blocks_x = DIVUP(row_length, (size_t)kTileDim);
    const size_t num_blocks_y = DIVUP(num_rows, (size_t)kTileDim);

    const float* noop_ptr = reinterpret_cast<const float*>(noop_tensor.dptr);
  #endif
  TRANSFORMER_ENGINE_TYPE_SWITCH_INPUT(
      input.dtype, InputType,
 #ifdef __HIP_PLATFORM_AMD__
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
          output_dtype, OutputType,
          dim3 grid(num_blocks_x, num_blocks_y, 1);
          const bool full_tile = row_length % block_len == 0 && num_rows % block_len == 0;
 #else       
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
          output_dtype, OutputType,
          dim3 grid(num_blocks_x, num_blocks_y, 1);
          const bool full_tile = row_length % kTileDim == 0 && num_rows % kTileDim == 0;
 #endif
          TRANSFORMER_ENGINE_SWITCH_CONDITION(
              full_tile, kAligned,
              if (128 == block_len) {
              
                size_t smem_bytes = kSMemSize * sizeof(InputType);
                // shared memory must be requested up
                if (smem_bytes >= 48 * 1024) {
                  #ifdef __HIP_PLATFORM_AMD__
                      hipError_t err = hipFuncSetAttribute(
                          reinterpret_cast<const void*>(block_scaled_1d_cast_transpose_kernel<kAligned, float, InputType, OutputType>),
                          hipFuncAttributeMaxDynamicSharedMemorySize, 
                          static_cast<int>(smem_bytes));
                  #else
                      cudaError_t err = cudaFuncSetAttribute(
                          &block_scaled_1d_cast_transpose_kernel<kAligned, float, InputType, OutputType>,
                          cudaFuncAttributeMaxDynamicSharedMemorySize, 
                          smem_bytes);
                  #endif
                  NVTE_CHECK(err == cudaSuccess, "Failed to set dynamic shared memory size.");
                } 

                block_scaled_1d_cast_transpose_kernel<kAligned, float, InputType, OutputType>
                <<<grid, kThreadsPerBlock, smem_bytes, stream>>>(
                    reinterpret_cast<const InputType*>(input.dptr),
                    reinterpret_cast<OutputType*>(output.dptr),
                    reinterpret_cast<OutputType*>(output_t.dptr),
                    reinterpret_cast<float*>(scale_inv.dptr),
                    reinterpret_cast<float*>(scale_inv_t.dptr), row_length, num_rows, scale_stride_x,
                    scale_stride_y, scale_t_stride_x, scale_t_stride_y, epsilon, rowwise_option,
                    columnwise_option, pow2_scale, noop_ptr);
              }  // block_len ==128
              if (64 == block_len) {
                  size_t smem_bytes = kSMemSize64 * sizeof(InputType);
                  if (smem_bytes >= 48 * 1024) {
                    cudaError_t err = cudaFuncSetAttribute(
                        (const void*)&block_scaled_block_len64_1d_cast_transpose_kernel<
                            kAligned, float, InputType, OutputType>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
                    NVTE_CHECK(err == cudaSuccess, "Failed to set dynamic shared memory size.");
                  }
                  block_scaled_block_len64_1d_cast_transpose_kernel<kAligned, float, InputType,
                                                                    OutputType>
                      <<<grid, kThreadsPerBlock, smem_bytes, stream>>>(
                          reinterpret_cast<const InputType*>(input.dptr),
                          reinterpret_cast<OutputType*>(output.dptr),
                          reinterpret_cast<OutputType*>(output_t.dptr),
                          reinterpret_cast<float*>(scale_inv.dptr),
                          reinterpret_cast<float*>(scale_inv_t.dptr), row_length, num_rows,
                          scale_stride_x, scale_stride_y, scale_t_stride_x, scale_t_stride_y,
                          epsilon, rowwise_option, columnwise_option, pow2_scale, noop_ptr);
                  break;
                } //block_len == 64
              )  // kAligned
          )                                                   // OutputType
      ) 
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace transformer_engine::detail

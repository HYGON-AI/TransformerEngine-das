/*************************************************************************
 * Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 ************************************************************************/

#pragma once
#include <vector>
#include "numeric_types.h"

// ======================================================= MLS ===========================================================

#define VA_LIMIT_BITS(x) (0xffffffffffff & x)


#define MATRIX_LOAD_32X32_B16_LDS_TRANS(LDSADDR, SRSRC, R, T) \
    int soffset = LDSADDR + 0x80000000; \
    asm volatile("s_nop 0\n\t" \
                 "matrix_load_32x32_b16 %0, %1 moffset:%2 "#R #T" lds\n" \
                 :: "s"(SRSRC), "s"(soffset), "n"(0) \
                 :);

#define MATRIX_LOAD_32X32_B16_LDS_TRANS_GFX946(LDSADDR, SRSRC, R, T) \
    asm volatile("s_nop 0\n\t" \
                 "matrix_load_32x32_b16 %0, %1 moffset:%2 "#R #T" lds\n" \
                 :: "s"(SRSRC), "s"(LDSADDR), "n"(0) \
                 :);

template<int r, int t, class DataType>
__forceinline__ __device__ void inline_matrix_load_32x32_b16_lds_trans(DataType *shared_addr, vec4_uint srsrc, int &lds_offset, const int offset) {
#if defined(__gfx938__)
    int lds_addr_per_wave = reinterpret_cast<size_t>(shared_addr) + (lds_offset);
    /*
    matrix_load_32x32_b16 VDATA, SRSRC, m0 moffset:8 r:1 t:1 lds:1 glc:1 slc:1
    VDATA:DST
    SRSRC: {sgpr[SRSRC+1], sgpr[SRSRC]}: global base address
            sgpr[SRSRC+2]: stride
            sgpr[SRSRC+3]: m/nm_filter, cache swizzle, interleave
    */
    if constexpr (r && t) {
        MATRIX_LOAD_32X32_B16_LDS_TRANS(lds_addr_per_wave, srsrc, r, t);
    } else if constexpr (r && !t) {
        MATRIX_LOAD_32X32_B16_LDS_TRANS(lds_addr_per_wave, srsrc, r,);
    } else if constexpr (!r && t) {
        MATRIX_LOAD_32X32_B16_LDS_TRANS(lds_addr_per_wave, srsrc,, t);
    } else {
        MATRIX_LOAD_32X32_B16_LDS_TRANS(lds_addr_per_wave, srsrc,,);
    }
#elif defined(__gfx946__) || defined(__gfx92a__)
    int lds_addr_per_wave = reinterpret_cast<size_t>(shared_addr) + (lds_offset);
    if constexpr (r && t) {
        MATRIX_LOAD_32X32_B16_LDS_TRANS_GFX946(lds_addr_per_wave, srsrc, r, t);
    } else if constexpr (r && !t) {
        MATRIX_LOAD_32X32_B16_LDS_TRANS_GFX946(lds_addr_per_wave, srsrc, r,);
    } else if constexpr (!r && t) {
        MATRIX_LOAD_32X32_B16_LDS_TRANS_GFX946(lds_addr_per_wave, srsrc,, t);
    } else {
        MATRIX_LOAD_32X32_B16_LDS_TRANS_GFX946(lds_addr_per_wave, srsrc,,);
    }
#endif
}

#define MATRIX_LOAD_32X32_B16_LDS(LDSADDR, SRSRC, R, T) \
    int soffset = LDSADDR + 0x00000000; \
    asm volatile("s_nop 0\n\t" \
                 "matrix_load_32x32_b16 %0, %1 moffset:%2 "#R #T" lds\n" \
                 :: "s"(SRSRC), "s"(soffset), "n"(0) \
                 :);

#define MATRIX_LOAD_32X32_B16_LDS_GFX946(LDSADDR, SRSRC, R, T) \
    asm volatile("s_nop 0\n\t" \
                 "matrix_load_32x32_b16 %0, %1 moffset:%2 "#R #T" lds\n" \
                 :: "s"(SRSRC), "s"(LDSADDR), "n"(0) \
                 :);


template<int r, int t, class DataType>
__forceinline__ __device__ void inline_matrix_load_32x32_b16_lds(DataType *shared_addr, vec4_uint srsrc, int &lds_offset, const int offset) {
#if defined(__gfx938__)
    int lds_addr_per_wave = reinterpret_cast<size_t>(shared_addr) + (lds_offset);
    /*
    matrix_load_32x32_b16 VDATA, SRSRC, m0 moffset:8 r:1 t:1 lds:1 glc:1 slc:1
    VDATA:DST
    SRSRC: {sgpr[SRSRC+1], sgpr[SRSRC]}: global base address
            sgpr[SRSRC+2]: stride
            sgpr[SRSRC+3]: m/nm_filter, cache swizzle, interleave
    */
    if constexpr (r && t) {
        MATRIX_LOAD_32X32_B16_LDS(lds_addr_per_wave, srsrc, r, t);
    } else if constexpr (r && !t) {
        MATRIX_LOAD_32X32_B16_LDS(lds_addr_per_wave, srsrc, r,);
    } else if constexpr (!r && t) {
        MATRIX_LOAD_32X32_B16_LDS(lds_addr_per_wave, srsrc,, t);
    } else {
        MATRIX_LOAD_32X32_B16_LDS(lds_addr_per_wave, srsrc,,);
    }
#elif defined(__gfx946__) || defined(__gfx92a__)
    int lds_addr_per_wave = reinterpret_cast<size_t>(shared_addr) + (lds_offset);
    if constexpr (r && t) {
        MATRIX_LOAD_32X32_B16_LDS_GFX946(lds_addr_per_wave, srsrc, r, t);
    } else if constexpr (r && !t) {
        MATRIX_LOAD_32X32_B16_LDS_GFX946(lds_addr_per_wave, srsrc, r,);
    } else if constexpr (!r && t) {
        MATRIX_LOAD_32X32_B16_LDS_GFX946(lds_addr_per_wave, srsrc,, t);
    } else {
        MATRIX_LOAD_32X32_B16_LDS_GFX946(lds_addr_per_wave, srsrc,,);
    }
#endif
}

// ======================================================= MLS32x16 ===========================================================
#define MATRIX_LOAD_32X16_B16_LDS_TRANS(LDSADDR, SRSRC, R, T) \
    int soffset = LDSADDR + 0x80000000; \
    asm volatile("s_nop 0\n\t" \
                 "matrix_load_32x16_b16 %0, %1 moffset:%2 "#R #T" lds\n" \
                 :: "s"(SRSRC), "s"(soffset), "n"(0) \
                 :);

#define MATRIX_LOAD_32X16_B16_LDS_TRANS_GFX946(LDSADDR, SRSRC, R, T) \
    asm volatile("s_nop 0\n\t" \
                 "matrix_load_32x16_b16 %0, %1 moffset:%2 "#R #T" lds\n" \
                 :: "s"(SRSRC), "s"(LDSADDR), "n"(0) \
                 :);

template<int r, int t, class DataType>
__forceinline__ __device__ void inline_matrix_load_32x16_b16_lds_trans(DataType *shared_addr, vec4_uint srsrc, int &lds_offset, const int offset) {
#if defined(__gfx938__)
    int lds_addr_per_wave = reinterpret_cast<size_t>(shared_addr) + (lds_offset);
    /*
    matrix_load_32x32_b16 VDATA, SRSRC, m0 moffset:8 r:1 t:1 lds:1 glc:1 slc:1
    VDATA:DST
    SRSRC: {sgpr[SRSRC+1], sgpr[SRSRC]}: global base address
            sgpr[SRSRC+2]: stride
            sgpr[SRSRC+3]: m/nm_filter, cache swizzle, interleave
    */
    if constexpr (r && t) {
        MATRIX_LOAD_32X16_B16_LDS_TRANS(lds_addr_per_wave, srsrc, r, t);
    } else if constexpr (r && !t) {
        MATRIX_LOAD_32X16_B16_LDS_TRANS(lds_addr_per_wave, srsrc, r,);
    } else if constexpr (!r && t) {
        MATRIX_LOAD_32X16_B16_LDS_TRANS(lds_addr_per_wave, srsrc,, t);
    } else {
        MATRIX_LOAD_32X16_B16_LDS_TRANS(lds_addr_per_wave, srsrc,,);
    }
#elif defined(__gfx946__) || defined(__gfx92a__)
    int lds_addr_per_wave = reinterpret_cast<size_t>(shared_addr) + (lds_offset);
    if constexpr (r && t) {
        MATRIX_LOAD_32X16_B16_LDS_TRANS_GFX946(lds_addr_per_wave, srsrc, r, t);
    } else if constexpr (r && !t) {
        MATRIX_LOAD_32X16_B16_LDS_TRANS_GFX946(lds_addr_per_wave, srsrc, r,);
    } else if constexpr (!r && t) {
        MATRIX_LOAD_32X16_B16_LDS_TRANS_GFX946(lds_addr_per_wave, srsrc,, t);
    } else {
        MATRIX_LOAD_32X16_B16_LDS_TRANS_GFX946(lds_addr_per_wave, srsrc,,);
    }
#endif
}


#define MATRIX_LOAD_32X16_B16_LDS(LDSADDR, SRSRC, R, T) \
    int soffset = LDSADDR + 0x00000000; \
    asm volatile("s_nop 0\n\t" \
                 "matrix_load_32x16_b16 %0, %1 moffset:%2 "#R #T" lds\n" \
                 :: "s"(SRSRC), "s"(soffset), "n"(0) \
                 :);

#define MATRIX_LOAD_32X16_B16_LDS_GFX946(LDSADDR, SRSRC, R, T) \
    asm volatile("s_nop 0\n\t" \
                 "matrix_load_32x16_b16 %0, %1 moffset:%2 "#R #T" lds\n" \
                 :: "s"(SRSRC), "s"(LDSADDR), "n"(0) \
                 :);


template<int r, int t, class DataType>
__forceinline__ __device__ void inline_matrix_load_32x16_b16_lds(DataType *shared_addr, vec4_uint srsrc, int &lds_offset, const int offset) {
#if defined(__gfx938__)
    int lds_addr_per_wave = reinterpret_cast<size_t>(shared_addr) + (lds_offset);
    /*
    matrix_load_32x32_b16 VDATA, SRSRC, m0 moffset:8 r:1 t:1 lds:1 glc:1 slc:1
    VDATA:DST
    SRSRC: {sgpr[SRSRC+1], sgpr[SRSRC]}: global base address
            sgpr[SRSRC+2]: stride
            sgpr[SRSRC+3]: m/nm_filter, cache swizzle, interleave
    */
    if constexpr (r && t) {
        MATRIX_LOAD_32X16_B16_LDS(lds_addr_per_wave, srsrc, r, t);
    } else if constexpr (r && !t) {
        MATRIX_LOAD_32X16_B16_LDS(lds_addr_per_wave, srsrc, r,);
    } else if constexpr (!r && t) {
        MATRIX_LOAD_32X16_B16_LDS(lds_addr_per_wave, srsrc,, t);
    } else {
        MATRIX_LOAD_32X16_B16_LDS(lds_addr_per_wave, srsrc,,);
    }
#elif defined(__gfx946__) || defined(__gfx92a__)
    int lds_addr_per_wave = reinterpret_cast<size_t>(shared_addr) + (lds_offset);
    if constexpr (r && t) {
        MATRIX_LOAD_32X16_B16_LDS_GFX946(lds_addr_per_wave, srsrc, r, t);
    } else if constexpr (r && !t) {
        MATRIX_LOAD_32X16_B16_LDS_GFX946(lds_addr_per_wave, srsrc, r,);
    } else if constexpr (!r && t) {
        MATRIX_LOAD_32X16_B16_LDS_GFX946(lds_addr_per_wave, srsrc,, t);
    } else {
        MATRIX_LOAD_32X16_B16_LDS_GFX946(lds_addr_per_wave, srsrc,,);
    }
#endif
}

template<int min_value, int max_value>
__forceinline__ __device__ int inline_min_max(int source) {
    /*
        To avoid usage of v_med3_i32
            ----> to avoid usage of __builtin_amdgcn_readfirstlane
                ----> to avoid usage of 5 nops for mls data hazard
    */
    return max(min_value, min(max_value, source));
}

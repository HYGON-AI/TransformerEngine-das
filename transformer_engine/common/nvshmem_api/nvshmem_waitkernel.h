/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_NVSHMEM_WAITKERNEL_H
#define TRANSFORMER_ENGINE_COMMON_NVSHMEM_WAITKERNEL_H

#include <cuda_runtime_api.h>

#ifdef __cplusplus
#include <cstdint>
extern "C" {
#else
#include <stdint.h>
#endif

/*! \enum WaitKind
 *  \brief Types of wait operations that can be performed.
 */
enum class WaitKind {
  KERNEL_WAIT = 0,  /*!< Wait using a CUDA kernel */
  NVSHMEM_WAIT = 1, /*!< Wait using NVSHMEM wait operation */
  STREAM_WAIT = 2   /*!< Wait using CUDA stream synchronization */
};

/*! \brief Wait on a signal until a certain condition is met.
 *
 *  \param[in]     sig_addr        The address of the signal to wait on.
 *  \param[in]     wait_kind       The kind of wait to perform.
 *  \param[in]     stream          The stream to wait on.
 */
void nvshmem_wait_on_stream(uint64_t* sig_addr, WaitKind wait_kind, cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#if defined(NVTE_ENABLE_NVSHMEM) && defined(USE_ROCM) && defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>

#include <cstddef>

// All threads in the workgroup participate. The caller owns symmetric buffers,
// team, context (where supported), and ordering across PEs.
namespace transformer_engine::rocshmem_internal {

__device__ inline void alltoall_wg(rocshmem::rocshmem_ctx_t ctx, rocshmem::rocshmem_team_t team,
                                   unsigned char* dst, const unsigned char* src, int bytes_per_pe) {
  rocshmem::rocshmem_ctx_uchar_alltoall_wg(ctx, team, dst, src, bytes_per_pe);
}

// Counts and offsets are in bytes. The backend takes a mutable source pointer.
__device__ inline void alltoallv_wg(rocshmem::rocshmem_team_t team, unsigned char* dst,
                                    const size_t* dst_counts, const size_t* dst_offsets,
                                    unsigned char* src, const size_t* src_counts,
                                    const size_t* src_offsets) {
  rocshmem::rocshmem_uchar_alltoallv_wg(team, dst, dst_counts, dst_offsets, src, src_counts,
                                       src_offsets);
}

__device__ inline void allgather_wg(rocshmem::rocshmem_ctx_t ctx, rocshmem::rocshmem_team_t team,
                                    unsigned char* dst, const unsigned char* src, int bytes_per_pe) {
  rocshmem::rocshmem_ctx_uchar_fcollect_wg(ctx, team, dst, src, bytes_per_pe);
}

__device__ inline void broadcast_wg(rocshmem::rocshmem_ctx_t ctx, rocshmem::rocshmem_team_t team,
                                    unsigned char* dst, const unsigned char* src, int bytes, int root) {
  rocshmem::rocshmem_ctx_uchar_broadcast_wg(ctx, team, dst, src, bytes, root);
}

__device__ inline int float_sum_allreduce_wg(rocshmem::rocshmem_ctx_t ctx,
                                             rocshmem::rocshmem_team_t team,
                                             float* dst, const float* src, int elements) {
  return rocshmem::rocshmem_ctx_float_sum_reduce_wg(ctx, team, dst, src, elements);
}

__device__ inline int float_sum_reduce_scatter_wg(rocshmem::rocshmem_ctx_t ctx,
                                                  rocshmem::rocshmem_team_t team,
                                                  float* dst, const float* src, int elements_per_pe) {
  return rocshmem::rocshmem_ctx_float_sum_reduce_scatter_wg(ctx, team, dst, src, elements_per_pe);
}

}  // namespace transformer_engine::rocshmem_internal
#endif  // NVTE_ENABLE_NVSHMEM && USE_ROCM && __HIPCC__

#endif  // TRANSFORMER_ENGINE_COMMON_NVSHMEM_WAITKERNEL_H

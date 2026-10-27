/*************************************************************************
 * Copyright (c) 2026, ByteDance Ltd. & Advanced Micro Devices, Inc.
 * Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * 
 * Modified by Hygon Information Technology Co., Ltd., 2026.
 *
 * Flux fused communication + GEMM API for Transformer Engine.
 *
 * Mirrors the role of comm_gemm.h (cuBLASMp): TE exposes stable entry points;
 * implementation lives in flux_comm_gemm.cpp and calls ByteDance Flux
 * (AGGemm / GemmRS), matching flux-develop-dtk/test/cpp_test.
 *
 * Requires NVTE_WITH_FLUX=ON at CMake configure time.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_FLUX_COMM_GEMM_H_
#define TRANSFORMER_ENGINE_FLUX_COMM_GEMM_H_

#include "transformer_engine.h"

#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <c10/util/intrusive_ptr.h>

namespace transformer_engine {

/*! \brief Opaque context for Flux comm+GEMM (holds ProcessGroup and caches). */
struct NVTEFluxCommGemmCtx;

/*! \brief Create Flux comm-GEMM context.
 *
 *  \param[in] process_group  PyTorch NCCL process group (same pattern as cpp_test).
 *  \param[in] nnodes         Number of nodes (often 1 for single-node).
 */
NVTEFluxCommGemmCtx *nvte_flux_comm_gemm_ctx_create(
    c10::intrusive_ptr<c10d::ProcessGroup> process_group, int32_t nnodes);

/*! \brief Destroy context. */
void nvte_flux_comm_gemm_ctx_destroy(NVTEFluxCommGemmCtx *ctx);

/*! \brief AllGather + GEMM, same tensor roles as \ref nvte_all_gather_gemm.
 *
 *  Layout matches flux-develop-dtk test/cpp_test/ag_test/main.cpp (row-major buffers):
 *  - Local \p a: shape (m/world_size, k); \p transa must be false (physical layout only).
 *  - Local \p b: if \p transb is false, shape (n/world_size, k); if true, (k, n/world_size).
 *  - Local \p d: shape (m, n/world_size)
 *  - \p transb maps to Flux transpose_weight (memory layout of B, not cuBLAS op(B)).
 *
 *  FP8 requires matching input/weight dtypes, transb=false, and scale pointers.
 *  \p pre_act_out and cuBLASMp-style \p grad / \p accumulate are not supported yet.
 */
void nvte_flux_all_gather_gemm(NVTEFluxCommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                               const NVTETensor a, const NVTETensor b, const NVTETensor d,
                               const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                               bool transb, bool grad, bool accumulate, int comm_sm_count,
                               cudaStream_t main_stream, const float *input_scale = nullptr,
                               const float *weight_scale = nullptr,
                               const float *output_scale = nullptr, int quant_mode = 0);

/*! \brief GEMM + ReduceScatter, same roles as \ref nvte_gemm_reduce_scatter.
 *
 *  Layout matches test/cpp_test/rs_test/main.cpp (row-major buffers):
 *  - Local \p a: shape (m, k/world_size); \p transa must be false (physical layout only).
 *  - Local \p b: if \p transb is false, shape (n, k/world_size); if true, (k/world_size, n).
 *  - Local \p d: shape (m/world_size, n), receives the reduced-scattered result.
 *  - \p transb maps to Flux transpose_weight (memory layout of B, not cuBLAS op(B)).
 *
 *  FP8 requires matching input/weight dtypes, transb=false, and scale pointers.
 */
void nvte_flux_gemm_reduce_scatter(NVTEFluxCommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                                    const NVTETensor a, const NVTETensor b, const NVTETensor d,
                                    const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                                    bool transb, bool grad, bool accumulate, int comm_sm_count,
                                    cudaStream_t main_stream, const float *input_scale = nullptr,
                                    const float *weight_scale = nullptr,
                                    const float *output_scale = nullptr, int quant_mode = 0);

/*! \brief Inject an existing torch.distributed ProcessGroup for TE flux to reuse.
 *
 *  By default, the first call to \ref nvte_comm_gemm_ctx_create on a build with
 *  NVTE_WITH_FLUX=ON will spin up its own TCPStore + ProcessGroupNCCL on
 *  MASTER_ADDR / MASTER_PORT (default 127.0.0.1:29501).  Subsequent ctx_creates
 *  reuse the cached PG.
 *
 *  Call this *before* the first \ref nvte_comm_gemm_ctx_create to supply your
 *  own PG instead — e.g. when the host process has already initialised
 *  torch.distributed via torchrun and wants TE to avoid a second rendezvous.
 *  Passing a null intrusive_ptr resets the cache.
 *
 *  Safe to call repeatedly; not thread-safe.  Has no effect on builds without
 *  NVTE_WITH_FLUX.
 */
void nvte_comm_gemm_set_flux_process_group(c10::intrusive_ptr<c10d::ProcessGroup> pg);

}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_FLUX_COMM_GEMM_H_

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

#include "transformer_engine/newton_schulz.h"

#include <cuda_runtime.h>

#include <memory>
#include <vector>

#include "../common.h"
#include "../util/logging.h"

#ifdef NVTE_WITH_CUSOLVERMP

#ifdef __HIP_PLATFORM_AMD__
#include <hipsolverMp.h>
#else
#include <cusolverMp.h>
#endif

using namespace transformer_engine;

namespace {

struct CudaStreamDeleter {
  void operator()(std::remove_pointer_t<cudaStream_t>* stream) const { cudaStreamDestroy(stream); }
};
using CudaStream = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, CudaStreamDeleter>;

struct CudaEventDeleter {
  void operator()(std::remove_pointer_t<cudaEvent_t>* event) const { cudaEventDestroy(event); }
};
using CudaEvent = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, CudaEventDeleter>;

struct CusolverMpHandleDeleter {
#ifdef __HIP_PLATFORM_AMD__
  void operator()(hipsolverMpHandle_t handle) const { hipsolverMpDestroy(handle); }
#else
  void operator()(cusolverMpHandle_t handle) const { cusolverMpDestroy(handle); }
#endif
};
#ifdef __HIP_PLATFORM_AMD__
using CusolverMpHandle =
    std::unique_ptr<std::remove_pointer_t<hipsolverMpHandle_t>, CusolverMpHandleDeleter>;
#else
using CusolverMpHandle =
    std::unique_ptr<std::remove_pointer_t<cusolverMpHandle_t>, CusolverMpHandleDeleter>;
#endif

struct CusolverMpGridDeleter {
#ifdef __HIP_PLATFORM_AMD__
  void operator()(hipsolverMpGrid_t grid) const { hipsolverMpDestroyGrid(grid); }
#else
  void operator()(cusolverMpGrid_t grid) const { cusolverMpDestroyGrid(grid); }
#endif
};
#ifdef __HIP_PLATFORM_AMD__
using CusolverMpGrid =
    std::unique_ptr<std::remove_pointer_t<hipsolverMpGrid_t>, CusolverMpGridDeleter>;
#else
using CusolverMpGrid =
    std::unique_ptr<std::remove_pointer_t<cusolverMpGrid_t>, CusolverMpGridDeleter>;
#endif

struct CusolverMpMatrixDescDeleter {
#ifdef __HIP_PLATFORM_AMD__
  void operator()(hipsolverMpMatrixDescriptor_t desc) const { hipsolverMpDestroyMatrixDesc(desc); }
#else
  void operator()(cusolverMpMatrixDescriptor_t desc) const { cusolverMpDestroyMatrixDesc(desc); }
#endif
};
#ifdef __HIP_PLATFORM_AMD__
using CusolverMpMatrixDesc =
    std::unique_ptr<std::remove_pointer_t<hipsolverMpMatrixDescriptor_t>, CusolverMpMatrixDescDeleter>;
#else
using CusolverMpMatrixDesc = std::unique_ptr<std::remove_pointer_t<cusolverMpMatrixDescriptor_t>,
                                             CusolverMpMatrixDescDeleter>;
#endif

struct CusolverMpNSDescDeleter {
#ifdef __HIP_PLATFORM_AMD__
  void operator()(hipsolverMpNewtonSchulzDescriptor_t desc) const {
    hipsolverMpNewtonSchulzDescriptorDestroy(desc);
  }
#else
  void operator()(cusolverMpNewtonSchulzDescriptor_t desc) const {
    cusolverMpNewtonSchulzDescriptorDestroy(desc);
  }
#endif
};
#ifdef __HIP_PLATFORM_AMD__
using CusolverMpNSDesc =
    std::unique_ptr<std::remove_pointer_t<hipsolverMpNewtonSchulzDescriptor_t>, CusolverMpNSDescDeleter>;
#else
using CusolverMpNSDesc = std::unique_ptr<std::remove_pointer_t<cusolverMpNewtonSchulzDescriptor_t>,
                                         CusolverMpNSDescDeleter>;
#endif

CusolverMpHandle MakeCusolverMpHandle(int device_id, cudaStream_t stream) {
#ifdef __HIP_PLATFORM_AMD__
  hipsolverMpHandle_t raw{};
  NVTE_CHECK_CUSOLVERMP(hipsolverMpCreate(&raw, device_id, stream));
#else
  cusolverMpHandle_t raw{};
  NVTE_CHECK_CUSOLVERMP(cusolverMpCreate(&raw, device_id, stream));
#endif
  return CusolverMpHandle(raw);
}

#ifdef __HIP_PLATFORM_AMD__
CusolverMpGrid MakeCusolverMpGrid(hipsolverMpHandle_t handle, ncclComm_t comm, int32_t nprow,
                                  int32_t npcol, hipsolverMpGridMapping_t mapping) {
#else
CusolverMpGrid MakeCusolverMpGrid(cusolverMpHandle_t handle, ncclComm_t comm, int32_t nprow,
                                  int32_t npcol, cusolverMpGridMapping_t mapping) {
#endif
#ifdef __HIP_PLATFORM_AMD__
  hipsolverMpGrid_t raw{};
  NVTE_CHECK_CUSOLVERMP(hipsolverMpCreateDeviceGrid(handle, &raw, comm, nprow, npcol, mapping));
#else
  cusolverMpGrid_t raw{};
  NVTE_CHECK_CUSOLVERMP(cusolverMpCreateDeviceGrid(handle, &raw, comm, nprow, npcol, mapping));
#endif
  return CusolverMpGrid(raw);
}

#ifdef __HIP_PLATFORM_AMD__
CusolverMpMatrixDesc MakeCusolverMpMatrixDesc(hipsolverMpGrid_t grid, cudaDataType_t dtype,
                                              int64_t m, int64_t n, int64_t mb, int64_t nb,
                                              uint32_t rsrc, uint32_t csrc, int64_t lld) {
#else
CusolverMpMatrixDesc MakeCusolverMpMatrixDesc(cusolverMpGrid_t grid, cudaDataType_t dtype,
                                              int64_t m, int64_t n, int64_t mb, int64_t nb,
                                              uint32_t rsrc, uint32_t csrc, int64_t lld) {
#endif
#ifdef __HIP_PLATFORM_AMD__
  hipsolverMpMatrixDescriptor_t raw{};
  NVTE_CHECK_CUSOLVERMP(
      hipsolverMpCreateMatrixDesc(&raw, grid, dtype, m, n, mb, nb, rsrc, csrc, lld));
#else
  cusolverMpMatrixDescriptor_t raw{};
  NVTE_CHECK_CUSOLVERMP(
      cusolverMpCreateMatrixDesc(&raw, grid, dtype, m, n, mb, nb, rsrc, csrc, lld));
#endif
  return CusolverMpMatrixDesc(raw);
}

CusolverMpNSDesc MakeCusolverMpNSDesc() {
#ifdef __HIP_PLATFORM_AMD__
  hipsolverMpNewtonSchulzDescriptor_t raw{};
  NVTE_CHECK_CUSOLVERMP(hipsolverMpNewtonSchulzDescriptorCreate(&raw));
#else
  cusolverMpNewtonSchulzDescriptor_t raw{};
  NVTE_CHECK_CUSOLVERMP(cusolverMpNewtonSchulzDescriptorCreate(&raw));
#endif
  return CusolverMpNSDesc(raw);
}

CudaStream MakeCudaStream() {
  cudaStream_t raw{};
  NVTE_CHECK_CUDA(cudaStreamCreate(&raw));
  return CudaStream(raw);
}

CudaEvent MakeCudaEvent() {
  cudaEvent_t raw{};
  NVTE_CHECK_CUDA(cudaEventCreate(&raw));
  return CudaEvent(raw);
}

}  // namespace

struct NVTECusolverMpCtx {
  int64_t nranks;
  int64_t rank;
  CudaStream stream;
  CudaEvent in_ready;
  CudaEvent out_ready;
  CusolverMpHandle handle;
  CusolverMpGrid grid;
  void* workspace;
  size_t workspace_size;
  bool workspace_registered;
};

namespace {

void FreeWorkspace(NVTECusolverMpCtx* ctx) {
  if (ctx->workspace == nullptr) {
    return;
  }
  if (ctx->workspace_registered) {
#ifdef __HIP_PLATFORM_AMD__
    NVTE_CHECK_CUSOLVERMP(hipsolverMpBufferDeregister(ctx->grid.get(), ctx->workspace));
#else
    NVTE_CHECK_CUSOLVERMP(cusolverMpBufferDeregister(ctx->grid.get(), ctx->workspace));
#endif
    NVTE_CHECK_NCCL(ncclMemFree(ctx->workspace));
  } else {
    NVTE_CHECK_CUDA(cudaFree(ctx->workspace));
  }
  ctx->workspace = nullptr;
  ctx->workspace_size = 0;
  ctx->workspace_registered = false;
}

}  // namespace

NVTECusolverMpCtx* nvte_cusolvermp_ctx_create(ncclComm_t comm, int nranks, int rank) {
  NVTE_API_CALL(nvte_cusolvermp_ctx_create);
  NVTE_CHECK(comm != nullptr, "NCCL communicator must be non-null");
  NVTE_CHECK(nranks > 0, "Number of ranks must be positive, got ", nranks);
  NVTE_CHECK(rank >= 0 && rank < nranks, "Rank ", rank, " is outside [0, ", nranks, ")");

  int comm_nranks{};
  int comm_rank{};
  NVTE_CHECK_NCCL(ncclCommCount(comm, &comm_nranks));
  NVTE_CHECK_NCCL(ncclCommUserRank(comm, &comm_rank));
  NVTE_CHECK(comm_nranks == nranks, "NCCL communicator has ", comm_nranks,
             " ranks, but the process group reports ", nranks);
  NVTE_CHECK(comm_rank == rank, "NCCL communicator rank is ", comm_rank,
             ", but the process group reports ", rank);

  int device_id{};
  NVTE_CHECK_CUDA(cudaGetDevice(&device_id));

  auto stream = MakeCudaStream();
  auto in_ready = MakeCudaEvent();
  auto out_ready = MakeCudaEvent();

  auto handle = MakeCusolverMpHandle(device_id, stream.get());
#ifdef __HIP_PLATFORM_AMD__
  auto grid = MakeCusolverMpGrid(handle.get(), comm, nranks, 1, HIPSOLVERMP_GRID_MAPPING_COL_MAJOR);
#else
  auto grid = MakeCusolverMpGrid(handle.get(), comm, nranks, 1, CUSOLVERMP_GRID_MAPPING_COL_MAJOR);
#endif

  return new NVTECusolverMpCtx{
      nranks,
      rank,
      std::move(stream),
      std::move(in_ready),
      std::move(out_ready),
      std::move(handle),
      std::move(grid),
      nullptr,
      0,
      false,
  };
}

void nvte_cusolvermp_ctx_destroy(NVTECusolverMpCtx* ctx) {
  NVTE_API_CALL(nvte_cusolvermp_ctx_destroy);
  FreeWorkspace(ctx);
  // Destroy handle and grid before the stream they depend on
  ctx->grid.reset();
  ctx->handle.reset();
  delete ctx;
}

void nvte_newton_schulz(NVTECusolverMpCtx* ctx, int64_t m, int64_t n, NVTETensor x,
                        int64_t num_iterations, const float* coefficients, int64_t num_coefficients,
                        cudaStream_t caller_stream) {
  NVTE_API_CALL(nvte_newton_schulz);
  NVTE_CHECK(num_coefficients == num_iterations * 3, num_iterations, " iterations require ",
             num_iterations * 3, " coefficients, but ", num_coefficients, " are passed");
  const auto* t = convertNVTETensorCheck(x);

  // Make the internal stream wait for the caller's stream so that
  // the input tensor is ready before cuSolverMp reads it.
  NVTE_CHECK_CUDA(cudaEventRecord(ctx->in_ready.get(), caller_stream));
  NVTE_CHECK_CUDA(cudaStreamWaitEvent(ctx->stream.get(), ctx->in_ready.get()));

  // Block size for ScaLAPACK-style distribution
  const int64_t mb = m;
  const int64_t nb = (n + ctx->nranks - 1) / ctx->nranks;

  // Compute local leading dimension
#ifdef __HIP_PLATFORM_AMD__
  const int64_t local_cols = hipsolverMpNUMROC(n, nb, ctx->rank, 0, ctx->nranks);
#else
  const int64_t local_cols = cusolverMpNUMROC(n, nb, ctx->rank, 0, ctx->nranks);
#endif
  NVTE_CHECK(t->shape().size() == 2, "Shape size:", t->shape().size());
  NVTE_CHECK(t->shape()[1] == local_cols, "Tensor cols:", t->shape()[1], "Local cols:", local_cols);
  const int64_t lld = std::max(local_cols, static_cast<int64_t>(1));

  cudaDataType_t cuda_dtype = get_cuda_dtype(t->dtype());

  // Create matrix descriptor
  auto mat_desc = MakeCusolverMpMatrixDesc(ctx->grid.get(), cuda_dtype, n, m, nb, mb, 0, 0, lld);

  // Create Newton-Schulz descriptor
  auto ns_desc = MakeCusolverMpNSDesc();

  // Query workspace sizes
  size_t wrksp_size_device = 0;
  size_t wrksp_size_host = 0;
#ifdef __HIP_PLATFORM_AMD__
  NVTE_CHECK_CUSOLVERMP(hipsolverMpNewtonSchulz_bufferSize(
#else
  NVTE_CHECK_CUSOLVERMP(cusolverMpNewtonSchulz_bufferSize(
#endif
      ctx->handle.get(), ns_desc.get(), n, m, t->data.dptr, 1, 1, mat_desc.get(), num_iterations,
      coefficients, CUDA_R_32F, &wrksp_size_device, &wrksp_size_host));

  // Allocate/grow device workspace
  if (ctx->workspace_size < wrksp_size_device) {
    FreeWorkspace(ctx);

    void* workspace = nullptr;
    bool workspace_registered = false;

    if (ncclMemAlloc(&workspace, wrksp_size_device) == ncclSuccess) {
#ifdef __HIP_PLATFORM_AMD__
      if (hipsolverMpBufferRegister(ctx->grid.get(), workspace, wrksp_size_device) ==
          HIPSOLVER_STATUS_SUCCESS) {
#else
      if (cusolverMpBufferRegister(ctx->grid.get(), workspace, wrksp_size_device) ==
          CUSOLVER_STATUS_SUCCESS) {
#endif
        workspace_registered = true;
      } else {
        NVTE_CHECK_NCCL(ncclMemFree(workspace));
        workspace = nullptr;
      }
    }

    if (workspace == nullptr) {
      NVTE_CHECK_CUDA(cudaMalloc(&workspace, wrksp_size_device));
    }

    ctx->workspace = workspace;
    ctx->workspace_size = wrksp_size_device;
    ctx->workspace_registered = workspace_registered;
  }

  // Allocate host workspace
  std::vector<uint8_t> workspace_host(wrksp_size_host);

  // Execute Newton-Schulz
#ifdef __HIP_PLATFORM_AMD__
  NVTE_CHECK_CUSOLVERMP(hipsolverMpNewtonSchulz(
#else
  NVTE_CHECK_CUSOLVERMP(cusolverMpNewtonSchulz(
#endif
      ctx->handle.get(), ns_desc.get(), n, m, t->data.dptr, 1, 1, mat_desc.get(), num_iterations,
      coefficients, CUDA_R_32F, ctx->workspace, ctx->workspace_size, workspace_host.data(),
      workspace_host.size(), nullptr));

  // Make the caller's stream wait for the internal stream so that
  // the output tensor is ready before the caller uses it.
  NVTE_CHECK_CUDA(cudaEventRecord(ctx->out_ready.get(), ctx->stream.get()));
  NVTE_CHECK_CUDA(cudaStreamWaitEvent(caller_stream, ctx->out_ready.get()));
}

#else  // NVTE_WITH_CUSOLVERMP

struct NVTECusolverMpCtx {};

NVTECusolverMpCtx* nvte_cusolvermp_ctx_create(ncclComm_t comm, int nranks, int rank) {
  NVTE_ERROR("Transformer Engine has not been built with cuSolverMp support.");
}

void nvte_cusolvermp_ctx_destroy(NVTECusolverMpCtx* ctx) {
  NVTE_ERROR("Transformer Engine has not been built with cuSolverMp support.");
}

void nvte_newton_schulz(NVTECusolverMpCtx* ctx, int64_t m, int64_t n, NVTETensor x,
                        int64_t num_iterations, const float* coefficients, int64_t num_coefficients,
                        cudaStream_t caller_stream) {
  NVTE_ERROR("Transformer Engine has not been built with cuSolverMp support.");
}

#endif  // NVTE_WITH_CUSOLVERMP

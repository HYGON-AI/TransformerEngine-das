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

#include "transformer_engine/comm_gemm.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../common.h"
#include "../util/logging.h"
#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
#include <transformer_engine/flux_comm_gemm.h>
#include <torch/version.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>
#if __has_include(<torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>) && defined(USE_C10D_NCCL)
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#define TE_FLUX_HAS_PG_NCCL 1
#else
#define TE_FLUX_HAS_PG_NCCL 0
#endif
#include <chrono>
#include <cstdlib>
#endif

#ifdef NVTE_WITH_CUBLASMP

#include <cublasmp.h>

using namespace transformer_engine;

#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
// Set NVTE_LOG_COMM_GEMM_FLUX=1 to print Flux dispatch trace to stderr (all ranks).
#define NVTE_COMM_GEMM_FLUX_LOG(fmt, ...)                                                         \
  do {                                                                                           \
    const char* _nvte_flux_log_env = std::getenv("NVTE_LOG_COMM_GEMM_FLUX");                       \
    if (_nvte_flux_log_env != nullptr && _nvte_flux_log_env[0] != '\0' &&                        \
        _nvte_flux_log_env[0] != '0') {                                                          \
      fprintf(stderr, "[NVTE comm_gemm][Flux] " fmt, ##__VA_ARGS__);                             \
      fflush(stderr);                                                                            \
    }                                                                                            \
  } while (0)
#endif

#if defined(NVTE_WITH_CUBLASMP)
#define NVTE_ENABLE_CUBLASMP 1
#else
#define NVTE_ENABLE_CUBLASMP 0
#endif

namespace {

#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
#if !defined(TORCH_VERSION_MAJOR) || !defined(TORCH_VERSION_MINOR)
#define TE_FLUX_C10D_LEGACY_TCPSTORE 1
#elif (TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
#define TE_FLUX_C10D_LEGACY_TCPSTORE 0
#else
#define TE_FLUX_C10D_LEGACY_TCPSTORE 1
#endif
#endif

// TODO: log warnings on failures of the *Destroy calls below, once TE has such ability.
// For now, just silently ignoring the errors, since the only diag available in TE is throwing
// exceptions, but these calls will typically be made from destructors, so cannot throw.

template <typename HandlePtr, typename CreateFn, typename DestroyFn, typename... Args>
auto CreateWithCudaCheck(CreateFn create_fn, DestroyFn destroy_fn, Args&&... args) {
  using Handle = std::remove_pointer_t<HandlePtr>;
  HandlePtr raw{};
  NVTE_CHECK_CUDA(create_fn(&raw, std::forward<Args>(args)...));
  return std::unique_ptr<Handle, DestroyFn>(raw, destroy_fn);
}

using CudaStream =
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>;

CudaStream CudaStreamCreate() {
  return CreateWithCudaCheck<cudaStream_t>(cudaStreamCreate, cudaStreamDestroy);
}

using CudaEvent = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>;

CudaEvent CudaEventCreate(unsigned flags) {
  return CreateWithCudaCheck<cudaEvent_t>(cudaEventCreateWithFlags, cudaEventDestroy, flags);
}

template <bool raw_last, typename HandlePtr, typename CreateFn, typename DestroyFn,
          typename... Args>
auto CreateWithCublasMpCheck(CreateFn create_fn, DestroyFn destroy_fn, Args&&... args) {
  using Handle = std::remove_pointer_t<HandlePtr>;
  HandlePtr raw{};
  if constexpr (raw_last) {
    NVTE_CHECK_CUBLASMP(create_fn(std::forward<Args>(args)..., &raw));
  } else {
    NVTE_CHECK_CUBLASMP(create_fn(&raw, std::forward<Args>(args)...));
  }
  return std::unique_ptr<Handle, DestroyFn>(raw, destroy_fn);
}

#if NVTE_ENABLE_CUBLASMP
using CublasMp =
    std::unique_ptr<std::remove_pointer_t<cublasMpHandle_t>, decltype(&cublasMpDestroy)>;

CublasMp CublasMpCreate(cudaStream_t stream) {
  return CreateWithCublasMpCheck<false, cublasMpHandle_t>(cublasMpCreate, cublasMpDestroy, stream);
}

using CublasMpGrid =
    std::unique_ptr<std::remove_pointer_t<cublasMpGrid_t>, decltype(&cublasMpGridDestroy)>;

CublasMpGrid CublasMpGridCreate(int64_t nprow, int64_t npcol, cublasMpGridLayout_t layout,
                                ncclComm_t comm) {
  return CreateWithCublasMpCheck<true, cublasMpGrid_t>(cublasMpGridCreate, cublasMpGridDestroy,
                                                       nprow, npcol, layout, comm);
}

using CublasMpMatrixDesc = std::unique_ptr<std::remove_pointer_t<cublasMpMatrixDescriptor_t>,
                                           decltype(&cublasMpMatrixDescriptorDestroy)>;

CublasMpMatrixDesc CublasMpMatrixDescCreate(int64_t m, int64_t n, int64_t mb, int64_t nb,
                                            int64_t rsrc, int64_t csrc, int64_t lld,
                                            cudaDataType_t type, cublasMpGrid_t grid) {
  return CreateWithCublasMpCheck<true, cublasMpMatrixDescriptor_t>(
      cublasMpMatrixDescriptorCreate, cublasMpMatrixDescriptorDestroy, m, n, mb, nb, rsrc, csrc,
      lld, type, grid);
}

using CublasMpMatmulDesc = std::unique_ptr<std::remove_pointer_t<cublasMpMatmulDescriptor_t>,
                                           decltype(&cublasMpMatmulDescriptorDestroy)>;

CublasMpMatmulDesc CublasMpMatmulDescCreate(cublasComputeType_t compute_type) {
  return CreateWithCublasMpCheck<false, cublasMpMatmulDescriptor_t>(
      cublasMpMatmulDescriptorCreate, cublasMpMatmulDescriptorDestroy, compute_type);
}
#endif

#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
// Process-wide cache for the flux ProcessGroup.  Reused across every
// nvte_comm_gemm_ctx_create call so we only pay the TCPStore + ProcessGroupNCCL
// rendezvous cost once per process (otherwise repeated test fixtures, multi-ctx
// users, or training loops would re-bind port 29501 and stall).  May be set
// externally via nvte_comm_gemm_set_flux_process_group() so callers that have
// already initialised torch.distributed (e.g. torchrun + python) can hand TE
// their existing PG instead of TE creating a second one.
// Not thread-safe: TE expects single-threaded setup, like the rest of the API.
c10::intrusive_ptr<c10d::ProcessGroup>& flux_process_group_cache() {
  static c10::intrusive_ptr<c10d::ProcessGroup> pg;
  return pg;
}

c10::intrusive_ptr<c10d::ProcessGroup> create_flux_process_group(int rank, int world_size) {
  auto& cached = flux_process_group_cache();
  if (cached) {
    NVTE_CHECK(static_cast<int>(cached->getRank()) == rank &&
                   static_cast<int>(cached->getSize()) == world_size,
               "Flux: cached ProcessGroup has rank/size (",
               static_cast<int>(cached->getRank()), "/",
               static_cast<int>(cached->getSize()),
               ") different from requested (", rank, "/", world_size,
               ").  Either reset it via nvte_comm_gemm_set_flux_process_group(nullptr) "
               "or call nvte_comm_gemm_ctx_create with matching dimensions.");
    NVTE_COMM_GEMM_FLUX_LOG("create_flux_process_group: reusing cached PG rank=%d world=%d\n",
                            rank, world_size);
    return cached;
  }

  const char* addr_env = std::getenv("MASTER_ADDR");
  std::string master_addr = addr_env ? addr_env : "127.0.0.1";
  const char* port_env = std::getenv("MASTER_PORT");
  int master_port = port_env ? std::stoi(port_env) : 29501;
  c10::intrusive_ptr<c10d::Store> store;
  c10::intrusive_ptr<c10d::ProcessGroup> pg;

#if TE_FLUX_C10D_LEGACY_TCPSTORE
  store = c10::make_intrusive<c10d::TCPStore>(master_addr, master_port, world_size,
                                               /*isServer=*/(rank == 0));
  auto options = c10::make_intrusive<c10d::ProcessGroup::Options>(
      "nccl", std::chrono::milliseconds(1800 * 1000));
  pg = c10::make_intrusive<c10d::ProcessGroup>(store, rank, world_size, options);
#else
  c10d::TCPStoreOptions store_opts{};
  store_opts.port = static_cast<std::uint16_t>(master_port);
  store_opts.isServer = (rank == 0);
  store_opts.numWorkers = static_cast<std::size_t>(world_size);
  store_opts.useLibUV = false;
  store = c10::make_intrusive<c10d::TCPStore>(master_addr, store_opts);
  pg = c10::make_intrusive<c10d::ProcessGroup>(store, rank, world_size);
#endif
#if TE_FLUX_HAS_PG_NCCL
  auto nccl_backend = c10::make_intrusive<c10d::ProcessGroupNCCL>(store, rank, world_size);
  pg->setBackend(c10::DeviceType::CUDA, c10d::ProcessGroup::BackendType::NCCL, nccl_backend);
  NVTE_COMM_GEMM_FLUX_LOG("create_flux_process_group: ProcessGroupNCCL attached rank=%d world=%d\n",
                          rank, world_size);
#else
  NVTE_ERROR("NVTE_WITH_FLUX requires torch ProcessGroupNCCL support, "
             "but ProcessGroupNCCL header is unavailable in this PyTorch build.");
#endif
  cached = pg;
  return pg;
}
#endif

}  // namespace

#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
namespace transformer_engine {
void nvte_comm_gemm_set_flux_process_group(c10::intrusive_ptr<c10d::ProcessGroup> pg) {
  NVTE_API_CALL(nvte_comm_gemm_set_flux_process_group);
  flux_process_group_cache() = std::move(pg);
}
}  // namespace transformer_engine
#endif

struct NVTECommGemmCtx {
  int64_t nranks;
  int64_t rank;
  ncclComm_t comm;
#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
  c10::intrusive_ptr<c10d::ProcessGroup> flux_pg;
  NVTEFluxCommGemmCtx* flux_ctx = nullptr;
#endif
  CudaStream stream;
  CudaEvent event;
#if NVTE_ENABLE_CUBLASMP
  CublasMp cublas_mp;
  CublasMpGrid grid_col_major;
  CublasMpGrid grid_row_major;
  CublasMpMatrixDesc a_desc;
  CublasMpMatrixDesc b_desc;
  CublasMpMatrixDesc d_desc;
  CublasMpMatmulDesc matmul_desc;
  void* workspace;
  size_t workspace_size;
#endif
};

namespace {

int64_t block_size(NVTECommGemmCtx* ctx, int64_t global_size) {
  // Use non-cyclic layout to maximize opportunity for comm overlap.
  return (global_size + ctx->nranks - 1) / ctx->nranks;
}

#if NVTE_ENABLE_CUBLASMP
void AgGemmInitMatrices(NVTECommGemmCtx* ctx, int64_t* ldd, int64_t m, int64_t n, int64_t k,
                        const Tensor* a, const Tensor* b, const Tensor* d, bool transa,
                        bool transb) {
  const auto [a0, a1] = a->flat_2d_dims();
  const auto [b0, b1] = b->flat_2d_dims();
  const auto [d0, d1] = d->flat_2d_dims();

  if (transa) {
    NVTE_CHECK(a1 == k, "Unsupported tensor dimension in A: expected ", k, ", got ", a1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(k, m, k, block_size(ctx, m), 0, 0, k,
                                                     get_cuda_dtype(a->dtype()),
                                                     ctx->grid_row_major.get(), ctx->a_desc.get()));
  } else {
    NVTE_CHECK(a0 == k, "Unsupported tensor dimension in A: expected ", k, ", got ", a0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(m, k, block_size(ctx, m), k, 0, 0,
                                                     block_size(ctx, m), get_cuda_dtype(a->dtype()),
                                                     ctx->grid_col_major.get(), ctx->a_desc.get()));
  }
  if (transb) {
    NVTE_CHECK(b0 == k, "Unsupported tensor dimensionin B: expected ", k, ", got ", b0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(n, k, block_size(ctx, n), k, 0, 0,
                                                     block_size(ctx, n), get_cuda_dtype(b->dtype()),
                                                     ctx->grid_col_major.get(), ctx->b_desc.get()));
  } else {
    NVTE_CHECK(b1 == k, "Unsupported tensor dimension in B: expected ", k, ", got ", b1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(k, n, k, block_size(ctx, n), 0, 0, k,
                                                     get_cuda_dtype(b->dtype()),
                                                     ctx->grid_row_major.get(), ctx->b_desc.get()));
  }
  NVTE_CHECK(d0 == n, "Unsupported tensor dimension in D: expected ", n, ", got ", d0);
  *ldd = block_size(ctx, m);
  NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(m, n, block_size(ctx, m), block_size(ctx, n), 0,
                                                   0, *ldd, get_cuda_dtype(d->dtype()),
                                                   ctx->grid_col_major.get(), ctx->d_desc.get()));
}

void GemmRsInitMatrices(NVTECommGemmCtx* ctx, int64_t* ldd, int64_t m, int64_t n, int64_t k,
                        const Tensor* a, const Tensor* b, const Tensor* d, bool transa,
                        bool transb) {
  const auto [a0, a1] = a->flat_2d_dims();
  const auto [b0, b1] = b->flat_2d_dims();
  const auto [d0, d1] = d->flat_2d_dims();

  if (transa) {
    NVTE_CHECK(a0 == m, "Unsupported tensor dimension in A: expected ", m, ", got ", a0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(k, m, block_size(ctx, k), m, 0, 0,
                                                     block_size(ctx, k), get_cuda_dtype(a->dtype()),
                                                     ctx->grid_col_major.get(), ctx->a_desc.get()));
  } else {
    NVTE_CHECK(a1 == m, "Unsupported tensor dimension in A: expected ", m, ", got ", a1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(m, k, m, block_size(ctx, k), 0, 0, m,
                                                     get_cuda_dtype(a->dtype()),
                                                     ctx->grid_row_major.get(), ctx->a_desc.get()));
  }
  // B is (K/P, N) local -- K is distributed across ranks, N is fully replicated.
  if (transb) {
    NVTE_CHECK(b1 == n, "Unsupported tensor dimension in B: expected ", n, ", got ", b1);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(n, k, block_size(ctx, n), block_size(ctx, k),
                                                     0, 0, n, get_cuda_dtype(b->dtype()),
                                                     ctx->grid_row_major.get(), ctx->b_desc.get()));
  } else {
    NVTE_CHECK(b0 == n, "Unsupported tensor dimension in B: expected ", n, ", got ", b0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(
        k, n, block_size(ctx, k), block_size(ctx, n), 0, 0, block_size(ctx, k),
        get_cuda_dtype(b->dtype()), ctx->grid_col_major.get(), ctx->b_desc.get()));
  }
  NVTE_CHECK(d1 == m, "Unsupported tensor dimension in D: expected ", m, ", got ", d1);
  *ldd = m;
  NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(m, n, m, block_size(ctx, n), 0, 0, *ldd,
                                                   get_cuda_dtype(d->dtype()),
                                                   ctx->grid_row_major.get(), ctx->d_desc.get()));

  const cudaDataType_t comm_type = get_cuda_dtype(d->dtype());
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_COMMUNICATION_TYPE, &comm_type,
      sizeof comm_type));
}

void GemmArInitMatrices(NVTECommGemmCtx* ctx, int64_t* ldd, int64_t m, int64_t n, int64_t k,
                        const Tensor* a, const Tensor* b, const Tensor* d, bool transa,
                        bool transb) {
  const auto [a0, a1] = a->flat_2d_dims();
  const auto [b0, b1] = b->flat_2d_dims();
  const auto [d0, d1] = d->flat_2d_dims();

  if (transa) {
    NVTE_CHECK(a0 == m, "Unsupported tensor dimension in A: expected ", m, ", got ", a0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(k, m, block_size(ctx, k), m, 0, 0,
                                                     block_size(ctx, k), get_cuda_dtype(a->dtype()),
                                                     ctx->grid_col_major.get(), ctx->a_desc.get()));
  } else {
    NVTE_ERROR("N transpose flag is not supported for input A");
  }
  if (transb) {
    NVTE_ERROR("T transpose flag is not supported for input B");
  } else {
    NVTE_CHECK(b0 == n, "Unsupported tensor dimension in B: expected ", n, ", got ", b0);
    NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(k, n, block_size(ctx, k), n, 0, 0,
                                                     block_size(ctx, k), get_cuda_dtype(b->dtype()),
                                                     ctx->grid_col_major.get(), ctx->b_desc.get()));
  }
  NVTE_CHECK(d1 == m, "Unsupported tensor dimension in D: expected ", m, ", got ", d1);
  *ldd = m;
  NVTE_CHECK_CUBLASMP(cublasMpMatrixDescriptorInit(m, n * ctx->nranks, m, n, 0, 0, *ldd,
                                                   get_cuda_dtype(d->dtype()),
                                                   ctx->grid_row_major.get(), ctx->d_desc.get()));

  const cublasMpMatmulEpilogue_t epilogue = CUBLASMP_MATMUL_EPILOGUE_ALLREDUCE;
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE, &epilogue,
      sizeof epilogue));
}

using InitMatricesFn = void (*)(NVTECommGemmCtx*, int64_t*, int64_t, int64_t, int64_t,
                                const Tensor*, const Tensor*, const Tensor*, bool, bool);

cublasMpMatmulAlgoType_t cublasmp_algo(NVTECommGemmAlgoType algo) {
  static const std::unordered_map<NVTECommGemmAlgoType, cublasMpMatmulAlgoType_t> s_map{
      {kNVTECommGemmAlgoDefault, CUBLASMP_MATMUL_ALGO_TYPE_DEFAULT},
      {kNVTECommGemmAlgoSplitP2P, CUBLASMP_MATMUL_ALGO_TYPE_SPLIT_P2P},
      {kNVTECommGemmAlgoSplitMulticast, CUBLASMP_MATMUL_ALGO_TYPE_SPLIT_MULTICAST},
      {kNVTECommGemmAlgoAtomicP2P, CUBLASMP_MATMUL_ALGO_TYPE_ATOMIC_P2P},
      {kNVTECommGemmAlgoAtomicMulticast, CUBLASMP_MATMUL_ALGO_TYPE_ATOMIC_MULTICAST},
  };
  auto it = s_map.find(algo);
  return it != s_map.end() ? it->second : static_cast<cublasMpMatmulAlgoType_t>(algo);
}

void cublasmp_gemm(InitMatricesFn init_matrices_fn, NVTECommGemmCtx* ctx, NVTECommGemmAlgoType algo,
                   int64_t m, int64_t n, int64_t k, const Tensor* a, const Tensor* b,
                   const Tensor* d, const Tensor* bias, const Tensor* pre_act_out, bool transa,
                   bool transb, bool grad, bool accumulate, int comm_sm_count,
                   cudaStream_t main_stream) {
  const bool tensor_scaling =
      is_tensor_scaling(a->scaling_mode) && is_tensor_scaling(b->scaling_mode);
  const bool mxfp8 = is_mxfp_scaling(a->scaling_mode) && is_mxfp_scaling(b->scaling_mode);

  NVTE_CHECK(tensor_scaling || mxfp8, "Unsupported scaling modes: A=", to_string(a->scaling_mode),
             ", B=", to_string(b->scaling_mode));
  NVTE_CHECK(is_tensor_scaling(d->scaling_mode),
             "Unsupported scaling mode for D: ", to_string(d->scaling_mode));

  if (mxfp8) {
#if CUBLASMP_VERSION < 801
    NVTE_ERROR("MXFP8 GEMM requires cuBLASMp 0.8.1+.");
#else
    NVTE_CHECK(a->with_gemm_swizzled_scales,
               "MXFP8 scales for A are not in format expected by GEMM");
    NVTE_CHECK(b->with_gemm_swizzled_scales,
               "MXFP8 scales for B are not in format expected by GEMM");
#endif
  }

  // Mirror cublaslt_gemm.cu's input canonicalization. Tensor FP8 columnwise data is a
  // transposed view, while MXFP8 columnwise data keeps the logical shape.
  const bool fp8_needs_tn = !nvte_is_non_tn_fp8_gemm_supported();
  auto canonicalize_input = [fp8_needs_tn](const Tensor* t, bool current_trans, bool is_a,
                                           const char* side) -> std::pair<Tensor, bool> {
    auto use_columnwise = [t](bool new_trans) -> std::pair<Tensor, bool> {
      Tensor view = *t;
      view.data = t->columnwise_data;
      view.scale_inv = t->columnwise_scale_inv;
      view.amax = t->columnwise_amax;
      return {view, new_trans};
    };

    if (is_mxfp_scaling(t->scaling_mode)) {
      if (is_a) {
        if (current_trans) {
          NVTE_CHECK(t->has_data(), "MXFP8 transposed input A is missing row-wise data");
          return {*t, current_trans};
        }
        NVTE_CHECK(t->has_columnwise_data(),
                   "MXFP8 non-transposed input A is missing column-wise data");
        return use_columnwise(current_trans);
      }
      if (current_trans) {
        NVTE_CHECK(t->has_columnwise_data(),
                   "MXFP8 transposed input B is missing column-wise data");
        return use_columnwise(current_trans);
      }
      NVTE_CHECK(t->has_data(), "MXFP8 non-transposed input B is missing row-wise data");
      return {*t, current_trans};
    }

    if (!is_fp8_dtype(t->dtype())) {
      return {*t, current_trans};
    }

    const bool want_trans = is_a;
    const bool hopper_tn_swap = fp8_needs_tn && current_trans != want_trans;
    const bool blackwell_missing_rowwise = !fp8_needs_tn && !t->has_data();
    if (!hopper_tn_swap && !blackwell_missing_rowwise) {
      return {*t, current_trans};
    }
    NVTE_CHECK(t->has_columnwise_data() && is_fp8_dtype(t->columnwise_data.dtype),
               "cuBLASMp FP8 GEMM input ", side, " is missing column-wise usage");
    return use_columnwise(!current_trans);
  };

  auto [a_used, transa_eff] = canonicalize_input(a, transa, /*is_a=*/true, "A");
  auto [b_used, transb_eff] = canonicalize_input(b, transb, /*is_a=*/false, "B");
  transa = transa_eff;
  transb = transb_eff;

  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorInit(ctx->matmul_desc.get(), CUBLAS_COMPUTE_32F));

  int64_t ldd{};
  init_matrices_fn(ctx, &ldd, m, n, k, &a_used, &b_used, d, transa, transb);

  const cublasOperation_t trans_a = transa ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t trans_b = transb ? CUBLAS_OP_T : CUBLAS_OP_N;
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_TRANSA, &trans_a,
      sizeof trans_a));
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_TRANSB, &trans_b,
      sizeof trans_b));
  cublasMpMatmulAlgoType_t algo_attr = cublasmp_algo(algo);
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_ALGO_TYPE, &algo_attr,
      sizeof algo_attr));

  const cublasMpMatmulMatrixScale_t scale_mode = CUBLASMP_MATMUL_MATRIX_SCALE_SCALAR_FP32;
  auto get_input_scale_mode = [&](const Tensor& t) {
#if CUBLASMP_VERSION >= 801
    if (is_mxfp_scaling(t.scaling_mode)) {
      return CUBLASMP_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    }
#endif
    return scale_mode;
  };
  if (is_fp8_dtype(a_used.dtype()) || is_mxfp_scaling(a_used.scaling_mode)) {
    const cublasMpMatmulMatrixScale_t input_scale_mode = get_input_scale_mode(a_used);
    NVTE_CHECK(a_used.scale_inv.dptr, "Scaling must be set for input A");
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_A_SCALE_MODE,
        &input_scale_mode, sizeof input_scale_mode));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_A_SCALE_POINTER,
        &a_used.scale_inv.dptr, sizeof(void*)));
  }
  if (is_fp8_dtype(b_used.dtype()) || is_mxfp_scaling(b_used.scaling_mode)) {
    const cublasMpMatmulMatrixScale_t input_scale_mode = get_input_scale_mode(b_used);
    NVTE_CHECK(b_used.scale_inv.dptr, "Scaling must be set for input B");
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_B_SCALE_MODE,
        &input_scale_mode, sizeof input_scale_mode));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_B_SCALE_POINTER,
        &b_used.scale_inv.dptr, sizeof(void*)));
  }
  if (is_fp8_dtype(d->dtype())) {
    NVTE_CHECK(d->scale.dptr, "Scaling must be set for FP8 dtype");
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_D_SCALE_MODE, &scale_mode,
        sizeof scale_mode));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_D_SCALE_POINTER,
        &d->scale.dptr, sizeof(void*)));
    if (d->amax.dptr) {
      NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
          ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_AMAX_D_POINTER,
          &d->amax.dptr, sizeof(void*)));
    }
  }

  // Might be set to ALLREDUCE before, need to OR with the new flags to set.
  cublasMpMatmulEpilogue_t epilogue{};
  size_t size_read{};
  NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorGetAttribute(
      ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE, &epilogue,
      sizeof epilogue, &size_read));
  NVTE_CHECK(size_read == sizeof epilogue);
  // (bias, gelu, grad) -> epilogue
  const std::map<std::tuple<bool, bool, bool>, cublasMpMatmulEpilogue_t> flags_to_epilogue{
      {{true, true, false}, CUBLASMP_MATMUL_EPILOGUE_GELU_AUX_BIAS},
      {{true, true, true}, CUBLASMP_MATMUL_EPILOGUE_DGELU_BGRAD},
      {{true, false, false}, CUBLASMP_MATMUL_EPILOGUE_BIAS},
      {{true, false, true}, CUBLASMP_MATMUL_EPILOGUE_BGRADB},
      {{false, true, false}, CUBLASMP_MATMUL_EPILOGUE_GELU_AUX},
      {{false, true, true}, CUBLASMP_MATMUL_EPILOGUE_DGELU},
  };
  if (auto it =
          flags_to_epilogue.find({bias ? bias->data.dptr != nullptr : false,
                                  pre_act_out ? pre_act_out->data.dptr != nullptr : false, grad});
      it != flags_to_epilogue.end()) {
    epilogue = static_cast<cublasMpMatmulEpilogue_t>(epilogue | it->second);
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE, &epilogue,
        sizeof epilogue));
  }

  if (bias && bias->data.dptr) {
    cudaDataType_t bias_type = get_cuda_dtype(bias->data.dtype);
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_BIAS_DATA_TYPE, &bias_type,
        sizeof bias_type));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_BIAS_POINTER, &bias->data.dptr,
        sizeof bias->data.dptr));
  }

  if (pre_act_out && pre_act_out->data.dptr) {
    cudaDataType_t aux_type = get_cuda_dtype(pre_act_out->data.dtype);
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_DATA_TYPE,
        &aux_type, sizeof aux_type));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_POINTER,
        &pre_act_out->data.dptr, sizeof pre_act_out->data.dptr));
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_LD, &ldd,
        sizeof ldd));
    if (is_fp8_dtype(pre_act_out->dtype())) {
      NVTE_CHECK(pre_act_out->scale.dptr, "Scaling must be set for FP8 dtype");
      NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
          ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_SCALE_MODE,
          &scale_mode, sizeof scale_mode));
      NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
          ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_SCALE_POINTER,
          &pre_act_out->scale.dptr, sizeof(void*)));
      if (pre_act_out->amax.dptr) {
        NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
            ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_EPILOGUE_AUX_AMAX_POINTER,
            &pre_act_out->amax.dptr, sizeof(void*)));
      }
    }
  }

  if (comm_sm_count) {
    NVTE_CHECK_CUBLASMP(cublasMpMatmulDescriptorSetAttribute(
        ctx->matmul_desc.get(), CUBLASMP_MATMUL_DESCRIPTOR_ATTRIBUTE_COMMUNICATION_SM_COUNT,
        &comm_sm_count, sizeof comm_sm_count));
  }

  NVTE_CHECK_CUBLASMP(cublasMpSetStream(ctx->cublas_mp.get(), main_stream));

  size_t wrksp_size_device{};
  size_t wrksp_size_host{};

  float alpha = 1.0;
  float beta = accumulate ? 1.0 : 0.0;
  std::tuple args{ctx->cublas_mp.get(),
                  ctx->matmul_desc.get(),
                  m,
                  n,
                  k,
                  &alpha,
                  a_used.data.dptr,
                  1,
                  1,
                  ctx->a_desc.get(),
                  b_used.data.dptr,
                  1,
                  1,
                  ctx->b_desc.get(),
                  &beta,
                  accumulate ? d->data.dptr : nullptr,
                  1,
                  1,
                  accumulate ? ctx->d_desc.get() : nullptr,
                  d->data.dptr,
                  1,
                  1,
                  ctx->d_desc.get()};
  NVTE_CHECK_CUBLASMP(
      std::apply(cublasMpMatmul_bufferSize,
                 std::tuple_cat(args, std::tuple{&wrksp_size_device, &wrksp_size_host})));

  std::vector<uint8_t> workspace_host(wrksp_size_host);
  if (ctx->workspace_size < wrksp_size_device) {
    if (ctx->workspace) {
      NVTE_CHECK_CUBLASMP(cublasMpBufferDeregister(ctx->grid_row_major.get(), ctx->workspace));
      NVTE_CHECK_CUBLASMP(cublasMpFree(ctx->grid_col_major.get(), ctx->workspace));
    }
    NVTE_CHECK_CUBLASMP(
        cublasMpMalloc(ctx->grid_col_major.get(), &ctx->workspace, wrksp_size_device));
    NVTE_CHECK_CUBLASMP(
        cublasMpBufferRegister(ctx->grid_row_major.get(), ctx->workspace, wrksp_size_device));
    ctx->workspace_size = wrksp_size_device;
  }

  NVTE_CHECK_CUBLASMP(
      std::apply(cublasMpMatmul,
                 std::tuple_cat(args, std::tuple{ctx->workspace, ctx->workspace_size,
                                                 workspace_host.data(), workspace_host.size()})));
}
#endif

}  // namespace

NVTECommGemmCtx* nvte_comm_gemm_ctx_create(ncclComm_t comm, int nranks, int rank) {
  NVTE_API_CALL(nvte_comm_gemm_ctx_create);
  auto stream = CudaStreamCreate();
  auto event = CudaEventCreate(cudaEventDisableTiming);
#if NVTE_ENABLE_CUBLASMP
  auto cublas_mp = CublasMpCreate(stream.get());

  auto col_major = CublasMpGridCreate(nranks, 1, CUBLASMP_GRID_LAYOUT_COL_MAJOR, comm);
  auto row_major = CublasMpGridCreate(1, nranks, CUBLASMP_GRID_LAYOUT_ROW_MAJOR, comm);

  // Pre-creating matrix descriptors here, will be initialized with the actual params later.
  auto a_desc = CublasMpMatrixDescCreate(1, 1, 1, 1, 0, 0, 1, CUDA_R_16F, row_major.get());
  auto b_desc = CublasMpMatrixDescCreate(1, 1, 1, 1, 0, 0, 1, CUDA_R_16F, row_major.get());
  auto d_desc = CublasMpMatrixDescCreate(1, 1, 1, 1, 0, 0, 1, CUDA_R_16F, row_major.get());

  auto matmul_desc = CublasMpMatmulDescCreate(CUBLAS_COMPUTE_32F);
#endif

#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
  auto flux_pg = create_flux_process_group(rank, nranks);
  NVTEFluxCommGemmCtx* flux_ctx = nvte_flux_comm_gemm_ctx_create(flux_pg, /*nnodes=*/1);
  NVTE_COMM_GEMM_FLUX_LOG("nvte_comm_gemm_ctx_create: flux_ctx=%p rank=%d nranks=%d",
                          static_cast<void*>(flux_ctx), rank, nranks);
#endif

  return new NVTECommGemmCtx{
      .nranks = nranks,
      .rank = rank,
      .comm = comm,
#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
      .flux_pg = std::move(flux_pg),
      .flux_ctx = flux_ctx,
#endif
      .stream = std::move(stream),
      .event = std::move(event),
#if NVTE_ENABLE_CUBLASMP
      .cublas_mp = std::move(cublas_mp),
      .grid_col_major = std::move(col_major),
      .grid_row_major = std::move(row_major),
      .a_desc = std::move(a_desc),
      .b_desc = std::move(b_desc),
      .d_desc = std::move(d_desc),
      .matmul_desc = std::move(matmul_desc),
      .workspace = nullptr,
      .workspace_size = 0,
#endif
  };
}

void nvte_comm_gemm_ctx_destroy(NVTECommGemmCtx* ctx) {
  NVTE_API_CALL(nvte_comm_gemm_ctx_destroy);
#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
  if (ctx->flux_ctx != nullptr) {
    nvte_flux_comm_gemm_ctx_destroy(ctx->flux_ctx);
    ctx->flux_ctx = nullptr;
  }
  // Drop this ctx's ref to the (shared) flux ProcessGroup.  Do NOT touch the
  // process-wide cache in flux_process_group_cache() — other ctxs (or future
  // ctx_creates) still expect it to be alive.  The PG is released at process
  // exit when the static cache + this ctx's ref both go away.
  ctx->flux_pg.reset();
#endif
#if NVTE_ENABLE_CUBLASMP
  if (ctx->workspace) {
    NVTE_CHECK_CUBLASMP(cublasMpBufferDeregister(ctx->grid_row_major.get(), ctx->workspace));
    NVTE_CHECK_CUBLASMP(cublasMpFree(ctx->grid_col_major.get(), ctx->workspace));
  }
#endif
  delete ctx;
}

void nvte_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo) {
  NVTE_API_CALL(nvte_all_gather_gemm);
#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
  if (ctx->flux_ctx != nullptr) {
    NVTE_COMM_GEMM_FLUX_LOG(
        "nvte_all_gather_gemm: Flux path m=%lld n=%lld k=%lld transa=%d transb=%d grad=%d "
        "accumulate=%d comm_sm=%d",
        static_cast<long long>(m), static_cast<long long>(n), static_cast<long long>(k),
        static_cast<int>(transa), static_cast<int>(transb), static_cast<int>(grad),
        static_cast<int>(accumulate), comm_sm_count);
    const Tensor* at = convertNVTETensorCheck(a);
    const Tensor* bt = convertNVTETensorCheck(b);
    const Tensor* dt = convertNVTETensorCheck(d);
    const float* input_scale = at->scale_inv.dptr ? static_cast<const float*>(at->scale_inv.dptr) : nullptr;
    const float* weight_scale = bt->scale_inv.dptr ? static_cast<const float*>(bt->scale_inv.dptr) : nullptr;
    const float* output_scale = dt->scale.dptr ? static_cast<const float*>(dt->scale.dptr) : nullptr;
    const bool fp8_in = is_fp8_dtype(at->data.dtype) && is_fp8_dtype(bt->data.dtype);
    const int quant_mode = fp8_in ? 1 /*PerTensor*/ : 0;
    nvte_flux_all_gather_gemm(ctx->flux_ctx, m, n, k, a, b, d, bias, pre_act_out, transa, transb,
                              grad, accumulate, comm_sm_count, main_stream, input_scale,
                              weight_scale, output_scale, quant_mode);
    return;
  }
#endif
#if NVTE_ENABLE_CUBLASMP
  cublasmp_gemm(AgGemmInitMatrices, ctx, algo, m, n, k, convertNVTETensorCheck(a),
                convertNVTETensorCheck(b), convertNVTETensorCheck(d), convertNVTETensorCheck(bias),
                convertNVTETensorCheck(pre_act_out), transa, transb, grad, accumulate,
                comm_sm_count, main_stream);
#else
  NVTE_ERROR("nvte_all_gather_gemm fallback requires NVTE_WITH_CUBLASMP.");
#endif
}

void nvte_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  NVTE_API_CALL(nvte_gemm_reduce_scatter);
#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
  if (ctx->flux_ctx != nullptr) {
    NVTE_COMM_GEMM_FLUX_LOG(
        "nvte_gemm_reduce_scatter: Flux path m=%lld n=%lld k=%lld transa=%d transb=%d grad=%d "
        "accumulate=%d comm_sm=%d",
        static_cast<long long>(m), static_cast<long long>(n), static_cast<long long>(k),
        static_cast<int>(transa), static_cast<int>(transb), static_cast<int>(grad),
        static_cast<int>(accumulate), comm_sm_count);
    const Tensor* at = convertNVTETensorCheck(a);
    const Tensor* bt = convertNVTETensorCheck(b);
    const Tensor* dt = convertNVTETensorCheck(d);
    const float* input_scale = at->scale_inv.dptr ? static_cast<const float*>(at->scale_inv.dptr) : nullptr;
    const float* weight_scale = bt->scale_inv.dptr ? static_cast<const float*>(bt->scale_inv.dptr) : nullptr;
    const float* output_scale = dt->scale.dptr ? static_cast<const float*>(dt->scale.dptr) : nullptr;
    const bool fp8_in = is_fp8_dtype(at->data.dtype) && is_fp8_dtype(bt->data.dtype);
    const int quant_mode = fp8_in ? 1 /*PerTensor*/ : 0;
    nvte_flux_gemm_reduce_scatter(ctx->flux_ctx, m, n, k, a, b, d, bias, pre_act_out, transa,
                                  transb, grad, accumulate, comm_sm_count, main_stream,
                                  input_scale, weight_scale, output_scale, quant_mode);
    return;
  }
#endif
#if NVTE_ENABLE_CUBLASMP
  cublasmp_gemm(GemmRsInitMatrices, ctx, algo, m, n, k, convertNVTETensorCheck(a),
                convertNVTETensorCheck(b), convertNVTETensorCheck(d), convertNVTETensorCheck(bias),
                convertNVTETensorCheck(pre_act_out), transa, transb, grad, accumulate,
                comm_sm_count, main_stream);
#else
  NVTE_ERROR("nvte_gemm_reduce_scatter fallback requires NVTE_WITH_CUBLASMP.");
#endif
}

void nvte_gemm_all_reduce(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo) {
  NVTE_API_CALL(nvte_gemm_all_reduce);
#if defined(USE_ROCM) && defined(NVTE_WITH_FLUX)
  if (ctx->flux_ctx != nullptr) {
    NVTE_WARN("Flux backend does not implement GEMM+AllReduce; falling back to cuBLASMp path.");
  }
#endif
#if NVTE_ENABLE_CUBLASMP
  cublasmp_gemm(GemmArInitMatrices, ctx, algo, m, n, k, convertNVTETensorCheck(a),
                convertNVTETensorCheck(b), convertNVTETensorCheck(d), convertNVTETensorCheck(bias),
                convertNVTETensorCheck(pre_act_out), transa, transb, grad, accumulate,
                comm_sm_count, main_stream);
#else
  NVTE_ERROR("nvte_gemm_all_reduce requires NVTE_WITH_CUBLASMP.");
#endif
}

int64_t nvte_comm_gemm_numroc(NVTECommGemmCtx* ctx, int64_t global_size) {
  NVTE_API_CALL(nvte_comm_gemm_numroc);
#if NVTE_ENABLE_CUBLASMP
  return cublasMpNumroc(global_size, block_size(ctx, global_size), ctx->rank, 0, ctx->nranks);
#else
  return block_size(ctx, global_size);
#endif
}

#else  // NVTE_WITH_CUBLASMP

struct NVTECommGemmCtx {};

NVTECommGemmCtx* nvte_comm_gemm_ctx_create(ncclComm_t comm, int nranks, int rank) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

void nvte_comm_gemm_ctx_destroy(NVTECommGemmCtx* ctx) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

void nvte_all_gather_gemm(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

void nvte_gemm_reduce_scatter(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k,
                              const NVTETensor a, const NVTETensor b, const NVTETensor d,
                              const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                              bool transb, bool grad, bool accumulate, int comm_sm_count,
                              cudaStream_t main_stream, NVTECommGemmAlgoType algo) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

void nvte_gemm_all_reduce(NVTECommGemmCtx* ctx, int64_t m, int64_t n, int64_t k, const NVTETensor a,
                          const NVTETensor b, const NVTETensor d, const NVTETensor bias,
                          const NVTETensor pre_act_out, bool transa, bool transb, bool grad,
                          bool accumulate, int comm_sm_count, cudaStream_t main_stream,
                          NVTECommGemmAlgoType algo) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

int64_t nvte_comm_gemm_numroc(NVTECommGemmCtx* ctx, int64_t global_size) {
  NVTE_ERROR("Transformer Engine has not been built with cuBLASMp support.");
}

#endif  // NVTE_WITH_CUBLASMP

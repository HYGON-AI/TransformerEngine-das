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

#ifdef USE_ROCM
#include <hip/hip_runtime_api.h>
#ifndef cudaStream_t
using cudaStream_t = hipStream_t;
#endif
#ifndef cudaSetDevice
#define cudaSetDevice hipSetDevice
#endif
#ifndef cudaMemcpy
#define cudaMemcpy hipMemcpy
#endif
#ifndef cudaMemcpyDefault
#define cudaMemcpyDefault hipMemcpyDefault
#endif
#ifndef cudaStreamCreate
#define cudaStreamCreate hipStreamCreate
#endif
#ifndef cudaStreamSynchronize
#define cudaStreamSynchronize hipStreamSynchronize
#endif
#ifndef cudaStreamDestroy
#define cudaStreamDestroy hipStreamDestroy
#endif
#ifndef cudaDeviceSynchronize
#define cudaDeviceSynchronize hipDeviceSynchronize
#endif
#else
#include <cuda.h>
#endif
#include <gtest/gtest.h>
#include <mpi.h>
#ifdef USE_ROCM
#include <rccl/rccl.h>
#include <transformer_engine/comm_gemm_hip.h>
#include <transformer_engine/gemm_hip.h>
#include <transformer_engine/transformer_engine_hip.h>
#else
#include <nccl.h>
#include <transformer_engine/comm_gemm.h>
#include <transformer_engine/comm_gemm_overlap.h>
#include <transformer_engine/gemm.h>
#include <transformer_engine/transformer_engine.h>
#include <cublasmp.h>
#endif

#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef USE_ROCM
#include "../cpp/test_common_hip.h"
#include "common_hip.h"
#else
#include "../cpp/test_common.h"
#include "common.h"
#endif

using transformer_engine::DType;
using transformer_engine::TypeInfo;

#define CHECK_MPI(expr)                                              \
  do {                                                               \
    int err = (expr);                                                \
    if (err != MPI_SUCCESS) {                                        \
      char err_str[MPI_MAX_ERROR_STRING + 1]{};                      \
      int _len{};                                                    \
      MPI_Error_string(err, err_str, &_len);                         \
      EXPECT_TRUE(false) << "MPI error: " << err << ": " << err_str; \
    }                                                                \
  } while (false)

#define CHECK_NCCL(expr)                                                              \
  do {                                                                                \
    ncclResult_t err = (expr);                                                        \
    if (err != ncclSuccess) {                                                         \
      EXPECT_TRUE(false) << "NCCL error: " << err << ": " << ncclGetErrorString(err); \
    }                                                                                 \
  } while (false)

#ifndef USE_ROCM
#define CHECK_CU(expr)                                          \
  do {                                                          \
    CUresult err = (expr);                                      \
    if (err != CUDA_SUCCESS) {                                  \
      const char* str{};                                        \
      CUresult e_str = cuGetErrorString(err, &str);             \
      if (e_str != CUDA_SUCCESS) str = "(unknown)";             \
      EXPECT_TRUE(false) << "CU error: " << err << ": " << str; \
    }                                                           \
  } while (false)
#endif

class CublasMpEnvironment final : public ::testing::Environment {
 public:
  void SetUp() override {
    if (!nvte_built_with_cublasmp()) {
      GTEST_SKIP() << "test_comm_gemm requires TE/Common to be built with "
                      "NVTE_WITH_CUBLASMP=1.";
    }
  }
};

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  CHECK_MPI(MPI_Init(&argc, &argv));
  ::testing::AddGlobalTestEnvironment(new CublasMpEnvironment);
  auto ret = RUN_ALL_TESTS();
  CHECK_MPI(MPI_Finalize());
  return ret;
}

int GetDeviceComputeCapability(int device_id) {
#ifdef USE_ROCM
  int major{};
  int minor{};
  hipError_t err_major =
      hipDeviceGetAttribute(&major, hipDeviceAttributeComputeCapabilityMajor, device_id);
  hipError_t err_minor =
      hipDeviceGetAttribute(&minor, hipDeviceAttributeComputeCapabilityMinor, device_id);
  if (err_major != hipSuccess || err_minor != hipSuccess) {
    return 0;
  }
  return major * 10 + minor;
#else
  int major{};
  int minor{};
  CHECK_CU(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_id));
  CHECK_CU(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_id));
  return major * 10 + minor;
#endif
}

template <typename T>
bool IsDTypeSupported(int /* device_id */) {
  return true;
}

template <>
bool IsDTypeSupported<test::fp8e5m2>(int device_id) {
  return GetDeviceComputeCapability(device_id) >= 89;
}

template <>
bool IsDTypeSupported<test::fp8e4m3>(int device_id) {
  return GetDeviceComputeCapability(device_id) >= 89;
}

template <typename... Ts>
bool AllDTypesSupported(int device_id) {
  return (IsDTypeSupported<Ts>(device_id) && ...);
}

template <typename T>
std::vector<T> CopyMatrix(const std::vector<T>& data, size_t mstart, size_t nstart, size_t msize,
                          size_t nsize, size_t ld) {
  std::vector<T> ret(msize * nsize);
  size_t dst = 0;
  for (size_t j = nstart; j < nstart + nsize; ++j) {
    for (size_t i = mstart; i < mstart + msize; ++i) {
      ret[dst++] = data[j * ld + i];
    }
  }
  return ret;
}

template <typename T>
std::vector<float> CastToFloat(const std::vector<T>& in) {
  std::vector<float> out(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    out[i] = static_cast<float>(in[i]);
  }
  return out;
}

template <typename T>
ncclDataType_t NcclDataType();

template <>
ncclDataType_t NcclDataType<test::fp16>() {
  return ncclFloat16;
}

template <>
ncclDataType_t NcclDataType<test::bf16>() {
  return ncclBfloat16;
}

template <>
ncclDataType_t NcclDataType<test::fp32>() {
  return ncclFloat;
}

template <>
ncclDataType_t NcclDataType<test::fp8e4m3>() {
  return ncclFloat8e4m3;
}

template <>
ncclDataType_t NcclDataType<test::fp8e5m2>() {
  return ncclFloat8e5m2;
}



template <typename T>
std::vector<T> AllGatherColsSharded(const std::vector<T>& local, int64_t rows, int64_t local_cols,
                                    int64_t global_cols) {
  std::vector<int64_t> cols_per_rank{};
  int nranks{};
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
  cols_per_rank.resize(nranks);
  CHECK_MPI(MPI_Allgather(&local_cols, 1, MPI_INT64_T, cols_per_rank.data(), 1, MPI_INT64_T,
                          MPI_COMM_WORLD));

  std::vector<int> counts(nranks);
  std::vector<int> displs(nranks, 0);
  for (int r = 0; r < nranks; ++r) {
    counts[r] = static_cast<int>(cols_per_rank[r] * rows * sizeof(T));
    if (r > 0) displs[r] = displs[r - 1] + counts[r - 1];
  }

  std::vector<T> gathered(rows * global_cols);
  CHECK_MPI(MPI_Allgatherv(local.data(), static_cast<int>(local.size() * sizeof(T)), MPI_BYTE,
                           gathered.data(), counts.data(), displs.data(), MPI_BYTE,
                           MPI_COMM_WORLD));
  return gathered;
}

template <typename T>
std::vector<T> AllGatherRowsSharded(const std::vector<T>& local, int64_t local_rows, int64_t cols,
                                    int64_t global_rows) {
  std::vector<int64_t> rows_per_rank{};
  int nranks{};
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
  rows_per_rank.resize(nranks);
  CHECK_MPI(MPI_Allgather(&local_rows, 1, MPI_INT64_T, rows_per_rank.data(), 1, MPI_INT64_T,
                          MPI_COMM_WORLD));

  std::vector<int> counts(nranks);
  std::vector<int> displs(nranks, 0);
  for (int r = 0; r < nranks; ++r) {
    counts[r] = static_cast<int>(rows_per_rank[r] * sizeof(T));
    if (r > 0) displs[r] = displs[r - 1] + counts[r - 1];
  }

  std::vector<T> gathered(global_rows * cols);
  for (int64_t col = 0; col < cols; ++col) {
    const auto* send = reinterpret_cast<const uint8_t*>(local.data() + col * local_rows);
    auto* recv = reinterpret_cast<uint8_t*>(gathered.data() + col * global_rows);
    CHECK_MPI(MPI_Allgatherv(send, static_cast<int>(local_rows * sizeof(T)), MPI_BYTE, recv,
                             counts.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD));
  }
  return gathered;
}

template <typename T>
test::Tensor Make(size_t m, size_t n, float scale) {
  test::Tensor ret("", std::vector{n, m}, TypeInfo<T>::dtype);
  if (test::isFp8Type(TypeInfo<T>::dtype)) {
    ret.set_scale(scale);
    ret.set_scale_inv(1.0 / scale);
  }
  return ret;
}

template <typename T>
test::Tensor MakeFromData(const std::vector<T>& data, size_t mstart, size_t nstart, size_t msize,
                          size_t nsize, size_t ld, float scale) {
  test::Tensor ret("", std::vector{nsize, msize}, TypeInfo<T>::dtype);
  if (test::isFp8Type(TypeInfo<T>::dtype)) {
    ret.set_scale(scale);
    ret.set_scale_inv(1.0 / scale);
  }
  auto local = CopyMatrix(data, mstart, nstart, msize, nsize, ld);
  NVTE_CHECK_CUDA(cudaMemcpy(ret.rowwise_dptr(), local.data(), local.size() * sizeof local[0],
                             cudaMemcpyDefault));
  return ret;
}

template <typename T>
float GetScale(float amax) {
  if constexpr (sizeof(T) > 1) return 1.0;
  return static_cast<float>(static_cast<T>(std::numeric_limits<float>::max())) / amax;
}

#ifdef USE_ROCM
/** Flux AG/RS FP8 asm kernels are built for gfx938 only (flux ag_gemm/gemm_rs). */
inline bool FluxFp8KernelsAvailable() {
  hipDeviceProp_t props{};
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return false;
  if (hipGetDeviceProperties(&props, dev) != hipSuccess) return false;
  std::string arch(props.gcnArchName);
  const auto colon = arch.find(':');
  if (colon != std::string::npos) arch.resize(colon);
  return arch == "gfx938";
}

/** Upload row-major host matrix as NVTE shape [rows, cols] (matches Flux checks on shape[0],
 *  shape[1] in transformer_engine/common/comm_gemm/flux_comm_gemm.cpp). */
template <typename T>
test::Tensor MakeRowMajorMatrix(std::vector<T> host_row_major, size_t rows, size_t cols,
                                float scale) {
  NVTE_CHECK(host_row_major.size() == rows * cols);
  test::Tensor ret("", std::vector<size_t>{rows, cols}, TypeInfo<T>::dtype);
  ret.set_scale(scale);
  ret.set_scale_inv(1.0 / scale);
  NVTE_CHECK_CUDA(cudaMemcpy(ret.rowwise_dptr(), host_row_major.data(),
                             host_row_major.size() * sizeof(T), cudaMemcpyDefault));
  return ret;
}

template <typename T>
test::Tensor MakeZerosMatrix(size_t rows, size_t cols, float scale) {
  std::vector<T> host(rows * cols, static_cast<T>(0));
  return MakeRowMajorMatrix(std::move(host), rows, cols, scale);
}

/** Slice A for AG-GEMM: each rank gets rows [rank*m_rank, (rank+1)*m_rank), all k columns.
 *  adata is the column-major [M, K] buffer (same memory layout as row-major [K, M]). */
template <typename T>
std::vector<T> FluxAgSliceA(const std::vector<T>& adata, int rank, size_t m, size_t k,
                          size_t m_rank) {
  std::vector<T> buf(m_rank * k);
  for (size_t lr = 0; lr < m_rank; lr++) {
    const size_t gr = static_cast<size_t>(rank) * m_rank + lr;
    for (size_t cc = 0; cc < k; cc++) {
      buf[lr * k + cc] = adata[cc * m + gr];
    }
  }
  return buf;
}

/** A block [k, m_rank] row-major for AG TN swap (transpose_weight=true, AG_NN, FP16/BF16).
 *  adata is the TN k×m column-major buffer (A(p,i)=adata[i*k+p]). */
template <typename T>
std::vector<T> FluxAgSliceAKM(const std::vector<T>& adata, int rank, size_t m, size_t k,
                              size_t m_rank) {
  std::vector<T> buf(k * m_rank);
  for (size_t lr = 0; lr < m_rank; lr++) {
    const size_t gr = static_cast<size_t>(rank) * m_rank + lr;
    for (size_t p = 0; p < k; p++) {
      buf[p * m_rank + lr] = adata[gr * k + p];
    }
  }
  return buf;
}

/** A block [m_rank, k] row-major for AG TN swap (transpose_weight=false, AG_TN, FP8).
 *  Flux FP8 forbids transpose_weight=true (ag_gemm.cpp); same C^T=B^T*A via TN-layout weight. */
template <typename T>
std::vector<T> FluxAgSliceATnAsNK(const std::vector<T>& adata, int rank, size_t m, size_t k,
                                  size_t m_rank) {
  std::vector<T> buf(m_rank * k);
  for (size_t lr = 0; lr < m_rank; lr++) {
    const size_t gr = static_cast<size_t>(rank) * m_rank + lr;
    for (size_t p = 0; p < k; p++) {
      buf[lr * k + p] = adata[gr * k + p];
    }
  }
  return buf;
}

/** Slice A for GemmRS NN: each rank gets columns [rank*k_rank, (rank+1)*k_rank), all m rows.
 *  adata is the column-major [M, K] buffer (same memory layout as row-major [K, M]). */
template <typename T>
std::vector<T> FluxRsSliceA(const std::vector<T>& adata, int rank, size_t m, size_t k_rank) {
  std::vector<T> buf(m * k_rank);
  for (size_t gr = 0; gr < m; gr++) {
    for (size_t lc = 0; lc < k_rank; lc++) {
      const size_t gc = static_cast<size_t>(rank) * k_rank + lc;
      buf[gr * k_rank + lc] = adata[gc * m + gr];
    }
  }
  return buf;
}

/** RS TN: input is A^T (m×k), k-sharded → (m, k_rank). adata is TN k×m (A(p,i)=adata[i*k+p]). */
template <typename T>
std::vector<T> FluxRsSliceATn(const std::vector<T>& adata, int rank, size_t m, size_t k,
                              size_t k_rank) {
  std::vector<T> buf(m * k_rank);
  for (size_t gr = 0; gr < m; gr++) {
    for (size_t lc = 0; lc < k_rank; lc++) {
      const size_t gc = static_cast<size_t>(rank) * k_rank + lc;
      buf[gr * k_rank + lc] = adata[gr * k + gc];
    }
  }
  return buf;
}

template <typename T>
std::vector<T> FluxAgSliceBNN(const std::vector<T>& bdata, int rank, size_t k, size_t n_rank) {
  std::vector<T> buf(n_rank * k);
  for (size_t lc = 0; lc < n_rank; lc++) {
    const size_t gj = static_cast<size_t>(rank) * n_rank + lc;
    for (size_t gi = 0; gi < k; gi++) {
      buf[lc * k + gi] = bdata[gj * k + gi];
    }
  }
  return buf;
}

template <typename T>
std::vector<T> FluxAgSliceBNT(const std::vector<T>& bdata, int rank, size_t k, size_t n,
                              size_t n_rank) {
  std::vector<T> buf(k * n_rank);
  for (size_t lc = 0; lc < n_rank; lc++) {
    const size_t gj = static_cast<size_t>(rank) * n_rank + lc;
    for (size_t tk = 0; tk < k; tk++) {
      buf[tk * n_rank + lc] = bdata[tk * n + gj];
    }
  }
  return buf;
}

template <typename T>
std::vector<T> FluxRsSliceBNN(const std::vector<T>& bdata, int rank, size_t k_rank, size_t k,
                              size_t n) {
  std::vector<T> buf(n * k_rank);
  for (size_t j = 0; j < n; j++) {
    for (size_t lc = 0; lc < k_rank; lc++) {
      const size_t gi = static_cast<size_t>(rank) * k_rank + lc;
      buf[j * k_rank + lc] = bdata[j * k + gi];
    }
  }
  return buf;
}

template <typename T>
std::vector<T> FluxRsSliceBNT(const std::vector<T>& bdata, int rank, size_t k_rank,
                              size_t /*k*/, size_t n) {
  std::vector<T> buf(k_rank * n);
  for (size_t lc = 0; lc < k_rank; lc++) {
    const size_t jc = static_cast<size_t>(rank) * k_rank + lc;
    for (size_t i = 0; i < n; i++) {
      buf[lc * n + i] = bdata[jc * n + i];
    }
  }
  return buf;
}

/** Slice a local block from the column-major global D buffer and return it laid out as
 *  row-major (rows, cols), matching the Flux output buffer layout.
 *
 *  Background: nvte_cublas_gemm writes the global D tensor in column-major order
 *  (gd is Make<DType>(m, n) → NVTE shape {n, m}, raw memory = n_idx * m + m_idx). Flux,
 *  however, writes the per-rank D as row-major (rows, cols) — see Flux AG/RS shape
 *  NVTE_CHECKs in transformer_engine/common/comm_gemm/flux_comm_gemm.cpp (~237–242,
 *  ~314–321). Comparing element-wise without re-laying out the golden would compare
 *  different matrix entries; this helper produces an out_golden whose linear order is
 *  identical to Flux's out, so EXPECT_NEAR makes sense element-by-element. */
template <typename T>
std::vector<T> FluxCopyDLocalRowMajor(const std::vector<T>& gd_col_major, size_t m_start,
                                      size_t n_start, size_t rows, size_t cols, size_t m_global) {
  NVTE_CHECK(gd_col_major.size() >= (n_start + cols) * m_global);
  std::vector<T> ret(rows * cols);
  for (size_t r = 0; r < rows; ++r) {
    for (size_t c = 0; c < cols; ++c) {
      ret[r * cols + c] = gd_col_major[(n_start + c) * m_global + (m_start + r)];
    }
  }
  return ret;
}

/** AG TN remap: Flux D[j,lr]=C^T[j,i] to golden C[i,j], i=rank*m_rank+lr. */
template <typename T>
std::vector<T> FluxAgTnRemapFluxToGolden(const std::vector<T>& flux_out, size_t m, size_t n,
                                       size_t n_rank, size_t m_rank, size_t rank) {
  std::vector<T> ret(m * n_rank);
  for (size_t lr = 0; lr < m_rank; ++lr) {
    const size_t i = rank * m_rank + lr;
    for (size_t lc = 0; lc < n_rank; ++lc) {
      const size_t j = rank * n_rank + lc;
      ret[i * n_rank + lc] = flux_out[j * m_rank + lr];
    }
  }
  return ret;
}

#endif

struct Params {
  DType a_type;
  DType b_type;
  DType d_type;
  bool transa;
  bool transb;
  size_t m;
  size_t n;
  size_t k;
  float tol;
};

class CommGemmFixure : public ::testing::TestWithParam<Params> {
 protected:
  enum class OverlapType {
    kAllGather,
    kReduceScatter,
    kAllReduce,
  };

  CommGemmFixure() {
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks_));
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank_));
    NVTE_CHECK_CUDA(cudaSetDevice(rank_));
    ncclUniqueId id{};
    if (rank_ == 0) CHECK_NCCL(ncclGetUniqueId(&id));
    CHECK_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    CHECK_NCCL(ncclCommInitRank(&comm_, nranks_, id, rank_));
    ctx_ = nvte_comm_gemm_ctx_create(comm_, nranks_, rank_);
  }
  ~CommGemmFixure() {
    nvte_comm_gemm_ctx_destroy(ctx_);
    ncclCommDestroy(comm_);
  }

  struct PatternDims {
    int64_t a_rows_start;
    int64_t a_rows_num;
    int64_t a_cols_start;
    int64_t a_cols_num;
    int64_t b_rows_start;
    int64_t b_rows_num;
    int64_t b_cols_start;
    int64_t b_cols_num;
    int64_t d_rows_start;
    int64_t d_rows_num;
    int64_t d_cols_start;
    int64_t d_cols_num;
  };

  virtual PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) = 0;

  virtual OverlapType overlap_type() const = 0;

  virtual void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                        const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                        bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                        cudaStream_t stream) = 0;

#ifdef USE_ROCM
  /** ROCm comm_gemm dispatches Flux when flux_ctx is set (comm_gemm.cpp); tensor layouts must
   *  match flux_comm_gemm.cpp shape NVTE_CHECKs. CUDA keeps cuBLASMp partitioning (DistributeTensors). */
  virtual bool use_rocm_flux_gemm_layout() const { return false; }
  /** Flux GemmRS additionally constrains k and m vs world_size (flux_comm_gemm.cpp ~303–321).
   *  With transpose_weight=false, Flux dispatches RS_TN_*; FP16/BF16 need global n%256==0 and
   *  k%64==0; FP8 RS_TN_* needs k%128==0. BF16 also appends _SmallN to the problem key when n<=1024,
   *  but only RS_TN_*_BF16_N256_K64 (no _SmallN) exists in Flux — use n>1024 (e.g. 1280) for GemmRs. */
  virtual bool flux_rs_partition_limits() const { return false; }
#endif

  template <typename AType, typename BType, typename DType, typename BiasType>
  void Run(bool transa, bool transb, size_t m, size_t n, size_t k, float tol) {
    if (!AllDTypesSupported<AType, BType, DType, BiasType>(rank_))
      GTEST_SKIP() << "FP8 is not supported on device " << rank_;

    cudaStream_t stream{};
    NVTE_CHECK_CUDA(cudaStreamCreate(&stream));

    constexpr float MAX_IN = 1.0;
    std::mt19937 rng(12);
    std::uniform_real_distribution<float> dist(0.0, MAX_IN);

    float a_scale = GetScale<AType>(MAX_IN);
    float b_scale = GetScale<BType>(MAX_IN);
    float d_scale = GetScale<DType>(MAX_IN * MAX_IN * k);
    float bias_scale = GetScale<BiasType>(MAX_IN);

    std::vector<AType> adata(m * k);
    std::generate(adata.begin(), adata.end(),
                  [&rng, &dist, a_scale] { return static_cast<AType>(dist(rng) * a_scale); });
    std::vector<BType> bdata(k * n);
    std::generate(bdata.begin(), bdata.end(),
                  [&rng, &dist, b_scale] { return static_cast<BType>(dist(rng) * b_scale); });
    std::vector<BiasType> biasdata(m);
    std::generate(biasdata.begin(), biasdata.end(), [&rng, &dist, bias_scale] {
      return static_cast<BiasType>(dist(rng) * bias_scale);
    });

    auto ga = transa ? MakeFromData<AType>(adata, 0, 0, k, m, k, a_scale)
                     : MakeFromData<AType>(adata, 0, 0, m, k, m, a_scale);
    auto gb = transb ? MakeFromData<BType>(bdata, 0, 0, n, k, n, b_scale)
                     : MakeFromData<BType>(bdata, 0, 0, k, n, k, b_scale);
    auto gd = Make<DType>(m, n, d_scale);
    auto gbias = MakeFromData<BiasType>(biasdata, 0, 0, m, n, m, bias_scale);

#ifdef USE_ROCM
    if (use_rocm_flux_gemm_layout()) {
      // transa: handled in test by physical layout; flux_comm_gemm.cpp requires transa=false.
      const auto ws = static_cast<size_t>(nranks_);
      const int64_t rank64 = rank_;
      bool grad = false;
      bool accumulate = false;

      if (flux_rs_partition_limits()) {
        if (m % ws != 0 || k % ws != 0) {
          GTEST_SKIP() << "Flux GemmRS requires m,k divisible by world_size — "
                          "flux_comm_gemm.cpp (~303–304, ~318–319).";
        }

        // RS TN (transa=true, transb=false): C=A^T*B. input=A^T (m,k_rank), weight=B (n,k_rank),
        // transpose_weight=false (RS_TN_*). Flux FP8/S8 only supports TN, not NN (gemm_rs.cpp).
        const bool rs_tn_fp8 =
            transa && !transb &&
            (std::is_same_v<AType, test::fp8e4m3> || std::is_same_v<AType, test::fp8e5m2> ||
             std::is_same_v<BType, test::fp8e4m3> || std::is_same_v<BType, test::fp8e5m2>);
        const bool rs_tn_direct = transa && !transb;

        if (rs_tn_fp8) {
          if (!FluxFp8KernelsAvailable()) {
            GTEST_SKIP() << "Flux RS FP8 TN requires gfx938.";
          }
          if (!std::is_same_v<AType, BType>) {
            GTEST_SKIP() << "Flux RS FP8 requires input and weight to use the same FP8 dtype.";
          }
        }
        if (transa && transb) {
          GTEST_SKIP() << "Flux GemmRS TT (transa=true, transb=true) not implemented.";
        }

        const size_t m_rank = m / ws;
        const size_t k_rank = k / ws;

        test::Tensor a;
        test::Tensor b;
        const bool flux_transb = rs_tn_direct ? false : transb;
        if (rs_tn_direct) {
          a = MakeRowMajorMatrix(FluxRsSliceATn(adata, rank_, m, k, k_rank), m, k_rank, a_scale);
          b = MakeRowMajorMatrix(FluxRsSliceBNN(bdata, rank_, k_rank, k, n), n, k_rank, b_scale);
        } else {
          a = MakeRowMajorMatrix(FluxRsSliceA(adata, rank_, m, k_rank), m, k_rank, a_scale);
          if (transb) {
            b = MakeRowMajorMatrix(FluxRsSliceBNT(bdata, rank_, k_rank, k, n), k_rank, n, b_scale);
          } else {
            b = MakeRowMajorMatrix(FluxRsSliceBNN(bdata, rank_, k_rank, k, n), n, k_rank, b_scale);
          }
        }
        auto d = MakeZerosMatrix<DType>(m_rank, n, d_scale);

        CommGemm(static_cast<int64_t>(m), static_cast<int64_t>(n), static_cast<int64_t>(k),
                 a.data(), b.data(), d.data(), nullptr, nullptr, false, flux_transb, grad,
                 accumulate, 0 /*comm_sm_count*/, stream);

        auto workspace = Make<uint8_t>(1, 32 << 20, 1.0);
        nvte_cublas_gemm(ga.data(), gb.data(), gd.data(), nullptr, nullptr, transa, transb, grad,
                         workspace.data(), accumulate, false /* use_split_accumulator */,
                         0 /* math_sm_count */, stream);
        NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
        NVTE_CHECK_CUDA(cudaStreamDestroy(stream));

        std::vector<DType> out(m_rank * n);
        NVTE_CHECK_CUDA(cudaMemcpy(out.data(), d.rowwise_dptr(), out.size() * sizeof(out[0]),
                                   cudaMemcpyDefault));
        std::vector<DType> out_golden_global(m * n);
        NVTE_CHECK_CUDA(cudaMemcpy(out_golden_global.data(), gd.rowwise_dptr(),
                                   out_golden_global.size() * sizeof(out_golden_global[0]),
                                   cudaMemcpyDefault));

        // Golden is column-major (m, n); slice this rank's m_rank rows and convert
        // to row-major to match Flux output layout.
        auto out_golden = FluxCopyDLocalRowMajor(
            out_golden_global, static_cast<size_t>(rank64) * m_rank, /*n_start=*/0, m_rank, n, m);
        NVTE_CHECK(out.size() == out_golden.size());
        for (size_t i = 0; i < out.size(); ++i) {
          EXPECT_NEAR(static_cast<float>(out[i]), static_cast<float>(out_golden[i]), tol * k);
        }
        // Ensure all GPU work completes before Flux objects are destroyed.
        NVTE_CHECK_CUDA(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);
        return;
      }

      if (m % ws != 0 || n % ws != 0) {
        GTEST_SKIP() << "Flux AG-GEMM requires m,n divisible by world_size — "
                        "flux_comm_gemm.cpp (~226–227).";
      }

      const size_t m_rank = m / ws;
      const size_t n_rank = n / ws;

      // TN (transa=true, transb=false): C=A^T*B=(B^T*A)^T. Flux has no transa — evaluate C^T=B^T*A
      // via CommGemm(n,m,k): input=B^T [n_rank,k]. Weight layout depends on dtype:
      //   FP16/BF16: weight [k,m_rank], transb=true  → AG_NN (transpose_weight=true)
      //   FP8:       weight [m_rank,k], transb=false → AG_TN (Flux bans transpose_weight on FP8)
      const bool ag_tn_fp8 =
          transa && !transb &&
          (std::is_same_v<AType, test::fp8e4m3> || std::is_same_v<AType, test::fp8e5m2> ||
           std::is_same_v<BType, test::fp8e4m3> || std::is_same_v<BType, test::fp8e5m2>);
      const bool ag_tn_non_fp8 =
          transa && !transb && !ag_tn_fp8;

      if (ag_tn_fp8 || ag_tn_non_fp8) {
        if (ag_tn_fp8) {
          if (!FluxFp8KernelsAvailable()) {
            GTEST_SKIP() << "Flux AG FP8 TN requires gfx938 (FP8 forbids transpose_weight; "
                            "uses AG_TN with weight [m_rank,k]).";
          }
          if (!std::is_same_v<AType, BType>) {
            GTEST_SKIP() << "Flux AG FP8 requires input and weight to use the same FP8 dtype.";
          }
        }
        auto flux_input =
            MakeRowMajorMatrix(FluxAgSliceBNN(bdata, rank_, k, n_rank), n_rank, k, b_scale);
        test::Tensor flux_weight;
        const bool flux_transb = ag_tn_non_fp8;
        if (ag_tn_fp8) {
          flux_weight = MakeRowMajorMatrix(FluxAgSliceATnAsNK(adata, rank_, m, k, m_rank), m_rank,
                                           k, a_scale);
        } else {
          flux_weight = MakeRowMajorMatrix(FluxAgSliceAKM(adata, rank_, m, k, m_rank), k, m_rank,
                                            a_scale);
        }
        auto d = MakeZerosMatrix<DType>(n, m_rank, d_scale);

        CommGemm(static_cast<int64_t>(n), static_cast<int64_t>(m), static_cast<int64_t>(k),
                 flux_input.data(), flux_weight.data(), d.data(), nullptr, nullptr, false,
                 flux_transb, grad, accumulate, 0 /*comm_sm_count*/, stream);

        auto workspace = Make<uint8_t>(1, 32 << 20, 1.0);
        nvte_cublas_gemm(ga.data(), gb.data(), gd.data(), nullptr, nullptr, transa, transb, grad,
                         workspace.data(), accumulate, false /* use_split_accumulator */,
                         0 /* math_sm_count */, stream);
        NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
        NVTE_CHECK_CUDA(cudaStreamDestroy(stream));

        std::vector<DType> flux_out(n * m_rank);
        NVTE_CHECK_CUDA(cudaMemcpy(flux_out.data(), d.rowwise_dptr(),
                                   flux_out.size() * sizeof(flux_out[0]), cudaMemcpyDefault));
        std::vector<DType> out_golden_global(m * n);
        NVTE_CHECK_CUDA(cudaMemcpy(out_golden_global.data(), gd.rowwise_dptr(),
                                   out_golden_global.size() * sizeof(out_golden_global[0]),
                                   cudaMemcpyDefault));

        auto out_golden = FluxCopyDLocalRowMajor(
            out_golden_global, /*m_start=*/0, static_cast<size_t>(rank64) * n_rank, m, n_rank, m);
        auto out = FluxAgTnRemapFluxToGolden(flux_out, m, n, n_rank, m_rank,
                                             static_cast<size_t>(rank64));
        NVTE_CHECK(out.size() == out_golden.size());
        for (size_t lr = 0; lr < m_rank; ++lr) {
          const size_t i = static_cast<size_t>(rank64) * m_rank + lr;
          for (size_t lc = 0; lc < n_rank; ++lc) {
            const size_t idx = i * n_rank + lc;
            EXPECT_NEAR(static_cast<float>(out[idx]), static_cast<float>(out_golden[idx]), tol * k);
          }
        }
        NVTE_CHECK_CUDA(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);
        return;
      }

      auto a = MakeRowMajorMatrix(FluxAgSliceA(adata, rank_, m, k, m_rank),
                                  m_rank, k, a_scale);
      // B: transb=false → BNN slice [n_rank, k]; transb=true → BNT slice [k, n_rank].
      test::Tensor b;
      if (transb) {
        b = MakeRowMajorMatrix(FluxAgSliceBNT(bdata, rank_, k, n, n_rank), k, n_rank, b_scale);
      } else {
        b = MakeRowMajorMatrix(FluxAgSliceBNN(bdata, rank_, k, n_rank), n_rank, k, b_scale);
      }
      auto d = MakeZerosMatrix<DType>(m, n_rank, d_scale);

      CommGemm(static_cast<int64_t>(m), static_cast<int64_t>(n), static_cast<int64_t>(k),
               a.data(), b.data(), d.data(), nullptr, nullptr, false, transb, grad, accumulate,
               0 /*comm_sm_count*/, stream);

      auto workspace = Make<uint8_t>(1, 32 << 20, 1.0);
      nvte_cublas_gemm(ga.data(), gb.data(), gd.data(), nullptr, nullptr, transa, transb, grad,
                       workspace.data(), accumulate, false /* use_split_accumulator */,
                       0 /* math_sm_count */, stream);
      NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
      NVTE_CHECK_CUDA(cudaStreamDestroy(stream));

      std::vector<DType> out(m * n_rank);
      NVTE_CHECK_CUDA(cudaMemcpy(out.data(), d.rowwise_dptr(), out.size() * sizeof(out[0]),
                                 cudaMemcpyDefault));
      std::vector<DType> out_golden_global(m * n);
      NVTE_CHECK_CUDA(cudaMemcpy(out_golden_global.data(), gd.rowwise_dptr(),
                                 out_golden_global.size() * sizeof(out_golden_global[0]),
                                 cudaMemcpyDefault));

      auto out_golden = FluxCopyDLocalRowMajor(
          out_golden_global, /*m_start=*/0, static_cast<size_t>(rank64) * n_rank, m, n_rank, m);
      NVTE_CHECK(out.size() == out_golden.size());
      for (size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(static_cast<float>(out[i]), static_cast<float>(out_golden[i]), tol * k);
      }
      // Ensure all GPU work completes before Flux objects are destroyed.
      NVTE_CHECK_CUDA(cudaDeviceSynchronize());
      MPI_Barrier(MPI_COMM_WORLD);
      return;
    }
#endif

    auto dims = DistributeTensors(m, n, k);
    auto a = transa ? MakeFromData<AType>(adata, dims.a_rows_start, dims.a_cols_start,
                                          dims.a_rows_num, dims.a_cols_num, k, a_scale)
                    : MakeFromData<AType>(adata, dims.a_cols_start, dims.a_rows_start,
                                          dims.a_cols_num, dims.a_rows_num, m, a_scale);
    auto b = transb ? MakeFromData<BType>(bdata, dims.b_cols_start, dims.b_rows_start,
                                          dims.b_cols_num, dims.b_rows_num, n, b_scale)
                    : MakeFromData<BType>(bdata, dims.b_rows_start, dims.b_cols_start,
                                          dims.b_rows_num, dims.b_cols_num, k, b_scale);
    auto bias = MakeFromData<BiasType>(biasdata, dims.d_rows_start, 0, dims.d_rows_num, 1, m,
                                       bias_scale);
    auto d = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
    auto aux = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);

    bool grad = false;
    bool accumulate = false;
    CommGemm(m, n, k, a.data(), b.data(), d.data(), bias.data(), aux.data(), transa, transb, grad,
             accumulate, 0 /*comm_sm_count*/, stream);
    auto workspace = Make<uint8_t>(1, 32 << 20, 1.0);

    std::vector<float> out_golden{};
    if (overlap_type() == OverlapType::kAllGather) {
      // Build AG reference input by explicitly all-gathering the sharded input operand.
      std::vector<BType> b_global_data{};
      if (transb) {
        auto b_local = CopyMatrix(bdata, dims.b_cols_start, dims.b_rows_start, dims.b_cols_num,
                                  dims.b_rows_num, n);
        b_global_data = AllGatherRowsSharded(b_local, dims.b_cols_num, k, n);
      } else {
        auto b_local = CopyMatrix(bdata, dims.b_rows_start, dims.b_cols_start, dims.b_rows_num,
                                  dims.b_cols_num, k);
        b_global_data = AllGatherColsSharded(b_local, k, dims.b_cols_num, n);
      }

      auto b_ref =
          transb ? MakeFromData<BType>(b_global_data, 0, 0, n, k, n, b_scale)
                 : MakeFromData<BType>(b_global_data, 0, 0, k, n, k, b_scale);
      auto d_ref = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
      auto aux_ref = Make<DType>(dims.d_rows_num, dims.d_cols_num, d_scale);
      nvte_cublas_gemm(a.data(), b_ref.data(), d_ref.data(), bias.data(), aux_ref.data(), transa,
                       transb, grad, workspace.data(), accumulate,
                       true /* use_split_accumulator */, 0 /* math_sm_count */, stream);

      std::vector<DType> out_ref(dims.d_rows_num * dims.d_cols_num);
      NVTE_CHECK_CUDA(cudaMemcpy(out_ref.data(), d_ref.rowwise_dptr(),
                                 out_ref.size() * sizeof(out_ref[0]), cudaMemcpyDefault));
      out_golden = CastToFloat(out_ref);
    } else {
      transformer_engine::TensorWrapper empty_bias(nullptr, std::vector<size_t>{0},
                                                   TypeInfo<BiasType>::dtype);
      auto d_partial = Make<DType>(m, n, d_scale);
      auto aux_partial = Make<DType>(m, n, d_scale);
      nvte_cublas_gemm(a.data(), b.data(), d_partial.data(), empty_bias.data(),
                       aux_partial.data(), transa, transb, grad, workspace.data(), accumulate,
                       true /* use_split_accumulator */, 0 /* math_sm_count */, stream);

      std::vector<DType> partial_host(m * n);
      NVTE_CHECK_CUDA(cudaMemcpy(partial_host.data(), d_partial.rowwise_dptr(),
                                 partial_host.size() * sizeof(partial_host[0]),
                                 cudaMemcpyDefault));
      std::vector<float> partial_float = CastToFloat(partial_host);

      auto d_partial_float = Make<float>(m, n, 1.0f);
      NVTE_CHECK_CUDA(cudaMemcpy(d_partial_float.rowwise_dptr(), partial_float.data(),
                                 partial_float.size() * sizeof(float), cudaMemcpyDefault));

      std::vector<float> reduced;
      if (overlap_type() == OverlapType::kReduceScatter) {
        auto d_reduced_float = Make<float>(dims.d_rows_num, dims.d_cols_num, 1.0f);
        CHECK_NCCL(ncclReduceScatter(d_partial_float.rowwise_dptr(), d_reduced_float.rowwise_dptr(),
                                     dims.d_rows_num * dims.d_cols_num, ncclFloat, ncclSum,
                                     comm_, stream));

        reduced.resize(dims.d_rows_num * dims.d_cols_num);
        NVTE_CHECK_CUDA(cudaMemcpy(reduced.data(), d_reduced_float.rowwise_dptr(),
                                   reduced.size() * sizeof(float), cudaMemcpyDefault));
      } else {
        CHECK_NCCL(ncclAllReduce(d_partial_float.rowwise_dptr(), d_partial_float.rowwise_dptr(),
                                 m * n, ncclFloat, ncclSum, comm_, stream));

        reduced.resize(m * n);
        NVTE_CHECK_CUDA(cudaMemcpy(reduced.data(), d_partial_float.rowwise_dptr(),
                                   reduced.size() * sizeof(float), cudaMemcpyDefault));
      }

      for (size_t col = 0; col < dims.d_cols_num; ++col) {
        for (size_t row = 0; row < m; ++row) {
          reduced[col * m + row] += static_cast<float>(biasdata[row]);
        }
      }
      out_golden = std::move(reduced);
    }

    NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
    NVTE_CHECK_CUDA(cudaStreamDestroy(stream));
    std::vector<DType> out(dims.d_rows_num * dims.d_cols_num);
    NVTE_CHECK_CUDA(
        cudaMemcpy(out.data(), d.rowwise_dptr(), out.size() * sizeof out[0], cudaMemcpyDefault));
    NVTE_CHECK(out.size() == out_golden.size());
    for (size_t i = 0; i < out.size(); ++i) {
      EXPECT_NEAR(static_cast<float>(out[i]), out_golden[i], tol);
    }
  }

  NVTECommGemmCtx* ctx_{};
  int nranks_{};
  int rank_{};
  ncclComm_t comm_{};
};

struct AgGemm : public CommGemmFixure {
#ifdef USE_ROCM
  bool use_rocm_flux_gemm_layout() const override { return true; }
#endif
  OverlapType overlap_type() const override { return OverlapType::kAllGather; }

  PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) override {
    auto a_cols_num = nvte_comm_gemm_numroc(ctx_, m);
    auto b_cols_num = nvte_comm_gemm_numroc(ctx_, n);

    int64_t a_cols_start{};
    int64_t b_cols_start{};
    MPI_Exscan(&a_cols_num, &a_cols_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Exscan(&b_cols_num, &b_cols_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    return PatternDims{
        .a_rows_start = 0,
        .a_rows_num = k,
        .a_cols_start = a_cols_start,
        .a_cols_num = a_cols_num,
        .b_rows_start = 0,
        .b_rows_num = k,
        .b_cols_start = b_cols_start,
        .b_cols_num = b_cols_num,
        .d_rows_start = a_cols_start,
        .d_rows_num = a_cols_num,
        .d_cols_start = 0,
        .d_cols_num = n,
    };
  }

  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_all_gather_gemm(ctx_, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                         accumulate, comm_sm_count, stream, kNVTECommGemmAlgoDefault);
  }
};

struct GemmRs : public CommGemmFixure {
#ifdef USE_ROCM
  bool use_rocm_flux_gemm_layout() const override { return true; }
  bool flux_rs_partition_limits() const override { return true; }
#endif
  OverlapType overlap_type() const override { return OverlapType::kReduceScatter; }

  PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) override {
    auto rows_num = nvte_comm_gemm_numroc(ctx_, k);
    auto d_cols_num = nvte_comm_gemm_numroc(ctx_, n);

    int64_t rows_start{};
    int64_t d_cols_start{};
    MPI_Exscan(&rows_num, &rows_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Exscan(&d_cols_num, &d_cols_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    return PatternDims{
        .a_rows_start = rows_start,
        .a_rows_num = rows_num,
        .a_cols_start = 0,
        .a_cols_num = m,
        .b_rows_start = rows_start,
        .b_rows_num = rows_num,
        .b_cols_start = 0,
        .b_cols_num = n,
        .d_rows_start = 0,
        .d_rows_num = m,
        .d_cols_start = d_cols_start,
        .d_cols_num = d_cols_num,
    };
  }

  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_gemm_reduce_scatter(ctx_, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                             accumulate, comm_sm_count, stream, kNVTECommGemmAlgoDefault);
  }
};

#if CUBLASMP_VERSION >= 900
struct GemmAr : public CommGemmFixure {
#ifdef USE_ROCM
  // The flux backend (used on ROCm/DTK) does not implement GEMM+AllReduce, and
  // ROCm builds typically lack cuBLASMp.  nvte_gemm_all_reduce would therefore
  // NVTE_ERROR with "requires NVTE_WITH_CUBLASMP" on every case in this suite.
  // Skip the whole GemmAr fixture instead of crashing each parameter.
  void SetUp() override {
    GTEST_SKIP() << "GEMM+AllReduce is not supported on ROCm builds "
                    "(flux backend does not implement it, cuBLASMp typically unavailable).";
  }
#endif
  OverlapType overlap_type() const override { return OverlapType::kAllReduce; }

  PatternDims DistributeTensors(int64_t m, int64_t n, int64_t k) override {
    auto rows_num = nvte_comm_gemm_numroc(ctx_, k);

    int64_t rows_start{};
    MPI_Exscan(&rows_num, &rows_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    return PatternDims{
        .a_rows_start = rows_start,
        .a_rows_num = rows_num,
        .a_cols_start = 0,
        .a_cols_num = m,
        .b_rows_start = rows_start,
        .b_rows_num = rows_num,
        .b_cols_start = 0,
        .b_cols_num = n,
        .d_rows_start = 0,
        .d_rows_num = m,
        .d_cols_start = 0,
        .d_cols_num = n,
    };
  }

  void CommGemm(int64_t m, int64_t n, int64_t k, const NVTETensor a, const NVTETensor b,
                const NVTETensor d, const NVTETensor bias, const NVTETensor pre_act_out,
                bool transa, bool transb, bool grad, bool accumulate, int comm_sm_count,
                cudaStream_t stream) override {
    nvte_gemm_all_reduce(ctx_, m, n, k, a, b, d, bias, pre_act_out, transa, transb, grad,
                         accumulate, comm_sm_count, stream, kNVTECommGemmAlgoDefault);
  }
};
#endif  // CUBLASMP_VERSION >= 900

TEST_P(AgGemm, Gemm) {
  auto [a_type, b_type, d_type, transa, transb, m, n, k, tol] = GetParam();
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
}

TEST_P(GemmRs, Gemm) {
  auto [a_type, b_type, d_type, transa, transb, m, n, k, tol] = GetParam();
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
}

#if CUBLASMP_VERSION >= 900
TEST_P(GemmAr, Gemm) {
  auto [a_type, b_type, d_type, transa, transb, m, n, k, tol] = GetParam();
  TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
      a_type, AType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          b_type, BType,
          TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
              d_type, DType, Run<AType, BType, DType, DType>(transa, transb, m, n, k, tol);)));
}
#endif  // CUBLASMP_VERSION >= 900

std::string ParamSuffix(const testing::TestParamInfo<Params>& info) {
  const auto [a_type, b_type, d_type, transa, transb, m, n, k, _tol] = info.param;
  std::ostringstream ss;
  ss << static_cast<int>(a_type) << "_" << static_cast<int>(b_type) << "_"
     << static_cast<int>(d_type) << "_" << (transa ? "T" : "N") << (transb ? "T" : "N") << "_" << m
     << "x" << n << "x" << k;
  return ss.str();
}

INSTANTIATE_TEST_SUITE_P(AgGemm, AgGemm,
                         testing::Values(Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                false, false, 256, 128, 64, 1e-3},
                                         Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                false, true, 256, 128, 64, 1e-3},
                                         // TN: swap path, transpose_weight=true (AG_NN), n%256 k%64
                                         Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                                true, false, 256, 128, 64, 1e-3},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, false, false, 256, 128, 64, 1e-3},
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, false, true, 256, 128, 64, 1e-3},
                                         // TN (BF16): same swap path as FP16 TN
                                         Params{DType::kBFloat16, DType::kBFloat16,
                                                DType::kBFloat16, true, false, 256, 128, 64, 1e-3},
                                         // TN (FP8): AG_TN only (transb=false); m,n%256 k%128 for swap dims
                                         Params{DType::kFloat8E4M3, DType::kFloat8E4M3,
                                                DType::kFloat16, true, false, 256, 256, 128, 1e-3},
                                         Params{DType::kFloat8E4M3, DType::kFloat8E5M2,
                                                DType::kFloat16, true, false, 256, 256, 128, 1e-3},
                                         Params{DType::kFloat8E5M2, DType::kFloat8E4M3,
                                                DType::kFloat16, true, false, 256, 256, 128, 1e-3}),
                         &ParamSuffix);

INSTANTIATE_TEST_SUITE_P(GemmRs, GemmRs,
                         testing::Values(
                             // --- FP16 ---
                             // NN (transpose_weight=false → TN kernel RS_TN_*_N256_K64: n%256=0, k%64=0)
                             Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                    false, false, 4096, 2048, 2048, 5e-2},
                             // NT (transpose_weight=true → NN kernel RS_NN_*_N256_K16: n%256=0, k%16=0)
                             Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                    false, true, 4096, 2048, 2048, 5e-2},
                             // TN (m>=2048 per Flux RS guidance; RS_TN_*_N256_K64)
                             Params{DType::kFloat16, DType::kFloat16, DType::kFloat16,
                                    true, false, 4096, 2048, 2048, 5e-2},
                             // --- BF16 ---
                             // NN (TN kernel RS_TN_*_N256_K64: n%256=0, k%64=0)
                             Params{DType::kBFloat16, DType::kBFloat16, DType::kBFloat16,
                                    false, false, 4096, 2048, 2048, 5e-2},
                             // NT (NN kernel RS_NN_*_N256_K16_SmallN: n≤1024, n%256=0, k%16=0)
                             Params{DType::kBFloat16, DType::kBFloat16, DType::kBFloat16,
                                    false, true, 4096, 768, 2048, 5e-2},
                             // TN (m>=2048)
                             Params{DType::kBFloat16, DType::kBFloat16, DType::kBFloat16,
                                    true, false, 4096, 2048, 2048, 5e-2},
                             // --- FP8 TN only (Flux RS FP8 forbids NN/NT); RS_TN_*_FP8_N256_K128
                             // Same dtype only (Flux CHECK_INPUT weight vs input_dtype).
                             Params{DType::kFloat8E4M3, DType::kFloat8E4M3,
                                    DType::kFloat16, true, false, 4096, 2048, 2048, 5e-2},
                             Params{DType::kFloat8E4M3, DType::kFloat8E5M2,
                                    DType::kFloat16, true, false, 4096, 2048, 2048, 5e-2},
                             Params{DType::kFloat8E5M2, DType::kFloat8E4M3,
                                    DType::kFloat16, true, false, 4096, 2048, 2048, 5e-2}),
                         &ParamSuffix);

#if CUBLASMP_VERSION >= 900
INSTANTIATE_TEST_SUITE_P(
    GemmAr, GemmAr,
    testing::Values(Params{DType::kFloat16, DType::kFloat16, DType::kFloat16, true, false, 64,
                           64 * 4, 64 * 4, 7e-2},
                    Params{DType::kBFloat16, DType::kBFloat16, DType::kBFloat16, true, false, 64,
                           64 * 4, 64 * 4, 6e-1},
                    Params{DType::kFloat8E5M2, DType::kFloat8E4M3, DType::kFloat16, true, false,
                           128, 128 * 4, 128 * 4, 1.5e-1},
                    Params{DType::kFloat8E4M3, DType::kFloat8E5M2, DType::kFloat16, true, false,
                           128, 128 * 4, 128 * 4, 1.5e-1},
                    Params{DType::kFloat8E4M3, DType::kFloat8E4M3, DType::kFloat16, true, false,
                           128, 128 * 4, 128 * 4, 1.5e-1}),
    &ParamSuffix);
#endif  // CUBLASMP_VERSION >= 900

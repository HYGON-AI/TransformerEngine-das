/*************************************************************************
 * Copyright (c) 2026, ByteDance Ltd. & Advanced Micro Devices, Inc.
 * Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * 
 * Modified by Hygon Information Technology Co., Ltd., 2026.
 *
 * Flux comm+GEMM implementation (ROCm / HIP), aligned with:
 * - flux-develop-dtk/test/cpp_test/ag_test/main.cpp
 * - flux-develop-dtk/test/cpp_test/rs_test/main.cpp
 *
 * Internal detail only; TE callers include transformer_engine/flux_comm_gemm.h.
 ************************************************************************/

#include <transformer_engine/flux_comm_gemm.h>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/logging.h"

#include <cuda_runtime_api.h>

#include <ATen/ATen.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/torch.h>
#if __has_include(<interface/ag_gemm_interface.h>)
#include <interface/ag_gemm_interface.h>
#include <interface/gemm_rs_interface.h>
#elif __has_include(<ag_gemm_interface.h>)
#include <ag_gemm_interface.h>
#include <gemm_rs_interface.h>
#else
#error "Flux C++ headers not found (expected interface/ag_gemm_interface.h or ag_gemm_interface.h)."
#endif

#include <memory>
#include <vector>

namespace transformer_engine {

namespace {

c10::ScalarType te_dtype_to_torch_scalar(DType dt) {
  switch (dt) {
    case DType::kFloat16:
      return c10::ScalarType::Half;
    case DType::kBFloat16:
      return c10::ScalarType::BFloat16;
    case DType::kFloat32:
      return c10::ScalarType::Float;
    case DType::kFloat8E4M3:
      return c10::ScalarType::Float8_e4m3fn;
    case DType::kFloat8E5M2:
      return c10::ScalarType::Float8_e5m2;
    default:
      NVTE_ERROR("Flux backend: unsupported dtype for rowwise buffer.");
  }
}

torch::Tensor rowwise_nvte_to_torch(const Tensor *t) {
  NVTE_CHECK(t != nullptr && t->has_data(), "Flux: invalid or empty tensor.");
  const auto &st = t->data;
  NVTE_CHECK(st.shape.size() == 2, "Flux path expects 2-D rowwise tensors.");
  int dev = cuda::current_device();
  cudaPointerAttributes attr{};
  cudaError_t attr_err = cudaPointerGetAttributes(&attr, st.dptr);
  if (attr_err == cudaSuccess) {
#if CUDART_VERSION >= 10000
    if (attr.type == cudaMemoryTypeDevice) {
      dev = attr.device;
    }
#else
    if (attr.memoryType == cudaMemoryTypeDevice) {
      dev = attr.device;
    }
#endif
  } else {
    (void)cudaGetLastError();  // clear sticky error when pointer attrs are unavailable
  }
  return torch::from_blob(
      st.dptr,
      {static_cast<int64_t>(st.shape[0]), static_cast<int64_t>(st.shape[1])},
      torch::TensorOptions().dtype(te_dtype_to_torch_scalar(st.dtype)).device(at::kCUDA, dev));
}

c10::optional<torch::Tensor> optional_bias(const Tensor *bias_tensor) {
  if (bias_tensor == nullptr || !bias_tensor->has_data()) {
    return c10::nullopt;
  }
  const auto &st = bias_tensor->data;
  NVTE_CHECK(st.shape.size() == 1 || st.shape.size() == 2, "Flux: bias must be 1-D or 2-D.");
  int dev = cuda::current_device();
  cudaPointerAttributes attr{};
  cudaError_t attr_err = cudaPointerGetAttributes(&attr, st.dptr);
  if (attr_err == cudaSuccess) {
#if CUDART_VERSION >= 10000
    if (attr.type == cudaMemoryTypeDevice) {
      dev = attr.device;
    }
#else
    if (attr.memoryType == cudaMemoryTypeDevice) {
      dev = attr.device;
    }
#endif
  } else {
    (void)cudaGetLastError();  // clear sticky error when pointer attrs are unavailable
  }
  auto opt =
      torch::TensorOptions().dtype(te_dtype_to_torch_scalar(st.dtype)).device(at::kCUDA, dev);
  if (st.shape.size() == 1) {
    // Flux AG/RS runtime checks require 2-D bias; treat 1-D as row-bias [1, N].
    return torch::from_blob(st.dptr, {1, static_cast<int64_t>(st.shape[0])}, opt);
  }
  return torch::from_blob(
      st.dptr, {static_cast<int64_t>(st.shape[0]), static_cast<int64_t>(st.shape[1])}, opt);
}

int resolve_ptr_device(const void *ptr) {
  int dev = cuda::current_device();
  cudaPointerAttributes attr{};
  cudaError_t attr_err = cudaPointerGetAttributes(&attr, ptr);
  if (attr_err == cudaSuccess) {
#if CUDART_VERSION >= 10000
    if (attr.type == cudaMemoryTypeDevice) {
      dev = attr.device;
    }
#else
    if (attr.memoryType == cudaMemoryTypeDevice) {
      dev = attr.device;
    }
#endif
  } else {
    (void)cudaGetLastError();
  }
  return dev;
}

// Matches flux/test/test_ag_kernel_fp8.py: PerTensor=1, PerChannel=2.
constexpr int kFluxQuantPerTensor = 1;
constexpr int kFluxQuantPerChannel = 2;

bytedance::flux::FluxQuantMode to_flux_quant_mode(int quant_mode) {
  NVTE_CHECK(
      quant_mode == static_cast<int>(bytedance::flux::FluxQuantMode::UnQuant) ||
          quant_mode == static_cast<int>(bytedance::flux::FluxQuantMode::PerTensor) ||
          quant_mode == static_cast<int>(bytedance::flux::FluxQuantMode::PerChannel),
      "Flux: unsupported quant_mode.");
  return static_cast<bytedance::flux::FluxQuantMode>(quant_mode);
}

c10::optional<torch::Tensor> optional_fp32_scale(const float *scale_ptr,
                                                const std::vector<int64_t> &shape) {
  if (scale_ptr == nullptr) {
    return c10::nullopt;
  }
  const int dev = resolve_ptr_device(scale_ptr);
  return torch::from_blob(
      const_cast<float *>(scale_ptr), shape,
      torch::TensorOptions().dtype(torch::kFloat32).device(at::kCUDA, dev));
}

void check_unsupported_flags(bool grad, bool accumulate, const Tensor *pre_act) {
  NVTE_CHECK(!grad, "Flux AG/RS: grad path not implemented.");
  NVTE_CHECK(!accumulate, "Flux AG/RS: accumulate not implemented.");
  if (pre_act != nullptr && pre_act->has_data()) {
    NVTE_ERROR("Flux AG/RS: pre_act_out / GELU epilogue not implemented.");
  }
}

}  // namespace

struct NVTEFluxCommGemmCtx {
  c10::intrusive_ptr<c10d::ProcessGroup> process_group;
  int32_t nnodes = 1;
  int world_size = 1;
};

NVTEFluxCommGemmCtx *nvte_flux_comm_gemm_ctx_create(
    c10::intrusive_ptr<c10d::ProcessGroup> process_group, int32_t nnodes) {
  NVTE_API_CALL(nvte_flux_comm_gemm_ctx_create);
  NVTE_CHECK(process_group != nullptr, "Flux: process_group is null.");
  auto *ctx = new NVTEFluxCommGemmCtx;
  ctx->process_group = std::move(process_group);
  ctx->nnodes = nnodes;
  ctx->world_size = ctx->process_group->getSize();
  NVTE_CHECK(ctx->world_size > 0, "Flux: invalid world_size.");
  return ctx;
}

void nvte_flux_comm_gemm_ctx_destroy(NVTEFluxCommGemmCtx *ctx) {
  NVTE_API_CALL(nvte_flux_comm_gemm_ctx_destroy);
  delete ctx;
}

void nvte_flux_all_gather_gemm(NVTEFluxCommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                               const NVTETensor a, const NVTETensor b, const NVTETensor d,
                               const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                               bool transb, bool grad, bool accumulate, int /*comm_sm_count*/,
                               cudaStream_t main_stream, const float *input_scale,
                               const float *weight_scale, const float *output_scale,
                               int quant_mode) {
  NVTE_API_CALL(nvte_flux_all_gather_gemm);
  NVTE_CHECK(ctx != nullptr, "Flux: null context.");
  check_unsupported_flags(grad, accumulate, convertNVTETensor(pre_act_out));
  NVTE_CHECK(!transa,
             "Flux AG: transa must be false; caller must provide A in the physical layout "
             "expected by Flux (see flux_comm_gemm.cpp shape checks).");

  NVTE_CHECK(m % ctx->world_size == 0 && n % ctx->world_size == 0,
             "Flux AG: m and n must divide world_size (matching cpp_test partitioning).");

  Tensor *at = convertNVTETensorCheck(a);
  Tensor *bt = convertNVTETensorCheck(b);
  Tensor *dt = convertNVTETensorCheck(d);
  Tensor *bias_t = convertNVTETensor(bias);

  const int64_t m_rank = m / ctx->world_size;
  const int64_t n_rank = n / ctx->world_size;
  NVTE_CHECK(at->data.shape[0] == static_cast<size_t>(m_rank) && at->data.shape[1] == static_cast<size_t>(k),
             "Flux AG: expected a shape (m/world_size, k).");
  if (transb) {
    // transpose_weight=true → Flux reads B as [K, N_rank] row-major
    NVTE_CHECK(bt->data.shape[0] == static_cast<size_t>(k) && bt->data.shape[1] == static_cast<size_t>(n_rank),
               "Flux AG: expected b shape (k, n/world_size) when transb=true.");
  } else {
    NVTE_CHECK(bt->data.shape[0] == static_cast<size_t>(n_rank) && bt->data.shape[1] == static_cast<size_t>(k),
               "Flux AG: expected b shape (n/world_size, k) when transb=false.");
  }
  NVTE_CHECK(dt->data.shape[0] == static_cast<size_t>(m) && dt->data.shape[1] == static_cast<size_t>(n_rank),
             "Flux AG: expected d shape (m, n/world_size).");

  const bool fp8_in = is_fp8_dtype(at->data.dtype);
  NVTE_CHECK(is_fp8_dtype(bt->data.dtype) == fp8_in,
             "Flux AG: input and weight must both be FP8 or both non-FP8.");
  if (fp8_in) {
    // FP8 forbids transpose_weight=true (flux/src/ag_gemm/ag_gemm.cpp). Callers must use
    // transb=false and the matching weight layout; tests remap TN via BNN slicing instead.
    NVTE_CHECK(!transb, "Flux AG FP8: transb must be false (transpose_weight forbidden for FP8).");
    NVTE_CHECK(input_scale != nullptr && weight_scale != nullptr,
               "Flux AG FP8: input_scale and weight_scale pointers are required.");
    NVTE_CHECK(quant_mode == kFluxQuantPerTensor || quant_mode == kFluxQuantPerChannel,
               "Flux AG FP8: quant_mode must be PerTensor (1) or PerChannel (2).");
  } else {
    NVTE_CHECK(quant_mode == 0, "Flux AG: quant_mode must be 0 for non-FP8.");
  }

  const c10::ScalarType in_st = te_dtype_to_torch_scalar(at->data.dtype);
  const c10::ScalarType out_st = te_dtype_to_torch_scalar(dt->data.dtype);

  // Create a new AGGemm instance for each call to avoid state pollution issues.
  // transpose_weight 由 TE 的 transb 控制：transb=true → transpose_weight=true（NN kernel），
  // transb=false → transpose_weight=false（TN kernel）。
  //   * Flux 的 transpose_weight 是 weight buffer 的内存维度顺序标志，不是数学模式开关；
  //     FP8 严禁 transpose_weight=true（flux/src/ag_gemm/ag_gemm.cpp:243-245），
  //     因此 FP8 + NT（transb=true）路径会在用例层改用 BNN 切分。
  //   * wrapper 的契约：输入 weight 必须以 row-major 提供，顺序由 transpose_weight 决定。
  auto ag_gemm = std::make_unique<bytedance::flux::AGGemm>(
      ctx->process_group, ctx->nnodes, static_cast<int32_t>(m), static_cast<int32_t>(n_rank),
      static_cast<int32_t>(k), in_st, out_st,
      /*transpose_weight=*/transb,
      false, bytedance::flux::AGGemm::AGRingMode::All2All, false, to_flux_quant_mode(quant_mode));

  auto input_t = rowwise_nvte_to_torch(at);
  auto weight_t = rowwise_nvte_to_torch(bt);
  auto output_t = rowwise_nvte_to_torch(dt);
  c10::optional<torch::Tensor> bias_opt = optional_bias(bias_t);
  c10::optional<torch::Tensor> input_scale_opt;
  c10::optional<torch::Tensor> weight_scale_opt;
  if (quant_mode == kFluxQuantPerChannel) {
    input_scale_opt = optional_fp32_scale(input_scale, {m_rank, 1});
    weight_scale_opt = optional_fp32_scale(weight_scale, {1, n_rank});
  } else {
    input_scale_opt = optional_fp32_scale(input_scale, {1, 1});
    weight_scale_opt = optional_fp32_scale(weight_scale, {1, 1});
  }
  c10::optional<torch::Tensor> output_scale_opt = optional_fp32_scale(output_scale, {1, 1});

  // Workaround: Empty PyTorch's CUDA cache to force fresh memory allocation.
  c10::cuda::CUDACachingAllocator::emptyCache();

  ag_gemm->forward(input_t, weight_t, bias_opt, input_scale_opt, weight_scale_opt,
                   output_scale_opt, false, output_t);

  // AGGemm may use internal streams for communication; wait for all device work before return.
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  NVTE_CHECK_CUDA(cudaStreamSynchronize(main_stream));
}

void nvte_flux_gemm_reduce_scatter(NVTEFluxCommGemmCtx *ctx, int64_t m, int64_t n, int64_t k,
                                    const NVTETensor a, const NVTETensor b, const NVTETensor d,
                                    const NVTETensor bias, const NVTETensor pre_act_out, bool transa,
                                    bool transb, bool grad, bool accumulate, int /*comm_sm_count*/,
                                    cudaStream_t main_stream, const float *input_scale,
                                    const float *weight_scale, const float *output_scale,
                                    int quant_mode) {
  NVTE_API_CALL(nvte_flux_gemm_reduce_scatter);
  NVTE_CHECK(ctx != nullptr, "Flux: null context.");
  check_unsupported_flags(grad, accumulate, convertNVTETensor(pre_act_out));
  NVTE_CHECK(!transa,
             "Flux RS: transa must be false; caller must provide A in the physical layout "
             "expected by Flux (see flux_comm_gemm.cpp shape checks).");
  NVTE_CHECK(k % ctx->world_size == 0,
             "Flux RS: k must divide world_size (matching cpp_test partitioning).");

  Tensor *at = convertNVTETensorCheck(a);
  Tensor *bt = convertNVTETensorCheck(b);
  Tensor *dt = convertNVTETensorCheck(d);
  Tensor *bias_t = convertNVTETensor(bias);

  const int64_t k_rank = k / ctx->world_size;
  const int64_t m_rank = m / ctx->world_size;
  NVTE_CHECK(at->data.shape[0] == static_cast<size_t>(m) && at->data.shape[1] == static_cast<size_t>(k_rank),
             "Flux RS: expected a shape (m, k/world_size).");
  if (transb) {
    // transpose_weight=true → Flux reads B as [K_rank, N] row-major
    NVTE_CHECK(bt->data.shape[0] == static_cast<size_t>(k_rank) && bt->data.shape[1] == static_cast<size_t>(n),
               "Flux RS: expected b shape (k/world_size, n) when transb=true.");
  } else {
    NVTE_CHECK(bt->data.shape[0] == static_cast<size_t>(n) && bt->data.shape[1] == static_cast<size_t>(k_rank),
               "Flux RS: expected b shape (n, k/world_size) when transb=false.");
  }
  NVTE_CHECK(m % ctx->world_size == 0,
             "Flux RS: m must divide world_size for reduce-scatter.");
  NVTE_CHECK(dt->data.shape[0] == static_cast<size_t>(m_rank) && dt->data.shape[1] == static_cast<size_t>(n),
             "Flux RS: expected d shape (m/world_size, n).");

  const bool fp8_in = is_fp8_dtype(at->data.dtype);
  NVTE_CHECK(is_fp8_dtype(bt->data.dtype) == fp8_in,
             "Flux RS: input and weight must both be FP8 or both non-FP8.");
  if (fp8_in) {
    // FP8 forbids transpose_weight=true (flux/src/gemm_rs/gemm_rs.cpp). Callers must use
    // transb=false and TN layout; tests remap NT via BNN slicing instead.
    NVTE_CHECK(!transb, "Flux RS FP8: transb must be false (transpose_weight forbidden for FP8).");
    NVTE_CHECK(input_scale != nullptr && weight_scale != nullptr,
               "Flux RS FP8: input_scale and weight_scale pointers are required.");
    NVTE_CHECK(quant_mode == kFluxQuantPerTensor || quant_mode == kFluxQuantPerChannel,
               "Flux RS FP8: quant_mode must be PerTensor (1) or PerChannel (2).");
  } else {
    NVTE_CHECK(quant_mode == 0, "Flux RS: quant_mode must be 0 for non-FP8.");
  }

  const c10::ScalarType in_st = te_dtype_to_torch_scalar(at->data.dtype);
  const c10::ScalarType out_st = te_dtype_to_torch_scalar(dt->data.dtype);

  // Create a new GemmRS instance for each call to avoid state pollution issues.
  // transpose_weight 由 TE 的 transb 控制：transb=true → transpose_weight=true（NN kernel），
  // transb=false → transpose_weight=false（TN kernel）。
  // FP8 + NT 路径由用例层用 BNN 切分处理，避免触发 Flux 的限制。
  auto gemm_rs = std::make_unique<bytedance::flux::GemmRS>(
      ctx->process_group, ctx->nnodes, static_cast<int32_t>(m), static_cast<int32_t>(n), in_st,
      out_st,
      /*transpose_weight=*/transb,
      false, to_flux_quant_mode(quant_mode));

  auto input_t = rowwise_nvte_to_torch(at);
  auto weight_t = rowwise_nvte_to_torch(bt);
  c10::optional<torch::Tensor> bias_opt = optional_bias(bias_t);
  c10::optional<torch::Tensor> input_scale_opt;
  c10::optional<torch::Tensor> weight_scale_opt;
  if (quant_mode == kFluxQuantPerChannel) {
    input_scale_opt = optional_fp32_scale(input_scale, {m, 1});
    weight_scale_opt = optional_fp32_scale(weight_scale, {1, n});
  } else {
    input_scale_opt = optional_fp32_scale(input_scale, {1, 1});
    weight_scale_opt = optional_fp32_scale(weight_scale, {1, 1});
  }
  c10::optional<torch::Tensor> output_scale_opt = optional_fp32_scale(output_scale, {1, 1});

  // Workaround: Empty PyTorch's CUDA cache to force fresh memory allocation.
  // PyTorch's caching allocator may reuse the same memory block for the internal output
  // buffer of successive GemmRS instances, causing stale data from prior calls.
  c10::cuda::CUDACachingAllocator::emptyCache();

  torch::Tensor ret =
      gemm_rs->forward(input_t, weight_t, bias_opt, input_scale_opt, weight_scale_opt,
                       output_scale_opt, false);

  // GemmRS uses internal CUDA streams for NCCL communication.
  // We must ensure ALL internal kernels complete before copying data and destroying the object.
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());

  NVTE_CHECK(ret.is_cuda(), "Flux RS: forward must return CUDA tensor.");
  NVTE_CHECK(dt->data.dptr != nullptr, "Flux RS: output tensor has no data.");
  NVTE_CHECK(ret.numel() == static_cast<int64_t>(dt->data.shape[0] * dt->data.shape[1]),
             "Flux RS: output shape mismatch vs Flux result.");

  // Ensure ret is contiguous before copying
  if (!ret.is_contiguous()) {
    ret = ret.contiguous();
  }

  // Copy data while gemm_rs is still alive and ret's memory is valid.
  NVTE_CHECK_CUDA(cudaMemcpyAsync(dt->data.dptr, ret.data_ptr(), ret.nbytes(),
                                  cudaMemcpyDeviceToDevice, main_stream));
  NVTE_CHECK_CUDA(cudaStreamSynchronize(main_stream));
}

}  // namespace transformer_engine

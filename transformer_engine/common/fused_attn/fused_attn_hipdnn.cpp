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

#include "fused_attn_hipdnn.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <hipdnn_frontend.hpp>
#include <limits>
#include <map>
#include <mutex>
#include <string_view>
#include <tuple>

#include "../util/handle_manager.h"
#include "utils.h"
#include "config_and_params.h"

namespace {

using transformer_engine::convertNVTETensor;
using transformer_engine::convertNVTETensorCheck;
using transformer_engine::DType;
using transformer_engine::fused_attn::uses_padding;
using transformer_engine::Shape;
using transformer_engine::SimpleTensor;
using transformer_engine::Tensor;
namespace fe = hipdnn_frontend;
using GraphTensor = std::shared_ptr<fe::graph::TensorAttributes>;
using Extents = std::array<int64_t, 4>;
constexpr int64_t rng_alignment = 16;

// Check whether the current GPU can use the hipDNN SDPA provider.
bool hipdnn_supported_arch() {
  static const bool supported = [] {
    int device = 0;
    NVTE_CHECK_CUDA(hipGetDevice(&device));
    hipDeviceProp_t properties{};
    NVTE_CHECK_CUDA(hipGetDeviceProperties(&properties, device));
    const std::string_view arch(properties.gcnArchName);
    return arch.substr(0, arch.find(':')) == "gfx936";
  }();
  return supported;
}

struct SdpaWindow {
  int64_t left = -1;
  int64_t right = -1;
  bool bottom_right = false;
};

struct PagedCache {
  size_t num_pages = 0;
  size_t page_size = 0;
  bool head_major = false;
  int64_t k_table_stride = 0;
  int64_t v_table_stride = 0;

  size_t required_pages(size_t sk) const { return transformer_engine::DIVUP(sk, page_size); }
};

bool is_paged_cache(NVTE_QKV_Layout layout) {
  return nvte_get_qkv_layout_group(layout) == NVTE_Paged_KV_HD_HD_HD;
}

bool is_thd_query(NVTE_QKV_Layout layout) { return nvte_get_q_format(layout) == NVTE_THD; }

// Check the page table and sequence length constraints for paged KV cache.
bool supports_paged_cache(size_t groups, size_t sk, const PagedCache &cache) {
  // With one KV head, the two page layouts are identical.
  return (groups == 1 || cache.head_major) && cache.num_pages != 0 && cache.page_size != 0 &&
         sk <= static_cast<size_t>(std::numeric_limits<int32_t>::max());
}

bool supported_layout(NVTE_QKV_Layout layout) {
  switch (layout) {
    case NVTE_SB3HD:
    case NVTE_SBH3D:
    case NVTE_SBHD_SB2HD:
    case NVTE_SBHD_SBH2D:
    case NVTE_SBHD_SBHD_SBHD:
    case NVTE_BS3HD:
    case NVTE_BSH3D:
    case NVTE_BSHD_BS2HD:
    case NVTE_BSHD_BSH2D:
    case NVTE_BSHD_BSHD_BSHD:
    case NVTE_SBHD_BSHD_BSHD:
    case NVTE_BSHD_SBHD_SBHD:
    case NVTE_BHSD_BHSD_BHSD:
    case NVTE_THD_THD_THD:
    case NVTE_THD_BSHD_BSHD:
    case NVTE_THD_SBHD_SBHD:
    case NVTE_Paged_KV_BSHD_BSHD_BSHD:
    case NVTE_Paged_KV_SBHD_BSHD_BSHD:
    case NVTE_Paged_KV_THD_BSHD_BSHD:
      return true;
    default:
      return false;
  }
}

bool supports_head_dims(NVTE_QKV_Layout layout, size_t dim_qk, size_t dim_v) {
  return dim_qk != 0 && dim_v != 0 &&
         (dim_qk == dim_v || nvte_get_qkv_layout_group(layout) == NVTE_HD_HD_HD);
}

bool is_bottom_right_mask(NVTE_Mask_Type mask) {
  return mask == NVTE_CAUSAL_BOTTOM_RIGHT_MASK || mask == NVTE_PADDING_CAUSAL_BOTTOM_RIGHT_MASK;
}

bool supports_window(NVTE_Mask_Type mask, const SdpaWindow &window) {
  const auto left = window.left, right = window.right;
  const bool causal = mask == NVTE_CAUSAL_MASK || mask == NVTE_PADDING_CAUSAL_MASK ||
                      is_bottom_right_mask(mask);
  if (!causal && mask != NVTE_NO_MASK && mask != NVTE_PADDING_MASK) return false;
  if (left == -1) return right == -1 || (causal && right == 0);
  return left >= 0 && left < std::numeric_limits<int32_t>::max() && right >= 0 &&
         right <= std::numeric_limits<int32_t>::max() && (!causal || right == 0);
}

// Identify the ALiBi statistics case that hipDNN currently cannot calculate correctly.
bool unsupported_bottom_right_alibi_stats(NVTE_Bias_Type bias, NVTE_Mask_Type mask,
                                          size_t sq, size_t sk, const SdpaWindow &window,
                                          bool return_max_logit) {
  const bool bottom_right = is_bottom_right_mask(mask) || (window.left >= 0 && window.bottom_right);
  return return_max_logit && bias == NVTE_ALIBI && bottom_right && (uses_padding(mask) || sq != sk);
}

// Check the backend-level limits before building a hipDNN graph.
bool hipdnn_supports(bool training, NVTEDType q_dtype, NVTEDType kv_dtype, NVTE_QKV_Layout layout,
                     NVTE_Bias_Type bias, NVTE_Mask_Type mask, NVTE_Softmax_Type softmax,
                     float dropout, size_t h, size_t hg, size_t sq, size_t sk, size_t dq, size_t dv,
                     const SdpaWindow &window, const PagedCache *cache,
                     bool return_max_logit = false) {
  const bool paged = is_paged_cache(layout);
  const bool thd = is_thd_query(layout);
  if (paged && (training || (cache && !supports_paged_cache(hg, sk, *cache)))) return false;
  if (bias != NVTE_NO_BIAS && bias != NVTE_POST_SCALE_BIAS && bias != NVTE_ALIBI) return false;
  // hipDNN omits the bottom-right ALiBi shift from LSE and Max. With padding,
  // actual lengths can differ even when the maximum sequence lengths match.
  if (unsupported_bottom_right_alibi_stats(bias, mask, sq, sk, window, return_max_logit)) {
    return false;
  }
  return (q_dtype == kNVTEFloat16 || q_dtype == kNVTEBFloat16) && kv_dtype == q_dtype &&
         supported_layout(layout) && (!thd || uses_padding(mask)) &&
         softmax == NVTE_VANILLA_SOFTMAX && dropout >= 0 && dropout < 1 && h != 0 && hg != 0 &&
         h % hg == 0 && sq != 0 && sk != 0 && supports_head_dims(layout, dq, dv) &&
         supports_window(mask, window);
}

bool supported_format(NVTE_QKV_Format format) {
  return format == NVTE_SBHD || format == NVTE_BSHD || format == NVTE_BHSD || format == NVTE_THD;
}

void check_hipdnn(fe::Error status) {
  NVTE_CHECK(!status.is_bad(), "hipDNN fused attention: ", status.get_message());
}

bool stream_is_capturing(cudaStream_t stream) {
  hipStreamCaptureStatus status;
  NVTE_CHECK_CUDA(hipStreamIsCapturing(stream, &status));
  return status != hipStreamCaptureStatusNone;
}

struct HipdnnLifetime {
  std::mutex mutex;
  bool exiting = false;
};

HipdnnLifetime &hipdnn_lifetime() {
  // Late autograd TLS destructors also need to read the shutdown flag.
  static auto *lifetime = new HipdnnLifetime;
  return *lifetime;
}

// Set provider options and locate the SDPA kernels shipped with the loaded DTK.
void configure_hipdnn_environment() {
  static std::once_flag once;
  std::call_once(once, [] {
    // The truncate kernel changes the saved LSE used by the backward pass.
    (void)setenv("HIPDNN_HIP_SDPA_ROCKE_BF16_TRUNCATE", "0", 0);

    constexpr char variable[] = "HIPDNN_HIP_SDPA_KERNEL_DIR";
    if (std::getenv(variable) != nullptr) {
      return;
    }

    Dl_info backend{};
    if (dladdr(reinterpret_cast<void *>(&hipdnnCreate), &backend) == 0 ||
        backend.dli_fname == nullptr) {
      return;
    }

    // Some DTK packages have a stale default path in the SDPA provider.
    // Use the plugin data shipped with the backend loaded by this process.
    const std::filesystem::path backend_path(backend.dli_fname);
    if (!backend_path.has_parent_path()) {
      return;
    }
    std::error_code error;
    const auto kernel_dir = std::filesystem::absolute(backend_path.parent_path(), error) /
                            "hipdnn_plugins" / "engines" / "hip_kernel_provider" /
                            "hip_sdpa_kernels";
    if (!error && std::filesystem::is_directory(kernel_dir, error)) {
      (void)setenv(variable, kernel_dir.c_str(), 0);
    }
  });
}

// Create a hipDNN handle and register safe shutdown handling.
void create_hipdnn_handle(hipdnnHandle_t *handle) {
  configure_hipdnn_environment();
  NVTE_CHECK(hipdnnCreate(handle) == HIPDNN_STATUS_SUCCESS, "hipDNN handle creation failed");
  static const int exit_hook = [] {
    // Register after initializing the frontend singleton, so this hook runs before it is
    // destroyed. PyTorch autograd threads can release their TLS after that point.
    (void)fe::detail::hipdnnBackend();
    return std::atexit([] {
      auto &lifetime = hipdnn_lifetime();
      std::lock_guard<std::mutex> lock(lifetime.mutex);
      lifetime.exiting = true;
    });
  }();
  if (exit_hook != 0) {
    (void)hipdnnDestroy(*handle);
    *handle = nullptr;
    NVTE_ERROR("Cannot register hipDNN shutdown callback");
  }
}

// Destroy the handle unless the hipDNN frontend is already shutting down.
void destroy_hipdnn_handle(hipdnnHandle_t handle) {
  if (handle != nullptr) {
    auto &lifetime = hipdnn_lifetime();
    std::lock_guard<std::mutex> lock(lifetime.mutex);
    if (!lifetime.exiting) {
      (void)hipdnnDestroy(handle);
    }
  }
}

using HipdnnHandles =
    transformer_engine::detail::HandleManager<hipdnnHandle_t, create_hipdnn_handle,
                                               destroy_hipdnn_handle>;

// Get the thread-local handle and attach it to the current stream.
hipdnnHandle_t hipdnn_handle(cudaStream_t stream) {
  auto handle = HipdnnHandles::Instance().GetHandle();
  NVTE_CHECK(hipdnnSetStream(handle, stream) == HIPDNN_STATUS_SUCCESS, "hipDNN stream setup failed");
  return handle;
}

struct SdpaConfig {
  size_t batch, heads, groups, sq, sk, dim_qk, dim_v;
  NVTE_QKV_Layout layout;
  NVTE_QKV_Format output_format;
  DType dtype;
  NVTE_Mask_Type mask;
  float scale;
  float dropout;
  NVTE_Bias_Type bias_type;
  size_t bias_batch = 0;
  size_t bias_heads = 0;
  SdpaWindow window{};
  PagedCache cache{};
  bool return_max_logit = false;

  Shape dense_stats_shape() const { return {batch, heads, sq, 1}; }

  Shape lse_shape(const Tensor *q) const {
    if (is_thd_query(layout)) return {q->data.shape[0], heads, 1};
    return dense_stats_shape();
  }
};

struct SdpaPlan {
  fe::graph::Graph graph;
  GraphTensor q, k, v, o, stats, dout, dq, dk, dv;
  GraphTensor lengths_q, lengths_kv;
  GraphTensor page_table_k, page_table_v;
  GraphTensor max_logit;
  GraphTensor offsets_q, offsets_kv;
  GraphTensor seed, offset;
  GraphTensor bias, dbias;
  int64_t workspace_size = 0;
  int64_t rng_workspace_offset = 0;
};

struct SdpaPlanDeleter {
  void operator()(SdpaPlan *plan) const {
    auto &lifetime = hipdnn_lifetime();
    std::lock_guard<std::mutex> lock(lifetime.mutex);
    if (!lifetime.exiting) {
      delete plan;
    }
  }
};
using SdpaPlanPtr = std::unique_ptr<SdpaPlan, SdpaPlanDeleter>;

std::vector<int64_t> values(const Extents &shape) {
  return {shape.begin(), shape.end()};
}

// Translate TE masks, windows, dropout and bias settings to hipDNN attributes.
template <typename Attributes>
void set_sdpa_options(Attributes &attr, const SdpaConfig &config, const SdpaPlan &plan) {
  const auto mask = config.mask;
  attr.set_attn_scale(config.scale);
  if (config.window.left >= 0) {
    const bool bottom_right = config.window.bottom_right || is_bottom_right_mask(mask);
    attr.set_diagonal_alignment(bottom_right ? fe::DiagonalAlignment::BOTTOM_RIGHT
                                             : fe::DiagonalAlignment::TOP_LEFT);
    // hipDNN counts the diagonal in its left bound. TE counts tokens to its left.
    attr.set_diagonal_band_left_bound(config.window.left + 1);
    attr.set_diagonal_band_right_bound(config.window.right);
  } else if (mask == NVTE_CAUSAL_MASK || mask == NVTE_PADDING_CAUSAL_MASK) {
    attr.set_causal_mask(true);
  } else if (is_bottom_right_mask(mask)) {
    attr.set_causal_mask_bottom_right(true);
  }
  if (uses_padding(mask)) {
    attr.set_padding_mask(true).set_cu_seq_len_q(plan.lengths_q).set_cu_seq_len_kv(plan.lengths_kv);
  }
  if (plan.seed) attr.set_dropout(config.dropout, plan.seed, plan.offset);
  if (plan.bias) attr.set_bias(plan.bias);
  if (config.bias_type == NVTE_ALIBI) attr.set_alibi_mask(true);
}

// Build or reuse the graph and execution plan for this attention configuration.
SdpaPlan &get_hipdnn_plan(const SdpaConfig &config, bool is_training, bool backward,
                         NVTE_QKV_Format do_format, NVTE_QKV_Layout grad_layout,
                         bool deterministic, hipdnnHandle_t handle, cudaStream_t stream) {
  using namespace transformer_engine::fused_attn;
  const auto &[b, h, hg, sq, sk, dim_qk, dim_v, layout, o_format, dtype, mask, scale, dropout,
               bias_type, bias_batch, bias_heads, window, cache, return_max_logit] = config;
  const auto key = std::make_tuple(handle, b, h, hg, sq, sk, dim_qk, dim_v, layout, o_format, dtype,
                                   mask, scale, dropout, bias_type, bias_batch, bias_heads,
                                   window.left, window.right,
                                   window.left >= 0 &&
                                       (window.bottom_right || is_bottom_right_mask(mask)),
                                   cache.num_pages, cache.page_size, cache.k_table_stride,
                                   cache.v_table_stride, return_max_logit, is_training, backward,
                                   do_format, grad_layout, deterministic);
  // Plans are per thread and device, like the native fused attention graphs.
  static thread_local std::map<std::decay_t<decltype(key)>, SdpaPlanPtr> plans;
  if (auto it = plans.find(key); it != plans.end()) {
    return *it->second;
  }
  NVTE_CHECK(!stream_is_capturing(stream),
             "hipDNN attention must build its execution plan before graph capture");

  SdpaPlanPtr plan(new SdpaPlan);
  auto &graph = plan->graph;
  const auto data_type = dtype == DType::kFloat16 ? fe::DataType::HALF : fe::DataType::BFLOAT16;
  graph.set_io_data_type(data_type)
      .set_intermediate_data_type(fe::DataType::FLOAT)
      .set_compute_data_type(fe::DataType::FLOAT);

  const Extents q_dims{static_cast<int64_t>(b), static_cast<int64_t>(h), static_cast<int64_t>(sq),
                       static_cast<int64_t>(dim_qk)};
  const bool paged = is_paged_cache(layout);
  const Extents k_dims{paged ? static_cast<int64_t>(cache.num_pages) : q_dims[0],
                       static_cast<int64_t>(hg),
                       static_cast<int64_t>(paged ? cache.page_size : sk), q_dims[3]};
  auto v_dims = k_dims;
  auto o_dims = q_dims;
  v_dims[3] = o_dims[3] = static_cast<int64_t>(dim_v);
  const Extents stats_dims{q_dims[0], q_dims[1], q_dims[2], 1};
  const Extents stats_strides{q_dims[1] * q_dims[2], q_dims[2], 1, 1};
  // hipDNN uses a 4D descriptor for packed [T, H, 1] LSE. Max stays dense.
  const Extents lse_strides =
      is_thd_query(layout) ? Extents{q_dims[1] * q_dims[2], 1, q_dims[1], 1} : stats_strides;
  Extents q_strides, k_strides, v_strides, o_strides;
  generateMatrixStridesWithLayout(b, h, hg, sq, sk, dim_qk, dim_v, q_strides.data(),
                                  k_strides.data(), v_strides.data(), layout);
  if (paged) {
    generateMatrixStridesWithFormat(cache.num_pages, hg, cache.page_size, dim_qk, k_strides.data(),
                                   NVTE_BHSD);
    generateMatrixStridesWithFormat(cache.num_pages, hg, cache.page_size, dim_v, v_strides.data(),
                                   NVTE_BHSD);
  }
  generateMatrixStridesWithFormat(b, h, sq, dim_v, o_strides.data(), o_format);
  const auto input = [&](const char *name, const Extents &dims, const Extents &strides,
                         fe::DataType type) {
    return graph.tensor(fe::graph::TensorAttributes()
                            .set_name(name)
                            .set_data_type(type)
                            .set_dim(values(dims))
                            .set_stride(values(strides)));
  };
  const auto output = [](const GraphTensor &tensor, const Extents &dims, const Extents &strides,
                         fe::DataType type) {
    tensor->set_output(true).set_data_type(type).set_dim(values(dims)).set_stride(values(strides));
  };
  plan->q = input("Q", q_dims, q_strides, data_type);
  plan->k = input("K", k_dims, k_strides, data_type);
  plan->v = input("V", v_dims, v_strides, data_type);
  if (uses_padding(mask)) {
    const Extents dims{q_dims[0] + 1, 1, 1, 1};
    const Extents strides{1, 1, 1, 1};
    const auto sequence_array = [&](const char *name) {
      auto tensor = input(name, dims, strides, fe::DataType::INT32);
      // A row sliced from a batch of cumulative lengths may only be int32-aligned.
      tensor->set_alignment(alignof(int32_t));
      return tensor;
    };
    plan->lengths_q = sequence_array("cu_seqlens_q");
    plan->lengths_kv = sequence_array("cu_seqlens_kv");
    if (is_thd_query(layout)) {
      plan->offsets_q = sequence_array("offsets_q");
    }
    if (nvte_get_kv_format(layout) == NVTE_THD) {
      plan->offsets_kv = sequence_array("offsets_kv");
    }
  }
  const auto set_offset = [](const GraphTensor &tensor, const GraphTensor &offset,
                             const Extents &strides) {
    if (offset) {
      tensor->set_ragged_offset(offset).set_ragged_offset_multiplier(strides[2]);
    }
  };
  set_offset(plan->q, plan->offsets_q, q_strides);
  set_offset(plan->k, plan->offsets_kv, k_strides);
  set_offset(plan->v, plan->offsets_kv, v_strides);
  if (dropout != 0) {
    const Extents scalar{1, 1, 1, 1};
    plan->seed = input("seed", scalar, scalar, fe::DataType::INT64);
    plan->offset = input("offset", scalar, scalar, fe::DataType::INT64);
  }
  if (bias_type == NVTE_POST_SCALE_BIAS) {
    const Extents dims{static_cast<int64_t>(bias_batch), static_cast<int64_t>(bias_heads),
                       q_dims[2], k_dims[2]};
    const Extents strides{dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1};
    plan->bias = input("bias", dims, strides, data_type);
    if (backward) {
      plan->dbias = graph.tensor(fe::graph::TensorAttributes().set_name("dBias"));
      output(plan->dbias, dims, strides, data_type);
    }
  }

  if (backward) {
    Extents do_strides, dq_strides, dk_strides, dv_strides;
    generateMatrixStridesWithFormat(b, h, sq, dim_v, do_strides.data(), do_format);
    generateMatrixStridesWithLayout(b, h, hg, sq, sk, dim_qk, dim_v, dq_strides.data(),
                                    dk_strides.data(), dv_strides.data(), grad_layout);
    plan->o = input("O", o_dims, o_strides, data_type);
    plan->dout = input("dO", o_dims, do_strides, data_type);
    set_offset(plan->o, plan->offsets_q, o_strides);
    set_offset(plan->dout, plan->offsets_q, do_strides);
    plan->stats = input("LSE", stats_dims, lse_strides, fe::DataType::FLOAT);
    set_offset(plan->stats, plan->offsets_q, lse_strides);
    fe::graph::SdpaBackwardAttributes attr;
    attr.set_deterministic_algorithm(deterministic);
    set_sdpa_options(attr, config, *plan);
    if (plan->dbias) attr.set_dbias(plan->dbias);
    auto [dq, dk, dv] =
        graph.sdpa_backward(plan->q, plan->k, plan->v, plan->o, plan->dout, plan->stats, attr);
    plan->dq = std::move(dq);
    plan->dk = std::move(dk);
    plan->dv = std::move(dv);
    output(plan->dq, q_dims, dq_strides, data_type);
    output(plan->dk, k_dims, dk_strides, data_type);
    output(plan->dv, v_dims, dv_strides, data_type);
    set_offset(plan->dq, plan->offsets_q, dq_strides);
    set_offset(plan->dk, plan->offsets_kv, dk_strides);
    set_offset(plan->dv, plan->offsets_kv, dv_strides);
  } else {
    fe::graph::SdpaAttributes attr;
    attr.set_generate_stats(is_training || return_max_logit);
    set_sdpa_options(attr, config, *plan);
    if (paged) {
      // A preallocated table can have more columns than this sequence needs.
      const Extents dims{q_dims[0], 1, static_cast<int64_t>(cache.required_pages(sk)), 1};
      const auto page_table = [&](const char *name, int64_t stride) {
        return input(name, dims, {stride, stride, 1, 1}, fe::DataType::INT32);
      };
      plan->page_table_k = page_table("page_table_k", cache.k_table_stride);
      plan->page_table_v = page_table("page_table_v", cache.v_table_stride);
      attr.set_paged_attention_k_table(plan->page_table_k)
          .set_paged_attention_v_table(plan->page_table_v)
          .set_paged_attention_max_seq_len_kv(static_cast<int32_t>(sk));
    }
    if (return_max_logit) {
      plan->max_logit = graph.tensor(fe::graph::TensorAttributes().set_name("Max"));
      output(plan->max_logit, stats_dims, stats_strides, fe::DataType::FLOAT);
      attr.set_logit_max(plan->max_logit);
    }
    auto [o, stats] = graph.sdpa(plan->q, plan->k, plan->v, attr);
    plan->o = std::move(o);
    plan->stats = std::move(stats);
    output(plan->o, o_dims, o_strides, data_type);
    set_offset(plan->o, plan->offsets_q, o_strides);
    if (plan->stats) {
      output(plan->stats, stats_dims, lse_strides, fe::DataType::FLOAT);
      set_offset(plan->stats, plan->offsets_q, lse_strides);
    }
  }

  check_hipdnn(graph.build(handle));
  check_hipdnn(graph.get_workspace_size(plan->workspace_size));
  NVTE_CHECK(plan->workspace_size >= 0, "Invalid hipDNN workspace size");
  if (plan->seed) {
    NVTE_CHECK(plan->workspace_size <= std::numeric_limits<int64_t>::max() - 3 * rng_alignment,
               "hipDNN dropout workspace is too large");
    plan->rng_workspace_offset =
        (plan->workspace_size + rng_alignment - 1) / rng_alignment * rng_alignment;
    plan->workspace_size = plan->rng_workspace_offset + 2 * rng_alignment;
  }
  return *plans.emplace(key, std::move(plan)).first->second;
}

// Validate a tensor rank and convert its shape to the requested TE layout.
AttentionShape tensor_shape(const Tensor *tensor, NVTE_QKV_Format format) {
  NVTE_CHECK(supported_format(format) && tensor->data.shape.size() == (format == NVTE_THD ? 3 : 4),
             "Tensor rank does not match the hipDNN attention layout");
  return {format, tensor->data.shape.data()};
}

// Validate a cumulative-length tensor and return its device pointer.
void *sequence_offsets(const SimpleTensor &data, size_t count) {
  NVTE_CHECK(
      data.dtype == DType::kInt32 && data.shape.size() == 1 && data.shape[0] == count && data.dptr,
      "hipDNN fused attention requires int32 cumulative sequence lengths of size B + 1");
  return data.dptr;
}

// Bind cumulative lengths and optional padded offsets to the graph inputs.
void bind_sdpa_lengths(std::unordered_map<GraphTensor, void *> &pack, const SdpaPlan &plan,
                       size_t batch, NVTETensor cu_seqlens_q, NVTETensor cu_seqlens_kv,
                       NVTETensor cu_seqlens_q_padded, NVTETensor cu_seqlens_kv_padded) {
  if (plan.lengths_q) {
    pack.emplace(plan.lengths_q,
                 sequence_offsets(convertNVTETensorCheck(cu_seqlens_q)->data, batch + 1));
    pack.emplace(plan.lengths_kv,
                 sequence_offsets(convertNVTETensorCheck(cu_seqlens_kv)->data, batch + 1));
  }
  if (plan.offsets_q) {
    const auto *padded_q = convertNVTETensor(cu_seqlens_q_padded);
    // THD uses token offsets for storage and cumulative lengths for masking.
    pack.emplace(plan.offsets_q, padded_q && padded_q->data.dptr
                                     ? sequence_offsets(padded_q->data, batch + 1)
                                     : pack.at(plan.lengths_q));
  }
  if (plan.offsets_kv) {
    const auto *padded_kv = convertNVTETensor(cu_seqlens_kv_padded);
    pack.emplace(plan.offsets_kv, padded_kv && padded_kv->data.dptr
                                      ? sequence_offsets(padded_kv->data, batch + 1)
                                      : pack.at(plan.lengths_kv));
  }
}

// Validate a paged KV table and return its tensor description.
const SimpleTensor &check_page_table(NVTETensor tensor, const SdpaConfig &config) {
  const auto &table = convertNVTETensorCheck(tensor)->data;
  NVTE_CHECK(table.dptr && table.dtype == DType::kInt32 && table.shape.size() == 2 &&
                 table.shape[0] >= config.batch &&
                 table.shape[1] >= config.cache.required_pages(config.sk) &&
                 table.shape[1] <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
             "hipDNN requires int32 page tables covering the KV cache");
  return table;
}

// Validate the saved Philox state used by dropout.
const int64_t *check_rng_state(NVTETensor rng_state, const char *message) {
  const auto &rng = convertNVTETensorCheck(rng_state)->data;
  NVTE_CHECK(rng.dtype == DType::kInt64 && rng.shape.size() == 1 && rng.shape[0] == 2 && rng.dptr,
             message);
  return static_cast<const int64_t *>(rng.dptr);
}

// Copy the Philox seed and offset into the aligned workspace expected by hipDNN.
void bind_sdpa_rng(std::unordered_map<GraphTensor, void *> &pack, const SdpaPlan &plan,
                   const int64_t *state, void *workspace, cudaStream_t stream) {
  // The backend requires each scalar pointer to be 16-byte aligned.
  auto *seed = static_cast<char *>(workspace) + plan.rng_workspace_offset;
  auto *offset = seed + rng_alignment;
  NVTE_CHECK_CUDA(hipMemcpyAsync(seed, state, sizeof(*state), hipMemcpyDeviceToDevice, stream));
  NVTE_CHECK_CUDA(
      hipMemcpyAsync(offset, state + 1, sizeof(*state), hipMemcpyDeviceToDevice, stream));
  pack.emplace(plan.seed, seed);
  pack.emplace(plan.offset, offset);
}

// Read the batch and head broadcast dimensions from an attention bias tensor.
void set_bias_shape(SdpaConfig &config, const SimpleTensor &bias) {
  NVTE_CHECK(bias.dptr && bias.dtype == config.dtype && bias.shape.size() == 4 &&
                 (bias.shape[0] == 1 || bias.shape[0] == config.batch) &&
                 (bias.shape[1] == 1 || bias.shape[1] == config.heads) &&
                 bias.shape[2] == config.sq && bias.shape[3] == config.sk,
             "hipDNN post-scale bias must match the attention dtype and score shape");
  config.bias_batch = bias.shape[0];
  config.bias_heads = bias.shape[1];
}

// Check that a ragged tensor can be addressed with hipDNN's int32 offsets.
bool ragged_span_fits_int32(size_t tokens, size_t heads, size_t head_dim) {
  constexpr size_t max_offset = std::numeric_limits<int32_t>::max();
  return heads == 0 || head_dim == 0 || tokens <= max_offset / heads / head_dim;
}

// Validate QKV tensors and collect the dimensions used to build the SDPA graph.
auto make_sdpa_config(const Tensor *q, const Tensor *k, const Tensor *v, NVTE_QKV_Layout layout,
                      NVTE_QKV_Format o_format, NVTE_Mask_Type mask, NVTE_Bias_Type bias_type,
                      float scale, float dropout, size_t max_seqlen_q, size_t max_seqlen_kv,
                      NVTETensor cu_seqlens_q) {
  const bool thd_q = is_thd_query(layout);
  const bool thd_kv = nvte_get_kv_format(layout) == NVTE_THD;
  const bool paged = is_paged_cache(layout);
  NVTE_CHECK(thd_q == (o_format == NVTE_THD) && std::isfinite(scale),
             "Unsupported layout or attention scale for hipDNN fused attention");
  const auto q_shape = tensor_shape(q, nvte_get_q_format(layout));
  const auto k_shape = tensor_shape(k, nvte_get_kv_format(layout));
  const auto v_shape = tensor_shape(v, nvte_get_kv_format(layout));
  NVTE_CHECK(q->data.dtype == k->data.dtype && q->data.dtype == v->data.dtype,
             "hipDNN fused attention requires Q, K, and V to have the same dtype");
  NVTE_CHECK(k_shape.b() == v_shape.b() &&
                 k_shape.s() == v_shape.s() && k_shape.t() == v_shape.t() &&
                 k_shape.h() == v_shape.h() && q_shape.d() == k_shape.d(),
             "Inconsistent Q, K, and V shapes for hipDNN fused attention");
  // The provider multiplies each int32 token offset by its tensor's token stride.
  const auto max_head_dim = std::max(q_shape.d(), v_shape.d());
  NVTE_CHECK((!thd_q || ragged_span_fits_int32(q_shape.t(), q_shape.h(), max_head_dim)) &&
                 (!thd_kv || ragged_span_fits_int32(k_shape.t(), k_shape.h(), max_head_dim)),
             "hipDNN fused attention requires THD element offsets within int32 range");
  const auto group = nvte_get_qkv_layout_group(layout);
  if (group == NVTE_3HD || group == NVTE_H3D) {
    NVTE_CHECK(
        q_shape.s() == k_shape.s() && q_shape.h() == k_shape.h() && q_shape.t() == k_shape.t(),
        "Packed QKV requires matching sequence lengths and head counts");
  }
  size_t batch = q_shape.b();
  if (thd_q) {
    const auto &lengths = convertNVTETensorCheck(cu_seqlens_q)->data;
    NVTE_CHECK(lengths.shape.size() == 1 && lengths.shape[0] > 1,
               "THD attention requires cumulative sequence lengths for a nonempty batch");
    batch = lengths.shape[0] - 1;
  }
  NVTE_CHECK(batch != 0 && (paged || thd_kv || k_shape.b() == batch),
             "Inconsistent Q and KV batch sizes for hipDNN fused attention");
  SdpaConfig config{batch,
                    q_shape.h(),
                    k_shape.h(),
                    thd_q ? max_seqlen_q : q_shape.s(),
                    (paged || thd_kv) ? max_seqlen_kv : k_shape.s(),
                    q_shape.d(),
                    v_shape.d(),
                    layout,
                    o_format,
                    q->data.dtype,
                    mask,
                    scale,
                    dropout,
                    bias_type};
  if (paged) config.cache = {k_shape.b(), k_shape.s()};
  return std::make_tuple(config, q_shape, k_shape);
}

// Validate an output or gradient tensor against the expected layout and shape.
void check_sdpa_tensor(const Tensor *tensor, NVTE_QKV_Format format, DType dtype,
                       const AttentionShape &ref, size_t dim) {
  const auto shape = tensor_shape(tensor, format);
  NVTE_CHECK(tensor->data.dtype == dtype && shape.b() == ref.b() && shape.h() == ref.h() &&
                 shape.s() == ref.s() && shape.t() == ref.t() && shape.d() == dim,
             "Inconsistent tensor shape or dtype for hipDNN fused attention");
}

// Return true while querying workspace and describe the required size.
bool request_workspace(SimpleTensor &workspace, int64_t bytes) {
  if (!workspace.dptr) {
    workspace.shape = {static_cast<size_t>(std::max<int64_t>(bytes, 1))};
    workspace.dtype = DType::kByte;
    return true;
  }
  NVTE_CHECK(workspace.dtype == DType::kByte && workspace.numel() >= static_cast<size_t>(bytes),
             "Insufficient workspace for hipDNN fused attention");
  return false;
}

// Validate an LSE or Max tensor returned through the auxiliary tensor pack.
const SimpleTensor &check_stats_tensor(NVTETensor tensor, const Shape &expected_shape) {
  const auto &stats = convertNVTETensorCheck(tensor)->data;
  NVTE_CHECK(stats.dtype == DType::kFloat32 && stats.shape == expected_shape && stats.dptr,
             "Invalid statistics tensor for hipDNN fused attention");
  return stats;
}

// References to the saved tensors needed by the backward graph.
struct BackwardAux {
  void *stats;
  const int64_t *rng;
  const SimpleTensor *bias;
};

// Read Stats, optional Max, RNG and bias from the forward auxiliary pack.
BackwardAux parse_backward_aux(const NVTETensorPack *aux, const SdpaConfig &config, const Tensor *q) {
  const bool has_bias = config.bias_type == NVTE_POST_SCALE_BIAS;
  const size_t aux_count = has_bias ? 3 : 2;
  NVTE_CHECK(aux && (aux->size == aux_count || aux->size == aux_count + 1),
             "Incorrect hipDNN attention auxiliary tensor count");
  // The public Python wrapper removes Max before backward. Direct callers may pass
  // the forward pack unchanged, with Max between Stats and RNG.
  size_t index = 1;
  if (aux->size == aux_count + 1) {
    check_stats_tensor(aux->tensors[index++], config.dense_stats_shape());
  }
  const auto *rng =
      check_rng_state(aux->tensors[index++], "Invalid RNG state for hipDNN fused attention backward");
  const auto *bias = has_bias ? &convertNVTETensorCheck(aux->tensors[index])->data : nullptr;
  return {check_stats_tensor(aux->tensors[0], config.lse_shape(q)).dptr, rng, bias};
}

}  // namespace

// Report whether hipDNN can handle the requested fused-attention configuration.
NVTE_Fused_Attn_Backend transformer_engine::fused_attn::get_hipdnn_fused_attn_backend(
    bool is_training, NVTEDType q_dtype, NVTEDType kv_dtype, NVTE_QKV_Layout qkv_layout,
    NVTE_Bias_Type bias_type, NVTE_Mask_Type attn_mask_type, NVTE_Softmax_Type softmax_type,
    float dropout, size_t num_attn_heads, size_t num_gqa_groups, size_t max_seqlen_q,
    size_t max_seqlen_kv, size_t head_dim_qk, size_t head_dim_v, int64_t window_size_left,
    int64_t window_size_right, bool return_max_logit, bool cuda_graph) {
  if (!hipdnn_supported_arch()) return NVTE_No_Backend;
  if (!is_training) dropout = 0;
  const SdpaWindow window{window_size_left, window_size_right};
  // Tensor-dependent bias and paged-cache details are checked when FusedAttention runs.
  if (hipdnn_supports(is_training, q_dtype, kv_dtype, qkv_layout, bias_type, attn_mask_type,
                      softmax_type, dropout, num_attn_heads, num_gqa_groups, max_seqlen_q,
                      max_seqlen_kv, head_dim_qk, head_dim_v, window, nullptr, return_max_logit)) {
    if (is_training && cuda_graph && is_thd_query(qkv_layout)) return NVTE_No_Backend;
    return NVTE_F16_arbitrary_seqlen;
  }
  return NVTE_No_Backend;
}

NVTE_Fused_Attn_Backend transformer_engine::fused_attn::get_hipdnn_fused_attn_backend_v2(
    NVTEFusedAttnConfig config, const char **message) {
  const auto &cfg = *get_fused_attn_config(config);
  if (!hipdnn_supported_arch()) {
    if (message != nullptr) *message = "hipDNN fused attention is supported only on gfx936";
    return NVTE_No_Backend;
  }
  const float dropout = cfg.is_training ? cfg.dropout : 0.0f;
  const SdpaWindow window{cfg.window_size_left, cfg.window_size_right,
                          cfg.bottom_right_diagonal};
  const bool supported = hipdnn_supports(
      cfg.is_training, cfg.qkv_dtype, cfg.qkv_dtype, cfg.qkv_layout, cfg.bias_type,
      cfg.attn_mask_type, cfg.softmax_type, dropout, cfg.num_attn_heads, cfg.num_gqa_groups,
      cfg.max_seqlen_q, cfg.max_seqlen_kv, cfg.head_dim_qk, cfg.head_dim_v, window, nullptr,
      cfg.return_max_logit);
  if (supported && !(cfg.is_training && cfg.cuda_graph && is_thd_query(cfg.qkv_layout))) {
    if (message != nullptr) *message = "";
    return NVTE_F16_arbitrary_seqlen;
  }
  if (message != nullptr) {
    *message = (cfg.is_training && cfg.cuda_graph && is_thd_query(cfg.qkv_layout))
                   ? "hipDNN THD attention does not support graph capture"
                   : "Unsupported configuration for hipDNN fused attention";
  }
  return NVTE_No_Backend;
}

extern "C" void nvte_hipdnn_fused_attn_fwd(const NVTETensor Q, const NVTETensor K, const NVTETensor V,
                         const NVTETensor Bias, const NVTETensor SoftmaxOffset, NVTETensor S,
                         NVTETensor O, NVTETensorPack *Aux_CTX_Tensors,
                         const NVTETensor cu_seqlens_q, const NVTETensor cu_seqlens_kv,
                         const NVTETensor cu_seqlens_q_padded,
                         const NVTETensor cu_seqlens_kv_padded, const NVTETensor page_table_k,
                         const NVTETensor page_table_v, const NVTETensor rng_state,
                         size_t max_seqlen_q, size_t max_seqlen_kv, bool is_training,
                         bool return_max_logit, bool cuda_graph, float attn_scale, float dropout,
                         NVTE_QKV_Layout qkv_layout, NVTE_QKV_Format o_format,
                         NVTE_QKV_Format qkv_scale_inv_format, NVTE_Bias_Type bias_type,
                         NVTE_Mask_Type attn_mask_type, NVTE_Softmax_Type softmax_type,
                         int64_t window_size_left, int64_t window_size_right,
                         bool bottom_right_diagonal, NVTETensor workspace,
                         bool compact_paged_cache, cudaStream_t stream) {
  NVTE_API_CALL(nvte_fused_attn_fwd);
  NVTE_CHECK(hipdnn_supported_arch(), "hipDNN fused attention is supported only on gfx936");
  const auto *q = convertNVTETensorCheck(Q), *k = convertNVTETensorCheck(K),
             *v = convertNVTETensorCheck(V), *o = convertNVTETensorCheck(O);
  if (!is_training) dropout = 0;
  auto [config, q_shape, k_shape] =
      make_sdpa_config(q, k, v, qkv_layout, o_format, attn_mask_type, bias_type, attn_scale,
                       dropout, max_seqlen_q, max_seqlen_kv, cu_seqlens_q);
  config.window = {window_size_left, window_size_right, bottom_right_diagonal};
  config.return_max_logit = return_max_logit;
  NVTE_CHECK(
      !unsupported_bottom_right_alibi_stats(bias_type, attn_mask_type, config.sq, config.sk,
                                            config.window, return_max_logit),
      "hipDNN does not support return_max_logit with bottom-right causal ALiBi");
  config.cache.head_major = compact_paged_cache;
  NVTE_CHECK(!(is_training && is_thd_query(qkv_layout) && (cuda_graph || stream_is_capturing(stream))),
             "hipDNN THD attention backward does not support graph capture");
  const auto dtype = static_cast<NVTEDType>(config.dtype);
  NVTE_CHECK(
      hipdnn_supports(is_training, dtype, dtype, qkv_layout, bias_type, attn_mask_type,
                      softmax_type, dropout, config.heads, config.groups, config.sq, config.sk,
                      config.dim_qk, config.dim_v, config.window, &config.cache, return_max_logit) &&
          max_seqlen_q >= config.sq && max_seqlen_kv >= config.sk,
      "Unsupported configuration for hipDNN fused attention forward");
  check_sdpa_tensor(o, o_format, config.dtype, q_shape, config.dim_v);
  const SimpleTensor *bias = nullptr;
  if (bias_type == NVTE_POST_SCALE_BIAS) {
    bias = &convertNVTETensorCheck(Bias)->data;
    set_bias_shape(config, *bias);
  }
  const SimpleTensor *k_table = nullptr, *v_table = nullptr;
  if (is_paged_cache(qkv_layout)) {
    k_table = &check_page_table(page_table_k, config);
    v_table = &check_page_table(page_table_v, config);
    config.cache.k_table_stride = static_cast<int64_t>(k_table->shape[1]);
    config.cache.v_table_stride = static_cast<int64_t>(v_table->shape[1]);
  }
  auto handle = hipdnn_handle(stream);
  auto &plan =
      get_hipdnn_plan(config, is_training, false, o_format, qkv_layout, false, handle, stream);
  auto &wk = convertNVTETensorCheck(workspace)->data;
  if (request_workspace(wk, plan.workspace_size)) {
    NVTE_CHECK(Aux_CTX_Tensors, "Missing fused attention auxiliary tensor pack");
    size_t index = 0;
    const auto add_stats = [&](const Shape &shape) {
      auto &stats = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[index++])->data;
      stats.dptr = nullptr;
      stats.shape = shape;
      stats.dtype = DType::kFloat32;
    };
    if (plan.stats) add_stats(config.lse_shape(q));
    if (plan.max_logit) add_stats(config.dense_stats_shape());
    if (is_training) {
      convertNVTETensorCheck(Aux_CTX_Tensors->tensors[index++])->data =
          {nullptr, {2}, DType::kInt64};
      if (bias) convertNVTETensorCheck(Aux_CTX_Tensors->tensors[index++])->data = *bias;
    }
    Aux_CTX_Tensors->size = index;
    return;
  }

  std::unordered_map<GraphTensor, void *> pack{
      {plan.q, q->data.dptr}, {plan.k, k->data.dptr}, {plan.v, v->data.dptr}, {plan.o, o->data.dptr}};
  bind_sdpa_lengths(pack, plan, config.batch, cu_seqlens_q, cu_seqlens_kv, cu_seqlens_q_padded,
                    cu_seqlens_kv_padded);
  if (plan.seed) {
    const auto *state =
        check_rng_state(rng_state, "hipDNN dropout requires an int64 seed and offset");
    bind_sdpa_rng(pack, plan, state, wk.dptr, stream);
  }
  if (bias) pack.emplace(plan.bias, bias->dptr);
  if (plan.page_table_k) {
    pack.emplace(plan.page_table_k, k_table->dptr);
    pack.emplace(plan.page_table_v, v_table->dptr);
  }
  if (plan.stats) {
    const size_t expected_size = (return_max_logit ? 2 : 1) + (is_training ? (bias ? 2 : 1) : 0);
    NVTE_CHECK(Aux_CTX_Tensors && Aux_CTX_Tensors->size == expected_size,
               "Incorrect hipDNN attention auxiliary tensor count");
    size_t index = 0;
    pack.emplace(plan.stats,
                 check_stats_tensor(Aux_CTX_Tensors->tensors[index++], config.lse_shape(q)).dptr);
    if (plan.max_logit) {
      pack.emplace(
          plan.max_logit,
          check_stats_tensor(Aux_CTX_Tensors->tensors[index++], config.dense_stats_shape()).dptr);
    }
    if (is_training) {
      convertNVTETensorCheck(Aux_CTX_Tensors->tensors[index])->data.dptr =
          convertNVTETensorCheck(rng_state)->data.dptr;
    }
  }
  check_hipdnn(plan.graph.execute(handle, pack, wk.dptr));
}

// Build the backward plan, bind saved statistics and gradients, and execute hipDNN SDPA.
void transformer_engine::fused_attn::hipdnn_fused_attn_bwd(
    const NVTETensor Q, const NVTETensor K, const NVTETensor V, const NVTETensor O,
    const NVTETensor dO, const NVTETensorPack *Aux_CTX_Tensors, NVTETensor dQ, NVTETensor dK,
    NVTETensor dV, NVTETensor dBias, const NVTETensor cu_seqlens_q, const NVTETensor cu_seqlens_kv,
    const NVTETensor cu_seqlens_q_padded, const NVTETensor cu_seqlens_kv_padded, size_t max_seqlen_q,
    size_t max_seqlen_kv, float attn_scale, float dropout, NVTE_QKV_Layout qkv_layout,
    NVTE_QKV_Format o_format, NVTE_QKV_Format do_format, NVTE_QKV_Layout dqkv_layout,
    NVTE_Bias_Type bias_type, NVTE_Mask_Type attn_mask_type, NVTE_Softmax_Type softmax_type,
    int64_t window_size_left, int64_t window_size_right, bool bottom_right_diagonal,
    bool deterministic, bool cuda_graph, NVTETensor workspace, cudaStream_t stream) {
  NVTE_API_CALL(nvte_fused_attn_bwd);
  NVTE_CHECK(hipdnn_supported_arch(), "hipDNN fused attention is supported only on gfx936");
  const auto *q = convertNVTETensorCheck(Q), *k = convertNVTETensorCheck(K),
             *v = convertNVTETensorCheck(V), *o = convertNVTETensorCheck(O),
             *dout = convertNVTETensorCheck(dO);
  const auto *dq = convertNVTETensorCheck(dQ), *dk = convertNVTETensorCheck(dK),
             *dv = convertNVTETensorCheck(dV);
  auto [config, q_shape, k_shape] =
      make_sdpa_config(q, k, v, qkv_layout, o_format, attn_mask_type, bias_type, attn_scale,
                       dropout, max_seqlen_q, max_seqlen_kv, cu_seqlens_q);
  config.window = {window_size_left, window_size_right, bottom_right_diagonal};
  NVTE_CHECK(!(is_thd_query(qkv_layout) && (cuda_graph || stream_is_capturing(stream))),
             "hipDNN THD attention backward does not support graph capture");
  const auto dtype = static_cast<NVTEDType>(config.dtype);
  NVTE_CHECK(
      hipdnn_supports(true, dtype, dtype, qkv_layout, bias_type, attn_mask_type, softmax_type,
                      dropout, config.heads, config.groups, config.sq, config.sk, config.dim_qk,
                      config.dim_v, config.window, &config.cache) &&
          max_seqlen_q >= config.sq && max_seqlen_kv >= config.sk &&
          supported_layout(dqkv_layout) && !is_paged_cache(dqkv_layout) &&
          is_thd_query(qkv_layout) == is_thd_query(dqkv_layout) &&
          (nvte_get_kv_format(qkv_layout) == NVTE_THD) ==
              (nvte_get_kv_format(dqkv_layout) == NVTE_THD) &&
          (o_format == NVTE_THD) == (do_format == NVTE_THD) &&
          supports_head_dims(dqkv_layout, config.dim_qk, config.dim_v),
      "Unsupported configuration for hipDNN fused attention backward");
  const auto [stats, rng, bias] = parse_backward_aux(Aux_CTX_Tensors, config, q);
  const SimpleTensor *dbias = nullptr;
  if (bias) {
    dbias = &convertNVTETensorCheck(dBias)->data;
    set_bias_shape(config, *bias);
    NVTE_CHECK(dbias->dptr && dbias->shape == bias->shape && dbias->dtype == bias->dtype,
               "hipDNN dBias must match the bias shape and dtype");
  }
  check_sdpa_tensor(o, o_format, config.dtype, q_shape, config.dim_v);
  check_sdpa_tensor(dout, do_format, config.dtype, q_shape, config.dim_v);
  check_sdpa_tensor(dq, nvte_get_q_format(dqkv_layout), config.dtype, q_shape, config.dim_qk);
  check_sdpa_tensor(dk, nvte_get_kv_format(dqkv_layout), config.dtype, k_shape, config.dim_qk);
  check_sdpa_tensor(dv, nvte_get_kv_format(dqkv_layout), config.dtype, k_shape, config.dim_v);
  const auto grad_group = nvte_get_qkv_layout_group(dqkv_layout);
  if (grad_group == NVTE_3HD || grad_group == NVTE_H3D) {
    NVTE_CHECK(config.sq == config.sk && config.heads == config.groups,
               "Packed dQKV requires matching sequence lengths and head counts");
  }
  auto handle = hipdnn_handle(stream);
  auto &plan =
      get_hipdnn_plan(config, true, true, do_format, dqkv_layout, deterministic, handle, stream);
  auto &wk = convertNVTETensorCheck(workspace)->data;
  if (request_workspace(wk, plan.workspace_size)) {
    return;
  }

  std::unordered_map<GraphTensor, void *> pack{
      {plan.q, q->data.dptr}, {plan.k, k->data.dptr}, {plan.v, v->data.dptr},
      {plan.o, o->data.dptr}, {plan.stats, stats}, {plan.dout, dout->data.dptr},
      {plan.dq, dq->data.dptr}, {plan.dk, dk->data.dptr}, {plan.dv, dv->data.dptr}};
  bind_sdpa_lengths(pack, plan, config.batch, cu_seqlens_q, cu_seqlens_kv, cu_seqlens_q_padded,
                    cu_seqlens_kv_padded);
  if (plan.seed) bind_sdpa_rng(pack, plan, rng, wk.dptr, stream);
  if (bias) {
    pack.emplace(plan.bias, bias->dptr);
    pack.emplace(plan.dbias, dbias->dptr);
  }
  check_hipdnn(plan.graph.execute(handle, pack, wk.dptr));
}

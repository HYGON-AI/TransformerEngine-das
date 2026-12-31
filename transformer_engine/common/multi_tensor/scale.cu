/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 *
 * Modified by Hygon Information Technology Co., Ltd., 2026.
 ************************************************************************/

#include <assert.h>
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#endif
#include <cuda_fp8.h>
// Stringstream is a big hammer, but I want to rely on operator<< for dtype.
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/transformer_engine.h>

#include <iostream>
#include <sstream>

#include "../utils.cuh"
#include "multi_tensor_apply.cuh"

namespace transformer_engine {
namespace multi_tensor_scale {

#define BLOCK_SIZE 512
#define ILP 4

template <typename T>
__device__ __forceinline__ bool is_aligned(T *p) {
  return ((uint64_t)p) % (ILP * sizeof(T)) == 0;
}

template <int Width = ILP, typename T>
__device__ __forceinline__ void load_store(T *dst, T *src, int dst_offset, int src_offset) {
  typedef typename std::aligned_storage<Width * sizeof(T), Width * alignof(T)>::type LT;
  ((LT *)dst)[dst_offset] = ((LT *)src)[src_offset];  // NOLINT(*)
}

__device__ __forceinline__ float get_scale_value(float scale) { return scale; }

__device__ __forceinline__ float get_scale_value(const float *scale_ptr) { return *scale_ptr; }

#ifdef __HIP_PLATFORM_AMD__
// Rotate by whole rounds so in-place updates still visit each element exactly once.
template <int Width, typename In, typename Out>
__device__ __forceinline__ bool scale_aligned_pairs(In *in, Out *out, float scale, int chunk_size,
                                                    int chunk_idx) {
  const int vectors = chunk_size / Width;
  const int phase = (chunk_idx & (vectors / BLOCK_SIZE - 1)) * BLOCK_SIZE;
  bool finite = true;
  for (int i = threadIdx.x; i < vectors; i += 2 * BLOCK_SIZE) {
    const int first = (phase + i) & (vectors - 1);
    const int second = (phase + i + BLOCK_SIZE) & (vectors - 1);
    alignas(Width * sizeof(In)) In x[2][Width];
    load_store<Width>(x[0], in, 0, first);
    load_store<Width>(x[1], in, 0, second);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      alignas(Width * sizeof(Out)) Out y[Width];
#pragma unroll
      for (int k = 0; k < Width; ++k) {
        const float value = static_cast<float>(x[j][k]);
        y[k] = value * scale;
        finite = finite && isfinite(value);
      }
      load_store<Width>(out, y, j == 0 ? first : second, 0);
    }
  }
  return finite;
}

template <typename In, typename Out>
struct AlignedScaleFunctor {
  template <typename Scale>
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *flag,
                                             TensorListMetadata<2> &tl, Scale scale) {
    constexpr int width = sizeof(In) == 2 && sizeof(Out) == 2 ? 8 : ILP;
    const int tensor = tl.block_to_tensor[blockIdx.x];
    const int chunk = tl.block_to_chunk[blockIdx.x];
    const int64_t offset = chunk * chunk_size;
    auto *in = static_cast<In *>(tl.addresses[0][tensor]) + offset;
    auto *out = static_cast<Out *>(tl.addresses[1][tensor]) + offset;
    if (!scale_aligned_pairs<width>(in, out, get_scale_value(scale), chunk_size, chunk)) *flag = 1;
  }
};

template <typename In, typename Out>
bool can_scale_aligned(int chunk_size, const std::vector<std::vector<Tensor *>> &lists) {
  constexpr int width = sizeof(In) == 2 && sizeof(Out) == 2 ? 8 : ILP;
  if (chunk_size < 2 * BLOCK_SIZE * width || (chunk_size & (chunk_size - 1)) != 0) return false;
  for (size_t i = 0; i < lists[0].size(); ++i) {
    if (lists[0][i]->numel() % chunk_size != 0 ||
        reinterpret_cast<uintptr_t>(lists[0][i]->data.dptr) % (width * sizeof(In)) != 0 ||
        reinterpret_cast<uintptr_t>(lists[1][i]->data.dptr) % (width * sizeof(Out)) != 0) {
      return false;
    }
  }
  return true;
}
#endif

template <typename in_t, typename out_t, typename scale_t>
__device__ __forceinline__ void scale_chunk(int64_t chunk_size, volatile int *is_infinite_gmem,
                                            TensorListMetadata<2> &tl, scale_t scale_arg) {
  // I'd like this kernel to propagate infs/nans.
  // if(*noop_gmem == 1)
  //   return;
  const float scale = get_scale_value(scale_arg);
  int tensor_loc = tl.block_to_tensor[blockIdx.x];
  int chunk_idx = tl.block_to_chunk[blockIdx.x];
  int64_t n = tl.sizes[tensor_loc];

  in_t *in = reinterpret_cast<in_t *>(tl.addresses[0][tensor_loc]);
  in += chunk_idx * chunk_size;

  out_t *out = reinterpret_cast<out_t *>(tl.addresses[1][tensor_loc]);
  out += chunk_idx * chunk_size;

  n -= chunk_idx * chunk_size;

  bool finite = true;
  in_t r_in[ILP];
  out_t r_out[ILP];

  // to make things simple, we put aligned case in a different code path
  if (n % ILP == 0 && chunk_size % ILP == 0 && is_aligned(in) && is_aligned(out)) {
    for (int i_start = threadIdx.x; i_start * ILP < n && i_start * ILP < chunk_size;
         i_start += blockDim.x) {
      // load
      load_store(r_in, in, 0, i_start);
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        r_out[ii] = static_cast<float>(r_in[ii]) * scale;
        finite = finite && isfinite(static_cast<float>(r_in[ii]));
      }
      // store
      load_store(out, r_out, i_start, 0);
    }
  } else {
    // Non-divergent exit condition for __syncthreads, not necessary here
    for (int i_start = 0; i_start < n && i_start < chunk_size; i_start += blockDim.x * ILP) {
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        r_in[ii] = 0.f;
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) r_in[ii] = in[i];
      }
      // From a pure memory dependency perspective, there's likely no point unrolling
      // the write loop, since writes just fire off once their LDGs arrive.
      // Put another way, the STGs are dependent on the LDGs, but not on each other.
      // There is still compute ILP benefit from unrolling the loop though.
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        r_out[ii] = static_cast<float>(r_in[ii]) * scale;
        finite = finite && isfinite(static_cast<float>(r_in[ii]));
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) out[i] = r_out[ii];
      }
    }
  }
  if (!finite) *is_infinite_gmem = 1;  // Blindly fire off a write.  These will race but that's ok.
}

template <typename in_t, typename out_t>
struct ScaleFunctor {
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *is_infinite_gmem,
                                             TensorListMetadata<2> &tl,  // NOLINT(*)
                                             float scale) {
    scale_chunk<in_t, out_t>(chunk_size, is_infinite_gmem, tl, scale);
  }
};

template <typename in_t, typename out_t>
struct ScalePtrFunctor {
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *is_infinite_gmem,
                                             TensorListMetadata<2> &tl,  // NOLINT(*)
                                             float *scale_ptr) {
    scale_chunk<in_t, out_t>(chunk_size, is_infinite_gmem, tl, scale_ptr);
  }
};

template <typename In, typename Out, typename Functor, typename Scale>
void launch_scale(int chunk_size, const Tensor &flag,
                  const std::vector<std::vector<Tensor *>> &lists, Functor fallback,
                  cudaStream_t stream, Scale scale) {
#ifdef __HIP_PLATFORM_AMD__
  if (can_scale_aligned<In, Out>(chunk_size, lists)) {
    multi_tensor_apply<BLOCK_SIZE, 2>(chunk_size, flag, lists, AlignedScaleFunctor<In, Out>(),
                                      stream, scale);
    return;
  }
#endif
  multi_tensor_apply<BLOCK_SIZE, 2>(chunk_size, flag, lists, fallback, stream, scale);
}

void multi_tensor_scale_cuda(int chunk_size, Tensor is_infinite,
                             std::vector<std::vector<Tensor *>> tensor_lists, float scale,
                             cudaStream_t stream) {
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      tensor_lists[0][0]->dtype(), p_in_type,
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          tensor_lists[1][0]->dtype(), g_in_type,
          launch_scale<p_in_type, g_in_type>(chunk_size, is_infinite, tensor_lists,
                                             ScaleFunctor<p_in_type, g_in_type>(), stream, scale);))
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void multi_tensor_scale_tensor_cuda(int chunk_size, Tensor is_infinite,
                                    std::vector<std::vector<Tensor *>> tensor_lists, float *scale,
                                    cudaStream_t stream) {
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      tensor_lists[0][0]->dtype(), p_in_type,
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          tensor_lists[1][0]->dtype(), g_in_type,
          launch_scale<p_in_type, g_in_type>(chunk_size, is_infinite, tensor_lists,
                                             ScalePtrFunctor<p_in_type, g_in_type>(), stream,
                                             scale);))
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace multi_tensor_scale
}  // namespace transformer_engine

void nvte_multi_tensor_scale_cuda(int chunk_size, NVTETensor is_infinite, NVTETensor **tensor_lists,
                                  const size_t num_tensor_lists, const size_t num_tensors_per_list,
                                  float scale, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_scale_cuda);
  using namespace transformer_engine;

  multi_tensor_scale::multi_tensor_scale_cuda(
      chunk_size, *convertNVTETensorCheck(is_infinite),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list), scale, stream);
}

void nvte_multi_tensor_scale_tensor_cuda(int chunk_size, NVTETensor is_infinite,
                                         NVTETensor **tensor_lists, const size_t num_tensor_lists,
                                         const size_t num_tensors_per_list, NVTETensor scale,
                                         cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_scale_tensor_cuda);
  using namespace transformer_engine;

  Tensor *scale_tensor = convertNVTETensorCheck(scale);
  multi_tensor_scale::multi_tensor_scale_tensor_cuda(
      chunk_size, *convertNVTETensorCheck(is_infinite),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      reinterpret_cast<float *>(scale_tensor->data.dptr), stream);
}

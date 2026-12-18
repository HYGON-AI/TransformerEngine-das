/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../extensions.h"

#ifdef NVTE_ENABLE_NVSHMEM
#ifndef USE_ROCM
#include <nvshmem.h>
#include <nvshmemx.h>
#else
#include <rocshmem/rocshmem.hpp>
#include <c10/cuda/CUDAGuard.h>

#include <atomic>
#include <limits>
#include <optional>
#include <mutex>
#endif
#include <c10/cuda/CUDAStream.h>
#include <nvshmem_api/nvshmem_waitkernel.h>
#endif

#include <cuda.h>
#include <cuda_fp8.h>
#include <torch/cuda.h>
#include <torch/extension.h>

namespace transformer_engine::pytorch {

#if defined(NVTE_ENABLE_NVSHMEM) && defined(USE_ROCM)
namespace {

std::mutex rocshmem_mutex;
int rocshmem_device = -1;
std::atomic<size_t> live_rocshmem_allocations{0};
std::optional<rocshmem::rocshmem_ctx_t> host_reduce_ctx;

void free_rocshmem_tensor(void *ptr) {
  const c10::cuda::CUDAGuard guard(c10::Device(at::kCUDA, rocshmem_device));
  rocshmem::rocshmem_free(ptr);
  --live_rocshmem_allocations;
}

void check_rocshmem_device() {
  NVTE_CHECK(rocshmem_device >= 0, "Call init_nvshmem_backend before using rocSHMEM");
  NVTE_CHECK(rocshmem_device == c10::cuda::current_device(),
             "rocSHMEM must use the device selected by init_nvshmem_backend");
}

void check_rocshmem_tensor(const torch::Tensor &tensor) {
  NVTE_CHECK(tensor.is_cuda() && tensor.get_device() == rocshmem_device && tensor.is_contiguous(),
             "rocSHMEM requires a contiguous tensor on the initialized device");
}

void check_symmetric_buffer(const at::Tensor &tensor) {
  check_rocshmem_tensor(tensor);
  NVTE_CHECK(tensor.numel() > 0 && tensor.storage().data_ptr().get_deleter() == free_rocshmem_tensor,
             "Expected a nonempty symmetric buffer from create_nvshmem_tensor");
}

void check_rocshmem_signal(const torch::Tensor &signal) {
  check_symmetric_buffer(signal);
  NVTE_CHECK(signal.numel() == 1 && signal.element_size() == sizeof(uint64_t),
             "rocSHMEM requires a single 64-bit signal");
}

}  // namespace
#endif

void init_nvshmem_backend(c10d::ProcessGroup *process_group) {
#ifdef NVTE_ENABLE_NVSHMEM
#ifndef USE_ROCM
  nvshmemx_init_attr_t attr = {};
  nvshmemx_uniqueid_t id = {};

  int my_rank = process_group->getRank();
  int num_ranks = process_group->getSize();
  if (my_rank == 0) {
    nvshmemx_get_uniqueid(&id);
  }

  auto backend_is_nccl = (process_group->getBackendType() == c10d::ProcessGroup::BackendType::NCCL);
  NVTE_CHECK(backend_is_nccl, "Currently only support NCCL boostrap for NVSHMEM");
  auto datatensor =
      torch::from_blob(reinterpret_cast<void *>(&id),
                       {static_cast<int64_t>(sizeof(nvshmemx_uniqueid_t) / sizeof(uint8_t))},
                       at::device(torch::kCPU).dtype(torch::kUInt8));
  auto datatmp = (backend_is_nccl) ? datatensor.cuda() : datatensor;

  c10d::BroadcastOptions bcast_opts;
  bcast_opts.rootRank = 0;
  std::vector<torch::Tensor> datachunk = {datatmp};
  auto work = process_group->broadcast(datachunk, bcast_opts);
  work->wait();

  if (backend_is_nccl) {
    datatensor.copy_(datatmp.cpu());
    datatmp = torch::Tensor();
  }

  nvshmemx_set_attr_uniqueid_args(my_rank, num_ranks, &id, &attr);
  nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

  NVTE_CHECK(my_rank == nvshmem_my_pe(), "my_rank: ", my_rank,
             " != nvshmem_my_pe(): ", nvshmem_my_pe());
  NVTE_CHECK(num_ranks == nvshmem_n_pes(), "num_ranks: ", num_ranks,
             " != nvshmem_n_pes(): ", nvshmem_n_pes());
#else
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  NVTE_CHECK(rocshmem_device < 0, "rocSHMEM is already initialized");
  NVTE_CHECK(process_group != nullptr &&
                 process_group->getBackendType() == c10d::ProcessGroup::BackendType::NCCL,
             "rocSHMEM requires an RCCL process group");
  const int device = c10::cuda::current_device();
  const int rank = process_group->getRank();
  const int size = process_group->getSize();
  rocshmem::rocshmem_init_attr_t attr{};
  rocshmem::rocshmem_uniqueid_t id{};
  if (rank == 0) {
    NVTE_CHECK(rocshmem::rocshmem_get_uniqueid(&id) == 0, "rocshmem_get_uniqueid failed");
  }
  auto bytes = torch::from_blob(&id, {sizeof(id)}, at::device(torch::kCPU).dtype(torch::kUInt8));
  std::vector<torch::Tensor> bootstrap{bytes.cuda()};
  c10d::BroadcastOptions options;
  options.rootRank = 0;
  process_group->broadcast(bootstrap, options)->wait();
  bytes.copy_(bootstrap.front().cpu());
  NVTE_CHECK(rocshmem::rocshmem_set_attr_uniqueid_args(rank, size, &id, &attr) == 0,
             "rocshmem_set_attr_uniqueid_args failed");
  NVTE_CHECK(rocshmem::rocshmem_init_attr(rocshmem::ROCSHMEM_INIT_WITH_UNIQUEID, &attr) == 0,
             "rocshmem_init_attr failed");
  if (rank != rocshmem::rocshmem_my_pe() || size != rocshmem::rocshmem_n_pes()) {
    rocshmem::rocshmem_finalize();
    NVTE_ERROR("rocSHMEM rank and size must match the RCCL process group");
  }
  rocshmem_device = device;
#endif
#else
  NVTE_ERROR("Internal TE error: init_nvshmem_backend cannot be initialized with valid PyTorch ",
             "distributed process groups when TE is compiled with NVTE_ENABLE_NVSHMEM=1!");
#endif
}

void nvshmem_wait_on_current_stream(torch::Tensor signal, const std::string &wait_kind) {
#ifdef NVTE_ENABLE_NVSHMEM
#ifdef USE_ROCM
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  check_rocshmem_device();
  check_rocshmem_signal(signal);
#endif
  uint64_t *sig_addr = reinterpret_cast<uint64_t *>(signal.data_ptr());
  cudaStream_t cur_stream = (cudaStream_t)at::cuda::getCurrentCUDAStream();

  WaitKind wait_kind_enum = WaitKind::STREAM_WAIT;

  if (wait_kind == "kernel") {
    wait_kind_enum = WaitKind::KERNEL_WAIT;
  } else if (wait_kind == "nvshmem") {
    wait_kind_enum = WaitKind::NVSHMEM_WAIT;
  } else if (wait_kind == "stream") {
    wait_kind_enum = WaitKind::STREAM_WAIT;
  } else {
    NVTE_ERROR("Invalid wait kind: ", wait_kind);
  }
  nvshmem_wait_on_stream(sig_addr, wait_kind_enum, cur_stream);

#else
  NVTE_ERROR(
      "Internal TE error: nvshmem_wait_on_current_stream cannot be initialized with valid PyTorch ",
      "distributed process groups when TE is compiled with NVTE_ENABLE_NVSHMEM=1!");
#endif
}

torch::Tensor create_nvshmem_tensor(const std::vector<int64_t> &shape, c10::ScalarType dtype) {
#ifdef NVTE_ENABLE_NVSHMEM
#ifndef USE_ROCM
  auto option_gpu =
      at::TensorOptions().dtype(dtype).device(at::kCUDA).device_index(c10::cuda::current_device());
  auto size = torch::elementSize(dtype) *
              std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>());
  return at::from_blob(
      nvshmem_malloc(size), shape, [](void *ptr) { nvshmem_free(ptr); }, option_gpu);
#else
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  check_rocshmem_device();
  size_t bytes = c10::elementSize(dtype);
  for (const int64_t dim : shape) {
    NVTE_CHECK(dim > 0 && static_cast<size_t>(dim) <= std::numeric_limits<size_t>::max() / bytes,
               "Invalid symmetric tensor shape");
    bytes *= static_cast<size_t>(dim);
  }
  void *ptr = rocshmem::rocshmem_malloc(bytes);
  NVTE_CHECK(ptr != nullptr, "rocshmem_malloc failed for ", bytes, " bytes");
  const auto device = c10::Device(at::kCUDA, rocshmem_device);
  ++live_rocshmem_allocations;
  // Symmetric allocation and release must be collective and in matching order across ranks.
  // The caller must complete communication before dropping the last reference on each rank.
  // A named storage deleter also identifies symmetric allocations through tensor views.
  return at::for_blob(ptr, shape)
      .context(ptr, free_rocshmem_tensor)
      .options(at::TensorOptions().dtype(dtype).device(device))
      .make_tensor();
#endif
#else
  NVTE_ERROR("Internal TE error: create_nvshmem_tensor cannot be initialized with valid PyTorch ",
             "distributed process groups when TE is compiled with NVTE_ENABLE_NVSHMEM=1!");
#endif
}

void nvshmem_send_on_current_stream(torch::Tensor src, torch::Tensor dst, int peer,
                                    torch::Tensor signal) {
#ifdef NVTE_ENABLE_NVSHMEM
#ifndef USE_ROCM
  void *src_ptr = reinterpret_cast<void *>(src.data_ptr());
  void *dst_ptr = reinterpret_cast<void *>(dst.data_ptr());
  uint64_t *sig_addr = reinterpret_cast<uint64_t *>(signal.data_ptr());
  auto nelement = src.numel() * src.element_size();
  uint64_t sigval = 1;
  at::cuda::CUDAStream cur_stream = at::cuda::getCurrentCUDAStream();

  nvshmemx_putmem_signal_on_stream(dst_ptr, src_ptr, nelement, sig_addr, sigval, NVSHMEM_SIGNAL_SET,
                                   peer, (cudaStream_t)cur_stream);
#else
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  check_rocshmem_device();
  check_rocshmem_tensor(src);
  check_symmetric_buffer(dst);
  check_rocshmem_signal(signal);
  NVTE_CHECK(!dst.is_alias_of(signal), "Destination and signal must use separate allocations");
  const auto bytes = src.nbytes();
  NVTE_CHECK(bytes <= dst.nbytes(), "rocSHMEM destination is smaller than the source");
  NVTE_CHECK(peer >= 0 && peer < rocshmem::rocshmem_n_pes(), "Invalid rocSHMEM peer: ", peer);
  rocshmem::rocshmem_putmem_signal_on_stream(
      dst.data_ptr(), src.data_ptr(), bytes, reinterpret_cast<uint64_t *>(signal.data_ptr()), 1,
      rocshmem::ROCSHMEM_SIGNAL_SET, peer, at::cuda::getCurrentCUDAStream());
#endif
#else
  NVTE_ERROR(
      "Internal TE error: nvshmem_send_on_current_stream cannot be initialized with valid PyTorch ",
      "distributed process groups when TE is compiled with NVTE_ENABLE_NVSHMEM=1!");
#endif
}

#if defined(NVTE_ENABLE_NVSHMEM) && defined(USE_ROCM)
namespace {

int check_collective_buffers(const at::Tensor &src, const at::Tensor &dst) {
  check_rocshmem_device();
  check_symmetric_buffer(src);
  check_symmetric_buffer(dst);
  NVTE_CHECK(src.scalar_type() == dst.scalar_type(), "Collective buffer dtypes must match");
  NVTE_CHECK(!src.is_alias_of(dst), "Collective buffers require separate allocations");
  const int pes = rocshmem::rocshmem_n_pes();
  NVTE_CHECK(pes > 0, "Invalid rocSHMEM team size");
  return pes;
}

int fp32_receive_count(const at::Tensor &dst) {
  NVTE_CHECK(dst.scalar_type() == at::kFloat && dst.numel() <= std::numeric_limits<int>::max(),
             "rocSHMEM SUM requires FP32 and a receive count that fits int");
  return static_cast<int>(dst.numel());
}

}  // namespace

void rocshmem_alltoall_on_current_stream(const at::Tensor &src, const at::Tensor &dst) {
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  const int pes = check_collective_buffers(src, dst);
  NVTE_CHECK(src.nbytes() == dst.nbytes() && src.nbytes() % pes == 0,
             "All-to-All requires equal buffers divisible into per-PE byte blocks");
  rocshmem::rocshmem_alltoallmem_on_stream(rocshmem::ROCSHMEM_TEAM_WORLD, dst.data_ptr(),
                                           src.data_ptr(), src.nbytes() / pes,
                                           at::cuda::getCurrentCUDAStream());
}

void rocshmem_broadcast_on_current_stream(const at::Tensor &src, const at::Tensor &dst, int root) {
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  const int pes = check_collective_buffers(src, dst);
  NVTE_CHECK(root >= 0 && root < pes, "Invalid Broadcast root: ", root);
  NVTE_CHECK(src.numel() == dst.numel(), "Broadcast requires equal buffer sizes");
  rocshmem::rocshmem_broadcastmem_on_stream(rocshmem::ROCSHMEM_TEAM_WORLD, dst.data_ptr(),
                                            src.data_ptr(), src.nbytes(), root,
                                            at::cuda::getCurrentCUDAStream());
}

void rocshmem_allreduce_sum_on_current_stream(const at::Tensor &src, const at::Tensor &dst) {
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  check_collective_buffers(src, dst);
  NVTE_CHECK(src.numel() == dst.numel(), "All-Reduce requires equal buffer sizes");
  const int count = fp32_receive_count(dst);
  if (!host_reduce_ctx) {
    rocshmem::rocshmem_ctx_t ctx{};
    NVTE_CHECK(rocshmem::rocshmem_ctx_create(0, &ctx) == 0, "rocshmem_ctx_create failed");
    host_reduce_ctx = ctx;
  }
  const int status = rocshmem::rocshmem_ctx_float_sum_reduce_on_stream(
      *host_reduce_ctx, rocshmem::ROCSHMEM_TEAM_WORLD, dst.data_ptr<float>(), src.data_ptr<float>(),
      count, at::cuda::getCurrentCUDAStream());
  NVTE_CHECK(status == 0, "rocSHMEM All-Reduce enqueue failed: ", status);
}

void rocshmem_allgather_on_current_stream(const at::Tensor &src, const at::Tensor &dst) {
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  const int pes = check_collective_buffers(src, dst);
  NVTE_CHECK(dst.numel() % pes == 0 && dst.numel() / pes == src.numel(),
             "All-Gather requires one source-sized destination block per PE");
  const int status = rocshmem::rocshmem_fcollectmem_on_stream(
      rocshmem::ROCSHMEM_TEAM_WORLD, dst.data_ptr(), src.data_ptr(), src.nbytes(),
      at::cuda::getCurrentCUDAStream());
  NVTE_CHECK(status == 0, "rocSHMEM All-Gather enqueue failed: ", status);
}

void rocshmem_reduce_scatter_sum_on_current_stream(const at::Tensor &src, const at::Tensor &dst) {
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  const int pes = check_collective_buffers(src, dst);
  NVTE_CHECK(src.numel() % pes == 0 && src.numel() / pes == dst.numel(),
             "Reduce-Scatter requires one destination-sized source block per PE");
  const int status = rocshmem::rocshmem_reduce_scatter_on_stream(
      rocshmem::ROCSHMEM_TEAM_WORLD, dst.data_ptr(), src.data_ptr(), fp32_receive_count(dst),
      at::cuda::getCurrentCUDAStream(), ROCSHMEM_DATATYPE_FLOAT, ROCSHMEM_REDUCE_SUM);
  NVTE_CHECK(status == 0, "rocSHMEM Reduce-Scatter enqueue failed: ", status);
}

void rocshmem_alltoallv_on_current_stream(const at::Tensor &src, const at::Tensor &dst,
                                          const at::Tensor &src_counts,
                                          const at::Tensor &src_displs,
                                          const at::Tensor &dst_counts,
                                          const at::Tensor &dst_displs) {
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  const int pes = check_collective_buffers(src, dst);
  NVTE_CHECK(src.scalar_type() == at::kByte, "All-to-All-V requires uint8 buffers");
  static_assert(sizeof(size_t) == sizeof(int64_t));
  // Keep metadata on device. The caller supplies matching, in-bounds byte ranges on all PEs.
  for (const auto *meta : {&src_counts, &src_displs, &dst_counts, &dst_displs}) {
    check_rocshmem_tensor(*meta);
    NVTE_CHECK(meta->scalar_type() == at::kLong && meta->dim() == 1 && meta->numel() == pes &&
                   !meta->is_alias_of(dst),
               "All-to-All-V requires an int64 vector per field, separate from the destination, "
               "with one entry per PE");
  }
  const auto bytes = [](const at::Tensor &field) {
    return reinterpret_cast<const size_t *>(field.data_ptr<int64_t>());
  };
  const int status = rocshmem::rocshmem_alltoallvmem_on_stream(
      rocshmem::ROCSHMEM_TEAM_WORLD, dst.data_ptr(), bytes(dst_counts), bytes(dst_displs),
      src.data_ptr(), bytes(src_counts), bytes(src_displs), at::cuda::getCurrentCUDAStream());
  NVTE_CHECK(status == 0, "rocSHMEM All-to-All-V enqueue failed: ", status);
}
#endif

void nvshmem_finalize() {
#ifdef NVTE_ENABLE_NVSHMEM
#ifndef USE_ROCM
  ::nvshmem_finalize();
#else
  std::lock_guard<std::mutex> lock(rocshmem_mutex);
  check_rocshmem_device();
  NVTE_CHECK(live_rocshmem_allocations == 0,
             "Release all rocSHMEM symmetric tensors in matching order before finalize");
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  if (host_reduce_ctx) {
    rocshmem::rocshmem_ctx_destroy(*host_reduce_ctx);
    host_reduce_ctx.reset();
  }
  rocshmem::rocshmem_finalize();
  rocshmem_device = -1;
#endif
#else
  NVTE_ERROR("Internal TE error: nvshmem_finalize cannot be initialized with valid PyTorch ",
             "distributed process groups when TE is compiled with NVTE_ENABLE_NVSHMEM=1!");
#endif
}

}  // namespace transformer_engine::pytorch

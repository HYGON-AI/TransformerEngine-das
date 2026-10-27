/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 *
 * Copyright (c) 2026 Hygon Information Technology Co., Ltd.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Modified by Hygon Information Technology Co., Ltd., 2026.
 ************************************************************************/

#ifdef USE_ROCM
#include "hip_nvml.h"
#else
#include "cuda_nvml.h"
#endif

#include "shared_lib_wrapper.h"

namespace transformer_engine {

namespace cuda_nvml {
#ifndef __HIP_PLATFORM_AMD__

/*! \brief Lazily-initialized shared library for CUDA NVML */
Library &cuda_nvml_lib() {
  constexpr char lib_name[] = "libnvidia-ml.so.1";
  static Library lib(lib_name);
  return lib;
}

void *get_symbol(const char *symbol) { return cuda_nvml_lib().get_symbol(symbol); }
#endif
}  // namespace cuda_nvml

}  // namespace transformer_engine

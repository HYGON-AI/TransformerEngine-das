# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

cmake_minimum_required(VERSION 3.21)

option(USE_ROCM "Use ROCm" OFF)
option(USE_HIPBLASLT "Use HIPBLASLT" ON)
# Temp unsupport  aottriton\ck backend and Use ROCBLAS
option(USE_ROCBLAS "Use ROCBLAS" OFF)
option(NVTE_WITH_FLUX "Use ByteDance Flux for fused comm+GEMM (AG / RS)" OFF)
set(FLUX_ROOT "" CACHE PATH
    "Path to Flux source root (headers under include/interface and include/ths_op)")
set(FLUX_THS_SO "" CACHE FILEPATH
    "Optional: path to flux_ths_pybind*.so from byte-flux wheel (runtime preload helper)")

if(NOT USE_ROCM)
  if(((EXISTS "/opt/dtk/") OR (EXISTS $ENV{ROCM_PATH})) AND NOT (EXISTS "/bin/nvcc"))
    message("hcu detected.")
    set(USE_ROCM ON)
  endif()
endif()

if (USE_ROCM)
  add_compile_definitions(__HIP_CLANG_ONLY__=1)
  if (NOT USE_HIPBLASLT)
    message(FATAL_ERROR "ROCm GEMM requires USE_HIPBLASLT=ON")
  endif()
  unset(USE_CUDA)
else()
  set(USE_CUDA TRUE)
endif()


# Language options
if(USE_CUDA)  
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -g -G")
  endif()

  # Transformer Engine library
  project(transformer_engine LANGUAGES CUDA CXX)

  # CUDA Toolkit
  find_package(CUDAToolkit REQUIRED)
  if (CUDAToolkit_VERSION VERSION_LESS 12.1)
    message(FATAL_ERROR "CUDA 12.1+ is required, but found CUDA ${CUDAToolkit_VERSION}")
  endif()

  # Process GPU architectures
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
      set(CMAKE_CUDA_ARCHITECTURES 75 80 89 90 100 120)
    elseif (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
      set(CMAKE_CUDA_ARCHITECTURES 70 80 89 90 100 120)
    else ()
      set(CMAKE_CUDA_ARCHITECTURES 70 80 89 90)
    endif()
  endif()

# Process CMAKE_CUDA_ARCHITECTURES to separate standard, generic, and specific architectures.
# - NVTE_STANDARD_ARCHS: pre-Blackwell archs (e.g. 75, 80, 89, 90). Applied to all CUDA sources.
# - NVTE_GENERIC_ARCHS: Blackwell family heads (e.g. 100, 120). Applied to non-arch-specific sources only.
# - NVTE_SPECIFIC_ARCHS: Blackwell specific targets (e.g. 100a, 120f). Applied to arch-specific sources only.
set(NVTE_STANDARD_ARCHS)
set(NVTE_GENERIC_ARCHS)
set(NVTE_SPECIFIC_ARCHS)

# Check for architecture 100
list(FIND CMAKE_CUDA_ARCHITECTURES "100" arch_100_index)
if(NOT arch_100_index EQUAL -1)
  list(REMOVE_ITEM CMAKE_CUDA_ARCHITECTURES "100")
  list(APPEND NVTE_GENERIC_ARCHS "100")
  list(APPEND NVTE_SPECIFIC_ARCHS "100a")
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.9)
    list(APPEND NVTE_SPECIFIC_ARCHS "103a")
  endif()
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.4)
    list(APPEND NVTE_SPECIFIC_ARCHS "107a")
  endif()
endif()

  # Check for architecture 101 (if we see this we are in toolkit <= 12.9)
  list(FIND CMAKE_CUDA_ARCHITECTURES "101" arch_101_index)
  if(NOT arch_101_index EQUAL -1)
    list(REMOVE_ITEM CMAKE_CUDA_ARCHITECTURES "101")
    list(APPEND NVTE_GENERIC_ARCHS "101")
    list(APPEND NVTE_SPECIFIC_ARCHS "101a")
  endif()

  # Check for architecture 110 (if we see this we are in toolkit >= 13.0)
  list(FIND CMAKE_CUDA_ARCHITECTURES "110" arch_110_index)
  if(NOT arch_110_index EQUAL -1)
    list(REMOVE_ITEM CMAKE_CUDA_ARCHITECTURES "110")
    list(APPEND NVTE_GENERIC_ARCHS "110")
    list(APPEND NVTE_SPECIFIC_ARCHS "110f")
  endif()

  # Check for architecture 120
  list(FIND CMAKE_CUDA_ARCHITECTURES "120" arch_120_index)
  if(NOT arch_120_index EQUAL -1)
    list(REMOVE_ITEM CMAKE_CUDA_ARCHITECTURES "120")
    list(APPEND NVTE_GENERIC_ARCHS "120")
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.9)
      list(APPEND NVTE_SPECIFIC_ARCHS "120f")
    else()
      list(APPEND NVTE_SPECIFIC_ARCHS "120a")
    endif()
  endif()
  
  # Move remaining standard (pre-Blackwell) architectures into NVTE_STANDARD_ARCHS.
  # These are applied to all CUDA sources (both generic and arch-specific).
  set(NVTE_STANDARD_ARCHS ${CMAKE_CUDA_ARCHITECTURES})

  # cuDNN frontend API
  if(NOT EXISTS "${CUDNN_FRONTEND_INCLUDE_DIR}/cudnn_frontend.h")
      message(FATAL_ERROR
              "Could not find cudnn_frontend.h in ${CUDNN_FRONTEND_INCLUDE_DIR}. "
              "Install nvidia-cudnn-frontend or set CUDNN_FRONTEND_INCLUDE_DIR.")
  endif()
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/cuDNN.cmake)
else()
  set(CMAKE_CXX_STANDARD 17)

  # Hide non-necessary symbols in shared object.
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/libtransformer_engine.version")
  set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/libtransformer_engine.version")

  # Must be set before project(LANGUAGES HIP): aicc/CMake HIP detection otherwise
  # caches gfx906 from DTK defaults (see /opt/dtk/hip/lib/cmake/hip/hip-config.cmake).
  if(NOT DEFINED ENV{NVTE_ROCM_ARCH})
    set(NVTE_ROCM_ARCH_LIST "gfx928;gfx936;gfx938")
    set(_nvte_dtk_root "$ENV{ROCM_PATH}")
    if(NOT _nvte_dtk_root)
      set(_nvte_dtk_root "/opt/dtk")
    endif()
    if(EXISTS "${_nvte_dtk_root}/amdgcn/bitcode/oclc_isa_version_92a.bc")
      list(APPEND NVTE_ROCM_ARCH_LIST gfx92a)
    endif()
  else()
    set(NVTE_ROCM_ARCH_LIST "$ENV{NVTE_ROCM_ARCH}")
  endif()
  set(CMAKE_HIP_ARCHITECTURES "${NVTE_ROCM_ARCH_LIST}"
      CACHE STRING "HIP architectures for device code" FORCE)
  if(DEFINED ENV{NVTE_MXFP4_TYPE_SUPPORTED} AND "$ENV{NVTE_MXFP4_TYPE_SUPPORTED}" STREQUAL "1")
    add_definitions(-DMXFP4_TYPE_SUPPORTED=1)
  endif()

  # DTK's HIP CMake packages do not recognize the aicc compiler name and may
  # otherwise fall back to the compiler runtime under ${ROCM_PATH}/llvm.
  set(_nvte_requested_hip_compiler "${CMAKE_HIP_COMPILER}")
  if(NOT _nvte_requested_hip_compiler)
    set(_nvte_requested_hip_compiler "$ENV{HIPCXX}")
  endif()
  if(NOT _nvte_requested_hip_compiler)
    set(_nvte_requested_hip_compiler "$ENV{CXX}")
  endif()
  get_filename_component(_nvte_hip_compiler_name
                         "${_nvte_requested_hip_compiler}" NAME)
  if(_nvte_hip_compiler_name STREQUAL "aicc")
    execute_process(
      COMMAND "${_nvte_requested_hip_compiler}" -print-resource-dir
      RESULT_VARIABLE _nvte_aicc_resource_result
      OUTPUT_VARIABLE _nvte_aicc_resource_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _nvte_aicc_resource_result EQUAL 0
       OR NOT EXISTS "${_nvte_aicc_resource_dir}/include/stddef.h")
      message(FATAL_ERROR
              "Unable to determine the AICC Clang resource directory")
    endif()
    unset(_nvte_aicc_builtins CACHE)
    find_library(_nvte_aicc_builtins
      NAMES clang_rt.builtins-x86_64 clang_rt.builtins
      PATHS "${_nvte_aicc_resource_dir}/lib/linux"
      NO_DEFAULT_PATH REQUIRED)
    set(HIP_CLANG_INCLUDE_PATH "${_nvte_aicc_resource_dir}/include"
        CACHE PATH "Clang resource include directory used by HIP" FORCE)
    set(CLANGRT_BUILTINS "${_nvte_aicc_builtins}"
        CACHE FILEPATH "Clang compiler runtime used by HIP" FORCE)
    message(STATUS "AICC Clang resource directory: ${_nvte_aicc_resource_dir}")
  endif()

  project(transformer_engine LANGUAGES HIP CXX)

  # Re-apply after project() in case compiler probing touched the cache.
  set(CMAKE_HIP_ARCHITECTURES "${NVTE_ROCM_ARCH_LIST}"
      CACHE STRING "HIP architectures for device code" FORCE)
  
  # Disable Asserts In Code (Can't use asserts on HIP stack.)
  add_definitions(-DNDEBUG)
  add_definitions(-DUSE_ROCM)
  add_definitions(-DHIP_ENABLE_WARP_SYNC_BUILTINS)
  # Change clang++ to hipcc 
  # SET(CMAKE_CXX_COMPILER "${ROCM_PATH}/bin/hipcc")  
  
  # build error will be dup-ed parallel-jobs times
  # set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -parallel-jobs=4")
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -g")
  endif()
  
  list(APPEND CMAKE_MODULE_PATH "/opt/dtk")
endif()

set(message_line "-------------------------------------------------------------")
message("${message_line}")
message(STATUS "USE_ROCM ${USE_ROCM}")
if(USE_ROCM)
  message(STATUS "CMAKE_HIP_ARCHITECTURES: ${CMAKE_HIP_ARCHITECTURES}")
  message(STATUS "USE_HIPBLASLT ${USE_HIPBLASLT} USE_ROCBLAS ${USE_ROCBLAS}")
endif()

set(CUTLASS_INCLUDE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/../../3rdparty/cutlass/include")
set(CUTLASS_TOOLS_INCLUDE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/../../3rdparty/cutlass/tools/util/include")

# Python
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

if(USE_CUDA)
find_path(NCCL_INCLUDE_DIR
            NAMES nccl.h
          HINTS "${Python_SITEARCH}/nvidia/nccl"
                "/opt/nvidia/nccl"
                "/usr/local/nccl"
            PATH_SUFFIXES include
            REQUIRED)

function(get_nccl_version OUT_VERSION INCLUDE_DIR)
  file(STRINGS "${INCLUDE_DIR}/nccl.h" _nvte_nccl_major_line
       REGEX "^#define NCCL_MAJOR[ \t]+[0-9]+$")
  file(STRINGS "${INCLUDE_DIR}/nccl.h" _nvte_nccl_minor_line
       REGEX "^#define NCCL_MINOR[ \t]+[0-9]+$")
  file(STRINGS "${INCLUDE_DIR}/nccl.h" _nvte_nccl_patch_line
       REGEX "^#define NCCL_PATCH[ \t]+[0-9]+$")

  string(REGEX REPLACE "^#define NCCL_MAJOR[ \t]+([0-9]+)$" "\\1"
         _nvte_nccl_major "${_nvte_nccl_major_line}")
  string(REGEX REPLACE "^#define NCCL_MINOR[ \t]+([0-9]+)$" "\\1"
         _nvte_nccl_minor "${_nvte_nccl_minor_line}")
  string(REGEX REPLACE "^#define NCCL_PATCH[ \t]+([0-9]+)$" "\\1"
         _nvte_nccl_patch "${_nvte_nccl_patch_line}")

  if ("${_nvte_nccl_major}" STREQUAL ""
      OR "${_nvte_nccl_minor}" STREQUAL ""
      OR "${_nvte_nccl_patch}" STREQUAL "")
    message(FATAL_ERROR
            "Failed to parse NCCL version from ${INCLUDE_DIR}/nccl.h")
  endif()

  set(${OUT_VERSION}
      "${_nvte_nccl_major}.${_nvte_nccl_minor}.${_nvte_nccl_patch}"
      PARENT_SCOPE)
endfunction()

get_nccl_version(NCCL_VERSION "${NCCL_INCLUDE_DIR}")
endif()

function(find_cublasmp_version OUT_VERSION OUT_INCLUDE_DIR SEARCH_DIR)
  find_path(_nvte_cublasmp_include_dir
            NAMES cublasmp.h
            HINTS "${SEARCH_DIR}/include"
            PATH_SUFFIXES include
            REQUIRED)

  file(STRINGS "${_nvte_cublasmp_include_dir}/cublasmp.h" _nvte_cublasmp_major_line
       REGEX "^#define CUBLASMP_VER_MAJOR[ \t]+[0-9]+$")
  file(STRINGS "${_nvte_cublasmp_include_dir}/cublasmp.h" _nvte_cublasmp_minor_line
       REGEX "^#define CUBLASMP_VER_MINOR[ \t]+[0-9]+$")
  file(STRINGS "${_nvte_cublasmp_include_dir}/cublasmp.h" _nvte_cublasmp_patch_line
       REGEX "^#define CUBLASMP_VER_PATCH[ \t]+[0-9]+$")

  string(REGEX REPLACE "^#define CUBLASMP_VER_MAJOR[ \t]+([0-9]+)$" "\\1"
         _nvte_cublasmp_major "${_nvte_cublasmp_major_line}")
  string(REGEX REPLACE "^#define CUBLASMP_VER_MINOR[ \t]+([0-9]+)$" "\\1"
         _nvte_cublasmp_minor "${_nvte_cublasmp_minor_line}")
  string(REGEX REPLACE "^#define CUBLASMP_VER_PATCH[ \t]+([0-9]+)$" "\\1"
         _nvte_cublasmp_patch "${_nvte_cublasmp_patch_line}")

  if ("${_nvte_cublasmp_major}" STREQUAL ""
      OR "${_nvte_cublasmp_minor}" STREQUAL ""
      OR "${_nvte_cublasmp_patch}" STREQUAL "")
    message(FATAL_ERROR
            "Failed to parse cuBLASMp version from ${_nvte_cublasmp_include_dir}/cublasmp.h")
  endif()

  set(${OUT_VERSION}
      "${_nvte_cublasmp_major}.${_nvte_cublasmp_minor}.${_nvte_cublasmp_patch}"
      PARENT_SCOPE)
  set(${OUT_INCLUDE_DIR} "${_nvte_cublasmp_include_dir}" PARENT_SCOPE)
endfunction()

# Configure Transformer Engine library
include_directories(${PROJECT_SOURCE_DIR}/..)
set(transformer_engine_SOURCES)
set(transformer_engine_cpp_sources)
set(transformer_engine_cuda_sources)
set(transformer_engine_cuda_arch_specific_sources)

if(USE_CUDA)
list(APPEND transformer_engine_cpp_sources
     cudnn_utils.cpp
     transformer_engine.cpp
     fused_attn/fused_attn.cpp
     fused_attn/config_and_params.cpp
     gemm/config.cpp
     normalization/common.cpp
     normalization/rtc_dispatch.cpp
     normalization/layernorm/ln_api.cpp
     normalization/rmsnorm/rmsnorm_api.cpp
     util/cuda_driver.cpp
     util/cuda_nvml.cpp
     util/cuda_runtime.cpp
     util/multi_stream.cpp
     util/rtc.cpp
     comm_gemm/comm_gemm.cpp
     comm_gemm_overlap/userbuffers/ipcsocket.cc
     comm_gemm_overlap/userbuffers/userbuffers-host.cpp
     comm_gemm_overlap/comm_gemm_overlap.cpp
     newton_schulz/newton_schulz.cpp
     )

list(APPEND transformer_engine_cuda_sources
     common.cu
     multi_tensor/adam.cu
     multi_tensor/l2norm.cu
     multi_tensor/scale.cu
     multi_tensor/sgd.cu
     transpose/cast_transpose.cu
     transpose/transpose.cu
     transpose/cast_transpose_fusion.cu
     transpose/transpose_fusion.cu
     transpose/multi_cast_transpose.cu
     transpose/quantize_transpose_vector_blockwise.cu
     transpose/swap_first_dims.cu
     dropout/dropout.cu
     fused_attn/context_parallel.cu
     fused_attn/kv_cache.cu
     fused_attn/fused_attn_f16_arbitrary_seqlen.cu
     fused_attn/fused_attn_fp8.cu
     fused_attn/utils.cu
     gemm/cublaslt_gemm.cu
     gemm/cublaslt_grouped_gemm.cu
     normalization/layernorm/ln_bwd_semi_cuda_kernel.cu
     normalization/layernorm/ln_fwd_cuda_kernel.cu
     normalization/rmsnorm/rmsnorm_bwd_semi_cuda_kernel.cu
     normalization/rmsnorm/rmsnorm_fwd_cuda_kernel.cu
     permutation/permutation.cu
     util/utils.cu
     util/padding.cu
     util/splits_to_offsets.cu
     util/topk.cu
     swizzle/swizzle.cu
     swizzle/swizzle_block_scaling.cu
     fused_softmax/scaled_masked_softmax.cu
     fused_softmax/scaled_upper_triang_masked_softmax.cu
     fused_softmax/scaled_aligned_causal_masked_softmax.cu
     fused_rope/fused_rope.cu
     fused_router/fused_moe_aux_loss.cu
     fused_router/fused_score_for_moe_aux_loss.cu
     fused_router/fused_topk_with_score_function.cu
     recipe/current_scaling.cu
     recipe/delayed_scaling.cu
     recipe/fp8_block_scaling.cu
     comm_gemm_overlap/userbuffers/userbuffers.cu)

list(APPEND transformer_engine_cuda_arch_specific_sources
     fused_attn/flash_attn.cu
     activation/gelu.cu
     activation/gelu_dbias.cu
     activation/gelu_grouped.cu
     activation/gelu_grouped_bwd.cu
     activation/gelu_grouped_dbias.cu
     activation/qgelu_grouped.cu
     activation/qgelu_grouped_bwd.cu
     activation/qgelu_grouped_dbias.cu
     activation/glu.cu
     activation/relu.cu
     activation/relu_dbias.cu
     activation/relu_grouped.cu
     activation/relu_grouped_bwd.cu
     activation/relu_grouped_dbias.cu
     activation/srelu_grouped.cu
     activation/srelu_grouped_bwd.cu
     activation/srelu_grouped_dbias.cu
     activation/scaled_activation.cu
     activation/scaled_clamped_swiglu_grouped.cu
     activation/scaled_srelu.cu
     activation/scaled_swiglu.cu
     activation/scaled_swiglu_grouped.cu
     activation/swiglu.cu
     activation/swiglu_dbias.cu
     activation/swiglu_grouped.cu
     activation/swiglu_grouped_bwd.cu
     activation/swiglu_grouped_dbias.cu
     cast/cast.cu
     cast/cast_dbias.cu
     cast/cast_grouped.cu
     cast/cast_grouped_dbias.cu
     cast/fused_group_requantize.cu
     gemm/cutlass_grouped_gemm.cu
     hadamard_transform/group_hadamard_transform.cu
     hadamard_transform/graph_safe_group_hadamard_transform.cu
     hadamard_transform/hadamard_transform.cu
     hadamard_transform/hadamard_transform_cast_fusion.cu
     hadamard_transform/row_cast_col_hadamard_transform_cast_fusion.cu
     hadamard_transform/group_hadamard_transform_cast_fusion.cu
     hadamard_transform/group_row_cast_col_hadamard_transform_cast_fusion.cu
     hadamard_transform/graph_safe_group_row_cast_col_hadamard_transform_cast_fusion.cu
     multi_tensor/compute_scale.cu
     recipe/mxfp8_scaling.cu
     recipe/nvfp4.cu
     transpose/quantize_transpose_square_blockwise.cu
     transpose/quantize_transpose_vector_blockwise_fp4.cu)

  # Compiling the files with the worst compilation time first to hopefully overlap
  # better with the faster-compiling cpp files
  list(APPEND transformer_engine_SOURCES ${transformer_engine_cuda_arch_specific_sources}
                                        ${transformer_engine_cuda_sources}
                                        ${transformer_engine_cpp_sources})

  # Set compile options for CUDA sources with generic architectures
  # These get standard archs (pre-Blackwell) + generic Blackwell family heads.
  foreach(cuda_source IN LISTS transformer_engine_cuda_sources)
    set(arch_compile_options)

    foreach(arch IN LISTS NVTE_STANDARD_ARCHS)
      list(APPEND arch_compile_options "--generate-code=arch=compute_${arch},code=sm_${arch}")
    endforeach()
    foreach(arch IN LISTS NVTE_GENERIC_ARCHS)
      list(APPEND arch_compile_options "--generate-code=arch=compute_${arch},code=sm_${arch}")
    endforeach()

    if(arch_compile_options)
      set_property(
        SOURCE ${cuda_source}
        APPEND
        PROPERTY
        COMPILE_OPTIONS ${arch_compile_options}
      )
    endif()
  endforeach()

  # Set compile options for CUDA sources with arch-specific features.
  # These get standard archs (pre-Blackwell) + Blackwell specific targets (a/f suffix).
  # They must NOT get generic Blackwell archs, as they use family/arch-specific PTX features.
  foreach(cuda_source IN LISTS transformer_engine_cuda_arch_specific_sources)
    set(arch_compile_options)
    foreach(arch IN LISTS NVTE_STANDARD_ARCHS)
      list(APPEND arch_compile_options "--generate-code=arch=compute_${arch},code=sm_${arch}")
    endforeach()
    foreach(arch IN LISTS NVTE_SPECIFIC_ARCHS)
      list(APPEND arch_compile_options "--generate-code=arch=compute_${arch},code=sm_${arch}")
    endforeach()

    if(arch_compile_options)
      set_property(
        SOURCE ${cuda_source}
        APPEND
        PROPERTY
        COMPILE_OPTIONS ${arch_compile_options}
      )
    endif()
  endforeach()


add_library(transformer_engine SHARED ${transformer_engine_SOURCES})

# This is TE-specific and should not apply to all targets
target_link_options(
  transformer_engine
  PRIVATE
  "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/libtransformer_engine.version"
)

# Disable CMake's automatic architecture flag injection.
# All architectures are handled explicitly via per-source COMPILE_OPTIONS
# using NVTE_STANDARD_ARCHS, NVTE_GENERIC_ARCHS, and NVTE_SPECIFIC_ARCHS above.
set_target_properties(transformer_engine PROPERTIES CUDA_ARCHITECTURES OFF)
target_include_directories(transformer_engine PUBLIC
                           "${CMAKE_CURRENT_SOURCE_DIR}/include")

  # Grouped GEMM kernels require SM90a
  set_property(
    SOURCE gemm/cutlass_grouped_gemm.cu
    APPEND
    PROPERTY
    COMPILE_OPTIONS "--generate-code=arch=compute_90a,code=sm_90a")

  # CUTLASS kernels could cause hang in debug build
  set(CUTLASS_KERNEL_SOURCES
      gemm/cutlass_grouped_gemm.cu
      hadamard_transform/group_hadamard_transform_cast_fusion.cu
      hadamard_transform/group_row_cast_col_hadamard_transform_cast_fusion.cu
      hadamard_transform/hadamard_transform_cast_fusion.cu)
  set_property(
    SOURCE ${CUTLASS_KERNEL_SOURCES}
    APPEND
    PROPERTY
    COMPILE_OPTIONS "-g0;-dopt=on")

# Configure dependencies
target_link_libraries(transformer_engine PUBLIC
                      CUDA::cublas
                      CUDA::cudart
                      CUDNN::cudnn_all)
target_link_libraries(transformer_engine PRIVATE ${CMAKE_DL_LIBS})

target_include_directories(transformer_engine PRIVATE
                          ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_include_directories(transformer_engine PRIVATE ${NCCL_INCLUDE_DIR})
target_include_directories(transformer_engine SYSTEM PRIVATE
                          ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}/cccl)
target_include_directories(transformer_engine PRIVATE "${CUDNN_FRONTEND_INCLUDE_DIR}")
target_include_directories(transformer_engine PRIVATE
                          ${CUTLASS_INCLUDE_DIR}
                          ${CUTLASS_TOOLS_INCLUDE_DIR})
else()
  list(APPEND transformer_engine_cpp_sources
      cudnn_utils.cpp
      transformer_engine.cpp
      fused_attn/fused_attn.cpp
      fused_attn/config_and_params.cpp
      gemm/config.cpp
      normalization/common.cpp
      normalization/rtc_dispatch.cpp
      normalization/layernorm/ln_api.cpp
      normalization/rmsnorm/rmsnorm_api.cpp
      newton_schulz/newton_schulz.cpp
      util/cuda_driver.cpp
      util/cuda_nvml.cpp
      util/cuda_runtime.cpp
      util/multi_stream.cpp
      util/rtc.cpp
      comm_gemm/comm_gemm.cpp
      comm_gemm_overlap/userbuffers/ipcsocket.cc
      comm_gemm_overlap/userbuffers/userbuffers-host.cpp
      comm_gemm_overlap/comm_gemm_overlap.cpp)

  list(APPEND transformer_engine_cuda_sources
      common.cu
      multi_tensor/adam.cu
      multi_tensor/l2norm.cu
      multi_tensor/scale.cu
      multi_tensor/sgd.cu
      transpose/cast_transpose.cu
      transpose/transpose.cu
      transpose/cast_transpose_fusion.cu
      transpose/transpose_fusion.cu
      transpose/multi_cast_transpose.cu
      transpose/quantize_transpose_vector_blockwise.cu
      transpose/swap_first_dims.cu
      dropout/dropout.cu
      fused_attn/context_parallel.cu
      fused_attn/kv_cache.cu
      fused_attn/fused_attn_f16_arbitrary_seqlen.cu
      fused_attn/fused_attn_fp8.cu
      fused_attn/utils.cu
      gemm/cublaslt_gemm.cu
      gemm/cublaslt_grouped_gemm.cu
      normalization/layernorm/ln_bwd_semi_cuda_kernel.cu
      normalization/layernorm/ln_fwd_cuda_kernel.cu
      normalization/rmsnorm/rmsnorm_bwd_semi_cuda_kernel.cu
      normalization/rmsnorm/rmsnorm_fwd_cuda_kernel.cu
      permutation/permutation.cu
      util/utils.cu
      util/padding.cu
      util/splits_to_offsets.cu
      util/topk.cu
      swizzle/swizzle.cu
      swizzle/swizzle_block_scaling.cu
      fused_softmax/scaled_masked_softmax.cu
      fused_softmax/scaled_upper_triang_masked_softmax.cu
      fused_softmax/scaled_aligned_causal_masked_softmax.cu
      fused_rope/fused_rope.cu
      fused_router/fused_moe_aux_loss.cu
      fused_router/fused_score_for_moe_aux_loss.cu
      fused_router/fused_topk_with_score_function.cu
      recipe/current_scaling.cu
      recipe/delayed_scaling.cu
      recipe/fp8_block_scaling.cu
      recipe/nvfp4.cu
      comm_gemm_overlap/userbuffers/userbuffers.cu)

  list(APPEND transformer_engine_cuda_arch_specific_sources
      fused_attn/flash_attn.cu
      activation/gelu.cu
      activation/gelu_dbias.cu
      activation/gelu_grouped.cu
      activation/gelu_grouped_bwd.cu
      activation/gelu_grouped_dbias.cu
      activation/qgelu_grouped.cu
      activation/qgelu_grouped_bwd.cu
      activation/qgelu_grouped_dbias.cu
      activation/glu.cu
      activation/relu.cu
      activation/relu_dbias.cu
      activation/relu_grouped.cu
      activation/relu_grouped_bwd.cu
      activation/relu_grouped_dbias.cu
      activation/srelu_grouped.cu
      activation/srelu_grouped_bwd.cu
      activation/srelu_grouped_dbias.cu
      activation/scaled_activation.cu
      activation/scaled_clamped_swiglu_grouped.cu
      activation/scaled_srelu.cu
      activation/scaled_swiglu.cu
      activation/scaled_swiglu_grouped.cu
      activation/swiglu.cu
      activation/swiglu_dbias.cu
      activation/swiglu_grouped.cu
      activation/swiglu_grouped_bwd.cu
      activation/swiglu_grouped_dbias.cu
      cast/cast.cu
      cast/cast_dbias.cu
      cast/cast_grouped.cu
      cast/cast_grouped_dbias.cu
      cast/fused_group_requantize.cu
      gemm/cutlass_grouped_gemm.cu
      hadamard_transform/group_hadamard_transform.cu
      hadamard_transform/graph_safe_group_hadamard_transform.cu
      hadamard_transform/hadamard_transform.cu
      hadamard_transform/hadamard_transform_cast_fusion.cu
      hadamard_transform/row_cast_col_hadamard_transform_cast_fusion.cu
      hadamard_transform/group_hadamard_transform_cast_fusion.cu
      hadamard_transform/group_row_cast_col_hadamard_transform_cast_fusion.cu
      hadamard_transform/graph_safe_group_row_cast_col_hadamard_transform_cast_fusion.cu
      multi_tensor/compute_scale.cu
      recipe/mxfp8_scaling.cu
      transpose/quantize_transpose_square_blockwise.cu
      transpose/quantize_transpose_vector_blockwise_fp4.cu)

  # Compiling the files with the worst compilation time first to hopefully overlap
  # better with the faster-compiling cpp files
  list(APPEND transformer_engine_SOURCES ${transformer_engine_cuda_arch_specific_sources}
                                        ${transformer_engine_cuda_sources}
                                        ${transformer_engine_cpp_sources})
  if (NVTE_WITH_CUBLASMP OR NVTE_WITH_FLUX)
    list(APPEND transformer_engine_SOURCES
      comm_gemm/comm_gemm.cpp)
  endif()
  if (NVTE_WITH_FLUX)
    list(APPEND transformer_engine_SOURCES
      comm_gemm/flux_comm_gemm.cpp)
  endif()
  # process source code files
  message("${message_line}")
  message(STATUS "CMAKE_CURRENT_SOURCE_DIR: ${CMAKE_CURRENT_SOURCE_DIR}")
  message(STATUS "PROJECT_SOURCE_DIR: ${PROJECT_SOURCE_DIR}")

  set(TE ${CMAKE_CURRENT_SOURCE_DIR}/../..)
  set(THIRDPARTY ${TE}/3rdparty)
  list(APPEND CMAKE_MODULE_PATH "${THIRDPARTY}/hipify_torch/cmake")
  include(Hipify)
  message(STATUS "CMAKE_MODULE_PATH: ${CMAKE_MODULE_PATH}")

  set(header_include_dir
      ${CMAKE_CURRENT_SOURCE_DIR}/comm_gemm_overlap/userbuffers
      ${CMAKE_CURRENT_SOURCE_DIR}/activation 
      ${CMAKE_CURRENT_SOURCE_DIR}/fused_attn
      ${CMAKE_CURRENT_SOURCE_DIR}/include 
      ${CMAKE_CURRENT_SOURCE_DIR}/transpose
      ${CMAKE_CURRENT_SOURCE_DIR}/util
      ${CMAKE_CURRENT_SOURCE_DIR}/normalization
      ${CMAKE_CURRENT_SOURCE_DIR}/normalization/rmsnorm
      ${CMAKE_CURRENT_SOURCE_DIR}/normalization/layernorm 
      ${CMAKE_CURRENT_SOURCE_DIR})
  message(STATUS "HIPIFY CUDA_SOURCE_DIR: ${CMAKE_CURRENT_SOURCE_DIR}")
  message(STATUS "HIPIFY HEADER_INCLUDE_DIR: ${header_include_dir}")
  hipify(CUDA_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}
      HEADER_INCLUDE_DIR ${header_include_dir}
      IGNORES "*/amd_detail/*"
      CUSTOM_MAP_FILE "${TE}/hipify_custom_map.json"
  )
  get_hipified_list("${transformer_engine_SOURCES}" te_hip_sources)
  message("${message_line}")
  message(STATUS "nvte hipified sources: ${te_hip_sources}")

  add_library(transformer_engine SHARED ${te_hip_sources})
  target_include_directories(transformer_engine PUBLIC
                            "${CMAKE_CURRENT_SOURCE_DIR}/include")

  target_include_directories(transformer_engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
  # Aotriton is currently unsupported 
  set(AotritonAndCk_fused_attn "unsupported")

  # hip-config.cmake reads GPU_TARGETS during find_package and appends
  # --offload-arch=... to hip::device. Must override BEFORE find_package.
  set(AMDGPU_TARGETS "${NVTE_ROCM_ARCH_LIST}" CACHE STRING "HCU targets to compile for" FORCE)
  set(GPU_TARGETS "${AMDGPU_TARGETS}" CACHE STRING "GPU targets to compile for" FORCE)

  find_package(hip)
  set(CMAKE_HIP_ARCHITECTURES "${NVTE_ROCM_ARCH_LIST}"
      CACHE STRING "HIP architectures for device code" FORCE)
  # hip-config appends --offload-arch per GPU_TARGETS; strip gfx906 if cache was stale.
  if(TARGET hip::device)
    foreach(_hip_iface IN ITEMS INTERFACE_COMPILE_OPTIONS INTERFACE_LINK_LIBRARIES)
      get_target_property(_hip_iface_opts hip::device ${_hip_iface})
      if(_hip_iface_opts)
        list(FILTER _hip_iface_opts EXCLUDE REGEX "^--offload-arch=")
        foreach(_rocm_arch ${NVTE_ROCM_ARCH_LIST})
          list(APPEND _hip_iface_opts "--offload-arch=${_rocm_arch}")
        endforeach()
        set_property(TARGET hip::device PROPERTY ${_hip_iface} "${_hip_iface_opts}")
      endif()
    endforeach()
  endif()
  list(APPEND transformer_engine_LINKER_LIBS hip::host hip::device roctx64)
  find_package(rccl)
  list(APPEND transformer_engine_LINKER_LIBS rccl)
  if(USE_HIPBLASLT)
    find_package(hipblaslt REQUIRED)
    find_package(hipblas REQUIRED PATHS ${ROCM_PATH})
    target_compile_definitions(transformer_engine PUBLIC USE_HIPBLASLT)
    list(APPEND transformer_engine_LINKER_LIBS roc::hipblaslt hipblas)
  endif()
  if(USE_ROCBLAS)
    find_package(rocblas)
    target_compile_definitions(transformer_engine PUBLIC USE_ROCBLAS)
    list(APPEND transformer_engine_LINKER_LIBS roc::rocblas)
  endif()
  target_link_libraries(transformer_engine PUBLIC ${transformer_engine_LINKER_LIBS})
endif()

# Compiling Userbuffers with native MPI bootstrapping requires linking against MPI
option(NVTE_UB_WITH_MPI "Bootstrap Userbuffers with MPI" OFF)
if (NVTE_UB_WITH_MPI)
    find_package(MPI REQUIRED)
    target_link_libraries(transformer_engine PUBLIC MPI::MPI_CXX)
    target_include_directories(transformer_engine PRIVATE ${MPI_CXX_INCLUDES})
    target_compile_definitions(transformer_engine PUBLIC NVTE_UB_WITH_MPI)
endif()

option(NVTE_ENABLE_NVSHMEM "Enable SHMEM (rocSHMEM on ROCm, NVSHMEM on CUDA)" OFF)
if (NVTE_ENABLE_NVSHMEM)
    if (USE_ROCM)
        set(ROCSHMEM_HOME "$ENV{ROCSHMEM_HOME}" CACHE PATH "Location of the split rocSHMEM installation")
        if (NOT ROCSHMEM_HOME)
            message(FATAL_ERROR "Set ROCSHMEM_HOME to the split rocSHMEM installation")
        endif()
        get_filename_component(ROCSHMEM_HOME "${ROCSHMEM_HOME}" REALPATH)
        set(_rocshmem_include "${ROCSHMEM_HOME}/include")
        set(_rocshmem_lib "${ROCSHMEM_HOME}/lib")
        set(_rocshmem_host "${_rocshmem_lib}/librocshmem_host.so")
        set(_rocshmem_device "${_rocshmem_lib}/librocshmem_device.a")
        foreach(_required IN ITEMS "${_rocshmem_include}/rocshmem/rocshmem.hpp"
                                   "${_rocshmem_host}" "${_rocshmem_device}")
            if (NOT EXISTS "${_required}")
                message(FATAL_ERROR "Required split rocSHMEM artifact is missing: ${_required}")
            endif()
        endforeach()

        find_package(MPI REQUIRED COMPONENTS CXX)
        # HIPify translates the shared CUDA/ROCm wait source. Keep RDC confined to SHMEM TUs.
        add_library(te_rocshmem_device OBJECT
            nvshmem_api/nvshmem_waitkernel.hip)
        set_target_properties(te_rocshmem_device PROPERTIES POSITION_INDEPENDENT_CODE ON)
        target_compile_options(te_rocshmem_device PRIVATE -fgpu-rdc)
        target_compile_definitions(te_rocshmem_device PRIVATE NVTE_ENABLE_NVSHMEM)
        target_include_directories(te_rocshmem_device PRIVATE
            "${_rocshmem_include}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_link_libraries(te_rocshmem_device PRIVATE MPI::MPI_CXX)

        target_sources(transformer_engine PRIVATE $<TARGET_OBJECTS:te_rocshmem_device>)
        # Pass the host DSO by name to the HIP driver. With DTK 26.10 AICC, passing it
        # as a positional file leaves the registration object's fatbin reference resolved
        # by host.so instead of defining the alias for Core's own GPU image.
        target_link_libraries(transformer_engine PRIVATE
            -Wl,--whole-archive "${_rocshmem_device}" -Wl,--no-whole-archive
            "-L${_rocshmem_lib}" -Wl,--no-as-needed -lrocshmem_host -Wl,--as-needed)
        target_link_options(transformer_engine PRIVATE -fgpu-rdc
            -Wl,-u,ROCSHMEM_CTX_DEFAULT -Wl,-u,rocshmem_force_link_device_module)
        set_property(TARGET transformer_engine APPEND PROPERTY BUILD_RPATH "${_rocshmem_lib}")
        set_property(TARGET transformer_engine APPEND PROPERTY INSTALL_RPATH "${_rocshmem_lib}")
        message(STATUS "Using split rocSHMEM libraries from ${_rocshmem_lib}")
    else()
        add_subdirectory(nvshmem_api)
        target_link_libraries(transformer_engine PUBLIC nvshmemapi)
        target_include_directories(transformer_engine PUBLIC ${NVSHMEMAPI_INCLUDE_DIR})
    endif()
endif()

option(NVTE_WITH_CUBLASMP "Use cuBLASMp for tensor parallel GEMMs" OFF)
if (NVTE_WITH_CUBLASMP)

    target_compile_definitions(transformer_engine PRIVATE NVTE_WITH_CUBLASMP)
    target_include_directories(transformer_engine PRIVATE ${CUBLASMP_DIR}/include)
    find_cublasmp_version(CUBLASMP_VERSION CUBLASMP_INCLUDE_DIR ${CUBLASMP_DIR})
    find_library(CUBLASMP_LIB
                 NAMES cublasmp libcublasmp.so libcublasmp.so.0
                 PATHS ${CUBLASMP_DIR}
                 PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu lib/sbsa-linux-gnu lib/x86_64-linux-gnu
                 REQUIRED)
    find_library(NCCL_LIB
                 NAMES nccl libnccl
                 PATH_SUFFIXES lib
                 REQUIRED)
    # cuBLASMp 0.8.1 adds MXFP8 support to the CUDA-graph-safe overlap algos,
    # and NCCL 2.30 is the first release with graph-safe one-sided RMA
    # primitives (ncclPutSignal/ncclWaitSignal) that those algos use.
    if (CUBLASMP_VERSION VERSION_LESS 0.8.1)
      message(FATAL_ERROR
              "NVTE_WITH_CUBLASMP requires cuBLASMp >= 0.8.1, but found cuBLASMp "
              "${CUBLASMP_VERSION} in ${CUBLASMP_INCLUDE_DIR}/cublasmp.h")
    endif()
    if (NCCL_VERSION VERSION_LESS 2.30.0)
      message(FATAL_ERROR
              "NVTE_WITH_CUBLASMP requires NCCL >= 2.30.0 (for graph-capture-safe "
              "one-sided RMA primitives used by cuBLASMp's overlap algorithms), but "
              "found NCCL ${NCCL_VERSION} in ${NCCL_INCLUDE_DIR}/nccl.h")
    endif()
    target_link_libraries(transformer_engine PUBLIC ${NCCL_LIB} ${CUBLASMP_LIB})
    message(STATUS "Using cuBLASMp ${CUBLASMP_VERSION} at: ${CUBLASMP_DIR}")
    message(STATUS "Using NCCL ${NCCL_VERSION} at: ${NCCL_LIB}")
endif()

option(NVTE_WITH_CUSOLVERMP "Use cuSolverMp for distributed Newton-Schulz" OFF)
if (NVTE_WITH_CUSOLVERMP)
    target_compile_definitions(transformer_engine PRIVATE NVTE_WITH_CUSOLVERMP)
    if (USE_ROCM)
        find_package(hipsolvermp 1.0 CONFIG REQUIRED
                     PATHS ${HIPSOLVERMP_DIR}/lib/cmake/hipsolvermp
                     NO_DEFAULT_PATH)
        target_link_libraries(transformer_engine PRIVATE roc::hipsolvermp)
        set_property(TARGET transformer_engine APPEND PROPERTY
             INSTALL_RPATH "$<TARGET_FILE_DIR:roc::hipsolvermp>")
        message(STATUS "Using hipSolverMP at: ${HIPSOLVERMP_DIR}")
    else()
        target_include_directories(transformer_engine PRIVATE ${CUSOLVERMP_DIR}/include)
        find_library(CUSOLVERMP_LIB
                     NAMES cusolverMp libcusolverMp
                     PATHS ${CUSOLVERMP_DIR}
                     PATH_SUFFIXES lib
                     REQUIRED)
        find_library(NCCL_LIB
                     NAMES nccl libnccl
                     PATH_SUFFIXES lib
                     REQUIRED)
        target_link_libraries(transformer_engine PRIVATE ${NCCL_LIB} ${CUSOLVERMP_LIB})
        message(STATUS "Using cuSolverMp at: ${CUSOLVERMP_DIR}")
    endif()
endif()

if (NVTE_WITH_FLUX)
  message(STATUS "Building with Flux: FLUX_ROOT=${FLUX_ROOT}")
  if (NOT FLUX_ROOT)
    message(FATAL_ERROR "NVTE_WITH_FLUX requires FLUX_ROOT to be set.")
  endif()
  target_compile_definitions(transformer_engine PRIVATE NVTE_WITH_FLUX)
  # ProcessGroupNCCL.hpp only declares c10d::ProcessGroupNCCL when PyTorch was built with
  # USE_C10D_NCCL.  Flux builds link Torch manually (not via find_package) to avoid HIP
  # interface compile flags, so we must define this macro for TE translation units.
  target_compile_definitions(transformer_engine PRIVATE USE_C10D_NCCL)
  # Support both source-tree and wheel-installed header layouts:
  # - source tree:   ${FLUX_ROOT}/include/interface, ${FLUX_ROOT}/include/ths_op
  # - wheel package: ${FLUX_ROOT}/include[/interface]
  target_include_directories(transformer_engine PRIVATE
                             "${FLUX_ROOT}/include"
                             "${FLUX_ROOT}/include/interface"
                             "${FLUX_ROOT}/include/ths_op")

  # --- Locate PyTorch headers & libs (required for flux_comm_gemm.cpp) ---
  # We intentionally avoid linking via ${TORCH_LIBRARIES} (imported CMake
  # targets from find_package(Torch)).  On ROCm those targets carry
  # INTERFACE_COMPILE_OPTIONS that define __HIP_NO_HALF_OPERATORS__=1 and
  # __HIP_NO_HALF_CONVERSIONS__=1, which break native __half usage in other
  # TE .hip source files.  Instead we discover Torch's include and lib dirs
  # from Python and link the shared libs directly (-l flags), which carry no
  # compile-option side-effects.
  execute_process(
    COMMAND ${Python_EXECUTABLE} -c
      "import torch, os; d = os.path.dirname(torch.__file__); print(os.path.join(d, 'include'))"
    OUTPUT_VARIABLE _TORCH_INC_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(
    COMMAND ${Python_EXECUTABLE} -c
      "import torch, os; d = os.path.dirname(torch.__file__); print(os.path.join(d, 'include', 'torch', 'csrc', 'api', 'include'))"
    OUTPUT_VARIABLE _TORCH_API_INC_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(
    COMMAND ${Python_EXECUTABLE} -c
      "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))"
    OUTPUT_VARIABLE _TORCH_LIB_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)

  if (EXISTS "${_TORCH_INC_DIR}" AND EXISTS "${_TORCH_LIB_DIR}")
    message(STATUS "NVTE_WITH_FLUX: Torch include=${_TORCH_INC_DIR}  lib=${_TORCH_LIB_DIR}")
    target_include_directories(transformer_engine PRIVATE
                               "${_TORCH_INC_DIR}" "${_TORCH_API_INC_DIR}")
    target_link_directories(transformer_engine PRIVATE "${_TORCH_LIB_DIR}")
    target_link_options(transformer_engine PRIVATE
                        "LINKER:-rpath,${_TORCH_LIB_DIR}")
    if (USE_ROCM)
      target_link_libraries(transformer_engine PRIVATE
                            -ltorch -ltorch_hip -ltorch_cpu -lc10 -lc10_hip)
    else()
      target_link_libraries(transformer_engine PRIVATE
                            -ltorch -ltorch_cuda -ltorch_cpu -lc10 -lc10_cuda)
    endif()
  else()
    message(FATAL_ERROR "NVTE_WITH_FLUX requires PyTorch but could not locate "
                        "torch include/lib dirs via Python (got inc=${_TORCH_INC_DIR} "
                        "lib=${_TORCH_LIB_DIR}).")
  endif()

  # ---- Link libflux_cuda.so directly into libtransformer_engine.so ----
  # bytedance::flux::AGGemm / GemmRS symbols come from libflux_cuda.so (the pure
  # C++ flux runtime, NOT flux_ths_pybind.so).  flux_ths_pybind.so is a Python
  # extension that depends on libtorch_python and the Python C API; linking it
  # would drag Python into every pure-C++ consumer of TE.  libflux_cuda.so has
  # no such Python-C-API dependency, so it's safe to record as DT_NEEDED of TE.
  # With this, the Python preload in transformer_engine/common/__init__.py
  # (_preload_flux_dependencies) becomes a defensive fallback rather than the
  # primary resolution mechanism.
  execute_process(
    COMMAND ${Python_EXECUTABLE} -c
      "import importlib.util, os; s = importlib.util.find_spec('flux'); print(os.path.join(os.path.dirname(s.origin), 'lib') if s else '')"
    OUTPUT_VARIABLE _FLUX_LIB_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_library(_FLUX_RUNTIME_LIB
    NAMES flux_cuda
    PATHS "${_FLUX_LIB_DIR}"
    NO_DEFAULT_PATH)
  if (NOT _FLUX_RUNTIME_LIB)
    find_library(_FLUX_RUNTIME_LIB NAMES flux_cuda)
  endif()
  if (NOT _FLUX_RUNTIME_LIB)
    message(FATAL_ERROR "NVTE_WITH_FLUX requires libflux_cuda.so but could not "
                        "locate it via Python `flux` package (_FLUX_LIB_DIR="
                        "${_FLUX_LIB_DIR}) nor standard system paths.")
  endif()
  message(STATUS "NVTE_WITH_FLUX: libflux_cuda.so = ${_FLUX_RUNTIME_LIB}")
  target_link_libraries(transformer_engine PRIVATE "${_FLUX_RUNTIME_LIB}")
  if (_FLUX_LIB_DIR AND EXISTS "${_FLUX_LIB_DIR}")
    target_link_options(transformer_engine PRIVATE "LINKER:-rpath,${_FLUX_LIB_DIR}")
  endif()

  # NOTE: we intentionally still do NOT link flux_ths_pybind.so.
  # That .so is a Python extension that references the Python C API; placing it
  # in DT_NEEDED would force every consumer of libtransformer_engine.so
  # (including pure-C++ test binaries) to transitively load Python — causing
  # "undefined symbol: PyByteArray_Type".  All flux symbols TE actually
  # references (bytedance::flux::AGGemm / GemmRS) live in libflux_cuda.so
  # linked above.
  target_link_libraries(transformer_engine PRIVATE dl)
  if (FLUX_THS_SO)
    message(STATUS "Flux pybind .so (Python-side preload helper, NOT linked): ${FLUX_THS_SO}")
  endif()
endif()

if (USE_CUDA)
  # Hack to enable dynamic loading in cuDNN frontend
  target_compile_definitions(transformer_engine PUBLIC NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING)
endif()

# -- NCCL EP (on by default, HT mode only) ---------------------------------
# Set -DNVTE_WITH_NCCL_EP=OFF (or NVTE_WITH_NCCL_EP=0 in setup.py) to
# skip NCCL EP entirely - useful on older images whose system NCCL is below
# the 2.30.4 EP minimum.
option(NVTE_WITH_NCCL_EP "Build and package the runtime-loaded NCCL EP library" ON)
if(NVTE_WITH_NCCL_EP)
# SM>=90 and NCCL>=2.30.4 are gated at runtime in EPBackend::initialize.
# -- NCCL EP headers --------------------------------------------------------
# Headers + libs are produced by the in-tree 3rdparty/nccl-extensions submodule build
# (auto-built by setup.py via build_nccl_ep_submodule).
set(NCCL_EP_SUBMODULE_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/../../3rdparty/nccl-extensions")
set(NCCL_EP_INCLUDE_DIR "${NCCL_EP_SUBMODULE_ROOT}/build/include")
if(NOT EXISTS "${NCCL_EP_INCLUDE_DIR}/nccl_ep.h")
  message(FATAL_ERROR
    "NCCL EP header not found at ${NCCL_EP_INCLUDE_DIR}/nccl_ep.h. "
    "Run `git submodule update --init --recursive` and rebuild TE.")
endif()
message(STATUS "NCCL EP headers: ${NCCL_EP_INCLUDE_DIR}")

# -- libnccl_ep.so ----------------------------------------------------------
# Loaded on demand by EPBackend only after it verifies NCCL >= 2.30.4. Keeping
# NCCL EP out of libtransformer_engine.so allows non-EP users to run with older
# NCCL versions even when the core library uses eager symbol binding.
set(NCCL_EP_LIB_DIR "${NCCL_EP_SUBMODULE_ROOT}/build/lib")
find_file(NCCL_EP_SHARED_LINK
    NAMES libnccl_ep.so
    HINTS ${NCCL_EP_LIB_DIR}
    NO_DEFAULT_PATH
    REQUIRED)
file(REAL_PATH "${NCCL_EP_SHARED_LINK}" NCCL_EP_SHARED_LIB)

# -- NCCL core library -------------------------------------------------------
if(NOT NCCL_LIB)
  find_library(NCCL_LIB
      NAMES nccl libnccl
      PATH_SUFFIXES lib lib64
      REQUIRED)
endif()

target_include_directories(transformer_engine PRIVATE
    ${NCCL_EP_INCLUDE_DIR})

# libtransformer_engine.so uses only the baseline NCCL API directly. NCCL EP's
# newer symbols remain isolated in libnccl_ep.so until EP is initialized.
target_link_libraries(transformer_engine PUBLIC ${NCCL_LIB})

target_sources(transformer_engine PRIVATE
    ep/ep_backend.cpp
    ep/ep_api.cpp
    ep/nccl_ep_provider.cpp)
target_compile_definitions(transformer_engine PRIVATE NVTE_WITH_NCCL_EP)

message(STATUS "NCCL EP enabled (runtime-loaded library): ${NCCL_EP_SHARED_LIB}")
message(STATUS "NCCL EP include: ${NCCL_EP_INCLUDE_DIR}")
else()
  # NCCL EP off: ep_api.cpp's #else branch exports throwing nvte_ep_* stubs.
  target_sources(transformer_engine PRIVATE ep/ep_api.cpp)
  message(STATUS "NCCL EP disabled (NVTE_WITH_NCCL_EP=OFF) - using nvte_ep_* stubs")
endif()

# Number of philox4x32 rounds for stochastic rounding (build-time constant).
set(NVTE_BUILD_NUM_PHILOX_ROUNDS_STR $ENV{NVTE_BUILD_NUM_PHILOX_ROUNDS})
if (NOT NVTE_BUILD_NUM_PHILOX_ROUNDS_STR)
  set(NVTE_BUILD_NUM_PHILOX_ROUNDS_STR "10")
endif()
if (NOT NVTE_BUILD_NUM_PHILOX_ROUNDS_STR MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR
          "Environment variable NVTE_BUILD_NUM_PHILOX_ROUNDS must be a positive integer, "
          "but got '${NVTE_BUILD_NUM_PHILOX_ROUNDS_STR}'.")
endif()
set(NVTE_BUILD_NUM_PHILOX_ROUNDS ${NVTE_BUILD_NUM_PHILOX_ROUNDS_STR})

target_compile_definitions(transformer_engine
                           PUBLIC NVTE_BUILD_NUM_PHILOX_ROUNDS=${NVTE_BUILD_NUM_PHILOX_ROUNDS})
message(STATUS "Philox rounds for stochastic rounding: ${NVTE_BUILD_NUM_PHILOX_ROUNDS}")

# Hack to enable dynamic loading in cuDNN frontend
target_compile_definitions(transformer_engine PUBLIC NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING)

# Helper functions to make header files with C++ strings
function(make_string_header STRING STRING_NAME)
    configure_file(util/string_header.h.in
                   "string_headers/${STRING_NAME}.h"
                   @ONLY)
endfunction()
function(make_string_header_from_file file_ STRING_NAME)
    file(READ "${file_}" STRING)
    configure_file(util/string_header.h.in
                   "string_headers/${STRING_NAME}.h"
                   @ONLY)
endfunction()

# Header files with C++ strings
if(USE_CUDA)
  list(GET CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES 0 cuda_include_path)
  make_string_header("${cuda_include_path}"
                     string_path_cuda_include)
  make_string_header_from_file(transpose/rtc/cast_transpose_fusion.cu
                               string_code_transpose_rtc_cast_transpose_fusion_cu)
  make_string_header_from_file(transpose/rtc/cast_transpose.cu
                               string_code_transpose_rtc_cast_transpose_cu)
  make_string_header_from_file(transpose/rtc/transpose.cu
                               string_code_transpose_rtc_transpose_cu)
  make_string_header_from_file(transpose/rtc/swap_first_dims.cu
                               string_code_transpose_rtc_swap_first_dims_cu)                             
  make_string_header_from_file(fused_softmax/scaled_masked_softmax.cu
                               string_code_fused_softmax_scaled_masked_softmax_cu)
  make_string_header_from_file(fused_softmax/scaled_upper_triang_masked_softmax.cu
                               string_code_fused_softmax_scaled_upper_triang_masked_softmax_cu)
  make_string_header_from_file(fused_softmax/scaled_aligned_causal_masked_softmax.cu
                               string_code_fused_softmax_scaled_aligned_causal_masked_softmax_cu)
  make_string_header_from_file(utils.cuh
                               string_code_utils_cuh)
else()
  make_string_header_from_file(transpose/rtc/cast_transpose_fusion.hip
                              string_code_transpose_rtc_cast_transpose_fusion_cu)
  make_string_header_from_file(transpose/rtc/cast_transpose.hip
                              string_code_transpose_rtc_cast_transpose_cu)
  make_string_header_from_file(transpose/rtc/transpose.hip
                              string_code_transpose_rtc_transpose_cu)
  make_string_header_from_file(transpose/rtc/swap_first_dims.hip
                              string_code_transpose_rtc_swap_first_dims_cu)
  make_string_header_from_file(fused_softmax/scaled_masked_softmax.hip
                               string_code_fused_softmax_scaled_masked_softmax_cu)
  make_string_header_from_file(fused_softmax/scaled_upper_triang_masked_softmax.hip
                               string_code_fused_softmax_scaled_upper_triang_masked_softmax_cu)
  make_string_header_from_file(fused_softmax/scaled_aligned_causal_masked_softmax.hip
                               string_code_fused_softmax_scaled_aligned_causal_masked_softmax_cu)
  make_string_header_from_file(utils_hip.cuh
                               string_code_utils_cuh)
endif()

make_string_header_from_file(util/math.h
                             string_code_util_math_h)

# Norm NVRTC bundled headers + RTC source files
make_string_header_from_file(normalization/kernel_params.h
                             string_code_normalization_kernel_params_h)
if(USE_CUDA)
  make_string_header_from_file(normalization/kernel_traits.h
                               string_code_normalization_kernel_traits_h)
  make_string_header_from_file(normalization/layernorm/ln_fwd_kernels.cuh
                               string_code_normalization_layernorm_ln_fwd_kernels_cuh)
  make_string_header_from_file(normalization/layernorm/ln_bwd_kernels.cuh
                               string_code_normalization_layernorm_ln_bwd_kernels_cuh)
  make_string_header_from_file(normalization/rmsnorm/rmsnorm_fwd_kernels.cuh
                               string_code_normalization_rmsnorm_rmsnorm_fwd_kernels_cuh)
  make_string_header_from_file(normalization/rmsnorm/rmsnorm_bwd_kernels.cuh
                               string_code_normalization_rmsnorm_rmsnorm_bwd_kernels_cuh)
  make_string_header_from_file(normalization/layernorm/rtc/ln_fwd_kernel.cu
                               string_code_normalization_layernorm_rtc_ln_fwd_kernel_cu)
  make_string_header_from_file(normalization/layernorm/rtc/ln_bwd_kernel.cu
                               string_code_normalization_layernorm_rtc_ln_bwd_kernel_cu)
  make_string_header_from_file(normalization/rmsnorm/rtc/rmsnorm_fwd_kernel.cu
                               string_code_normalization_rmsnorm_rtc_rmsnorm_fwd_kernel_cu)
  make_string_header_from_file(normalization/rmsnorm/rtc/rmsnorm_bwd_kernel.cu
                               string_code_normalization_rmsnorm_rtc_rmsnorm_bwd_kernel_cu)
else()
  make_string_header_from_file(normalization/kernel_traits_hip.h
                               string_code_normalization_kernel_traits_h)
  make_string_header_from_file(normalization/layernorm/ln_fwd_kernels_hip.cuh
                               string_code_normalization_layernorm_ln_fwd_kernels_cuh)
  make_string_header_from_file(normalization/layernorm/ln_bwd_kernels_hip.cuh
                               string_code_normalization_layernorm_ln_bwd_kernels_cuh)
  make_string_header_from_file(normalization/rmsnorm/rmsnorm_fwd_kernels_hip.cuh
                               string_code_normalization_rmsnorm_rmsnorm_fwd_kernels_cuh)
  make_string_header_from_file(normalization/rmsnorm/rmsnorm_bwd_kernels_hip.cuh
                               string_code_normalization_rmsnorm_rmsnorm_bwd_kernels_cuh)
  make_string_header_from_file(normalization/layernorm/rtc/ln_fwd_kernel.hip
                               string_code_normalization_layernorm_rtc_ln_fwd_kernel_cu)
  make_string_header_from_file(normalization/layernorm/rtc/ln_bwd_kernel.hip
                               string_code_normalization_layernorm_rtc_ln_bwd_kernel_cu)
  make_string_header_from_file(normalization/rmsnorm/rtc/rmsnorm_fwd_kernel.hip
                               string_code_normalization_rmsnorm_rtc_rmsnorm_fwd_kernel_cu)
  make_string_header_from_file(normalization/rmsnorm/rtc/rmsnorm_bwd_kernel.hip
                               string_code_normalization_rmsnorm_rtc_rmsnorm_bwd_kernel_cu)
endif()
target_include_directories(transformer_engine PRIVATE
                           "${CMAKE_CURRENT_BINARY_DIR}/string_headers")

option(NVTE_BUILD_LEGACY_STATIC_FUSED_SOFTMAX
       "Also compile legacy static fused softmax kernels for NVTE_DISABLE_NVRTC fallback"
       OFF)
target_compile_definitions(transformer_engine
                           PRIVATE
                           NVTE_BUILD_LEGACY_STATIC_FUSED_SOFTMAX=$<BOOL:${NVTE_BUILD_LEGACY_STATIC_FUSED_SOFTMAX}>)

# Default OFF: LayerNorm/RMSNorm require NVRTC. Set ON to additionally compile
# the legacy static template instantiations, which are selected only when
# NVTE_DISABLE_NVRTC=1 at runtime. This compiles all 556
# REGISTER_NORM_LAUNCHER variants up front.
option(NVTE_BUILD_LEGACY_STATIC_NORM
       "Also compile static norm kernels for NVTE_DISABLE_NVRTC fallback"
       OFF)
target_compile_definitions(transformer_engine
                           PRIVATE
                           NVTE_BUILD_LEGACY_STATIC_NORM=$<BOOL:${NVTE_BUILD_LEGACY_STATIC_NORM}>)

# Compiler options
set(nvte_sources_with_fast_math)
list(APPEND nvte_sources_with_fast_math fused_softmax/scaled_masked_softmax.cu
                                        fused_softmax/scaled_upper_triang_masked_softmax.cu
                                        fused_softmax/scaled_aligned_causal_masked_softmax.cu
                                        multi_tensor/adam.cu
                                        multi_tensor/compute_scale.cu
                                        multi_tensor/l2norm.cu
                                        multi_tensor/scale.cu
                                        multi_tensor/sgd.cu
                                        fused_attn/flash_attn.cu
                                        fused_attn/context_parallel.cu
                                        fused_attn/kv_cache.cu)

option(NVTE_BUILD_ACTIVATION_WITH_FAST_MATH "Compile activation kernels with --use_fast_math option" OFF)
if (NVTE_BUILD_ACTIVATION_WITH_FAST_MATH)
  list(APPEND nvte_sources_with_fast_math activation/gelu.cu
                                          activation/gelu_dbias.cu
                                          activation/gelu_grouped.cu
                                          activation/gelu_grouped_bwd.cu
                                          activation/gelu_grouped_dbias.cu
                                          activation/qgelu_grouped.cu
                                          activation/qgelu_grouped_bwd.cu
                                          activation/qgelu_grouped_dbias.cu
                                          activation/glu.cu
                                          activation/relu.cu
                                          activation/relu_dbias.cu
                                          activation/relu_grouped.cu
                                          activation/relu_grouped_bwd.cu
                                          activation/relu_grouped_dbias.cu
                                          activation/srelu_grouped.cu
                                          activation/srelu_grouped_bwd.cu
                                          activation/srelu_grouped_dbias.cu
                                          activation/scaled_activation.cu
                                          activation/scaled_clamped_swiglu_grouped.cu
                                          activation/scaled_srelu.cu
                                          activation/scaled_swiglu.cu
                                          activation/scaled_swiglu_grouped.cu
                                          activation/swiglu.cu
                                          activation/swiglu_dbias.cu
                                          activation/swiglu_grouped.cu
                                          activation/swiglu_grouped_bwd.cu
                                          activation/swiglu_grouped_dbias.cu)
endif()
if(USE_CUDA)
  foreach(cuda_source IN LISTS nvte_sources_with_fast_math)
    set_property(
      SOURCE ${cuda_source}
      APPEND
      PROPERTY
      COMPILE_OPTIONS "--use_fast_math")
  endforeach()

  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")
else()
  option(NVTE_BUILD_SUPPRESS_UNUSED_WARNING "Suppress unused* wanings while build" ON)
  option(NVTE_BUILD_SUPPRESS_RETURN_TYPE_WARNING "Suppress return type waning while build" OFF)
  option(NVTE_BUILD_SUPPRESS_SIGN_COMPARE_WARNING "Suppress sign compare waning while build" OFF)
  if(NVTE_BUILD_SUPPRESS_UNUSED_WARNING)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Wno-unused-result -Wno-unused-function -Wno-unused-private-field -Wno-unused-variable")
  endif()
  if(NVTE_BUILD_SUPPRESS_RETURN_TYPE_WARNING)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Wno-return-type")
  endif()
  if(NVTE_BUILD_SUPPRESS_SIGN_COMPARE_WARNING)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Wno-sign-compare")
  endif()
  set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -O3")
  set(HIP_HCC_FLAGS "${CMAKE_HIP_FLAGS} -mavx2 -mf16c -mfma -std=c++17")
  set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -ffp-contract=fast -fno-rounding-math -fno-signed-zeros -fno-trapping-math -fno-math-errno")

  # Ask hcc to generate device code during compilation so we can use
  # host linker to link.
  set(HIP_HCC_FLAGS "${HIP_HCC_FLAGS} -fno-gpu-rdc -w")
  foreach(rocm_arch ${CMAKE_HIP_ARCHITECTURES})
    # if CMAKE_CXX_FLAGS has --offload-arch set already, better to rm first
    set(HIP_HCC_FLAGS "${HIP_HCC_FLAGS} --offload-arch=${rocm_arch}")
  endforeach()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${HIP_HCC_FLAGS}")
endif()

# Compress every embedded cubin. CUDA 13 supports size-optimized compression
# without imposing an additional driver requirement. Keep CUDA 12 on its
# legacy/default compression mode to preserve compatibility with pre-12.4 drivers.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xfatbin -compress-all")
if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --compress-mode=size")
endif()

# Number of parallel build jobs
if($ENV{MAX_JOBS})
  set(BUILD_JOBS_STR $ENV{MAX_JOBS})
elseif($ENV{NVTE_BUILD_MAX_JOBS})
  set(BUILD_JOBS_STR $ENV{NVTE_BUILD_MAX_JOBS})
else()
  set(BUILD_JOBS_STR "max")
endif()
message(STATUS "Parallel build jobs: ${BUILD_JOBS_STR}")

# Number of threads per parallel build job
set(BUILD_THREADS_PER_JOB $ENV{NVTE_BUILD_THREADS_PER_JOB})
if (NOT BUILD_THREADS_PER_JOB)
  set(BUILD_THREADS_PER_JOB 1)
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --threads ${BUILD_THREADS_PER_JOB}")
message(STATUS "Threads per parallel build job: ${BUILD_THREADS_PER_JOB}")

# Install library
install(TARGETS transformer_engine DESTINATION .)
if(NVTE_WITH_NCCL_EP)
  # Install a real file rather than the build-tree symlink so wheel packaging
  # does not need to preserve the versioned symlink chain.
  install(FILES "${NCCL_EP_SHARED_LIB}"
          DESTINATION .
          RENAME libnccl_ep.so)
  # NCCL EP JIT compilation requires both the public header root and staged
  # device headers under NCCL_EP_HOME/include/nccl_ep.
  install(FILES "${NCCL_EP_INCLUDE_DIR}/nccl_ep.h"
          DESTINATION nccl_ep/include)
  install(DIRECTORY "${NCCL_EP_INCLUDE_DIR}/nccl_ep"
          DESTINATION nccl_ep/include)
endif()

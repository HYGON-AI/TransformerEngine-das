# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

# mkdir build && cd build && CXX=hipcc cmake ../
cmake_minimum_required(VERSION 3.18)

option(USE_ROCM "Use ROCm" ON)

if(USE_ROCM)
  if((EXISTS "/opt/dtk/") OR (EXISTS $ENV{ROCM_PATH}))
    message(STATUS "USE_ROCM ${USE_ROCM}")
  else()
    message(FATAL_ERROR "Could not ROCm installation")
  endif()

  # Disable Asserts In Code (Can't use asserts on HIP stack.)
  add_compile_definitions(NDEBUG)
  add_compile_definitions(USE_ROCM)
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

  if(NOT DEFINED ENV{NVTE_MXFP4_TYPE_SUPPORTED})
    if("${NVTE_ROCM_ARCH_LIST}" MATCHES "gfx92a|gfx946")
      set(NVTE_MXFP4_TYPE_SUPPORTED 1)
    else()
      set(NVTE_MXFP4_TYPE_SUPPORTED 0)
    endif()
  else()
    set(NVTE_MXFP4_TYPE_SUPPORTED "$ENV{NVTE_MXFP4_TYPE_SUPPORTED}")
  endif()
  if(NVTE_MXFP4_TYPE_SUPPORTED STREQUAL "1")
    add_compile_definitions(MXFP4_TYPE_SUPPORTED=1)
    message(STATUS "C++ UT: enabling standard MXFP4 pass (MXFP4_TYPE_SUPPORTED=1)")
  endif()


  set(CMAKE_CXX_STANDARD 17)

  project(transformer_engine_tests LANGUAGES HIP CXX)
  # Ask hcc to generate device code during compilation so we can use
  # host linker to link.
  set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -fno-gpu-rdc -Wno-defaulted-function-deleted -Wno-unused-result -Wno-unused-value -ftemplate-backtrace-limit=0")
else()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
      set(CMAKE_CUDA_ARCHITECTURES 75 80 89 90 100 120)
    else ()
      set(CMAKE_CUDA_ARCHITECTURES 75 80 89 90)
    endif()
  endif()


  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  project(transformer_engine_tests LANGUAGES CUDA CXX)
endif()

add_subdirectory(../../3rdparty/googletest ${PROJECT_BINARY_DIR}/googletest)

enable_testing()

include_directories(${gtest_SOURCE_DIR}/include ${gtest_SOURCE_DIR})

if(NOT DEFINED TE_LIB_PATH)
    execute_process(COMMAND bash -c "python3 -c 'import torch; import transformer_engine as te; print(te.__file__)'"
                    OUTPUT_VARIABLE TE_LIB_FILE
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
    get_filename_component(TE_LIB_PATH ${TE_LIB_FILE} DIRECTORY)
endif()

find_library(TE_LIB NAMES transformer_engine PATHS "${TE_LIB_PATH}/.." ${TE_LIB_PATH} ENV TE_LIB_PATH REQUIRED)

message(STATUS "Found transformer_engine library: ${TE_LIB}")
include_directories(../../transformer_engine/common/include)
include_directories(../../transformer_engine/common)
include_directories(../../transformer_engine)
include_directories(${CMAKE_SOURCE_DIR})

if(USE_ROCM)
  # hip-config.cmake reads GPU_TARGETS during find_package and appends
  # --offload-arch=... to hip::device. Must override BEFORE find_package.
  set(AMDGPU_TARGETS "${NVTE_ROCM_ARCH_LIST}" CACHE STRING "HCU targets to compile for" FORCE)
  set(GPU_TARGETS "${AMDGPU_TARGETS}" CACHE STRING "GPU targets to compile for" FORCE)

  find_package(hip REQUIRED)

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
else()
  find_package(CUDAToolkit REQUIRED)
  include(${CMAKE_SOURCE_DIR}/../../transformer_engine/common/cmake/cuDNN.cmake)
endif()

add_subdirectory(operator)
add_subdirectory(util)

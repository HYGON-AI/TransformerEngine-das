# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

cmake_minimum_required(VERSION 3.18)

option(USE_CUDA "Use CUDA" ON)
option(USE_ROCM "Use ROCm" OFF)

# ---- ROCm auto-detection ----
if(((EXISTS "/opt/dtk/") OR (DEFINED ENV{ROCM_PATH})) AND NOT (EXISTS "/bin/nvcc"))
  message(STATUS "ROCm/DTK detected")
  set(USE_ROCM ON)
  set(USE_CUDA OFF)
  add_definitions(-DNDEBUG)
  add_definitions(-DUSE_ROCM)
else()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
      set(CMAKE_CUDA_ARCHITECTURES 75 80 89 90 100 120)
    else()
      set(CMAKE_CUDA_ARCHITECTURES 75 80 89 90)
    endif()
  endif()
endif()

set(CMAKE_CXX_STANDARD 17)
if(USE_CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  project(transformer_engine_distributed_tests LANGUAGES CUDA CXX)
else()
  # This subproject has NO device kernels (.hip / __global__). Use plain CXX.
  # Do NOT mirror tests/cpp's "foreach(rocm_arch) --offload-arch" pattern here:
  # that forces hipcc to device-compile torch headers for every gfx → amdgcn-link OOM.
  # hipcc/dcc compiling a .cpp without --offload-arch treats it as host code — which is
  # exactly what we need. HIP runtime API (hipSetDevice etc.) comes from hip::host below.
  project(transformer_engine_distributed_tests LANGUAGES CXX)
endif()

message(STATUS "USE_CUDA = ${USE_CUDA}")
message(STATUS "USE_ROCM = ${USE_ROCM}")

find_package(Python3 COMPONENTS Interpreter REQUIRED)
message(STATUS "Python3 executable: ${Python3_EXECUTABLE}")

# ---- GTest ----
add_subdirectory(../../3rdparty/googletest ${PROJECT_BINARY_DIR}/googletest)
enable_testing()
include_directories(${gtest_SOURCE_DIR}/include ${gtest_SOURCE_DIR})

# ---- Find TE library ----
# Caller must point us at libtransformer_engine.so via -DTE_LIB_PATH=... or
# the TE_LIB_PATH environment variable.  As of TE 2.12 the wheel install dir
# (e.g. /usr/local/lib/python3.10/dist-packages/transformer_engine/) differs
# from the source tree, so auto-discovery via `python -c 'import
# transformer_engine'` is unreliable.
if(NOT DEFINED TE_LIB_PATH AND NOT DEFINED ENV{TE_LIB_PATH})
  message(FATAL_ERROR
    "TE_LIB_PATH is not set.  Pass -DTE_LIB_PATH=<dir-of-libtransformer_engine.so> "
    "(or export TE_LIB_PATH=...) at configure time, e.g.\n"
    "  cmake -S tests/cpp_distributed -B tests/cpp_distributed/build "
    "-DTE_LIB_PATH=/usr/local/lib/python3.10/dist-packages/transformer_engine")
endif()

find_library(TE_LIB NAMES transformer_engine
  PATHS ${TE_LIB_PATH} ENV TE_LIB_PATH
  NO_DEFAULT_PATH
  REQUIRED)

message(STATUS "Found transformer_engine library: ${TE_LIB}")

include_directories(../../transformer_engine/common/include)
include_directories(../../transformer_engine/common)
include_directories(../../transformer_engine)
include_directories(${CMAKE_SOURCE_DIR})

# ---- Platform-specific deps ----
if(USE_CUDA)
  find_package(CUDAToolkit REQUIRED)
else()
  find_package(hip REQUIRED)
  # test_comm_gemm builds hipified .cu + test_common.hip (device code). Enable HIP as a
  # second language while keeping project() as CXX-only so extra test compilation paths
  # are not forced through multi-arch HIP device compilation of Torch headers.
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
    if(DEFINED ENV{NVTE_ROCM_ARCH} AND NOT "$ENV{NVTE_ROCM_ARCH}" STREQUAL "")
      string(REGEX REPLACE "[,; ]+" ";" CMAKE_HIP_ARCHITECTURES "$ENV{NVTE_ROCM_ARCH}")
    else()
      set(CMAKE_HIP_ARCHITECTURES gfx906 gfx926 gfx928 gfx936 gfx938)
    endif()
  endif()
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  enable_language(HIP)
endif()

find_package(MPI REQUIRED)

# ===============================================================
# comm+GEMM test (CUDA or ROCm trial)
# ===============================================================
if(USE_CUDA OR USE_ROCM)
  if(USE_ROCM)
    # test_common.cu is CUDA-oriented; hipify in-tree (same mechanism as tests/cpp/operator).
    # Generates tests/cpp/test_common.hip (+ headers) at configure time — no hand copy, no
    # prerequisite configure of the full tests/cpp project.
    set(_NVTE_TE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
    list(APPEND CMAKE_MODULE_PATH "${_NVTE_TE_ROOT}/3rdparty/hipify_torch/cmake")
    include(Hipify)
    file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../cpp" _NVTE_TESTS_CPP_DIR)
    file(REAL_PATH "${_NVTE_TE_ROOT}/transformer_engine/common/include" _NVTE_HI1)
    file(REAL_PATH "${_NVTE_TE_ROOT}/transformer_engine/common" _NVTE_HI2)
    hipify(CUDA_SOURCE_DIR "${_NVTE_TESTS_CPP_DIR}"
      HEADER_INCLUDE_DIR ${_NVTE_HI1} ${_NVTE_HI2}
      CUSTOM_MAP_FILE "${_NVTE_TE_ROOT}/hipify_custom_map.json")
    get_hipified_list("../cpp/test_common.cu" NVTE_TEST_COMMON_HIP)
    message(STATUS "cpp_distributed: hipified test_common -> ${NVTE_TEST_COMMON_HIP}")

    add_executable(test_comm_gemm
                   test_comm_gemm.cu
                   ${NVTE_TEST_COMMON_HIP})
    set_source_files_properties(test_comm_gemm.cu ${NVTE_TEST_COMMON_HIP}
      PROPERTIES LANGUAGE HIP)
  else()
    add_executable(test_comm_gemm
                   test_comm_gemm.cu
                   ../cpp/test_common.cu)
  endif()
  find_package(OpenMP REQUIRED)
  if(USE_ROCM)
    find_library(NCCL_LIB
      NAMES rccl nccl librccl libnccl
      PATHS ENV ROCM_PATH
      PATH_SUFFIXES lib
      REQUIRED)
  else()
    # -- NCCL core ----------------------------------------------------------------
    # Anchor on libnccl and derive nccl.h from the same install prefix so the
    # header and library can't drift across installs.
    find_library(NCCL_LIB
      NAMES nccl libnccl
      HINTS /opt/nvidia/nccl/lib /opt/nvidia/nccl/lib64
      /usr/local/nccl/lib /usr/local/nccl/lib64
      PATH_SUFFIXES lib lib64
      REQUIRED)
      get_filename_component(_nccl_lib_dir "${NCCL_LIB}" DIRECTORY)
      set(NCCL_PREFIX "${_nccl_lib_dir}")
      while(NCCL_PREFIX AND NOT EXISTS "${NCCL_PREFIX}/include/nccl.h")
        get_filename_component(_nccl_parent "${NCCL_PREFIX}" DIRECTORY)
        if(_nccl_parent STREQUAL NCCL_PREFIX)
          break()
	endif()
	  set(NCCL_PREFIX "${_nccl_parent}")
	endwhile()
	find_path(NCCL_INCLUDE_DIR nccl.h
		  HINTS "${NCCL_PREFIX}/include"
		  NO_DEFAULT_PATH)
    if(NOT NCCL_INCLUDE_DIR)
      message(FATAL_ERROR
      "nccl.h not found under the prefix of ${NCCL_LIB}.")
    endif()
  endif()
  target_include_directories(test_comm_gemm PRIVATE
    ${MPI_CXX_INCLUDE_PATH} $ENV{CUBLASMP_HOME}/include)
  # If libtransformer_engine.so was built with NVTE_WITH_FLUX=1, it now carries
  # DT_NEEDED entries for libtorch* and libflux_cuda.so (with rpath set in
  # transformer_engine/common/CMakeLists.txt).  We still add rpath-link to the
  # PyTorch lib dir here so the *static* linker can resolve transitive UND
  # symbols at link time without requiring LD_LIBRARY_PATH.  --allow-shlib-
  # undefined is a safety net for anything we miss.
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
      "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))"
    OUTPUT_VARIABLE _TE_TEST_TORCH_LIB_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _te_test_torch_rc)
  if(_te_test_torch_rc EQUAL 0 AND EXISTS "${_TE_TEST_TORCH_LIB_DIR}")
    message(STATUS "test_comm_gemm: PyTorch lib dir (rpath-link for TE+Flux): ${_TE_TEST_TORCH_LIB_DIR}")
    target_link_directories(test_comm_gemm PRIVATE "${_TE_TEST_TORCH_LIB_DIR}")
    target_link_options(test_comm_gemm PRIVATE
      "LINKER:-rpath-link,${_TE_TEST_TORCH_LIB_DIR}"
      "LINKER:--allow-shlib-undefined")
  endif()

  if(USE_ROCM)
    list(APPEND test_comm_gemm_LINKER_LIBS
      hip::host
      hip::device
      GTest::gtest_main
      ${TE_LIB}
      hip::hiprtc
      ${NCCL_LIB}
      OpenMP::OpenMP_CXX
      MPI::MPI_CXX)
  else()
    list(APPEND test_comm_gemm_LINKER_LIBS
      CUDA::cuda_driver
      CUDA::cudart
      GTest::gtest_main
      ${TE_LIB}
      CUDA::nvrtc
      ${NCCL_LIB}
      OpenMP::OpenMP_CXX
      MPI::MPI_CXX)
  endif()
    target_link_libraries(test_comm_gemm PUBLIC ${test_comm_gemm_LINKER_LIBS})
    target_compile_options(test_comm_gemm PRIVATE -O2 -fopenmp)

    include(GoogleTest)
    gtest_discover_tests(test_comm_gemm DISCOVERY_TIMEOUT 600)

  if(USE_CUDA)
    # -- EP distributed tests ------------------------------------------------------
    # Launched via mpirun; ncclUniqueId exchange uses MPI_Bcast (see test_ep_common.h).
    # The test binary only uses NCCL core symbols (ncclMemAlloc, ncclCommWindow*);
    # all ncclEp* calls live behind TE's public <transformer_engine/ep.h>, which is
    # backed by the runtime-loaded libnccl_ep.so library.
    message(STATUS "EP test: NCCL headers: ${NCCL_INCLUDE_DIR}")
    set(EP_TEST_COMMON_INCLUDES
        ${NCCL_INCLUDE_DIR}
        ${MPI_CXX_INCLUDE_PATH}
        ../../transformer_engine/common/include
        ../../transformer_engine/common
        ${CMAKE_CURRENT_SOURCE_DIR})

    # nvrtc must follow TE_LIB so symbols referenced from libtransformer_engine.so
    # (loaded via dlopen in Python; not in its DT_NEEDED) resolve through nvrtc.
    set(EP_TEST_COMMON_LIBS
        CUDA::cuda_driver
        CUDA::cudart
        GTest::gtest
        ${TE_LIB}
        CUDA::nvrtc
        ${NCCL_LIB}
        MPI::MPI_CXX
        OpenMP::OpenMP_CXX)

    # -- EP distributed tests (per-op + full pipeline + zero-copy symm) -----------
    add_executable(test_ep test_ep.cu ../cpp/test_common.cu)
    target_include_directories(test_ep PRIVATE ${EP_TEST_COMMON_INCLUDES})
    target_link_libraries(test_ep PUBLIC ${EP_TEST_COMMON_LIBS})

    # Do NOT use gtest_discover_tests - these binaries require multi-process
    # launch via run_test_ep.sh, not direct single-process execution.
    message(STATUS "EP distributed tests enabled (NCCL EP loaded from libnccl_ep.so at runtime)")
  endif()
endif()

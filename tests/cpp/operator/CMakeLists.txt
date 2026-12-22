# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

list(APPEND test_cuda_sources
            test_cast.cu
            test_cast_current_scaling.cu
            test_cast_current_scaling_grouped.cu
            test_cast_dbias.cu
            test_cast_dbias_dgelu.cu
            test_cast_gated_swiglu.cu
            test_cast_mxfp8_gated_swiglu.cu
            test_qdq.cu
            test_cast_mxfp8.cu
            test_cast_mxfp8_grouped.cu
            test_cast_mxfp8_grouped_scaled_swiglu.cu
            test_cast_nvfp4_transpose.cu
            test_cast_float8blockwise.cu
            test_cast_float8blockwise_grouped.cu
            test_dequantize_mxfp8.cu
            test_dequantize_mxfp8_grouped.cu
            test_fused_group_requantize_mxfp8.cu
            test_dequantize_float8blockwise_grouped.cu
            test_dequantize_nvfp4.cu
            test_transpose.cu
            test_cast_transpose.cu
            test_cast_transpose_current_scaling.cu
            test_cast_transpose_dbias.cu
            test_cast_transpose_dbias_dgelu.cu
            test_cast_transpose_dgeglu.cu
            test_act.cu
            test_scaled_activation.cu
            test_normalization.cu
            test_normalization_mxfp8.cu
            test_memset.cu
            test_multi_cast_transpose.cu
            test_multi_padding.cu
            test_multi_unpadding.cu
            test_softmax.cu
            test_causal_softmax.cu
            test_swizzle.cu
            test_multi_swizzle.cu
            test_swap_first_dims.cu
            test_grouped_gemm.cu
            ../test_common.cu)
if(USE_ROCM)
  list(APPEND test_cuda_sources
              test_cublaslt_gemm.cu)

  set(_te_root_dir ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
  list(APPEND CMAKE_MODULE_PATH "${_te_root_dir}/3rdparty/hipify_torch/cmake")
  include(Hipify)

  file(REAL_PATH ../../../transformer_engine/common/include header_include_dir1)
  file(REAL_PATH ../../../transformer_engine/common header_include_dir2)
  set(header_include_dir ${header_include_dir1} ${header_include_dir2})

  set(cuda_source_dir ${PROJECT_SOURCE_DIR} )
  hipify(CUDA_SOURCE_DIR ${cuda_source_dir} 
    HEADER_INCLUDE_DIR ${header_include_dir}
    CUSTOM_MAP_FILE "${_te_root_dir}/hipify_custom_map.json"
  )
  get_hipified_list("${test_cuda_sources}" test_hip_sources)
  message(STATUS "nvte tests hipified sources: ${test_hip_sources}")

  add_executable(test_operator ${test_hip_sources})
else()
  add_executable(test_operator ${test_cuda_sources})
endif()
# Find required packages
find_package(OpenMP REQUIRED)
if(USE_ROCM)
  target_link_libraries(test_operator PUBLIC hip::host hip::device GTest::gtest_main ${TE_LIB} OpenMP::OpenMP_CXX)
else()
  list(APPEND test_operator_LINKER_LIBS CUDA::cudart GTest::gtest_main ${TE_LIB} CUDA::nvrtc CUDNN::cudnn)

  target_link_libraries(test_operator PUBLIC ${test_operator_LINKER_LIBS} OpenMP::OpenMP_CXX)
endif()
target_compile_options(test_operator PRIVATE -O2 -fopenmp)

include(GoogleTest)
gtest_discover_tests(test_operator DISCOVERY_TIMEOUT 600)

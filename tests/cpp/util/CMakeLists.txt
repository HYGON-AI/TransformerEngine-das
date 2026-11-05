# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

if(USE_ROCM)
    add_executable(test_util
                test_nvrtc_hip.cpp
                test_string.cpp
                ../test_common.hip)


    find_package(OpenMP REQUIRED)
    find_package(Threads REQUIRED)
    target_link_libraries(test_util PUBLIC hip::host hip::device GTest::gtest_main ${TE_LIB} OpenMP::OpenMP_CXX Threads::Threads)
else()
    add_executable(test_util
                test_nvrtc.cpp
                test_string.cpp
                ../test_common.cu)


    find_package(OpenMP REQUIRED)
    find_package(Threads REQUIRED)
    target_link_libraries(test_util PUBLIC
                          CUDA::cudart
                          GTest::gtest_main
                          ${TE_LIB}
                          CUDA::nvrtc
                          CUDNN::cudnn
                          OpenMP::OpenMP_CXX
                          Threads::Threads)
endif()
target_compile_options(test_util PRIVATE -O2 -fopenmp)

include(GoogleTest)
gtest_discover_tests(test_util DISCOVERY_TIMEOUT 600)

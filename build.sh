#! ./bin/bash
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# 目标架构: 外部指定 NVTE_ROCM_ARCH 则按指定值编译(例如 NVTE_ROCM_ARCH="gfx938" bash build.sh)。
# 未指定时必须保持"未设置"(空字符串也算已设置), 由 transformer_engine/common/CMakeLists.txt
# 决定默认列表: gfx928;gfx936;gfx938, 且仅当 DTK 带有 gfx92a 设备库时才追加 gfx92a。
if [ -z "${NVTE_ROCM_ARCH}" ]; then
  unset NVTE_ROCM_ARCH
  # 与 CMakeLists.txt 保持一致的 gfx92a 探测, 用于决定是否启用 MXFP4
  if [ -e "${ROCM_PATH:-/opt/dtk}/amdgcn/bitcode/oclc_isa_version_92a.bc" ]; then
    ARCH_FOR_MXFP4="gfx92a"
  elif [ -e "${ROCM_PATH:-/opt/dtk}/amdgcn/bitcode/oclc_isa_version_946.bc" ]; then
    ARCH_FOR_MXFP4="gfx946"
  else
    ARCH_FOR_MXFP4=""
  fi
else
  export NVTE_ROCM_ARCH
  ARCH_FOR_MXFP4="${NVTE_ROCM_ARCH}"
fi
case "${ARCH_FOR_MXFP4}" in
  *gfx92a*|*gfx946*) NVTE_MXFP4_TYPE_SUPPORTED=1 ;;
  *) NVTE_MXFP4_TYPE_SUPPORTED=0 ;;
esac

# comgr 的 cmake 目录: ubuntu 在 lib 下, 其他(centos/rocky 等)在 lib64 下, 可用 COMGR_CMAKE_DIR 覆盖。
case "${IMAGE_REPOS:-$(. /etc/os-release 2>/dev/null && echo "${ID}")}" in
  ubuntu|debian) COMGR_LIB=lib ;;
  *)             COMGR_LIB=lib64 ;;
esac
CMAKE_PREFIX_PATH="${COMGR_CMAKE_DIR:-/opt/dtk/${COMGR_LIB}/cmake/amd_comgr/}"

NVTE_MXFP4_TYPE_SUPPORTED="${NVTE_MXFP4_TYPE_SUPPORTED}" \
NVTE_BUILD_SUPPRESS_UNUSED_WARNING=1 \
NVTE_BUILD_SUPPRESS_RETURN_TYPE_WARNING=1 \
NVTE_BUILD_SUPPRESS_SIGN_COMPARE_WARNING=1 \
NVTE_FRAMEWORK=pytorch \
NVTE_USE_ROCM=1 \
NVTE_USE_HIPBLASLT=1 \
NVTE_USE_ROCBLAS=1 \
CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH}" \
MPI_HOME=/opt/mpi/ \
NVTE_UB_WITH_MPI=0 \
HIPCXX=aicc \
CXX=aicc \
PYTHONPATH="$PWD/3rdparty/hipify_torch:$PYTHONPATH" \
pip install --no-build-isolation . -v

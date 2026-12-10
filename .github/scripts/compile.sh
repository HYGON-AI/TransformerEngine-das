#!/bin/bash
# 用法:
#   compile.sh              构建 wheel
#   compile.sh --deps-only  只安装最新 BLAS 与 Python 依赖, 不编译(测试 job 用,
#                           保证测试环境和构建环境跑在同一套库上)
set -e
source /opt/dtk/env.sh

export WORK_SPACE=${GITHUB_WORKSPACE}
echo "Workspace: ${WORK_SPACE}"
export DTK_PATH=""

DEPS_ONLY=0
if [[ "${1:-}" == "--deps-only" ]]; then
    DEPS_ONLY=1
fi

check_torch() {
   if ! python3 -c "import torch; print(torch.__version__)" 2>/dev/null; then
      echo "PyTorch is not installed. Please install PyTorch first."
      exit 1
   fi
}

check_dtk() {
    local dir
    local dtk_dir
    shopt -s nullglob
    dtk_dir=(/opt/dtk /opt/dtk-*)
    shopt -u nullglob
    for dir in "${dtk_dir[@]}"; do
        if [ -d "$dir" ]; then
            DTK_PATH="$dir"
            break
        fi
    done
    if [ -z "$DTK_PATH" ]; then
        echo "DTK is not installed. Please install DTK first."
        exit 1
    fi
    echo "DTK is installed: ${DTK_PATH}"
}

check_aicc() {
    if [ ! -e "${DTK_PATH}/bin/aicc" ]; then
        echo "AICC is not installed. Please install AICC first."
        exit 1
    fi
    echo "AICC is installed."
}

install_dependencies() {
    echo "Installing dependencies..."
    pip3 install numpy==2.1.0
    pip3 install wheel   -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip3 install pydantic   -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip3 install importlib-metadata   -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip3 install packaging   -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip3 install pybind11   -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip3 install pandas -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip3 install nvdlfw_inspect==0.2.2 -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip3 install psutil -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    ## test
    pip install einops   -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip install expecttest    -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip install pyyaml    -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip install pytest==8.2.1    -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip install setuptools==79.0.1 -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip install onnxruntime_extensions onnxscript transformers tensorrt -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    pip install transformers -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    if [[ "${TORCH_VERSION:-}" == "2.14.1" ]]; then
        python3 -m pip install cloudpickle \
            -i https://mirrors.huaweicloud.com/artifactory/pypi-public/simple
    fi
}
download_blas(){
    BASE_URL="http://42.228.13.241:18000/dtk-archived/nightly/${1}/latest/"
    # 目标变体：centos8 / cut-centos8 / ubuntu20.04 / cut-ubuntu20.04
    VARIANT="${VARIANT:-cut-centos8-x86_64}"
    # 保存目录
    DEST_DIR="${DEST_DIR:-$(pwd)}"
    # 用 curl 还是 wget（默认 curl，支持断点续传）
    DL_TOOL="${DL_TOOL:-curl}"
    # ----------------------------

    # 指定 BLAS_FILE 时直接使用该包, 跳过索引解析。测试 job 用它复用 build job
    # 当时选中的包, 避免两个 job 在不同时间点各自取到不同日期的 nightly。
    if [ -n "${BLAS_FILE:-}" ]; then
        LATEST="${BLAS_FILE}"
        echo "[1/3] 使用指定的 BLAS 包: ${LATEST}"
    else
        # 1. 拉取目录索引页
        echo "[1/3] 拉取目录列表: ${BASE_URL}"
        if ! INDEX_HTML=$(curl -sS --fail --connect-timeout 15 "${BASE_URL}"); then
            echo "错误：无法获取目录列表 ${BASE_URL}" >&2
            return 1
        fi

        # 2. 从 HTML 中解析出目标文件名，并按日期后缀取最大者
        echo "[2/3] 解析最新包（变体: ${VARIANT}）..."
        LATEST=$(printf '%s\n' "$INDEX_HTML" \
        | grep -oE 'href="[^"]+"' \
        | sed 's/^href="//; s/"$//' \
        | grep -E "blas-nightly-[0-9]+-${VARIANT}\.tar\.gz$" \
        | sort \
        | tail -n 1) || true

        if [ -z "$LATEST" ]; then
            echo "错误：目录中未找到匹配变体 '${VARIANT}' 的 tar.gz 文件" >&2
            echo "可用文件（请检查 VARIANT 拼写）：" >&2
            printf '%s\n' "$INDEX_HTML" | grep -oE 'href="[^"]+"' | sed 's/^href="//; s/"$//' | grep -E '\.tar\.gz$' | sed 's/^/  /' >&2 || true
            return 1
        fi
        echo "  匹配到最新包: ${LATEST}"
    fi

    # 3. 下载（断点续传）——保存到 DEST_DIR（默认当前目录）
    FILENAME="$(basename "${LATEST}")"
    mkdir -p "${DEST_DIR}"
    TARGET_PATH="${DEST_DIR%/}/${FILENAME}"

    echo "[3/3] 开始下载: ${BASE_URL}${LATEST}"
    echo "  保存到: ${TARGET_PATH}"

    if [ "${DL_TOOL}" = "wget" ]; then
    wget -c -O "${TARGET_PATH}" "${BASE_URL}${LATEST}"
    else
    curl -fsSL -C - -o "${TARGET_PATH}" "${BASE_URL}${LATEST}"
    fi

    # 4. 校验：文件非空且大小不为 0
    SIZE=$(wc -c < "${TARGET_PATH}" 2>/dev/null | tr -d ' ' || echo 0)
    if [ "${SIZE:-0}" -le 0 ]; then
    echo "错误：下载结果为空或文件大小为 0，下载失败" >&2
    return 1
    fi
    echo "下载完成: ${TARGET_PATH} (大小: ${SIZE} 字节)"
}

install_latest_blas() {
    local PKG_DIR="${WORK_SPACE}/blas_pkg"
    rm -rf "${PKG_DIR}" && mkdir -p "${PKG_DIR}"
    # 清理此前误下载到仓库根目录的残留包
    rm -f "${WORK_SPACE}"/[Dd][Tt][Kk]-*blas-nightly-*.tar.gz
    local blas_version="${1:-dtk-26.10}"
    echo "下载最新 nightly blas 包 (版本: ${blas_version})..."
    DEST_DIR="${PKG_DIR}" download_blas "${blas_version}"

    # 包名形如 DTK-26.10-blas-nightly-1028-cut-centos8-x86_64.tar.gz，前缀大小写不定
    local TARBALL
    TARBALL="$(find "${PKG_DIR}" -maxdepth 1 -iname '*blas-nightly-*.tar.gz' | head -n 1)"
    if [ -z "${TARBALL}" ]; then
        echo "错误：未找到下载的 blas 包" >&2
        return 1
    fi

    echo "解压 ${TARBALL} ..."
    tar -xzf "${TARBALL}" -C "${PKG_DIR}"

    # 解压后的顶层目录形如 dtk/DTK-<版本>-blas-nightly-<日期>，大小写与日期动态解析
    local SRC_DIR LIB_DIR
    SRC_DIR="$(find "${PKG_DIR}" -mindepth 1 -maxdepth 2 -type d -iname 'dtk-*-blas-nightly-*' | head -n 1)"
    if [ -z "${SRC_DIR}" ]; then
        # 兜底1：查找包含 lib 的子目录的父目录
        LIB_DIR="$(find "${PKG_DIR}" -mindepth 2 -maxdepth 3 -type d -name 'lib' 2>/dev/null | head -n 1)"
        if [ -n "${LIB_DIR}" ]; then
            SRC_DIR="$(dirname "${LIB_DIR}")"
        fi
    fi
    if [ -z "${SRC_DIR}" ]; then
        # 兜底2：tar 包内无顶层目录时直接使用解压目录
        if [ -d "${PKG_DIR}/lib" ]; then
            SRC_DIR="${PKG_DIR}"
        else
            echo "错误：解压后未找到包含 lib 的 blas 目录" >&2
            return 1
        fi
    fi

    echo "用 ${SRC_DIR} 覆盖 ${DTK_PATH} 的 lib 与 include..."
    \cp -rf "${SRC_DIR}/lib" "${DTK_PATH}"
    \cp -rf "${SRC_DIR}/include" "${DTK_PATH}"
}

check_dtk
source "${DTK_PATH}/env.sh"
check_aicc
check_torch

cd "${WORK_SPACE}"

# 不复用 DTK_VERSION：env.sh 会把它设成 dtk2610 这类格式，与 nightly 目录名不一致
BLAS_DTK_VERSION="${BLAS_DTK_VERSION:-dtk-26.10}"
install_latest_blas "${BLAS_DTK_VERSION}"
install_dependencies

if [[ "${DEPS_ONLY}" -eq 1 ]]; then
    echo "依赖准备完成 (--deps-only), 跳过编译。"
    exit 0
fi

export NVTE_FRAMEWORK=pytorch
export NVTE_BUILD_SUPPRESS_UNUSED_WARNING=1
export NVTE_BUILD_SUPPRESS_RETURN_TYPE_WARNING=1
export NVTE_BUILD_SUPPRESS_SIGN_COMPARE=1
export MAX_JOBS=8
export NVTE_BUILD_THREADS_PER_JOB=8
export NVTE_USE_ROCM=1
export NVTE_USE_HIPBLASLT=1
export NVTE_USE_ROCBLAS=1
export CMAKE_PREFIX_PATH=${DTK_PATH}/lib64/cmake/amd_comgr/
export NVTE_NO_LOCAL_VERSION=1
export MPI_HOME=/opt/mpi/
export NVTE_UB_WITH_MPI=0  #   禁用mpi
export PYTHONPATH="${WORK_SPACE}/3rdparty/hipify_torch${PYTHONPATH:+:$PYTHONPATH}"
export CXX=aicc
export HIPCXX=aicc
python3 setup.py bdist_wheel

#!/bin/bash
set -euo pipefail
pip install patchelf "auditwheel>=6.1"
export WORK_SPACE=${GITHUB_WORKSPACE}
# 生成 manylinux 版本标识
PLATFORM="manylinux_$(ldd --version | awk '{print $NF}' | head -n1 | tr '.' '_')_x86_64"

TORCH_PATH=$(python -c "import torch, os; print(os.path.dirname(torch.__file__))" 2>/dev/null)

# compile.sh leaves the downloaded groupedGemm package in blas_pkg. Use the
# library and kernel data from that same package, rather than a DTK or torch
# installation which may contain a different hipBLASLt version.
blas_libs=()
while IFS= read -r lib; do
    if [[ -d "$(dirname "${lib}")/hipblaslt" ]]; then
        blas_libs+=("${lib}")
    fi
done < <(find "${WORK_SPACE}/blas_pkg" -maxdepth 4 -name libhipblaslt.so -print)
if [[ ${#blas_libs[@]} -ne 1 || ! -f "${blas_libs[0]:-}" ]]; then
    echo "Expected exactly one libhipblaslt.so in blas_pkg, found ${#blas_libs[@]}" >&2
    exit 1
fi
BLAS_LIB_DIR=$(dirname "${blas_libs[0]}")
shopt -s nullglob
hipblaslt_data_dirs=("${BLAS_LIB_DIR}"/hipblaslt/library*)
shopt -u nullglob
if [[ ${#hipblaslt_data_dirs[@]} -eq 0 ]]; then
    echo "No hipBLASLt runtime data found in ${BLAS_LIB_DIR}/hipblaslt" >&2
    exit 1
fi
for data_dir in "${hipblaslt_data_dirs[@]}"; do
    if [[ ! -d "${data_dir}" ]]; then
        echo "Expected a hipBLASLt runtime directory: ${data_dir}" >&2
        exit 1
    fi
done
export LD_LIBRARY_PATH="${BLAS_LIB_DIR}:${TORCH_PATH}/lib:${LD_LIBRARY_PATH:-}"

auditwheel repair --plat "${PLATFORM}" --strip \
    --exclude 'libgalaxyhip.so*' \
    --exclude 'libMIOpen.so*' \
    --exclude 'librccl.so*' \
    --exclude 'libhipblas.so*' \
    --exclude 'libhipfft.so*' \
    --exclude 'libhiprand.so*' \
    --exclude 'libhipsolver.so*' \
    --exclude 'libhipsparse.so*' \
    --exclude 'libhipnn.so*' \
    --exclude 'librocblas.so*' \
    --exclude 'librocsolver.so*' \
    --exclude 'librocfft.so*' \
    --exclude 'librocrand.so*' \
    --exclude 'librocsparse.so*' \
    --exclude 'librocm_smi64.so*' \
    --exclude 'librocfft-device-0.so*' \
    --exclude 'librocfft-device-1.so*' \
    --exclude 'librocfft-device-2.so*' \
    --exclude 'librocfft-device-3.so*' \
    --exclude 'libc10.so*' \
    --exclude 'libc10_hip.so*' \
    --exclude 'libtorch_cpu.so*' \
    --exclude 'libtorch_hip.so*' \
    --exclude 'libtorch_python.so*' \
    --exclude 'libtorch.so*' \
    --exclude 'libtorchaudio_ffmpeg4.so*' \
    --exclude 'libtorchaudio_ffmpeg5.so*' \
    --exclude 'libtorchaudio_ffmpeg6.so*' \
    --exclude 'libtorchaudio.so*' \
    --exclude 'libtorchaudio_sox.so*' \
    --exclude '_torchaudio_ffmpeg4.so*' \
    --exclude '_torchaudio_ffmpeg5.so*' \
    --exclude '_torchaudio_ffmpeg6.so*' \
    --exclude '_torchaudio.so*' \
    --exclude '_torchaudio_sox.so*' \
    --exclude 'libavcodec.so*' \
    --exclude 'libavdevice.so*' \
    --exclude 'libavfilter.so*' \
    --exclude 'libavformat.so*' \
    --exclude 'libavutil.so*' \
    --exclude 'libsox.so*' \
    --exclude 'libomp.so*' \
    --exclude 'libmpi.so*' \
    --exclude 'libpmix.so*' \
    --exclude 'libroctx64.so*' \
    --exclude 'libhipprof_tracer.so*' \
    --exclude 'libhipprof_utils.so*' \
  -w ${WORK_SPACE}/dist/ \
  ${WORK_SPACE}/dist/*.whl
cd ${WORK_SPACE}/dist/
pack=`ls |grep manylinux_2_27`
wheel unpack ${pack}
base=$(ls -t|head -n 1)

# auditwheel hashes the original library in its bundled name before stripping
# it. Check that it picked the same library as the resource directories below.
blas_hash=$(sha256sum "${blas_libs[0]}" | cut -c1-8)
shopt -s nullglob
bundled_blas=("${base}"/transformer_engine.libs/libhipblaslt-"${blas_hash}".so*)
shopt -u nullglob
if [[ ${#bundled_blas[@]} -ne 1 ]]; then
    echo "Bundled hipBLASLt does not match ${blas_libs[0]}" >&2
    exit 1
fi
mkdir -p "${base}/transformer_engine.libs/hipblaslt"
cp -a "${hipblaslt_data_dirs[@]}" "${base}/transformer_engine.libs/hipblaslt/"

cd ${base}
dir=`ls |grep info`
sed -i '/manylinux_2_27/d' ${dir}/WHEEL
cd ../
wheel pack ${base}
rm -rf ${base}
rm -rf ${pack}
cd ..

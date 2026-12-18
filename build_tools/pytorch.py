# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

"""PyTorch related extensions."""

import os
from pathlib import Path
from importlib import metadata

import setuptools

from .utils import (
    all_files_in_dir,
    cuda_version,
    get_cuda_include_dirs,
    debug_build_enabled,
    setup_mpi_flags,
    rocm_build,
    hipify,
)
from typing import List


def install_requirements() -> List[str]:
    """Install dependencies for TE/PyTorch extensions."""
    if not rocm_build():
        return [
            "torch>=2.1",
            "einops",
            "onnxscript",
            "onnx",
            "packaging",
            "pydantic",
            "nvdlfw-inspect",
            "nvidia-cudnn-frontend>=1.25.0",
        ]
    else:
        return ["torch>=2.1", "einops", "packaging", "pydantic", "nvdlfw-inspect"]

def test_requirements() -> List[str]:
    """Test dependencies for TE/PyTorch extensions."""
    return [
        "numpy",
        "torchvision",
        "transformers",
        "torchao==0.13",
    ]


def setup_pytorch_extension(
    csrc_source_files,
    csrc_header_files,
    common_header_files,
) -> setuptools.Extension:
    """Setup CUDA extension for PyTorch support"""

    # Source files
    sources = all_files_in_dir(Path(csrc_source_files), name_extension="cpp")

    # Header files
    if rocm_build():
        include_dirs = [
            common_header_files,
            common_header_files / "common",
            common_header_files / "common" / "include",
            csrc_header_files,
        ]
    else:
        include_dirs = get_cuda_include_dirs()
        include_dirs.extend(
            [
                common_header_files,
                common_header_files / "common",
                common_header_files / "common" / "include",
                csrc_header_files,
            ]
        )

    if rocm_build():
        current_file_path = Path(__file__).parent.resolve()
        base_dir = current_file_path.parent
        sources = hipify(base_dir, csrc_source_files, sources, include_dirs)

    # Compiler flags
    cxx_flags = [
        "-O3",
        "-fvisibility=hidden",
    ]
    if rocm_build():
        nvcc_flags = [
            "-O3",
            "-U__HIP_NO_HALF_OPERATORS__",
            "-U__HIP_NO_HALF_CONVERSIONS__",
            "-U__HIP_NO_BFLOAT16_OPERATORS__",
            "-U__HIP_NO_BFLOAT16_CONVERSIONS__",
            "-U__HIP_NO_BFLOAT162_OPERATORS__",
            "-U__HIP_NO_BFLOAT162_CONVERSIONS__",
            "-DUSE_ROCM",
        ]
        if bool(int(os.getenv("NVTE_BUILD_SUPPRESS_UNUSED_WARNING", "1"))):
            nvcc_flags.extend(
                [
                    "-Wno-unused-result",
                    "-Wno-unused-function",
                    "-Wno-unused-private-field",
                    "-Wno-unused-variable",
                ]
            )
            cxx_flags.extend(
                [
                    "-Wno-unused-result",
                    "-Wno-unused-function",
                    "-Wno-unused-private-field",
                    "-Wno-unused-variable",
                ]
            )

        if bool(int(os.getenv("NVTE_BUILD_SUPPRESS_RETURN_TYPE_WARNING", "1"))):
            nvcc_flags.append("-Wno-return-type")
            cxx_flags.append("-Wno-return-type")

        if bool(int(os.getenv("NVTE_BUILD_SUPPRESS_SIGN_COMPARE", "1"))):
            nvcc_flags.append("-Wno-sign-compare")
            cxx_flags.append("-Wno-sign-compare")

        if os.getenv("NVTE_MXFP4_TYPE_SUPPORTED", "0") == "1":
            cxx_flags.append("-DMXFP4_TYPE_SUPPORTED=1")
            nvcc_flags.append("-DMXFP4_TYPE_SUPPORTED=1")

    else:
        pass

    if debug_build_enabled():
        cxx_flags.append("-g")
        cxx_flags.append("-UNDEBUG")
        if rocm_build():
            nvcc_flags.append("-g")
            nvcc_flags.append("-UNDEBUG")

    # Version-dependent CUDA options
    if rocm_build():
        ##TODO: Figure out which hipcc version starts to support this parallel compilation
        nvcc_flags.extend(["-parallel-jobs=4"])
    else:
        try:
            version = cuda_version()
        except FileNotFoundError:
            print("Could not determine CUDA version")
        else:
            if version < (12, 0):
                raise RuntimeError("Transformer Engine requires CUDA 12.0 or newer")
    setup_mpi_flags(include_dirs, cxx_flags)

    # Mirror the NCCL EP gate from setup.py / common CMake. When disabled, the
    # ep.cpp source no-ops at the #ifdef boundary; without the define it would
    # produce undefined references to nvte_ep_*.
    if not rocm_build() and bool(int(os.getenv("NVTE_WITH_NCCL_EP", "1"))):
        cxx_flags.append("-DNVTE_WITH_NCCL_EP")
        # PyTorch's symm-mem headers gate the NCCL_HAS_SYMMEM_* feature macros on
        # USE_NCCL. The EP extension shares the symm-mem NCCL comm with torch, so
        # it needs those macros visible.
        cxx_flags.append("-DUSE_NCCL")

    library_dirs = []
    libraries = []
    shmem_link_args = {}
    if bool(int(os.getenv("NVTE_UB_WITH_MPI", "0"))):
        assert (
            os.getenv("MPI_HOME") is not None
        ), "MPI_HOME=/path/to/mpi must be set when compiling with NVTE_UB_WITH_MPI=1!"
        mpi_path = Path(os.getenv("MPI_HOME"))
        include_dirs.append(mpi_path / "include")
        cxx_flags.append("-DNVTE_UB_WITH_MPI")
        if rocm_build():
            nvcc_flags.append("-DNVTE_UB_WITH_MPI")
            library_dirs.append(mpi_path / "lib")
            libraries.append("mpi")

    if bool(int(os.getenv("NVTE_ENABLE_NVSHMEM", "0"))):
        home = "ROCSHMEM_HOME" if rocm_build() else "NVSHMEM_HOME"
        if not os.getenv(home):
            raise ValueError(f"{home} must be set when compiling with NVTE_ENABLE_NVSHMEM=1")
        prefix = Path(os.environ[home]).resolve()
        include_dirs.append(prefix / "include")
        cxx_flags.append("-DNVTE_ENABLE_NVSHMEM")
        if rocm_build():
            if not os.getenv("MPI_HOME"):
                raise ValueError("MPI_HOME must be set to compile the rocSHMEM headers")
            include_dirs.append(Path(os.environ["MPI_HOME"]) / "include")
            nvcc_flags.append("-DNVTE_ENABLE_NVSHMEM")
            shmem_link_args = {
                "extra_objects": [str(prefix / "lib/librocshmem_host.so")],
                "runtime_library_dirs": [str(prefix / "lib")],
            }
        else:
            library_dirs.append(prefix / "lib")
            libraries.append("nvshmem_host")

    if bool(int(os.getenv("NVTE_WITH_CUBLASMP", 0))):
        cxx_flags.append("-DNVTE_WITH_CUBLASMP")

    # Construct PyTorch CUDA extension
    sources = [str(path) for path in sources]
    include_dirs = [str(path) for path in include_dirs]
    from torch.utils.cpp_extension import CppExtension, CUDAExtension

    if rocm_build():
        return CUDAExtension(
            name="transformer_engine_torch" if not bool(int(os.getenv("TEFL_HYGON_BACKEND", "0"))) else "transformer_engine_torch_hygon",
            sources=[str(src) for src in sources],
            include_dirs=[str(inc) for inc in include_dirs],
            extra_compile_args={
                "cxx": cxx_flags,
                "nvcc": nvcc_flags,
            },
            libraries=[str(lib) for lib in libraries],
            library_dirs=[str(lib_dir) for lib_dir in library_dirs],
            **shmem_link_args,
        )
    else:
        return CppExtension(
            name="transformer_engine_torch",
            sources=[str(src) for src in sources],
            include_dirs=[str(inc) for inc in include_dirs],
            extra_compile_args={"cxx": cxx_flags},
            libraries=[str(lib) for lib in libraries],
            library_dirs=[str(lib_dir) for lib_dir in library_dirs],
        )

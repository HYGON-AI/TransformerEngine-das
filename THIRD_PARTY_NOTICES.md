# Third Party Notices

This document identifies third-party source components included in or adapted
for the HYGON-maintained Transformer Engine repository. Original source headers,
[LICENSE](LICENSE), and [Acknowledgements.txt](Acknowledgements.txt) remain applicable.

## NVIDIA Transformer Engine

- Source: [NVIDIA/TransformerEngine](https://github.com/NVIDIA/TransformerEngine), upstream `main`.
- Revision: integration baseline [`868d8d9216da361c666519652115e23688db5211`](https://github.com/NVIDIA/TransformerEngine/tree/868d8d9216da361c666519652115e23688db5211).
- Location: upstream-derived source, tests, examples, and build support throughout this repository.
- License: Apache License, Version 2.0; see [LICENSE](LICENSE).
- Original copyright: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. Original attribution for the inherited MaxText sharding-check helper in `examples/jax/encoder/common.py`: Copyright 2023 Google LLC.
- Usage: Transformer layers, quantization, attention, matrix multiplication, communication, and framework bindings.
- Hygon modifications: HCU/HIP support, HYGON-developed MXFP4 extensions, kernel and framework adaptations, build integration, and tests. Applicable NVIDIA notices remain with inherited TE material.

Upstream notices for GoogleTest, pybind11, PyTorch, FlashAttn, cudnn-frontend,
the RMSNorm reference implementation, and ROCm TransformerEngine (AMD contributions),
including their complete license texts, are retained in
[Acknowledgements.txt](Acknowledgements.txt).

## RMSNorm reference implementation

- Source: [bzhangGo/rmsnorm](https://github.com/bzhangGo/rmsnorm).
- Revision: source reference [`c6691f20ec0af4128c8159c903071f7575404295`](https://github.com/bzhangGo/rmsnorm/blob/c6691f20ec0af4128c8159c903071f7575404295/rmsnorm_torch.py).
- Location: `tests/pytorch/test_numerics.py` (`TorchRMSNorm` reference implementation).
- License: BSD-3-Clause for the adapted reference implementation; the complete original copyright notice, conditions, and disclaimer are retained in the RMSNorm section of [Acknowledgements.txt](Acknowledgements.txt).
- Original copyright: Copyright (c) 2019, Biao Zhang. All rights reserved.
- Usage: RMSNorm reference implementation for PyTorch numerical tests.
- Provenance: adapted reference inherited through the NVIDIA Transformer Engine baseline; the original source attribution is retained in the local test.

## ROCm TransformerEngine

- Source: [ROCm/TransformerEngine](https://github.com/ROCm/TransformerEngine).
- Revision: verified matching public snapshots for the initially imported files:
  - C++ GEMM test: [`09446cd967c0db33eae87922800b04a59714c7e2`](https://github.com/ROCm/TransformerEngine/blob/09446cd967c0db33eae87922800b04a59714c7e2/tests/cpp/operator/test_cublaslt_gemm.cu).
  - PyTorch autotuning test: [`8f2116a3c11c1299e6614b707a46be3bb5ff1a06`](https://github.com/ROCm/TransformerEngine/blob/8f2116a3c11c1299e6614b707a46be3bb5ff1a06/tests/pytorch/test_gemm_autotune.py).
- Location:
  - `tests/cpp/operator/test_cublaslt_gemm.cu`
  - `tests/pytorch/test_gemm_autotune.py`
- License: MIT for AMD contributions; the upstream project also retains Apache-2.0 terms. The complete original AMD MIT notice is retained in the ROCm TransformerEngine section of [Acknowledgements.txt](Acknowledgements.txt). See also the fixed [C++ source license](https://github.com/ROCm/TransformerEngine/blob/09446cd967c0db33eae87922800b04a59714c7e2/LICENSE) and [Python source license](https://github.com/ROCm/TransformerEngine/blob/8f2116a3c11c1299e6614b707a46be3bb5ff1a06/LICENSE).
- Original copyright: Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
- Usage: GEMM correctness, backend-selection, and autotuning tests.
- Hygon modifications: TE Tensor/test API adaptations, FP8 reference scaling and backend selection in the C++ test; `general_gemm` integration and workspace-handling changes in the Python test.

The public snapshots match the initially imported contents after normalization
of line endings and the final newline; they do not establish a unique historical
import commit.

## GoogleTest

- Source: [google/googletest](https://github.com/google/googletest).
- Revision: fixed Gitlink [`f8d7d77c06936315286eb55f8de22cd23c188571`](https://github.com/google/googletest/tree/f8d7d77c06936315286eb55f8de22cd23c188571).
- Location: `3rdparty/googletest` (Git submodule).
- License: BSD-3-Clause; see the [fixed upstream LICENSE](https://github.com/google/googletest/blob/f8d7d77c06936315286eb55f8de22cd23c188571/LICENSE) and the complete notice in [Acknowledgements.txt](Acknowledgements.txt).
- Original copyright: Copyright 2008, Google Inc. All rights reserved.
- Usage: C++ unit and distributed test infrastructure inherited from NVIDIA TE and used on the HYGON platform.
- Hygon modifications: test/build integration in the parent repository. The Gitlink is unchanged from the NVIDIA TE baseline.

## NVIDIA CUTLASS

- Source: [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass).
- Revision: NVIDIA TE baseline submodule reference [`57e3cfb47a2d9e0d46eb6335c3dc411498efa198`](https://github.com/NVIDIA/cutlass/tree/57e3cfb47a2d9e0d46eb6335c3dc411498efa198).
- Location: `3rdparty/cutlass` (Git submodule).
- License: BSD-3-Clause for the main CUTLASS sources; `python/CuTeDSL` is separately licensed under the NVIDIA Software License Agreement. See the fixed [LICENSE.txt](https://github.com/NVIDIA/cutlass/blob/57e3cfb47a2d9e0d46eb6335c3dc411498efa198/LICENSE.txt) and [EULA.txt](https://github.com/NVIDIA/cutlass/blob/57e3cfb47a2d9e0d46eb6335c3dc411498efa198/python/CuTeDSL/EULA.txt).
- Original copyright: Copyright (c) 2017 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved. Individual source-file notices remain applicable.
- Usage: inherited NVIDIA TE CUDA GEMM and Hadamard-transform kernels. The HYGON platform build does not add the CUTLASS include paths and compiles the CUTLASS-dependent code paths out.

## hipify_torch

- Source: [ROCm/hipify_torch](https://github.com/ROCm/hipify_torch).
- Revision: fixed Gitlink [`cbce9fbfd2783e932a45e3b47ca522e59b880c66`](https://github.com/ROCm/hipify_torch/tree/cbce9fbfd2783e932a45e3b47ca522e59b880c66).
- Location: `3rdparty/hipify_torch` (Git submodule).
- License: MIT, as stated in the [fixed root LICENSE.txt](https://github.com/ROCm/hipify_torch/blob/cbce9fbfd2783e932a45e3b47ca522e59b880c66/LICENSE.txt). The headers of `hipify_cli.py` and `tools/replace_cuda_with_hip_files.py` (Copyright (c) Facebook, Inc. and its affiliates) refer to a "BSD-style license found in the LICENSE file in the root directory"; the root LICENSE file at the pinned revision is the MIT license. `hipify_torch/hipify_python.py` carries its own MIT-style header (Copyright (c) 2015-2016 Advanced Micro Devices, Inc.; 2017-2023 Advanced Micro Devices, Inc. and Facebook Inc.). All file headers remain unmodified in the pinned source.
- Original copyright: Copyright (c) 2021-2024, Advanced Micro Devices, Inc. All rights reserved. Individual files retain additional AMD/Facebook notices.
- Usage: CUDA-to-HIP source translation during HYGON builds.
- Hygon modifications: parent build integration and `hipify_custom_map.json`; the Gitlink pins the public upstream source.

## NVIDIA NCCL

- Source: [NVIDIA/nccl](https://github.com/NVIDIA/nccl).
- Revision: fixed Gitlink [`b87848fbc52da65b5a898b4ac6633fcf51cec4ed`](https://github.com/NVIDIA/nccl/tree/b87848fbc52da65b5a898b4ac6633fcf51cec4ed).
- Location: `3rdparty/nccl` (Git submodule).
- License: predominantly Apache License, Version 2.0, with retained BSD and other file-specific terms; see the [fixed LICENSE.txt](https://github.com/NVIDIA/nccl/blob/b87848fbc52da65b5a898b4ac6633fcf51cec4ed/LICENSE.txt). Retain the component notices listed below.
- Original copyright: NVIDIA CORPORATION & AFFILIATES and other contributors, as stated in individual files. For example, `src/bootstrap.cc` retains Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- Usage: inherited NVIDIA TE collective communication and optional NCCL expert-parallel integration on the CUDA platform; not used by the HYGON platform build.

Component notices retained with the pinned source:

- [ThirdPartyNotices.txt](https://github.com/NVIDIA/nccl/blob/b87848fbc52da65b5a898b4ac6633fcf51cec4ed/ThirdPartyNotices.txt): NVTX, Apache-2.0 WITH LLVM-exception.
- [contrib/nccl_ep/LICENSE.txt](https://github.com/NVIDIA/nccl/blob/b87848fbc52da65b5a898b4ac6633fcf51cec4ed/contrib/nccl_ep/LICENSE.txt) and [ThirdPartyNotices.txt](https://github.com/NVIDIA/nccl/blob/b87848fbc52da65b5a898b4ac6633fcf51cec4ed/contrib/nccl_ep/ThirdPartyNotices.txt): DeepEP MIT, Copyright (c) 2025 DeepSeek; NVTX.
- [contrib/nccl_m2n/ThirdPartyNotices.txt](https://github.com/NVIDIA/nccl/blob/b87848fbc52da65b5a898b4ac6633fcf51cec4ed/contrib/nccl_m2n/ThirdPartyNotices.txt): nlohmann/json 3.11.3 MIT, Copyright (c) 2013-2023 Niels Lohmann.

---

For detailed attribution, see the original source-file headers and each
component's license and notice files. Please report missing or incorrect
attribution through the repository's issue tracker.

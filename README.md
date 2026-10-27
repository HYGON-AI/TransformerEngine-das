# Transformer Engine (HCU)

## Introduction

This repository adapts [NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine) to the Hygon HCU platform. It adds HCU/HIP support while following the upstream PyTorch API for operations supported on HCU.

- **GEMM:** HCU hipBLASLt and rocBLAS backends; hipBLASLt grouped GEMM and blockwise-scaled FP8 GEMM; runtime loading and saving of hipBLASLt autotuning results.
- **Kernels:** HCU adaptations for blockwise FP8 and MXFP8 casting, MXFP4 quantize / dequantize / transpose (including group quantization), Hadamard transforms, fused attention, normalization, fused MoE routing, and multi-tensor operations.
- **Communication:** HCU support for comm-GEMM overlap through userbuffers.
- **Framework and build:** PyTorch extensions and modules adapted for HCU, with HIP build support through hipify.
- **Tests, benchmarks, and examples:** MXFP4 and blockwise FP8 tests, GEMM autotuning and C++ GEMM tests, operator benchmarks, and NCCL examples.

## Requirements

> Version dependencies: DTK >= 26.10, PyTorch >= 2.11

## Installation

1. Clone the repository and its submodules:
   ```bash
   git clone --recurse-submodules https://github.com/HYGON-AI/TransformerEngine-das.git TransformerEngine
   cd TransformerEngine
   ```
   If you already cloned the repository, initialize all submodules with:
   ```bash
   git submodule update --init --recursive
   ```
2. Build and install with the provided script:
   ```bash
   bash build.sh
   ```
   Before running it, replace the `<path-to>/TransformerEngine` placeholder in
   `build.sh` with the absolute path to your checkout.

Main build options (set in `build.sh`):

| Variable | Description |
| --- | --- |
| `NVTE_FRAMEWORK=pytorch` | Build the PyTorch extension |
| `NVTE_USE_ROCM=1` | Build for the HCU/HIP platform |
| `NVTE_USE_HIPBLASLT=1`, `NVTE_USE_ROCBLAS=1` | Enable the hipBLASLt / rocBLAS GEMM backends |
| `NVTE_ROCM_ARCH` | HCU architecture list, for example `gfx936` |
| `NVTE_UB_WITH_MPI=0` | Build userbuffers without MPI |

## Uninstallation

```bash
pip uninstall transformer-engine
```

## Usage

The PyTorch API follows upstream Transformer Engine for operations supported on HCU:

```python
import transformer_engine.pytorch as te
```

See `README.rst` and the `docs` for upstream API documentation. Operator
support can vary by HCU architecture.

## Upstream Attribution

This repository is based on the following fixed upstream baseline:

- **Upstream project**: Transformer Engine
- **Upstream repository**: https://github.com/NVIDIA/TransformerEngine.git
- **Upstream branch**: `main`
- **Upstream commit**: `868d8d9216da361c666519652115e23688db5211`
- **Upstream license**: Apache-2.0

HCU adaptations, modifications, and original contributions by Hygon Information
Technology Co., Ltd. are licensed under the Apache License, Version 2.0.

**Modified by Hygon Information Technology Co., Ltd., 2026.** Original copyright
notices and license terms from the upstream Transformer Engine project are retained.

See [LICENSE](./LICENSE) and [Acknowledgements.txt](./Acknowledgements.txt) for details.

## Third-Party Notices

This repository contains or references third-party source code and dependencies in
addition to the upstream Transformer Engine baseline (for example, GoogleTest,
CUTLASS, NCCL, hipify_torch, the RMSNorm reference implementation, and AMD
contributions from ROCm Transformer Engine). For a complete list of third-party
components, their licenses, attribution, and applicable notices, please refer to
the formal third-party notice file:
[THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

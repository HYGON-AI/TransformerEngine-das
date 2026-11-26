# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

import os
import pytest
import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch import NVFP4Quantizer
from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import (
    NVFP4QuantizerRef,
    cast_from_fp4x2,
)
from transformer_engine.pytorch.custom_recipes import reference_utils


pytestmark = pytest.mark.skipif(
    os.getenv("NVTE_MXFP4_TYPE_SUPPORTED", "0") != "1",
    reason="MXFP4 tests require NVTE_MXFP4_TYPE_SUPPORTED=1",
)


def _is_hip() -> bool:
    return hasattr(torch.version, "hip") and torch.version.hip is not None


try:
    recipe_available, reason_for_no_recipe = te.is_nvfp4_available(return_reason=True)
except RuntimeError as exc:
    recipe_available = False
    reason_for_no_recipe = str(exc)


def unpack_fp4(x: torch.Tensor) -> torch.Tensor:
    repeated = x.repeat_interleave(2, dim=1)
    repeated[:, 0::2] &= 0x0F
    repeated[:, 1::2] >>= 4
    return repeated


def decode_scale_to_e8m0_u8(scale_fp32: torch.Tensor) -> torch.Tensor:
    exponent = torch.log2(scale_fp32.to(torch.float32).clamp(min=1e-38))
    return (exponent + 127).to(torch.uint8)


def logical_scale_slice(scale: torch.Tensor, ref_shape: tuple[int, ...]) -> torch.Tensor:
    return scale[: ref_shape[0], : ref_shape[1]]


def swizzle_scale_for_gemm_ref(scale: torch.Tensor, valid_shape: tuple[int, int]) -> torch.Tensor:
    """Reference GEMM swizzle for MXFP4/NVFP4 scale layout."""
    scale_tile_rows = 128
    scale_tile_cols = 4
    swizzled_tile_rows = 32
    swizzled_tile_cols = 16
    output = torch.zeros_like(scale)
    output_flat = output.view(-1)
    scale_stride = scale.shape[1]

    valid_rows, valid_cols = valid_shape
    for row in range(valid_rows):
        for col in range(valid_cols):
            tile_row = row // scale_tile_rows
            tile_col = col // scale_tile_cols
            row_in_tile = row % scale_tile_rows
            col_in_tile = col % scale_tile_cols
            row_in_swizzled_tile = row_in_tile % swizzled_tile_rows
            col_in_swizzled_tile = (row_in_tile // swizzled_tile_rows) * scale_tile_cols + col_in_tile
            output_index = (
                tile_row * scale_tile_rows * scale_stride
                + tile_col * scale_tile_rows * scale_tile_cols
                + row_in_swizzled_tile * swizzled_tile_cols
                + col_in_swizzled_tile
            )
            output_flat[output_index] = scale[row, col]
    return output


def make_boundary_input(M: int, N: int, dtype: torch.dtype, device: str) -> torch.Tensor:
    base = torch.linspace(-12.0, 12.0, steps=N // 2, dtype=torch.float32, device=device)
    eps = torch.full_like(base, 1e-3)
    row = torch.empty(N, dtype=torch.float32, device=device)
    row[0::2] = base - eps
    row[1::2] = base + eps
    return row.repeat(M, 1).to(dtype)


def ref_dequantize_mxfp4(
    qx: torch.Tensor,
    sx: torch.Tensor,
    M: int,
    N: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reference MXFP4 rowwise dequantize (E8M0 block scales, block=32)."""
    hp = cast_from_fp4x2(qx, torch.float32)
    sx_u8 = logical_scale_slice(sx, (M, N // 32))
    decode_scale = torch.tensor(2.0, device=sx.device, dtype=torch.float32) ** (
        sx_u8.to(torch.float32) - 127.0
    )
    decode_scale = decode_scale.unsqueeze(-1).expand(M, N // 32, 32).reshape(M, N)
    return (hp * decode_scale).to(dtype)


def ref_dequantize_mxfp4_transpose(
    qx_t: torch.Tensor,
    sx_t: torch.Tensor,
    M: int,
    N: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reference MXFP4 columnwise dequantize (transposed layout, block=32)."""
    hp = cast_from_fp4x2(qx_t, torch.float32)
    sx_u8 = logical_scale_slice(sx_t, (N, M // 32))
    decode_scale = torch.tensor(2.0, device=sx_t.device, dtype=torch.float32) ** (
        sx_u8.to(torch.float32) - 127.0
    )
    decode_scale = decode_scale.unsqueeze(-1).expand(N, M // 32, 32).reshape(N, M)
    return (hp * decode_scale).T.to(dtype)


def check_mxfp4_rowwise_versus_reference(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    use_cpp_allocator: bool,
    x_input=None,
    with_2d_quantization: bool = False,
) -> None:
    te_dtype = tex.DType.kFloat4E2M1
    device = "cuda"
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    x = x_input if x_input is not None else torch.randn((M, N), dtype=x_dtype, device=device)
    M, N = x.shape

    nvfp4_quantizer = NVFP4Quantizer(
        fp4_dtype=te_dtype,
        rowwise=True,
        columnwise=False,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=False,
        with_post_rht_amax=False,
        with_2d_quantization=with_2d_quantization,
    )
    if use_cpp_allocator:
        x_nvfp4_sut = nvfp4_quantizer(x)
    else:
        x_nvfp4_sut = nvfp4_quantizer.make_empty(
            (M, N), dtype=x_dtype, device=device, requires_grad=False
        )
        x_nvfp4_sut = nvfp4_quantizer.update_quantized(x, x_nvfp4_sut)

    qx = x_nvfp4_sut._rowwise_data.view(dtype=torch.uint8)
    sx = x_nvfp4_sut._rowwise_scale_inv

    ref_quantizer = NVFP4QuantizerRef(
        dtype=reference_utils.Fp4Formats.E2M1,
        rowwise=True,
        columnwise=False,
        pow_2_scales=True,
        quant_tile_shape=(32, 32) if with_2d_quantization else (1, 32),
    )
    x_ref = ref_quantizer.quantize(x)
    qx_ref = unpack_fp4(x_ref.data.view(dtype=torch.uint8))
    sx_ref = decode_scale_to_e8m0_u8(logical_scale_slice(x_ref.scale, (M, N // 32)))

    torch.testing.assert_close(unpack_fp4(qx), qx_ref, rtol=0, atol=0)
    torch.testing.assert_close(
        logical_scale_slice(sx, sx_ref.shape),
        sx_ref,
        rtol=0,
        atol=0,
    )

    dq = x_nvfp4_sut.dequantize(dtype=x_dtype)
    dq_ref = ref_dequantize_mxfp4(qx, sx, M, N, x_dtype)
    torch.testing.assert_close(dq, dq_ref, rtol=0, atol=0)


def check_mxfp4_quantize_transpose_versus_reference(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    use_cpp_allocator: bool,
    x_input=None,
    with_2d_quantization: bool = False,
) -> None:
    te_dtype = tex.DType.kFloat4E2M1
    device = "cuda"
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    x = x_input if x_input is not None else torch.randn((M, N), dtype=x_dtype, device=device)
    M, N = x.shape

    nvfp4_quantizer = NVFP4Quantizer(
        fp4_dtype=te_dtype,
        rowwise=True,
        columnwise=True,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=False,
        with_post_rht_amax=False,
        with_2d_quantization=with_2d_quantization,
    )
    if use_cpp_allocator:
        x_nvfp4_sut = nvfp4_quantizer(x)
    else:
        x_nvfp4_sut = nvfp4_quantizer.make_empty(
            (M, N), dtype=x_dtype, device=device, requires_grad=False
        )
        x_nvfp4_sut = nvfp4_quantizer.update_quantized(x, x_nvfp4_sut)

    qx = x_nvfp4_sut._rowwise_data.view(dtype=torch.uint8)
    sx = x_nvfp4_sut._rowwise_scale_inv
    qx_t = x_nvfp4_sut._columnwise_data.view(dtype=torch.uint8)
    sx_t = x_nvfp4_sut._columnwise_scale_inv

    ref_quantizer = NVFP4QuantizerRef(
        dtype=reference_utils.Fp4Formats.E2M1,
        rowwise=True,
        columnwise=True,
        pow_2_scales=True,
        quant_tile_shape=(32, 32) if with_2d_quantization else (1, 32),
    )
    x_ref = ref_quantizer.quantize(x)
    qx_ref = unpack_fp4(x_ref.data.view(dtype=torch.uint8))
    sx_ref = decode_scale_to_e8m0_u8(logical_scale_slice(x_ref.scale, (M, N // 32)))
    qx_t_ref = unpack_fp4(x_ref.data_t.view(dtype=torch.uint8))
    sx_t_ref = decode_scale_to_e8m0_u8(logical_scale_slice(x_ref.scale_t, (N, M // 32)))

    torch.testing.assert_close(unpack_fp4(qx), qx_ref, rtol=0, atol=0)
    torch.testing.assert_close(
        logical_scale_slice(sx, sx_ref.shape),
        sx_ref,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(unpack_fp4(qx_t), qx_t_ref, rtol=0, atol=0)
    torch.testing.assert_close(
        logical_scale_slice(sx_t, sx_t_ref.shape),
        sx_t_ref,
        rtol=0,
        atol=0,
    )

    dq = x_nvfp4_sut.dequantize(dtype=x_dtype)
    dq_ref = ref_dequantize_mxfp4(qx, sx, M, N, x_dtype)
    torch.testing.assert_close(dq, dq_ref, rtol=0, atol=0)


def check_mxfp4_columnwise_dequantize_versus_reference(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    use_cpp_allocator: bool,
    x_input=None,
    with_2d_quantization: bool = False,
) -> None:
    te_dtype = tex.DType.kFloat4E2M1
    device = "cuda"
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    x = x_input if x_input is not None else torch.randn((M, N), dtype=x_dtype, device=device)
    M, N = x.shape

    nvfp4_quantizer = NVFP4Quantizer(
        fp4_dtype=te_dtype,
        rowwise=False,
        columnwise=True,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=False,
        with_post_rht_amax=False,
        with_2d_quantization=with_2d_quantization,
    )
    if use_cpp_allocator:
        x_nvfp4_sut = nvfp4_quantizer(x)
    else:
        x_nvfp4_sut = nvfp4_quantizer.make_empty(
            (M, N), dtype=x_dtype, device=device, requires_grad=False
        )
        x_nvfp4_sut = nvfp4_quantizer.update_quantized(x, x_nvfp4_sut)

    qx_t = x_nvfp4_sut._columnwise_data.view(dtype=torch.uint8)
    sx_t = x_nvfp4_sut._columnwise_scale_inv

    ref_quantizer = NVFP4QuantizerRef(
        dtype=reference_utils.Fp4Formats.E2M1,
        rowwise=False,
        columnwise=True,
        pow_2_scales=True,
        quant_tile_shape=(32, 32) if with_2d_quantization else (1, 32),
    )
    x_ref = ref_quantizer.quantize(x)
    qx_t_ref = unpack_fp4(x_ref.data_t.view(dtype=torch.uint8))
    sx_t_ref = decode_scale_to_e8m0_u8(logical_scale_slice(x_ref.scale_t, (N, M // 32)))

    torch.testing.assert_close(unpack_fp4(qx_t), qx_t_ref, rtol=0, atol=0)
    torch.testing.assert_close(
        logical_scale_slice(sx_t, sx_t_ref.shape),
        sx_t_ref,
        rtol=0,
        atol=0,
    )

    dq = x_nvfp4_sut.dequantize(dtype=x_dtype)
    dq_ref = ref_dequantize_mxfp4_transpose(qx_t, sx_t, M, N, x_dtype)
    torch.testing.assert_close(dq, dq_ref, rtol=0, atol=0)


def check_mxfp4_optimize_for_gemm_scales(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    with_2d_quantization: bool = False,
) -> None:
    te_dtype = tex.DType.kFloat4E2M1
    device = "cuda"
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    x = torch.randn((M, N), dtype=x_dtype, device=device)
    compact_quantizer = NVFP4Quantizer(
        fp4_dtype=te_dtype,
        rowwise=True,
        columnwise=True,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=False,
        with_post_rht_amax=False,
        with_2d_quantization=with_2d_quantization,
    )
    optimized_quantizer = compact_quantizer.copy()
    optimized_quantizer.optimize_for_gemm = True

    compact = compact_quantizer(x)
    optimized = optimized_quantizer(x)

    assert optimized._with_gemm_swizzled_scales
    torch.testing.assert_close(
        optimized._rowwise_data.view(dtype=torch.uint8),
        compact._rowwise_data.view(dtype=torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        optimized._columnwise_data.view(dtype=torch.uint8),
        compact._columnwise_data.view(dtype=torch.uint8),
        rtol=0,
        atol=0,
    )

    rowwise_scale_ref = swizzle_scale_for_gemm_ref(compact._rowwise_scale_inv, (M, N // 32))
    columnwise_scale_ref = swizzle_scale_for_gemm_ref(
        compact._columnwise_scale_inv, (N, M // 32)
    )
    torch.testing.assert_close(optimized._rowwise_scale_inv, rowwise_scale_ref, rtol=0, atol=0)
    torch.testing.assert_close(
        optimized._columnwise_scale_inv, columnwise_scale_ref, rtol=0, atol=0
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(128, 128), (256, 512)])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_quantize_transpose(x_dtype, shape, use_cpp_allocator):
    check_mxfp4_quantize_transpose_versus_reference(
        x_dtype, shape[0], shape[1], use_cpp_allocator
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(128, 128), (256, 512)])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_rowwise_quantize(x_dtype, shape, use_cpp_allocator):
    check_mxfp4_rowwise_versus_reference(x_dtype, shape[0], shape[1], use_cpp_allocator)


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(128, 128), (256, 512)])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_columnwise_dequantize(x_dtype, shape, use_cpp_allocator):
    check_mxfp4_columnwise_dequantize_versus_reference(
        x_dtype, shape[0], shape[1], use_cpp_allocator
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(128, 128), (256, 512)])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_2d_rowwise_quantize(x_dtype, shape, use_cpp_allocator):
    check_mxfp4_rowwise_versus_reference(
        x_dtype, shape[0], shape[1], use_cpp_allocator, with_2d_quantization=True
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(128, 128), (256, 512)])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_2d_quantize_transpose(x_dtype, shape, use_cpp_allocator):
    check_mxfp4_quantize_transpose_versus_reference(
        x_dtype, shape[0], shape[1], use_cpp_allocator, with_2d_quantization=True
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(128, 128), (256, 512)])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_2d_columnwise_dequantize(x_dtype, shape, use_cpp_allocator):
    check_mxfp4_columnwise_dequantize_versus_reference(
        x_dtype, shape[0], shape[1], use_cpp_allocator, with_2d_quantization=True
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(128, 128), (256, 512)])
@pytest.mark.parametrize("with_2d_quantization", [False, True])
def test_mxfp4_optimize_for_gemm_swizzled_scales(
    x_dtype, shape, with_2d_quantization
):
    check_mxfp4_optimize_for_gemm_scales(
        x_dtype, shape[0], shape[1], with_2d_quantization=with_2d_quantization
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("input_case", ["zeros", "boundaries"])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_quantize_transpose_extrema_boundary(x_dtype, input_case, use_cpp_allocator):
    device = "cuda"
    M, N = 128, 128
    if input_case == "zeros":
        x = torch.zeros((M, N), dtype=x_dtype, device=device)
    else:
        x = make_boundary_input(M, N, x_dtype, device)

    check_mxfp4_quantize_transpose_versus_reference(
        x_dtype, M, N, use_cpp_allocator, x_input=x
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_quantize_transpose_noncontiguous(x_dtype, use_cpp_allocator):
    device = "cuda"
    M, N = 128, 256
    x_base = torch.randn((N, M), dtype=x_dtype, device=device)
    x = x_base.t()
    assert not x.is_contiguous()

    check_mxfp4_quantize_transpose_versus_reference(
        x_dtype, M, N, use_cpp_allocator, x_input=x
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("input_case", ["zeros", "boundaries"])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_columnwise_dequantize_extrema_boundary(x_dtype, input_case, use_cpp_allocator):
    device = "cuda"
    M, N = 128, 128
    if input_case == "zeros":
        x = torch.zeros((M, N), dtype=x_dtype, device=device)
    else:
        x = make_boundary_input(M, N, x_dtype, device)

    check_mxfp4_columnwise_dequantize_versus_reference(
        x_dtype, M, N, use_cpp_allocator, x_input=x
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_columnwise_dequantize_noncontiguous(x_dtype, use_cpp_allocator):
    device = "cuda"
    M, N = 128, 256
    x_base = torch.randn((N, M), dtype=x_dtype, device=device)
    x = x_base.t()
    assert not x.is_contiguous()

    check_mxfp4_columnwise_dequantize_versus_reference(
        x_dtype, M, N, use_cpp_allocator, x_input=x
    )

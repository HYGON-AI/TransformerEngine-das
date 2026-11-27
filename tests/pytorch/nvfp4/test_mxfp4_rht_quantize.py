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
from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import NVFP4QuantizerRef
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


def swizzle_scale_for_gemm_ref(scale: torch.Tensor, valid_shape: tuple[int, int]) -> torch.Tensor:
    scale_tile_rows = 128
    scale_tile_cols = 4
    swizzled_tile_rows = 32
    swizzled_tile_cols = 16
    output = torch.zeros_like(scale)
    output_flat = output.view(-1)
    scale_stride = scale.shape[1]

    for row in range(valid_shape[0]):
        for col in range(valid_shape[1]):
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


def check_mxfp4_rht_quantize_versus_reference(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    use_cpp_allocator: bool,
    return_transpose: bool,
    with_random_sign_mask: bool,
    contiguous: bool = True,
    optimize_for_gemm: bool = False,
) -> None:
    te_dtype = tex.DType.kFloat4E2M1
    device = "cuda"
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    x = torch.randn((M, N), dtype=x_dtype, device=device)
    if not contiguous:
        x = x.transpose(0, 1)
    M, N = x.shape

    quantizer = NVFP4Quantizer(
        fp4_dtype=te_dtype,
        rowwise=True,
        columnwise=return_transpose,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=True,
        with_post_rht_amax=False,
        with_random_sign_mask=with_random_sign_mask,
    )
    quantizer.optimize_for_gemm = optimize_for_gemm
    if use_cpp_allocator:
        x_mxfp4 = quantizer(x)
    else:
        x_mxfp4 = quantizer.make_empty(
            x.shape, dtype=x_dtype, device=device, requires_grad=False
        )
        x_mxfp4 = quantizer.update_quantized(x, x_mxfp4)

    ref_quantizer = NVFP4QuantizerRef(
        dtype=reference_utils.Fp4Formats.E2M1,
        rowwise=True,
        columnwise=return_transpose,
        pow_2_scales=True,
        eps=0.0,
        quant_tile_shape=(1, 32),
        with_rht=True,
        with_random_sign_mask=with_random_sign_mask,
        rht_dim=16,
    )
    x_ref = ref_quantizer.quantize(x)

    qx = unpack_fp4(x_mxfp4._rowwise_data.view(dtype=torch.uint8))
    qx_ref = unpack_fp4(x_ref.data.view(dtype=torch.uint8))
    sx_ref = decode_scale_to_e8m0_u8(x_ref.scale)
    if optimize_for_gemm:
        sx = x_mxfp4._rowwise_scale_inv
        sx_ref = swizzle_scale_for_gemm_ref(sx_ref, (M, N // 32))
    else:
        sx = x_mxfp4._rowwise_scale_inv[: sx_ref.shape[0], : sx_ref.shape[1]]

    torch.testing.assert_close(qx, qx_ref, rtol=0, atol=0)
    torch.testing.assert_close(sx, sx_ref, rtol=0, atol=0)

    if return_transpose:
        qx_t = unpack_fp4(x_mxfp4._columnwise_data.view(dtype=torch.uint8))
        qx_t_ref = unpack_fp4(x_ref.data_t.view(dtype=torch.uint8))
        sx_t_ref = decode_scale_to_e8m0_u8(x_ref.scale_t)
        if optimize_for_gemm:
            sx_t = x_mxfp4._columnwise_scale_inv
            sx_t_ref = swizzle_scale_for_gemm_ref(sx_t_ref, (N, M // 32))
        else:
            sx_t = x_mxfp4._columnwise_scale_inv[: sx_t_ref.shape[0], : sx_t_ref.shape[1]]

        torch.testing.assert_close(qx_t, qx_t_ref, rtol=0, atol=0)
        torch.testing.assert_close(sx_t, sx_t_ref, rtol=0, atol=0)


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.bfloat16])
@pytest.mark.parametrize("shape", [(128, 128), (256, 512), (512, 256)])
@pytest.mark.parametrize(
    "return_transpose", [True, False], ids=["quantize_transpose", "skip_transpose"]
)
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
@pytest.mark.parametrize(
    "with_random_sign_mask", [True, False], ids=["with_random_sign_mask", "no_random_sign_mask"]
)
def test_mxfp4_rht_quantize_versus_reference(
    x_dtype, shape, return_transpose, use_cpp_allocator, with_random_sign_mask
):
    check_mxfp4_rht_quantize_versus_reference(
        x_dtype,
        shape[0],
        shape[1],
        use_cpp_allocator,
        return_transpose,
        with_random_sign_mask,
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.bfloat16])
@pytest.mark.parametrize(
    "return_transpose", [True, False], ids=["quantize_transpose", "skip_transpose"]
)
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_rht_quantize_noncontiguous(x_dtype, return_transpose, use_cpp_allocator):
    check_mxfp4_rht_quantize_versus_reference(
        x_dtype,
        128,
        256,
        use_cpp_allocator,
        return_transpose,
        with_random_sign_mask=True,
        contiguous=False,
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.bfloat16])
@pytest.mark.parametrize("shape", [(128, 128), (256, 512)])
@pytest.mark.parametrize("use_cpp_allocator", [True, False])
def test_mxfp4_rht_quantize_optimize_for_gemm(x_dtype, shape, use_cpp_allocator):
    check_mxfp4_rht_quantize_versus_reference(
        x_dtype,
        shape[0],
        shape[1],
        use_cpp_allocator,
        return_transpose=True,
        with_random_sign_mask=True,
        optimize_for_gemm=True,
    )

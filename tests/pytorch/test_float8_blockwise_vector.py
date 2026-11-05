#!/usr/bin/env python
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
import transformer_engine.pytorch as te

from references.blockwise_quantizer_reference import BlockwiseQuantizerReference, QuantizeResult
from transformer_engine.pytorch import Float8BlockQuantizer
from transformer_engine.pytorch.constants import TE_DType
from transformer_engine.pytorch.fp8 import blockwise_fp8_block_len


recipe_available, reason_for_no_recipe = te.is_fp8_block_scaling_available(return_reason=True)

# Keep the default scope narrow while kernel instantiations are still being expanded.
# INPUT_DTYPES = [torch.bfloat16]
INPUT_DTYPES = [torch.float32, torch.bfloat16]
OUTPUT_DTYPES = [torch.float8_e4m3fn]
MODES = [
    pytest.param('rowwise', False, False, id='rowwise'),
    pytest.param('transpose', True, False, id='transpose'),
    pytest.param('compact', True, True, id='compact'),
]
TILE_SHAPE = (1, blockwise_fp8_block_len)
STRICT_ATOL = 0.0
STRICT_RTOL = 0.0


def _initialize_for_many_scales(
    shape: tuple[int, int],
    tile_shape: tuple[int, int],
    *,
    dtype: torch.dtype,
    device: str,
) -> torch.Tensor:
    """Populate each quantization tile with a distinct distribution."""
    tile_rows = math.ceil(shape[0] / tile_shape[0])
    tile_cols = math.ceil(shape[1] / tile_shape[1])
    tile_elements = tile_shape[0] * tile_shape[1]

    result = torch.empty(shape, dtype=dtype, device=device)
    tile_extrema = torch.linspace(
        1.0,
        float(tile_rows * tile_cols),
        steps=tile_rows * tile_cols,
        dtype=torch.float32,
        device=device,
    ).reshape(tile_rows, tile_cols)

    for tile_row in range(tile_rows):
        for tile_col in range(tile_cols):
            target = tile_extrema[tile_row, tile_col].item()
            step = (2.0 * target) / max(tile_elements - 1, 1)
            tile = torch.arange(
                -target,
                target + 0.5 * step,
                step=step,
                dtype=torch.float32,
                device=device,
            )
            tile = tile[:tile_elements].reshape(tile_shape).to(dtype=dtype)

            row_start = tile_row * tile_shape[0]
            col_start = tile_col * tile_shape[1]
            row_end = min(row_start + tile_shape[0], shape[0])
            col_end = min(col_start + tile_shape[1], shape[1])
            result[row_start:row_end, col_start:col_end] = tile[
                : row_end - row_start, : col_end - col_start
            ]

    return result


def _make_quantizer(
    output_dtype: torch.dtype,
    *,
    columnwise: bool,
    all_gather_usage: bool,
) -> Float8BlockQuantizer:
    return Float8BlockQuantizer(
        fp8_dtype=TE_DType[output_dtype],
        rowwise=True,
        columnwise=columnwise,
        amax_epsilon=0.0,
        force_pow_2_scales=True,
        block_scaling_dim=1,
        all_gather_usage=all_gather_usage,
    )


def _scale_mask(shape: tuple[int, int], device: torch.device, *, columnwise: bool) -> torch.Tensor:
    ref_quantizer = BlockwiseQuantizerReference()
    rows, cols = shape
    if columnwise:
        mask = torch.ones((cols, math.ceil(rows / TILE_SHAPE[1])), device=device)
    else:
        mask = torch.ones((rows, math.ceil(cols / TILE_SHAPE[1])), device=device)
    mask = ref_quantizer.scale_munger.munge_scale_shapes_for_backend(
        QuantizeResult(mask, mask, None, None),
        TILE_SHAPE,
    ).scale
    return mask


def _reference_result(
    x: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    columnwise: bool,
    all_gather_usage: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    ref_quantizer = BlockwiseQuantizerReference()
    qref_munged = ref_quantizer.quantize(
        x,
        quant_dtype=output_dtype,
        return_transpose=columnwise,
        eps=0.0,
        pow_2_scales=True,
        quant_tile_shape=TILE_SHAPE,
        munge_scale_shapes=True,
    )

    if not all_gather_usage:
        return qref_munged.data, qref_munged.scale, qref_munged.data_t, qref_munged.scale_t

    qref_compact = ref_quantizer.quantize(
        x,
        quant_dtype=output_dtype,
        return_transpose=columnwise,
        eps=0.0,
        pow_2_scales=True,
        quant_tile_shape=TILE_SHAPE,
        munge_scale_shapes=False,
    )
    q_colwise = None
    scale_colwise = None
    if columnwise:
        assert qref_compact.data_t is not None
        assert qref_compact.scale_t is not None
        q_colwise = qref_compact.data_t.transpose(-1, -2).contiguous()
        scale_colwise = qref_compact.scale_t.transpose(-1, -2).contiguous()
    return qref_compact.data, qref_compact.scale, q_colwise, scale_colwise


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    'shape',
    [(512, 768), (129, 32), (32, 129)],
    ids=['aligned', 'ragged_row_tail', 'ragged_col_tail'],
)
# @pytest.mark.parametrize('shape', [(301,300)], ids=['ragged'])
# @pytest.mark.parametrize('shape', [(128, 128)], ids=['aligned'])
@pytest.mark.parametrize('x_dtype', INPUT_DTYPES, ids=str)
@pytest.mark.parametrize('output_dtype', OUTPUT_DTYPES, ids=str)
@pytest.mark.parametrize('mode,columnwise,all_gather_usage', MODES)
def test_block_scaled_1d_cast_transpose_kernel_matches_reference(
    shape: tuple[int, int],
    x_dtype: torch.dtype,
    output_dtype: torch.dtype,
    mode: str,
    columnwise: bool,
    all_gather_usage: bool,
) -> None:
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)

    quantizer = _make_quantizer(
        output_dtype,
        columnwise=columnwise,
        all_gather_usage=all_gather_usage,
    )
    x = _initialize_for_many_scales(
        shape,
        TILE_SHAPE,
        dtype=x_dtype,
        device='cuda',
    )

    qx = quantizer.make_empty(shape, dtype=x.dtype, device=x.device, requires_grad=False)
    qx = quantizer.update_quantized(x, qx)

    q_rowwise_ref, scale_rowwise_ref, q_colwise_ref, scale_colwise_ref = _reference_result(
        x,
        output_dtype=output_dtype,
        columnwise=columnwise,
        all_gather_usage=all_gather_usage,
    )

    assert qx._rowwise_data is not None
    assert qx._rowwise_scale_inv is not None
    torch.testing.assert_close(
        qx._rowwise_data.view(dtype=output_dtype).float(),
        q_rowwise_ref.float(),
        atol=STRICT_ATOL,
        rtol=STRICT_RTOL,
    )
    if all_gather_usage:
        torch.testing.assert_close(
            qx._rowwise_scale_inv,
            scale_rowwise_ref,
            atol=STRICT_ATOL,
            rtol=STRICT_RTOL,
        )
    else:
        rowwise_scale = qx._rowwise_scale_inv * _scale_mask(
            shape,
            qx._rowwise_scale_inv.device,
            columnwise=False,
        )
        torch.testing.assert_close(
            rowwise_scale,
            scale_rowwise_ref,
            atol=STRICT_ATOL,
            rtol=STRICT_RTOL,
        )

    if not columnwise:
        assert qx._columnwise_data is None
        assert qx._columnwise_scale_inv is None
        return

    assert qx._columnwise_data is not None
    assert qx._columnwise_scale_inv is not None
    assert q_colwise_ref is not None
    assert scale_colwise_ref is not None

    torch.testing.assert_close(
        qx._columnwise_data.view(dtype=output_dtype).float(),
        q_colwise_ref.float(),
        atol=STRICT_ATOL,
        rtol=STRICT_RTOL,
    )
    if all_gather_usage:
        torch.testing.assert_close(
            qx._columnwise_scale_inv,
            scale_colwise_ref,
            atol=STRICT_ATOL,
            rtol=STRICT_RTOL,
        )
    else:
        colwise_scale = qx._columnwise_scale_inv * _scale_mask(
            shape,
            qx._columnwise_scale_inv.device,
            columnwise=True,
        )
        torch.testing.assert_close(
            colwise_scale,
            scale_colwise_ref,
            atol=STRICT_ATOL,
            rtol=STRICT_RTOL,
        )
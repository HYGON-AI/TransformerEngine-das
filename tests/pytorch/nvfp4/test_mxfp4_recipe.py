# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
import math

import pytest
import torch
import transformer_engine.pytorch as te
from transformer_engine.common import recipe
from transformer_engine.pytorch import NVFP4Quantizer
from transformer_engine.pytorch.constants import (
    MXFP4_BLOCK_SCALING_SIZE,
    NVFP4_BLOCK_SCALING_SIZE,
    fp4_block_scaling_size,
    uses_standard_mxfp4,
)
from transformer_engine.pytorch.quantization import (
    NVFP4BlockScalingRecipeState,
    get_align_size_for_quantization,
)
from transformer_engine.pytorch.tensor.nvfp4_tensor import round_up_to_nearest_multiple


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


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 recipe tests require ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
def test_mxfp4_recipe_uses_standard_mxfp4_on_supported_arch() -> None:
    assert uses_standard_mxfp4()
    assert fp4_block_scaling_size() == MXFP4_BLOCK_SCALING_SIZE


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 recipe tests require ROCm.")
@pytest.mark.skipif(not uses_standard_mxfp4(), reason="Requires gfx92a/gfx946 standard MXFP4.")
def test_mxfp4_recipe_align_size() -> None:
    nvfp4_recipe = recipe.NVFP4BlockScaling()
    assert get_align_size_for_quantization(nvfp4_recipe) == MXFP4_BLOCK_SCALING_SIZE


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 recipe tests require ROCm.")
@pytest.mark.skipif(not uses_standard_mxfp4(), reason="Requires gfx92a/gfx946 standard MXFP4.")
def test_mxfp4_recipe_quantizer_block_size() -> None:
    quantizer = NVFP4Quantizer(rowwise=True, columnwise=True)
    assert quantizer.is_quantizable(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16))
    assert not quantizer.is_quantizable(torch.randn(31, 64, device="cuda", dtype=torch.bfloat16))

    shape = (32, 64)
    tensor = quantizer.make_empty(shape, dtype=torch.bfloat16, device="cuda")
    assert tensor._rowwise_scale_inv.dtype == torch.uint8
    rowwise_scale_shape = quantizer.get_scale_shape(shape, columnwise=False)
    block_size = fp4_block_scaling_size()
    m, k = shape
    expected_rowwise_scale_shape = (
        round_up_to_nearest_multiple(m, 128),
        round_up_to_nearest_multiple(math.ceil(k / block_size), 4),
    )
    assert rowwise_scale_shape == expected_rowwise_scale_shape


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 recipe tests require ROCm.")
@pytest.mark.skipif(not uses_standard_mxfp4(), reason="Requires gfx92a/gfx946 standard MXFP4.")
def test_mxfp4_recipe_state_quantizers_match_recipe_flags() -> None:
    nvfp4_recipe = recipe.NVFP4BlockScaling()
    nvfp4_recipe.fp4_quant_fwd_inp = recipe.QParams(
        random_hadamard_transform=True,
        stochastic_rounding=False,
        fp4_2d_quantization=False,
    )
    nvfp4_recipe.fp4_quant_fwd_weight = recipe.QParams(
        random_hadamard_transform=False,
        stochastic_rounding=False,
        fp4_2d_quantization=True,
    )

    state = NVFP4BlockScalingRecipeState(nvfp4_recipe, mode="forward", num_quantizers=3)
    quantizers = state.make_quantizers()
    assert len(quantizers) == 3
    assert quantizers[0].with_rht is True
    assert quantizers[0].with_post_rht_amax is False
    assert quantizers[0].with_2d_quantization is False
    assert quantizers[0].with_amax_reduction is False
    assert quantizers[1].with_rht is False
    assert quantizers[1].with_2d_quantization is True
    assert quantizers[1].with_amax_reduction is False


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 recipe tests require ROCm.")
@pytest.mark.skipif(not uses_standard_mxfp4(), reason="Requires gfx92a/gfx946 standard MXFP4.")
def test_mxfp4_recipe_quantizer_skips_global_amax() -> None:
    nvfp4_recipe = recipe.NVFP4BlockScaling()
    nvfp4_recipe.fp4_quant_fwd_inp = recipe.QParams(
        random_hadamard_transform=True,
        stochastic_rounding=False,
        fp4_2d_quantization=False,
    )
    state = NVFP4BlockScalingRecipeState(nvfp4_recipe, mode="forward", num_quantizers=1)
    quantizer = state.make_quantizers()[0]
    assert quantizer.with_rht is True
    assert quantizer.with_post_rht_amax is False
    assert quantizer.with_amax_reduction is False


@pytest.mark.skipif(_is_hip(), reason="CUDA-only NVFP4 alignment reference.")
def test_nvfp4_recipe_align_size_cuda_reference() -> None:
    nvfp4_recipe = recipe.NVFP4BlockScaling()
    assert fp4_block_scaling_size() == NVFP4_BLOCK_SCALING_SIZE
    assert get_align_size_for_quantization(nvfp4_recipe) == 128

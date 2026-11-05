# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

import os
import math
import random

import pytest
import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch import NVFP4Quantizer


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


def generate_random_multiples_sum(total=1024, n=4, multiple=64):
    if total % multiple != 0:
        raise ValueError(f"Total ({total}) must be a multiple of {multiple}")
    if (total // multiple) < n:
        raise ValueError("Total too small for given n and multiple.")

    total_units = total // multiple
    cuts = sorted(random.sample(range(1, total_units), n - 1))
    parts = (
        [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, len(cuts))] + [total_units - cuts[-1]]
    )
    return [p * multiple for p in parts]


def generate_split_sections(M: int, edge_cases: str) -> list[int]:
    least_multiple = 64
    num_chunks = 4

    if M == 0:
        return [0] * num_chunks

    avg_split = M // num_chunks
    if edge_cases == "regular":
        split_sections = [avg_split] * num_chunks
    elif edge_cases == "zero_tokens_front":
        split_sections = [0] + [avg_split] * (num_chunks - 2) + [avg_split * 2]
    elif edge_cases == "zero_tokens_end":
        split_sections = [avg_split * 2] + [avg_split] * (num_chunks - 2) + [0]
    elif edge_cases == "zero_tokens_middle":
        split_sections = [avg_split] * (num_chunks - 2) + [0] + [avg_split * 2]
    elif edge_cases == "random_uneven_split":
        split_sections = generate_random_multiples_sum(M, num_chunks, least_multiple)
    else:
        raise ValueError(f"Invalid edge case: {edge_cases}")

    assert sum(split_sections) == M
    for split_section in split_sections:
        assert split_section % least_multiple == 0
    return split_sections


def get_mxfp4_scale_shape_no_padding(shape, columnwise):
    M = math.prod(shape[:-1])
    K = shape[-1]
    if columnwise:
        return (K, math.ceil(M / 32))
    return (M, math.ceil(K / 32))


def reference_group_quantize(
    x: torch.Tensor,
    quantizers: list[NVFP4Quantizer],
    split_sections: list[int],
    return_identity: bool,
    return_transpose: bool,
):
    x_chunks = torch.split(x, split_sections)
    x_qx, x_sx, x_amax_rowwise = [], [], []
    x_qx_t, x_sx_t, x_amax_colwise = [], [], []

    for i, x_chunk in enumerate(x_chunks):
        x_mxfp4 = quantizers[i](x_chunk)
        if return_identity:
            x_qx.append(x_mxfp4._rowwise_data.view(dtype=torch.uint8))
            x_sx.append(x_mxfp4._rowwise_scale_inv)
            x_amax_rowwise.append(x_mxfp4._amax_rowwise)
        else:
            x_qx.append(None)
            x_sx.append(None)
            x_amax_rowwise.append(None)
        if return_transpose:
            x_qx_t.append(x_mxfp4._columnwise_data.view(dtype=torch.uint8))
            x_sx_t.append(x_mxfp4._columnwise_scale_inv)
            x_amax_colwise.append(x_mxfp4._amax_columnwise)
        else:
            x_qx_t.append(None)
            x_sx_t.append(None)
            x_amax_colwise.append(None)

    return x_qx, x_sx, x_amax_rowwise, x_qx_t, x_sx_t, x_amax_colwise


def assert_same_shape_and_dtype(x: torch.Tensor, y: torch.Tensor) -> None:
    assert x.shape == y.shape
    assert x.dtype == y.dtype


def check_mxfp4_group_quantize_versus_reference(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    return_identity: bool,
    return_transpose: bool,
    split_sections: list[int],
    with_rht: bool = False,
    with_random_sign_mask: bool = True,
) -> None:
    te_dtype = tex.DType.kFloat4E2M1
    device = "cuda"
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)

    x = torch.randn((M, N), dtype=x_dtype, device=device)
    x_splits = torch.split(x, split_sections)

    quantizers = [
        NVFP4Quantizer(
            fp4_dtype=te_dtype,
            rowwise=return_identity,
            columnwise=return_transpose,
            with_amax_reduction=False,
            amax_reduction_group=None,
            with_rht=with_rht,
            with_post_rht_amax=False,
            with_random_sign_mask=with_random_sign_mask,
        )
        for _ in split_sections
    ]

    x_qx_ref, x_sx_ref, x_amax_rowwise_ref, x_qx_t_ref, x_sx_t_ref, x_amax_colwise_ref = (
        reference_group_quantize(
            x, quantizers, split_sections, return_identity, return_transpose
        )
    )
    split_quantize_outputs = tex.split_quantize(x, split_sections, quantizers)

    if return_identity:
        x_qx = [output._rowwise_data.view(dtype=torch.uint8) for output in split_quantize_outputs]
        x_sx = [output._rowwise_scale_inv for output in split_quantize_outputs]
        x_amax_rowwise = [output._amax_rowwise for output in split_quantize_outputs]
        for i in range(len(x_qx)):
            if split_sections[i] == 0:
                assert_same_shape_and_dtype(x_amax_rowwise[i], x_amax_rowwise_ref[i])
                assert_same_shape_and_dtype(x_qx[i], x_qx_ref[i])
                assert_same_shape_and_dtype(x_sx[i], x_sx_ref[i])
            else:
                torch.testing.assert_close(x_qx[i], x_qx_ref[i], atol=0.0, rtol=0.0)
                valid_scale_shape = get_mxfp4_scale_shape_no_padding(x_splits[i].shape, False)
                torch.testing.assert_close(
                    x_sx[i][: valid_scale_shape[0], : valid_scale_shape[1]],
                    x_sx_ref[i][: valid_scale_shape[0], : valid_scale_shape[1]],
                    atol=0.0,
                    rtol=0.0,
                )

    if return_transpose:
        x_qx_t = [
            output._columnwise_data.view(dtype=torch.uint8) for output in split_quantize_outputs
        ]
        x_sx_t = [output._columnwise_scale_inv for output in split_quantize_outputs]
        x_amax_colwise = [output._amax_columnwise for output in split_quantize_outputs]
        for i in range(len(x_qx_t)):
            if split_sections[i] == 0:
                assert_same_shape_and_dtype(x_amax_colwise[i], x_amax_colwise_ref[i])
                assert_same_shape_and_dtype(x_qx_t[i], x_qx_t_ref[i])
                assert_same_shape_and_dtype(x_sx_t[i], x_sx_t_ref[i])
            else:
                torch.testing.assert_close(x_qx_t[i], x_qx_t_ref[i], atol=0.0, rtol=0.0)
                valid_scale_shape = get_mxfp4_scale_shape_no_padding(x_splits[i].shape, True)
                torch.testing.assert_close(
                    x_sx_t[i][: valid_scale_shape[0], : valid_scale_shape[1]],
                    x_sx_t_ref[i][: valid_scale_shape[0], : valid_scale_shape[1]],
                    atol=0.0,
                    rtol=0.0,
                )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        (0, 128),
        (256, 128),
        (1024, 256),
        (1024, 512),
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.bfloat16], ids=str)
@pytest.mark.parametrize(
    "edge_cases",
    [
        "regular",
        "zero_tokens_front",
        "zero_tokens_end",
        "zero_tokens_middle",
        "random_uneven_split",
    ],
)
@pytest.mark.parametrize(
    "quantize_mode", ["quantize", "quantize_transpose", "quantize_colwise_only"]
)
@pytest.mark.parametrize("with_rht", [False, True], ids=["no_rht", "with_rht"])
@pytest.mark.parametrize(
    "with_random_sign_mask", [True, False], ids=["with_random_sign_mask", "no_random_sign_mask"]
)
def test_mxfp4_group_quantize_versus_reference(
    x_dtype,
    M,
    N,
    edge_cases,
    quantize_mode,
    with_rht,
    with_random_sign_mask,
):
    if with_rht and x_dtype != torch.bfloat16:
        pytest.skip("RHT only supports bfloat16")
    if M == 0 and edge_cases != "regular":
        pytest.skip("Zero-token matrix only needs regular split pattern")

    split_sections = generate_split_sections(M, edge_cases)
    if quantize_mode == "quantize":
        return_identity, return_transpose = True, False
    elif quantize_mode == "quantize_transpose":
        return_identity, return_transpose = True, True
    else:
        return_identity, return_transpose = False, True

    check_mxfp4_group_quantize_versus_reference(
        x_dtype=x_dtype,
        M=M,
        N=N,
        return_identity=return_identity,
        return_transpose=return_transpose,
        split_sections=split_sections,
        with_rht=with_rht,
        with_random_sign_mask=with_random_sign_mask,
    )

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

from test_mxfp4_quantize_hip import (
    ref_dequantize_mxfp4,
    ref_dequantize_mxfp4_transpose,
)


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


seed = 12345


def group_quantize_mxfp4(
    x: torch.Tensor,
    split_sections: list[int],
    use_stochastic_rounding: bool,
    use_tex_split_quantize: bool,
    use_rht: bool = False,
):
    num_tensors = len(split_sections)
    quantizers = [
        NVFP4Quantizer(
            rowwise=True,
            columnwise=True,
            with_amax_reduction=False,
            amax_reduction_group=None,
            with_rht=use_rht,
            with_post_rht_amax=False,
            stochastic_rounding=use_stochastic_rounding,
            with_2d_quantization=False,
        )
        for _ in range(num_tensors)
    ]

    if use_tex_split_quantize:
        outputs = tex.split_quantize(x, split_sections, quantizers)
        qx_list = [output._rowwise_data.view(dtype=torch.uint8) for output in outputs]
        sx_list = [output._rowwise_scale_inv for output in outputs]
        qx_t_list = [output._columnwise_data.view(dtype=torch.uint8) for output in outputs]
        sx_t_list = [output._columnwise_scale_inv for output in outputs]
    else:
        x_chunks = torch.split(x, split_sections)
        qx_list, sx_list, qx_t_list, sx_t_list = [], [], [], []
        for i in range(num_tensors):
            out = quantizers[i](x_chunks[i])
            qx_list.append(out._rowwise_data.view(dtype=torch.uint8))
            sx_list.append(out._rowwise_scale_inv)
            qx_t_list.append(out._columnwise_data.view(dtype=torch.uint8))
            sx_t_list.append(out._columnwise_scale_inv)

    return qx_list, sx_list, qx_t_list, sx_t_list


def quantize_mxfp4(
    x: torch.Tensor,
    use_stochastic_rounding: bool,
    use_2d: bool,
    use_rht: bool,
):
    quantizer = NVFP4Quantizer(
        rowwise=True,
        columnwise=True,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=use_rht,
        with_post_rht_amax=False,
        stochastic_rounding=use_stochastic_rounding,
        with_2d_quantization=use_2d,
    )
    out = quantizer(x)
    qx = out._rowwise_data.view(dtype=torch.uint8)
    sx = out._rowwise_scale_inv
    qx_t = out._columnwise_data.view(dtype=torch.uint8)
    sx_t = out._columnwise_scale_inv
    return qx, sx, qx_t, sx_t


def check_mxfp4_stochastic_rounding(
    x_dtype: torch.dtype,
    m: int,
    n: int,
    use_2d: bool,
    use_rht: bool,
    n_iters: int = 50,
) -> None:
    device = "cuda"
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    x = torch.randn((m, n), dtype=x_dtype, device=device) * 2 - 1

    q_rn, s_rn, q_t_rn, s_t_rn = quantize_mxfp4(
        x, use_stochastic_rounding=False, use_2d=use_2d, use_rht=use_rht
    )
    dq_rn = ref_dequantize_mxfp4(q_rn, s_rn, m, n, x_dtype)
    dq_t_rn = ref_dequantize_mxfp4_transpose(q_t_rn, s_t_rn, m, n, x_dtype)
    me_rn = torch.sqrt(((dq_rn - x).float() ** 2).mean())
    me_t_rn = torch.sqrt(((dq_t_rn - x).float() ** 2).mean())

    sr_result = torch.zeros_like(x, dtype=torch.float32)
    sr_t_result = torch.zeros_like(x, dtype=torch.float32)
    for _ in range(n_iters):
        q_sr, s_sr, q_t_sr, s_t_sr = quantize_mxfp4(
            x, use_stochastic_rounding=True, use_2d=use_2d, use_rht=use_rht
        )
        sr_result += ref_dequantize_mxfp4(q_sr, s_sr, m, n, x_dtype).float()
        sr_t_result += ref_dequantize_mxfp4_transpose(q_t_sr, s_t_sr, m, n, x_dtype).float()

    sr_result /= n_iters
    sr_t_result /= n_iters
    me_sr = torch.sqrt(((sr_result - x).float() ** 2).mean())
    me_t_sr = torch.sqrt(((sr_t_result - x).float() ** 2).mean())

    assert me_sr < me_rn, f"Rowwise SR RMSE {me_sr:.3e} >= RN RMSE {me_rn:.3e}"
    if not use_rht or use_2d:
        assert me_t_sr < me_t_rn, (
            f"Columnwise SR RMSE {me_t_sr:.3e} >= RN RMSE {me_t_rn:.3e}"
        )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "m, n",
    [
        (2048, 2048),
        (2048, 2080),
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("use_2d", [False, True], ids=str)
@pytest.mark.parametrize("use_rht", [False, True], ids=str)
def test_mxfp4_stochastic_rounding_versus_round_nearest(
    x_dtype: torch.dtype,
    use_2d: bool,
    use_rht: bool,
    m: int,
    n: int,
) -> None:
    if x_dtype == torch.float32 and use_rht:
        pytest.skip("RHT is only supported with bfloat16")
    check_mxfp4_stochastic_rounding(
        x_dtype=x_dtype,
        m=m,
        n=n,
        use_2d=use_2d,
        use_rht=use_rht,
    )


def check_mxfp4_group_stochastic_rounding(
    x_dtype: torch.dtype,
    m: int,
    n: int,
    num_splits: int,
    use_tex_split_quantize: bool,
    use_rht: bool = False,
    n_iters: int = 50,
) -> None:
    if use_rht and x_dtype != torch.bfloat16:
        pytest.skip("RHT is only supported with bfloat16")

    device = "cuda"
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    split_sections = [m // num_splits] * num_splits
    x_total = torch.randn((m, n), dtype=x_dtype, device=device) * 2 - 1
    x_splits = torch.split(x_total, split_sections)

    q_rn_list, s_rn_list, q_t_rn_list, s_t_rn_list = group_quantize_mxfp4(
        x_total,
        split_sections,
        use_stochastic_rounding=False,
        use_tex_split_quantize=use_tex_split_quantize,
        use_rht=use_rht,
    )

    sr_n_iter_results = []
    for _ in range(n_iters):
        sr_n_iter_results.append(
            group_quantize_mxfp4(
                x_total,
                split_sections,
                use_stochastic_rounding=True,
                use_tex_split_quantize=use_tex_split_quantize,
                use_rht=use_rht,
            )
        )

    for i, x in enumerate(x_splits):
        m_i, n_i = x.shape
        dq_rn = ref_dequantize_mxfp4(q_rn_list[i], s_rn_list[i], m_i, n_i, x_dtype)
        dq_t_rn = ref_dequantize_mxfp4_transpose(q_t_rn_list[i], s_t_rn_list[i], m_i, n_i, x_dtype)
        me_rn = torch.sqrt(((dq_rn - x).float() ** 2).mean())
        me_t_rn = torch.sqrt(((dq_t_rn - x).float() ** 2).mean())

        sr_result = torch.zeros_like(x, dtype=torch.float32)
        sr_t_result = torch.zeros_like(x, dtype=torch.float32)
        for iter_idx in range(n_iters):
            q_sr_list, s_sr_list, q_t_sr_list, s_t_sr_list = sr_n_iter_results[iter_idx]
            sr_result += ref_dequantize_mxfp4(q_sr_list[i], s_sr_list[i], m_i, n_i, x_dtype).float()
            sr_t_result += ref_dequantize_mxfp4_transpose(
                q_t_sr_list[i], s_t_sr_list[i], m_i, n_i, x_dtype
            ).float()

        sr_result /= n_iters
        sr_t_result /= n_iters
        me_sr = torch.sqrt(((sr_result - x).float() ** 2).mean())
        me_t_sr = torch.sqrt(((sr_t_result - x).float() ** 2).mean())

        assert me_sr < me_rn, (
            f"Split {i}: rowwise SR RMSE {me_sr:.3e} >= RN RMSE {me_rn:.3e}"
        )
        if not use_rht:
            assert me_t_sr < me_t_rn, (
                f"Split {i}: columnwise SR RMSE {me_t_sr:.3e} >= RN RMSE {me_t_rn:.3e}"
            )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "m, n",
    [
        (4096, 2048),
        (4096, 2080),
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("num_splits", [4, 8], ids=str)
@pytest.mark.parametrize("use_tex_split_quantize", [True, False], ids=str)
@pytest.mark.parametrize("use_rht", [False, True], ids=str)
def test_mxfp4_group_stochastic_rounding_versus_round_nearest(
    x_dtype: torch.dtype,
    m: int,
    n: int,
    num_splits: int,
    use_tex_split_quantize: bool,
    use_rht: bool,
) -> None:
    if use_rht and x_dtype != torch.bfloat16:
        pytest.skip("RHT is only supported with bfloat16")
    check_mxfp4_group_stochastic_rounding(
        x_dtype=x_dtype,
        m=m,
        n=n,
        num_splits=num_splits,
        use_tex_split_quantize=use_tex_split_quantize,
        use_rht=use_rht,
    )


@pytest.mark.skipif(not _is_hip(), reason="MXFP4 HIP test requires ROCm.")
@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("m, n", [(2048, 2048)])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16], ids=str)
def test_mxfp4_stochastic_rounding_sr_2d_rht_combo(m: int, n: int, x_dtype: torch.dtype) -> None:
    check_mxfp4_stochastic_rounding(
        x_dtype=x_dtype,
        m=m,
        n=n,
        use_2d=True,
        use_rht=True,
    )

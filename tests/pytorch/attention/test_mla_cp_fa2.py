# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


from itertools import accumulate
from math import sqrt

import pytest
import torch

from transformer_engine.pytorch.cpp_extensions import fused_attn as te


class _THDLayout:
    def __init__(self, sequences, device):
        used, physical = zip(*sequences)
        self.used = used
        self.physical = physical
        self.total = sum(physical)
        self.cu = self._offsets(used, device)
        self.padded = self._offsets(physical, device)

    @staticmethod
    def _offsets(lengths, device):
        return torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)

    def rows(self, sequence):
        start = sum(self.physical[:sequence])
        return slice(start, start + self.used[sequence])

    def assert_padding_zero(self, tensor):
        for index, (used, physical) in enumerate(zip(self.used, self.physical)):
            end = self.rows(index).stop
            assert torch.count_nonzero(tensor[end : end + physical - used]).item() == 0


def _dense_attention_reference(q, q_layout, blocks, dout, scale):
    q = q.float().requires_grad_()
    leaves = [q]
    fp32_blocks = []
    for k, v, k_layout, causal in blocks:
        k, v = k.float().requires_grad_(), v.float().requires_grad_()
        leaves.extend((k, v))
        fp32_blocks.append((k, v, k_layout, causal))
    out = torch.zeros_like(dout, dtype=torch.float32)
    lse = torch.zeros(q.shape[:2], dtype=torch.float32, device=q.device)
    loss = q.sum() * 0
    for seq, length in enumerate(q_layout.used):
        if length == 0:
            continue
        q_rows = q_layout.rows(seq)
        scores, values = [], []
        for k, v, k_layout, causal in fp32_blocks:
            k_rows = k_layout.rows(seq)
            if k_layout.used[seq] == 0:
                continue
            score = torch.einsum("qhd,khd->hqk", q[q_rows], k[k_rows]) * scale
            if causal:
                mask = torch.ones(score.shape[-2:], dtype=torch.bool, device=q.device).triu(1)
                score = score.masked_fill(mask, -torch.inf)
            scores.append(score)
            values.append(v[k_rows])
        if not scores:
            lse[q_rows] = -torch.inf
            continue
        scores = torch.cat(scores, dim=-1)
        result = torch.einsum("hqk,khd->qhd", scores.softmax(-1), torch.cat(values))
        loss = loss + (result * dout[q_rows].float()).sum()
        out[q_rows] = result.detach()
        lse[q_rows] = scores.detach().logsumexp(-1).transpose(0, 1)
    grads = torch.autograd.grad(loss, leaves, allow_unused=True)
    return out, lse, [g if g is not None else torch.zeros_like(t) for t, g in zip(leaves, grads)]


def _close(actual, expected):
    torch.testing.assert_close(actual.float(), expected, rtol=0.04, atol=0.025)


def _check_forward_backward(layout, block_layouts, deterministic, strided=False):
    device, heads, scale = layout.cu.device, 4, 1 / sqrt(192)

    def rand(rows, width):
        tensor = torch.randn(rows, heads, width, device=device, dtype=torch.bfloat16)
        if strided:
            return tensor.transpose(0, 1).contiguous().transpose(0, 1)
        return tensor

    q, dout = rand(layout.total, 192), rand(layout.total, 128)
    blocks = [(rand(x.total, 192), rand(x.total, 128), x, causal) for x, causal in block_layouts]
    out_ref, lse_ref, gradients = _dense_attention_reference(q, layout, blocks, dout, scale)
    backend = te.FusedAttnBackend.F16_arbitrary_seqlen
    calls, outputs, stats, rngs = [], [], [], []
    for k, v, k_layout, causal in blocks:
        args = (max(layout.physical), max(k_layout.physical), layout.cu, k_layout.cu, q, k, v)
        kwargs = dict(
            attn_scale=scale,
            qkv_layout="thd_thd_thd",
            o_format="thd",
            cu_seqlens_q_padded=layout.padded,
            cu_seqlens_kv_padded=k_layout.padded,
            attn_mask_type="padding_causal" if causal else "padding",
        )
        calls.append((args, kwargs))
        out, (lse, rng) = te.fused_attn_fwd(True, *args, q.dtype, backend, **kwargs)
        assert lse.shape == (*q.shape[:2], 1) and lse.dtype == torch.float32
        layout.assert_padding_zero(out)
        outputs.append(out)
        stats.append(lse.squeeze(-1))
        rngs.append(rng)
    block_lse = torch.stack(stats)
    lse = block_lse.logsumexp(dim=0)
    exp_weight = torch.where(lse.isfinite(), (block_lse - lse).exp(), 0)
    out = (torch.stack(outputs).float() * exp_weight.unsqueeze(-1)).sum(0).to(q.dtype)
    _close(out, out_ref)
    # Padded Q rows have no defined merged statistic. Only compare valid rows.
    for seq in range(len(layout.used)):
        rows = layout.rows(seq)
        torch.testing.assert_close(lse[rows], lse_ref[rows], rtol=3e-5, atol=3e-5)

    def backward(block, input_out, input_lse):
        args, kwargs = calls[block]
        return te.fused_attn_bwd(
            *args,
            input_out,
            dout,
            q.dtype,
            [input_lse.unsqueeze(-1), rngs[block]],
            backend,
            dqkv_layout="thd_thd_thd",
            do_format="thd",
            deterministic=deterministic,
            **kwargs,
        )[:3]

    block_grads = [backward(i, out, lse) for i in range(len(blocks))]
    _close(sum(x[0].float() for x in block_grads), gradients[0])
    for i, (dq, dk, dv) in enumerate(block_grads):
        _close(dk, gradients[2 * i + 1])
        _close(dv, gradients[2 * i + 2])
        layout.assert_padding_zero(dq)
        blocks[i][2].assert_padding_zero(dk)
        blocks[i][2].assert_padding_zero(dv)
        if deterministic:
            assert all(torch.equal(a, b) for a, b in zip((dq, dk, dv), backward(i, out, lse)))
    if len(blocks) == 2:
        wrong_dv = backward(0, outputs[0], stats[0])[2].float()
        assert (wrong_dv - gradients[2]).norm() / gradients[2].norm() > 0.15


@pytest.mark.parametrize(
    ("mode", "qk_width", "v_width"), [(None, 192, 128), ("fused", 192, 128), ("flash", 64, 64)]
)
def test_native_route(monkeypatch, mode, qk_width, v_width):
    if mode is None:
        monkeypatch.delenv("NVTE_MLA_CP", raising=False)
    else:
        monkeypatch.setenv("NVTE_MLA_CP", mode)
    q = torch.zeros((3, 1, qk_width), dtype=torch.bfloat16)
    v = torch.zeros((3, 1, v_width), dtype=torch.bfloat16)
    cu = torch.tensor([0, 3], dtype=torch.int32)
    rng = torch.zeros(2, dtype=torch.int64)
    stats = torch.zeros((3, 1, 1))
    native_grads = (q, q, v, None, None)
    monkeypatch.setattr(te.tex, "fused_attn_fwd", lambda *args: [v, stats, rng])
    monkeypatch.setattr(te.tex, "fused_attn_bwd", lambda *args: native_grads)
    backend = te.FusedAttnBackend.F16_arbitrary_seqlen
    layout = dict(qkv_layout="thd_thd_thd", o_format="thd")
    out, aux = te.fused_attn_fwd(True, 3, 3, cu, cu, q, q, v, q.dtype, backend, **layout)
    assert out is v and aux[0] is stats and aux[1] is rng
    grads = te.fused_attn_bwd(
        3,
        3,
        cu,
        cu,
        q,
        q,
        v,
        out,
        v,
        q.dtype,
        aux,
        backend,
        do_format="thd",
        dqkv_layout="thd_thd_thd",
        **layout,
    )
    assert grads is native_grads


@pytest.mark.parametrize(
    "case", ["plain", "strided", "padded", "half_kv", "second_chunk", "two_block", "empty"]
)
@pytest.mark.parametrize("deterministic", [False, True])
def test_mla_cp_fa2_thd(monkeypatch, case, deterministic):
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires HCU PyTorch")
    device = torch.device("cuda", torch.cuda.current_device())
    if not str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")).startswith(
        "gfx938"
    ):
        pytest.skip("requires the validated gfx938 FA2 target")
    from transformer_engine.pytorch.cpp_extensions import _mla_cp_fa2

    _mla_cp_fa2._fa2()  # Missing the required wheel is a failure on the target device.
    monkeypatch.setenv("NVTE_MLA_CP", "flash")
    torch.manual_seed(1729)

    plain = [(128, 128)]
    padded = [(73, 96), (51, 80), (0, 32)]
    half_kv = [(41, 96), (0, 80), (9, 32)]
    # Each pair is (valid tokens, physical tokens) for one packed sequence.
    query_spec, kv_blocks = {
        "plain": (plain, [(plain, True)]),
        "strided": (plain, [(plain, True)]),
        "padded": (padded, [(padded, True)]),
        "half_kv": (padded, [(half_kv, False)]),
        "second_chunk": ([(17, 32), (0, 32), (18, 32)], [([(47, 64), (37, 64), (52, 64)], False)]),
        "two_block": (padded, [(padded, True), (half_kv, False)]),
        "empty": (padded, [([(0, 96), (0, 80), (12, 32)], False)]),
    }[case]
    query_layout = _THDLayout(query_spec, device)
    blocks = [(_THDLayout(kv_spec, device), causal) for kv_spec, causal in kv_blocks]
    _check_forward_backward(query_layout, blocks, deterministic, strided=case == "strided")

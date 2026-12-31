# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _fa2():
    try:
        from flash_attn.flash_attn_interface import _flash_attn_varlen_forward
        from flash_attn_2_cuda import varlen_bwd
    except ImportError as exc:
        raise RuntimeError(
            "NVTE_MLA_CP=flash requires the HCU FlashAttention 2 split varlen forward/backward"
        ) from exc
    return _flash_attn_varlen_forward, varlen_bwd


@dataclass
class _PackedRows:
    selector: slice | torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    physical_tokens: int
    covers_buffer: bool

    def gather(self, tensor):
        if isinstance(self.selector, slice):
            return tensor[self.selector]
        return tensor.index_select(0, self.selector)

    def gather_lse(self, stats_ht):
        if isinstance(self.selector, slice):
            return stats_ht[:, self.selector].contiguous()
        return stats_ht.index_select(1, self.selector).contiguous()

    def restore(self, compact):
        if self.covers_buffer:
            return compact
        result = compact.new_zeros((self.physical_tokens, *compact.shape[1:]))
        if isinstance(self.selector, slice):
            result[self.selector].copy_(compact)
        else:
            result.index_copy_(0, self.selector, compact)
        return result


def _row_map(starts, lengths, physical_tokens, device, original_cu=None):
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    start = starts[0] if starts else 0
    contiguous = all(row == start + offset for row, offset in zip(starts, cu))
    covers_buffer = contiguous and start == 0 and cu[-1] == physical_tokens
    if contiguous:
        selector = slice(start, start + cu[-1])
    else:
        ends = torch.tensor(cu[1:], device=device, dtype=torch.int64)
        shifts = torch.tensor(
            [row - offset for row, offset in zip(starts, cu)], device=device, dtype=torch.int64
        )
        compact = torch.arange(cu[-1], device=device, dtype=torch.int64)
        seq = torch.searchsorted(ends, compact, right=True)
        selector = compact + shifts.index_select(0, seq)
    cu_device = (
        original_cu
        if original_cu is not None
        else torch.tensor(cu, device=device, dtype=torch.int32)
    )
    return _PackedRows(selector, cu_device, max(lengths, default=0), physical_tokens, covers_buffer)


def _step_rows(q, k, cu_q, cu_k, padded_q, padded_k, causal):
    if q.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("MLA CP FA2 THD packing requires host metadata and cannot be captured")

    # Transfer only distinct per-sequence metadata to host.
    if padded_q is None and padded_k is None:
        cu_q_host, cu_k_host = torch.stack((cu_q, cu_k)).cpu().tolist()
        offsets_q, offsets_k = cu_q_host, cu_k_host
    else:
        physical_q = cu_q if padded_q is None else padded_q
        physical_k = cu_k if padded_k is None else padded_k
        cu_q_host, cu_k_host, offsets_q, offsets_k = (
            torch.stack((cu_q, cu_k, physical_q, physical_k)).cpu().tolist()
        )

    lengths_q = [b - a for a, b in zip(cu_q_host, cu_q_host[1:])]
    lengths_k = [b - a for a, b in zip(cu_k_host, cu_k_host[1:])]
    if causal and lengths_q != lengths_k:
        raise ValueError("MLA CP FA2 causal steps require equal per-sequence Q and KV lengths")

    active = [i for i, (n, m) in enumerate(zip(lengths_q, lengths_k)) if n and m]
    all_active = len(active) == len(lengths_q)
    q_rows = _row_map(
        [offsets_q[i] for i in active],
        [lengths_q[i] for i in active],
        q.shape[0],
        q.device,
        cu_q.contiguous() if all_active else None,
    )
    k_rows = _row_map(
        [offsets_k[i] for i in active],
        [lengths_k[i] for i in active],
        k.shape[0],
        k.device,
        cu_k.contiguous() if all_active else None,
    )
    queries_without_keys = [
        slice(offsets_q[i], offsets_q[i] + n)
        for i, n in enumerate(lengths_q)
        if n and not lengths_k[i]
    ]
    return q_rows, k_rows, queries_without_keys


def _pack_for_fa2(rows, tensor):
    packed = rows.gather(tensor)
    return packed if packed.stride(-1) == 1 else packed.contiguous()


@torch.no_grad()
def fused_attn_fwd(q, k, v, cu_q, cu_k, padded_q, padded_k, scale, causal):
    q_rows, k_rows, queries_without_keys = _step_rows(
        q, k, cu_q, cu_k, padded_q, padded_k, causal
    )
    rng = None
    if q_rows.max_seqlen:
        forward, _ = _fa2()
        out, lse, _, rng = forward(
            q_rows.gather(q),
            k_rows.gather(k),
            k_rows.gather(v),
            q_rows.cu_seqlens,
            k_rows.cu_seqlens,
            q_rows.max_seqlen,
            k_rows.max_seqlen,
            0.0,
            scale,
            causal,
            -1,
            -1,
            0.0,
            None,
            False,
        )
        out = q_rows.restore(out)
        stats = q_rows.restore(lse.transpose(0, 1))
        if q_rows.covers_buffer:
            stats = stats.contiguous()
    else:
        out = v.new_zeros((q.shape[0], q.shape[1], v.shape[-1]))
        stats = q.new_zeros(q.shape[:2], dtype=torch.float32)
    for rows in queries_without_keys:
        stats[rows] = -torch.inf
    if rng is None:
        rng = q.new_zeros((2,), dtype=torch.int64)
    return out, [stats.unsqueeze(-1), rng]


@torch.no_grad()
def fused_attn_bwd(
    q,
    k,
    v,
    out,
    dout,
    aux,
    cu_q,
    cu_k,
    padded_q,
    padded_k,
    scale,
    causal,
    deterministic,
):
    if len(aux) != 2:
        raise ValueError("MLA CP FA2 backward requires LSE and RNG state")
    stats, rng = aux
    if stats.shape != (*q.shape[:2], 1) or stats.dtype != torch.float32:
        raise ValueError("MLA CP FA2 backward requires FP32 LSE with shape [Tq, H, 1]")

    q_rows, k_rows, _ = _step_rows(q, k, cu_q, cu_k, padded_q, padded_k, causal)
    if not q_rows.max_seqlen:
        return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v), None, None

    _, backward = _fa2()
    packed_q = _pack_for_fa2(q_rows, q)
    packed_k = _pack_for_fa2(k_rows, k)
    packed_v = _pack_for_fa2(k_rows, v)
    packed_out = _pack_for_fa2(q_rows, out)
    packed_dout = _pack_for_fa2(q_rows, dout)
    lse = q_rows.gather_lse(stats.squeeze(-1).transpose(0, 1))
    # varlen_bwd zeros dq/dk/dv internally when zero_tensors=True; avoid double zeroing.
    dq, dk, dv, *_ = backward(
        packed_dout,
        packed_q,
        packed_k,
        packed_v,
        packed_out,
        lse,
        torch.empty(packed_q.shape, dtype=q.dtype, device=q.device),
        torch.empty(packed_k.shape, dtype=k.dtype, device=k.device),
        torch.empty(packed_v.shape, dtype=v.dtype, device=v.device),
        q_rows.cu_seqlens,
        k_rows.cu_seqlens,
        None,
        q_rows.max_seqlen,
        k_rows.max_seqlen,
        0.0,
        scale,
        True,
        causal,
        -1,
        -1,
        0.0,
        deterministic,
        None,
        rng,
    )
    return q_rows.restore(dq), k_rows.restore(dk), k_rows.restore(dv), None, None

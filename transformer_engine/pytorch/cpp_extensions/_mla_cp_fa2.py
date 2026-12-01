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
        # Ends and row shifts are per-sequence; expand the row map on device.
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

def _check_tensors(q, k, v):
    if q.shape[1] == 0 or q.shape[1] != k.shape[1] or k.shape[:2] != v.shape[:2]:
        raise ValueError("MLA CP FA2 requires matching Q/K/V head counts and K/V token counts")
    if q.device != k.device or q.device != v.device:
        raise ValueError("MLA CP FA2 requires Q, K and V on the same device")

def _step_rows(q, k, cu_q, cu_k, padded_q, padded_k, max_q, max_k, causal):
    physical_q = cu_q if padded_q is None else padded_q
    physical_k = cu_k if padded_k is None else padded_k
    metadata = (cu_q, cu_k, physical_q, physical_k)
    if (
        any(
            t.ndim != 1 or t.dtype != torch.int32 or t.device != q.device or t.shape != cu_q.shape
            for t in metadata
        )
        or cu_q.numel() < 2
    ):
        raise ValueError("MLA CP FA2 requires equally sized device int32 THD cumulative lengths")
    if q.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("MLA CP FA2 THD packing requires host metadata and cannot be captured")

    # The existing split varlen ABI receives compact tensor sizes and max lengths on the host.
    # Read only the per-sequence metadata in one transfer, then expand indices on the device.
    cu_q_host, cu_k_host, offsets_q, offsets_k = torch.stack(metadata).cpu().tolist()
    lengths_q = [b - a for a, b in zip(cu_q_host, cu_q_host[1:])]
    lengths_k = [b - a for a, b in zip(cu_k_host, cu_k_host[1:])]
    for cu, offsets, lengths, tensor, max_length in (
        (cu_q_host, offsets_q, lengths_q, q, max_q),
        (cu_k_host, offsets_k, lengths_k, k, max_k),
    ):
        if (
            cu[0] != 0
            or offsets[0] != 0
            or offsets[-1] > tensor.shape[0]
            or any(
                length < 0 or length > max_length or length > end - start
                for length, start, end in zip(lengths, offsets, offsets[1:])
            )
        ):
            raise ValueError("Invalid MLA CP FA2 THD lengths or physical offsets")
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
    # FA2 accepts token and head strides. Only the head dimension must be contiguous.
    return packed if packed.stride(-1) == 1 else packed.contiguous()

@torch.no_grad()
def fused_attn_fwd(q, k, v, cu_q, cu_k, padded_q, padded_k, max_q, max_k, scale, causal):
    _check_tensors(q, k, v)
    q_rows, k_rows, queries_without_keys = _step_rows(
        q, k, cu_q, cu_k, padded_q, padded_k, max_q, max_k, causal
    )
    rng = None
    if q_rows.max_seqlen:
        forward, _ = _fa2()
        out, lse, _, rng = forward(
            _pack_for_fa2(q_rows, q),
            _pack_for_fa2(k_rows, k),
            _pack_for_fa2(k_rows, v),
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
        if lse.dtype != torch.float32 or lse.shape != (q.shape[1], out.shape[0]):
            raise RuntimeError("MLA CP FA2 expected packed FP32 LSE with shape [H, Tq]")
        out = q_rows.restore(out)
        stats = q_rows.restore(lse.transpose(0, 1)).contiguous()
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
    max_q,
    max_k,
    scale,
    causal,
    deterministic,
):
    _check_tensors(q, k, v)
    if len(aux) != 2:
        raise ValueError("MLA CP FA2 backward requires LSE and RNG state")
    stats, rng = aux
    if stats.shape != (*q.shape[:2], 1) or stats.dtype != torch.float32 or stats.device != q.device:
        raise ValueError("MLA CP FA2 backward requires device FP32 LSE [Tq,H,1]")
    output_shape = (*q.shape[:2], v.shape[-1])
    if any(
        t.shape != output_shape or t.dtype != q.dtype or t.device != q.device for t in (out, dout)
    ):
        raise ValueError("Invalid MLA CP FA2 backward O or dO")
    q_rows, k_rows, _ = _step_rows(q, k, cu_q, cu_k, padded_q, padded_k, max_q, max_k, causal)
    if not q_rows.max_seqlen:
        return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v), None, None

    _, backward = _fa2()
    packed_q = _pack_for_fa2(q_rows, q)
    packed_k = _pack_for_fa2(k_rows, k)
    packed_v = _pack_for_fa2(k_rows, v)
    packed_out = _pack_for_fa2(q_rows, out)
    packed_dout = _pack_for_fa2(q_rows, dout)
    lse = q_rows.gather(stats.squeeze(-1)).transpose(0, 1).contiguous()
    # The split backward consumes the O/LSE merged by Megatron across the full ring.
    dq, dk, dv, *_ = backward(
        packed_dout,
        packed_q,
        packed_k,
        packed_v,
        packed_out,
        lse,
        torch.zeros(packed_q.shape, dtype=q.dtype, device=q.device),
        torch.zeros(packed_k.shape, dtype=k.dtype, device=k.device),
        torch.zeros(packed_v.shape, dtype=v.dtype, device=v.device),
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

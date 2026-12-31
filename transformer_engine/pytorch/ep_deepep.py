# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HIP EP adapter using the installed DeepEP high-throughput Python API.

Captured temporaries use PyTorch Graph pools. Callers retain static Graph inputs
and keep the EP context initialized until all replays are finished.
"""

from functools import cached_property
from math import prod
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from deep_ep import Buffer


@triton.jit(do_not_specialize=["num_tokens"])
def _prepare_snapshot_kernel(
    memory, topk_idx, num_tokens,
    TOP_K: tl.constexpr, ROUTE_OFFSET: tl.constexpr, BLOCK: tl.constexpr,
):
    """Begin a route update and retain its private top-k snapshot."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    routes = tl.load(topk_idx + index, index < num_tokens * TOP_K, other=-1)
    output = memory.cast(tl.pointer_type(tl.int64))
    tl.store(output + ROUTE_OFFSET // 8 + index, routes, index < num_tokens * TOP_K)
    if tl.program_id(0) == 0:
        tl.store(output + 1, 0)
        tl.store(output + 2, num_tokens)
    # Consumers wait for the whole kernel through the existing stream ordering.


@triton.jit(do_not_specialize=["num_tokens"])
def _prepare_layout_kernel(
    memory, per_rank, per_rdma, per_expert, in_rank, recv_counts, num_tokens,
    RANKS: tl.constexpr, EXPERTS: tl.constexpr, RDMA_RANKS: tl.constexpr,
    OFFSETS: tl.constexpr, RDMA_OFFSET: tl.constexpr, BLOCK: tl.constexpr,
):
    """Preserve local send metadata and pack a separate reduction input."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    output = memory.cast(tl.pointer_type(tl.int32))
    rank_counts = tl.load(per_rank + index, index < RANKS, other=0)
    tl.store(output + OFFSETS[0] // 4 + index, rank_counts, index < RANKS)
    tl.store(recv_counts + index, rank_counts, index < RANKS)
    expert_counts = tl.load(per_expert + index, index < EXPERTS, other=0)
    tl.store(output + OFFSETS[1] // 4 + index, expert_counts, index < EXPERTS)
    tl.store(recv_counts + RANKS + index, expert_counts, index < EXPERTS)
    # Copy the bool bitmap as bytes, preserving the Tensor handle's byte ABI.
    flags = tl.load(in_rank.cast(tl.pointer_type(tl.uint8)) + index,
                    index < num_tokens * RANKS, other=0)
    tl.store(memory + OFFSETS[2] + index, flags, index < num_tokens * RANKS)
    if RDMA_RANKS:
        rdma_counts = tl.load(per_rdma + index, index < RDMA_RANKS, other=0)
        tl.store(output + RDMA_OFFSET // 4 + index, rdma_counts, index < RDMA_RANKS)


@triton.jit
def _prepare_counts_kernel(
    recv_counts, token_counts, header, total_recv_tokens,
    EXPERT_START: tl.constexpr, NUM_EXPERTS: tl.constexpr, RANK: tl.constexpr,
    ALIGNMENT: tl.constexpr, DROP: tl.constexpr, CAPACITY: tl.constexpr,
    WRITE_TOTAL: tl.constexpr, BLOCK: tl.constexpr,
):
    """Publish padded receive counts, retaining the demand before overflow."""
    expert = tl.arange(0, BLOCK)
    counts = tl.load(recv_counts + EXPERT_START + expert,
                     expert < NUM_EXPERTS, other=0).to(tl.int64)
    aligned = (counts + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    total = tl.sum(aligned, 0)
    if WRITE_TOTAL:
        tl.store(total_recv_tokens, total)
    if DROP:
        offsets = tl.cumsum(aligned, 0) - aligned
        budget = CAPACITY // ALIGNMENT * ALIGNMENT
        aligned = tl.minimum(aligned, tl.maximum(budget - offsets, 0))
    tl.store(token_counts + expert, aligned, expert < NUM_EXPERTS)
    tl.store(header + 3, tl.sum(aligned, 0))
    tl.store(header + 4, tl.load(recv_counts + RANK).to(tl.int64))


@triton.jit(do_not_specialize=["recv_rows"])
def _normalize_dispatch_indices_kernel(
    received_idx, scatter_index, saved_idx, num_recv_tokens, recv_rows,
    TOP_K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr,
):
    """Mask invalid routes and save receive IDs, including the reserved tail."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = offsets < N
    in_recv = active & (offsets < recv_rows * TOP_K)
    expert = tl.load(received_idx + offsets, in_recv, other=-1)
    row = tl.load(scatter_index + offsets, in_recv, other=-1)
    valid = (offsets // TOP_K < tl.load(num_recv_tokens)) & (expert >= 0) & (row >= 0)
    tl.store(scatter_index + offsets, tl.where(valid, row, -1), active)
    tl.store(saved_idx + offsets, tl.where(valid, expert, -1), active)


@triton.jit(do_not_specialize=["recv_rows", "num_tokens"])
def _save_dispatch_kernel(
    memory, rank_prefix, send_prefix, recv_prefix, recv_src_idx, send_head,
    recv_rows, num_tokens,
    RANKS: tl.constexpr, CHANNELS: tl.constexpr, CAPACITY: tl.constexpr,
    OFFSETS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Save node-local metadata and its valid receive extent in one launch."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    output = memory.cast(tl.pointer_type(tl.int32))
    rank_values = tl.load(rank_prefix + index, index < RANKS * RANKS, other=0)
    tl.store(output + OFFSETS[0] // 4 + index, rank_values, index < RANKS * RANKS)
    send_values = tl.load(send_prefix + index, index < RANKS * CHANNELS, other=0)
    tl.store(output + OFFSETS[1] // 4 + index, send_values, index < RANKS * CHANNELS)
    recv_values = tl.load(recv_prefix + index, index < RANKS * CHANNELS, other=0)
    tl.store(output + OFFSETS[2] // 4 + index, recv_values, index < RANKS * CHANNELS)
    source = tl.load(recv_src_idx + index, index < recv_rows, other=-1)
    tl.store(output + OFFSETS[3] // 4 + index, source, index < CAPACITY)
    head = tl.load(send_head + index, index < num_tokens * RANKS, other=0)
    tl.store(output + OFFSETS[4] // 4 + index, head, index < num_tokens * RANKS)
    if tl.program_id(0) == 0:
        header = memory.cast(tl.pointer_type(tl.int64))
        tl.store(header + 5, recv_rows)
        tl.store(header + 1, 2)
    # Stream dependencies publish all metadata after the complete kernel ends.


class _RouteField(NamedTuple):
    """One field: byte location, reserved Tensor shape, and source-row slicing policy."""

    offset: int
    nbytes: int
    dtype: torch.dtype
    shape: tuple
    source_rows: bool = False


class _RoutePlan(NamedTuple):
    """Static handle schema and stage launch constants; contains no route Tensors."""

    # Handle byte schema, shared across calls for one bootstrap/top-k.
    fields: dict
    nbytes: int
    regions: dict

    # Prepare metadata packing.
    prepare_offsets: tuple
    prepare_min_items: int
    rdma_ranks: int
    rdma_offset: int

    # Node-local dispatch metadata saving; unused for internode handles.
    save_offsets: tuple
    save_blocks: int

    @classmethod
    def build(cls, context: "DeepEPContext", top_k: int) -> "_RoutePlan":
        """Partition one handle by lifetime, sharing prepare scratch with native state."""
        size = context.buffer.group_size
        send = context.max_tokens_per_rank
        rows = send * size
        rdma = context.buffer.runtime.get_num_rdma_ranks()
        channels = context.num_channels
        byte_alignment = context._route_alignment
        # Raw Graphs may replay dispatch/combine with prepare outside capture.
        # Keep these inputs intact through the final forward replay, not just
        # through the first dispatch; received_idx must not reuse this region.
        send_fields = [
            ("topk_idx", torch.int64, (send, top_k), True),
            ("per_rank", torch.int32, (size,)),
            ("per_expert", torch.int32, (context.num_experts,)),
        ]
        if rdma > 1:
            # DeepEP internode_dispatch returns these fields after in_rank.
            # SourceMeta holds two int32 values, exposed as eight bytes.
            native_fields = [
                ("rdma_channel_prefix", torch.int32, (rdma, channels)),
                ("gbl_channel_prefix", torch.int32, (size, channels)),
                ("recv_rdma_channel_prefix", torch.int32, (rdma, channels)),
                ("recv_rdma_rank_prefix", torch.int32, (rdma,)),
                ("recv_gbl_channel_prefix", torch.int32, (size, channels)),
                ("recv_gbl_rank_prefix", torch.int32, (size,)),
                ("recv_src_meta", torch.uint8, (rows, 8)),
                ("send_rdma_head", torch.int32, (send, rdma), True),
                ("send_nvl_head", torch.int32, (rows, size // rdma)),
            ]
            send_fields.append(("per_rdma", torch.int32, (rdma,)))
        else:
            native_fields = [
                ("rank_prefix", torch.int32, (size, size)),
                ("send_channel_prefix", torch.int32, (size, channels)),
                ("recv_channel_prefix", torch.int32, (size, channels)),
                ("recv_src_idx", torch.int32, (rows,)),
                ("send_head", torch.int32, (send, size), True),
            ]
        # Header: generation, phase, source rows, expert rows, valid rows, native rows, optional RDMA rows.
        groups = (
            ("control", [("header", torch.int64, (7 if rdma > 1 else 6,))]),
            ("communication", native_fields),
            ("routing", [
                ("in_rank", torch.bool, (send, size), True),
                ("received_idx", torch.int64, (rows, top_k)),
                ("scatter_output_index", torch.int32, (rows, top_k)),
            ]),
            ("send", send_fields),
        )
        layout, regions = {}, {}
        offset = 0
        count_bytes = (size + context.num_experts) * torch.int32.itemsize
        for region_name, fields in groups:
            start = offset
            for name, dtype, shape, *source_rows in fields:
                offset = (offset + byte_alignment - 1) // byte_alignment * byte_alignment
                nbytes = prod(shape) * dtype.itemsize
                layout[name] = _RouteField(offset, nbytes, dtype, shape, *source_rows)
                offset += nbytes
            if region_name == "communication":
                # Counts are consumed before dispatch creates native metadata. They
                # never alias the local send counts or the persistent in_rank bitmap.
                offset = max(offset, start + count_bytes)
                layout["recv_counts"] = _RouteField(start, count_bytes, torch.int32,
                                                    (size + context.num_experts,))
            if region_name != "send":
                offset = (offset + byte_alignment - 1) // byte_alignment * byte_alignment
            regions[region_name] = (start, offset - start)
        layout.setdefault("per_rdma", None)
        rdma_field = layout["per_rdma"]
        rdma_ranks = rdma_field.shape[0] if rdma_field is not None else 0
        return cls(
            fields=layout,
            nbytes=offset,
            regions=regions,
            prepare_offsets=tuple(
                layout[name].offset for name in ("per_rank", "per_expert", "in_rank")
            ),
            prepare_min_items=max(context.num_experts, rdma_ranks),
            rdma_ranks=rdma_ranks,
            rdma_offset=rdma_field.offset if rdma_field is not None else 0,
            save_offsets=() if rdma > 1 else tuple(
                layout[name].offset for name in (
                    "rank_prefix", "send_channel_prefix", "recv_channel_prefix", "recv_src_idx", "send_head",
                )
            ),
            save_blocks=0 if rdma > 1 else triton.cdiv(max(rows, size * size, size * channels), 256),
        )


class _RouteTensors:
    """Typed views into the actual bytes of one copyable routing Tensor.

    The outer dimensions encode immutable top-k/alignment, so decoding does not
    read a GPU scalar. Every route-dependent value lives in the Tensor data.
    No Python state is attached to the Tensor or its storage. Static field
    descriptions are shared by the context. Prepare counts alias the native
    communication region only before dispatch. Send inputs remain separate
    from receive IDs because raw Graph replay can reuse a prepared route.
    Views are bound on first access
    and retained only by this short-lived object.
    """

    def __init__(self, context: "DeepEPContext", memory: torch.Tensor, num_tokens: int):
        context.require_initialized()
        if context.recv_capacity_per_rank is None and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("HIP EP eager mode is not graph capturable")
        top_k, self.alignment = memory.shape[:2]
        self.top_k = top_k
        self.num_tokens = num_tokens
        self.memory = memory.reshape(-1)
        self._context = context
        self._plan = context.route_layout(top_k)
        self._fields = self._plan.fields
        self.capacity = self._fields["received_idx"].shape[0]
        self.internode = self._plan.rdma_ranks > 0

    def __getattr__(self, name):
        """Bind only requested fields, caching views within this invocation."""
        field = self._fields.get(name, ...)
        if field is ...:
            raise AttributeError(f"{type(self).__name__} has no field {name!r}")
        tensor = None
        if field is not None:
            tensor = self.memory.narrow(0, field.offset, field.nbytes).view(field.dtype).view(field.shape)
            if field.source_rows:
                tensor = tensor[:self.num_tokens]
        setattr(self, name, tensor)
        return tensor

    @cached_property
    def layout(self):
        return self.per_rank, self.per_rdma, self.per_expert, self.in_rank

    @cached_property
    def handle(self):
        return (self.rank_prefix, self.send_channel_prefix, self.recv_channel_prefix,
                self.recv_src_idx, self.in_rank, self.send_head)

    @property
    def num_expert_rows(self):
        return self.header[3]

    @property
    def num_recv_tokens(self):
        return self.header[4]

    @property
    def native_recv_rows(self):
        """Receive extent written by the node-local dispatch kernel."""
        return self.header[5]

    @property
    def max_expert_rows(self) -> int:
        local_experts = self._context.num_experts // self._context.buffer.group_size
        return self.capacity * self.top_k + local_experts * (self.alignment - 1)

    def require_phase(self, context, phase):
        torch._assert_async(
            (self.header[0] == context.generation)
            & (self.header[1] >= phase)
            & (self.header[2] == self.num_tokens),
            "HIP EP handle is stale, has mismatched token count, or lacks prepare/dispatch",
        )

    def recv_rows(self, handle) -> int:
        """Return the native index extent for cached scatter and both gathers."""
        if not self.internode:
            return handle[3].size(0)
        # DeepEP's ten-tensor internode handle stores recv_src_meta at index 7.
        if len(handle) != 10:
            raise RuntimeError("Expected a ten-tensor DeepEP internode handle")
        return handle[7].size(0)

    def _internode_views(self, rows, rdma_rows):
        """Match DeepEP's public ten-tensor handle order."""
        return (
            self.in_rank, self.rdma_channel_prefix, self.gbl_channel_prefix,
            self.recv_rdma_channel_prefix, self.recv_rdma_rank_prefix,
            self.recv_gbl_channel_prefix, self.recv_gbl_rank_prefix,
            self.recv_src_meta[:rows], self.send_rdma_head, self.send_nvl_head[:rdma_rows],
        )

    def save_dispatch(self, handle):
        """Save the native communication handle returned by dispatch."""
        if self.internode:
            rows = rdma_rows = self.capacity
            if self._context.recv_capacity_per_rank is None:
                rows, rdma_rows = handle[7].size(0), handle[9].size(0)
                self.header[5:7].copy_(self.header.new_tensor([rows, rdma_rows]))
            # in_rank already aliases prepare. Reject ABI changes before copying.
            views = self._internode_views(rows, rdma_rows)
            for i, (dst, src) in enumerate(zip(views[1:], handle[1:]), 1):
                if dst.shape != src.shape or dst.dtype != src.dtype:
                    raise RuntimeError(
                        f"DeepEP handle[{i}] expected {dst.shape} {dst.dtype}, "
                        f"got {src.shape} {src.dtype}"
                    )
                dst.copy_(src)
            self.header[1].fill_(2)
        else:
            size = self._context.buffer.group_size
            channels = self._context.num_channels
            # Native node-local metadata is contiguous int32; in_rank already
            # aliases the prepared route. Only active source rows are saved.
            _save_dispatch_kernel[(self._plan.save_blocks,)](
                self.memory, handle[0], handle[1], handle[2], handle[3], handle[5],
                handle[3].size(0), self.num_tokens,
                size, channels, self.capacity, self._plan.save_offsets, BLOCK=256,
            )

    def native_handle(self, *, for_combine=False):
        if not self.internode:
            rank_prefix, send_prefix, recv_prefix, src_idx, in_rank, send_head = self.handle
            # Rank/channel prefixes bound the valid rows on the GPU. Keep the
            # reserved receive extent in both ordinary execution and capture.
            if for_combine:
                # The native combine notification can overwrite send_head.
                send_head = send_head.clone()
            return rank_prefix, send_prefix, recv_prefix, src_idx, in_rank, send_head
        rows = rdma_rows = self.capacity
        if self._context.recv_capacity_per_rank is None:
            rows, rdma_rows = self.header[5:7].tolist()
        handle = self._internode_views(rows, rdma_rows)
        if for_combine:
            # Native combine can overwrite both send heads.
            return (*handle[:-2], handle[-2].clone(), handle[-1].clone())
        return handle

    def combine_gather(
        self, expert_out: torch.Tensor, result: torch.Tensor, *,
        weight_grad: Optional[torch.Tensor] = None,
        grad_topk_weights: Optional[torch.Tensor] = None,
    ) -> None:
        """Gather pre-weighted outputs or dispatch gradients into TE tensors."""
        handle = self.native_handle(for_combine=True)
        rows = self.recv_rows(handle)
        ids = self.received_idx[:rows]
        # The expert computation already accounts for the routing coefficients.
        # Only dispatch backward also maps expert-major FP32 gradients to [T, K].
        self._context.buffer.combine_gather(
            expert_out, handle, self.scatter_output_index[:rows], ids,
            torch.ones_like(ids, dtype=torch.float32),
            topk_weights=weight_grad,
            out=result,
            out_topk_weights=grad_topk_weights,
            config=self._context.combine_config,
        )


def _check_capacity(required, capacity, message):
    if isinstance(required, torch.Tensor):
        # Captured counts must stay on the GPU, including on graph replay.
        torch._assert_async(required <= capacity, message)
    elif required > capacity:
        raise RuntimeError(message)


def prepare(
    context: "DeepEPContext",
    handle_mem: torch.Tensor,
    topk_idx: torch.Tensor,
    token_counts: torch.Tensor,
    top_k: int,
    alignment: int,
    total_recv_tokens: torch.Tensor,
) -> None:
    """Prepare send metadata and aligned receive counts; dispatch owns placement."""
    state = _RouteTensors(context, handle_mem, topk_idx.numel() // top_k)
    buffer = context.buffer
    if topk_idx.dim() < 2:
        raise RuntimeError("topk_idx must be at least 2D [..., top_k]")
    if not topk_idx.is_contiguous():
        raise RuntimeError("topk_idx must be contiguous")
    if topk_idx.dtype != torch.int64:
        raise RuntimeError("topk_idx must be int64. Cast with topk_idx.long() before calling.")
    if topk_idx.size(-1) != top_k:
        raise RuntimeError("topk_idx last dimension must match top_k")
    if topk_idx.numel() // top_k > context.max_tokens_per_rank:
        raise RuntimeError("token count exceeds bootstrap max_tokens_per_rank")
    num_local_experts = context.num_experts // buffer.group_size
    if token_counts.numel() != num_local_experts:
        raise RuntimeError("token_counts must have one entry per local expert")

    if (top_k, max(alignment, 1)) != (state.top_k, state.alignment):
        raise RuntimeError("prepare top_k/alignment must match EpBuffer")
    torch._assert_async(state.header[0] == context.generation, "HIP EP handle belongs to an old bootstrap")
    # Begin-update fields belong to prepare. Receive indices remain owned by
    # dispatch, and previously saved native state is inaccessible until phase 2.
    _prepare_snapshot_kernel[(max(triton.cdiv(topk_idx.numel(), 256), 1),)](
        state.memory, topk_idx, state.num_tokens,
        top_k, state._fields["topk_idx"].offset, BLOCK=256,
    )
    layout = buffer.get_dispatch_layout(state.topk_idx, context.num_experts)[:4]
    # Phase 0/1 scratch; save_dispatch replaces this region with native state.
    recv_counts = state.recv_counts
    plan = state._plan
    num_items = max(state.num_tokens * buffer.group_size, plan.prepare_min_items)
    _prepare_layout_kernel[(triton.cdiv(num_items, 256),)](
        state.memory, *layout, recv_counts, state.num_tokens,
        buffer.group_size, context.num_experts, plan.rdma_ranks, plan.prepare_offsets,
        plan.rdma_offset, BLOCK=256,
    )

    # Keep local send counts in the handle; reduce only the separate packed
    # counts. Dispatch owns receive order and expert row positions.
    dist.all_reduce(recv_counts, group=buffer.group)
    host_total = total_recv_tokens.is_cpu
    _prepare_counts_kernel[(1,)](
        recv_counts, token_counts, state.header,
        state.num_expert_rows if host_total else total_recv_tokens,
        buffer.group_size + buffer.rank * num_local_experts, num_local_experts,
        buffer.rank, state.alignment, context.drop_on_overflow,
        context.recv_capacity_per_rank or 0, not host_total,
        BLOCK=triton.next_power_of_2(num_local_experts),
    )
    if host_total:
        # Eager mode has no overflow: kept rows equal the original demand.
        total_recv_tokens.copy_(state.num_expert_rows, non_blocking=True)
    recv_capacity = context.recv_capacity_per_rank
    if not context.drop_on_overflow and recv_capacity is not None:
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing or recv_capacity < state.max_expert_rows:
            _check_capacity(
                state.num_expert_rows if capturing else int(state.num_expert_rows.item()),
                recv_capacity,
                "aligned expert token count exceeds bootstrap recv_capacity_per_rank",
            )
    state.header[1].fill_(1)


def dispatch(
    context: "DeepEPContext",
    handle_mem: torch.Tensor,
    tokens: torch.Tensor,
    topk_weights: torch.Tensor,
    recv_tokens: torch.Tensor,
    recv_topk_weights: torch.Tensor,
) -> None:
    """Dispatch directly into TE's padded expert-major token buffer."""
    state = _RouteTensors(context, handle_mem, tokens.numel() // tokens.size(-1))
    buffer = context.buffer
    state.require_phase(context, 1)
    for name, tensor, min_dim in (
        ("tokens", tokens, 2),
        ("topk_weights", topk_weights, 2),
        ("recv_tokens", recv_tokens, 2),
        ("recv_topk_weights", recv_topk_weights, 1),
    ):
        if tensor.dim() < min_dim:
            raise RuntimeError(f"{name} must be at least {min_dim}D")
        if not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")
    if tokens.dtype != torch.bfloat16 or recv_tokens.dtype != tokens.dtype:
        raise RuntimeError("HIP EP dispatch requires bfloat16 tokens and recv_tokens")
    if topk_weights.dtype != torch.float32 or recv_topk_weights.dtype != torch.float32:
        raise RuntimeError("HIP EP dispatch requires float32 topk_weights and recv_topk_weights")

    # Dispatch must use the same private route snapshot as get_dispatch_layout.
    flat_idx = state.topk_idx
    num_tokens, top_k = flat_idx.shape
    hidden_dim = tokens.size(-1)
    if hidden_dim * tokens.element_size() > context.max_token_bytes:
        raise RuntimeError("token row bytes exceed bootstrap max_token_bytes")
    flat_tokens = tokens.reshape(-1, hidden_dim)
    if (
        flat_tokens.size(0) != num_tokens
        or topk_weights.size(-1) != top_k
        or topk_weights.numel() != flat_idx.numel()
    ):
        raise RuntimeError("tokens and topk_weights must match the prepared routing shape")
    if recv_tokens.size(-1) != hidden_dim:
        raise RuntimeError("recv_tokens hidden dim must equal tokens hidden dim")
    capacity = recv_tokens.numel() // hidden_dim
    if recv_topk_weights.numel() != capacity:
        raise RuntimeError("recv_topk_weights total size must equal recv_tokens recv_pr")

    _check_capacity(
        state.num_expert_rows, capacity,
        "recv_capacity_per_rank is too small for the aligned expert tokens",
    )

    recv_tokens.zero_()
    state.scatter_output_index.fill_(-1)
    # Native exact-count dispatch may shrink the index Tensor's shape. Pass a
    # separate view so the persistent handle field keeps its reserved extent.
    scatter_index = state.scatter_output_index.view_as(state.scatter_output_index)
    recv_target = recv_tokens.reshape(-1, hidden_dim)
    weight_target = recv_topk_weights.reshape(-1)
    if context.drop_on_overflow:
        # DeepEP clears the passed weight target; clear only the extra caller tail.
        if capacity > context.recv_capacity_per_rank:
            weight_target[context.recv_capacity_per_rank:].zero_()
        # Larger caller buffers must not increase the configured receive budget.
        recv_target = recv_target[:context.recv_capacity_per_rank]
        weight_target = weight_target[:context.recv_capacity_per_rank]
    per_rank, per_rdma_rank, per_expert, in_rank = state.layout
    # Only the kept-row total survives dispatch. Graph pools retain this local
    # temporary until its captured consumers finish; handles never share it.
    scatter_stats = (
        torch.empty((4, context.num_experts // buffer.group_size), dtype=torch.int32,
                    device=handle_mem.device)
        if context.drop_on_overflow else None
    )
    _, received_idx, _, _, handle, _ = buffer.dispatch_scatter(
        flat_tokens,
        recv_target,
        scatter_index,
        scatter_topk_weights=weight_target,
        drop_on_overflow=context.drop_on_overflow,
        scatter_stats=scatter_stats,
        num_tokens_per_rank=per_rank,
        num_tokens_per_rdma_rank=per_rdma_rank,
        num_tokens_per_expert=per_expert,
        is_token_in_rank=in_rank,
        topk_idx=flat_idx,
        topk_weights=topk_weights.reshape(-1, top_k),
        expert_alignment=state.alignment,
        # Fixed-capacity IO can use a bounded receive extent without CPU count polling.
        # This bounds unique token/rank rows before expansion into expert rows.
        num_worst_tokens=state.capacity if context.recv_capacity_per_rank is not None else 0,
        config=context.dispatch_config,
    )
    if state.internode:
        rows = state.recv_rows(handle)
        if rows > state.capacity or received_idx.shape != (rows, top_k):
            raise RuntimeError("DeepEP internode scatter returned invalid receive dimensions")
    # Read only the native receive prefix and invalidate the full reserved tail.
    # Exact-count dispatch may shrink its index view; the handle keeps its extent.
    num_indices = state.scatter_output_index.numel()
    _normalize_dispatch_indices_kernel[(triton.cdiv(num_indices, 256),)](
        received_idx, state.scatter_output_index, state.received_idx, state.num_recv_tokens,
        received_idx.size(0), top_k, num_indices, BLOCK=256,
    )
    if context.drop_on_overflow:
        state.header[3].copy_(scatter_stats[2].sum(dtype=torch.int64))
    state.save_dispatch(handle)


def prepare_and_dispatch(
    context: "DeepEPContext",
    handle_mem: torch.Tensor,
    topk_idx: torch.Tensor,
    tokens: torch.Tensor,
    topk_weights: torch.Tensor,
    token_counts: torch.Tensor,
    total_recv_tokens: torch.Tensor,
    top_k: int,
    alignment: int,
    recv_tokens: Optional[torch.Tensor] = None,
    recv_topk_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare and dispatch into supplied buffers, or size both outputs in eager mode."""
    prepare(context, handle_mem, topk_idx, token_counts, top_k, alignment, total_recv_tokens)
    if recv_tokens is None and recv_topk_weights is None:
        torch.cuda.current_stream().synchronize()
        num_recv_tokens = int(total_recv_tokens.item())
        recv_tokens = tokens.new_empty((num_recv_tokens, tokens.shape[-1]))
        recv_topk_weights = topk_weights.new_empty((num_recv_tokens,))
    dispatch(context, handle_mem, tokens, topk_weights, recv_tokens, recv_topk_weights)
    return recv_tokens, recv_topk_weights


def combine(
    context: "DeepEPContext", handle_mem: torch.Tensor,
    expert_out: torch.Tensor, result: torch.Tensor,
) -> None:
    """Gather pre-weighted expert outputs directly into the caller's result."""
    if result.dim() < 2 or not result.is_contiguous():
        raise RuntimeError("result must be contiguous and at least 2D [..., H]")
    if result.dtype != torch.bfloat16:
        raise RuntimeError("HIP EP combine requires bfloat16 result")
    hidden_dim = result.size(-1)
    num_local_tokens = result.numel() // hidden_dim
    state = _RouteTensors(context, handle_mem, num_local_tokens)
    state.require_phase(context, 2)
    if expert_out.dim() < 2 or not expert_out.is_contiguous():
        raise RuntimeError("expert_out must be contiguous and at least 2D [..., H]")
    if expert_out.dtype != torch.bfloat16:
        raise RuntimeError("HIP EP combine requires bfloat16 expert_out")
    if expert_out.size(-1) != hidden_dim:
        raise RuntimeError("expert_out hidden dim must match result hidden dim")
    _check_capacity(
        state.num_expert_rows, expert_out.numel() // hidden_dim,
        "expert_out has too few rows for the dispatched expert layout",
    )

    state.combine_gather(expert_out.reshape(-1, hidden_dim), result.reshape(-1, hidden_dim))


def dispatch_bwd(
    context: "DeepEPContext",
    handle_mem: torch.Tensor,
    grad: torch.Tensor,
    g_recv_topk_weights: torch.Tensor,
    grad_tokens: torch.Tensor,
    grad_topk_weights: torch.Tensor,
) -> None:
    """Gather token and FP32 routing-weight gradients into caller-owned outputs."""
    num_tokens, hidden_dim = grad_tokens.shape
    top_k = grad_topk_weights.size(-1)
    state = _RouteTensors(context, handle_mem, num_tokens)
    state.require_phase(context, 2)
    if grad.dim() < 2 or not grad.is_contiguous() or not g_recv_topk_weights.is_contiguous():
        raise RuntimeError("grad must be at least 2D and both gradients must be contiguous")
    if grad.dtype != torch.bfloat16 or g_recv_topk_weights.dtype != torch.float32:
        raise RuntimeError(
            "HIP EP dispatch backward requires bfloat16 token and float32 weight gradients"
        )
    if grad.size(-1) != hidden_dim:
        raise RuntimeError("grad hidden dim must match grad_tokens hidden dim")
    if top_k != state.top_k:
        raise RuntimeError("grad_topk_weights must match the prepared top-k")
    capacity = grad.numel() // hidden_dim
    if g_recv_topk_weights.numel() != capacity:
        raise RuntimeError("g_recv_topk_weights total size must equal grad recv_pr")
    _check_capacity(
        state.num_expert_rows, capacity,
        "grad has too few rows for the dispatched expert layout",
    )
    state.combine_gather(
        grad.reshape(-1, hidden_dim), grad_tokens,
        weight_grad=g_recv_topk_weights.reshape(-1), grad_topk_weights=grad_topk_weights,
    )


def combine_bwd(
    context: "DeepEPContext",
    handle_mem: torch.Tensor,
    grad: torch.Tensor,
    grad_expert_out: torch.Tensor,
) -> None:
    """Redispatch source gradients directly into the TE expert buffer."""
    state = _RouteTensors(context, handle_mem, grad.numel() // grad.size(-1))
    buffer = context.buffer
    state.require_phase(context, 2)
    handle = state.native_handle()
    for name, tensor in (("grad", grad), ("grad_expert_out", grad_expert_out)):
        if tensor.dim() < 2:
            raise RuntimeError(f"{name} must be at least 2D [..., H]")
        if not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")
    if grad.dtype != torch.bfloat16 or grad_expert_out.dtype != grad.dtype:
        raise RuntimeError("HIP EP combine backward requires bfloat16 grad and grad_expert_out")
    hidden_dim = grad.size(-1)
    if grad_expert_out.size(-1) != hidden_dim:
        raise RuntimeError("grad_expert_out hidden dim must match grad H")
    if grad.numel() // hidden_dim != state.in_rank.size(0):
        raise RuntimeError("grad token count must match the prepared local token count")
    capacity = grad_expert_out.numel() // hidden_dim
    _check_capacity(
        state.num_expert_rows, capacity,
        "grad_expert_out has too few rows for the dispatched expert layout",
    )

    # Cached scatter reads the forward row positions without applying routing
    # weights. Empty receivers also participate in this communication.
    num_recv_rows = state.recv_rows(handle)
    grad_expert_out.zero_()
    buffer.dispatch_scatter(
        grad.reshape(-1, hidden_dim),
        grad_expert_out.reshape(-1, hidden_dim),
        state.scatter_output_index[:num_recv_rows],
        handle=handle,
        expert_alignment=state.alignment,
        drop_on_overflow=context.drop_on_overflow,
        num_worst_tokens=num_recv_rows if torch.cuda.is_current_stream_capturing() else 0,
        config=context.dispatch_config,
    )


class DeepEPContext:
    """Own the shared HIP communication resources for one TE EP bootstrap."""

    def __init__(self) -> None:
        self.buffer = None
        self.num_experts = 0
        self.max_tokens_per_rank = 0
        self.recv_capacity_per_rank = None
        self.drop_on_overflow = False
        self.zero_copy = False
        self.max_token_bytes = 0
        self.dispatch_config = None
        self.combine_config = None
        self.device = None
        self.generation = 0
        self.num_channels = 0
        # Match native allocator alignment for typed routing views.
        self._route_alignment = 256
        self._route_layouts = {}
        self._default_num_sms: Optional[int] = None
        self._failed = False

    def require_initialized(self) -> None:
        if self._failed:
            raise RuntimeError("DeepEP lifecycle previously failed; restart the EP processes")
        if self.buffer is None:
            raise RuntimeError("Call ep_bootstrap before creating or using a HIP EpBuffer")

    def route_layout(self, top_k: int) -> _RoutePlan:
        # Cache the schema and static stage parameters for this bootstrap.
        if top_k not in self._route_layouts:
            self._route_layouts[top_k] = _RoutePlan.build(self, top_k)
        return self._route_layouts[top_k]

    def create_handle(self, top_k: int, alignment: int, device: torch.device) -> torch.Tensor:
        """Allocate actual route data; clones carry all metadata without a registry."""
        self.require_initialized()
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        alignment = max(alignment, 1)
        nbytes = self.route_layout(top_k).nbytes
        unit = top_k * alignment * 8
        memory = torch.zeros((top_k, alignment, (nbytes + unit - 1) // unit * 8),
                             dtype=torch.uint8, device=device)
        route = _RouteTensors(self, memory, 0)
        route.header[0].fill_(self.generation)
        # Dispatch initializes scatter indices before the native kernel reads them.
        return memory

    def initialize(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        max_tokens_per_rank: int,
        recv_capacity_per_rank: Optional[int],
        hidden_dim: int,
        max_num_sms: int,
        max_token_dtype: torch.dtype,
        zero_copy: bool,
        drop_on_overflow: bool = False,
    ) -> None:
        """Create one ordinary BF16 DeepEP communication buffer."""
        if self._failed:
            raise RuntimeError("DeepEP lifecycle previously failed; restart the EP processes")
        if self.buffer is not None:
            raise RuntimeError("DeepEP is already initialized; call ep_finalize first")
        if max_token_dtype is not torch.bfloat16:
            raise NotImplementedError("HIP EP initialization currently supports only bfloat16")
        for name, value in (
            ("num_experts", num_experts),
            ("max_tokens_per_rank", max_tokens_per_rank),
            ("hidden_dim", hidden_dim),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        # NCCL-EP HT requires the group receive budget to cover its send limit.
        if recv_capacity_per_rank is not None and recv_capacity_per_rank < max_tokens_per_rank:
            raise ValueError("recv_capacity_per_rank must be at least max_tokens_per_rank")
        size = group.size()
        if num_experts % size:
            raise ValueError("num_experts must be divisible by the EP group size")
        if hidden_dim % 8:
            raise ValueError("HIP EP bfloat16 hidden_dim must be divisible by 8")
        if max_num_sms < 0:
            raise ValueError("max_num_sms must be nonnegative (0 means auto)")
        device = torch.cuda.current_device()
        device_sms = torch.cuda.get_device_properties(device).multi_processor_count
        if max_num_sms > device_sms:
            raise ValueError("max_num_sms must not exceed the device CU count")
        default_num_sms = self._default_num_sms or Buffer.num_sms
        # DeepEP requires a multiple of six CUs.
        num_sms = min(default_num_sms, max_num_sms or device_sms) // 6 * 6
        if num_sms < 6:
            raise ValueError("DeepEP needs at least 6 communication CUs within max_num_sms")

        # Set DeepEP's global communication configuration before creating the buffer.
        self._default_num_sms = default_num_sms
        Buffer.set_num_sms(num_sms)
        dispatch_config = Buffer.get_dispatch_config(size)
        combine_config = Buffer.get_combine_config(size)
        row_bytes = hidden_dim * 2
        num_nvl_bytes = max(
            config.get_nvl_buffer_size_hint(row_bytes, size)
            for config in (dispatch_config, combine_config)
        )
        num_rdma_bytes = max(
            config.get_rdma_buffer_size_hint(row_bytes, size)
            for config in (dispatch_config, combine_config)
        )

        try:
            buffer = Buffer(
                group,
                num_nvl_bytes=num_nvl_bytes,
                num_rdma_bytes=num_rdma_bytes,
                low_latency_mode=False,
                explicitly_destroy=True,
            )
        except Exception as error:
            # The constructor may already have allocated native IPC resources.
            # This package has no safe abort for an incomplete peer bootstrap.
            self._failed = True
            raise RuntimeError("DeepEP buffer initialization failed; restart the EP processes") from error
        self.buffer = buffer
        # DeepEP schedules three blocks per internode channel and two locally.
        self.num_channels = num_sms // (3 if buffer.runtime.get_num_rdma_ranks() > 1 else 2)
        self.num_experts = num_experts
        self.max_tokens_per_rank = max_tokens_per_rank
        self.recv_capacity_per_rank = recv_capacity_per_rank
        self.drop_on_overflow = drop_on_overflow
        self.zero_copy = zero_copy
        self.max_token_bytes = row_bytes
        self.dispatch_config = dispatch_config
        self.combine_config = combine_config
        self.device = device
        self.generation += 1

    def finalize(self) -> None:
        """Release the DeepEP buffer before destroying its borrowed process group."""
        if self._failed:
            raise RuntimeError("DeepEP lifecycle previously failed; restart the EP processes")
        if self.buffer is None:
            return
        try:
            with torch.cuda.device(self.device):
                self.buffer.destroy()
        except Exception as error:
            # Do not retry a native destroy that may already have freed resources.
            self._failed = True
            raise RuntimeError("DeepEP buffer finalization failed; restart the EP processes") from error
        self.buffer = None
        self.zero_copy = False
        self.drop_on_overflow = False
        self.dispatch_config = None
        self.combine_config = None
        self.device = None
        self._route_layouts.clear()

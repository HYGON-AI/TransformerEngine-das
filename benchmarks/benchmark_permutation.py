# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark for MoE permutation kernels on HCU/HIP platform."""
import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch import (
    moe_permute as te_permute,
    moe_unpermute as te_unpermute,
)

WARMUP = 50
ITERS = 200


def perf_test(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ITERS):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / ITERS


def bw_gb(num_bytes, ms):
    return num_bytes / ms / 1e6  # GB/s


def run_benchmark(te_dtype, num_tokens, num_expert, hidden_size, topK, num_out_tokens, dtype_str):
    if te_dtype == tex.DType.kFloat16:
        dtype = torch.float16
    else:
        dtype = torch.bfloat16

    elem_bytes = 2
    num_out = num_out_tokens if num_out_tokens is not None else num_tokens * topK

    # Inputs
    fwd_input = torch.rand((num_tokens, hidden_size), dtype=dtype).cuda()
    fwd_input.requires_grad_(True)

    if num_tokens > 0:
        indices = torch.stack(
            [torch.randperm(num_expert)[:topK] for _ in range(num_tokens)]
        ).to(torch.int32).cuda()
    else:
        indices = torch.empty((num_tokens, topK), dtype=torch.int32).cuda()

    probs = torch.rand(num_tokens, topK).float().cuda()
    probs = probs / probs.sum(dim=1, keepdim=True)
    probs.requires_grad_(True)

    # Permute fwd (with grad)
    perm_out, row_id_map = te_permute(fwd_input, indices, num_out, map_type="index")

    bwd_grad = torch.rand_like(perm_out)
    unperm_fwd_input = perm_out.detach().requires_grad_(True)
    probs2 = probs.detach().requires_grad_(True)

    unperm_out = te_unpermute(unperm_fwd_input, row_id_map, probs2, map_type="index")
    unperm_bwd_grad = torch.rand((num_tokens, hidden_size), dtype=dtype).cuda()

    # Benchmark permute fwd
    fwd_in_clone = fwd_input.detach().requires_grad_(True)
    t_pfwd = perf_test(lambda: te_permute(fwd_in_clone, indices, num_out, map_type="index"))
    pfwd_bytes = num_tokens * hidden_size * elem_bytes + num_out * hidden_size * elem_bytes

    # Benchmark permute bwd (via autograd)
    def permute_bwd():
        pout, _ = te_permute(fwd_in_clone, indices, num_out, map_type="index")
        pout.backward(bwd_grad, retain_graph=True)
        fwd_in_clone.grad = None

    t_pbwd = perf_test(permute_bwd)
    # permute bwd reads perm_out grad and writes input grad (same total bytes as fwd)
    pbwd_bytes = pfwd_bytes

    # Benchmark unpermute fwd
    t_ufwd = perf_test(
        lambda: te_unpermute(unperm_fwd_input, row_id_map, probs2, map_type="index")
    )
    # reads topK*num_tokens rows, writes num_tokens rows
    ufwd_bytes = (num_out * hidden_size + num_tokens * hidden_size) * elem_bytes

    # Benchmark unpermute bwd
    def unpermute_bwd():
        uout = te_unpermute(unperm_fwd_input, row_id_map, probs2, map_type="index")
        uout.backward(unperm_bwd_grad, retain_graph=True)
        unperm_fwd_input.grad = None
        probs2.grad = None

    t_ubwd = perf_test(unpermute_bwd)
    ubwd_bytes = ufwd_bytes

    shape_str = f"tok={num_tokens},h={hidden_size},E={num_expert},k={topK}"
    print(
        f"[{dtype_str}] {shape_str} | "
        f"permute fwd={t_pfwd:.4f}ms ({bw_gb(pfwd_bytes,t_pfwd):.1f}GB/s)  "
        f"bwd={t_pbwd:.4f}ms ({bw_gb(pbwd_bytes,t_pbwd):.1f}GB/s)  "
        f"| unpermute fwd={t_ufwd:.4f}ms ({bw_gb(ufwd_bytes,t_ufwd):.1f}GB/s)  "
        f"bwd={t_ubwd:.4f}ms ({bw_gb(ubwd_bytes,t_ubwd):.1f}GB/s)"
    )
    return t_pfwd, t_pbwd, t_ufwd, t_ubwd


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"warmup={WARMUP}, iters={ITERS}")
    print("=" * 120)

    # Representative shapes: small / medium / large
    shapes = [
        # (num_tokens, num_expert, hidden_size, topK, num_out_tokens)
        (4096,  16, 2048, 2, None),   # small
        (4096,  64, 4096, 6, None),   # medium
        (4096, 256, 7168, 6, None),   # large
        (4096, 512, 9216, 8, None),   # extra-large
    ]

    for dtype_name, te_dtype in [("fp16", tex.DType.kFloat16), ("bf16", tex.DType.kBFloat16)]:
        print(f"\n--- dtype={dtype_name} ---")
        for (nt, ne, hs, tk, no) in shapes:
            try:
                run_benchmark(te_dtype, nt, ne, hs, tk, no, dtype_name)
            except Exception as e:
                print(f"  ERROR {nt},{ne},{hs},{tk}: {e}")

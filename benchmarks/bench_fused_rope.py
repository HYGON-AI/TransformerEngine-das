# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark fused_rope forward + backward on HCU/CUDA."""
import time
import torch
import transformer_engine.pytorch as te
from transformer_engine.pytorch.attention.rope import (
    RotaryPositionEmbedding,
    apply_rotary_pos_emb,
)

WARMUP = 50
ITERS = 200
DEVICE = torch.device("cuda:0")


def bench(label, fn, warmup=WARMUP, iters=ITERS):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / iters
    print(f"{label}: {ms:.4f} ms")
    return ms


def run_fwd(t, emb, tensor_format, interleaved):
    return apply_rotary_pos_emb(t, emb, tensor_format=tensor_format,
                                interleaved=interleaved, fused=True)


def run_fwd_bwd(t, emb, tensor_format, interleaved):
    t2 = t.detach().requires_grad_(True)
    out = apply_rotary_pos_emb(t2, emb, tensor_format=tensor_format,
                               interleaved=interleaved, fused=True)
    out.sum().backward()


print("=" * 70)
print("fused_rope benchmark — sbhd format, interleaved=False")
print("=" * 70)

configs = [
    # (seq, batch, heads, hidden)
    (512, 2, 32, 128),
    (2048, 2, 64, 128),
    (4096, 2, 64, 128),
    (4096, 4, 64, 128),
    (4096, 2, 64, 256),
    (8192, 2, 64, 128),
]

for (s, b, h, hidden) in configs:
    for dtype in [torch.float16, torch.bfloat16]:
        t = torch.rand((s, b, h, hidden), dtype=dtype, device=DEVICE)
        t.requires_grad_(True)
        rope = RotaryPositionEmbedding(hidden, 1.0, interleaved=False)
        emb = rope(s).to(DEVICE)

        numel = s * b * h * hidden
        label = f"s={s},b={b},h={h},d={hidden},{dtype.__str__().split('.')[-1]}"

        fwd_ms = bench(f"FWD {label}", lambda: run_fwd(t, emb, "sbhd", False))
        bwd_ms = bench(f"BWD {label}", lambda: run_fwd_bwd(t, emb, "sbhd", False))

        # bytes: src(2) + freqs(4*d/2) + dst(2)  — approximate
        bytes_io = numel * (2 + 2) + s * (hidden // 2) * 4
        fwd_gbps = bytes_io / fwd_ms / 1e6
        print(f"  => fwd {fwd_ms:.4f}ms  bwd {bwd_ms:.4f}ms  ~{fwd_gbps:.0f} GB/s")

print("\nDone.")

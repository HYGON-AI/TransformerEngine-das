# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark scaled_aligned_causal_masked_softmax fwd+bwd on HCU."""
import time
import torch
import transformer_engine.pytorch.cpp_extensions as tex

WARMUP = 50
ITERS  = 200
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


# (batches, attn_heads, query_seq_len, key_seq_len)
CONFIGS = [
    (2,  16,  512,   512),
    (2,  16, 1024,  1024),
    (2,  16, 2048,  2048),
    (2,  32,  512,   512),
    (2,  32, 1024,  1024),
    (4,  32, 1024,  1024),
    (1,  16, 2048,  4096),
    (1,  16, 4096,  4096),
    (1,   8, 4096,  8192),
]

print("=" * 72)
print("scaled_aligned_causal_masked_softmax  fwd + bwd  benchmark")
print("=" * 72)

for (b, h, sq, sk) in CONFIGS:
    for dtype in [torch.float16, torch.bfloat16]:
        x = torch.randn(b, h, sq, sk, dtype=dtype, device=DEVICE)
        x.requires_grad_(True)
        scale = torch.tensor([1.0])
        dtype_str = str(dtype).split(".")[-1]
        label = f"b={b},h={h},sq={sq},sk={sk},{dtype_str}"

        def run_fwd():
            return tex.scaled_aligned_causal_masked_softmax_forward(x.detach(), scale[0])

        def run_fwd_bwd():
            x2 = x.detach().requires_grad_(True)
            out = tex.scaled_aligned_causal_masked_softmax_forward(x2, scale[0])
            grad = torch.ones_like(out)
            dx = tex.scaled_aligned_causal_masked_softmax_backward(grad, out, scale[0])
            return dx

        fwd_ms = bench(f"FWD {label}", run_fwd)
        bwd_ms = bench(f"BWD {label}", run_fwd_bwd)

        # Bandwidth estimate: fwd reads src (2B) + writes dst (2B)
        numel = b * h * sq * sk
        bytes_fwd = numel * 2 * 2  # read+write fp16
        gbps = bytes_fwd / fwd_ms / 1e6
        print(f"  => fwd {fwd_ms:.4f}ms  bwd {bwd_ms:.4f}ms  ~{gbps:.0f} GB/s\n")

print("Done.")

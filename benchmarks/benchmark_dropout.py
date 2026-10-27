#!/usr/bin/env python3
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark TransformerEngine dropout fwd+bwd on HCU.

"""
import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex

WARMUP = 20
REPEAT = 200
PROB = 0.1

def bench(fn, warmup=WARMUP, repeat=REPEAT):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeat  # ms

def calc_bw(numel, dtype_bytes, ms, extra_tensors=1):
    # fwd: read input + write output + write mask(1bit/elem -> numel/8 bytes)
    total_bytes = numel * dtype_bytes * (1 + extra_tensors) + numel // 8
    return total_bytes / (ms * 1e-3) / 1e9  # GB/s

shapes = [
    (1024,),
    (4096,),
    (128, 1024),
    (512, 1024),
    (1024, 4096),
    (2048, 4096),
    (4096, 4096),
    (8192, 4096),
]

print(f"{'Shape':>20} {'dtype':>6} {'numel':>10} {'fwd_ms':>8} {'fwd_GB/s':>10} {'bwd_ms':>8} {'bwd_GB/s':>10}")
print("-" * 82)

for dtype in [torch.float16, torch.bfloat16]:
    dbytes = 2
    for shape in shapes:
        numel = 1
        for d in shape: numel *= d
        if numel % 16 != 0:
            continue

        x = (torch.randn(shape, dtype=dtype, device="cuda") + 1.0).contiguous()
        out, mask = tex.dropout_fwd(x, PROB)
        dy = torch.randn_like(out)

        fwd_ms = bench(lambda: tex.dropout_fwd(x, PROB))
        bwd_ms = bench(lambda: tex.dropout_bwd(dy, mask, PROB))

        fwd_bw = calc_bw(numel, dbytes, fwd_ms, extra_tensors=1)
        bwd_bw = (numel * dbytes * 2 + numel // 8) / (bwd_ms * 1e-3) / 1e9

        dtype_str = "fp16" if dtype == torch.float16 else "bf16"
        print(f"{str(shape):>20} {dtype_str:>6} {numel:>10} {fwd_ms:>8.3f} {fwd_bw:>10.1f} {bwd_ms:>8.3f} {bwd_bw:>10.1f}")

print("-" * 82)
print("Note: GB/s = (read+write bytes) / latency. HBM peak ~900 GB/s on HCU.")

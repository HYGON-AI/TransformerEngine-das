# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark RMSNorm forward and backward on HCU."""
import time
import torch
import transformer_engine.pytorch as te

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
    return ms


# (batch_size * seq_len, hidden_size)
CONFIGS = [
    (512,   512),
    (512,   768),
    (512,  1024),
    (512,  2048),
    (512,  4096),
    (512,  8192),
    (2048,  512),
    (2048, 1024),
    (2048, 2048),
    (2048, 4096),
    (4096, 1024),
    (4096, 2048),
    (4096, 4096),
    (4096, 8192),
    (8192, 4096),
]

print("=" * 80)
print("RMSNorm forward + backward benchmark on HCU")
print("=" * 80)

for dtype in [torch.float16, torch.bfloat16]:
    dtype_str = str(dtype).split(".")[-1]
    print(f"\n--- dtype={dtype_str} ---")
    print(f"{'shape (rows x cols)':<28} {'fwd_ms':>10} {'bwd_ms':>10} {'fwd_GB/s':>12} {'bwd_GB/s':>12}")
    print("-" * 74)

    for (rows, hidden) in CONFIGS:
        model = te.RMSNorm(hidden, eps=1e-5, params_dtype=dtype, device=DEVICE)

        x = torch.randn(rows, hidden, dtype=dtype, device=DEVICE, requires_grad=True)
        w = model.weight  # (hidden,)

        def run_fwd():
            with torch.no_grad():
                return model(x.detach())

        def run_fwd_bwd():
            x2 = x.detach().requires_grad_(True)
            out = model(x2)
            out.backward(torch.ones_like(out))
            return x2.grad

        fwd_ms = bench(f"fwd {rows}x{hidden} {dtype_str}", run_fwd)
        bwd_ms = bench(f"bwd {rows}x{hidden} {dtype_str}", run_fwd_bwd)

        bytes_elem = 2  # fp16/bf16
        # fwd: read x (rows*hidden), read gamma (hidden), write z (rows*hidden), write rs (rows*4B)
        fwd_bytes = rows * hidden * bytes_elem * 2 + hidden * bytes_elem + rows * 4
        # bwd: read dz, x, gamma, rs; write dx, dgamma_part
        bwd_bytes = (rows * hidden * bytes_elem * 3 + hidden * bytes_elem +
                     rows * 4 + rows * hidden * bytes_elem + hidden * 4)
        fwd_gbs = fwd_bytes / fwd_ms / 1e6
        bwd_gbs = bwd_bytes / bwd_ms / 1e6

        label = f"{rows}x{hidden}"
        print(f"{label:<28} {fwd_ms:>10.4f} {bwd_ms:>10.4f} {fwd_gbs:>12.1f} {bwd_gbs:>12.1f}")

print("\nDone.")

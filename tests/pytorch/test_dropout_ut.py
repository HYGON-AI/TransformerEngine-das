#!/usr/bin/env python3
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone UT for TransformerEngine dropout (HCU/HIP).

Covers: FP16/BF16 fwd+bwd, dropout rates, shape variety.
"""
import math, sys, torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex

PASS, FAIL = 0, 0

def chk(cond, msg):
    global PASS, FAIL
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {msg}")
    if cond: PASS += 1
    else: FAIL += 1

def run_case(dtype, shape, prob):
    numel = 1
    for d in shape: numel *= d
    if numel % 16 != 0:
        print(f"  [SKIP] {dtype} {shape} p={prob} (numel not %16)")
        return

    tag = f"{str(dtype).split('.')[-1]} shape={shape} p={prob}"
    x = (torch.randn(shape, dtype=dtype, device="cuda") + 1.0).contiguous()

    # --- forward ---
    out, mask = tex.dropout_fwd(x, prob)
    chk(out.shape == x.shape, f"{tag} fwd output shape")
    chk(out.dtype == dtype, f"{tag} fwd output dtype")
    chk(mask.dtype == torch.uint8, f"{tag} mask dtype=uint8")
    chk(mask.numel() == numel // 8, f"{tag} mask size={mask.numel()} expected={numel//8}")

    if prob == 0.0:
        chk(torch.allclose(out, x), f"{tag} p=0 identity")
    else:
        scale = 1.0 / (1.0 - prob)
        kept = out != 0
        dropped = ~kept
        if kept.any():
            expected = x[kept] * scale
            rel_err = (out[kept] - expected).abs().max() / (expected.abs().max() + 1e-8)
            chk(rel_err.item() < 2e-2, f"{tag} kept values scale correct (rel={rel_err.item():.4f})")
        # Statistical: observed dropout rate within 4-sigma
        obs = dropped.float().mean().item()
        sigma = math.sqrt(prob * (1 - prob) / numel)
        chk(abs(obs - prob) < 4 * sigma,
            f"{tag} dropout rate obs={obs:.3f} expected={prob:.3f}")

    # --- backward ---
    dy = torch.randn(shape, dtype=dtype, device="cuda").contiguous()
    dx = tex.dropout_bwd(dy, mask, prob)
    chk(dx.shape == dy.shape, f"{tag} bwd dx shape")
    chk(dx.dtype == dtype, f"{tag} bwd dx dtype")
    if prob > 0:
        # zero positions in output -> zero gradient
        zeros = (out == 0)
        if zeros.any():
            chk((dx[zeros] == 0).all().item(), f"{tag} bwd zeroed positions get zero grad")
        kept = ~zeros
        if kept.any():
            scale = 1.0 / (1.0 - prob)
            rel_err = (dx[kept] - dy[kept] * scale).abs().max() / (dy[kept].abs().max() + 1e-8)
            chk(rel_err.item() < 2e-2, f"{tag} bwd kept grad scale correct (rel={rel_err.item():.4f})")

print("=" * 64)
print("TE Dropout Standalone UT  (FP16 + BF16, fwd + bwd)")
print("=" * 64)

for dtype in [torch.float16, torch.bfloat16]:
    print(f"\n--- {dtype} ---")
    for shape, prob in [
        ((128,),          0.0),
        ((128,),          0.5),
        ((256, 256),      0.1),
        ((256, 256),      0.5),
        ((256, 256),      0.9),
        ((32, 64, 128),   0.3),
        ((1024, 1024),    0.5),
        ((2048, 2048),    0.5),
    ]:
        run_case(dtype, shape, prob)

print("\n--- edge: numel not divisible by 16 ---")
run_case(torch.float16, (100,), 0.5)

print("\n" + "=" * 64)
print(f"Total: {PASS} passed, {FAIL} failed")
print("=" * 64)
sys.exit(0 if FAIL == 0 else 1)

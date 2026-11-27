#!/usr/bin/env python3
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distributed Newton-Schulz benchmark for PyTorch and TE SolverMP backends."""

import argparse
import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import IS_HIP_EXTENSION

import transformer_engine
from transformer_engine.pytorch import CusolverMpCtx, newton_schulz
from transformer_engine.pytorch.newton_schulz import get_coefficients


DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("solvermp", "torch", "both"), default="both")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    parser.add_argument("--num-iterations", type=int, default=5)
    parser.add_argument("--coefficient-type", default="quintic")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input", choices=("random", "controlled"), default="random")
    parser.add_argument("--normalize", choices=("frobenius", "none"), default="frobenius")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rows <= 0 or args.cols <= 0:
        parser.error("--rows and --cols must be positive")
    if args.num_iterations <= 0 or args.iters <= 0 or args.warmup < 0:
        parser.error("--num-iterations/--iters must be positive and --warmup non-negative")
    return args


def init_distributed() -> tuple[dist.ProcessGroup, object | None, int, int, int, str]:
    mpi_group = None
    if "OMPI_COMM_WORLD_SIZE" in os.environ:
        rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
        world_size = int(os.environ["OMPI_COMM_WORLD_SIZE"])
        local_rank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
        launcher = "mpirun"
        init_method = (
            f"tcp://{os.getenv('MASTER_ADDR', socket.gethostbyname(socket.gethostname()))}:"
            f"{os.getenv('MASTER_PORT', '29572')}"
        )
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            init_method=init_method,
        )
        if IS_HIP_EXTENSION:
            if not dist.is_mpi_available():
                raise RuntimeError("hipSolverMP requires PyTorch built with MPI support")
            mpi_group = dist.new_group(backend="mpi")
    else:
        rank = int(os.getenv("RANK", "0"))
        world_size = int(os.getenv("WORLD_SIZE", "1"))
        local_rank = int(os.getenv("LOCAL_RANK", "0"))
        launcher = "torchrun"
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return dist.group.WORLD, mpi_group, rank, world_size, local_rank, launcher


def make_input(args: argparse.Namespace, rank: int, group: dist.ProcessGroup) -> torch.Tensor:
    local_cols = args.cols // dist.get_world_size(group)
    if args.input == "controlled":
        if rank == 0:
            torch.manual_seed(args.seed)
            k = min(args.rows, args.cols)
            u, _ = torch.linalg.qr(
                torch.randn(args.rows, k, device="cuda", dtype=torch.float32), mode="reduced"
            )
            v, _ = torch.linalg.qr(
                torch.randn(args.cols, k, device="cuda", dtype=torch.float32), mode="reduced"
            )
            singular_values = torch.rand(k, device="cuda") * 0.8 + 0.1
            full = (u @ torch.diag(singular_values) @ v.mT).to(DTYPES[args.dtype])
        else:
            full = torch.empty(
                args.rows, args.cols, dtype=DTYPES[args.dtype], device="cuda"
            )
        dist.broadcast(full, src=0, group=group)
        start = rank * local_cols
        return full[:, start : start + local_cols].contiguous()

    generator = torch.Generator(device="cuda")
    generator.manual_seed(args.seed + rank)
    x = torch.randn(
        (args.rows, local_cols),
        dtype=DTYPES[args.dtype],
        device="cuda",
        generator=generator,
    )
    if args.normalize == "frobenius":
        squared_norm = x.float().square().sum()
        dist.all_reduce(squared_norm, op=dist.ReduceOp.SUM, group=group)
        x.div_(squared_norm.sqrt().to(x.dtype).clamp_min(torch.finfo(x.dtype).tiny))
    return x.contiguous()


def torch_ns(
    x: torch.Tensor,
    coefficients: list[tuple[float, float, float]],
    group: dist.ProcessGroup,
) -> torch.Tensor:
    for a, b, c in coefficients:
        xxt = x @ x.mT
        dist.all_reduce(xxt, op=dist.ReduceOp.SUM, group=group)
        xxt2 = xxt @ xxt
        x = a * x + b * (xxt @ x) + c * (xxt2 @ x)
    return x


def gather_columns(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    shards = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
    dist.all_gather(shards, x, group=group)
    return torch.cat(shards, dim=1)


def orthogonality_error(x: torch.Tensor) -> float:
    gram = x @ x.mT if x.size(0) <= x.size(1) else x.mT @ x
    identity = torch.eye(gram.size(0), dtype=gram.dtype, device=gram.device)
    return ((gram - identity).float().norm() / identity.float().norm()).item()


def check_outputs(
    source: torch.Tensor,
    solver_ctx: CusolverMpCtx,
    coefficients: list[tuple[float, float, float]],
    group: dist.ProcessGroup,
    rank: int,
) -> dict[str, float]:
    solver_out = source.clone()
    newton_schulz(solver_out, solver_ctx, len(coefficients), coefficients)
    torch_out = torch_ns(source.clone(), coefficients, group)
    solver_full = gather_columns(solver_out, group).float()
    torch_full = gather_columns(torch_out, group).float()
    metrics = {}
    if rank == 0:
        diff = solver_full - torch_full
        metrics = {
            "max_abs_error": diff.abs().max().item(),
            "relative_l2_error": (diff.norm() / torch_full.norm().clamp_min(1e-30)).item(),
            "solvermp_orthogonality_error": orthogonality_error(solver_full),
            "torch_orthogonality_error": orthogonality_error(torch_full),
        }
        if not torch.isfinite(solver_full).all():
            raise AssertionError("SolverMP output contains NaN or Inf")
    return metrics


def summarize(times: torch.Tensor) -> dict[str, float]:
    times = times.cpu().double()
    return {
        "mean_ms": times.mean().item(),
        "min_ms": times.min().item(),
        "median_ms": times.median().item(),
        "p95_ms": torch.quantile(times, 0.95).item(),
        "max_ms": times.max().item(),
    }


def benchmark_backend(
    backend: str,
    source: torch.Tensor,
    coefficients: list[tuple[float, float, float]],
    group: dist.ProcessGroup,
    solver_ctx: CusolverMpCtx | None,
    warmup: int,
    iters: int,
) -> tuple[dict[str, float], float, int]:
    state = [source.clone()]

    def run_once() -> None:
        if backend == "solvermp":
            assert solver_ctx is not None
            newton_schulz(state[0], solver_ctx, len(coefficients), coefficients)
        else:
            state[0] = torch_ns(state[0], coefficients, group)

    torch.cuda.reset_peak_memory_stats()
    first_start = torch.cuda.Event(enable_timing=True)
    first_end = torch.cuda.Event(enable_timing=True)
    dist.barrier(group)
    first_start.record()
    run_once()
    first_end.record()
    first_end.synchronize()
    first_call = torch.tensor(
        first_start.elapsed_time(first_end), dtype=torch.float64, device="cuda"
    )
    dist.all_reduce(first_call, op=dist.ReduceOp.MAX, group=group)
    first_call_ms = first_call.item()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(warmup + iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(warmup + iters)]
    torch.cuda.synchronize()
    dist.barrier(group)
    for i in range(warmup + iters):
        starts[i].record()
        run_once()
        ends[i].record()
    torch.cuda.synchronize()

    local_times = torch.tensor(
        [start.elapsed_time(end) for start, end in zip(starts[warmup:], ends[warmup:])],
        dtype=torch.float64,
        device="cuda",
    )
    dist.all_reduce(local_times, op=dist.ReduceOp.MAX, group=group)
    peak_memory = torch.cuda.max_memory_allocated()
    peak_memory_tensor = torch.tensor(peak_memory, dtype=torch.int64, device="cuda")
    dist.all_reduce(peak_memory_tensor, op=dist.ReduceOp.MAX, group=group)
    return summarize(local_times), first_call_ms, peak_memory_tensor.item()


def print_result(result: dict[str, object]) -> None:
    print(
        f"{result['backend']:8} {result['dtype']:4} "
        f"{result['rows']}x{result['cols']} ranks={result['world_size']} "
        f"mean={result['mean_ms']:.4f} ms p50={result['median_ms']:.4f} ms "
        f"p95={result['p95_ms']:.4f} ms max={result['max_ms']:.4f} ms",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    group, mpi_group, rank, world_size, local_rank, launcher = init_distributed()
    if args.cols % world_size != 0:
        raise ValueError(f"Matrix columns ({args.cols}) must be divisible by ranks ({world_size})")

    coefficients = get_coefficients(args.num_iterations, args.coefficient_type)
    source = make_input(args, rank, group)
    solver_ctx = None
    context_create_ms = None
    if args.backend in ("solvermp", "both"):
        dist.barrier(group)
        start = time.perf_counter()
        solver_ctx = CusolverMpCtx(group)
        torch.cuda.synchronize()
        context_create = torch.tensor(
            (time.perf_counter() - start) * 1000,
            dtype=torch.float64,
            device="cuda",
        )
        dist.all_reduce(context_create, op=dist.ReduceOp.MAX, group=group)
        context_create_ms = context_create.item()

    check_metrics = {}
    if args.check:
        assert solver_ctx is not None, "--check requires --backend solvermp or both"
        check_metrics = check_outputs(source, solver_ctx, coefficients, group, rank)
        dist.barrier(group)

    backends = ("torch", "solvermp") if args.backend == "both" else (args.backend,)
    results = []
    for backend in backends:
        stats, first_call_ms, peak_memory = benchmark_backend(
            backend,
            source,
            coefficients,
            group,
            solver_ctx,
            args.warmup,
            args.iters,
        )
        if rank == 0:
            result = {
                "benchmark": "newton_schulz",
                "backend": backend,
                "solver_backend": (
                    "hipsolvermp" if IS_HIP_EXTENSION else "cusolvermp"
                ) if backend == "solvermp" else "pytorch",
                "platform": "rocm" if IS_HIP_EXTENSION else "cuda",
                "world_size": world_size,
                "local_rank": local_rank,
                "dtype": args.dtype,
                "rows": args.rows,
                "cols": args.cols,
                "local_cols": args.cols // world_size,
                "num_iterations": args.num_iterations,
                "coefficient_type": args.coefficient_type,
                "normalize": args.normalize,
                "input": args.input,
                "warmup": args.warmup,
                "iters": args.iters,
                "context_create_ms": context_create_ms if backend == "solvermp" else None,
                "first_call_ms": first_call_ms,
                "peak_memory_bytes": peak_memory,
                "torch_version": torch.__version__,
                "te_version": transformer_engine.__version__,
                "device_name": torch.cuda.get_device_name(0),
                "hostname": socket.gethostname(),
                "launcher": launcher,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **stats,
                **check_metrics,
            }
            results.append(result)
            print_result(result)

    if rank == 0 and args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as output:
            for result in results:
                output.write(json.dumps(result, sort_keys=True) + "\n")

    if solver_ctx is not None:
        solver_ctx.destroy()
    del mpi_group
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

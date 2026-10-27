#!/usr/bin/env python
# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault('NVTE_BLOCKWISE_FP8_BLOCK_LEN', '128')

import torch
import transformer_engine.pytorch as te

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(_REPO_ROOT / 'tests' / 'pytorch'))

from references.blockwise_quantizer_reference import BlockwiseQuantizerReference, QuantizeResult
from transformer_engine.pytorch import Float8BlockQuantizer
from transformer_engine.pytorch.constants import TE_DType
from transformer_engine.pytorch.fp8 import blockwise_fp8_block_len


SUPPORTED_INPUT_DTYPES = {
    'fp32': torch.float32,
    # 'fp16': torch.float16,
    'bf16': torch.bfloat16,
}
SUPPORTED_OUTPUT_DTYPES = {
    'e4m3': torch.float8_e4m3fn,
    # 'e5m2': torch.float8_e5m2,
}
SUPPORTED_MODES = ('rowwise', 'transpose', 'compact')
TILE_SHAPE = (1, blockwise_fp8_block_len)


def _quantize_once(
    x: torch.Tensor,
    qx,
    quantizer: Float8BlockQuantizer,
    *,
    input_dtype_name: str,
    output_dtype_name: str,
    mode: str,
):
    try:
        return quantizer.update_quantized(x, qx)
    except RuntimeError as err:
        if 'Invalid type' not in str(err):
            raise
        raise RuntimeError(
            'Current TE binary does not support the requested kernel dtype combination: '
            f'input_dtype={input_dtype_name}, output_dtype={output_dtype_name}, mode={mode}. '
            'Please rebuild/reinstall Transformer Engine after enabling these instantiations.'
        ) from err


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Microbenchmark for the 1D blockwise quantize+transpose kernel'
    )
    parser.add_argument('--rows', type=int, default=4096, help='Input rows')
    parser.add_argument('--cols', type=int, default=4096, help='Input cols')
    parser.add_argument(
        '--input-dtype',
        type=str,
        default='all',
        choices=('all', *tuple(SUPPORTED_INPUT_DTYPES)),
        help='Input dtype, or all to run every supported dtype',
    )
    parser.add_argument(
        '--output-dtype',
        type=str,
        default='e4m3',
        choices=tuple(SUPPORTED_OUTPUT_DTYPES),
        help='Output FP8 dtype',
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='all',
        choices=('all', *SUPPORTED_MODES),
        help='Kernel output mode, or all to run every supported mode',
    )
    parser.add_argument('--warmup', type=int, default=20, help='Warmup iterations')
    parser.add_argument('--iters', type=int, default=100, help='Measured iterations')
    parser.add_argument(
        '--check',
        action='store_true',
        help='Run one reference correctness check before benchmarking',
    )
    return parser.parse_args()


def get_input_dtype(name: str) -> torch.dtype:
    return SUPPORTED_INPUT_DTYPES[name]


def get_output_dtype(name: str) -> torch.dtype:
    return SUPPORTED_OUTPUT_DTYPES[name]


def _mode_to_flags(mode: str) -> tuple[bool, bool]:
    if mode == 'rowwise':
        return False, False
    if mode == 'transpose':
        return True, False
    if mode == 'compact':
        return True, True
    raise ValueError(f'Unsupported mode: {mode}')


def _build_quantizer(output_dtype_name: str, mode: str) -> Float8BlockQuantizer:
    output_dtype = get_output_dtype(output_dtype_name)
    columnwise, all_gather_usage = _mode_to_flags(mode)
    return Float8BlockQuantizer(
        fp8_dtype=TE_DType[output_dtype],
        rowwise=True,
        columnwise=columnwise,
        amax_epsilon=0.0,
        force_pow_2_scales=True,
        block_scaling_dim=1,
        all_gather_usage=all_gather_usage,
    )


def _approx_written_bytes(qx, include_columnwise: bool) -> int:
    total = 0
    assert qx._rowwise_data is not None
    assert qx._rowwise_scale_inv is not None
    total += qx._rowwise_data.numel() * qx._rowwise_data.element_size()
    total += qx._rowwise_scale_inv.numel() * qx._rowwise_scale_inv.element_size()
    if include_columnwise:
        assert qx._columnwise_data is not None
        assert qx._columnwise_scale_inv is not None
        total += qx._columnwise_data.numel() * qx._columnwise_data.element_size()
        total += qx._columnwise_scale_inv.numel() * qx._columnwise_scale_inv.element_size()
    return total


def _scale_mask(shape: tuple[int, int], device: torch.device, *, columnwise: bool) -> torch.Tensor:
    ref_quantizer = BlockwiseQuantizerReference()
    rows, cols = shape
    if columnwise:
        mask = torch.ones((cols, math.ceil(rows / TILE_SHAPE[1])), device=device)
    else:
        mask = torch.ones((rows, math.ceil(cols / TILE_SHAPE[1])), device=device)
    mask = ref_quantizer.scale_munger.munge_scale_shapes_for_backend(
        QuantizeResult(mask, mask, None, None),
        TILE_SHAPE,
    ).scale
    return mask


def _reference_result(
    x: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    columnwise: bool,
    all_gather_usage: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    ref_quantizer = BlockwiseQuantizerReference()
    qref_munged = ref_quantizer.quantize(
        x,
        quant_dtype=output_dtype,
        return_transpose=columnwise,
        eps=0.0,
        pow_2_scales=True,
        quant_tile_shape=TILE_SHAPE,
        munge_scale_shapes=True,
    )

    if not all_gather_usage:
        return qref_munged.data, qref_munged.scale, qref_munged.data_t, qref_munged.scale_t

    qref_compact = ref_quantizer.quantize(
        x,
        quant_dtype=output_dtype,
        return_transpose=columnwise,
        eps=0.0,
        pow_2_scales=True,
        quant_tile_shape=TILE_SHAPE,
        munge_scale_shapes=False,
    )
    q_colwise = None
    scale_colwise = None
    if columnwise:
        assert qref_compact.data_t is not None
        assert qref_compact.scale_t is not None
        q_colwise = qref_compact.data_t.transpose(-1, -2).contiguous()
        scale_colwise = qref_compact.scale_t.transpose(-1, -2).contiguous()
    return qref_compact.data, qref_compact.scale, q_colwise, scale_colwise


def _run_reference_check(
    x: torch.Tensor,
    qx,
    *,
    output_dtype: torch.dtype,
    mode: str,
) -> None:
    columnwise, all_gather_usage = _mode_to_flags(mode)
    q_rowwise_ref, scale_rowwise_ref, q_colwise_ref, scale_colwise_ref = _reference_result(
        x,
        output_dtype=output_dtype,
        columnwise=columnwise,
        all_gather_usage=all_gather_usage,
    )

    assert qx._rowwise_data is not None
    assert qx._rowwise_scale_inv is not None
    torch.testing.assert_close(
        qx._rowwise_data.view(dtype=output_dtype).float(),
        q_rowwise_ref.float(),
        atol=0.0,
        rtol=0.0,
    )
    if all_gather_usage:
        torch.testing.assert_close(qx._rowwise_scale_inv, scale_rowwise_ref, atol=0.0, rtol=0.0)
    else:
        rowwise_scale = qx._rowwise_scale_inv * _scale_mask((x.shape[0], x.shape[1]), qx._rowwise_scale_inv.device, columnwise=False)
        torch.testing.assert_close(rowwise_scale, scale_rowwise_ref, atol=0.0, rtol=0.0)

    if not columnwise:
        assert qx._columnwise_data is None
        assert qx._columnwise_scale_inv is None
        return

    assert qx._columnwise_data is not None
    assert qx._columnwise_scale_inv is not None
    assert q_colwise_ref is not None
    assert scale_colwise_ref is not None
    torch.testing.assert_close(
        qx._columnwise_data.view(dtype=output_dtype).float(),
        q_colwise_ref.float(),
        atol=0.0,
        rtol=0.0,
    )
    if all_gather_usage:
        torch.testing.assert_close(qx._columnwise_scale_inv, scale_colwise_ref, atol=0.0, rtol=0.0)
    else:
        colwise_scale = qx._columnwise_scale_inv * _scale_mask((x.shape[0], x.shape[1]), qx._columnwise_scale_inv.device, columnwise=True)
        torch.testing.assert_close(colwise_scale, scale_colwise_ref, atol=0.0, rtol=0.0)


def _run_case(args: argparse.Namespace, input_dtype_name: str, mode: str) -> dict[str, object]:
    input_dtype = get_input_dtype(input_dtype_name)
    output_dtype = get_output_dtype(args.output_dtype)
    columnwise, _ = _mode_to_flags(mode)
    quantizer = _build_quantizer(args.output_dtype, mode)

    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    x = torch.randn((args.rows, args.cols), dtype=input_dtype, device='cuda')
    qx = quantizer.make_empty(x.shape, dtype=x.dtype, device=x.device, requires_grad=False)

    for _ in range(args.warmup):
        qx = _quantize_once(
            x,
            qx,
            quantizer,
            input_dtype_name=input_dtype_name,
            output_dtype_name=args.output_dtype,
            mode=mode,
        )
    torch.cuda.synchronize()

    if args.check:
        _run_reference_check(
            x,
            qx,
            output_dtype=output_dtype,
            mode=mode,
        )

    elapsed_ms = []
    for _ in range(args.iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        qx = _quantize_once(
            x,
            qx,
            quantizer,
            input_dtype_name=input_dtype_name,
            output_dtype_name=args.output_dtype,
            mode=mode,
        )
        end.record()
        end.synchronize()
        elapsed_ms.append(start.elapsed_time(end))

    elapsed = torch.tensor(elapsed_ms, dtype=torch.float64)
    input_bytes = x.numel() * x.element_size()
    total_bytes = input_bytes + _approx_written_bytes(qx, columnwise)
    bandwidth_gbps = total_bytes / (elapsed.mean().item() * 1.0e6)

    assert qx._rowwise_data is not None
    assert qx._rowwise_scale_inv is not None
    rowwise_data_shape = tuple(qx._rowwise_data.shape)
    rowwise_scale_shape = tuple(qx._rowwise_scale_inv.shape)
    columnwise_data_shape = None
    columnwise_scale_shape = None
    if columnwise:
        assert qx._columnwise_data is not None
        assert qx._columnwise_scale_inv is not None
        columnwise_data_shape = tuple(qx._columnwise_data.shape)
        columnwise_scale_shape = tuple(qx._columnwise_scale_inv.shape)

    return {
        'input_dtype': input_dtype_name,
        'mode': mode,
        'shape': tuple(x.shape),
        'output_dtype': args.output_dtype,
        'mean_ms': elapsed.mean().item(),
        'min_ms': elapsed.min().item(),
        'median_ms': elapsed.median().item(),
        'max_ms': elapsed.max().item(),
        'bandwidth_gbps': bandwidth_gbps,
        'rowwise_data_shape': rowwise_data_shape,
        'rowwise_scale_shape': rowwise_scale_shape,
        'columnwise_data_shape': columnwise_data_shape,
        'columnwise_scale_shape': columnwise_scale_shape,
    }


def _print_results_table(results: list[dict[str, object]], args: argparse.Namespace) -> None:
    print(
        '\n'
        f'te.quantize_transpose_vector_blockwise benchmark '
        f'(shape={args.rows}x{args.cols}, output_dtype={args.output_dtype}, '
        f'block_len={blockwise_fp8_block_len}, warmup={args.warmup}, iters={args.iters})'
    )
    print()
    headers = ('input', 'mode', 'mean ms', 'min ms', 'median ms', 'max ms', 'GB/s')
    rows = [
        (
            str(result['input_dtype']),
            str(result['mode']),
            f"{result['mean_ms']:.4f}",
            f"{result['min_ms']:.4f}",
            f"{result['median_ms']:.4f}",
            f"{result['max_ms']:.4f}",
            f"{result['bandwidth_gbps']:.2f}",
        )
        for result in results
    ]
    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]

    def fmt_row(values: tuple[str, ...]) -> str:
        return (
            f"| {values[0]:<{widths[0]}} "
            f"| {values[1]:<{widths[1]}} "
            f"| {values[2]:>{widths[2]}} "
            f"| {values[3]:>{widths[3]}} "
            f"| {values[4]:>{widths[4]}} "
            f"| {values[5]:>{widths[5]}} "
            f"| {values[6]:>{widths[6]}} |"
        )

    separator = (
        f"| {'-' * widths[0]} "
        f"| {'-' * widths[1]} "
        f"| {'-' * widths[2]} "
        f"| {'-' * widths[3]} "
        f"| {'-' * widths[4]} "
        f"| {'-' * widths[5]} "
        f"| {'-' * widths[6]} |"
    )
    print(fmt_row(headers))
    print(separator)
    for row in rows:
        print(fmt_row(row))
    print()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')

    recipe_available, reason = te.is_fp8_block_scaling_available(return_reason=True)
    if not recipe_available:
        raise RuntimeError(f'FP8 block scaling is unavailable: {reason}')

    input_dtype_names = (
        tuple(SUPPORTED_INPUT_DTYPES) if args.input_dtype == 'all' else (args.input_dtype,)
    )
    modes = SUPPORTED_MODES if args.mode == 'all' else (args.mode,)

    results = []
    for input_dtype_name in input_dtype_names:
        for mode in modes:
            results.append(_run_case(args, input_dtype_name, mode))
    _print_results_table(results, args)


if __name__ == '__main__':
    main()

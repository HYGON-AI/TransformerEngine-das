# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Regression tests for the flash-attn import in transformer_engine.pytorch.

Uses the flash-attn package actually installed in the environment.  Importing
``transformer_engine.pytorch`` must succeed regardless of whether the installed
flash-attn exposes the private symbols TE imports (``_flash_attn_forward``,
``_flash_attn_backward``, ``_flash_attn_varlen_forward``,
``_flash_attn_varlen_backward``).  When the symbols are missing, TE must treat
the FlashAttention v2 backend as unavailable instead of raising ``ImportError``
at import time; when they are present and the version is supported, FA2 must
still be enabled.

The import runs in a fresh subprocess so TE's module-level flash-attn state is
not polluted by other tests.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_FA2_SYMBOLS = (
    "flash_attn_func",
    "flash_attn_varlen_func",
    "flash_attn_cuda_bwd",
    "_flash_attn_fwd",
    "_flash_attn_bwd",
    "_flash_attn_varlen_fwd",
    "_flash_attn_varlen_bwd",
)

_FA_PRIVATE_SYMBOLS = (
    "_flash_attn_forward",
    "_flash_attn_backward",
    "_flash_attn_varlen_forward",
    "_flash_attn_varlen_backward",
)

_IMPORT_SCRIPT = textwrap.dedent(
    """\
    import json

    result = {
        "ok": False,
        "error": None,
        "is_installed": None,
        "te_symbols": None,
        "fa_version": None,
        "fa_interface_importable": False,
        "fa_private_symbols": None,
        "fa_cuda_ok": False,
        "version_supported": False,
    }

    try:
        import torch
        import transformer_engine.pytorch  # noqa: F401
        from packaging.version import Version as PkgVersion
        from transformer_engine.pytorch import get_device_compute_capability
        from transformer_engine.pytorch.attention.dot_product_attention import (
            backends,
            utils as dpa_utils,
        )

        result["ok"] = True
        result["is_installed"] = bool(dpa_utils.FlashAttentionUtils.is_installed)
        result["te_symbols"] = {
            name: getattr(backends, name) is not None for name in __TE_SYMBOLS__
        }

        from importlib.metadata import PackageNotFoundError, version as pkg_version

        try:
            fa_version_str = pkg_version("flash-attn")
        except PackageNotFoundError:
            fa_version_str = None
        result["fa_version"] = fa_version_str

        if fa_version_str is not None:
            fa_utils = dpa_utils.FlashAttentionUtils
            version = PkgVersion(fa_version_str)
            if torch.cuda.is_available() and get_device_compute_capability() >= (10, 0):
                result["version_supported"] = bool(
                    fa_utils.is_version_supported(version, fa_utils.version_required_blackwell)
                )
            else:
                result["version_supported"] = bool(
                    fa_utils.is_version_supported(version, fa_utils.version_required)
                )

            try:
                import flash_attn.flash_attn_interface as fai

                result["fa_interface_importable"] = True
                result["fa_private_symbols"] = {
                    name: hasattr(fai, name) for name in __FA_PRIVATE_SYMBOLS__
                }
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"flash_attn_interface: {type(exc).__name__}: {exc}"

            try:
                from flash_attn_2_cuda import varlen_bwd  # noqa: F401

                result["fa_cuda_ok"] = True
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"flash_attn_2_cuda: {type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - report any import-time failure
        result["error"] = f"{type(exc).__name__}: {exc}"

    print("TE_IMPORT_RESULT=" + json.dumps(result))
    """
).replace("__TE_SYMBOLS__", repr(list(_FA2_SYMBOLS))).replace(
    "__FA_PRIVATE_SYMBOLS__", repr(list(_FA_PRIVATE_SYMBOLS))
)


def _te_package_root() -> Path:
    """Directory that should be on PYTHONPATH for the subprocess to import the same TE."""
    spec = importlib.util.find_spec("transformer_engine")
    assert spec is not None and spec.origin is not None, "transformer_engine is not importable"
    return Path(spec.origin).resolve().parent.parent


def _run_te_import(tmp_path: Path) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(_te_package_root()), env.get("PYTHONPATH", "")) if p
    )
    env["NVTE_FLASH_ATTN"] = "1"

    proc = subprocess.run(
        [sys.executable, "-c", _IMPORT_SCRIPT],
        cwd=tmp_path,  # avoid picking up an unrelated flash_attn/ source tree from the CWD
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )

    marker = "TE_IMPORT_RESULT="
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker) :])

    pytest.fail(
        "TE import subprocess did not report a result.\n"
        f"returncode={proc.returncode}\n"
        f"stdout:\n{proc.stdout}\n"
        f"stderr:\n{proc.stderr}"
    )


def test_import_with_installed_flash_attn(tmp_path: Path) -> None:
    """TE import must work with the installed flash-attn and report FA2 availability truthfully."""
    result = _run_te_import(tmp_path)

    assert result["error"] is None, f"importing transformer_engine.pytorch failed: {result['error']}"
    assert result["ok"] is True

    fa_ready = (
        result["fa_version"] is not None
        and result["fa_interface_importable"]
        and bool(result["fa_private_symbols"])
        and all(result["fa_private_symbols"].values())
        and result["fa_cuda_ok"]
        and result["version_supported"]
    )

    assert result["is_installed"] is fa_ready, (
        f"FlashAttentionUtils.is_installed={result['is_installed']} but expected {fa_ready} "
        f"(flash-attn {result['fa_version']}, private symbols={result['fa_private_symbols']}, "
        f"version_supported={result['version_supported']}, "
        f"interface_importable={result['fa_interface_importable']}, "
        f"cuda_ok={result['fa_cuda_ok']})"
    )

    if fa_ready:
        assert all(result["te_symbols"].values()), result["te_symbols"]
    else:
        assert all(value is False for value in result["te_symbols"].values()), result["te_symbols"]

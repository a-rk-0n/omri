#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
OMRI-KV Levels KV-0..KV-3 Live `past_key_values` Tomography & Repair Scanner (`tools/omri_kv_cache_scanner.py`, v1.0.6).

Delegates directly to the modular `omri` package (`omri.kv_scanner` / `omri.instruments.kv_mri`).
Note: Byte-frozen `v1.0.5` paper reproduction snapshot is preserved in `tools/repro_v1_0_5/omri_kv_cache_scanner.py`
(`SHA-256: a1dc66c90919f6d79be90c6b0a226c122c56f2e15866e7ef41d4125740695736`, CERN Zenodo `10.5281/zenodo.25321394`).
"""

from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

try:
    import omri  # noqa: F401
except ModuleNotFoundError:
    _ROOT = pathlib.Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

from omri.cli import main_kv  # noqa: E402
from omri.kv_scanner import (  # noqa: E402
    CacheInspection,
    LayerKVEntry,
    LayerwiseKVEvictionContext,
    LiveCacheSnapshot,
    VerifiedSnapshot,
    analyze_kv_layer_geometry,
    analyze_layer_sinks_and_zombies,
    build_additive_eviction_mask,
    build_long_context_kv_surgery_probes,
    compute_kivi_exact_byte_budget,
    compute_snapkv_eviction_indices,
    inspect_past_key_values,
    quantize_dequantize_kivi_streaming,
    quantize_dequantize_kv,
    scan_hf_kv_cache_mri,
    svd_truncate_kv,
)

__all__ = [
    "CacheInspection",
    "LayerKVEntry",
    "LayerwiseKVEvictionContext",
    "LiveCacheSnapshot",
    "VerifiedSnapshot",
    "analyze_kv_layer_geometry",
    "analyze_layer_sinks_and_zombies",
    "build_additive_eviction_mask",
    "build_long_context_kv_surgery_probes",
    "compute_kivi_exact_byte_budget",
    "compute_snapkv_eviction_indices",
    "inspect_past_key_values",
    "main",
    "quantize_dequantize_kivi_streaming",
    "quantize_dequantize_kv",
    "scan_hf_kv_cache_mri",
    "svd_truncate_kv",
]


def main() -> None:
    sys.exit(main_kv())


if __name__ == "__main__":
    main()

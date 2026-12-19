# SPDX-License-Identifier: Apache-2.0
"""Backward-compatible `omri.kv_scanner` submodule delegating cleanly to modular OMRI v1.1.2 (zero `sys.path` hacks)."""

from __future__ import annotations

from .cli import main_kv as main
from .core.cache_adapter import CacheInspection, LayerKVEntry, inspect_past_key_values
from .core.probes import build_long_context_kv_surgery_probes
from .core.snapshot import LiveCacheSnapshot, VerifiedSnapshot
from .instruments.kv_mri import (
    LayerwiseKVEvictionContext,
    analyze_kv_layer_geometry,
    analyze_layer_sinks_and_zombies,
    build_additive_eviction_mask,
    scan_hf_kv_cache_mri,
    svd_truncate_kv,
)
from .recipes.kivi_snapkv import (
    compute_kivi_exact_byte_budget,
    compute_snapkv_eviction_indices,
    quantize_dequantize_kivi_streaming,
    quantize_dequantize_kv,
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

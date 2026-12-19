# SPDX-License-Identifier: Apache-2.0
"""Backward-compatible `omri.scanner` submodule delegating cleanly to modular OMRI v1.1.2."""

from __future__ import annotations

from .cli import main_layer as main
from .core.numerics import compute_three_spectral_ranks, set_deterministic_environment
from .core.probes import build_long_context_carrier, build_standardized_320_probe_bank
from .core.session import locate_sequence_and_channel_submodules, resolve_hf_backbone_anatomy
from .core.stats import benjamini_hochberg_fdr, paired_bootstrap_ci, sign_flip_pvalue
from .instruments.layer_mri import (
    apply_exact_final_lens,
    fit_and_eval_affine_tuned_lens,
    measure_causal_memory_kernel_hf,
    measure_multikey_passkey_curve,
    scan_huggingface_model,
    scan_rwkv7_pth_model,
)

__all__ = [
    "apply_exact_final_lens",
    "benjamini_hochberg_fdr",
    "build_long_context_carrier",
    "build_standardized_320_probe_bank",
    "compute_three_spectral_ranks",
    "fit_and_eval_affine_tuned_lens",
    "locate_sequence_and_channel_submodules",
    "main",
    "measure_causal_memory_kernel_hf",
    "measure_multikey_passkey_curve",
    "paired_bootstrap_ci",
    "resolve_hf_backbone_anatomy",
    "scan_huggingface_model",
    "scan_rwkv7_pth_model",
    "set_deterministic_environment",
    "sign_flip_pvalue",
]

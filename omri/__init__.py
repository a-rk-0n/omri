"""OMRI (Open LLM MRI) — Five-Level Byte & Causal Neural MRI Scanner."""

__version__ = "1.0.5"

from .scanner import (
    build_standardized_320_probe_bank,
    compute_three_spectral_ranks,
    fit_and_eval_affine_tuned_lens,
    measure_causal_memory_kernel_hf,
    measure_multikey_passkey_curve,
    resolve_hf_backbone_anatomy,
    scan_huggingface_model,
    scan_rwkv7_pth_model,
)

__all__ = [
    "__version__",
    "build_standardized_320_probe_bank",
    "compute_three_spectral_ranks",
    "fit_and_eval_affine_tuned_lens",
    "measure_causal_memory_kernel_hf",
    "measure_multikey_passkey_curve",
    "resolve_hf_backbone_anatomy",
    "scan_huggingface_model",
    "scan_rwkv7_pth_model",
]

from . import kv_scanner, unified_scanner  # noqa: E402,F401

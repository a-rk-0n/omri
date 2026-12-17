#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
OMRI Levels 1-5 Universal Layer & Recurrent State MRI Scanner (`tools/universal_layer_mri.py`, v1.0.6).

Delegates directly to the modular `omri` package (`omri.scanner` / `omri.instruments.layer_mri`).
Note: Byte-frozen `v1.0.5` paper reproduction snapshot is preserved in `tools/repro_v1_0_5/universal_layer_mri.py`
(`SHA-256: 65735ca95d5be4e20a78cc6fafd206ce9446144f5f2d0bd9f9f0cd52c71a4daa`, CERN Zenodo `10.5281/zenodo.25321036`).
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

from omri.cli import main_layer  # noqa: E402
from omri.scanner import (  # noqa: E402
    apply_exact_final_lens,
    benjamini_hochberg_fdr,
    build_long_context_carrier,
    build_standardized_320_probe_bank,
    compute_three_spectral_ranks,
    fit_and_eval_affine_tuned_lens,
    locate_sequence_and_channel_submodules,
    measure_causal_memory_kernel_hf,
    measure_multikey_passkey_curve,
    paired_bootstrap_ci,
    resolve_hf_backbone_anatomy,
    scan_huggingface_model,
    scan_rwkv7_pth_model,
    set_deterministic_environment,
    sign_flip_pvalue,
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


def main() -> None:
    sys.exit(main_layer())


if __name__ == "__main__":
    main()

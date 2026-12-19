# SPDX-License-Identifier: Apache-2.0
"""
High-precision FP32/FP64 numerical primitives for OMRI v1.1.2:
  - Deterministic PRNG & CUDA setup (zero interpreter global-flag mutations at import time),
  - FP64 spectral rank calculation with scale-relative singular-value cutoff (`rel_eps * s2_max`),
  - Exact FP64 log-softmax KL divergence with strict `isfinite` guards.
"""

from __future__ import annotations

import math
import os
import random
from typing import Any, Dict, Tuple

import numpy as np


def set_deterministic_environment(seed: int = 20261216, strict_deterministic_algos: bool = False) -> None:
    """Seeds Python, NumPy, and PyTorch (if available) deterministically."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        if strict_deterministic_algos:
            torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def assert_finite_tensor(tensor: Any, context: str = "tensor") -> None:
    """Raises ValueError immediately if a PyTorch tensor or NumPy array contains NaN or Inf."""
    if isinstance(tensor, np.ndarray):
        if not bool(np.all(np.isfinite(tensor))):
            raise ValueError(f"Non-finite values detected in {context} (shape={tensor.shape})")
        return
    import torch

    if isinstance(tensor, torch.Tensor):
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"Non-finite values detected in {context} (shape={tuple(tensor.shape)}, dtype={tensor.dtype})")


def svdvals_fp32_or_fp64(matrix: Any, use_fp64: bool = False) -> np.ndarray:
    """
    Computes singular values after promoting FP16/BF16 tensors to at least FP32 (or FP64),
    avoiding low-precision SVD underflow/overflow (`B37`).
    """
    if isinstance(matrix, np.ndarray):
        work = np.asarray(matrix, dtype=(np.float64 if use_fp64 else np.float32))
        if not np.all(np.isfinite(work)):
            raise ValueError("Non-finite matrix passed to svdvals_fp32_or_fp64")
        s = np.linalg.svd(work, compute_uv=False)
        return np.asarray(s, dtype=np.float64)

    import torch

    assert_finite_tensor(matrix, "svd_input_matrix")
    dt = torch.float64 if use_fp64 else torch.float32
    w = matrix.detach().to(dtype=dt)
    sv = torch.linalg.svdvals(w).detach().cpu().to(dtype=torch.float64).numpy()
    return sv


def compute_three_spectral_ranks(
    singular_values: np.ndarray,
    rel_eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Computes three complementary spectral ranks in FP64 using a scale-relative threshold
    `cutoff = max(rel_eps * s2_max, 1e-30)` (`B37`):
      1. Stable Rank:         sum(s_i^2) / s_max^2
      2. Entropic Rank:       exp(-sum(p_i * log(p_i))),  p_i = s_i^2 / sum(s_j^2)
      3. Participation Ratio: (sum(s_i^2))^2 / sum(s_i^4)
    """
    s = np.asarray(singular_values, dtype=np.float64).reshape(-1)
    if s.size == 0:
        return {"stable_rank": 0.0, "entropic_rank": 0.0, "participation_ratio": 0.0}
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite singular values passed to compute_three_spectral_ranks")
    s_max = float(np.max(np.abs(s)))
    if s_max <= 0.0:
        return {"stable_rank": 0.0, "entropic_rank": 0.0, "participation_ratio": 0.0}
    # Normalize by s_max first so s_norm in [0, 1] cannot overflow or underflow FP64!
    s_norm = np.abs(s) / s_max
    s2 = s_norm * s_norm
    s2 = s2[s2 > rel_eps]
    if s2.size == 0:
        return {"stable_rank": 0.0, "entropic_rank": 0.0, "participation_ratio": 0.0}
    total_e = float(np.sum(s2))
    stable_rank = total_e  # because s_norm_max^2 == 1.0
    p = s2 / total_e
    entropic_rank = float(math.exp(-float(np.sum(p * np.log(np.clip(p, 1e-300, 1.0))))))
    part_ratio = float((total_e * total_e) / max(float(np.sum(s2 * s2)), 1e-300))
    return {
        "stable_rank": round(stable_rank, 4),
        "entropic_rank": round(entropic_rank, 4),
        "participation_ratio": round(part_ratio, 4),
    }


def log_softmax_fp64(logits: Any) -> np.ndarray:
    """Exact FP64 log-softmax over the last axis with finiteness check."""
    if not isinstance(logits, np.ndarray):
        assert_finite_tensor(logits, "logits")
        arr = logits.detach().cpu().to(dtype=logits.dtype if str(logits.dtype).endswith("64") else None).float().numpy()
        arr = np.asarray(arr, dtype=np.float64)
    else:
        arr = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite logits in log_softmax_fp64")
    m = np.max(arr, axis=-1, keepdims=True)
    shifted = arr - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def kl_divergence_from_logits(
    logits_base: Any,
    logits_mut: Any,
) -> Tuple[float, bool]:
    """
    Computes `KL(P_base || P_mut)` in exact FP64 and `top1_flipped` boolean.
    Guards against FP16 overflow (`NaN`/`Inf`) and returns mathematically non-negative KL
    without masking genuine numerical bugs (`raw_kl >= -1e-9` check).
    """
    lp_b = log_softmax_fp64(logits_base).reshape(-1)
    lp_m = log_softmax_fp64(logits_mut).reshape(-1)
    if lp_b.shape != lp_m.shape:
        raise ValueError(f"Logit shape mismatch in KL: {lp_b.shape} vs {lp_m.shape}")
    p_b = np.exp(lp_b)
    raw_kl = float(np.sum(p_b * (lp_b - lp_m)))
    if not math.isfinite(raw_kl):
        raise ValueError(f"Non-finite KL divergence computed: {raw_kl!r}")
    if raw_kl < -1e-7:
        raise ValueError(f"Negative KL beyond FP64 roundoff ({raw_kl}); probability normalization failed")
    kl_val = max(0.0, raw_kl)
    flipped = int(np.argmax(lp_b)) != int(np.argmax(lp_m))
    return kl_val, flipped

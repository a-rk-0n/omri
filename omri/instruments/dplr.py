# SPDX-License-Identifier: Apache-2.0
"""
Determinant-Exact `RWKV-7` Diagonal-Plus-Low-Rank (DPLR) Operator Audit (`B34, B35`).

For the `RWKV-7` per-head state transition matrix:
    `A_t = diag(w_t) - k_hat_t (a_t * k_hat_t)^T`   with `w_{t,i} in (0, 1]`, `||k_hat_t||_2 = 1`:

  1. Exact Matrix Determinant Lemma Secular Criterion:
       `det(A_t) = (prod_i w_{t,i}) * (1 - S_t)`,   `S_t = sum_{i=1}^N (a_{t,i} * k_hat_{t,i}^2) / w_{t,i}`.
     Because `w_{t,i} > 0`, `S_t > 1  <=>  det(A_t) < 0` (exact real eigenvalue sign flip across 0!).
  2. Rayleigh Directional Reversal Criterion:
       `R_t = k_hat_t^T A_t k_hat_t = sum_i (w_{t,i} - a_{t,i}) k_hat_{t,i}^2 < 0`
     (note: on non-normal DPLR operators `S_t > 1` and `R_t < 0` are distinct, non-nested criteria:
      `S_t > 1 <=> det(A_t) < 0` certifies an exact real negative eigenvalue, whereas `R_t < 0`
      measures quadratic sign reversal strictly along the write direction `k_hat_t`).
  3. Direct `64x64` eigenspectrum verification (`eigvals`) + Henrici departure from normality.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def analyze_dplr_transition_batch(
    w_decay: Any,
    k_hat: Any,
    a_iclr: Any,
    max_eig_check_samples: int = 64,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """
    Analyzes `w_decay`, `k_hat`, `a_iclr` of shape `[..., H, N]` (`N = 64` head dim) in exact FP64.
    Verifies `S_t > 1 <=> det(A_t) < 0` against full `N x N` eigenvalues on `max_eig_check_samples` matrices.
    """
    try:
        import torch as _torch
    except ImportError:
        _torch = None  # type: ignore[assignment]

    if _torch is not None and isinstance(w_decay, _torch.Tensor):
        w = w_decay.detach().cpu().to(dtype=_torch.float64).numpy()
        kh = k_hat.detach().cpu().to(dtype=_torch.float64).numpy()
        a = a_iclr.detach().cpu().to(dtype=_torch.float64).numpy()
    else:
        w = np.asarray(w_decay, dtype=np.float64)
        kh = np.asarray(k_hat, dtype=np.float64)
        a = np.asarray(a_iclr, dtype=np.float64)

    N = int(w.shape[-1])
    w_flat = w.reshape(-1, N)
    kh_flat = kh.reshape(-1, N)
    a_flat = a.reshape(-1, N)
    M = int(w_flat.shape[0])
    if M == 0:
        return {
            "n_matrices": 0,
            "secular_det_sign_flip_pct": 0.0,
            "rayleigh_negative_directional_pct": 0.0,
            "secular_trace_mean": 0.0,
            "secular_trace_max": 0.0,
            "henrici_nonnormality_ratio": 0.0,
            "secular_vs_eigvals_agreement_pct": 100.0,
        }

    # Normalize k_hat defensively in case caller passed un-normalized vectors
    kh_norm = np.linalg.norm(kh_flat, axis=-1, keepdims=True)
    kh_u = kh_flat / np.maximum(kh_norm, eps)
    w_safe = np.maximum(w_flat, eps)
    kh2 = kh_u * kh_u

    # 1. Exact secular score S_t = sum_i (a_i * kh_i^2 / w_i)
    secular_S = np.sum((a_flat * kh2) / w_safe, axis=-1)
    secular_flip = secular_S > 1.0

    # 2. Rayleigh directional score R_t = kh^T A_t kh = sum(w_i kh_i^2) - (sum(kh_i^2)) * (sum(a_i kh_i^2))
    # For unit kh_u (sum kh_i^2 == 1): R_t = sum((w_i - a_i) * kh_i^2)
    rayleigh_R = np.sum((w_safe - a_flat) * kh2, axis=-1)
    rayleigh_neg = rayleigh_R < 0.0

    # 3. Sampled exact N x N eigenspectrum + Henrici departure from normality
    n_chk = min(M, max(1, int(max_eig_check_samples)))
    step = max(1, M // n_chk)
    sel_idx = np.arange(0, M, step)[:n_chk]

    hen_vals = []
    agree_cnt = 0
    min_real_eig = 1.0
    max_spectral_radius = 0.0

    for idx in sel_idx:
        wi = w_safe[idx]
        ki = kh_u[idx]
        ai = a_flat[idx]
        # A = diag(w) - k (a * k)^T
        A = np.diag(wi) - np.outer(ki, ai * ki)
        eigs = np.linalg.eigvals(A)
        frob2 = float(np.sum(A * A))
        eig2 = float(np.sum(np.abs(eigs) ** 2))
        hen = float(np.sqrt(max(0.0, frob2 - eig2)) / max(np.sqrt(frob2), eps))
        hen_vals.append(hen)

        sign_det, _ = np.linalg.slogdet(A)
        det_sign_eig = float(sign_det) < 0.0
        # Away from exact boundary |S_t - 1| <= 1e-8, secular_S > 1 must match det(A) < 0 identically
        if abs(float(secular_S[idx]) - 1.0) <= 1e-8 or (bool(secular_flip[idx]) == det_sign_eig):
            agree_cnt += 1
        min_real_eig = min(min_real_eig, float(np.min(np.real(eigs))))
        max_spectral_radius = max(max_spectral_radius, float(np.max(np.abs(eigs))))

    return {
        "n_matrices": M,
        "secular_det_sign_flip_pct": round(100.0 * float(np.mean(secular_flip)), 4),
        "rayleigh_negative_directional_pct": round(100.0 * float(np.mean(rayleigh_neg)), 4),
        "secular_trace_mean": round(float(np.mean(secular_S)), 5),
        "secular_trace_max": round(float(np.max(secular_S)), 5),
        "min_real_eigenvalue_sampled": round(min_real_eig, 5),
        "max_spectral_radius_sampled": round(max_spectral_radius, 5),
        "henrici_nonnormality_ratio": round(float(np.mean(hen_vals)), 5),
        "secular_vs_eigvals_agreement_pct": round(100.0 * float(agree_cnt) / float(len(sel_idx)), 2),
    }

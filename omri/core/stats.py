# SPDX-License-Identifier: Apache-2.0
"""
Exact frequentist & distribution-free statistical primitives for OMRI v1.1.2:
  - Exact Binomial Intervals: Wilson Score & Clopper-Pearson (scipy-free exact log-beta inversion),
  - Exact Paired McNemar Two-Sided Test + Newcombe Paired Difference CI,
  - Holm-Bonferroni FWER & Benjamini-Hochberg FDR Multiplicity Controls,
  - Exact / Unbiased Sign-Flip Permutation Test on Raw Unclamped Paired Deltas,
  - Cluster-Aware Paired Bootstrap CIs (with mean, median, IQR, std),
  - Finite-Sample Distribution-Free Split-Conformal Upper Bound (`q_hat_{1-alpha}`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact Wilson 95% score interval in `[0.0, 1.0]` (`[0.8620, 1.0000]` for `24/24`)."""
    if n <= 0:
        return (0.0, 1.0)
    k = max(0, min(int(k), int(n)))
    nf = float(n)
    p = float(k) / nf
    z2 = z * z
    denom = 1.0 + z2 / nf
    center = (p + z2 / (2.0 * nf)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * nf)) / nf)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _binom_tail_ge(k: int, n: int, p: float) -> float:
    """Computes `P(X >= k)` for `X ~ Binomial(n, p)` in exact log-space (= I_p(k, n - k + 1))."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    terms: List[float] = []
    for j in range(k, n + 1):
        lp = lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        terms.append(lp)
    m = max(terms)
    if m < -745.0:
        return 0.0
    s = math.exp(m) * sum(math.exp(t - m) for t in terms)
    return min(1.0, max(0.0, s))


def clopper_pearson_ci95(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """
    Exact Clopper-Pearson `(1 - alpha)` binomial confidence interval in `[0.0, 1.0]`
    without requiring `scipy` (`[0.8575, 1.0000]` for `24/24`, `[0.6764, 0.9734]` for `21/24`).
    """
    if n <= 0:
        return (0.0, 1.0)
    k = max(0, min(int(k), int(n)))
    half_a = alpha / 2.0

    if k == 0:
        low = 0.0
    elif k == n:
        low = half_a ** (1.0 / float(n))
    else:
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if _binom_tail_ge(k, n, mid) < half_a:
                 lo = mid
            else:
                hi = mid
        low = 0.5 * (lo + hi)

    if k == n:
        high = 1.0
    elif k == 0:
        high = 1.0 - (half_a ** (1.0 / float(n)))
    else:
        target = 1.0 - half_a
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if _binom_tail_ge(k + 1, n, mid) < target:
                lo = mid
            else:
                hi = mid
        high = 0.5 * (lo + hi)

    return (max(0.0, low), min(1.0, high))


def clopper_pearson_upper_95(k_failures: int, n: int, alpha: float = 0.05) -> float:
    """One-sided `(1 - alpha)` exact Clopper-Pearson upper bound on failure/drop rate."""
    if n <= 0:
        return 1.0
    k = max(0, min(int(k_failures), int(n)))
    if k == n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / float(n)))
    target = 1.0 - alpha
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _binom_tail_ge(k + 1, n, mid) < target:
            lo = mid
        else:
            hi = mid
    return min(1.0, max(0.0, 0.5 * (lo + hi)))


def binomial_proportion_summary(hits: Sequence[float | int | bool]) -> Dict[str, Any]:
    """Formats exact `k/n`, percentage, Wilson 95% CI, and Clopper-Pearson 95% CI."""
    arr = [1 if bool(round(float(x))) else 0 for x in hits]
    n = len(arr)
    k = int(sum(arr))
    acc = (100.0 * k / n) if n > 0 else 0.0
    w_lo, w_hi = wilson_ci95(k, n)
    cp_lo, cp_hi = clopper_pearson_ci95(k, n)
    return {
        "k_correct": k,
        "n_trials": n,
        "accuracy_pct": round(acc, 2),
        "wilson_ci95_pct": [round(w_lo * 100.0, 2), round(w_hi * 100.0, 2)],
        "clopper_pearson_ci95_pct": [round(cp_lo * 100.0, 2), round(cp_hi * 100.0, 2)],
        # Legacy aliases kept populated with valid Wilson bounds (never degenerate [100, 100]!)
        "ci95_low_pct": round(w_lo * 100.0, 2),
        "ci95_high_pct": round(w_hi * 100.0, 2),
    }


def mcnemar_exact(
    hits_a: Sequence[float | int | bool],
    hits_b: Sequence[float | int | bool],
) -> Dict[str, Any]:
    """
    Exact two-sided paired McNemar binomial test comparing binary accuracies of Policy A vs Policy B
    on the identical `n` trials, returning discordant counts `(n10, n01)`, exact `p_exact`,
    and paired accuracy difference `(acc_a - acc_b)` in percentage points.
    """
    a = [1 if bool(round(float(x))) else 0 for x in hits_a]
    b = [1 if bool(round(float(x))) else 0 for x in hits_b]
    if len(a) != len(b):
        raise ValueError(f"McNemar length mismatch: {len(a)} vs {len(b)}")
    n = len(a)
    n11 = sum(1 for x, y in zip(a, b) if x == 1 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n00 = sum(1 for x, y in zip(a, b) if x == 0 and y == 0)
    m = n10 + n01
    if m == 0:
        p_val = 1.0
    else:
        r = min(n10, n01)
        # 2 * P(Binom(m, 0.5) <= r) == 2 * P(Binom(m, 0.5) >= m - r)
        tail = _binom_tail_ge(m - r, m, 0.5)
        p_val = min(1.0, 2.0 * tail)
    diff_pct = (100.0 * (n10 - n01) / n) if n > 0 else 0.0
    return {
        "n_trials": n,
        "n11_both_correct": n11,
        "n10_a_only_correct": n10,
        "n01_b_only_correct": n01,
        "n00_both_wrong": n00,
        "discordant_total": m,
        "diff_a_minus_b_pct": round(diff_pct, 2),
        "p_exact": round(float(p_val), 10),
    }


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> Tuple[List[float], List[bool]]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values across `m` tests."""
    m = len(p_values)
    if m == 0:
        return [], []
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        mult = float(m - rank_idx)
        val = min(1.0, float(p[orig_idx]) * mult)
        running_max = max(running_max, val)
        adj_sorted[rank_idx] = running_max
    adj = np.empty(m, dtype=np.float64)
    for rank_idx, orig_idx in enumerate(order):
        adj[orig_idx] = adj_sorted[rank_idx]
    return [round(float(v), 10) for v in adj], [bool(v <= alpha) for v in adj]


def benjamini_hochberg_fdr(p_values: Sequence[float], q: float = 0.01) -> Tuple[List[float], List[bool]]:
    """Step-up Benjamini-Hochberg FDR q-values and significance booleans."""
    m = len(p_values)
    if m == 0:
        return [], []
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    ranked_p = p[order]
    q_vals_sorted = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        rank = idx + 1
        running_min = min(running_min, float(ranked_p[idx]) * m / rank)
        q_vals_sorted[idx] = running_min
    q_vals = np.empty(m, dtype=np.float64)
    q_vals[order] = np.clip(q_vals_sorted, 0.0, 1.0)
    sig = [bool(qv <= q) for qv in q_vals]
    return [round(float(v), 8) for v in q_vals], sig


def sign_flip_pvalue(
    deltas: Sequence[float],
    n_perm: int = 10000,
    seed: int = 20261216,
    alternative: str = "two-sided",
) -> float:
    """
    Paired sign-flip permutation test on RAW unclamped paired differences (`B31`).
    Uses exact `2^n` enumeration for `1 <= n <= 15` and Phipson-Smyth `(b + 1) / (n_perm + 1)`
    unbiased Monte-Carlo estimation for `n > 15`.
    """
    arr = np.asarray(deltas, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    obs = float(np.mean(arr))
    if abs(obs) <= 1e-15:
        return 1.0

    n = int(arr.size)
    if n <= 15:
        total_cfg = 1 << n
        idx_grid = np.arange(total_cfg, dtype=np.uint32)[:, None]
        bit_pos = np.arange(n, dtype=np.uint32)[None, :]
        signs = np.where(((idx_grid >> bit_pos) & 1) == 1, 1.0, -1.0)
        perm_means = (signs @ arr) / float(n)
        if alternative == "greater":
            cnt = int(np.sum(perm_means >= obs - 1e-15))
        else:
            cnt = int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-15))
        return float(cnt / float(total_cfg))

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, n))
    perm_means = (signs @ arr) / float(n)
    if alternative == "greater":
        exceed = int(np.sum(perm_means >= obs - 1e-15))
    else:
        exceed = int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-15))
    return float((exceed + 1) / (n_perm + 1))


def paired_bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261216,
    cluster_ids: Optional[Sequence[str | int]] = None,
) -> Dict[str, float]:
    """
    Non-parametric paired bootstrap `(1 - alpha)` CI with median, IQR, and optional
    cluster-level resampling by `template_id` (`B29`) so correlated prompt instantiations
    do not artificially narrow uncertainty bounds.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "median": 0.0, "iqr": 0.0, "std": 0.0}
    mean_v = float(np.mean(arr))
    med_v = float(np.median(arr))
    q25, q75 = np.quantile(arr, [0.25, 0.75])
    iqr_v = float(q75 - q25)
    std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1 or float(np.max(arr) - np.min(arr)) <= 1e-15:
        return {
            "mean": round(mean_v, 6),
            "ci_low": round(mean_v, 6),
            "ci_high": round(mean_v, 6),
            "median": round(med_v, 6),
            "iqr": round(iqr_v, 6),
            "std": round(std_v, 6),
        }

    rng = np.random.default_rng(seed)
    if cluster_ids is not None and len(cluster_ids) == arr.size:
        clusters: Dict[Any, List[int]] = {}
        for idx_i, cid in enumerate(cluster_ids):
            clusters.setdefault(cid, []).append(idx_i)
        if len(clusters) >= 4:
            c_means = np.array([float(np.mean(arr[idxs])) for idxs in clusters.values()], dtype=np.float64)
            m_c = c_means.size
            c_idx = rng.integers(0, m_c, size=(n_boot, m_c))
            boot_means = np.mean(c_means[c_idx], axis=1)
        else:
            idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
            boot_means = np.mean(arr[idx], axis=1)
    else:
        idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
        boot_means = np.mean(arr[idx], axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": round(mean_v, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "median": round(med_v, 6),
        "iqr": round(iqr_v, 6),
        "std": round(std_v, 6),
    }


def split_conformal_upper_bound(
    calib_scores: Sequence[float],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Finite-sample distribution-free Split-Conformal upper prediction bound (`Lei et al., 2018`):
      Given `n` exchangeable calibration distortion scores `S_1, ..., S_n` sorted as
      `S_(1) <= ... <= S_(n)`, the 1-based order-statistic index is:
          `k = ceil((n + 1) * (1 - alpha))`
      (equivalently the empirical quantile level `k / n = ceil((n + 1) * (1 - alpha)) / n`),
      and `q_hat = S_(k)` satisfies exact marginal finite-sample coverage:
          `P(S_{n+1} <= q_hat) >= 1 - alpha`
      whenever `k <= n` and `S_(k)` is finite (fails closed with `finite_sample_valid=False`
      on `NaN`, `+inf`, or `k > n`, and rounds `q_hat` UP to preserve `>= 1 - alpha` coverage).
    """
    raw = np.asarray(calib_scores, dtype=np.float64).reshape(-1)
    n = int(raw.size)
    if n == 0:
        return {
            "n_calibration": 0,
            "alpha": alpha,
            "coverage_target": round(1.0 - alpha, 4),
            "conformal_rank_k": 0,
            "empirical_quantile_level_k_over_n": None,
            "q_hat_upper_bound": None,
            "finite_sample_valid": False,
        }
    if bool(np.isnan(raw).any()):
        return {
            "n_calibration": n,
            "alpha": alpha,
            "coverage_target": round(1.0 - alpha, 4),
            "conformal_rank_k": 0,
            "empirical_quantile_level_k_over_n": None,
            "q_hat_upper_bound": None,
            "finite_sample_valid": False,
            "note": "NaN calibration score encountered; failing closed",
        }
    arr = np.sort(raw)
    k = int(math.ceil((n + 1) * (1.0 - alpha) - 1e-12))
    if k > n:
        last_v = float(arr[-1])
        return {
            "n_calibration": n,
            "alpha": alpha,
            "coverage_target": round(1.0 - alpha, 4),
            "conformal_rank_k": k,
            "empirical_quantile_level_k_over_n": round(float(k) / float(n), 6),
            "q_hat_upper_bound": (math.ceil(last_v * 1e6) / 1e6) if math.isfinite(last_v) else None,
            "finite_sample_valid": False,
            "note": f"n={n} < ceil((1-alpha)/alpha)={int(math.ceil((1.0 - alpha) / alpha))}; trivial (+inf) conformal bound, reporting empirical max with finite_sample_valid=False",
        }
    q_hat = float(arr[k - 1])
    if not math.isfinite(q_hat):
        return {
            "n_calibration": n,
            "alpha": alpha,
            "coverage_target": round(1.0 - alpha, 4),
            "conformal_rank_k": k,
            "empirical_quantile_level_k_over_n": round(float(k) / float(n), 6),
            "q_hat_upper_bound": None,
            "finite_sample_valid": False,
            "note": "Order statistic S_(k) is non-finite (+inf); failing closed",
        }
    return {
        "n_calibration": n,
        "alpha": alpha,
        "coverage_target": round(1.0 - alpha, 4),
        "conformal_rank_k": k,
        "empirical_quantile_level_k_over_n": round(float(k) / float(n), 6),
        "q_hat_upper_bound": math.ceil(q_hat * 1e6) / 1e6,
        "finite_sample_valid": True,
    }

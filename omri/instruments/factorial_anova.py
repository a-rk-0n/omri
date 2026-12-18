# SPDX-License-Identifier: Apache-2.0
"""
Exact Yates `2^3` Factorial ANOVA & Capacity-Matched `Dense vs Sparse-MoE` Audit (`omri.instruments.factorial_anova`).

Provides pure-NumPy, zero-dependency paired multi-seed inference for architectural ablation cubes:
  - Computes all `7` orthogonal Yates factorial effects (`main_A`, `main_B`, `main_C`,
    pairwise interactions `int_AB`, `int_AC`, `int_BC`, and 3-way interaction `int_ABC`)
    across matched random seeds `s = 1..S` (paired design removes between-seed variance);
  - Computes exact closed-form paired Student-`t` two-sided p-values (Abramowitz & Stegun
    26.7.3/26.7.4 finite trigonometric series, `< 1e-13` error for all integer `df >= 1`),
    exact `2^S` paired sign-flip permutation p-values (`S <= 15` exhaustive enumeration in
    `omri.core.stats.sign_flip_pvalue`, where `seed` is unused), `95%` paired confidence intervals,
    and step-down `Holm-Bonferroni` FWER-adjusted p-values computed on unrounded p-values;
  - Verifies machine-precision Parseval Sum-of-Squares identity (`SS_cells == 2 * sum(E_mean^2)`)
    and corner additivity residual identity (`R_int == 2*(E_AB + E_AC + E_BC) - 2*E_ABC`);
  - Separates `Active-Parameter-Matched` vs `Total-Parameter-Matched` (`0`-scalar-discrepancy)
    `Sparse-MoE` contrasts with `3`-test `Holm-Bonferroni` multiplicity adjustment.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ..core.stats import holm_bonferroni, sign_flip_pvalue


def _student_t_two_sided_pvalue_exact(t_abs: float, df: int) -> float:
    """
    Closed-form two-sided Student-t p-value `P(|T_df| >= t_abs)` for integer `df >= 1`
    via Abramowitz & Stegun 26.7.3 / 26.7.4 finite trigonometric recurrence (`0` quadrature
    truncation, `< 1e-12` absolute accuracy across all `t_abs >= 0`, including `df = 1`).
    """
    if df <= 0:
        return 1.0
    if not math.isfinite(t_abs):
        return 0.0 if t_abs > 0.0 else 1.0
    if t_abs <= 0.0:
        return 1.0

    rt_df = math.sqrt(float(df))
    # Complementary angle phi = pi/2 - theta = atan2(sqrt(df), t_abs) avoids 1 - ~1 cancellation
    phi = math.atan2(rt_df, float(t_abs))
    if df == 1:
        return max(0.0, min(1.0, (2.0 / math.pi) * phi))

    x = float(df) / (float(df) + float(t_abs) * float(t_abs))  # cos^2(theta) in (0, 1]
    sin_th = float(t_abs) / math.sqrt(float(df) + float(t_abs) * float(t_abs))
    cos_th = math.sqrt(x)

    if df % 2 == 1:
        term = cos_th
        series = term
        for k in range(3, df, 2):
            term *= x * float(k - 1) / float(k)
            series += term
        p_val = (2.0 / math.pi) * (phi - sin_th * series)
        # Note: 2/pi * (pi/2 - theta - sin(theta)*sum) == 1 - 2/pi*(theta + sin(theta)*sum)
        return max(0.0, min(1.0, p_val))

    # Even df >= 2: 2*CDF_half = sin(theta) * sum_{j=0}^{df/2 - 1} c_j cos^{2j}(theta)
    term = 1.0
    series = 1.0
    for k in range(2, df, 2):
        term *= x * float(k - 1) / float(k)
        series += term
    cdf_two = sin_th * series
    if cdf_two < 0.999999:
        return max(0.0, min(1.0, 1.0 - cdf_two))
    # Far-tail cancellation-free form for df=2 (`1 - t/sqrt(t^2+2) = 2 / (t^2 + 2 + t*sqrt(t^2+2))`)
    if df == 2:
        t2 = float(t_abs) * float(t_abs)
        return max(0.0, min(1.0, 2.0 / (t2 + 2.0 + float(t_abs) * math.sqrt(t2 + 2.0))))
    return max(0.0, min(1.0, 1.0 - cdf_two))


def _student_t_two_sided_p_and_crit95(t_abs: float, df: int) -> Tuple[float, float]:
    """
    Exact two-sided Student-t p-value and 95% critical t-quantile `t_{0.975, df}`
    via exact closed-form bisection (`< 1e-12` error for all integer `df >= 1`).
    """
    if df <= 0:
        return 1.0, float("nan")
    p_val = _student_t_two_sided_pvalue_exact(t_abs, df)
    # Invariant: hi=13.0 covers two-sided 95% t_{0.975, df} for all df >= 1 (t_{0.975, 1} = cot(pi/40) = 12.7062 < 13.0)
    lo, hi = 1.959963984540054, 13.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_pvalue_exact(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return p_val, 0.5 * (lo + hi)


def _paired_contrast_with_raw_p(diffs: Sequence[float], seed: int = 20261217) -> Tuple[Dict[str, Any], float]:
    arr = np.asarray(list(diffs), dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Empty contrast array")
    mean_v = float(np.mean(arr))
    if n == 1:
        # Degenerate single-observation guard (used only for defensive unit-test edge cases)
        return (
            {
                "n_seeds": 1,
                "mean": round(mean_v, 6),
                "sd": 0.0,
                "ci95": [round(mean_v, 6), round(mean_v, 6)],
                "t_stat": 0.0,
                "p_student_t": 1.0,
                "p_sign_flip_perm": 1.0,
                "seeds_negative": f"{int(np.sum(arr < 0.0))}/1",
            },
            1.0,
        )

    sd_v = float(np.std(arr, ddof=1))
    se_v = sd_v / math.sqrt(float(n))
    if se_v <= 1e-15:
        t_stat = float("inf") if abs(mean_v) > 1e-15 else 0.0
        p_t = 0.0 if abs(mean_v) > 1e-15 else 1.0
        _, crit = _student_t_two_sided_p_and_crit95(1.0, n - 1)
    else:
        t_stat = mean_v / se_v
        p_t, crit = _student_t_two_sided_p_and_crit95(abs(t_stat), n - 1)

    # Exact exhaustive `2^n` sign-flip enumeration for `1 <= n <= 15` (`seed` unused for `n <= 15`)
    p_perm = sign_flip_pvalue(arr.tolist(), seed=seed)
    half_w = crit * se_v
    return (
        {
            "n_seeds": n,
            "mean": round(mean_v, 6),
            "sd": round(sd_v, 6),
            "ci95": [round(mean_v - half_w, 6), round(mean_v + half_w, 6)],
            "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else (9999.0 if mean_v > 0 else -9999.0),
            "p_student_t": float(f"{p_t:.6g}") if p_t < 1e-4 else round(float(p_t), 6),
            "p_sign_flip_perm": round(float(p_perm), 6),
            "seeds_negative": f"{int(np.sum(arr < 0.0))}/{n}",
        },
        float(p_t),
    )


def paired_contrast_summary(diffs: Sequence[float], seed: int = 20261217) -> Dict[str, Any]:
    """
    Computes exact paired sample mean, SD, paired t-statistic, exact closed-form two-sided
    Student-t p-value, 95% paired Student-t CI, and exact `2^S` (`S <= 15`) sign-flip p-value.
    """
    summary, _ = _paired_contrast_with_raw_p(diffs, seed=seed)
    return summary


def compute_yates_2x2x2_factorial_anova(
    cube_by_code: Mapping[str, Sequence[float]],
    factor_names: Tuple[str, str, str] = ("A_Conv1D_k4", "B_State_Geometry_or_QAT", "C_Sparse_MoE"),
    seed: int = 20261217,
    metric_name: str = "ce_nats",
) -> Dict[str, Any]:
    """
    Executes an exact paired multi-seed Yates `2^3` factorial decomposition on an 8-cell cube
    keyed by 3-bit strings `'000', '100', '010', '001', '110', '101', '011', '111'`
    where bit 0 = Factor A, bit 1 = Factor B, bit 2 = Factor C, and values are matched-seed
    held-out cross-entropy vectors `[y_seed1, ..., y_seedS]` (lower CE = better).

    Uses standard Yates average main-effect & interaction scaling (`divisor = 4 = 2^{3-1}`):
      `E_e = 0.25 * sum_{abc in {0,1}^3} w_e(abc) * Y_{abc}`, where `w_e(abc) in {-1, +1}`
      is the orthogonal Hadamard parity character (`main_A`, `main_B`, `main_C`, `int_AB`,
      `int_AC`, `int_BC`, and 3-way `int_ABC = 0.25 * sum (-1)^{(1-a)+(1-b)+(1-c)} Y_{abc}`).
    Verifies both Parseval's cell-mean sum-of-squares identity (`SS_cells == 2 * sum E_e^2`)
    and the corner residual identity (`R_int == 2*(E_AB + E_AC + E_BC) - 2*E_ABC`).
    """
    req_codes = ("000", "100", "010", "001", "110", "101", "011", "111")
    for c in req_codes:
        if c not in cube_by_code:
            raise ValueError(f"Missing 2^3 cube cell `{c}` in `cube_by_code`")

    mats = {c: np.asarray(list(cube_by_code[c]), dtype=np.float64) for c in req_codes}
    n_seeds = mats["000"].size
    if n_seeds < 1 or any(v.size != n_seeds for v in mats.values()):
        raise ValueError("All 8 cells in `cube_by_code` must have identical non-zero seed count")

    fa, fb, fc = factor_names
    raw_effects: Dict[str, np.ndarray] = {}

    def _sgn(code: str, bit_i: int) -> float:
        return 1.0 if code[bit_i] == "1" else -1.0

    definitions = [
        (f"main_{fa}", lambda c: _sgn(c, 0)),
        (f"main_{fb}", lambda c: _sgn(c, 1)),
        (f"main_{fc}", lambda c: _sgn(c, 2)),
        (f"int_{fa}_x_{fb}", lambda c: _sgn(c, 0) * _sgn(c, 1)),
        (f"int_{fa}_x_{fc}", lambda c: _sgn(c, 0) * _sgn(c, 2)),
        (f"int_{fb}_x_{fc}", lambda c: _sgn(c, 1) * _sgn(c, 2)),
        (f"int_{fa}_x_{fb}_x_{fc}", lambda c: _sgn(c, 0) * _sgn(c, 1) * _sgn(c, 2)),
    ]

    for eff_name, s_fn in definitions:
        vec = np.zeros(n_seeds, dtype=np.float64)
        for c in req_codes:
            vec += s_fn(c) * mats[c]
        raw_effects[eff_name] = 0.25 * vec

    # Direct cell-mean SS vs Parseval orthogonal Yates SS (`SS_eff = 2 * eff_mean^2`)
    cell_means_arr = np.array([float(np.mean(mats[c])) for c in req_codes], dtype=np.float64)
    grand_mean = float(np.mean(cell_means_arr))
    ss_cells_direct = float(np.sum((cell_means_arr - grand_mean) ** 2))

    mean_effects = {k: float(np.mean(v)) for k, v in raw_effects.items()}
    ss_map = {k: 2.0 * (mv * mv) for k, mv in mean_effects.items()}
    ss_yates_sum = float(sum(ss_map.values()))
    parseval_err = abs(ss_cells_direct - ss_yates_sum)
    ss_denom = max(ss_cells_direct, 1e-18)

    main_keys = (f"main_{fa}", f"main_{fb}", f"main_{fc}")
    int_keys = (
        f"int_{fa}_x_{fb}",
        f"int_{fa}_x_{fc}",
        f"int_{fb}_x_{fc}",
        f"int_{fa}_x_{fb}_x_{fc}",
    )
    sum_main_ss_pct = round(100.0 * sum(ss_map[k] for k in main_keys) / ss_denom, 2)
    sum_int_ss_pct = round(100.0 * sum(ss_map[k] for k in int_keys) / ss_denom, 2)

    summaries: Dict[str, Any] = {}
    raw_unrounded_t_pvals: List[float] = []
    eff_keys: List[str] = []
    for idx_e, (eff_name, vec) in enumerate(raw_effects.items()):
        s_dict, raw_pt = _paired_contrast_with_raw_p(vec, seed=seed + idx_e * 37)
        s_dict["variance_ss_share_pct"] = round(100.0 * ss_map[eff_name] / ss_denom, 2)
        summaries[eff_name] = s_dict
        raw_unrounded_t_pvals.append(raw_pt)
        eff_keys.append(eff_name)

    # Apply Holm-Bonferroni strictly to unrounded Student-t p-values
    holm_p, holm_sig = holm_bonferroni(raw_unrounded_t_pvals)
    for k_e, hp, hsig in zip(eff_keys, holm_p, holm_sig):
        summaries[k_e]["p_holm_7"] = float(f"{hp:.6g}") if hp < 1e-4 else round(float(hp), 6)
        summaries[k_e]["holm_fwer05_significant"] = bool(hsig)

    # Exact algebraic identity for the 3-factor corner additivity residual:
    # R_int = Y_111 - Y_100 - Y_010 - Y_001 + 2 * Y_000 == 2 * (E_AB + E_AC + E_BC) - 2 * E_ABC
    r_int_vec = mats["111"] - mats["100"] - mats["010"] - mats["001"] + 2.0 * mats["000"]
    r_int_from_yates = (
        2.0
        * (
            raw_effects[f"int_{fa}_x_{fb}"]
            + raw_effects[f"int_{fa}_x_{fc}"]
            + raw_effects[f"int_{fb}_x_{fc}"]
        )
        - 2.0 * raw_effects[f"int_{fa}_x_{fb}_x_{fc}"]
    )
    r_int_err = float(np.max(np.abs(r_int_vec - r_int_from_yates)))

    cell_table: Dict[str, Any] = {}
    base_000 = mats["000"]
    is_ce_metric = str(metric_name).lower().startswith("ce")
    for c in req_codes:
        v = mats[c]
        mc = float(np.mean(v))
        sd_c = round(float(np.std(v, ddof=1)), 6) if n_seeds > 1 else 0.0
        d0 = round(float(np.mean(v - base_000)), 6)
        entry: Dict[str, Any] = {
            "metric_name": str(metric_name),
            "mean_value": round(mc, 6),
            "sd_value": sd_c,
            "delta_vs_000": d0,
            # Backward-compatible v1.0.6 aliases
            "mean_ce": round(mc, 6),
            "sd_ce": sd_c,
            "delta_ce_vs_000": d0,
        }
        if is_ce_metric:
            entry["mean_ppl"] = round(float(np.mean(np.exp(np.minimum(v, 20.0)))), 3)
            entry["ppl_of_mean_ce"] = round(math.exp(min(mc, 20.0)), 3)
        cell_table[c] = entry

    return {
        "metric_name": str(metric_name),
        "n_seeds": n_seeds,
        "factor_names": list(factor_names),
        "cells": cell_table,
        "orthogonal_yates_effects": summaries,
        "descriptive_ss_partition": {
            "ss_total_from_cell_means": round(ss_cells_direct, 10),
            "ss_total_from_yates_effects": round(ss_yates_sum, 10),
            "parseval_ss_abs_error": float(f"{parseval_err:.3e}"),
            "sum_main_effects_ss_share_pct": sum_main_ss_pct,
            "sum_interactions_ss_share_pct": sum_int_ss_pct,
            "r_int_identity_abs_error": float(f"{r_int_err:.3e}"),
        },
        "aggregate_interaction_residual_R_int": paired_contrast_summary(r_int_vec, seed=seed + 999),
    }


def evaluate_capacity_matched_moe_vs_dense(
    dense_active_matched_ce: Sequence[float],
    sparse_moe_ce: Sequence[float],
    dense_total_matched_ce: Sequence[float],
    seed: int = 20261217,
) -> Dict[str, Any]:
    """
    Decomposes Sparse-MoE loss reduction relative to Active-Matched Dense into:
      1. `apparent_moe_vs_active_matched_dense`: `CE(MoE) - CE(Dense_active)`
      2. `true_moe_vs_total_param_matched_dense`: `CE(MoE) - CE(Dense_total_matched)`
         (residual Sparse-MoE advantage at exact zero scalar parameter discrepancy)
      3. `total_param_dense_vs_active_matched_dense`: `CE(Dense_total_matched) - CE(Dense_active)`
    Includes 3-contrast `Holm-Bonferroni` (`p_holm_3`) multiplicity adjustment across the family.
    """
    da = np.asarray(list(dense_active_matched_ce), dtype=np.float64)
    mo = np.asarray(list(sparse_moe_ce), dtype=np.float64)
    dt = np.asarray(list(dense_total_matched_ce), dtype=np.float64)
    if not (da.size == mo.size == dt.size and da.size >= 1):
        raise ValueError("All three capacity-audit vectors must have identical non-zero length")

    c1, p1 = _paired_contrast_with_raw_p(mo - da, seed=seed + 11)
    c2, p2 = _paired_contrast_with_raw_p(mo - dt, seed=seed + 22)
    c3, p3 = _paired_contrast_with_raw_p(dt - da, seed=seed + 33)
    hp3, hsig3 = holm_bonferroni([p1, p2, p3])
    for cd, hp, hs in zip((c1, c2, c3), hp3, hsig3):
        cd["p_holm_3"] = float(f"{hp:.6g}") if hp < 1e-4 else round(float(hp), 6)
        cd["holm3_fwer05_significant"] = bool(hs)

    return {
        "apparent_moe_vs_active_matched_dense": c1,
        "true_moe_vs_total_param_matched_dense": c2,
        "total_param_dense_vs_active_matched_dense": c3,
    }

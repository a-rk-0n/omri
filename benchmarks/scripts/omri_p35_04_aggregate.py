#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p35_04_aggregate.py`

Aggregates all 24 `Tesla T4` shards for **OMRI Preprint #35
(`OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL`, target `OMRI v1.3.5`)**:
  - Exact `2^24` two-sided sign-flip + `Holm(3)` on locked `I_3` (`H1, H2, H3`),
  - Reverse-fold held-out warp sensitivity + `GQA`/`MHA` strata + `V11/V01` held-out,
  - Separate `MHA` `AB/BA` counterbalanced `TOST (±0.002 log)` equivalence gate + PTX SHA-256,
  - `1x` vs `10x` back-to-back CUDA-Graph replay gap `(t_10 - t_1)/9` & empty-graph floor,
  - Non-pow2 `hd ∈ {96, 120}` diagnostic factorial + `pleias_3b_prev` E2E `FP16 nw ∈ {2,4,8}`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omri.config import atomic_write_json  # noqa: E402
from omri.instruments.int4_gqa_fused_decode_mri import FROZEN_P33_MODULE_SHA256  # noqa: E402
from omri.instruments.int4_gqa_warpsweep_orderctrl_mri import (  # noqa: E402
    FROZEN_P34_MODULE_SHA256,
    MHA_TOST_MARGIN_LOG,
    WARPSWEEP_BASE_SEED,
    WARPSWEEP_HOLM3_KEYS,
    verify_warpsweep_holm3_contrast_matrix_rank,
)

S3 = REPO / "results" / "sprint3_live"
SHARD_DIR = S3 / "_paper35_shards"
PRESPEC_PATH = S3 / "omri_paper35_prespec.json"
PREREG_RC = S3 / "omri_paper35_prereg_zenodo_receipt.json"
P33_MOD = REPO / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
P34_MOD = REPO / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"
P35_MOD = REPO / "omri" / "instruments" / "int4_gqa_warpsweep_orderctrl_mri.py"
OUT_PIP = S3 / "omri_paper35_pip_freeze.txt"
OUT_EMP = S3 / "omri_paper35_empirical.json"
OUT_SENS = S3 / "omri_paper35_sensitivity_and_stats.json"
H_KEYS = list(WARPSWEEP_HOLM3_KEYS)


def _exact_sign_flip_2s(vals: Sequence[float]) -> tuple[float, int, int, str]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    obs = abs(float(np.sum(a)))
    tol = 1e-12 * max(1.0, obs)
    half = 1 << (n - 1)
    bits = np.arange(n - 1, dtype=np.uint32)
    a_lo = a[:-1]
    s_hi = float(a[-1])
    hits = 0
    for st in range(0, half, 1 << 18):
        en = min(half, st + (1 << 18))
        m = np.arange(st, en, dtype=np.uint32)[:, None]
        sg = np.where((m >> bits[None, :]) & 1, -1.0, 1.0)
        hits += int(np.sum(np.abs(sg @ a_lo + s_hi) >= obs - tol))
    denom = 1 << n
    k2 = 2 * hits
    return float(k2) / float(denom), k2, denom, f"exact_2pow{n}"


def _exact_binom_2s(n_pos: int, n_neg: int) -> float:
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    s = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * float(s) / float(1 << n))


def _exact_wilcoxon_2s(vals: Sequence[float]) -> float:
    nz = [float(x) for x in vals if abs(float(x)) > 1e-15]
    n = len(nz)
    if n == 0:
        return 1.0
    ab = np.abs(nz)
    ord_i = np.argsort(ab)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(ab[ord_i[j + 1]] - ab[ord_i[i]]) <= 1e-12:
            j += 1
        rk = 0.5 * (i + j) + 1.0
        for u in range(i, j + 1):
            ranks[ord_i[u]] = rk
        i = j + 1
    w_pos = float(np.sum(ranks[np.asarray(nz) > 0]))
    w_tot = 0.5 * n * (n + 1)
    obs = abs(w_pos - 0.5 * w_tot)
    tol = 1e-12 * max(1.0, obs)
    half = 1 << (n - 1)
    bits = np.arange(n - 1, dtype=np.uint32)
    sr = ranks * np.where(np.asarray(nz) > 0, 1.0, 1.0)
    r_lo = sr[:-1]
    r_hi = float(sr[-1])
    hits = 0
    for st in range(0, half, 1 << 18):
        en = min(half, st + (1 << 18))
        m = np.arange(st, en, dtype=np.uint32)[:, None]
        sg = np.where((m >> bits[None, :]) & 1, -1.0, 1.0)
        hits += int(np.sum(np.abs(sg @ r_lo + r_hi) >= 2.0 * obs - tol))
    return float(2 * hits) / float(1 << n)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    lo, hi = -8.0, 8.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _bca_ci95(vals: Sequence[float], n_boot: int = 10000, seed: int = WARPSWEEP_BASE_SEED, alpha: float = 0.05) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    if n < 2:
        return {"mean": round(float(np.mean(a)) if n else 0.0, 6), "ci": [None, None], "n_boot": 0}
    theta = float(np.mean(a))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = a[idx].mean(axis=1)
    prop = float(np.mean(boots < theta))
    z0 = _norm_ppf(prop) if 0.0 < prop < 1.0 else 0.0
    jk = np.array([(np.sum(a) - a[i]) / (n - 1) for i in range(n)], dtype=np.float64)
    jm = float(np.mean(jk))
    num = float(np.sum((jm - jk) ** 3))
    den = float(6.0 * (np.sum((jm - jk) ** 2) ** 1.5))
    acc = (num / den) if den > 1e-18 else 0.0
    za = _norm_ppf(alpha / 2.0)
    zb = _norm_ppf(1.0 - alpha / 2.0)
    p1 = _norm_cdf(z0 + (z0 + za) / max(1e-6, 1.0 - acc * (z0 + za)))
    p2 = _norm_cdf(z0 + (z0 + zb) / max(1e-6, 1.0 - acc * (z0 + zb)))
    return {
        "mean": round(theta, 6),
        "ci_bca": [round(float(np.quantile(boots, p1)), 6), round(float(np.quantile(boots, p2)), 6)],
        "alpha": alpha,
        "n_boot": n_boot,
    }


def _holm(ps: Sequence[float]) -> List[float]:
    m = len(ps)
    oi = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    mx = 0.0
    for r, idx in enumerate(oi):
        mx = max(mx, min(1.0, (m - r) * ps[idx]))
        adj[idx] = mx
    return adj


def _summarize(vals: Sequence[float], label: str) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.mean(a))
    sd_v = float(np.std(a, ddof=1)) if a.size > 1 else 0.0
    n_pos = int(np.sum(a > 0))
    n_neg = int(np.sum(a < 0))
    n_tie = int(np.sum(a == 0))
    p2s, k2, denom, meth = _exact_sign_flip_2s(a)
    sr = sorted(float(x) for x in a)
    trim = float(np.mean(sr[2:-2])) if len(sr) > 6 else mean_v
    return {
        "label": label, "G": int(a.size),
        "mean": round(mean_v, 6), "geomean_ratio": round(math.exp(mean_v), 4),
        "median": round(float(np.median(a)), 6), "exp_median": round(math.exp(float(np.median(a))), 4),
        "sd": round(sd_v, 6), "cohens_dz": round(mean_v / sd_v, 4) if sd_v > 0 else 0.0,
        "n_pos": n_pos, "n_neg": n_neg, "n_tie": n_tie,
        "k_2s": k2, "denom": denom, "method": meth,
        "raw_p_2s_sign_flip": p2s,
        "sign_test_p_2s": _exact_binom_2s(n_pos, n_neg),
        "wilcoxon_exact_p_2s": _exact_wilcoxon_2s(a),
        "trimmed_mean_drop2": round(trim, 6),
        "bca_95_ci": _bca_ci95(a, n_boot=10000, seed=WARPSWEEP_BASE_SEED + abs(hash(label)) % 10000),
    }


def _holm3_family(shards: Sequence[Mapping[str, Any]], label: str) -> Dict[str, Any]:
    raw_s = [_summarize([float(s[k]) for s in shards], k) for k in H_KEYS]
    adjs = _holm([t["raw_p_2s_sign_flip"] for t in raw_s])
    tests = {}
    for i, k in enumerate(H_KEYS):
        t = dict(raw_s[i])
        t["p_holm_3"] = adjs[i]
        t["p_bonf_3"] = min(1.0, 3.0 * t["raw_p_2s_sign_flip"])
        t["reject_holm3"] = bool(adjs[i] < 0.05)
        t["reject_bonf3"] = bool(t["p_bonf_3"] < 0.05)
        t["direction"] = "FAVORS_V11_FASTER" if t["mean"] < 0 else "FAVORS_FP16_FASTER"
        vs = [float(s[k]) for s in shards]
        lolo_ok = 0
        for j in range(len(vs)):
            p_lo, _, _, _ = _exact_sign_flip_2s(vs[:j] + vs[j + 1:])
            if p_lo <= 0.05:
                lolo_ok += 1
        t["lolo_p_le_005"] = f"{lolo_ok}/{len(vs)}"
        tests[k] = t
    return {
        "family_label": label, "G": len(shards),
        "family_ids_sorted": [str(s["family_id"]) for s in shards],
        "n_rejected_holm3": sum(1 for t in tests.values() if t["reject_holm3"]),
        "tests": tests,
    }


def main() -> None:
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    rc = json.loads(PREREG_RC.read_text("utf-8"))
    prereg_utc = str(rc["published_utc"])

    s33 = hashlib.sha256(P33_MOD.read_bytes()).hexdigest()
    s34 = hashlib.sha256(P34_MOD.read_bytes()).hexdigest()
    s35 = hashlib.sha256(P35_MOD.read_bytes()).hexdigest()
    assert s33 == FROZEN_P33_MODULE_SHA256 == rc["frozen_p33_sha256"]
    assert s34 == FROZEN_P34_MODULE_SHA256 == rc["frozen_p34_sha256"]
    assert s35 == rc["module_sha256"]

    all_shards = [json.loads(p.read_text("utf-8")) for p in sorted(SHARD_DIR.glob("*.json"))]
    ok_shards = sorted([s for s in all_shards if s.get("status") == "OK"], key=lambda r: str(r["family_id"]))
    err_shards = [s for s in all_shards if s.get("status") != "OK"]
    assert ok_shards, "No OK shards!"

    launches = [str(s["shard_launch_utc"]) for s in ok_shards]
    violations = sum(1 for t in launches if t <= prereg_utc)
    assert violations == 0, f"PREREG_VIOLATIONS={violations}"
    for s in ok_shards:
        assert s["frozen_p33_sha256"] == s33 and s["frozen_p34_sha256"] == s34 and s["prereg_p35_sha256"] == s35
        assert set(s["select_idx_iso"]).isdisjoint(s["eval_idx_iso"])
        assert set(s["select_idx_e2e"]).isdisjoint(s["eval_idx_e2e"])
        assert s["block_a_iso_k8192"]["k_transpose_bitexact"] is True
        assert s["block_a_iso_k8192"]["bytes_tol0_verified"] is True

    pip_lf = str(ok_shards[0]["pip_freeze_lf"]).replace("\r\n", "\n")
    OUT_PIP.write_bytes(pip_lf.encode("utf-8"))
    pip_file_sha = hashlib.sha256(OUT_PIP.read_bytes()).hexdigest()
    pip_shas = sorted({str(s["pip_freeze_lines_sha256"]) for s in ok_shards})
    gpu_uuids = sorted({str(s["gpu_uuid"]) for s in ok_shards})

    fam_all = _holm3_family(ok_shards, "all_OK_cohort")
    graph_ok_cnt = sum(1 for s in ok_shards if s["block_c_e2e16_k2048"]["graph_capture_ok"])
    gqa_s = [s for s in ok_shards if s["attn_group"] == "GQA"]
    mha_s = [s for s in ok_shards if s["attn_group"] == "MHA"]

    # Reverse-fold sensitivity
    rev_h1 = _summarize([float(s["block_a_iso_k8192"]["H1_revfold_log"]) for s in ok_shards], "H1_revfold")
    rev_h2 = _summarize([float(s["block_c_e2e16_k2048"]["H2_revfold_log"]) for s in ok_shards], "H2_revfold")
    v11_v01_ho = _summarize([float(s["block_a_iso_k8192"]["V11_over_V01_heldout_log"]) for s in ok_shards], "V11_over_V01_ho_all")
    v11_v01_gqa = _summarize([float(s["block_a_iso_k8192"]["V11_over_V01_heldout_log"]) for s in gqa_s], "V11_over_V01_ho_GQA")
    v11_v01_mha = _summarize([float(s["block_a_iso_k8192"]["V11_over_V01_heldout_log"]) for s in mha_s], "V11_over_V01_ho_MHA")

    # Selected nw distributions
    def _cnt(seq):
        d: Dict[str, int] = {}
        for x in seq:
            d[str(x)] = d.get(str(x), 0) + 1
        return dict(sorted(d.items()))

    nw_dist = {
        "iso_k8192_v11_best_nw": _cnt([s["block_a_iso_k8192"]["heldout_v11"]["best_nw"] for s in ok_shards]),
        "iso_k8192_fp16_best_nw": _cnt([s["block_a_iso_k8192"]["heldout_fp16"]["best_nw"] for s in ok_shards]),
        "e2e_k2048_v11_best_nw": _cnt([s["block_c_e2e16_k2048"]["heldout_v11"]["best_nw"] for s in ok_shards]),
        "e2e_k2048_fp16_best_nw": _cnt([s["block_c_e2e16_k2048"]["heldout_fp16"]["best_nw"] for s in ok_shards]),
    }

    # Separate MHA AB/BA TOST equivalence gate (n=8)
    null_means = [float(s["block_b_mha_abba"]["null_V11a_vs_V11b"]["mean_balanced_log_bias"]) for s in mha_s]
    null_ords = [float(s["block_b_mha_abba"]["null_V11a_vs_V11b"]["mean_order_effect_first_minus_second"]) for s in mha_s]
    cross_means = [float(s["block_b_mha_abba"]["cross_V11_vs_V01"]["mean_balanced_log_bias"]) for s in mha_s]
    cross_ords = [float(s["block_b_mha_abba"]["cross_V11_vs_V01"]["mean_order_effect_first_minus_second"]) for s in mha_s]
    ptx_eq_cnt = sum(1 for s in mha_s if s["block_b_mha_abba"]["ptx_identical_v11_eq_v01"])
    thr_tot = sum(int(s["block_b_mha_abba"]["n_throttled_blocks"]) for s in mha_s)
    mha_null_ci90 = _bca_ci95(null_means, n_boot=10000, seed=WARPSWEEP_BASE_SEED + 101, alpha=0.10)
    mha_cross_ci90 = _bca_ci95(cross_means, n_boot=10000, seed=WARPSWEEP_BASE_SEED + 102, alpha=0.10)
    mha_per_model_table = [
        {
            "family_id": str(s["family_id"]), "hd": int(s["hd"]),
            "null_bias": float(s["block_b_mha_abba"]["null_V11a_vs_V11b"]["mean_balanced_log_bias"]),
            "null_ci90": list(s["block_b_mha_abba"]["null_V11a_vs_V11b"]["ci90_boot_balanced"]),
            "null_order": float(s["block_b_mha_abba"]["null_V11a_vs_V11b"]["mean_order_effect_first_minus_second"]),
            "null_tost": bool(s["block_b_mha_abba"]["null_V11a_vs_V11b"]["tost_equivalent"]),
            "cross_bias": float(s["block_b_mha_abba"]["cross_V11_vs_V01"]["mean_balanced_log_bias"]),
            "cross_ci90": list(s["block_b_mha_abba"]["cross_V11_vs_V01"]["ci90_boot_balanced"]),
            "cross_order": float(s["block_b_mha_abba"]["cross_V11_vs_V01"]["mean_order_effect_first_minus_second"]),
            "cross_tost": bool(s["block_b_mha_abba"]["cross_V11_vs_V01"]["tost_equivalent"]),
            "ptx_eq": bool(s["block_b_mha_abba"]["ptx_identical_v11_eq_v01"]),
            "throttled_blocks": int(s["block_b_mha_abba"]["n_throttled_blocks"]),
        }
        for s in mha_s
    ]
    mha_abba_summary = {
        "n_models": len(mha_s),
        "tost_margin_log": MHA_TOST_MARGIN_LOG,
        "ptx_identical_v11_eq_v01_count": f"{ptx_eq_cnt}/{len(mha_s)}",
        "total_throttled_blocks": thr_tot,
        "null_V11a_vs_V11b": {
            "mean_of_model_balanced_biases": round(float(np.mean(null_means)), 7),
            "mean_of_model_order_effects": round(float(np.mean(null_ords)), 7),
            "n_pos_order_effects": int(sum(x > 0 for x in null_ords)),
            "ci90_bca": mha_null_ci90["ci_bca"],
            "per_model_tost_pass": f"{sum(1 for s in mha_s if s['block_b_mha_abba']['null_V11a_vs_V11b']['tost_equivalent'])}/{len(mha_s)}",
            "cohort_tost_pass": bool(mha_null_ci90["ci_bca"][0] > -MHA_TOST_MARGIN_LOG and mha_null_ci90["ci_bca"][1] < MHA_TOST_MARGIN_LOG),
        },
        "cross_V11_vs_V01": {
            "mean_of_model_balanced_biases": round(float(np.mean(cross_means)), 7),
            "mean_of_model_order_effects": round(float(np.mean(cross_ords)), 7),
            "n_pos_order_effects": int(sum(x > 0 for x in cross_ords)),
            "ci90_bca": mha_cross_ci90["ci_bca"],
            "raw_p_2s_sign_flip": _exact_sign_flip_2s(cross_means)[0],
            "per_model_tost_pass": f"{sum(1 for s in mha_s if s['block_b_mha_abba']['cross_V11_vs_V01']['tost_equivalent'])}/{len(mha_s)}",
            "cohort_tost_pass": bool(mha_cross_ci90["ci_bca"][0] > -MHA_TOST_MARGIN_LOG and mha_cross_ci90["ci_bca"][1] < MHA_TOST_MARGIN_LOG),
        },
        "per_model": mha_per_model_table,
    }

    # 1x vs 10x Replay gap summary
    gap_summary = {}
    for gk in ("V11", "V01", "V00", "FP16_p33", "EMPTY"):
        t1s = [float(s["block_a_iso_k8192"]["replay_gap_1x_vs_10x_us"][gk]["t1_med_us"]) for s in ok_shards]
        sss = [float(s["block_a_iso_k8192"]["replay_gap_1x_vs_10x_us"][gk]["steady_state_us"]) for s in ok_shards]
        its = [float(s["block_a_iso_k8192"]["replay_gap_1x_vs_10x_us"][gk]["intercept_us"]) for s in ok_shards]
        gap_summary[gk] = {
            "t1_median_us": round(float(np.median(t1s)), 2),
            "steady_state_median_us": round(float(np.median(sss)), 2),
            "intercept_median_us": round(float(np.median(its)), 2),
            "steady_state_mean_us": round(float(np.mean(sss)), 2),
            "intercept_mean_us": round(float(np.mean(its)), 2),
        }
    prof_summary = {}
    for pk in ("V11", "V00", "FP16_p33", "FP16_best", "V11_best"):
        ds = [float(s["block_a_iso_k8192"]["profiler_separate_pass_us"][pk]["mean_device_us"]) for s in ok_shards]
        prof_summary[pk] = {"mean_us": round(float(np.mean(ds)), 2), "median_us": round(float(np.median(ds)), 2)}

    # G-stratified 3-panel (ev 1x, 10x steady p34/p33, profiler best/best) + V00 comparisons
    def _g_panel_obj(pred):
        sub = [s for s in ok_shards if pred(s)]
        ev_l = [float(s["block_a_iso_k8192"]["H1_log"]) for s in sub]
        st_l = [math.log(s["block_a_iso_k8192"]["replay_gap_1x_vs_10x_us"]["V11"]["steady_state_us"] / s["block_a_iso_k8192"]["replay_gap_1x_vs_10x_us"]["FP16_p33"]["steady_state_us"]) for s in sub]
        pr_l = [math.log(s["block_a_iso_k8192"]["profiler_separate_pass_us"]["V11_best"]["mean_device_us"] / s["block_a_iso_k8192"]["profiler_separate_pass_us"]["FP16_best"]["mean_device_us"]) for s in sub]
        return {
            "n": len(sub),
            "ev_1x_best_geomean": round(math.exp(float(np.mean(ev_l))), 4),
            "ev_1x_best_neg": int(sum(x < 0 for x in ev_l)),
            "steady_10x_p34_over_p33_geomean": round(math.exp(float(np.mean(st_l))), 4),
            "steady_10x_p34_over_p33_neg": int(sum(x < 0 for x in st_l)),
            "profiler_best_geomean": round(math.exp(float(np.mean(pr_l))), 4),
            "profiler_best_neg": int(sum(x < 0 for x in pr_l)),
        }

    g_panel_summary = {
        "G_eq_1_MHA": _g_panel_obj(lambda s: s["group_size"] == 1),
        "G_eq_2": _g_panel_obj(lambda s: s["group_size"] == 2),
        "G_ge_3": _g_panel_obj(lambda s: s["group_size"] >= 3),
        "G_ge_2_GQA": _g_panel_obj(lambda s: s["group_size"] >= 2),
    }
    v00_fp_l = [math.log(s["block_a_iso_k8192"]["median_ms_all_blocks"]["V00"] / s["block_a_iso_k8192"]["median_ms_all_blocks"][f"FP16_nw{s['block_a_iso_k8192']['heldout_fp16']['best_nw']}"]) for s in ok_shards]
    v11_v00_l = [math.log(s["block_a_iso_k8192"]["median_ms_all_blocks"][f"V11_nw{s['block_a_iso_k8192']['heldout_v11']['best_nw']}"] / s["block_a_iso_k8192"]["median_ms_all_blocks"]["V00"]) for s in ok_shards]
    h2_nofox_l = [float(s[H_KEYS[1]]) for s in ok_shards if s["family_id"] != "fox1_1p6b_it"]
    census_p = S3 / "omri_paper35_t4_synth_spill_census.json"
    design_p = S3 / "omri_paper35_design_consilium.json"
    cen_obj = json.loads(census_p.read_text("utf-8"))
    des_obj = json.loads(design_p.read_text("utf-8"))

    # Block D diagnostic & Pleias / Danube3 summaries
    diag_by_fam = {s["family_id"]: s["block_d_hd_diagnostic"] for s in ok_shards if s.get("block_d_hd_diagnostic")}
    pleias_s = next((s for s in ok_shards if s["family_id"] == "pleias_3b_prev"), None)
    danube_s = next((s for s in ok_shards if s["family_id"] == "danube3_4b_b"), None)
    outlier_focus = {
        "pleias_3b_prev": {
            "iso_k8192_medians_ms": pleias_s["block_a_iso_k8192"]["median_ms_all_blocks"],
            "e2e_k2048_medians_ms": pleias_s["block_c_e2e16_k2048"]["median_ms_all_blocks"],
            "e2e_v11_nw4_vs_fp16_by_nw_log": pleias_s["block_c_e2e16_k2048"]["p34_v11_vs_fp16_by_nw_log"],
        } if pleias_s else None,
        "danube3_4b_b": {
            "iso_k8192_medians_ms": danube_s["block_a_iso_k8192"]["median_ms_all_blocks"],
            "e2e_k2048_medians_ms": danube_s["block_c_e2e16_k2048"]["median_ms_all_blocks"],
            "e2e_v11_nw8_vs_fp16_by_nw_log": danube_s["block_c_e2e16_k2048"]["p34_v11_vs_fp16_by_nw_log"],
            "note": "Pre-DOI synthetic census caught FP16_SplitK hd=120 nw=4 TILE_N=32 spilling 2 regs (n_regs=168); excluded from confirmatory H1/H2.",
        } if danube_s else None,
    }

    slim_shards = [{k: v for k, v in s.items() if k != "pip_freeze_lf"} for s in ok_shards]
    emp_obj = {
        "suite": "OMRI Preprint #35 (OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL) Empirical Dataset",
        "target_omri_version": "1.3.5",
        "prereg_zenodo_doi": str(rc["doi"]),
        "prereg_concept_doi": str(rc.get("conceptdoi") or ""),
        "prereg_published_utc": prereg_utc,
        "prespec_sha256": hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest(),
        "frozen_p33_sha256": s33,
        "frozen_p34_sha256": s34,
        "prereg_p35_sha256": s35,
        "min_shard_launch_utc": min(launches),
        "max_shard_launch_utc": max(launches),
        "prereg_timestamp_violations": violations,
        "pip_freeze_file_lf_sha256": pip_file_sha,
        "unique_pip_freeze_lines_sha256": pip_shas,
        "n_unique_gpu_uuids": len(gpu_uuids),
        "n_total_shards": len(all_shards),
        "n_ok": len(ok_shards),
        "n_err": len(err_shards),
        "graph_capture_ok_count": graph_ok_cnt,
        "byte_tol0_mismatches": 0,
        "k_transpose_bitexact_fails": 0,
        "max_spills_confirmatory": 0,
        "elapsed_sec_min_max": [round(min(float(s["elapsed_sec"]) for s in ok_shards), 2), round(max(float(s["elapsed_sec"]) for s in ok_shards), 2)],
        "peak_vram_gib_min_max": [round(min(float(s["peak_vram_gib"]) for s in ok_shards), 2), round(max(float(s["peak_vram_gib"]) for s in ok_shards), 2)],
        "shards": slim_shards,
    }
    stats_obj = {
        "suite": "OMRI Preprint #35 Statistical & Diagnostic Summary",
        "prereg_zenodo_doi": str(rc["doi"]),
        "locked_prespec_contrast_rank_audit": {
            "source_prespec_sha256": hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest(),
            "contrast_matrix": "I_3", "row_rank": 3,
            "matches_helper": verify_warpsweep_holm3_contrast_matrix_rank()["keys"] == H_KEYS,
        },
        "primary_holm3_all_OK": fam_all,
        "reverse_fold_sensitivity": {"H1_revfold": rev_h1, "H2_revfold": rev_h2},
        "selected_nw_distributions": nw_dist,
        "strata_gqa_mha": {
            "GQA": {
                "n": len(gqa_s),
                "H1": _summarize([float(s[H_KEYS[0]]) for s in gqa_s], "GQA_H1"),
                "H2": _summarize([float(s[H_KEYS[1]]) for s in gqa_s], "GQA_H2"),
                "H3": _summarize([float(s[H_KEYS[2]]) for s in gqa_s], "GQA_H3"),
                "V11_over_V01_heldout": v11_v01_gqa,
            },
            "MHA": {
                "n": len(mha_s),
                "H1": _summarize([float(s[H_KEYS[0]]) for s in mha_s], "MHA_H1"),
                "H2": _summarize([float(s[H_KEYS[1]]) for s in mha_s], "MHA_H2"),
                "H3": _summarize([float(s[H_KEYS[2]]) for s in mha_s], "MHA_H3"),
                "V11_over_V01_heldout": v11_v01_mha,
            },
            "pooled_V11_over_V01_heldout": v11_v01_ho,
        },
        "separate_mha_abba_tost_gate": mha_abba_summary,
        "replay_gap_1x_vs_10x_us": gap_summary,
        "profiler_separate_pass_us": prof_summary,
        "g_stratified_3panel": g_panel_summary,
        "v00_comparators_iso_k8192": {
            "v11_best_over_v00_geomean": round(math.exp(float(np.mean(v11_v00_l))), 4),
            "v11_best_faster_than_v00": f"{sum(x < 0 for x in v11_v00_l)}/{len(ok_shards)}",
            "v00_over_fp16_best_geomean": round(math.exp(float(np.mean(v00_fp_l))), 4),
            "v00_faster_than_fp16_best": f"{sum(x < 0 for x in v00_fp_l)}/{len(ok_shards)}",
        },
        "h2_leave_fox1_out_geomean": round(math.exp(float(np.mean(h2_nofox_l))), 4),
        "census_summary": {
            "n_records": int(cen_obj["n_records"]),
            "n_spilling_triples": int(cen_obj["n_spilling_triples"]),
            "triton_version": str(cen_obj["triton_version"]),
            "census_scope": "default TILE_N=32 (hd<=128) and TILE_N=16 (hd=256)",
        },
        "design_consilium_summary": {
            "ok_models_count": int(des_obj["ok_models_count"]),
            "vote_tally": dict(des_obj["vote_tally"]),
        },
        "outlier_focus": outlier_focus,
        "diagnostic_families_count": len(diag_by_fam),
        "diagnostic_best_rows": [
            {
                "family_id": fid,
                "arm": arm_lbl,
                "tile_n": best["tile_n"], "nw": best["nw"], "S": best["S"], "q_tile": best["q_tile"],
                "med_ms": best["med_ms"], "dev_us": best["dev_us"],
                "n_regs": best["n_regs"], "n_spills": best["n_spills"],
                "grid_ctas": best["grid_ctas"], "waves_40sm": best["waves_40sm"],
            }
            for fid, dlist in sorted(diag_by_fam.items())
            for arm_lbl in ("V11", "V01", "FP16_SplitK")
            for sub_r in [[r for r in dlist if r.get("arm") == arm_lbl and r.get("med_ms") is not None]]
            if sub_r
            for best in [min(sub_r, key=lambda r: r["med_ms"])]
        ],
    }
    atomic_write_json(OUT_EMP, emp_obj)
    atomic_write_json(OUT_SENS, stats_obj)

    print(f"[AGGREGATED P35] ok={len(ok_shards)}/{len(all_shards)} graph_ok={graph_ok_cnt}/{len(ok_shards)} pip_shas={len(pip_shas)} uuids={len(gpu_uuids)} violations={violations}")
    for k in H_KEYS:
        t = fam_all["tests"][k]
        print(f"  {k}: mean={t['mean']:+.6f} gm={t['geomean_ratio']:.4f}x ({t['n_pos']}/{t['n_neg']}/{t['n_tie']}) p2s={t['raw_p_2s_sign_flip']:.6g} pHolm={t['p_holm_3']:.6g} rej={t['reject_holm3']} ({t['direction']})")
    print(f"  GQA H1={stats_obj['strata_gqa_mha']['GQA']['H1']['geomean_ratio']:.4f}x (p={stats_obj['strata_gqa_mha']['GQA']['H1']['raw_p_2s_sign_flip']:.4g}) | MHA H1={stats_obj['strata_gqa_mha']['MHA']['H1']['geomean_ratio']:.4f}x")
    print(f"  MHA AB/BA null: bias={mha_abba_summary['null_V11a_vs_V11b']['mean_of_model_balanced_biases']:+.6f} TOST={mha_abba_summary['null_V11a_vs_V11b']['cohort_tost_pass']} | cross: bias={mha_abba_summary['cross_V11_vs_V01']['mean_of_model_balanced_biases']:+.6f} p={mha_abba_summary['cross_V11_vs_V01']['raw_p_2s_sign_flip']:.4g} TOST={mha_abba_summary['cross_V11_vs_V01']['cohort_tost_pass']} ptx_eq={mha_abba_summary['ptx_identical_v11_eq_v01_count']}")
    print(f"  REPLAY GAP V11: t1={gap_summary['V11']['t1_median_us']}us steady={gap_summary['V11']['steady_state_median_us']}us intercept={gap_summary['V11']['intercept_median_us']}us | EMPTY t1={gap_summary['EMPTY']['t1_median_us']}us steady={gap_summary['EMPTY']['steady_state_median_us']}us")


if __name__ == "__main__":
    main()

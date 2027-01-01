#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p36_04_aggregate.py`

Aggregates all 24 `Tesla T4` shards for **OMRI Preprint #36
(`OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV`, target `OMRI v1.3.6`)**:
  - Locked `I_3` `Holm(3)` (`H1` matched `TILE_N=16/32`, `H2` matched `S=16/32`, `H3` held-out
    joint-grid `V11_best / FP16_best` over common both-arm `0`-spill mask), exact `2^G` sign-flip,
    exact Wilcoxon, exact binomial sign test, `10,000 BCa 95% CI`, leave-one-model-out (`LOLO`).
  - Pre-declared sensitivities: strict `n_regs < 255` mask, arm-own `0`-spill mask, reverse-fold
    `H3`, arm-specific (`V11`-only / `FP16`-only) `H1` & `H2`, and `GQA`/`MHA` strata.
  - Controlled `Block B` timing-gap & `G=2` reversal lab aggregation: SM clock pre/post warm-spin,
    `throttle_hex`, affine `1/2/5/10/20x` OLS (`a`, `b`, `R^2`, `resid`), `64 MiB` cold-vs-warm L2,
    Chrome-trace leaf `stage1`/`stage2`/`wall_span`/`gap_us`, `ev_prof_on` vs `ev_prof_off`, and
    isolated vs ABBA-interleaved `V11_p34 / FP16_p33`.
  - Secondary `Block C` `E2E-16 K=2048` on select-locked joint-grid winners + `#35` parity controls.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
from typing import Any, Dict, List, Sequence

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omri.config import atomic_write_json  # noqa: E402
from omri.instruments.int4_tilen_splitk_g2rev_mri import (  # noqa: E402
    FROZEN_P33_MODULE_SHA256,
    FROZEN_P34_MODULE_SHA256,
    FROZEN_P35_MODULE_SHA256,
    TILEN_SPLITK_BASE_SEED,
    TILEN_SPLITK_HOLM3_KEYS,
    verify_tilen_splitk_holm3_contrast_matrix_rank,
)

S3 = REPO / "results" / "sprint3_live"
SHARD_DIR = S3 / "_paper36_shards"
PRESPEC_PATH = S3 / "omri_paper36_prespec.json"
PREREG_RC = S3 / "omri_paper36_prereg_zenodo_receipt.json"
DESIGN_PATH = S3 / "omri_paper36_design_consilium.json"
CENSUS_PATH = S3 / "omri_paper36_t4_synth_census.json"
P33_MOD = REPO / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
P34_MOD = REPO / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"
P35_MOD = REPO / "omri" / "instruments" / "int4_gqa_warpsweep_orderctrl_mri.py"
P36_MOD = REPO / "omri" / "instruments" / "int4_tilen_splitk_g2rev_mri.py"
OUT_PIP = S3 / "omri_paper36_pip_freeze.txt"
OUT_EMP = S3 / "omri_paper36_empirical.json"
OUT_SENS = S3 / "omri_paper36_sensitivity_and_stats.json"
H_KEYS = list(TILEN_SPLITK_HOLM3_KEYS)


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
    r_lo = ranks[:-1]
    r_hi = float(ranks[-1])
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


def _bca_ci(vals: Sequence[float], n_boot: int = 10000, seed: int = TILEN_SPLITK_BASE_SEED, alpha: float = 0.05) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    if n < 2:
        return {"mean": round(float(np.mean(a)) if n else 0.0, 6), "ci_bca": [None, None], "n_boot": 0}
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


def _summarize(vals: Sequence[float], do_lolo: bool = True, seed: int = TILEN_SPLITK_BASE_SEED) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.mean(a))
    sd_v = float(np.std(a, ddof=1)) if a.size > 1 else 0.0
    p2s, k2, den, mth = _exact_sign_flip_2s(a)
    np_ = int(np.sum(a > 1e-15))
    nn_ = int(np.sum(a < -1e-15))
    nt_ = int(a.size - np_ - nn_)
    lolo_ok = 0
    lolo_ps: List[float] = []
    if do_lolo and a.size >= 4:
        for i in range(a.size):
            sub = np.delete(a, i)
            ps, _, _, _ = _exact_sign_flip_2s(sub)
            lolo_ps.append(ps)
            if ps <= 0.05:
                lolo_ok += 1
    return {
        "G": int(a.size),
        "mean": round(mean_v, 6),
        "geomean_ratio": round(math.exp(mean_v), 4),
        "median": round(float(np.median(a)), 6),
        "sd": round(sd_v, 6),
        "cohens_dz": round(mean_v / sd_v, 4) if sd_v > 0 else 0.0,
        "n_pos": np_, "n_neg": nn_, "n_tie": nt_,
        "sign_test_p_2s": _exact_binom_2s(np_, nn_),
        "wilcoxon_exact_p_2s": _exact_wilcoxon_2s(a),
        "raw_p_2s_sign_flip": p2s,
        "k_2s": k2, "denom": den, "method": mth,
        "bca_95_ci": _bca_ci(a, seed=seed),
        "lolo_p_le_005": f"{lolo_ok}/{a.size}" if do_lolo else None,
        "lolo_max_p_2s": float(f"{max(lolo_ps):.6e}") if lolo_ps else None,
    }


def _med(xs: Sequence[float]) -> Optional[float]:
    vs = [float(x) for x in xs if x is not None]
    return round(float(np.median(vs)), 3) if vs else None


def _mean(xs: Sequence[float]) -> Optional[float]:
    vs = [float(x) for x in xs if x is not None]
    return round(float(np.mean(vs)), 3) if vs else None


def main() -> None:
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    rc = json.loads(PREREG_RC.read_text("utf-8"))
    dc = json.loads(DESIGN_PATH.read_text("utf-8"))
    cen = json.loads(CENSUS_PATH.read_text("utf-8"))

    p33_sha = hashlib.sha256(P33_MOD.read_bytes()).hexdigest()
    p34_sha = hashlib.sha256(P34_MOD.read_bytes()).hexdigest()
    p35_sha = hashlib.sha256(P35_MOD.read_bytes()).hexdigest()
    p36_sha = hashlib.sha256(P36_MOD.read_bytes()).hexdigest()
    assert p33_sha == FROZEN_P33_MODULE_SHA256 == rc["frozen_p33_sha256"]
    assert p34_sha == FROZEN_P34_MODULE_SHA256 == rc["frozen_p34_sha256"]
    assert p35_sha == FROZEN_P35_MODULE_SHA256 == rc["frozen_p35_sha256"]
    assert p36_sha == rc["module_sha256"]

    shard_files = sorted(SHARD_DIR.glob("*.json"))
    raw_shards = [json.loads(p.read_text("utf-8")) for p in shard_files]
    ok_shards = sorted([s for s in raw_shards if s.get("status") == "OK"], key=lambda x: x["family_id"])
    assert len(ok_shards) == 24, f"Expected 24 OK shards, got {len(ok_shards)}"

    pip_txt = ok_shards[0]["pip_freeze_lf"].replace("\r\n", "\n")
    OUT_PIP.write_bytes(pip_txt.encode("utf-8"))
    pip_lf_sha = hashlib.sha256(OUT_PIP.read_bytes()).hexdigest()
    uniq_pip = sorted({s["pip_freeze_lines_sha256"] for s in ok_shards})
    uniq_uuids = sorted({s["gpu_uuid"] for s in ok_shards})
    violations = sum(1 for s in ok_shards if s["shard_launch_utc"] <= str(rc["published_utc"]))
    tx_fails = sum(1 for s in ok_shards if not s["block_a_iso_k8192"]["k_transpose_bitexact"])
    byte_fails = sum(1 for s in ok_shards if not s["block_a_iso_k8192"]["bytes_tol0_verified"])
    max_spills = max(int(mt["n_spills"] or 0) for s in ok_shards for mt in s["block_a_iso_k8192"]["kernel_meta"].values())

    # Compact empirical payload (keep full raw_latencies_ms, block_orders, kernel_meta, Block B & C!)
    emp_shards = []
    for s in ok_shards:
        cs = {k: v for k, v in s.items() if k != "pip_freeze_lf"}
        emp_shards.append(cs)

    emp = {
        "suite": "OMRI Preprint #36 Empirical Dataset (OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV)",
        "version": "1.3.6",
        "prereg_zenodo_doi": rc["doi"],
        "prereg_published_utc": rc["published_utc"],
        "prespec_sha256": hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest(),
        "frozen_p33_sha256": p33_sha,
        "frozen_p34_sha256": p34_sha,
        "frozen_p35_sha256": p35_sha,
        "prereg_p36_sha256": p36_sha,
        "n_total_shards": len(raw_shards),
        "n_ok": len(ok_shards),
        "n_unique_gpu_uuids": len(uniq_uuids),
        "unique_pip_freeze_lines_sha256": uniq_pip,
        "pip_freeze_file_lf_sha256": pip_lf_sha,
        "prereg_timestamp_violations": violations,
        "min_shard_launch_utc": min(s["shard_launch_utc"] for s in ok_shards),
        "max_shard_launch_utc": max(s["shard_launch_utc"] for s in ok_shards),
        "elapsed_sec_min_max": [round(min(s["elapsed_sec"] for s in ok_shards), 2), round(max(s["elapsed_sec"] for s in ok_shards), 2)],
        "peak_vram_gib_min_max": [round(min(s["peak_vram_gib"] for s in ok_shards), 2), round(max(s["peak_vram_gib"] for s in ok_shards), 2)],
        "byte_tol0_mismatches": byte_fails,
        "k_transpose_bitexact_fails": tx_fails,
        "max_spills_confirmatory": max_spills,
        "block_c_completed_count": sum(1 for s in ok_shards if s["block_c_e2e16_k2048"].get("completed")),
        "block_c_graph_ok_count": sum(1 for s in ok_shards if s["block_c_e2e16_k2048"].get("graph_capture_ok")),
        "shards": emp_shards,
    }
    atomic_write_json(OUT_EMP, emp)

    # Primary I_3 Holm(3)
    tests_out: Dict[str, Any] = {}
    raw_ps: List[float] = []
    for k in H_KEYS:
        vals = [float(s[k]) for s in ok_shards]
        sm = _summarize(vals, do_lolo=True)
        tests_out[k] = sm
        raw_ps.append(sm["raw_p_2s_sign_flip"])
    holm_ps = _holm(raw_ps)
    n_rej = 0
    for idx, k in enumerate(H_KEYS):
        pb = min(1.0, 3.0 * raw_ps[idx])
        tests_out[k]["p_holm_3"] = holm_ps[idx]
        tests_out[k]["p_bonf_3"] = pb
        tests_out[k]["reject_holm3"] = bool(holm_ps[idx] <= 0.05)
        tests_out[k]["reject_bonf3"] = bool(pb <= 0.05)
        if holm_ps[idx] <= 0.05:
            n_rej += 1

    # Arm-specific H1/H2 (V11-only vs FP16-only) & TNxS interaction!
    arm_h1_v11 = [float(s["block_a_iso_k8192"]["h1_matched_tilen"]["v11_mean_log"]) for s in ok_shards]
    arm_h1_fp16 = [float(s["block_a_iso_k8192"]["h1_matched_tilen"]["fp16_mean_log"]) for s in ok_shards]
    arm_h2_v11 = [float(s["block_a_iso_k8192"]["h2_matched_S"]["v11_mean_log"]) for s in ok_shards]
    arm_h2_fp16 = [float(s["block_a_iso_k8192"]["h2_matched_S"]["fp16_mean_log"]) for s in ok_shards]

    # Strict n_regs < 255 sensitivity
    lt255_h1 = [float(s["block_a_iso_k8192"]["strict_lt255"]["h1"]["pooled_mean_log"]) for s in ok_shards if s["block_a_iso_k8192"]["strict_lt255"]["h1"]["defined"]]
    lt255_h2 = [float(s["block_a_iso_k8192"]["strict_lt255"]["h2"]["pooled_mean_log"]) for s in ok_shards if s["block_a_iso_k8192"]["strict_lt255"]["h2"]["defined"]]
    lt255_h3 = [float(s["block_a_iso_k8192"]["strict_lt255"]["H3_log"]) for s in ok_shards]
    own_h3 = [float(s["block_a_iso_k8192"]["arm_own"]["H3_log"]) for s in ok_shards]
    rev_h3 = [float(s["block_a_iso_k8192"]["H3_revfold_log"]) for s in ok_shards]

    # GQA / MHA strata + G-level breakdown (for G=2 reversal!)
    strata: Dict[str, Any] = {}
    for grp in ("GQA", "MHA"):
        sub = [s for s in ok_shards if s["attn_group"] == grp]
        strata[grp] = {
            "n": len(sub),
            "H1": _summarize([float(s[H_KEYS[0]]) for s in sub], do_lolo=False),
            "H2": _summarize([float(s[H_KEYS[1]]) for s in sub], do_lolo=False),
            "H3": _summarize([float(s[H_KEYS[2]]) for s in sub], do_lolo=False),
        }
    strata["by_G"] = {}
    for gk, pred in (("G_eq_1_MHA", lambda g: g == 1), ("G_eq_2", lambda g: g == 2), ("G_ge_3", lambda g: g >= 3), ("G_ge_2_GQA", lambda g: g >= 2)):
        sub = [s for s in ok_shards if pred(int(s["group_size"]))]
        iso_ratios = [float(s["block_b_timing_gap_lab"]["isolated_vs_abba_p34_vs_p33"]["iso_log_ratio"]) for s in sub if s["block_b_timing_gap_lab"].get("isolated_vs_abba_p34_vs_p33")]
        abba_ratios = [float(s["block_b_timing_gap_lab"]["isolated_vs_abba_p34_vs_p33"]["abba_log_ratio"]) for s in sub if s["block_b_timing_gap_lab"].get("isolated_vs_abba_p34_vs_p33")]
        prof_ratios = []
        slope_ratios = []
        for s in sub:
            bt = s["block_b_timing_gap_lab"]["targets"]
            by_ak = s["block_b_timing_gap_lab"]["by_arm_key"]
            if "V11_p34" in bt and "FP16_p33" in bt:
                vp = by_ak[bt["V11_p34"]]["profiler"]["leaf"]["sum_device_us_per_rep"]
                fp = by_ak[bt["FP16_p33"]]["profiler"]["leaf"]["sum_device_us_per_rep"]
                vs = by_ak[bt["V11_p34"]]["affine_fit"]["slope_b_us"]
                fs = by_ak[bt["FP16_p33"]]["affine_fit"]["slope_b_us"]
                if vp > 0 and fp > 0: prof_ratios.append(math.log(vp / fp))
                if vs > 0 and fs > 0: slope_ratios.append(math.log(vs / fs))
        strata["by_G"][gk] = {
            "n": len(sub),
            "H3_grid_best_geomean": round(math.exp(float(np.mean([float(s[H_KEYS[2]]) for s in sub]))), 4),
            "H3_grid_best_neg": sum(1 for s in sub if float(s[H_KEYS[2]]) < 0),
            "warm_iso_p34_p33_geomean": round(math.exp(float(np.mean(iso_ratios))), 4) if iso_ratios else None,
            "warm_iso_p34_p33_neg": sum(1 for x in iso_ratios if x < 0),
            "warm_abba_p34_p33_geomean": round(math.exp(float(np.mean(abba_ratios))), 4) if abba_ratios else None,
            "warm_slope_p34_p33_geomean": round(math.exp(float(np.mean(slope_ratios))), 4) if slope_ratios else None,
            "warm_slope_p34_p33_neg": sum(1 for x in slope_ratios if x < 0),
            "warm_prof_p34_p33_geomean": round(math.exp(float(np.mean(prof_ratios))), 4) if prof_ratios else None,
            "warm_prof_p34_p33_neg": sum(1 for x in prof_ratios if x < 0),
        }

    # Block B global timing-gap & clock-ramp summary
    clk_pre_spin = [s["block_a_iso_k8192"]["smi_pre_spin"].get("clock_sm_mhz") for s in ok_shards]
    clk_post_spin = [s["block_a_iso_k8192"]["smi_post_spin"].get("clock_sm_mhz") for s in ok_shards]
    clk_post_a = [s["block_a_iso_k8192"]["smi_post_block_a"].get("clock_sm_mhz") for s in ok_shards]
    thr_post_spin = sum(1 for s in ok_shards if s["block_a_iso_k8192"]["smi_post_spin"].get("throttled"))
    thr_post_a = sum(1 for s in ok_shards if s["block_a_iso_k8192"]["smi_post_block_a"].get("throttled"))

    def _agg_b(lbl: str) -> Dict[str, Any]:
        r2s, ints, slps, clds, wrms, dlts, sums, spns, gaps, eons, eoffs, clks, mems, on_off_ratios = [], [], [], [], [], [], [], [], [], [], [], [], [], []
        gap_detail, r2_detail = [], []
        for s in ok_shards:
            ak = s["block_b_timing_gap_lab"]["targets"].get(lbl)
            if not ak: continue
            e = s["block_b_timing_gap_lab"]["by_arm_key"][ak]
            r2_v = float(e["affine_fit"]["r2"])
            r2s.append(r2_v); ints.append(e["affine_fit"]["intercept_a_us"]); slps.append(e["affine_fit"]["slope_b_us"])
            r2_detail.append((r2_v, s["family_id"], ak, e["smi_pre"].get("clock_sm_mhz"), e["smi_post"].get("clock_sm_mhz")))
            clds.append(e["cold_l2_med_us"]); wrms.append(e["warm_l2_med_us"]); dlts.append(e["delta_cold_minus_warm_us"])
            lf = e["profiler"]["leaf"]
            gv = float(lf["gap_us_per_rep"])
            sums.append(lf["sum_device_us_per_rep"]); spns.append(lf["wall_span_us_per_rep"]); gaps.append(gv)
            gap_detail.append((gv, s["family_id"], ak, lf["stage1_us_per_rep"], lf["stage2_us_per_rep"], lf["wall_span_us_per_rep"]))
            eo, ef_ = float(e["profiler"]["ev_prof_on_us_per_rep"]), float(e["profiler"]["ev_prof_off_us_per_rep"])
            eons.append(eo); eoffs.append(ef_)
            if ef_ > 0: on_off_ratios.append(eo / ef_)
            clks.append(e["smi_pre"].get("clock_sm_mhz"))
            mems.append(e["smi_pre"].get("clock_mem_mhz"))
        gap_detail.sort(reverse=True)
        r2_detail.sort(key=lambda x: x[0])
        q25_d, q75_d = np.percentile(dlts, [25, 75]) if dlts else (None, None)
        return {
            "n": len(r2s),
            "affine_r2_min": round(min(r2s), 6) if r2s else None,
            "affine_r2_min_model": f"{r2_detail[0][1]} ({r2_detail[0][2]}, SM {r2_detail[0][3]}->{r2_detail[0][4]} MHz)" if r2_detail else None,
            "affine_r2_med": round(float(np.median(r2s)), 6) if r2s else None,
            "intercept_a_med_us": _med(ints), "slope_b_med_us": _med(slps),
            "cold_l2_med_us": _med(clds), "warm_l2_med_us": _med(wrms),
            "delta_cold_warm_med_us": _med(dlts),
            "delta_cold_warm_iqr_us": [round(float(q25_d), 2), round(float(q75_d), 2)] if q25_d is not None else None,
            "delta_cold_warm_min_max_us": [round(min(dlts), 2), round(max(dlts), 2)] if dlts else None,
            "leaf_sum_med_us": _med(sums), "leaf_wall_span_med_us": _med(spns), "leaf_gap_med_us": _med(gaps),
            "leaf_gap_max_us": round(max(gaps), 3) if gaps else None,
            "leaf_gap_max_model": f"{gap_detail[0][1]} ({gap_detail[0][2]}, s1={gap_detail[0][3]}, s2={gap_detail[0][4]}, span={gap_detail[0][5]})" if gap_detail else None,
            "ev_prof_on_med_us": _med(eons), "ev_prof_off_med_us": _med(eoffs),
            "ev_prof_on_over_off_med_ratio": round(float(np.median(on_off_ratios)), 3) if on_off_ratios else None,
            "ev_prof_ratio_of_marginal_medians": round(float(np.median(eons)) / float(np.median(eoffs)), 3) if (eons and eoffs and float(np.median(eoffs)) > 0) else None,
            "leaf_minus_ev_off_pct_med": round(float(np.median([(ls - eo_) / eo_ * 100.0 for ls, eo_ in zip(sums, eoffs) if eo_ > 0])), 2) if (sums and eoffs) else None,
            "clock_sm_med_mhz": _med(clks),
            "clock_sm_min_max_mhz": [min(x for x in clks if x is not None), max(x for x in clks if x is not None)] if any(x is not None for x in clks) else None,
            "clock_mem_min_max_mhz": [min(x for x in mems if x is not None), max(x for x in mems if x is not None)] if any(x is not None for x in mems) else None,
        }

    mems_a = [float(s["block_a_iso_k8192"][k]["clock_mem_mhz"]) for s in ok_shards for k in ("smi_pre_spin", "smi_post_spin", "smi_post_block_a") if s["block_a_iso_k8192"][k].get("clock_mem_mhz") is not None]
    th_spin_hex: Dict[str, int] = {}
    th_post_a_hex: Dict[str, int] = {}
    for s in ok_shards:
        hxs = str(s["block_a_iso_k8192"]["smi_post_spin"].get("throttle_hex"))
        hxa = str(s["block_a_iso_k8192"]["smi_post_block_a"].get("throttle_hex"))
        th_spin_hex[hxs] = th_spin_hex.get(hxs, 0) + 1
        th_post_a_hex[hxa] = th_post_a_hex.get(hxa, 0) + 1
    sr_all = [math.log(s["block_b_timing_gap_lab"]["by_arm_key"][s["block_b_timing_gap_lab"]["targets"]["V11_p34"]]["affine_fit"]["slope_b_us"] / s["block_b_timing_gap_lab"]["by_arm_key"][s["block_b_timing_gap_lab"]["targets"]["FP16_p33"]]["affine_fit"]["slope_b_us"]) for s in ok_shards]
    lr_all = [math.log(s["block_b_timing_gap_lab"]["by_arm_key"][s["block_b_timing_gap_lab"]["targets"]["V11_p34"]]["profiler"]["leaf"]["sum_device_us_per_rep"] / s["block_b_timing_gap_lab"]["by_arm_key"][s["block_b_timing_gap_lab"]["targets"]["FP16_p33"]]["profiler"]["leaf"]["sum_device_us_per_rep"]) for s in ok_shards]
    from collections import Counter
    census_by_arm = dict(sorted(Counter(r["arm"] for r in cen["records"]).items()))
    clks_a_arr = np.array([float(s["block_a_iso_k8192"]["smi_post_block_a"]["clock_sm_mhz"]) for s in ok_shards])
    h3s_arr = np.array([float(s[H_KEYS[2]]) for s in ok_shards])
    pearson_clk_h3 = round(float(np.corrcoef(clks_a_arr, h3s_arr)[0, 1]), 3)
    # Full R3-traceable raw-shard audit summaries (derived strictly from empirical.json)
    all_gaps_96 = sorted(
        (float(s["block_b_timing_gap_lab"]["by_arm_key"][s["block_b_timing_gap_lab"]["targets"][t]]["profiler"]["leaf"]["gap_us_per_rep"]), s["family_id"], t)
        for s in ok_shards for t in ("V11_p34", "FP16_p33", "V11_best", "FP16_best")
    )
    all_r2_non_d3 = [
        float(s["block_b_timing_gap_lab"]["by_arm_key"][s["block_b_timing_gap_lab"]["targets"][t]]["affine_fit"]["r2"])
        for s in ok_shards if s["family_id"] != "danube3_4b_b"
        for t in ("V11_p34", "FP16_p33", "V11_best", "FP16_best")
    ]
    d3_s = next(s for s in ok_shards if s["family_id"] == "danube3_4b_b")
    d3_aff = d3_s["block_b_timing_gap_lab"]["by_arm_key"][d3_s["block_b_timing_gap_lab"]["targets"]["FP16_best"]]["affine_fit"]
    th_b48: Dict[str, int] = {}
    th_b96: Dict[str, int] = {}
    for s in ok_shards:
        bb_ = s["block_b_timing_gap_lab"]
        for t in ("V11_p34", "FP16_p33", "V11_best", "FP16_best"):
            hx = str(bb_["by_arm_key"][bb_["targets"][t]]["smi_pre"].get("throttle_hex"))
            th_b96[hx] = th_b96.get(hx, 0) + 1
            if t in ("V11_p34", "FP16_p33"):
                th_b48[hx] = th_b48.get(hx, 0) + 1
    spans_seq = sorted((s["shard_launch_utc"], s["shard_end_utc"], s["family_id"]) for s in ok_shards)
    seq_overlaps = sum(1 for i in range(len(spans_seq) - 1) if spans_seq[i][1] > spans_seq[i + 1][0])
    tb_cnt = sum(
        int(bool(s["block_a_iso_k8192"][ak].get("tie_break_applied")))
        for s in ok_shards for ak in ("heldout_v11_common", "heldout_fp16_common")
    )
    same_v11_p34 = sum(1 for s in ok_shards if s["block_a_iso_k8192"]["heldout_v11_common"]["best_cfg"] == s["p34_cfg_key"])
    gqa_h3_v = np.array([float(s[H_KEYS[2]]) for s in ok_shards if s["attn_group"] == "GQA"])
    mha_h3_v = np.array([float(s[H_KEYS[2]]) for s in ok_shards if s["attn_group"] == "MHA"])
    pleias_s = next(s for s in ok_shards if s["family_id"] == "pleias_3b_prev")
    raw_audit_extra = {
        "sequential_timestamp_overlaps": seq_overlaps,
        "tie_breaks_applied_out_of_48": f"{tb_cnt}/48",
        "block_a_mem_clock_snapshot_count": len(mems_a),
        "block_b_throttle_p34_p33_n48": th_b48,
        "block_b_throttle_all4_n96": th_b96,
        "all_96_gaps_le_1p702_us_count": sum(1 for g, _, _ in all_gaps_96 if g <= 1.702),
        "all_96_gaps_ge_80_us_count": sum(1 for g, _, _ in all_gaps_96 if g >= 80.0),
        "all_96_gap_top2_us": [all_gaps_96[-1][0], all_gaps_96[-2][0]],
        "non_danube3_23_models_r2_min": round(min(all_r2_non_d3), 6),
        "danube3_fp16_best_10x_resid_us": d3_aff["residuals_us"][3],
        "v11_best_equals_p34_cfg_count": f"{same_v11_p34}/24",
        "h3_gqa_med_iqr": [round(float(np.median(gqa_h3_v)), 4), [round(float(x), 4) for x in np.percentile(gqa_h3_v, [25, 75])]],
        "h3_mha_med_iqr": [round(float(np.median(mha_h3_v)), 4), [round(float(x), 4) for x in np.percentile(mha_h3_v, [25, 75])]],
        "pleias_strict_lt255_audit": {
            "removed_cells": sorted(set(pleias_s["common_0spill_cfgs"]) - set(pleias_s["common_lt255_cfgs"])),
            "h1_0spill_pairs": pleias_s["block_a_iso_k8192"]["h1_matched_tilen"]["pair_labels"],
            "h1_lt255_pairs": pleias_s["block_a_iso_k8192"]["strict_lt255"]["h1"]["pair_labels"],
            "h2_0spill_pairs": pleias_s["block_a_iso_k8192"]["h2_matched_S"]["pair_labels"],
            "h2_lt255_pairs": pleias_s["block_a_iso_k8192"]["strict_lt255"]["h2"]["pair_labels"],
        },
        "models_with_any_reg255_common_cell": [s["family_id"] for s in ok_shards if s["common_0spill_cfgs"] != s["common_lt255_cfgs"]],
    }

    # Block B per-model for G=2 sentinels (eurollm, sarvam, falcon3, gemma2)
    g2_rows = []
    for s in [x for x in ok_shards if int(x["group_size"]) == 2]:
        bt = s["block_b_timing_gap_lab"]["targets"]
        by_ak = s["block_b_timing_gap_lab"]["by_arm_key"]
        vk, fk = bt["V11_p34"], bt["FP16_p33"]
        ev, ef = by_ak[vk], by_ak[fk]
        g2_rows.append({
            "family_id": s["family_id"], "hd": s["hd"],
            "smi_pre_spin_mhz": s["block_a_iso_k8192"]["smi_pre_spin"].get("clock_sm_mhz"),
            "smi_post_spin_mhz": s["block_a_iso_k8192"]["smi_post_spin"].get("clock_sm_mhz"),
            "smi_post_a_mhz": s["block_a_iso_k8192"]["smi_post_block_a"].get("clock_sm_mhz"),
            "v11_slope_us": ev["affine_fit"]["slope_b_us"], "v11_r2": ev["affine_fit"]["r2"],
            "v11_leaf_sum_us": ev["profiler"]["leaf"]["sum_device_us_per_rep"],
            "v11_gap_us": ev["profiler"]["leaf"]["gap_us_per_rep"],
            "v11_cold_warm_delta_us": ev["delta_cold_minus_warm_us"],
            "fp16_slope_us": ef["affine_fit"]["slope_b_us"], "fp16_leaf_sum_us": ef["profiler"]["leaf"]["sum_device_us_per_rep"],
            "v11_over_fp16_slope": round(ev["affine_fit"]["slope_b_us"] / ef["affine_fit"]["slope_b_us"], 4),
            "v11_over_fp16_prof": round(ev["profiler"]["leaf"]["sum_device_us_per_rep"] / ef["profiler"]["leaf"]["sum_device_us_per_rep"], 4),
            "iso_log": s["block_b_timing_gap_lab"]["isolated_vs_abba_p34_vs_p33"]["iso_log_ratio"],
            "abba_log": s["block_b_timing_gap_lab"]["isolated_vs_abba_p34_vs_p33"]["abba_log_ratio"],
            "clock_b_mhz": ev["smi_pre"].get("clock_sm_mhz"),
        })

    # Selected winner config frequency tallies
    v11_win_counts: Dict[str, int] = {}
    fp16_win_counts: Dict[str, int] = {}
    for s in ok_shards:
        vc = s["block_a_iso_k8192"]["heldout_v11_common"]["best_cfg"]
        fc = s["block_a_iso_k8192"]["heldout_fp16_common"]["best_cfg"]
        v11_win_counts[vc] = v11_win_counts.get(vc, 0) + 1
        fp16_win_counts[fc] = fp16_win_counts.get(fc, 0) + 1

    # Block C secondary E2E-16 summary
    c_done = [s for s in ok_shards if s["block_c_e2e16_k2048"].get("completed")]
    e2e_best_sum = _summarize([float(s["block_c_e2e16_k2048"]["e2e_grid_best_eval_log"]) for s in c_done], do_lolo=True) if c_done else None
    e2e_p34_sum = _summarize([float(s["block_c_e2e16_k2048"]["e2e_p34_over_p33_med_log"]) for s in c_done], do_lolo=True) if c_done else None

    sens = {
        "suite": "OMRI Preprint #36 Sensitivity & Confirmatory Statistics",
        "version": "1.3.6",
        "prereg_zenodo_doi": rc["doi"],
        "locked_prespec_contrast_rank_audit": verify_tilen_splitk_holm3_contrast_matrix_rank(),
        "design_consilium_summary": {"ok": dc["ok_models_count"], "tally": dc["vote_tally"], "winner": dc["winning_candidate"]},
        "census_summary": {"n_records": cen["n_records"], "n_spilling": cen["n_spilling"], "n_compile_fails": cen["n_compile_fails"], "n_reg255_boundary": cen["n_reg255_boundary"], "by_arm": census_by_arm, "triton_version": cen["triton_version"]},
        "primary_holm3_all_OK": {"n_rejected_holm3": n_rej, "tests": tests_out},
        "arm_specific_factors": {
            "H1_V11_only_tn16_over_tn32": _summarize(arm_h1_v11, do_lolo=False),
            "H1_FP16_only_tn16_over_tn32": _summarize(arm_h1_fp16, do_lolo=False),
            "H2_V11_only_s16_over_s32": _summarize(arm_h2_v11, do_lolo=False),
            "H2_FP16_only_s16_over_s32": _summarize(arm_h2_fp16, do_lolo=False),
        },
        "sensitivities": {
            "strict_n_regs_lt_255": {
                "H1": _summarize(lt255_h1, do_lolo=False),
                "H2": _summarize(lt255_h2, do_lolo=False),
                "H3": _summarize(lt255_h3, do_lolo=True),
            },
            "arm_own_0spill_H3": _summarize(own_h3, do_lolo=True),
            "reverse_fold_H3": _summarize(rev_h3, do_lolo=True),
        },
        "selected_winner_counts": {
            "V11_common": dict(sorted(v11_win_counts.items(), key=lambda kv: -kv[1])),
            "FP16_common": dict(sorted(fp16_win_counts.items(), key=lambda kv: -kv[1])),
        },
        "strata_gqa_mha": strata,
        "block_b_summary": {
            "clock_sm_pre_spin_med_mhz": _med(clk_pre_spin),
            "clock_sm_pre_spin_min_max_mhz": [min(x for x in clk_pre_spin if x is not None), max(x for x in clk_pre_spin if x is not None)],
            "clock_sm_post_spin_med_mhz": _med(clk_post_spin),
            "clock_sm_post_spin_min_max_mhz": [min(x for x in clk_post_spin if x is not None), max(x for x in clk_post_spin if x is not None)],
            "clock_sm_post_a_med_mhz": _med(clk_post_a),
            "clock_sm_post_a_min_max_mhz": [min(x for x in clk_post_a if x is not None), max(x for x in clk_post_a if x is not None)],
            "clock_mem_block_a_min_max_mhz": [min(mems_a), max(mems_a)],
            "throttled_post_spin_count": thr_post_spin,
            "throttled_post_spin_hex_counts": th_spin_hex,
            "throttled_post_a_count": thr_post_a,
            "throttled_post_a_hex_counts": th_post_a_hex,
            "all_24_p34_over_p33_slope_geomean": round(math.exp(float(np.mean(sr_all))), 4),
            "all_24_p34_over_p33_leaf_geomean": round(math.exp(float(np.mean(lr_all))), 4),
            "descriptive_pearson_r_post_a_sm_vs_h3": pearson_clk_h3,
            "raw_shard_audit_extra": raw_audit_extra,
            "V11_p34": _agg_b("V11_p34"),
            "FP16_p33": _agg_b("FP16_p33"),
            "V11_best": _agg_b("V11_best"),
            "FP16_best": _agg_b("FP16_best"),
            "g2_sentinels": g2_rows,
        },
        "block_c_e2e16_secondary": {"completed": len(c_done), "grid_best_eval": e2e_best_sum, "p34_over_p33_med": e2e_p34_sum},
    }
    atomic_write_json(OUT_SENS, sens)
    print(
        f"[AGG P36 DONE] ok={len(ok_shards)}/24 | H1={tests_out[H_KEYS[0]]['geomean_ratio']:.4f}x(pH={tests_out[H_KEYS[0]]['p_holm_3']:.6g}) "
        f"| H2={tests_out[H_KEYS[1]]['geomean_ratio']:.4f}x(pH={tests_out[H_KEYS[1]]['p_holm_3']:.6g}) "
        f"| H3={tests_out[H_KEYS[2]]['geomean_ratio']:.4f}x(pH={tests_out[H_KEYS[2]]['p_holm_3']:.6g}) "
        f"| {n_rej}/3 Holm | clk={_med(clk_pre_spin)}->{_med(clk_post_a)}MHz"
    )


if __name__ == "__main__":
    main()

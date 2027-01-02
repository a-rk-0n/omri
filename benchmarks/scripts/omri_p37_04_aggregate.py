#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p37_04_aggregate.py`

Aggregates all 24 `Tesla T4` hardware-locked `-lgc` shards for **OMRI Preprint #37
(`OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER`, target `OMRI v1.3.8`)**:
  - Primary rank-3 `I_3` `Holm(3)` (`H1` diff SM elasticity, `H2` log-freq curvature kappa,
    `H3` `E2E-16 K=2048` clock-shift DiD), exact `2^24` sign-flip, exact Wilcoxon, exact sign,
    `10,000 BCa 95% CI`, `LOLO`.
  - Pre-registered sensitivities: `unique_shape_configs` (`2^14` anti-pseudoreplication!),
    `drop_non_pow2_hd` (`2^22`), `GQA` vs `MHA` & per-`G` roofline decomposition (`alpha + beta/f`),
    `asc` vs `desc` clock order, historical `#35` `p34/p33` parity differential elasticity.
  - `Block B`: paired `ev_on/ev_off` across `n_rep ∈ {1,5,20,50}`, CUPTI amortization fits,
    locked `1200 MHz` `1/2/5/10/20x` affine linearity (`danube3` check!), descriptive `1590 MHz`.
  - `Block C`: `E2E-16 K=2048` at `585` vs `1200 MHz` + attenuation ratio vs Iso DiD.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omri.config import atomic_write_json  # noqa: E402
from omri.instruments.int4_lgc_clocklock_causal_mri import (  # noqa: E402
    FROZEN_P33_MODULE_SHA256,
    FROZEN_P34_MODULE_SHA256,
    FROZEN_P35_MODULE_SHA256,
    FROZEN_P36_MODULE_SHA256,
    FROZEN_P36_VERIFIER_SHA256,
    LGC_CLOCKLOCK_BASE_SEED,
    LGC_CLOCKLOCK_HOLM3_KEYS,
    PROFILER_AMORT_N_REPS,
    is_zero_throttle_hex,
    verify_lgc_clocklock_holm3_contrast_matrix_rank,
)

S3 = REPO / "results" / "sprint3_live"
SHARD_DIR = S3 / "_paper37_shards"
PRESPEC_PATH = S3 / "omri_paper37_prespec.json"
PREREG_RC = S3 / "omri_paper37_prereg_zenodo_receipt.json"
DESIGN_PATH = S3 / "omri_paper37_design_consilium.json"
P33_MOD = REPO / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
P34_MOD = REPO / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"
P35_MOD = REPO / "omri" / "instruments" / "int4_gqa_warpsweep_orderctrl_mri.py"
P36_MOD = REPO / "omri" / "instruments" / "int4_tilen_splitk_g2rev_mri.py"
P36_VER = REPO / "scripts" / "verify_paper36_numbers.py"
P37_MOD = REPO / "omri" / "instruments" / "int4_lgc_clocklock_causal_mri.py"
OUT_PIP = S3 / "omri_paper37_pip_freeze.txt"
OUT_EMP = S3 / "omri_paper37_empirical.json"
OUT_SENS = S3 / "omri_paper37_sensitivity_and_stats.json"
H_KEYS = list(LGC_CLOCKLOCK_HOLM3_KEYS)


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


def _bca_ci(vals: Sequence[float], n_boot: int = 10000, seed: int = LGC_CLOCKLOCK_BASE_SEED, alpha: float = 0.05) -> Dict[str, Any]:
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


def _summarize(vals: Sequence[float], do_lolo: bool = True, seed: int = LGC_CLOCKLOCK_BASE_SEED) -> Dict[str, Any]:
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
    return round(float(np.median(vs)), 4) if vs else None


def main() -> None:
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    rc = json.loads(PREREG_RC.read_text("utf-8"))
    dc = json.loads(DESIGN_PATH.read_text("utf-8"))

    shas = {
        "p33": hashlib.sha256(P33_MOD.read_bytes()).hexdigest(),
        "p34": hashlib.sha256(P34_MOD.read_bytes()).hexdigest(),
        "p35": hashlib.sha256(P35_MOD.read_bytes()).hexdigest(),
        "p36": hashlib.sha256(P36_MOD.read_bytes()).hexdigest(),
        "p36v": hashlib.sha256(P36_VER.read_bytes()).hexdigest(),
        "p37": hashlib.sha256(P37_MOD.read_bytes()).hexdigest(),
    }
    assert shas["p33"] == FROZEN_P33_MODULE_SHA256 == rc["frozen_p33_sha256"]
    assert shas["p34"] == FROZEN_P34_MODULE_SHA256 == rc["frozen_p34_sha256"]
    assert shas["p35"] == FROZEN_P35_MODULE_SHA256 == rc["frozen_p35_sha256"]
    assert shas["p36"] == FROZEN_P36_MODULE_SHA256 == rc["frozen_p36_sha256"]
    assert shas["p36v"] == FROZEN_P36_VERIFIER_SHA256 == rc["frozen_p36_verifier_sha256"]
    assert shas["p37"] == rc["module_sha256"]

    shard_files = sorted(SHARD_DIR.glob("*.json"))
    raw_shards = [json.loads(p.read_text("utf-8")) for p in shard_files]
    ok_shards = sorted([s for s in raw_shards if s.get("status") == "OK"], key=lambda x: x["family_id"])
    assert len(ok_shards) == 24, f"Expected 24 OK shards, got {len(ok_shards)}"

    pip_txt = ok_shards[0]["pip_freeze_lf"].replace("\r\n", "\n")
    OUT_PIP.write_bytes(pip_txt.encode("utf-8"))
    pip_lf_sha = hashlib.sha256(OUT_PIP.read_bytes()).hexdigest()
    pip_line_shas = sorted({s["pip_freeze_lines_sha256"] for s in ok_shards})

    clean_shards = []
    prereg_viol = 0
    byte_mm = 0
    tx_fails = 0
    max_spills = 0
    rgc_nz = 0
    tot_retries_a = 0
    tot_poll_bad_a = 0
    tot_retries_c = 0
    tot_poll_bad_c = 0
    for s in ok_shards:
        cs = {k: v for k, v in s.items() if k != "pip_freeze_lf"}
        clean_shards.append(cs)
        if str(cs["shard_launch_utc"]) <= str(rc["published_utc"]):
            prereg_viol += 1
        ba = cs["block_a_lgc_iso_k8192"]
        if not ba.get("bytes_tol0_verified"):
            byte_mm += 1
        if not ba.get("k_transpose_bitexact"):
            tx_fails += 1
        for mt in ba["kernel_meta"].values():
            max_spills = max(max_spills, int(mt.get("n_spills") or 0))
        if int(cs.get("rgc_rc", -1)) != 0:
            rgc_nz += 1
        for fc in ba["by_clock_mhz"].values():
            tot_retries_a += int(fc.get("n_retries", 0))
            tot_poll_bad_a += int((fc.get("poller") or {}).get("n_bad", 0))
        for fc in cs["block_c_e2e16_k2048"]["by_clock_mhz"].values():
            tot_retries_c += int(fc.get("n_retries", 0))
            tot_poll_bad_c += int((fc.get("poller") or {}).get("n_bad", 0))

    emp = {
        "suite": "OMRI Preprint #37 Empirical Dataset (OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER)",
        "version": "1.3.8",
        "prereg_zenodo_doi": rc["doi"],
        "prereg_published_utc": rc["published_utc"],
        "prespec_sha256": hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest(),
        "frozen_p33_sha256": shas["p33"],
        "frozen_p34_sha256": shas["p34"],
        "frozen_p35_sha256": shas["p35"],
        "frozen_p36_sha256": shas["p36"],
        "frozen_p36_verifier_sha256": shas["p36v"],
        "prereg_p37_sha256": shas["p37"],
        "n_total_shards": len(raw_shards),
        "n_ok": len(clean_shards),
        "n_unique_gpu_uuids": len({s["gpu_uuid"] for s in clean_shards}),
        "unique_pip_freeze_lines_sha256": pip_line_shas,
        "pip_freeze_file_lf_sha256": pip_lf_sha,
        "prereg_timestamp_violations": prereg_viol,
        "min_shard_launch_utc": min(s["shard_launch_utc"] for s in clean_shards),
        "max_shard_launch_utc": max(s["shard_launch_utc"] for s in clean_shards),
        "elapsed_sec_min_max": [min(s["elapsed_sec"] for s in clean_shards), max(s["elapsed_sec"] for s in clean_shards)],
        "peak_vram_gib_min_max": [min(s["peak_vram_gib"] for s in clean_shards), max(s["peak_vram_gib"] for s in clean_shards)],
        "byte_tol0_mismatches": byte_mm,
        "k_transpose_bitexact_fails": tx_fails,
        "max_spills_confirmatory": max_spills,
        "rgc_nonzero_count": rgc_nz,
        "clock_hygiene_totals": {
            "block_a_retries": tot_retries_a,
            "block_a_poller_bad_samples": tot_poll_bad_a,
            "block_c_retries": tot_retries_c,
            "block_c_poller_bad_samples": tot_poll_bad_c,
        },
        "block_c_completed_count": sum(1 for s in clean_shards if s["block_c_e2e16_k2048"].get("completed")),
        "block_c_graph_ok_count": sum(1 for s in clean_shards if s["block_c_e2e16_k2048"].get("graph_capture_ok")),
        "shards": clean_shards,
    }
    atomic_write_json(OUT_EMP, emp)

    # Primary I_3 Holm(3)
    raw_ps = []
    prim_tests: Dict[str, Any] = {}
    for k in H_KEYS:
        vals = [float(s[k]) for s in clean_shards]
        sm = _summarize(vals, do_lolo=True)
        prim_tests[k] = sm
        raw_ps.append(sm["raw_p_2s_sign_flip"])
    adjs = _holm(raw_ps)
    n_rej = 0
    for idx, k in enumerate(H_KEYS):
        prim_tests[k]["p_holm_3"] = adjs[idx]
        prim_tests[k]["p_bonf_3"] = min(1.0, 3.0 * raw_ps[idx])
        prim_tests[k]["reject_holm3"] = bool(adjs[idx] < 0.05)
        prim_tests[k]["reject_bonf3"] = bool(prim_tests[k]["p_bonf_3"] < 0.05)
        if prim_tests[k]["reject_holm3"]:
            n_rej += 1

    # Unique-shape-config sensitivity (anti-pseudoreplication!)
    by_shape: Dict[str, List[Dict[str, Any]]] = {}
    for s in clean_shards:
        sk = f"{s['hq']}_{s['hkv']}_{s['hd']}"
        by_shape.setdefault(sk, []).append(s)
    shape_tests = {}
    shape_raw_ps = []
    for k in H_KEYS:
        cvals = [float(np.mean([float(x[k]) for x in grp])) for _, grp in sorted(by_shape.items())]
        sm = _summarize(cvals, do_lolo=False)
        shape_tests[k] = sm
        shape_raw_ps.append(sm["raw_p_2s_sign_flip"])
    sh_adjs = _holm(shape_raw_ps)
    for idx, k in enumerate(H_KEYS):
        shape_tests[k]["p_holm_3"] = sh_adjs[idx]
        shape_tests[k]["reject_holm3"] = bool(sh_adjs[idx] < 0.05)

    # Drop non-pow2 hd (danube3, pleias)
    p2_shards = [s for s in clean_shards if (int(s["hd"]) & (int(s["hd"]) - 1)) == 0]
    np2_dropped = sorted(s["family_id"] for s in clean_shards if (int(s["hd"]) & (int(s["hd"]) - 1)) != 0)
    np2_tests = {}
    np2_ps = []
    for k in H_KEYS:
        sm = _summarize([float(s[k]) for s in p2_shards], do_lolo=False)
        np2_tests[k] = sm
        np2_ps.append(sm["raw_p_2s_sign_flip"])
    np2_adjs = _holm(np2_ps)
    for idx, k in enumerate(H_KEYS):
        np2_tests[k]["p_holm_3"] = np2_adjs[idx]

    # Stratifications: GQA vs MHA, per-G roofline, clock order
    gqa_sh = [s for s in clean_shards if s["attn_group"] == "GQA"]
    mha_sh = [s for s in clean_shards if s["attn_group"] == "MHA"]
    gqa_mha = {
        grp_name: {k: _summarize([float(s[k]) for s in grp_s], do_lolo=False) for k in H_KEYS}
        for grp_name, grp_s in (("GQA", gqa_sh), ("MHA", mha_sh))
    }
    by_g: Dict[str, Any] = {}
    for g_val in sorted({int(s["group_size"]) for s in clean_shards}):
        gs = [s for s in clean_shards if int(s["group_size"]) == g_val]
        by_g[str(g_val)] = {
            "n_models": len(gs),
            "r585_geomean": round(math.exp(float(np.mean([s["block_a_lgc_iso_k8192"]["by_clock_mhz"]["585"]["log_ratio_best"] for s in gs]))), 4),
            "r900_geomean": round(math.exp(float(np.mean([s["block_a_lgc_iso_k8192"]["by_clock_mhz"]["900"]["log_ratio_best"] for s in gs]))), 4),
            "r1200_geomean": round(math.exp(float(np.mean([s["block_a_lgc_iso_k8192"]["by_clock_mhz"]["1200"]["log_ratio_best"] for s in gs]))), 4),
            "h1_mean": round(float(np.mean([s[H_KEYS[0]] for s in gs])), 5),
            "h2_mean": round(float(np.mean([s[H_KEYS[1]] for s in gs])), 5),
            "h3_mean": round(float(np.mean([s[H_KEYS[2]] for s in gs])), 5),
            "v11_elast_med": _med([s["block_a_lgc_iso_k8192"]["roofline_v11_best"]["loglog_elasticity_ols"] for s in gs]),
            "fp16_elast_med": _med([s["block_a_lgc_iso_k8192"]["roofline_fp16_best"]["loglog_elasticity_ols"] for s in gs]),
            "v11_cmp_frac_1200_med": _med([s["block_a_lgc_iso_k8192"]["roofline_v11_best"]["raw_cmp_fraction_at_1200"] for s in gs]),
            "fp16_cmp_frac_1200_med": _med([s["block_a_lgc_iso_k8192"]["roofline_fp16_best"]["raw_cmp_fraction_at_1200"] for s in gs]),
            "v11_alpha_hbm_med_us": _med([s["block_a_lgc_iso_k8192"]["roofline_v11_best"]["alpha_hbm_floor_us"] for s in gs]),
            "fp16_alpha_hbm_med_us": _med([s["block_a_lgc_iso_k8192"]["roofline_fp16_best"]["alpha_hbm_floor_us"] for s in gs]),
            "v11_inv_r2_med": _med([s["block_a_lgc_iso_k8192"]["roofline_v11_best"]["r2_inverse_clock"] for s in gs]),
            "fp16_inv_r2_med": _med([s["block_a_lgc_iso_k8192"]["roofline_fp16_best"]["r2_inverse_clock"] for s in gs]),
            "ai_ratio_med": _med([s["block_a_lgc_iso_k8192"]["arithmetic_intensity"]["ai_ratio_int4_over_fp16"] for s in gs]),
        }

    asc_sh = [s for s in clean_shards if s["clock_order"] == "asc"]
    desc_sh = [s for s in clean_shards if s["clock_order"] == "desc"]
    ord_strat = {
        nm: {k: _summarize([float(s[k]) for s in grp], do_lolo=False) for k in H_KEYS}
        for nm, grp in (("asc", asc_sh), ("desc", desc_sh))
    }

    # Historical parity p34 vs p33
    par_h1 = [float(s["block_a_lgc_iso_k8192"]["parity_p34_p33_estimands"][H_KEYS[0]]) for s in clean_shards]
    par_h2 = [float(s["block_a_lgc_iso_k8192"]["parity_p34_p33_estimands"][H_KEYS[1]]) for s in clean_shards]

    # Iso crossover counts
    crossovers = []
    for s in clean_shards:
        bc = s["block_a_lgc_iso_k8192"]["by_clock_mhz"]
        r5 = math.exp(bc["585"]["log_ratio_best"])
        r12 = math.exp(bc["1200"]["log_ratio_best"])
        if (r5 > 1.0 and r12 < 1.0) or (r5 < 1.0 and r12 > 1.0):
            crossovers.append({"family_id": s["family_id"], "G": s["group_size"], "hd": s["hd"], "r585": round(r5, 4), "r900": round(math.exp(bc["900"]["log_ratio_best"]), 4), "r1200": round(r12, 4)})

    # Block B summary
    amort_by_role: Dict[str, Any] = {}
    for role in ("V11_best", "FP16_best"):
        by_n = {}
        fixed_b = []
        r2s = []
        aff_r2s = []
        for nr in PROFILER_AMORT_N_REPS:
            rats = []
            for s in clean_shards:
                ad = s["block_b_locked1200_profiler_lab"]["by_arm_key"][role]
                rats.append(float(ad["ev_on_med_us_by_n"][str(nr)]) / float(ad["ev_off_med_us_by_n"][str(nr)]))
            by_n[str(nr)] = {"median_on_over_off": _med(rats), "min": round(min(rats), 4), "max": round(max(rats), 4)}
        for s in clean_shards:
            ad = s["block_b_locked1200_profiler_lab"]["by_arm_key"][role]
            fixed_b.append(float(ad["amort_fit"]["fixed_overhead_b_us"]))
            r2s.append(float(ad["amort_fit"]["r2"]))
            aff_r2s.append(float(ad["affine_1200"]["r2"]))
        amort_by_role[role] = {
            "ev_on_over_off_by_n": by_n,
            "fixed_overhead_b_us_med": _med(fixed_b),
            "amort_r2_med": _med(r2s),
            "affine_1200_r2_med": _med(aff_r2s),
            "affine_1200_r2_min": round(min(aff_r2s), 6),
        }

    desc_1590_rows = [s["block_b_locked1200_profiler_lab"]["descriptive_1590_anchor"] for s in clean_shards]
    danube = next(s for s in clean_shards if s["family_id"] == "danube3_4b_b")
    dan_b = danube["block_b_locked1200_profiler_lab"]["by_arm_key"]
    dan_check = {
        "p36_unlocked_r2": 0.940807,
        "p36_unlocked_10x_resid_us": 1742.637,
        "p37_locked1200_by_arm": {ak: {"r2": ad["affine_1200"]["r2"], "intercept_a_us": ad["affine_1200"]["intercept_a_us"], "slope_b_us": ad["affine_1200"]["slope_b_us"], "residuals_us": ad["affine_1200"]["residuals_us"]} for ak, ad in dan_b.items()},
    }

    # Block C summary
    iso_dids = [float(s["block_a_lgc_iso_k8192"]["by_clock_mhz"]["1200"]["log_ratio_best"] - s["block_a_lgc_iso_k8192"]["by_clock_mhz"]["585"]["log_ratio_best"]) for s in clean_shards]
    e2e_dids = [float(s[H_KEYS[2]]) for s in clean_shards]
    e2e_r5 = [float(s["block_c_e2e16_k2048"]["by_clock_mhz"]["585"]["log_ratio_best"]) for s in clean_shards]
    e2e_r9 = [float(s["block_c_e2e16_k2048"]["by_clock_mhz"]["900"]["log_ratio_best"]) for s in clean_shards]
    d1200_e_rows = [s["block_c_e2e16_k2048"]["descriptive_1200_anchor"] for s in clean_shards]

    sens = {
        "suite": "OMRI Preprint #37 Sensitivity & Confirmatory Statistics",
        "version": "1.3.8",
        "prereg_zenodo_doi": rc["doi"],
        "locked_prespec_contrast_rank_audit": verify_lgc_clocklock_holm3_contrast_matrix_rank(),
        "design_consilium_summary": {"ok": dc["ok_models_count"], "tally": dc["vote_tally"], "winner": dc["winning_candidate"]},
        "order_balance": {"asc": len(asc_sh), "desc": len(desc_sh)},
        "primary_holm3_all_OK": {"n_rejected_holm3": n_rej, "tests": prim_tests},
        "sensitivity_unique_shape_configs": {
            "n_unique_shapes": len(by_shape),
            "shape_counts": {k: len(v) for k, v in sorted(by_shape.items())},
            "tests": shape_tests,
        },
        "sensitivity_drop_non_pow2_hd": {"G": len(p2_shards), "dropped_family_ids": np2_dropped, "tests": np2_tests},
        "stratification_gqa_vs_mha": gqa_mha,
        "roofline_by_G": by_g,
        "stratification_clock_order": ord_strat,
        "historical_p34_p33_parity_diff_elasticity": {
            "H1_parity": _summarize(par_h1, do_lolo=False),
            "H2_parity": _summarize(par_h2, do_lolo=False),
        },
        "iso_descriptive_by_clock_and_crossover": {
            "r585_geomean": round(math.exp(float(np.mean([s["block_a_lgc_iso_k8192"]["by_clock_mhz"]["585"]["log_ratio_best"] for s in clean_shards]))), 4),
            "r900_geomean": round(math.exp(float(np.mean([s["block_a_lgc_iso_k8192"]["by_clock_mhz"]["900"]["log_ratio_best"] for s in clean_shards]))), 4),
            "r1200_geomean": round(math.exp(float(np.mean([s["block_a_lgc_iso_k8192"]["by_clock_mhz"]["1200"]["log_ratio_best"] for s in clean_shards]))), 4),
            "n_sign_crossovers_585_to_1200": len(crossovers),
            "sign_crossovers": crossovers,
        },
        "block_b_summary": {
            "n_models": len(clean_shards),
            "amortization_by_arm_role": amort_by_role,
            "descriptive_1590_summary": {
                "excluded_from_confirmatory": True,
                "n_throttled_models": sum(1 for r in desc_1590_rows if r.get("any_throttled")),
                "achieved_sm_mhz_med": _med([r["achieved_sm_mhz_med"] for r in desc_1590_rows]),
                "ratio_v11_over_fp16_med": _med([r["ratio_v11_over_fp16"] for r in desc_1590_rows]),
                "throttle_hexes": sorted({h for r in desc_1590_rows for h in r.get("throttle_hexes", [])}),
            },
        },
        "danube3_locked1200_check": dan_check,
        "block_c_summary": {
            "n_completed": emp["block_c_completed_count"],
            "n_graph_ok": emp["block_c_graph_ok_count"],
            "e2e_clocks_confirmatory_mhz": [585, 900],
            "e2e_r585_geomean": round(math.exp(float(np.mean(e2e_r5))), 5),
            "e2e_r900_geomean": round(math.exp(float(np.mean(e2e_r9))), 5),
            "e2e_did_mean": round(float(np.mean(e2e_dids)), 6),
            "iso_did_mean": round(float(np.mean(iso_dids)), 6),
            "iso_did_585_900_mean": round(float(np.mean([float(s["block_a_lgc_iso_k8192"]["by_clock_mhz"]["900"]["log_ratio_best"] - s["block_a_lgc_iso_k8192"]["by_clock_mhz"]["585"]["log_ratio_best"]) for s in clean_shards])), 6),
            "e2e_over_iso_did_attenuation": round(float(np.mean(e2e_dids)) / float(np.mean(iso_dids)), 4) if abs(float(np.mean(iso_dids))) > 1e-9 else None,
            "descriptive_1200_cap_summary": {
                "excluded_from_confirmatory": True,
                "n_throttled_models": sum(1 for r in d1200_e_rows if r.get("any_throttled")),
                "achieved_sm_mhz_med": _med([r["achieved_sm_mhz_med"] for r in d1200_e_rows]),
                "power_w_med": _med([r["power_w_med"] for r in d1200_e_rows]),
                "throttle_hexes": sorted({h for r in d1200_e_rows for h in r.get("throttle_hexes", [])}),
            },
        },
    }
    atomic_write_json(OUT_SENS, sens)
    print(
        f"[P37 AGG OK] n=24/24 | shapes={len(by_shape)} | rej={n_rej}/3 "
        f"| H1={prim_tests[H_KEYS[0]]['mean']:+.5f}(pH={adjs[0]:.4g}) "
        f"| H2={prim_tests[H_KEYS[1]]['mean']:+.5f}(pH={adjs[1]:.4g}) "
        f"| H3={prim_tests[H_KEYS[2]]['mean']:+.5f}(pH={adjs[2]:.4g}) "
        f"| crossovers={len(crossovers)} | rgc_nz={rgc_nz}",
        flush=True,
    )


if __name__ == "__main__":
    main()

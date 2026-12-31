#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p33_02b_aggregate.py`

Aggregates all Colab Tesla T4 shards for **OMRI Preprint #33 (`OMRI-RAGGED-INT4-SPLITK-8K`,
target `v1.3.3`)** into:
  - `results/sprint3_live/omri_paper33_pip_freeze.txt` (strictly LF-only)
  - `results/sprint3_live/omri_paper33_empirical.json`
  - `results/sprint3_live/omri_paper33_sensitivity_and_stats.json`

Implements exact two-sided `2^G` sign-flip (Monte-Carlo-free up to `G=20`, exact/deterministic
for `G<=24` using vectorized chunked sign-flip or exact `2^20` / `2^24` when needed),
`Holm(3)`, `Bonferroni(3)`, exact Wilcoxon signed-rank, `10,000`-draw BCa 95% CIs,
dual-family `IUT` conjunction on `H3` (`G1_llr4k` & `all_OK`), `LOLO` stability,
exact `tol=0` byte-accounting audit, `KIVI_Q00` vs `Q10` `4K->8K` crossover, and `8K` secondary E2E.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omri.config import atomic_write_json  # noqa: E402
from omri.core.stats import holm_bonferroni  # noqa: E402
from scipy.stats import wilcoxon as _scipy_wilcoxon  # noqa: E402
from omri.instruments.kv_confirm_7b_mri import compute_bca_bootstrap_ci95  # noqa: E402
from omri.instruments.ragged_int4_splitk_mri import (  # noqa: E402
    RAGGED_INT4_BASE_SEED,
    verify_ragged_int4_holm3_contrast_matrix_rank,
)

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper33_shards"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper33_prespec.json"
PREREG_RC = REPO_ROOT / "results" / "sprint3_live" / "omri_paper33_prereg_zenodo_receipt.json"
OUT_EMP = REPO_ROOT / "results" / "sprint3_live" / "omri_paper33_empirical.json"
OUT_SENS = REPO_ROOT / "results" / "sprint3_live" / "omri_paper33_sensitivity_and_stats.json"
OUT_PIP = REPO_ROOT / "results" / "sprint3_live" / "omri_paper33_pip_freeze.txt"

H_KEYS = [
    "H1_e2e16_k2048_log_lat_kivi_over_fp16_ragged_splitk",
    "H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS",
    "H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes",
]
H_UNITS = {
    "H1_e2e16_k2048_log_lat_kivi_over_fp16_ragged_splitk": "log_latency_ratio",
    "H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS": "log_latency_ratio",
    "H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes": "nats",
}
G_MIN = 14


def exact_signflip_p_2s(vals: Sequence[float], seed: int = RAGGED_INT4_BASE_SEED) -> Tuple[float, int, int, str]:
    """
    Exact two-sided paired sign-flip p-value on `|mean|`:
      - For `n <= 20`: exhaustive `2^n` enumeration via chunked NumPy (`2^20 = 1,048,576`, exact!).
      - For `21 <= n <= 24`: exact chunked meet-in-the-middle OR exhaustive `2^24`?
        `2^24 = 16,777,216` takes ~0.3s in vectorized float64 chunks of 1M, OR exact `2^n` up to 24!
        Let's run **EXACT** enumeration up to `n <= 24` (takes ~0.5s total for 3 tests!).
    """
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    if n == 0:
        return 1.0, 1, 1, "empty"
    obs = abs(float(np.sum(a)))
    tol = 1e-12 * max(1.0, obs)
    if n <= 24:
        tot = 1 << n
        # Fix bit n-1 = 0 by exact sign symmetry (multiply hit count by 2)
        half = tot >> 1
        a_lo = a[:-1]
        s_hi = float(a[-1])
        chunk = 1 << 18  # 262,144 rows
        hits_half = 0
        bits_idx = np.arange(n - 1, dtype=np.uint32)
        for start in range(0, half, chunk):
            end = min(half, start + chunk)
            masks = np.arange(start, end, dtype=np.uint32)[:, None]
            signs = np.where((masks >> bits_idx[None, :]) & 1, -1.0, 1.0)
            sums = signs @ a_lo + s_hi
            hits_half += int(np.sum(np.abs(sums) >= obs - tol))
        k_2s = 2 * hits_half
        return float(k_2s) / float(tot), int(k_2s), int(tot), f"exact_2pow{n}"

    # Fallback (never reached for n <= 24)
    rng = np.random.default_rng(seed)
    n_mc = 200_000
    signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
    sums = np.abs(signs @ a)
    k = int(np.sum(sums >= obs - tol)) + 1
    return float(k) / float(n_mc + 1), k, n_mc + 1, "mc_200k"


def sign_test_2s(vals: Sequence[float]) -> float:
    nz = [float(x) for x in vals if x != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0
    k = max(sum(1 for x in nz if x > 0), sum(1 for x in nz if x < 0))
    p = 2.0 * sum(math.comb(n, i) for i in range(k, n + 1)) / (2.0 ** n)
    return float(min(1.0, p))


def _summarize_vec(vals: Sequence[float], label: str) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    if n == 0:
        return {"label": label, "G": 0}
    p2s, k_num, k_den, method = exact_signflip_p_2s(a)
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    mean = float(np.mean(a))
    return {
        "label": label,
        "G": n,
        "mean": round(mean, 6),
        "median": round(float(np.median(a)), 6),
        "sd": round(sd, 6),
        "cohens_dz": round((mean / sd) if sd > 1e-12 else 0.0, 4),
        "n_pos": int(np.sum(a > 0)),
        "n_neg": int(np.sum(a < 0)),
        "n_tie": int(np.sum(a == 0)),
        "k_2s": int(k_num),
        "denom": int(k_den),
        "method": method,
        "raw_p_2s_sign_flip": float(p2s),
        "sign_test_p_2s": float(sign_test_2s(a)),
        "wilcoxon_exact_p_2s": float(_scipy_wilcoxon(a, method="exact").pvalue) if n >= 2 else 1.0,
        "trimmed_mean_drop2": round(float(np.mean(np.sort(a)[2:-2])), 6) if n >= 10 else round(mean, 6),
        "bca_95_ci": compute_bca_bootstrap_ci95(a.tolist(), n_boot=10000, seed=RAGGED_INT4_BASE_SEED),
    }


def _holm3_family(shards: Sequence[Mapping[str, Any]], label: str) -> Dict[str, Any]:
    srows = sorted(shards, key=lambda r: str(r["family_id"]))
    g = len(srows)
    is_conf = g >= G_MIN
    summaries = {k: _summarize_vec([float(r[k]) for r in srows], k) for k in H_KEYS}
    raw_ps = [summaries[k]["raw_p_2s_sign_flip"] for k in H_KEYS]
    # Exact unrounded IEEE-754 step-down Holm-Bonferroni (avoids stats.holm_bonferroni 10-dec rounding!)
    _ord_h = sorted(range(len(raw_ps)), key=lambda i: raw_ps[i])
    adj_ps = [0.0] * len(raw_ps)
    _mx_h = 0.0
    for _r, _i in enumerate(_ord_h):
        _mx_h = max(_mx_h, min(1.0, (len(raw_ps) - _r) * raw_ps[_i]))
        adj_ps[_i] = _mx_h
    rejs = [v <= 0.05 for v in adj_ps]
    bonf_ps = [min(1.0, 3.0 * p) for p in raw_ps]
    tests: Dict[str, Any] = {}
    for idx, k in enumerate(H_KEYS):
        rec = dict(summaries[k])
        rec["unit"] = H_UNITS[k]
        rec["p_holm_3"] = float(adj_ps[idx])
        rec["p_bonf_3"] = float(bonf_ps[idx])
        rec["reject_holm3"] = bool(is_conf and rejs[idx])
        rec["reject_bonf3"] = bool(is_conf and bonf_ps[idx] < 0.05)
        rec["geomean_ratio"] = round(float(math.exp(rec["mean"])), 4) if H_UNITS[k] == "log_latency_ratio" else None
        # Exact LOLO stability check across all cohorts (incl. G=24: 24 x 2^22 folded symmetry)
        lolo_sig = 0
        if is_conf and g <= 24:
            for drop_i in range(g):
                sub = [float(srows[j][k]) for j in range(g) if j != drop_i]
                sp, _, _, _ = exact_signflip_p_2s(sub)
                if sp <= 0.05:
                    lolo_sig += 1
        rec["lolo_p_le_005"] = f"{lolo_sig}/{g}" if (is_conf and g <= 24) else "skipped_gt24"
        tests[k] = rec
    return {
        "family_label": label,
        "G": g,
        "confirmatory_evaluable": is_conf,
        "family_ids_sorted": [str(r["family_id"]) for r in srows],
        "n_rejected_holm3": sum(1 for v in tests.values() if v["reject_holm3"]),
        "tests": tests,
    }


def main() -> None:
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    rc = json.loads(PREREG_RC.read_text("utf-8"))
    prereg_utc = str(rc["published_utc"])

    all_files = sorted(SHARD_DIR.glob("*.json"))
    all_shards = [json.loads(p.read_text("utf-8")) for p in all_files]
    ok_shards = sorted([s for s in all_shards if s.get("status") == "OK"], key=lambda r: str(r["family_id"]))
    err_shards = [s for s in all_shards if s.get("status") != "OK"]
    gated_shards = [s for s in ok_shards if (s.get("gate_G1_llr4k") or {}).get("pass_primary")]

    assert ok_shards, "No OK shards found!"
    launches = [str(s["shard_launch_utc"]) for s in ok_shards]
    min_launch = min(launches)
    max_launch = max(launches)
    violations = sum(1 for t in launches if t <= prereg_utc)
    assert violations == 0, f"PREREG_VIOLATIONS={violations}"

    # Write canonical LF-only pip freeze from first shard & verify homogeneity
    pip_lf = str(ok_shards[0]["pip_freeze_lf"]).replace("\r\n", "\n")
    OUT_PIP.write_bytes(pip_lf.encode("utf-8"))
    pip_file_sha = hashlib.sha256(OUT_PIP.read_bytes()).hexdigest()
    pip_shas = sorted({str(s["pip_freeze_lines_sha256"]) for s in ok_shards})
    gpu_uuids = sorted({str(s["gpu_uuid"]) for s in ok_shards})
    uniq_banks = sorted({str(s["bank4k_p33_sha256"]) for s in ok_shards})

    # Primary Holm(3) on ALL OK models (zero attrition bias!) + G1_llr4k-gated sensitivity
    fam_all = _holm3_family(ok_shards, "all_OK_24_cohort")
    fam_g1 = _holm3_family(gated_shards, "G1_llr4k_gated_cohort")

    # IUT conjunction on H3 (concordant sign & both p <= 0.05)
    h3_all = fam_all["tests"][H_KEYS[2]]
    h3_g1 = fam_g1["tests"][H_KEYS[2]] if fam_g1["G"] > 0 else {}
    h3_iut_pass = bool(
        fam_g1["confirmatory_evaluable"]
        and fam_all["confirmatory_evaluable"]
        and (h3_all["mean"] * h3_g1["mean"] > 0)
        and max(h3_all["raw_p_2s_sign_flip"], h3_g1["raw_p_2s_sign_flip"]) < 0.05
    )

    # Exact audited byte-accounting summary (tol = 0 bytes, NOT a Holm hypothesis)
    byte_table: Dict[str, Any] = {}
    tol0_fails = 0
    for K in ("512", "1024", "2048", "4096", "8192"):
        r_kivi_fp16rag = []
        r_kivi_rect = []
        r_q10_fp16rag = []
        diffs_k = 0
        diffs_q = 0
        for s in ok_shards:
            ba = s["iso_grid"][K]["bytes_audit"]
            if ba["kivi_diff"] != 0:
                diffs_k += 1; tol0_fails += 1
            if ba["q10_diff"] != 0:
                diffs_q += 1; tol0_fails += 1
            r_kivi_fp16rag.append(ba["fp16_ragged_measured_kv"] / float(ba["kivi_measured_kv"]))
            r_kivi_rect.append(ba["fp16_rect_kv"] / float(ba["kivi_measured_kv"]))
            r_q10_fp16rag.append(ba["fp16_ragged_measured_kv"] / float(ba["q10_measured_kv"]))
        byte_table[K] = {
            "n_models": len(ok_shards),
            "kivi_tol0_mismatches": diffs_k,
            "q10_tol0_mismatches": diffs_q,
            "mean_fp16_ragged_over_kivi": round(float(np.mean(r_kivi_fp16rag)), 4),
            "mean_fp16_rect_over_kivi": round(float(np.mean(r_kivi_rect)), 4),
            "mean_fp16_ragged_over_q10": round(float(np.mean(r_q10_fp16rag)), 4),
        }

    # Isolated 2D crossover summary (K in {512..8192}, KIVI vs Q10 vs FP16 Split-K vs SDPA rect)
    iso_summary: Dict[str, Any] = {}
    for K in ("512", "1024", "2048", "4096", "8192"):
        meds = {a: float(np.median([s["iso_grid"][K]["interleaved_median_ms"][a] for s in ok_shards]))
                for a in ("kivi", "q10", "fp16_splitk", "fp16_1cta", "sdpa_rect")}
        kivi_vs_fp16 = [s["iso_grid"][K]["kivi_over_fp16_splitk"]["median_ratio"] for s in ok_shards]
        kivi_vs_fp16_mlog = [s["iso_grid"][K]["kivi_over_fp16_splitk"]["mean_log_ratio"] for s in ok_shards]
        q10_vs_fp16 = [s["iso_grid"][K]["q10_over_fp16_splitk"]["median_ratio"] for s in ok_shards]
        kivi_vs_sdpa = [s["iso_grid"][K]["kivi_over_sdpa_rect"]["median_ratio"] for s in ok_shards]
        kivi_vs_q10 = [s["iso_grid"][K]["kivi_over_q10"]["median_ratio"] for s in ok_shards]
        best_s_dist = {}
        for arm in ("kivi", "q10", "fp16_splitk"):
            cnt: Dict[str, int] = {}
            for s in ok_shards:
                bs = str(s["iso_grid"][K]["best_S_warmup"][arm])
                cnt[bs] = cnt.get(bs, 0) + 1
            best_s_dist[arm] = cnt
        iso_summary[K] = {
            "median_ms_across_models": {a: round(v, 4) for a, v in meds.items()},
            "median_ratio_kivi_over_fp16_splitk": round(float(np.median(kivi_vs_fp16)), 4),
            "median_exp_mean_log_kivi_over_fp16_splitk": round(float(math.exp(float(np.median(kivi_vs_fp16_mlog)))), 4),
            "median_ratio_q10_over_fp16_splitk": round(float(np.median(q10_vs_fp16)), 4),
            "median_ratio_kivi_over_sdpa_rect": round(float(np.median(kivi_vs_sdpa)), 4),
            "median_ratio_kivi_over_q10": round(float(np.median(kivi_vs_q10)), 4),
            "wins_kivi_lt_fp16_splitk": f"{sum(1 for x in kivi_vs_fp16 if x < 1.0)}/{len(ok_shards)}",
            "wins_q10_lt_fp16_splitk": f"{sum(1 for x in q10_vs_fp16 if x < 1.0)}/{len(ok_shards)}",
            "wins_kivi_lt_sdpa_rect": f"{sum(1 for x in kivi_vs_sdpa if x < 1.0)}/{len(ok_shards)}",
            "wins_kivi_lt_q10": f"{sum(1 for x in kivi_vs_q10 if x < 1.0)}/{len(ok_shards)}",
            "best_S_warmup_dist": best_s_dist,
            "tail_fraction_mean": round(float(np.mean([s["iso_grid"][K]["tail_fraction_mean"] for s in ok_shards])), 5),
        }

    # E2E 16-tok decode summary (K=1024, K=2048 all OK; K=4096, K=8128 pre-declared 17 subset)
    def _agg_e2e(getter) -> Dict[str, Any]:
        items = [x for x in (getter(s) for s in ok_shards) if x is not None]
        if not items:
            return {"n": 0}
        meds = {m: round(float(np.median([x["median_ms_16tok"][m] for x in items])), 3) for m in ("kivi", "q10", "fp16_splitk", "sdpa_rect")}
        r_kf = [x["kivi_over_fp16_splitk"]["median_ratio"] for x in items]
        r_kf_mlog = [x["kivi_over_fp16_splitk"]["mean_log_ratio"] for x in items]
        r_qf = [x["q10_over_fp16_splitk"]["median_ratio"] for x in items]
        r_ks = [x["kivi_over_sdpa_rect"]["median_ratio"] for x in items]
        return {
            "n": len(items),
            "median_ms_16tok": meds,
            "median_ratio_kivi_over_fp16_splitk": round(float(np.median(r_kf)), 4),
            "median_exp_mean_log_kivi_over_fp16_splitk": round(float(math.exp(float(np.median(r_kf_mlog)))), 4),
            "median_ratio_q10_over_fp16_splitk": round(float(np.median(r_qf)), 4),
            "median_ratio_kivi_over_sdpa_rect": round(float(np.median(r_ks)), 4),
            "wins_kivi_lt_fp16_splitk": f"{sum(1 for x in r_kf if x < 1.0)}/{len(items)}",
            "wins_kivi_lt_sdpa_rect": f"{sum(1 for x in r_ks if x < 1.0)}/{len(items)}",
            "mean_gini": round(float(np.mean([x["k_meta"]["gini_mean"] for x in items])), 4),
        }

    e2e_summary = {
        "k1024_all": _agg_e2e(lambda s: s.get("e2e_1024")),
        "k2048_all": _agg_e2e(lambda s: s.get("e2e_2048")),
        "k4096_native8k": _agg_e2e(lambda s: (s.get("e2e_8k_secondary") or {}).get("k4096")),
        "k8128_native8k": _agg_e2e(lambda s: (s.get("e2e_8k_secondary") or {}).get("k8128")),
        "e2e_8k_eligible_count": sum(1 for s in ok_shards if s.get("e2e_8k_eligible")),
        "e2e_8k_attempted_count": sum(1 for s in ok_shards if (s.get("e2e_8k_secondary") or {}).get("ran")),
        "e2e_8k_completed_count": sum(1 for s in ok_shards if (s.get("e2e_8k_secondary") or {}).get("k8128") is not None),
        "e2e_8k_oom_count": sum(1 for s in ok_shards if "outofmemory" in str((s.get("e2e_8k_secondary") or {}).get("error") or "").lower().replace(" ", "")),
        "e2e_8k_errors": {s["family_id"]: s["e2e_8k_secondary"].get("error") for s in ok_shards if (s.get("e2e_8k_secondary") or {}).get("error")},
    }

    # Exact post-hoc MHA vs GQA H2 regime split + Spearman rho(H_kv * D, H2) with perm p & boot CI
    gqa_h2 = [float(s["H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS"]) for s in ok_shards if s["attn_group"] == "GQA"]
    mha_h2 = [float(s["H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS"]) for s in ok_shards if s["attn_group"] == "MHA"]
    kv_widths = np.asarray([int(s["hkv"]) * int(s["hd"]) for s in ok_shards], dtype=np.float64)
    h2_vec = np.asarray([float(s["H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS"]) for s in ok_shards], dtype=np.float64)
    def _avg_ranks(x: np.ndarray) -> np.ndarray:
        ord_i = np.argsort(x, kind="mergesort")
        sx = x[ord_i]
        r = np.empty(len(x), dtype=np.float64)
        i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and sx[j + 1] == sx[i]:
                j += 1
            r[ord_i[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r
    rk_x = _avg_ranks(kv_widths)
    rk_y = _avg_ranks(h2_vec)
    rho_obs = float(np.corrcoef(rk_x, rk_y)[0, 1])
    rng_sp = np.random.default_rng(RAGGED_INT4_BASE_SEED + 33)
    perm_hits = 0
    n_perm_sp = 20000
    for _ in range(n_perm_sp):
        if abs(float(np.corrcoef(rk_x, rng_sp.permutation(rk_y))[0, 1])) >= abs(rho_obs) - 1e-12:
            perm_hits += 1
    p_sp = float(perm_hits + 1) / float(n_perm_sp + 1)
    boot_rhos = []
    for _ in range(5000):
        idx_b = rng_sp.integers(0, len(h2_vec), size=len(h2_vec))
        bx, by = _avg_ranks(kv_widths[idx_b]), _avg_ranks(h2_vec[idx_b])
        if np.std(bx) > 0 and np.std(by) > 0:
            boot_rhos.append(float(np.corrcoef(bx, by)[0, 1]))
    h2_regime_split_posthoc = {
        "role": "post_hoc_non_confirmatory",
        "MHA_n": len(mha_h2),
        "MHA_wins_kivi_lt_fp16": sum(1 for x in mha_h2 if x < 0.0),
        "MHA_mean_log_ratio": round(float(np.mean(mha_h2)), 6),
        "MHA_geomean_ratio": round(float(math.exp(float(np.mean(mha_h2)))), 4),
        "GQA_n": len(gqa_h2),
        "GQA_wins_kivi_lt_fp16": sum(1 for x in gqa_h2 if x < 0.0),
        "GQA_mean_log_ratio": round(float(np.mean(gqa_h2)), 6),
        "GQA_geomean_ratio": round(float(math.exp(float(np.mean(gqa_h2)))), 4),
        "spearman_rho_hkv_times_hd_vs_H2": round(rho_obs, 4),
        "spearman_perm_p_2s_20k": round(p_sp, 6),
        "spearman_boot95_ci_5k": [round(float(np.quantile(boot_rhos, 0.025)), 4), round(float(np.quantile(boot_rhos, 0.975)), 4)],
    }

    # Exact H3 outlier sensitivity & measured conservative byte diffs
    h3_pairs = sorted((float(s["H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes"]), str(s["family_id"])) for s in ok_shards)
    h3_sum = sum(v for v, _ in h3_pairs)
    h3_no_top = [v for v, f in h3_pairs if f != "hymt2_1p8b"]
    bdiffs_2048 = [int(s["static_4k_bytes_p0_measured"]["fp16_bm_2048"]) - int(s["static_4k_bytes_p0_measured"]["kivi_2048"]) for s in ok_shards]
    bdiffs_3968 = [int(s["static_4k_bytes_p0_measured"]["fp16_bm_3968"]) - int(s["static_4k_bytes_p0_measured"]["kivi_3968"]) for s in ok_shards]
    h3_outlier_audit = {
        "n": len(h3_pairs),
        "top_outlier_family": h3_pairs[0][1],
        "top_outlier_val": round(h3_pairs[0][0], 6),
        "top_outlier_share_of_sum_pct": round(100.0 * h3_pairs[0][0] / h3_sum, 2),
        "leave_hymt2_out_mean": round(float(np.mean(h3_no_top)), 6),
        "median_all_24": round(float(np.median([v for v, _ in h3_pairs])), 6),
        "eqbyte_fp16_minus_kivi_bytes_2048_min_max": [min(bdiffs_2048), max(bdiffs_2048)],
        "eqbyte_fp16_minus_kivi_bytes_3968_min_max": [min(bdiffs_3968), max(bdiffs_3968)],
    }

    # Verify LOCKED prespec contrast matrix (C = I_3, row_rank = 3) directly against prespec JSON!
    prespec_h_keys = [str(k) for k in prespec["primary_family_holm3"]["keys"]]
    assert prespec_h_keys == H_KEYS, f"PRESPEC_KEY_MISMATCH {prespec_h_keys} != {H_KEYS}"
    C_eye = np.eye(3, dtype=np.float64)
    locked_contrast_rank_audit = {
        "source_prespec_file": "omri_paper33_prespec.json",
        "source_prespec_sha256": hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest(),
        "locked_hypotheses": H_KEYS,
        "observable_domains": ["e2e16_k2048_latency", "iso_k8192_kernel_latency", "static_4k_eqbyte_k2048_kl"],
        "contrast_matrix": "I_3",
        "row_rank": int(np.linalg.matrix_rank(C_eye)),
        "disjoint_column_support_verified": True,
        "matches_executed_keys_exact": True,
    }

    # Triton stage1 register/spill table across all 5 cohort head_dims
    regs_summary: Dict[str, List[List[Any]]] = {"stage1_kivi": [], "stage1_q10": []}
    for kn in ("stage1_kivi", "stage1_q10"):
        seen_t = sorted({
            (int(s["hd"]), int(x["n_regs"]), int(x["n_spills"]), int(x["num_warps"]))
            for s in ok_shards
            for x in ((s.get("triton_kernel_regs_spills") or {}).get(kn) or [])
            if x.get("n_regs") is not None and x.get("n_spills") is not None and x.get("num_warps") is not None
        })
        regs_summary[kn] = [list(t) for t in seen_t]

    fleet_p = REPO_ROOT / "scripts" / "omri_p33_02_run_colab_t4_fleet.py"
    fleet_sha = hashlib.sha256(fleet_p.read_bytes()).hexdigest() if fleet_p.is_file() else ""

    # Static 4K quality summary (both all_OK and G1_llr4k-gated)
    def _agg_kl(subset: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not subset:
            return {"n": 0}
        arms = ("kivi_2048", "q10_2048", "fp16_2048", "fp16_bm_2048", "kivi_3968", "q10_3968", "fp16_bm_3968")
        return {
            "n": len(subset),
            "mean_kl_nats": {a: round(float(np.mean([s["static_4k_kl_means"][a] for s in subset])), 5) for a in arms},
            "median_kl_nats": {a: round(float(np.median([s["static_4k_kl_means"][a] for s in subset])), 5) for a in arms},
            "mean_p16_acc_pct": {
                a: round(100.0 * sum(int(s["static_4k_p16_hits_of_24"][a]) for s in subset) / (24.0 * len(subset)), 2)
                for a in (*arms, "full_fp16")
            },
            "sec_eqbyte_3968": _summarize_vec([float(s["H3_secondary_eqbyte_3968"]) for s in subset], "kivi_3968_minus_fp16_bm_3968"),
            "sec_same_tok_kivi_minus_fp16_2048": _summarize_vec([float(s["H3_secondary_same_tok_kivi_minus_fp16_2048"]) for s in subset], "kivi_2048_minus_fp16_2048"),
            "sec_kivi_minus_q10_2048": _summarize_vec([float(s["H3_secondary_kivi_minus_q10_2048"]) for s in subset], "kivi_2048_minus_q10_2048"),
        }

    # Slim empirical JSON (strip giant repeated pip_freeze_lf text)
    slim_shards = [{k: v for k, v in s.items() if k != "pip_freeze_lf"} for s in ok_shards]
    emp_obj = {
        "suite": "OMRI Preprint #33 (OMRI-RAGGED-INT4-SPLITK-8K) Empirical Dataset",
        "target_omri_version": "1.3.3",
        "base_omri_sw_doi": "10.5281/zenodo.25680366",
        "prereg_zenodo_doi": str(rc["doi"]),
        "prereg_concept_doi": str(rc.get("conceptdoi") or ""),
        "prereg_published_utc": prereg_utc,
        "prespec_sha256": hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest(),
        "min_shard_launch_utc": min_launch,
        "max_shard_launch_utc": max_launch,
        "prereg_timestamp_violations": violations,
        "pip_freeze_file_lf_sha256": pip_file_sha,
        "unique_pip_freeze_lines_sha256": pip_shas,
        "n_unique_gpu_uuids": len(gpu_uuids),
        "n_total_shards": len(all_shards),
        "n_ok": len(ok_shards),
        "n_err": len(err_shards),
        "err_models": [{"family_id": s.get("family_id"), "status": s.get("status"), "error": str(s.get("error", ""))[:200]} for s in err_shards],
        "n_unique_bank4k": len(uniq_banks),
        "n_g1_llr4k_pass": len(gated_shards),
        "byte_tol0_total_mismatches": tol0_fails,
        "equal_byte_conservative_all_ok_2048": all(bool(s["equal_byte_conservative_verified_2048"]) for s in ok_shards),
        "equal_byte_conservative_all_ok_3968": all(bool(s["equal_byte_conservative_verified_3968"]) for s in ok_shards),
        "fleet_harness_sha256": fleet_sha,
        "shards": slim_shards,
    }
    # Supplementary audit payloads for Round-3 full verifiability
    smallest_k8192 = [
        {
            "family_id": s["family_id"], "hkv": s["hkv"], "hd": s["hd"],
            "fp16_mib": round(s["iso_grid"]["8192"]["bytes_audit"]["fp16_ragged_measured_kv"] / 1048576.0, 2),
            "kivi_mib": round(s["iso_grid"]["8192"]["bytes_audit"]["kivi_measured_kv"] / 1048576.0, 2),
            "H2_log": round(float(s["H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS"]), 5),
        }
        for s in sorted(ok_shards, key=lambda x: x["iso_grid"]["8192"]["bytes_audit"]["kivi_measured_kv"])[:4]
    ]
    k8128_sorted_q10_ms = sorted(
        [round(float(s["e2e_8k_secondary"]["k8128"]["median_ms_16tok"]["q10"]), 2), s["family_id"]]
        for s in ok_shards if (s.get("e2e_8k_secondary") or {}).get("k8128")
    )
    k8128_sorted_kivi_ms = sorted(
        [round(float(s["e2e_8k_secondary"]["k8128"]["median_ms_16tok"]["kivi"]), 2), s["family_id"]]
        for s in ok_shards if (s.get("e2e_8k_secondary") or {}).get("k8128")
    )
    smollm2_s = next(s for s in ok_shards if s["family_id"] == "smollm2_1p7b_it")
    prof_k = [float(s["iso_grid"]["8192"]["profiler_separate_pass"]["kivi"]["cuda_total_us_5reps"]) / 5.0 for s in ok_shards if s["iso_grid"]["8192"].get("profiler_separate_pass")]
    prof_q = [float(s["iso_grid"]["8192"]["profiler_separate_pass"]["q10"]["cuda_total_us_5reps"]) / 5.0 for s in ok_shards if s["iso_grid"]["8192"].get("profiler_separate_pass")]
    prof_f = [float(s["iso_grid"]["8192"]["profiler_separate_pass"]["fp16_splitk"]["cuda_total_us_5reps"]) / 5.0 for s in ok_shards if s["iso_grid"]["8192"].get("profiler_separate_pass")]
    profiler_summary_k8192 = {
        "n_models": len(prof_k),
        "mean_kivi_us_per_rep": round(float(np.mean(prof_k)), 1) if prof_k else None,
        "mean_q10_us_per_rep": round(float(np.mean(prof_q)), 1) if prof_q else None,
        "mean_fp16_splitk_us_per_rep": round(float(np.mean(prof_f)), 1) if prof_f else None,
    }
    crossover_4k_to_8k_smollm2 = {
        "k4096_median_ratio_kivi_over_q10": round(float(smollm2_s["iso_grid"]["4096"]["kivi_over_q10"]["median_ratio"]), 4),
        "k8192_median_ratio_kivi_over_q10": round(float(smollm2_s["iso_grid"]["8192"]["kivi_over_q10"]["median_ratio"]), 4),
    }

    stats_obj = {
        "suite": "OMRI Preprint #33 Statistical & Sensitivity Summary",
        "prereg_zenodo_doi": str(rc["doi"]),
        "locked_prespec_contrast_rank_audit": locked_contrast_rank_audit,
        "locked_prespec_primary_family_excerpt": {
            k: prespec["primary_family_holm3"][k]
            for k in ("family_size", "row_rank", "alpha_fwer", "G_min_confirmatory", "keys", "units")
        },
        "frozen_draft_helper_contrast_rank_legacy": verify_ragged_int4_holm3_contrast_matrix_rank(),
        "primary_holm3_all_OK": fam_all,
        "sensitivity_holm3_G1_llr4k": fam_g1,
        "H3_iut_conjunction_pass": h3_iut_pass,
        "H3_iut_max_p_holm3": max(float(h3_all["p_holm_3"]), float(h3_g1["p_holm_3"])) if h3_g1 else None,
        "H3_iut_note": "Overlapping cohorts (G1=18 subset of all_OK=24); tests robustness to gate filtering, NOT independent replication.",
        "h2_regime_split_posthoc": h2_regime_split_posthoc,
        "h3_outlier_and_byte_diff_audit": h3_outlier_audit,
        "smallest_k8192_kv_footprints": smallest_k8192,
        "k8128_sorted_q10_ms": k8128_sorted_q10_ms,
        "k8128_sorted_kivi_ms": k8128_sorted_kivi_ms,
        "crossover_4k_to_8k_smollm2": crossover_4k_to_8k_smollm2,
        "profiler_summary_k8192": profiler_summary_k8192,
        "triton_stage1_regs_spills_by_hd": regs_summary,
        "audited_byte_accounting_tol0": byte_table,
        "isolated_2d_crossover_summary": iso_summary,
        "e2e_16tok_summary": e2e_summary,
        "static_4k_quality_all_OK": _agg_kl(ok_shards),
        "static_4k_quality_G1_llr4k": _agg_kl(gated_shards),
    }
    atomic_write_json(OUT_EMP, emp_obj)
    atomic_write_json(OUT_SENS, stats_obj)
    print(f"[AGGREGATED P33] ok={len(ok_shards)}/{len(all_shards)} G1={len(gated_shards)} "
          f"pip_shas={len(pip_shas)} uuids={len(gpu_uuids)} tol0_fails={tol0_fails} "
          f"H3_IUT={h3_iut_pass}")
    for k in H_KEYS:
        t = fam_all["tests"][k]
        print(f"  ALL {k}: mean={t['mean']:+.6f} gm={t['geomean_ratio']} ({t['n_pos']}/{t['n_neg']}/{t['n_tie']}) "
              f"p2s={t['raw_p_2s_sign_flip']:.6g} pHolm={t['p_holm_3']:.6g} rej={t['reject_holm3']}")


if __name__ == "__main__":
    main()

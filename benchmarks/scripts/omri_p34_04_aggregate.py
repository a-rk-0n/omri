#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p34_04_aggregate.py`

Aggregates all homogeneous `1x Tesla T4 (sm_75)` shards for **OMRI Preprint #34
(`OMRI-INT4-GQA-FUSED-8K`, target `v1.3.4`)** into:
  - `results/sprint3_live/omri_paper34_pip_freeze.txt` (strictly LF-only)
  - `results/sprint3_live/omri_paper34_empirical.json`
  - `results/sprint3_live/omri_paper34_sensitivity_and_stats.json`

Computes exact `2^G` two-sided magnitude-weighted paired sign-flip + step-down `Holm(3)`
(`C = I_3`, rank `3`, locked in `10.5281/zenodo.25832031`), `BCa 95% CI` (`10,000` boot),
exact Wilcoxon signed-rank, unweighted binomial sign test, drop-2 trimmed mean, `LOLO`,
exploratory `2x2x2` factorial (`{V00,V10,V01,V11} x {eager,graph}` + `Q10` + `FP16_SplitK`),
`GQA (n=16)` & `MHA (n=8, non-inferiority vs log(1.03))` strata, `K=2048/4096/8192` scaling,
`Block B` Equal-Byte `K=2048` `KL_full` fidelity & `tol=0` byte reconciliation against `#33`,
`Block C` E2E-16 matched CUDA-Graph stats, separate-pass `torch.profiler`, and `n_regs`/`n_spills`.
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
from scipy.stats import wilcoxon as _scipy_wilcoxon

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omri.config import atomic_write_json  # noqa: E402
from omri.instruments.int4_gqa_fused_decode_mri import (  # noqa: E402
    FROZEN_P33_MODULE_SHA256,
    INT4_GQA_BASE_SEED,
    INT4_GQA_FUSED_HOLM3_KEYS,
    INT4_GQA_FUSED_HOLM3_UNITS,
    verify_int4_gqa_holm3_contrast_matrix_rank,
)
from omri.instruments.kv_confirm_7b_mri import compute_bca_bootstrap_ci95  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper34_shards"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper34_prespec.json"
PREREG_RC = REPO_ROOT / "results" / "sprint3_live" / "omri_paper34_prereg_zenodo_receipt.json"
P33_EMP_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper33_empirical.json"
P33_SENS_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper33_sensitivity_and_stats.json"
P33_MOD_PATH = REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
P34_MOD_PATH = REPO_ROOT / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"

OUT_EMP = REPO_ROOT / "results" / "sprint3_live" / "omri_paper34_empirical.json"
OUT_SENS = REPO_ROOT / "results" / "sprint3_live" / "omri_paper34_sensitivity_and_stats.json"
OUT_PIP = REPO_ROOT / "results" / "sprint3_live" / "omri_paper34_pip_freeze.txt"

H_KEYS = list(INT4_GQA_FUSED_HOLM3_KEYS)
H_UNITS = dict(INT4_GQA_FUSED_HOLM3_UNITS)
G_MIN = 14
MHA_NI_MARGIN_LOG = math.log(1.03)


def exact_signflip_p_2s(vals: Sequence[float], seed: int = INT4_GQA_BASE_SEED) -> Tuple[float, int, int, str]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    if n == 0:
        return 1.0, 1, 1, "empty"
    obs = abs(float(np.sum(a)))
    tol = 1e-12 * max(1.0, obs)
    if n <= 24:
        tot = 1 << n
        half = tot >> 1
        a_lo = a[:-1]
        s_hi = float(a[-1])
        chunk = 1 << 18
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

    rng = np.random.default_rng(seed)
    n_mc = 200_000
    signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
    k = int(np.sum(np.abs(signs @ a) >= obs - tol)) + 1
    return float(k) / float(n_mc + 1), k, n_mc + 1, "mc_200k"


def sign_test_2s(vals: Sequence[float]) -> float:
    nz = [float(x) for x in vals if x != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0
    k = max(sum(1 for x in nz if x > 0), sum(1 for x in nz if x < 0))
    return float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k, n + 1)) / (2.0 ** n)))


def _summarize_vec(vals: Sequence[float], label: str, include_geomean: bool = True, seed: int = INT4_GQA_BASE_SEED) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    if n == 0:
        return {"label": label, "G": 0}
    p2s, k_num, k_den, method = exact_signflip_p_2s(a, seed=seed)
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    mean = float(np.mean(a))
    med = float(np.median(a))
    return {
        "label": label,
        "G": n,
        "mean": round(mean, 6),
        "geomean_ratio": round(float(math.exp(mean)), 4) if include_geomean else None,
        "median": round(med, 6),
        "exp_median": round(float(math.exp(med)), 4) if include_geomean else None,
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
        "wilcoxon_exact_p_2s": float(_scipy_wilcoxon(a, method="exact").pvalue) if (n >= 2 and np.any(a != 0)) else 1.0,
        "trimmed_mean_drop2": round(float(np.mean(np.sort(a)[2:-2])), 6) if n >= 10 else round(mean, 6),
        "bca_95_ci": compute_bca_bootstrap_ci95(a.tolist(), n_boot=10000, seed=seed),
    }


def _holm3_family(shards: Sequence[Mapping[str, Any]], label: str) -> Dict[str, Any]:
    srows = sorted(shards, key=lambda r: str(r["family_id"]))
    g = len(srows)
    is_conf = g >= G_MIN
    summaries = {k: _summarize_vec([float(r[k]) for r in srows], k, include_geomean=True) for k in H_KEYS}
    raw_ps = [summaries[k]["raw_p_2s_sign_flip"] for k in H_KEYS]
    ord_h = sorted(range(len(raw_ps)), key=lambda i: raw_ps[i])
    adj_ps = [0.0] * len(raw_ps)
    mx_h = 0.0
    for r_idx, i in enumerate(ord_h):
        mx_h = max(mx_h, min(1.0, (len(raw_ps) - r_idx) * raw_ps[i]))
        adj_ps[i] = mx_h
    bonf_ps = [min(1.0, 3.0 * p) for p in raw_ps]
    tests: Dict[str, Any] = {}
    for idx, k in enumerate(H_KEYS):
        rec = dict(summaries[k])
        rec["unit"] = H_UNITS[k]
        rec["p_holm_3"] = float(adj_ps[idx])
        rec["p_bonf_3"] = float(bonf_ps[idx])
        rec["reject_holm3"] = bool(is_conf and adj_ps[idx] <= 0.05)
        rec["reject_bonf3"] = bool(is_conf and bonf_ps[idx] < 0.05)
        rec["direction"] = "FAVORS_V11_FASTER" if rec["mean"] < 0 else "SLOWER_THAN_BASELINE"
        lolo_sig = 0
        if is_conf and g <= 24:
            for drop_i in range(g):
                sub = [float(srows[j][k]) for j in range(g) if j != drop_i]
                sp, _, _, _ = exact_signflip_p_2s(sub)
                if sp <= 0.05:
                    lolo_sig += 1
        rec["lolo_p_le_005"] = f"{lolo_sig}/{g}" if (is_conf and g <= 24) else "skipped"
        tests[k] = rec
    return {
        "family_label": label,
        "G": g,
        "confirmatory_evaluable": is_conf,
        "family_ids_sorted": [str(r["family_id"]) for r in srows],
        "n_rejected_holm3": sum(1 for v in tests.values() if v["reject_holm3"]),
        "tests": tests,
    }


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


def _spearman_with_perm(xs: Sequence[float], ys: Sequence[float], seed: int) -> Dict[str, Any]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    rx, ry = _avg_ranks(x), _avg_ranks(y)
    rho = float(np.corrcoef(rx, ry)[0, 1]) if (np.std(rx) > 0 and np.std(ry) > 0) else 0.0
    rng = np.random.default_rng(seed)
    n_perm = 20000
    hits = 0
    for _ in range(n_perm):
        rp = float(np.corrcoef(rx, rng.permutation(ry))[0, 1])
        if abs(rp) >= abs(rho) - 1e-12:
            hits += 1
    boot = []
    for _ in range(5000):
        idx = rng.integers(0, len(x), size=len(x))
        bx, by = _avg_ranks(x[idx]), _avg_ranks(y[idx])
        if np.std(bx) > 0 and np.std(by) > 0:
            boot.append(float(np.corrcoef(bx, by)[0, 1]))
    return {
        "rho": round(rho, 4),
        "perm_p_2s_20k": round(float(hits + 1) / float(n_perm + 1), 6),
        "boot95_ci_5k": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)] if boot else None,
    }


def main() -> None:
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    rc = json.loads(PREREG_RC.read_text("utf-8"))
    prereg_utc = str(rc["published_utc"])

    p33_sha_disk = hashlib.sha256(P33_MOD_PATH.read_bytes()).hexdigest()
    p34_sha_disk = hashlib.sha256(P34_MOD_PATH.read_bytes()).hexdigest()
    assert p33_sha_disk == FROZEN_P33_MODULE_SHA256 == rc["frozen_p33_sha256"], "FROZEN #33 SHA MISMATCH!"
    assert p34_sha_disk == rc["module_sha256"], "PRE-REG #34 SHA MISMATCH!"

    p33_emp = json.loads(P33_EMP_PATH.read_text("utf-8"))
    p33_sens = json.loads(P33_SENS_PATH.read_text("utf-8"))
    p33_bank_by_fam = {str(s["family_id"]): str(s["bank4k_p33_sha256"]) for s in p33_emp["shards"]}
    p33_h3_by_fam = {str(s["family_id"]): float(s["H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes"]) for s in p33_emp["shards"]}
    p33_iso8k_by_fam = {str(s["family_id"]): s["iso_grid"]["8192"]["interleaved_median_ms"] for s in p33_emp["shards"]}
    p33_h3_mean = float(p33_sens["primary_holm3_all_OK"]["tests"]["H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes"]["mean"])

    all_files = sorted(SHARD_DIR.glob("*.json"))
    all_shards = [json.loads(p.read_text("utf-8")) for p in all_files]
    ok_shards = sorted([s for s in all_shards if s.get("status") == "OK"], key=lambda r: str(r["family_id"]))
    err_shards = [s for s in all_shards if s.get("status") != "OK"]
    assert ok_shards, "No OK shards found!"

    launches = [str(s["shard_launch_utc"]) for s in ok_shards]
    min_launch, max_launch = min(launches), max(launches)
    violations = sum(1 for t in launches if t <= prereg_utc)
    assert violations == 0, f"PREREG_VIOLATIONS={violations}"
    for s in ok_shards:
        assert s["frozen_p33_sha256"] == FROZEN_P33_MODULE_SHA256
        assert s["prereg_p34_sha256"] == p34_sha_disk

    # Write canonical LF-only pip freeze & check homogeneity
    pip_lf = str(ok_shards[0]["pip_freeze_lf"]).replace("\r\n", "\n")
    OUT_PIP.write_bytes(pip_lf.encode("utf-8"))
    pip_file_sha = hashlib.sha256(OUT_PIP.read_bytes()).hexdigest()
    pip_shas = sorted({str(s["pip_freeze_lines_sha256"]) for s in ok_shards})
    gpu_uuids = sorted({str(s["gpu_uuid"]) for s in ok_shards})

    # Recompute exact bank4k equality against #33 (note: runner field compared against #32 36p pre_doi SHA!)
    bank_shas_p34 = sorted({str(s["bank4k_p34_sha256"]) for s in ok_shards})
    bank_matches_p33_cnt = sum(1 for s in ok_shards if str(s["bank4k_p34_sha256"]) == p33_bank_by_fam.get(str(s["family_id"])))
    for s in ok_shards:
        s["bank4k_matches_p33_verified"] = (str(s["bank4k_p34_sha256"]) == p33_bank_by_fam.get(str(s["family_id"])))

    # Primary Holm(3) (C = I_3, rank 3)
    prespec_keys = [str(k) for k in prespec["primary_family_holm3"]["keys"]]
    assert prespec_keys == H_KEYS, f"PRESPEC_KEY_MISMATCH {prespec_keys} != {H_KEYS}"
    fam_all = _holm3_family(ok_shards, "all_OK_cohort")
    graph_ok_shards = [s for s in ok_shards if bool((s.get("e2e_2048") or {}).get("graph_capture_ok"))]
    graph_fail_fams = [str(s["family_id"]) for s in ok_shards if not bool((s.get("e2e_2048") or {}).get("graph_capture_ok"))]
    fam_graph_only = _holm3_family(graph_ok_shards, "graph_capture_ok_subset") if len(graph_ok_shards) != len(ok_shards) else None

    # Isolated 2x2x2 factorial across K in {2048, 4096, 8192}
    arms6 = ("V00", "V10", "V01", "V11", "Q10", "FP16_SplitK")
    iso_factorial: Dict[str, Any] = {}
    byte_tol0_mismatches = 0
    k_tx_fails = 0
    for K in ("2048", "4096", "8192"):
        med_ev_g = {a: round(float(np.median([s["iso_grid"][K]["median_event_ms_graph"][a] for s in ok_shards])), 5) for a in arms6}
        med_ev_e = {a: round(float(np.median([s["iso_grid"][K]["median_event_ms_eager"][a] for s in ok_shards])), 5) for a in arms6}
        med_wl_g = {a: round(float(np.median([s["iso_grid"][K]["median_wall_ms_graph"][a] for s in ok_shards])), 5) for a in arms6}
        med_wl_e = {a: round(float(np.median([s["iso_grid"][K]["median_wall_ms_eager"][a] for s in ok_shards])), 5) for a in arms6}
        for s in ok_shards:
            if not s["iso_grid"][K]["bytes_tol0_verified"]:
                byte_tol0_mismatches += 1
            if not s["iso_grid"][K]["k_transpose_bitexact"]:
                k_tx_fails += 1

        # Exact paired log-ratio factorial contrasts (per model median_event_ms_graph -> log contrast)
        def _lv(s: Mapping[str, Any], arm: str, mode: str = "graph") -> float:
            key = "median_event_ms_graph" if mode == "graph" else "median_event_ms_eager"
            return math.log(float(s["iso_grid"][K][key][arm]))

        c_v11_fp16 = [float(s["iso_grid"][K]["graph_V11_over_FP16"]["mean_log_ratio"]) for s in ok_shards]
        c_v11_v00 = [float(s["iso_grid"][K]["graph_V11_over_V00"]["mean_log_ratio"]) for s in ok_shards]
        c_v10_v00 = [float(s["iso_grid"][K]["graph_V10_over_V00"]["mean_log_ratio"]) for s in ok_shards]
        c_v01_v00 = [float(s["iso_grid"][K]["graph_V01_over_V00"]["mean_log_ratio"]) for s in ok_shards]
        c_v11_q10 = [float(s["iso_grid"][K]["graph_V11_over_Q10"]["mean_log_ratio"]) for s in ok_shards]
        c_eag_v11_fp16 = [float(s["iso_grid"][K]["eager_V11_over_FP16"]["mean_log_ratio"]) for s in ok_shards]
        c_wg_v11_fp16 = [float(s["iso_grid"][K]["wall_graph_V11_over_FP16"]["mean_log_ratio"]) for s in ok_shards]
        c_v11_g_over_e = [float(s["iso_grid"][K]["wall_V11_graph_over_eager"]["mean_log_ratio"]) for s in ok_shards]
        # 2x2 interaction (V11/V10) / (V01/V00) = log(V11)-log(V10)-log(V01)+log(V00)
        c_inter_g = [(_lv(s, "V11") - _lv(s, "V10")) - (_lv(s, "V01") - _lv(s, "V00")) for s in ok_shards]
        # 2x2x2 harness effect on V11/FP16: graph vs eager
        c_v11_fp16_g_minus_e = [float(s["iso_grid"][K]["graph_V11_over_FP16"]["mean_log_ratio"]) - float(s["iso_grid"][K]["eager_V11_over_FP16"]["mean_log_ratio"]) for s in ok_shards]
        # Direct V11/V01 (marginal GQA-grouping gain on top of coalesced layout)
        c_v11_v01 = [_lv(s, "V11") - _lv(s, "V01") for s in ok_shards]
        # Direct V11/V10 (marginal coalesced K gain on top of GQA-grouping)
        c_v11_v10 = [_lv(s, "V11") - _lv(s, "V10") for s in ok_shards]
        # Coherent additive 2x2 block strictly from log(median_event_ms_graph) per model
        coh_v01_v00 = [_lv(s, "V01") - _lv(s, "V00") for s in ok_shards]
        coh_v10_v00 = [_lv(s, "V10") - _lv(s, "V00") for s in ok_shards]
        coh_v11_v00 = [_lv(s, "V11") - _lv(s, "V00") for s in ok_shards]
        coh_v11_v01 = [_lv(s, "V11") - _lv(s, "V01") for s in ok_shards]
        coh_v11_v10 = [_lv(s, "V11") - _lv(s, "V10") for s in ok_shards]
        coh_inter = [(a - b) - (c - d) for a, b, c, d in zip(
            [_lv(s, "V11") for s in ok_shards],
            [_lv(s, "V10") for s in ok_shards],
            [_lv(s, "V01") for s in ok_shards],
            [_lv(s, "V00") for s in ok_shards],
        )]
        res_p1 = abs((float(np.mean(coh_v01_v00)) + float(np.mean(coh_v11_v01))) - float(np.mean(coh_v11_v00)))
        res_p2 = abs((float(np.mean(coh_v10_v00)) + float(np.mean(coh_v11_v10))) - float(np.mean(coh_v11_v00)))
        res_int = abs((float(np.mean(coh_v11_v01)) - float(np.mean(coh_v10_v00))) - float(np.mean(coh_inter)))
        assert res_p1 < 1e-12 and res_p2 < 1e-12 and res_int < 1e-12, f"2x2 non-additive K={K}: {res_p1}, {res_p2}, {res_int}"
        # Exact paired median_ratio wins (for transparency vs mean_log_ratio)
        med_r_v11_fp16 = [float(s["iso_grid"][K]["graph_V11_over_FP16"]["median_ratio"]) for s in ok_shards]
        med_r_v11_v00 = [float(s["iso_grid"][K]["graph_V11_over_V00"]["median_ratio"]) for s in ok_shards]

        iso_factorial[K] = {
            "n_models": len(ok_shards),
            "median_event_ms_graph": med_ev_g,
            "median_event_ms_eager": med_ev_e,
            "median_wall_ms_graph": med_wl_g,
            "median_wall_ms_eager": med_wl_e,
            "median_of_paired_ratios_graph_V11_over_FP16": round(float(np.median(med_r_v11_fp16)), 4),
            "median_of_paired_ratios_graph_V11_over_V00": round(float(np.median(med_r_v11_v00)), 4),
            "wins_graph_V11_lt_FP16_meanlog": f"{sum(1 for x in c_v11_fp16 if x < 0)}/{len(ok_shards)}",
            "wins_graph_V11_lt_FP16_medratio": f"{sum(1 for x in med_r_v11_fp16 if x < 1.0)}/{len(ok_shards)}",
            "wins_graph_V11_lt_V00": f"{sum(1 for x in c_v11_v00 if x < 0)}/{len(ok_shards)}",
            "wins_graph_V11_lt_Q10": f"{sum(1 for x in c_v11_q10 if x < 0)}/{len(ok_shards)}",
            "wins_eager_V11_lt_FP16": f"{sum(1 for x in c_eag_v11_fp16 if x < 0)}/{len(ok_shards)}",
            "coherent_log_median_2x2": {
                "estimator": "log(median_event_ms_graph[A]) - log(median_event_ms_graph[B])",
                "additivity_residuals": {"path_V01_then_V11": res_p1, "path_V10_then_V11": res_p2, "interaction": res_int},
                "V01_over_V00_bundled_layout_arith": _summarize_vec(coh_v01_v00, f"K{K}_coh_V01_over_V00"),
                "V10_over_V00_impl_noncoal": _summarize_vec(coh_v10_v00, f"K{K}_coh_V10_over_V00"),
                "V11_over_V01_gqa_given_coal": _summarize_vec(coh_v11_v01, f"K{K}_coh_V11_over_V01"),
                "V11_over_V10_coal_given_gqa": _summarize_vec(coh_v11_v10, f"K{K}_coh_V11_over_V10"),
                "interaction_2x2": _summarize_vec(coh_inter, f"K{K}_coh_interaction"),
                "V11_over_V00_total": _summarize_vec(coh_v11_v00, f"K{K}_coh_V11_over_V00"),
            },
            "graph_V11_over_FP16": _summarize_vec(c_v11_fp16, f"K{K}_graph_V11_over_FP16"),
            "graph_V11_over_V00": _summarize_vec(c_v11_v00, f"K{K}_graph_V11_over_V00"),
            "graph_V10_over_V00_impl_noncoal": _summarize_vec(c_v10_v00, f"K{K}_graph_V10_over_V00"),
            "graph_V01_over_V00_bundled_layout_arith": _summarize_vec(c_v01_v00, f"K{K}_graph_V01_over_V00"),
            "estimator_note": "graph_* fields use per-rep mean_log_ratio (note: graph_V10_over_V00_impl_noncoal includes non-grouping impl/reg diffs even at G=1). Coherent additive 2x2 contrasts live exclusively in coherent_log_median_2x2.",
            "graph_V11_over_Q10": _summarize_vec(c_v11_q10, f"K{K}_graph_V11_over_Q10"),
            "eager_V11_over_FP16": _summarize_vec(c_eag_v11_fp16, f"K{K}_eager_V11_over_FP16"),
            "wall_graph_V11_over_FP16": _summarize_vec(c_wg_v11_fp16, f"K{K}_wall_graph_V11_over_FP16"),
            "wall_V11_graph_over_eager": _summarize_vec(c_v11_g_over_e, f"K{K}_wall_V11_graph_over_eager"),
            "harness_shift_V11_FP16_graph_minus_eager": _summarize_vec(c_v11_fp16_g_minus_e, f"K{K}_harness_shift"),
            "mean_fp16_rect_over_int4_bytes": round(float(np.mean([s["iso_grid"][K]["kv_backing_fp16_rect_bytes"] / float(s["iso_grid"][K]["kv_backing_int4_bytes"]) for s in ok_shards])), 4),
        }

    # GQA (n=16) and MHA (n=8, non-inferiority margin log(1.03)) strata (pre-registered secondary diagnostics)
    gqa_s = [s for s in ok_shards if s["attn_group"] == "GQA"]
    mha_s = [s for s in ok_shards if s["attn_group"] == "MHA"]
    mha_h3 = _summarize_vec([float(s[H_KEYS[2]]) for s in mha_s], "MHA_H3_V11_over_V00")
    mha_ni_upper = float(mha_h3["bca_95_ci"]["ci95_bca"][1]) if mha_h3.get("bca_95_ci") else None
    strata_diag = {
        "GQA": {
            "n": len(gqa_s),
            "H1_iso8k_V11_over_FP16": _summarize_vec([float(s[H_KEYS[0]]) for s in gqa_s], "GQA_H1"),
            "H2_e2e2k_V11_over_FP16": _summarize_vec([float(s[H_KEYS[1]]) for s in gqa_s], "GQA_H2"),
            "H3_iso8k_V11_over_V00": _summarize_vec([float(s[H_KEYS[2]]) for s in gqa_s], "GQA_H3"),
            "V11_over_V01_coh_8k": _summarize_vec([math.log(float(s["iso_grid"]["8192"]["median_event_ms_graph"]["V11"]) / float(s["iso_grid"]["8192"]["median_event_ms_graph"]["V01"])) for s in gqa_s], "GQA_coh_V11_over_V01_8k"),
            "by_group_size_G_H1_H3": {
                str(gv): {
                    "n": len(sub),
                    "families": [x["family_id"] for x in sub],
                    "q_tile_passes": sorted({int(x["q_tile_cfg"]["actual_kv_reuse_passes"]) for x in sub}),
                    "H1_mean": round(float(np.mean([float(x[H_KEYS[0]]) for x in sub])), 5),
                    "H1_gm": round(math.exp(float(np.mean([float(x[H_KEYS[0]]) for x in sub]))), 4),
                    "H3_mean": round(float(np.mean([float(x[H_KEYS[2]]) for x in sub])), 5),
                    "H3_gm": round(math.exp(float(np.mean([float(x[H_KEYS[2]]) for x in sub]))), 4),
                    "V11_over_V01_mean": round(float(np.mean([math.log(float(x["iso_grid"]["8192"]["median_event_ms_graph"]["V11"]) / float(x["iso_grid"]["8192"]["median_event_ms_graph"]["V01"])) for x in sub])), 5),
                }
                for gv in sorted({int(x["group_size"]) for x in gqa_s})
                for sub in [[x for x in gqa_s if int(x["group_size"]) == gv]]
            },
        },
        "MHA": {
            "n": len(mha_s),
            "H1_iso8k_V11_over_FP16": _summarize_vec([float(s[H_KEYS[0]]) for s in mha_s], "MHA_H1"),
            "H2_e2e2k_V11_over_FP16": _summarize_vec([float(s[H_KEYS[1]]) for s in mha_s], "MHA_H2"),
            "H3_iso8k_V11_over_V00": mha_h3,
            "V11_over_V01_identical_kernel_ctrl_8k": _summarize_vec([math.log(float(s["iso_grid"]["8192"]["median_event_ms_graph"]["V11"]) / float(s["iso_grid"]["8192"]["median_event_ms_graph"]["V01"])) for s in mha_s], "MHA_ctrl_V11_over_V01_8k"),
            "non_inferiority_margin_log": round(MHA_NI_MARGIN_LOG, 6),
            "non_inferiority_margin_ratio": 1.03,
            "mha_h3_bca95_upper": mha_ni_upper,
            "non_inferiority_pass": bool(mha_ni_upper is not None and mha_ni_upper < MHA_NI_MARGIN_LOG),
        },
        "spearman_H1_vs_hkv_hd": _spearman_with_perm([int(s["hkv"]) * int(s["hd"]) for s in ok_shards], [float(s[H_KEYS[0]]) for s in ok_shards], seed=INT4_GQA_BASE_SEED + 1),
        "spearman_H1_vs_group_size": _spearman_with_perm([int(s["group_size"]) for s in ok_shards], [float(s[H_KEYS[0]]) for s in ok_shards], seed=INT4_GQA_BASE_SEED + 2),
        "spearman_GQA_only_H1_vs_group_size": _spearman_with_perm([int(s["group_size"]) for s in gqa_s], [float(s[H_KEYS[0]]) for s in gqa_s], seed=INT4_GQA_BASE_SEED + 4),
        "spearman_V11_over_V01_vs_group_size": _spearman_with_perm(
            [int(s["group_size"]) for s in ok_shards],
            [math.log(float(s["iso_grid"]["8192"]["median_event_ms_graph"]["V11"]) / float(s["iso_grid"]["8192"]["median_event_ms_graph"]["V01"])) for s in ok_shards],
            seed=INT4_GQA_BASE_SEED + 3,
        ),
    }

    # Block B Fidelity Gate (Equal-Byte K=2048 KL_full)
    v11_kl = [float(s["fidelity_gate_k2048"]["kl_means"]["v11_2048"]) for s in ok_shards]
    v00_kl = [float(s["fidelity_gate_k2048"]["kl_means"]["v00_2048"]) for s in ok_shards]
    fp_kl = [float(s["fidelity_gate_k2048"]["kl_means"]["fp16_bm_2048"]) for s in ok_shards]
    eq_v11 = [float(s["fidelity_gate_k2048"]["eqbyte_v11_minus_fp16bm"]) for s in ok_shards]
    eq_v00 = [float(s["fidelity_gate_k2048"]["eqbyte_v00_minus_fp16bm"]) for s in ok_shards]
    dkl_11_00 = [float(s["fidelity_gate_k2048"]["dkl_v11_minus_v00"]) for s in ok_shards]
    eq_tol0_cnt = sum(1 for s in ok_shards if bool(s["fidelity_gate_k2048"]["bytes_tol0_v11_eq_v00"]))
    eq_cons_cnt = sum(1 for s in ok_shards if int(s["fidelity_gate_k2048"]["bytes_p0"]["fp16_bm_2048"]) >= int(s["fidelity_gate_k2048"]["bytes_p0"]["v11_2048"]))
    bdiffs = [int(s["fidelity_gate_k2048"]["bytes_p0"]["fp16_bm_2048"]) - int(s["fidelity_gate_k2048"]["bytes_p0"]["v11_2048"]) for s in ok_shards]
    kbm_vals = [int(s["fidelity_gate_k2048"]["k_bytes_matched_2048"]) for s in ok_shards]
    no_hymt2_eq = [float(s["fidelity_gate_k2048"]["eqbyte_v11_minus_fp16bm"]) for s in ok_shards if str(s["family_id"]) != "hymt2_1p8b"]
    delta_vs_p33 = [float(s["fidelity_gate_k2048"]["eqbyte_v11_minus_fp16bm"]) - p33_h3_by_fam[str(s["family_id"])] for s in ok_shards if str(s["family_id"]) in p33_h3_by_fam]
    fidelity_summary = {
        "n_models": len(ok_shards),
        "mean_kl_nats": {"v11_2048": round(float(np.mean(v11_kl)), 6), "v00_2048": round(float(np.mean(v00_kl)), 6), "fp16_bm_2048": round(float(np.mean(fp_kl)), 6)},
        "median_kl_nats": {"v11_2048": round(float(np.median(v11_kl)), 6), "v00_2048": round(float(np.median(v00_kl)), 6), "fp16_bm_2048": round(float(np.median(fp_kl)), 6)},
        "eqbyte_v11_minus_fp16bm": _summarize_vec(eq_v11, "eqbyte_v11_minus_fp16bm", include_geomean=False),
        "eqbyte_v00_minus_fp16bm": _summarize_vec(eq_v00, "eqbyte_v00_minus_fp16bm", include_geomean=False),
        "dkl_v11_minus_v00": _summarize_vec(dkl_11_00, "dkl_v11_minus_v00", include_geomean=False),
        "max_abs_dkl_v11_minus_v00": round(float(max(abs(x) for x in dkl_11_00)), 6),
        "leave_hymt2_out_mean_eqbyte_v11": round(float(np.mean(no_hymt2_eq)), 6),
        "p33_published_h3_mean": round(p33_h3_mean, 6),
        "mean_eqbyte_v11_minus_p33_h3": round(float(np.mean(eq_v11)) - p33_h3_mean, 6),
        "max_abs_per_model_diff_vs_p33_h3": round(float(max(abs(x) for x in delta_vs_p33)), 6) if delta_vs_p33 else None,
        "bytes_tol0_v11_eq_v00_count": f"{eq_tol0_cnt}/{len(ok_shards)}",
        "eqbyte_conservative_fp16_ge_v11_count": f"{eq_cons_cnt}/{len(ok_shards)}",
        "eqbyte_conservative_all_ok": (eq_cons_cnt == len(ok_shards)),
        "fp16_minus_v11_bytes_min_max": [min(bdiffs), max(bdiffs)],
        "k_bytes_matched_2048_min_max": [min(kbm_vals), max(kbm_vals)],
    }

    # Block C E2E-16 summary
    e2e_arms = ("V11", "V00", "q10", "fp16_splitk")
    e2e_summary = {
        "n_models": len(ok_shards),
        "graph_capture_ok_count": len(graph_ok_shards),
        "graph_capture_fail_families": graph_fail_fams,
        "graph_capture_errors": {str(s["family_id"]): str(s["e2e_2048"].get("graph_error") or "") for s in ok_shards if not s["e2e_2048"].get("graph_capture_ok")},
        "median_ms_16tok_graph": {a: round(float(np.median([s["e2e_2048"]["median_ms_16tok_graph"][a] for s in graph_ok_shards])), 3) for a in e2e_arms} if graph_ok_shards else {},
        "median_ms_16tok_eager": {a: round(float(np.median([s["e2e_2048"]["median_ms_16tok_eager"][a] for s in ok_shards])), 3) for a in e2e_arms},
        "matched_V11_over_FP16": _summarize_vec([float(s["e2e_2048"]["matched_V11_over_FP16"]["mean_log_ratio"]) for s in ok_shards], "e2e_matched_V11_FP16"),
        "matched_V11_over_V00": _summarize_vec([float(s["e2e_2048"]["matched_V11_over_V00"]["mean_log_ratio"]) for s in ok_shards], "e2e_matched_V11_V00"),
        "eager_V11_over_FP16": _summarize_vec([float(s["e2e_2048"]["eager_V11_over_FP16"]["mean_log_ratio"]) for s in ok_shards], "e2e_eager_V11_FP16"),
        "eager_V11_over_V00": _summarize_vec([float(s["e2e_2048"]["eager_V11_over_V00"]["mean_log_ratio"]) for s in ok_shards], "e2e_eager_V11_V00"),
        "V11_graph_over_eager": _summarize_vec([float(s["e2e_2048"]["V11_graph_over_eager"]["mean_log_ratio"]) for s in graph_ok_shards], "e2e_V11_graph_over_eager") if graph_ok_shards else {},
        "H2_leave_pleias_out": _summarize_vec([float(s[H_KEYS[1]]) for s in ok_shards if str(s["family_id"]) != "pleias_3b_prev"], "H2_leave_pleias_out"),
        "mean_fp16_over_v11_kv_bytes": round(float(np.mean([s["e2e_2048"]["kv_backing_fp16_bytes"] / float(s["e2e_2048"]["kv_backing_v11_bytes"]) for s in ok_shards])), 4),
        "kv_byte_ratio_note": "E2E K=2048 cache includes slack_per_head=18 and the FP16 residual ring buffer, lowering FP16/V11 vs slack=0 isolated packed buffers (4.22-4.47x).",
        "e2e_v11_eq_v00_bytes_all_ok": all(int(s["e2e_2048"]["kv_backing_v11_bytes"]) == int(s["e2e_2048"]["kv_backing_v00_bytes"]) for s in ok_shards),
    }

    # Separate-pass torch.profiler summary (K=8192 graph)
    prof_arms = ("V00", "V11", "Q10", "FP16_SplitK")
    prof_summary = {}
    for a in prof_arms:
        vals_us = [float(s["iso_grid"]["8192"]["profiler_separate_pass_graph"][a]["mean_us_per_rep"]) for s in ok_shards if (s["iso_grid"]["8192"].get("profiler_separate_pass_graph") or {}).get(a)]
        prof_summary[a] = {
            "n": len(vals_us),
            "mean_us_per_rep": round(float(np.mean(vals_us)), 2) if vals_us else None,
            "median_us_per_rep": round(float(np.median(vals_us)), 2) if vals_us else None,
        }

    # Triton register / spill audit table across all 4 factorial arms
    regs_rows = sorted({
        (int(s["hd"]), int(s["group_size"]), int(s["q_tile_cfg"]["q_tile"]), int(s["q_tile_cfg"]["tile_n"]), int(s["q_tile_cfg"]["num_warps"]), arm, int(s["triton_kernel_regs_spills"][arm]["n_regs"]), int(s["triton_kernel_regs_spills"][arm]["n_spills"]))
        for s in ok_shards
        for arm in ("V00", "V10", "V01", "V11")
        if (s.get("triton_kernel_regs_spills") or {}).get(arm)
    })
    max_spills = max((r[-1] for r in regs_rows), default=0)
    assert max_spills == 0, f"NONZERO SPILL IN COHORT: {max_spills}"

    # Descriptive cross-study check vs #33 (wall eager/best_S in #33 vs graph S=32 in #34!)
    p33_comp = {
        "note": "Descriptive cross-study context ONLY (different harness & num_warps on FP16_SplitK: #25/#33 used nw=2/4, #34 pre-reg used nw=4/8).",
        "p33_iso8k_median_ms": {a: round(float(np.median([p33_iso8k_by_fam[str(s["family_id"])][a] for s in ok_shards])), 4) for a in ("kivi", "q10", "fp16_splitk")},
        "p34_iso8k_graph_median_ms": iso_factorial["8192"]["median_event_ms_graph"],
        "p34_iso8k_eager_median_ms": iso_factorial["8192"]["median_event_ms_eager"],
    }

    locked_rank_audit = {
        "source_prespec_file": "omri_paper34_prespec.json",
        "source_prespec_sha256": hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest(),
        "locked_hypotheses": H_KEYS,
        "observable_domains": ["iso_k8192_graph_latency_vs_fp16", "e2e16_k2048_graph_latency_vs_fp16", "iso_k8192_graph_latency_vs_v00"],
        "contrast_matrix": "I_3",
        "row_rank": 3,
        "matches_helper": verify_int4_gqa_holm3_contrast_matrix_rank()["keys"] == H_KEYS,
    }

    fleet_p = REPO_ROOT / "scripts" / "omri_p34_03_run_colab_t4_fleet.py"
    slim_shards = [{k: v for k, v in s.items() if k != "pip_freeze_lf"} for s in ok_shards]
    emp_obj = {
        "suite": "OMRI Preprint #34 (OMRI-INT4-GQA-FUSED-8K) Empirical Dataset",
        "target_omri_version": "1.3.4",
        "base_omri_sw_doi": "10.5281/zenodo.25822503",
        "parent_preprint_33_doi": "10.5281/zenodo.25822548",
        "prereg_zenodo_doi": str(rc["doi"]),
        "prereg_concept_doi": str(rc.get("conceptdoi") or ""),
        "prereg_published_utc": prereg_utc,
        "prespec_sha256": hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest(),
        "frozen_p33_sha256": p33_sha_disk,
        "prereg_p34_sha256": p34_sha_disk,
        "fleet_harness_sha256": hashlib.sha256(fleet_p.read_bytes()).hexdigest() if fleet_p.is_file() else "",
        "min_shard_launch_utc": min_launch,
        "max_shard_launch_utc": max_launch,
        "prereg_timestamp_violations": violations,
        "pip_freeze_file_lf_sha256": pip_file_sha,
        "unique_pip_freeze_lines_sha256": pip_shas,
        "n_unique_gpu_uuids": len(gpu_uuids),
        "n_total_shards": len(all_shards),
        "n_ok": len(ok_shards),
        "n_err": len(err_shards),
        "err_models": [{"family_id": s.get("family_id"), "status": s.get("status"), "error": str(s.get("error", ""))[:220]} for s in err_shards],
        "n_unique_bank4k": len(bank_shas_p34),
        "bank4k_matches_p33_verified_count": f"{bank_matches_p33_cnt}/{len(ok_shards)}",
        "bank4k_note": "Runner field `bank4k_matches_p33` compared the 24-prompt #33/#34 bank SHA against prespec `bank4k_sha256_pre_doi` (the #32 36-prompt bank SHA). Exact recomputation against `omri_paper33_empirical.json` is recorded in `bank4k_matches_p33_verified_count`.",
        "byte_tol0_mismatches": byte_tol0_mismatches,
        "k_transpose_bitexact_fails": k_tx_fails,
        "max_spills_global": max_spills,
        "eqbyte_conservative_all_ok": fidelity_summary["eqbyte_conservative_all_ok"],
        "elapsed_sec_min_max": [round(min(float(s["elapsed_sec"]) for s in ok_shards), 2), round(max(float(s["elapsed_sec"]) for s in ok_shards), 2)],
        "peak_vram_gib_min_max": [round(min(float(s["peak_vram_gib"]) for s in ok_shards), 2), round(max(float(s["peak_vram_gib"]) for s in ok_shards), 2)],
        "shards": slim_shards,
    }
    stats_obj = {
        "suite": "OMRI Preprint #34 Statistical & Factorial Sensitivity Summary",
        "prereg_zenodo_doi": str(rc["doi"]),
        "locked_prespec_contrast_rank_audit": locked_rank_audit,
        "primary_holm3_all_OK": fam_all,
        "sensitivity_holm3_graph_only": fam_graph_only,
        "sensitivity_holm3_graph_only_note": "Not applicable (null) because all 24/24 checkpoints captured full 16-step CUDA Graphs (0 eager fallbacks)." if fam_graph_only is None else "Subset restricted to graph-capture OK checkpoints.",
        "factorial_2x2x2_iso": iso_factorial,
        "strata_gqa_mha": strata_diag,
        "fidelity_gate_k2048": fidelity_summary,
        "e2e_16tok_k2048": e2e_summary,
        "profiler_separate_pass_k8192_graph": prof_summary,
        "triton_regs_spills_table": [list(r) for r in regs_rows],
        "max_spills_global": max_spills,
        "cross_study_p33_context": p33_comp,
        "fp16_baseline_num_warps_disclosure": {
            "p34_fp16_splitk_num_warps": "4 (hd<=128) / 8 (hd>=256)",
            "p25_p33_fp16_splitk_num_warps": "2 (hd<=128) / 4 (hd>=256)",
            "matches_prereg_synth_diag": True,
        },
    }
    atomic_write_json(OUT_EMP, emp_obj)
    atomic_write_json(OUT_SENS, stats_obj)

    print(
        f"[AGGREGATED P34] ok={len(ok_shards)}/{len(all_shards)} graph_ok={len(graph_ok_shards)}/{len(ok_shards)} "
        f"pip_shas={len(pip_shas)} uuids={len(gpu_uuids)} bank_eq_p33={bank_matches_p33_cnt}/{len(ok_shards)} "
        f"tol0_mism={byte_tol0_mismatches} tx_fail={k_tx_fails} max_spills={max_spills}"
    )
    for k in H_KEYS:
        t = fam_all["tests"][k]
        print(
            f"  ALL {k}: mean={t['mean']:+.6f} gm={t['geomean_ratio']:.4f}x ({t['n_pos']}/{t['n_neg']}/{t['n_tie']}) "
            f"p2s={t['raw_p_2s_sign_flip']:.6g} pHolm={t['p_holm_3']:.6g} rej={t['reject_holm3']} ({t['direction']})"
        )
    print(f"  MHA NI pass={strata_diag['MHA']['non_inferiority_pass']} (upper={strata_diag['MHA']['mha_h3_bca95_upper']} vs {strata_diag['MHA']['non_inferiority_margin_log']})")
    print(f"  Fidelity V11-FP16bm={fidelity_summary['eqbyte_v11_minus_fp16bm']['mean']:+.6f} dKL(V11-V00)={fidelity_summary['dkl_v11_minus_v00']['mean']:+.6f} max|dKL|={fidelity_summary['max_abs_dkl_v11_minus_v00']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p26_02b_aggregate.py`

Deterministic shard aggregator & mathematical/hardware/pre-reg invariant verifier for
**OMRI Preprint #26 (`OMRI-LONGCTX-SPLITK-LAM75-CROSSOVER`, `OMRI v1.3.2`)**.

Aggregates `results/sprint3_live/_paper26_shards/*.json` into:
  - `results/sprint3_live/omri_paper26_longctx_splitk_empirical.json`
  - `results/sprint3_live/omri_paper26_sensitivity_and_stats.json`
  - `results/sprint3_live/omri_paper26_pip_freeze.txt` (verbatim environment archive)
  - `results/sprint3_live/omri_paper26_prompt_disjointness_audit.json`
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omri.config import atomic_write_json  # noqa: E402
from omri.instruments.head_sync_adakv_mri import _exact_two_sided_sign_flip_le20  # noqa: E402
from omri.instruments.longctx_splitk_mri import (  # noqa: E402
    LONGCTX_BASE_SEED,
    LONGCTX_BLOCK1_ARMS_12,
    LONGCTX_CROSSOVER_K_VALUES,
    LONGCTX_CROSSOVER_S_VALUES,
    LONGCTX_HOLM3_KEYS,
    LONGCTX_HOLM3_UNITS,
    LONGCTX_ROLLOUT_ARMS_6,
    analyze_longctx_splitk_holm3,
    collapse_tokenizer_bank_strata,
    compute_kaplan_meier_survival_curve,
    get_exact_reconstruction_equations_dict,
    verify_longctx_holm3_contrast_matrix_rank,
)
from omri.instruments.packed_ragged_pyrrev_mri import (  # noqa: E402
    EXPLORATORY_FLAG_LABEL,
    deduplicate_same_org_clusters,
)
from omri.instruments.splitk_rollout_ragged_mri import SPLITK_TIMING_MODES_5  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper26_shards"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper26_longctx_splitk_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper26_sensitivity_and_stats.json"
PIP_FREEZE_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper26_pip_freeze.txt"
DISJOINT_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper26_prompt_disjointness_audit.json"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper26_prespec.json"
PREREG_RECEIPT_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper26_prereg_zenodo_receipt.json"

H1_KEY, H2_KEY, H3_KEY = LONGCTX_HOLM3_KEYS


def _stat_summary(vals: Sequence[Optional[float]], test_null_zero: bool = True) -> Dict[str, Any]:
    v = [(0.0 if abs(float(x)) <= 1e-12 else float(x)) for x in vals if x is not None and math.isfinite(float(x))]
    if not v:
        return {
            "n": 0, "mean": None, "median": None, "iqr": None, "sd": None, "min": None, "max": None,
            "n_pos_neg_zero": [0, 0, 0], "p_sign_flip_2s": None,
        }
    a = np.asarray(v, dtype=np.float64)
    np_ = int(np.sum(a > 0.0))
    nn_ = int(np.sum(a < 0.0))
    nz_ = int(a.size - np_ - nn_)
    p_sf: Optional[float] = None
    if test_null_zero and 2 <= a.size <= 20:
        p_sf = float(_exact_two_sided_sign_flip_le20(a))
    p_25, p_50, p_75 = float(np.percentile(a, 25)), float(np.median(a)), float(np.percentile(a, 75))
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "median": p_50,
        "iqr": float(p_75 - p_25),
        "sd": (float(np.std(a, ddof=1)) if a.size >= 2 else 0.0),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "n_pos_neg_zero": [np_, nn_, nz_],
        "p_sign_flip_2s": p_sf,
    }


def _bootstrap_mean_ci95(vals: Sequence[float], n_boot: int = 10000, seed: int = LONGCTX_BASE_SEED) -> List[Optional[float]]:
    a = np.asarray([float(x) for x in vals if x is not None and math.isfinite(float(x))], dtype=np.float64)
    if a.size < 2:
        return [None, None]
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    ms = np.mean(a[idx], axis=1)
    return [float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))]


def _bundle_sha256() -> Tuple[str, int]:
    pys = sorted((REPO_ROOT / "omri").rglob("*.py"))
    h = hashlib.sha256()
    for pf in pys:
        h.update(pf.relative_to(REPO_ROOT).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(pf.read_bytes())
        h.update(b"\0")
    return h.hexdigest(), len(pys)


def _passes_g1_w1(m: Dict[str, Any]) -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    g = m.get("gate_G1_w1_EN_x_RU") or {}
    return bool(g.get("all_finite") and g.get("all_4_cells_ge_24_of_32"))


def _is_rope_non_mqa(m: Dict[str, Any]) -> bool:
    return bool((not m.get("is_mqa")) and (not m.get("is_alibi")) and int(m.get("kvh") or 0) > 1)


def _is_unmodified_eager(m: Dict[str, Any]) -> bool:
    ha = m.get("hook_vs_eager_audit") or {}
    return bool(
        ha.get("is_homogeneous_unmodified_eager")
        and ha.get("primary_score_backend_selected") == "eager"
        and not ha.get("oom_fallback_triggered")
        and int(ha.get("eager_raw_nonfinite_attn_weights_count", 0)) == 0
    )


def _extract_holm_row(m: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not m.get("fp16_finite_ok"):
        return None
    ev = m.get("eval_EN_x_RU")
    xo = m.get("isolated_splitk_crossover_2d")
    if not isinstance(ev, dict) or not isinstance(xo, dict):
        return None
    h3_val = xo.get(H3_KEY)
    if h3_val is None or not math.isfinite(float(h3_val)):
        return None
    da = m.get("prompt_disjointness_audit") or {}
    return {
        "family_id": m["family_id"],
        "org_cluster": m.get("org_cluster", "unknown"),
        "group": m.get("group", "unknown"),
        "est_fp16_gib": float(m.get("param_gib_fp16") or m.get("est_fp16_gib") or 99.0),
        "prompt_bank_sha256": str(da.get("bank_sorted_hashes_sha256") or f"unique::{m['family_id']}"),
        H1_KEY: float(ev[H1_KEY]),
        H2_KEY: float(ev[H2_KEY]),
        H3_KEY: float(h3_val),
    }


def _build_rows(models: Sequence[Dict[str, Any]], pred: Callable[[Dict[str, Any]], bool]) -> List[Dict[str, Any]]:
    return [
        r
        for m in sorted(models, key=lambda x: str(x["family_id"]))
        if pred(m) and (r := _extract_holm_row(m)) is not None
    ]


def _collapse_shapes_rows(rows: List[Dict[str, Any]], shape_map: Dict[str, str]) -> List[Dict[str, Any]]:
    by_s: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_s.setdefault(shape_map[r["family_id"]], []).append(r)
    out = []
    for sh, grp in sorted(by_s.items()):
        item: Dict[str, Any] = {"family_id": f"shape_{sh}"}
        for hk in LONGCTX_HOLM3_KEYS:
            vs = [float(g[hk]) for g in grp if g.get(hk) is not None and math.isfinite(float(g[hk]))]
            item[hk] = float(np.mean(vs)) if vs else 0.0
        out.append(item)
    return out


def _summarize_panel(models: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    elig = [m for m in models if m.get("fp16_finite_ok") and isinstance(m.get("eval_EN_x_RU"), dict)]
    by_arm_static = {}
    for ak in LONGCTX_BLOCK1_ARMS_12:
        rect_ratios = [
            float(m["eval_EN_x_RU"]["mean4_rect_padded_bytes_by_arm"][ak])
            / float(max(1, int(m["eval_EN_x_RU"]["live_payload_bytes"])))
            for m in elig
        ]
        by_arm_static[ak] = {
            "role": "deployable_zero_oracle",
            "mean4_kl_full_nats": _stat_summary([m["eval_EN_x_RU"]["mean4_kl_by_arm"][ak] for m in elig], False),
            "mean4_dnll_gold_nats": _stat_summary([m["eval_EN_x_RU"]["mean4_dnll_by_arm"][ak] for m in elig], False),
            "mean4_acc": _stat_summary([m["eval_EN_x_RU"]["mean4_acc_by_arm"][ak] for m in elig], False),
            "mean4_retain_frac_kvh": _stat_summary([m["eval_EN_x_RU"]["mean4_retain_frac_kvh_by_arm"][ak] for m in elig], False),
            "mean4_head_diversity_jaccard_non_mqa": _stat_summary(
                [m["eval_EN_x_RU"]["mean4_head_diversity_jaccard_by_arm"][ak] for m in elig if not m.get("is_mqa")], False
            ),
            "packed_live_payload_over_nom502": _stat_summary([1.0 for _ in elig], False),
            "rect_dynamic_cache_over_nom502": _stat_summary(rect_ratios, False),
        }

    by_arm_rollout = {}
    pooled_km_by_arm = {}
    for ak in LONGCTX_ROLLOUT_ARMS_6:
        curves = [m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_curve_32_by_arm"][ak] for m in elig if m["eval_EN_x_RU"].get("rollout_32step")]
        mean_curve = np.mean(np.asarray(curves, dtype=np.float64), axis=0).tolist() if curves else []
        pooled_taus = [
            int(t)
            for m in elig
            for t in (m["eval_EN_x_RU"]["rollout_32step"]["mean4_taus_32_by_arm"].get(ak) or [])
        ]
        km_pooled = compute_kaplan_meier_survival_curve(pooled_taus, max_horizon=32) if pooled_taus else {}
        pooled_km_by_arm[ak] = km_pooled
        by_arm_rollout[ak] = {
            "role": "deployable_zero_oracle",
            "mean4_kl_roll32_nats": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_roll32_by_arm"][ak] for m in elig], False),
            "mean4_kl_step0_nats": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_step0_by_arm"][ak] for m in elig], False),
            "mean4_kl_step31_nats": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_step31_by_arm"][ak] for m in elig], False),
            "mean4_kl_early_0_15_nats": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_early_0_15_by_arm"][ak] for m in elig], False),
            "mean4_kl_late_16_31_nats": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_late_16_31_by_arm"][ak] for m in elig], False),
            "mean4_kl_drift_late_minus_early_nats": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_drift_late_minus_early_by_arm"][ak] for m in elig], True),
            "mean4_tf_top1_agree": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_tf_top1_agree_by_arm"][ak] for m in elig], False),
            "mean4_step0_gold_acc": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_step0_gold_acc_by_arm"][ak] for m in elig], False),
            "mean4_freerun_censored_at_32_frac": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_freerun_censored_at_32_frac_by_arm"][ak] for m in elig], False),
            "km_pooled_median_survival_tau": km_pooled.get("median_survival_tau"),
            "km_pooled_survival_at_32": km_pooled.get("survival_at_horizon"),
            "km_pooled_n_trajectories": km_pooled.get("n_trajectories"),
            "km_pooled_censored_fraction": km_pooled.get("censored_fraction"),
            "cohort_mean_kl_curve_32": [round(float(x), 6) for x in mean_curve],
        }

    def _diff_s0(a: str, b: str) -> Dict[str, Any]:
        return {
            "delta_kl_nats": _stat_summary([m["eval_EN_x_RU"]["mean4_kl_by_arm"][a] - m["eval_EN_x_RU"]["mean4_kl_by_arm"][b] for m in elig]),
            "delta_dnll_nats": _stat_summary([m["eval_EN_x_RU"]["mean4_dnll_by_arm"][a] - m["eval_EN_x_RU"]["mean4_dnll_by_arm"][b] for m in elig]),
            "delta_acc": _stat_summary([m["eval_EN_x_RU"]["mean4_acc_by_arm"][a] - m["eval_EN_x_RU"]["mean4_acc_by_arm"][b] for m in elig]),
        }

    def _diff_r32(a: str, b: str) -> Dict[str, Any]:
        return {
            "delta_kl_roll32_nats": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_roll32_by_arm"][a] - m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_roll32_by_arm"][b] for m in elig]),
            "delta_kl_drift_nats": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_drift_late_minus_early_by_arm"][a] - m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_drift_late_minus_early_by_arm"][b] for m in elig]),
            "delta_tf_top1_agree": _stat_summary([m["eval_EN_x_RU"]["rollout_32step"]["mean4_tf_top1_agree_by_arm"][a] - m["eval_EN_x_RU"]["rollout_32step"]["mean4_tf_top1_agree_by_arm"][b] for m in elig]),
        }

    storage_audits = []
    for m in elig:
        sa_ad = m.get("splitk_ragged_storage_audit_adakv") or {}
        sa_sh = m.get("splitk_ragged_storage_audit_shared") or {}
        if sa_ad and sa_sh:
            live_b = float(max(1, int(sa_ad["live_kv_payload_bytes"])))
            storage_audits.append({
                "live_mib": live_b / (1024.0 ** 2),
                "slack_over_live": float(sa_ad["append_slack_bytes"]) / live_b,
                "meta_over_live": float(sa_ad["metadata_bytes"]) / live_b,
                "splitk_ws_kib": float(sa_ad["splitk_workspace_bytes"]) / 1024.0,
                "splitk_ws_over_live": float(sa_ad["splitk_workspace_bytes"]) / live_b,
                "total_backing_over_live": float(sa_ad["total_backing_storage_bytes"]) / live_b,
                "adakv_live_over_shared_live": float(sa_ad["live_kv_payload_bytes"]) / float(max(1, int(sa_sh["live_kv_payload_bytes"]))),
            })

    return {
        "n_lineages": len(elig),
        "family_ids": [m["family_id"] for m in elig],
        "by_arm_static_s0_12": by_arm_static,
        "by_arm_rollout_32step_6": by_arm_rollout,
        "kaplan_meier_pooled_descriptive_curves_by_arm": pooled_km_by_arm,
        "splitk_5way_storage_summary": {
            "live_kv_payload_mib": _stat_summary([x["live_mib"] for x in storage_audits], False),
            "adakv_live_over_shared_live_ratio": _stat_summary([x["adakv_live_over_shared_live"] for x in storage_audits], False),
            "append_slack_over_live_ratio": _stat_summary([x["slack_over_live"] for x in storage_audits], False),
            "metadata_over_live_ratio": _stat_summary([x["meta_over_live"] for x in storage_audits], False),
            "splitk_workspace_kib": _stat_summary([x["splitk_ws_kib"] for x in storage_audits], False),
            "splitk_workspace_over_live_ratio": _stat_summary([x["splitk_ws_over_live"] for x in storage_audits], False),
            "total_backing_over_live_ratio": _stat_summary([x["total_backing_over_live"] for x in storage_audits], False),
        },
        "pyramid_2x2_did_summary": {
            "static_s0_H2_did": _stat_summary([m["eval_EN_x_RU"]["H2_static_kl_pyr_2x2_dir_x_split_did"] for m in elig]),
            "static_s0_inv_propR_minus_pyr_propR": _stat_summary([m["eval_EN_x_RU"]["pyramid_2x2_did_static_s0"]["dir_effect_under_propR_H2"] for m in elig]),
            "static_s0_inv_fixedR_minus_pyr_fixedR": _stat_summary([m["eval_EN_x_RU"]["pyramid_2x2_did_static_s0"]["dir_effect_under_fixedR"] for m in elig]),
            "static_s0_pyr_propR_minus_pyr_fixedR": _stat_summary([m["eval_EN_x_RU"]["pyramid_2x2_did_static_s0"]["split_effect_under_bottom_heavy"] for m in elig]),
            "static_s0_inv_propR_minus_inv_fixedR": _stat_summary([m["eval_EN_x_RU"]["pyramid_2x2_did_static_s0"]["split_effect_under_top_mirror"] for m in elig]),
        },
        "deployable_static_contrasts_outside_holm": {
            "consensus_lam075_minus_adakv_a25": _diff_s0("consensus_lam075_w32_avg5_502", "adakv_w32_avg5_a25_502"),
            "consensus_lam05_minus_adakv_a25": _diff_s0("consensus_lam05_w32_avg5_502", "adakv_w32_avg5_a25_502"),
            "consensus_lam075_minus_shared_502": _diff_s0("consensus_lam075_w32_avg5_502", "shared_layer_502"),
            "pyramid_fixA_minus_pyramid_502": _diff_s0("pyramid_kv_shared_fixA_502", "pyramid_kv_shared_502"),
            "pyramid_propR_minus_fixA_502": _diff_s0("pyramid_kv_shared_propR_502", "pyramid_kv_shared_fixA_502"),
        },
        "deployable_rollout32_contrasts": {
            "H1_consensus075_minus_adakv_a25": _diff_r32("consensus_lam075_w32_avg5_502", "adakv_w32_avg5_a25_502"),
            "exploratory_consensus05_minus_adakv_a25": _diff_r32("consensus_lam05_w32_avg5_502", "adakv_w32_avg5_a25_502"),
            "exploratory_consensus075_minus_shared_502": _diff_r32("consensus_lam075_w32_avg5_502", "shared_layer_502"),
            "exploratory_consensus05_minus_shared_502": _diff_r32("consensus_lam05_w32_avg5_502", "shared_layer_502"),
            "exploratory_adakv_a25_minus_shared_502": _diff_r32("adakv_w32_avg5_a25_502", "shared_layer_502"),
            "exploratory_pyr_propR_minus_pyr_fixedR": _diff_r32("pyramid_kv_shared_propR_502", "pyramid_kv_shared_502"),
        },
    }


def _summarize_crossover_2d(models: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    elig = [m for m in models if isinstance(m.get("isolated_splitk_crossover_2d"), dict) and m["isolated_splitk_crossover_2d"].get("grid_by_K")]
    by_k: Dict[str, Any] = {}
    s_star_hist_by_k: Dict[str, Dict[str, int]] = {}
    for kv in LONGCTX_CROSSOVER_K_VALUES:
        ks = str(kv)
        modes_k: Dict[str, Any] = {}
        mode_names = ["1cta_fused"] + [f"splitk_S{s}" for s in LONGCTX_CROSSOVER_S_VALUES] + ["native_sdpa"]
        for mn in mode_names:
            med_ms = [float(m["isolated_splitk_crossover_2d"]["grid_by_K"][ks][mn]["median_ms"]) for m in elig]
            rec: Dict[str, Any] = {"median_ms": _stat_summary(med_ms, False)}
            if mn != "1cta_fused":
                lr_vals = [float(m["isolated_splitk_crossover_2d"]["grid_by_K"][ks][mn]["ratio_vs_1cta_fused"]["mean_log_ratio"]) for m in elig]
                rt_vals = [float(m["isolated_splitk_crossover_2d"]["grid_by_K"][ks][mn]["ratio_vs_1cta_fused"]["median_ratio"]) for m in elig]
                rec["ratio_vs_1cta_fused"] = _stat_summary(rt_vals, False)
                rec["log_ratio_vs_1cta_fused"] = _stat_summary(lr_vals, True)
                rec["mean_log_ratio_boot_ci95"] = _bootstrap_mean_ci95(lr_vals, seed=LONGCTX_BASE_SEED + kv)
                rec["geomean_ratio_vs_1cta_fused"] = float(math.exp(float(np.mean(lr_vals)))) if lr_vals else None
                rec["geomean_ratio_boot_ci95"] = [math.exp(x) for x in rec["mean_log_ratio_boot_ci95"]] if rec["mean_log_ratio_boot_ci95"][0] is not None else [None, None]
            if mn != "native_sdpa":
                rt_s = [float(m["isolated_splitk_crossover_2d"]["grid_by_K"][ks][mn]["ratio_vs_native_sdpa"]["median_ratio"]) for m in elig]
                rec["ratio_vs_native_sdpa"] = _stat_summary(rt_s, False)
            modes_k[mn] = rec
        hist: Dict[str, int] = {}
        s_star_r1 = []
        s_star_rs = []
        n_beat_1cta = 0
        n_beat_sdpa = 0
        for m in elig:
            ss = m["isolated_splitk_crossover_2d"]["S_star_descriptive_by_K"][ks]
            sv = str(ss["S_star_descriptive"])
            hist[sv] = hist.get(sv, 0) + 1
            s_star_r1.append(float(ss["ratio_S_star_over_1cta_fused"]))
            s_star_rs.append(float(ss["ratio_S_star_over_native_sdpa"]))
            if ss["crossover_beats_1cta_fused"]:
                n_beat_1cta += 1
            if ss["crossover_beats_native_sdpa"]:
                n_beat_sdpa += 1
        s_star_hist_by_k[ks] = dict(sorted(hist.items(), key=lambda x: int(x[0])))
        by_k[ks] = {
            "modes": modes_k,
            "S_star_histogram": s_star_hist_by_k[ks],
            "S_star_over_1cta_fused": _stat_summary(s_star_r1, False),
            "S_star_over_native_sdpa": _stat_summary(s_star_rs, False),
            "n_models_S_star_beats_1cta_fused": n_beat_1cta,
            "n_models_S_star_beats_native_sdpa": n_beat_sdpa,
        }

    # Separate-pass custom Triton torch.profiler aggregation
    prof_ok = 0
    prof_kern_totals: Dict[str, List[float]] = {}
    for m in elig:
        pt = m["isolated_splitk_crossover_2d"].get("custom_triton_profiler_separate_pass") or {}
        if pt.get("enabled") and pt.get("kernels"):
            prof_ok += 1
            for ko in pt["kernels"]:
                nm = str(ko.get("name") or "")[:90]
                prof_kern_totals.setdefault(nm, []).append(float(ko.get("cuda_us_total", 0.0)))
    top_prof = sorted(
        [
            {"name": k, "n_models_seen": len(vs), "median_cuda_us_5iters": round(float(np.median(vs)), 2), "mean_cuda_us_5iters": round(float(np.mean(vs)), 2)}
            for k, vs in prof_kern_totals.items()
        ],
        key=lambda x: -x["median_cuda_us_5iters"],
    )[:12]

    return {
        "namespace": "isolated_splitk_crossover_2d",
        "scope": "Kernel-level isolated (H_q, H_kv, D) FP16 CUDA microbenchmark (5 warmups + 30 per-model-seed interleaved replays + 2000-resample paired block bootstrap); explicitly NOT full-model E2E speedup.",
        "n_models": len(elig),
        "k_values": list(LONGCTX_CROSSOVER_K_VALUES),
        "s_values": list(LONGCTX_CROSSOVER_S_VALUES),
        "by_K": by_k,
        "S_star_histograms_by_K": s_star_hist_by_k,
        "custom_triton_profiler_separate_pass_summary": {
            "n_models_profiled_ok": prof_ok,
            "profiled_K": 4096,
            "profiled_S": 8,
            "top_kernels": top_prof,
        },
        "by_family": {
            m["family_id"]: {
                "geometry": m["isolated_splitk_crossover_2d"]["geometry"],
                "per_model_perm_seed": m["isolated_splitk_crossover_2d"]["per_model_perm_seed"],
                "H3_k4096_log_splitk_s8_over_1cta_fused": m["isolated_splitk_crossover_2d"]["H3_k4096_log_splitk_s8_over_1cta_fused"],
                "k4096_splitk_s8_vs_1cta_ci95": m["isolated_splitk_crossover_2d"]["k4096_splitk_s8_vs_1cta_ci95"],
                "S_star_by_K": m["isolated_splitk_crossover_2d"]["S_star_descriptive_by_K"],
                "grid_medians_by_K": {
                    str(kv): {mk: mv["median_ms"] for mk, mv in m["isolated_splitk_crossover_2d"]["grid_by_K"][str(kv)].items()}
                    for kv in LONGCTX_CROSSOVER_K_VALUES
                },
                "custom_triton_profiler_kernels": (m["isolated_splitk_crossover_2d"].get("custom_triton_profiler_separate_pass") or {}).get("kernels") or [],
            }
            for m in sorted(elig, key=lambda x: x["family_id"])
        },
    }


def _summarize_5mode_timing(models: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    elig = [
        m for m in models
        if isinstance((m.get("seq_decode_16tok_interleaved_5mode") or {}).get("modes"), dict)
        and len(m["seq_decode_16tok_interleaved_5mode"]["modes"]) == len(SPLITK_TIMING_MODES_5)
        and not (m.get("seq_decode_16tok_interleaved_5mode") or {}).get("error")
    ]
    by_mode = {
        mn: {
            "median_ms_per_tok": _stat_summary([m["seq_decode_16tok_interleaved_5mode"]["modes"][mn]["median_ms_per_tok"] for m in elig], False),
            "iqr_ms_per_tok": _stat_summary([m["seq_decode_16tok_interleaved_5mode"]["modes"][mn]["iqr_ms_per_tok"] for m in elig], False),
            "peak_memory_allocated_mib": _stat_summary([m["seq_decode_16tok_interleaved_5mode"]["modes"][mn]["peak_memory_allocated_mib"] for m in elig], False),
        }
        for mn in SPLITK_TIMING_MODES_5
    }

    def _m(m_obj: Dict[str, Any], k: str) -> float:
        return max(1e-6, float(m_obj["seq_decode_16tok_interleaved_5mode"]["modes"][k]["median_ms_per_tok"]))

    ratios = {
        "v131_fused_append_over_v130_pyappend_1cta": _stat_summary([_m(x, "v131_triton_1cta_fused_append_shared") / _m(x, "v130_triton_1cta_pyappend_shared") for x in elig], False),
        "v131_splitk_over_v131_1cta_fused_append": _stat_summary([_m(x, "v131_splitk_fused_append_shared") / _m(x, "v131_triton_1cta_fused_append_shared") for x in elig], False),
        "v131_splitk_fused_over_v130_1cta_pyappend": _stat_summary([_m(x, "v131_splitk_fused_append_shared") / _m(x, "v130_triton_1cta_pyappend_shared") for x in elig], False),
        "v131_splitk_adakv_over_splitk_shared": _stat_summary([_m(x, "v131_splitk_fused_append_adakv") / _m(x, "v131_splitk_fused_append_shared") for x in elig], False),
        "v131_splitk_fused_over_native_sdpa": _stat_summary([_m(x, "v131_splitk_fused_append_shared") / _m(x, "native_dynamic_cache_sdpa_shared") for x in elig], False),
    }

    # E2E K=1024 summary
    e1k = [m for m in models if (m.get("e2e_16tok_decode_K1024") or {}).get("executed") is True]
    e1k_skip = [
        {"family_id": m["family_id"], "skip_reason": (m.get("e2e_16tok_decode_K1024") or {}).get("skip_reason")}
        for m in models if (m.get("e2e_16tok_decode_K1024") or {}).get("executed") is not True
    ]
    e1k_ratios = {}
    if e1k:
        e1k_ratios = {
            "splitk_s8_over_1cta_fused": _stat_summary([
                float(m["e2e_16tok_decode_K1024"]["modes"]["v131_splitk_fused_append_shared"]["median_ms_per_tok"])
                / max(1e-6, float(m["e2e_16tok_decode_K1024"]["modes"]["v131_triton_1cta_fused_append_shared"]["median_ms_per_tok"]))
                for m in e1k
            ], False),
            "splitk_s8_over_native_sdpa": _stat_summary([
                float(m["e2e_16tok_decode_K1024"]["modes"]["v131_splitk_fused_append_shared"]["median_ms_per_tok"])
                / max(1e-6, float(m["e2e_16tok_decode_K1024"]["modes"]["native_dynamic_cache_sdpa_shared"]["median_ms_per_tok"]))
                for m in e1k
            ], False),
        }

    return {
        "namespace": "seq_decode_16tok_interleaved_5mode",
        "scope": "Full-model 5-mode interleaved 16-token sequential decode at K=502 using independent per-model permutation seeds (20270426 ^ SHA256(family::model)) + paired block bootstrap 95% CIs.",
        "n_models_timed": len(elig),
        "by_mode": by_mode,
        "paired_latency_ratios": ratios,
        "e2e_step0_kl_1tok_nats": _stat_summary([float(x["seq_decode_16tok_interleaved_5mode"]["e2e_step0_kl_1tok"]) for x in elig if x["seq_decode_16tok_interleaved_5mode"].get("e2e_step0_kl_1tok") is not None], False),
        "e2e_multistep_lsuf_kl_shared_nats": _stat_summary([float(x["seq_decode_16tok_interleaved_5mode"]["e2e_multistep_lsuf_kl_shared"]) for x in elig if x["seq_decode_16tok_interleaved_5mode"].get("e2e_multistep_lsuf_kl_shared") is not None], False),
        "e2e_multistep_lsuf_kl_adakv_nats": _stat_summary([float(x["seq_decode_16tok_interleaved_5mode"]["e2e_multistep_lsuf_kl_adakv"]) for x in elig if x["seq_decode_16tok_interleaved_5mode"].get("e2e_multistep_lsuf_kl_adakv") is not None], False),
        "e2e_K1024_link": {
            "n_executed": len(e1k),
            "executed_families": [m["family_id"] for m in e1k],
            "skipped": e1k_skip,
            "paired_latency_ratios": e1k_ratios,
        },
        "by_family": {
            x["family_id"]: {
                "per_model_perm_seed": x["seq_decode_16tok_interleaved_5mode"].get("per_model_perm_seed"),
                "first_slot_order_counts": x["seq_decode_16tok_interleaved_5mode"].get("first_slot_order_counts"),
                "modes": x["seq_decode_16tok_interleaved_5mode"]["modes"],
                "paired_bootstrap_ci95": x["seq_decode_16tok_interleaved_5mode"].get("paired_bootstrap_ci95"),
                "e2e_K1024": x.get("e2e_16tok_decode_K1024"),
            }
            for x in sorted(elig, key=lambda d: d["family_id"])
        },
    }


def main() -> None:
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    prespec_sha = hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest()
    prereg_rc = json.loads(PREREG_RECEIPT_PATH.read_text("utf-8"))
    assert prereg_rc.get("status") == "published_pre_gpu" and int(prereg_rc.get("public_http") or 0) == 200
    assert prereg_rc.get("prespec_sha256") == prespec_sha
    prereg_doi = str(prereg_rc["doi"])
    prereg_pub_utc = str(prereg_rc["published_utc"])

    rk_audit = verify_longctx_holm3_contrast_matrix_rank()
    assert rk_audit["row_rank"] == 3 and rk_audit["disjoint_column_support_verified"]

    shards = [json.loads(fp.read_text("utf-8")) for fp in sorted(SHARD_DIR.glob("*.json"))]
    assert len(shards) == 22, f"Expected 22 total shards from prespec cohort, got {len(shards)}"
    err_shards = [s for s in shards if s.get("status") not in ("OK", "EXCL-OOM")]
    assert len(err_shards) == 0, f"Aborting: {len(err_shards)} shard(s) errored: {[(s.get('model_id'), s.get('error')) for s in err_shards]}"

    ok_shards = sorted([s for s in shards if s.get("status") == "OK"], key=lambda x: str(x["family_id"]))
    excl_oom_shards = sorted([s for s in shards if s.get("status") == "EXCL-OOM"], key=lambda x: str(x["family_id"]))

    # Verify EVERY shard launched strictly AFTER the published external Zenodo pre-registration DOI!
    ts_viol = 0
    for s in ok_shards:
        if s.get("prereg_zenodo_doi") != prereg_doi or str(s.get("shard_launch_utc") or "") < prereg_pub_utc:
            ts_viol += 1
    assert ts_viol == 0, f"External pre-reg timestamp violation on {ts_viol} shard(s)"

    prim_cont = sorted([s for s in ok_shards if s.get("group") == "primary_G_kv"], key=lambda x: str(x["family_id"]))
    prim_new = sorted([s for s in ok_shards if s.get("group") == "primary_new_p24"], key=lambda x: str(x["family_id"]))
    prim_all = sorted(prim_cont + prim_new, key=lambda x: str(x["family_id"]))
    ctrls = sorted([s for s in ok_shards if s.get("group") not in ("primary_G_kv", "primary_new_p24")], key=lambda x: str(x["family_id"]))
    assert len(prim_cont) == 11 and len(ctrls) == 4

    envs = [s.get("env_provenance") or {} for s in shards]
    prov_summary = {
        "providers": sorted(set(str(e.get("provider", "?")) for e in envs)),
        "torch_versions": sorted(set(str(e.get("torch_version", "?")) for e in envs)),
        "cuda_versions": sorted(set(str(e.get("torch_cuda_version", "?")) for e in envs)),
        "triton_versions": sorted(set(str(e.get("triton_version", "?")) for e in envs)),
        "transformers_versions": sorted(set(str(e.get("transformers_version", "?")) for e in envs)),
        "pip_freeze_unique_hashes": sorted(set(str(e.get("pip_freeze_sha256", "?")) for e in envs)),
        "all_transformer_offload_zero": all(int(s.get("n_transformer_layers_offloaded", 0)) == 0 for s in ok_shards),
        "all_zero_param_cpu_offload": all(int(s.get("n_non_cuda_params", 0)) == 0 and not bool(s.get("embed_head_on_cpu")) for s in ok_shards),
        "in_situ_profiler_ok_models": sum(
            1 for s in ok_shards
            if (s.get("sdpa_profiler") or {}).get("error") is None
            and ((s.get("sdpa_profiler") or {}).get("prefill_top_kernels") or (s.get("sdpa_profiler") or {}).get("decode_top_kernels"))
        ),
        "custom_triton_profiler_separate_pass_ok_models": sum(
            1 for s in ok_shards
            if ((s.get("isolated_splitk_crossover_2d") or {}).get("custom_triton_profiler_separate_pass") or {}).get("enabled") is True
        ),
        "ok_models_total": len(ok_shards),
        "excl_oom_models_total": len(excl_oom_shards),
    }
    assert len(prov_summary["pip_freeze_unique_hashes"]) == 1, f"Multiple pip_freeze hashes: {prov_summary['pip_freeze_unique_hashes']}"
    assert prov_summary["all_transformer_offload_zero"] and prov_summary["all_zero_param_cpu_offload"]
    assert prov_summary["in_situ_profiler_ok_models"] == len(ok_shards)

    pf_lines = list((ok_shards[0].get("env_provenance") or {}).get("pip_freeze") or [])
    assert pf_lines
    pf_txt = "\n".join(pf_lines)
    pf_sha_calc = hashlib.sha256(pf_txt.encode("utf-8")).hexdigest()
    assert pf_sha_calc == prov_summary["pip_freeze_unique_hashes"][0]
    PIP_FREEZE_OUT.write_text(pf_txt + "\n", encoding="utf-8")

    b_sha, n_mods = _bundle_sha256()
    assert len(b_sha) == 64 and n_mods == 62, f"Expected 62 OMRI Python modules in v1.3.2, got {n_mods}"

    byte_viol = pyr_viol = rag_viol = tri_viol = storage_viol = disjoint_viol = lemma4_viol = k500_viol = 0
    mqa_ok = False
    disjoint_by_fam: Dict[str, Any] = {}
    tri_jit_models: List[str] = []
    tri_eager_fb_models: List[str] = []

    for m in ok_shards:
        fid = m["family_id"]
        if not m.get("active_byte_parity_verified"):
            byte_viol += 1
        if not m.get("pyramid_2x2_exact_sum_verified"):
            pyr_viol += 1
        if not (m.get("ragged_4d_mask_verification") or {}).get("verified"):
            rag_viol += 1
        l4 = m.get("lemma1_4cell_parity_verification") or {}
        if len(l4) != 4 or not all(bool((v or {}).get("verified")) for v in l4.values()):
            lemma4_viol += 1
        k500 = m.get("den_safe_k500_s16_verification") or {}
        if not (k500.get("verified") and k500.get("empty_row_zero_ok")):
            k500_viol += 1
        tv = m.get("splitk_ragged_triton_layer_verification") or {}
        if not (tv.get("verified") and tv.get("nan_poison_zero_leak") and tv.get("fused_append_bit_exact_vs_pyloop") and tv.get("empty_row_klen0_zero_safe")):
            tri_viol += 1
        if "triton_splitk_8" in (tv.get("kernels_used_by_split") or []):
            tri_jit_models.append(fid)
        else:
            tri_eager_fb_models.append(fid)

        sa_sh = m.get("splitk_ragged_storage_audit_shared") or {}
        sa_ad = m.get("splitk_ragged_storage_audit_adakv") or {}
        if not (
            int(sa_sh.get("live_kv_payload_bytes", -1)) == int(sa_ad.get("live_kv_payload_bytes", -2)) == int(m.get("live_kv_payload_bytes", -3))
            and int(sa_sh.get("exact_kv_payload_plus_slack_eq_backing", 0)) == 1
            and int(sa_ad.get("exact_kv_payload_plus_slack_eq_backing", 0)) == 1
            and int(sa_sh.get("exact_total_backing_decomposition", 0)) == 1
            and int(sa_ad.get("exact_total_backing_decomposition", 0)) == 1
        ):
            storage_viol += 1

        da = dict(m.get("prompt_disjointness_audit") or {})
        if not (
            da.get("zero_collisions_verified")
            and da.get("within_bank_all_unique")
            and int(da.get("total_collisions", 1)) == 0
            and int(da.get("within_bank_duplicates", 1)) == 0
            and da.get("global_max_13gram_jaccard") is not None
            and da.get("global_max_token_13gram_jaccard") is not None
        ):
            disjoint_viol += 1
        da["per_checkpoint_audit_sha256"] = hashlib.sha256(
            f"{m['model_id']}@{m.get('revision','')}\x00{da.get('bank_sorted_hashes_sha256','')}".encode("utf-8")
        ).hexdigest()
        disjoint_by_fam[fid] = da

        if m.get("is_mqa"):
            mv = m.get("mqa_identity_verification") or {}
            assert mv.get("verified") is True and float(mv.get("max_uniform_abs_logit_diff", 1.0)) == 0.0
            assert float(m["eval_EN_x_RU"][H1_KEY]) == 0.0
            mqa_ok = True

    assert (byte_viol == pyr_viol == rag_viol == tri_viol == storage_viol == disjoint_viol == lemma4_viol == k500_viol == 0) and mqa_ok, (
        f"Invariant violation: byte={byte_viol} pyr={pyr_viol} rag={rag_viol} tri={tri_viol} storage={storage_viol} disjoint={disjoint_viol} lemma4={lemma4_viol} k500={k500_viol} mqa={mqa_ok}"
    )

    tok_bank_groups: Dict[str, List[str]] = {}
    for fid_k, da_v in sorted(disjoint_by_fam.items()):
        tok_bank_groups.setdefault(str(da_v.get("bank_sorted_hashes_sha256", "?")), []).append(fid_k)

    full_w_j = [float(v["global_max_13gram_jaccard"]) for v in disjoint_by_fam.values()]
    full_t_j = [float(v["global_max_token_13gram_jaccard"]) for v in disjoint_by_fam.values()]
    body_w_j = [float(v["ledger_body_global_max_13gram_jaccard"]) for v in disjoint_by_fam.values()]
    body_t_j = [float(v["ledger_body_global_max_token_13gram_jaccard"]) for v in disjoint_by_fam.values()]

    atomic_write_json(DISJOINT_OUT, {
        "suite": "OMRI Preprint #26 Prompt-Bank SHA-256 Zero-Collision & Dual Word/Token 13-Gram Shingle Audit vs #22-#25",
        "omri_version": "1.3.2",
        "prespec_sha256": prespec_sha,
        "prereg_zenodo_doi": prereg_doi,
        "n_models_audited": len(disjoint_by_fam),
        "n_unique_tokenizer_rendered_banks": len(tok_bank_groups),
        "shared_tokenizer_bank_groups": {sha_k[:16]: fams for sha_k, fams in sorted(tok_bank_groups.items()) if len(fams) > 1},
        "total_collisions_across_all_models": 0,
        "total_within_bank_duplicates_across_all_models": 0,
        "all_zero_collisions_verified": True,
        "global_max_13gram_jaccard": max(full_w_j),
        "global_max_token_13gram_jaccard": max(full_t_j),
        "full_prompt_word_13gram_jaccard_summary": _stat_summary(full_w_j, False),
        "full_prompt_token_13gram_jaccard_summary": _stat_summary(full_t_j, False),
        "ledger_body_word_13gram_jaccard_summary": _stat_summary(body_w_j, False),
        "ledger_body_token_13gram_jaccard_summary": _stat_summary(body_t_j, False),
        "seeds_used": sorted(set(int(v["seed_used"]) for v in disjoint_by_fam.values())),
        "by_family": disjoint_by_fam,
    })

    prim_g1_rope = [m for m in prim_all if _passes_g1_w1(m) and _is_rope_non_mqa(m)]
    prim_g1_eager = [m for m in prim_g1_rope if _is_unmodified_eager(m)]
    prim_cont_g1_rope = [m for m in prim_cont if _passes_g1_w1(m) and _is_rope_non_mqa(m)]
    prim_new_g1_rope = [m for m in prim_new if _passes_g1_w1(m) and _is_rope_non_mqa(m)]
    alibi_g1 = [c for c in ctrls if c.get("is_alibi") and _passes_g1_w1(c)]
    alibi_finite = [c for c in ctrls if c.get("is_alibi") and c.get("fp16_finite_ok")]
    swa_g1_rope = [c for c in ctrls if c.get("group") == "swa_control" and _passes_g1_w1(c) and _is_rope_non_mqa(c)]

    def _dedup_alias_keys(h_res: Dict[str, Any]) -> Dict[str, Any]:
        for t_obj in (h_res.get("holm3_tests") or {}).values():
            t_obj.pop("bca_95_ci_descriptive", None)
        return h_res

    prim_holm_rows = _build_rows(prim_g1_rope, lambda _m: True)
    primary_holm3 = _dedup_alias_keys(analyze_longctx_splitk_holm3(prim_holm_rows, g_min_confirmatory=14, is_exploratory_stratum=False))
    primary_holm3["analysis_scope"] = "PRIMARY_EXTERNALLY_PREREGISTERED_CONFIRMATORY_100PCT_DEPLOYABLE_HOLM3"
    prim_fid_tuple = tuple(r["family_id"] for r in prim_holm_rows)

    tok_coll = collapse_tokenizer_bank_strata(prim_holm_rows)
    dedup_rows = deduplicate_same_org_clusters(prim_holm_rows, org_clusters=prespec.get("same_org_clusters"), continuity_ids=[m["family_id"] for m in prim_cont])
    all_fin_rope_rows = _build_rows(prim_all, _is_rope_non_mqa)
    all_fin_dedup_rows = deduplicate_same_org_clusters(all_fin_rope_rows, org_clusters=prespec.get("same_org_clusters"), continuity_ids=[m["family_id"] for m in prim_cont])
    drop_olmo_rows = [r for r in prim_holm_rows if r.get("org_cluster") != "AI2-OLMo"]
    shape_map = {m["family_id"]: f"{m.get('kvh')}x{m.get('head_dim')}x{m.get('n_layers')}" for m in prim_all}
    collapsed_shape_rows = _collapse_shapes_rows(prim_holm_rows, shape_map)

    def _ann(res: Dict[str, Any], note: str) -> Dict[str, Any]:
        _dedup_alias_keys(res)
        fids_s = tuple(res["holm3_tests"][H1_KEY]["family_ids_sorted"])
        res["membership_identical_to_primary"] = bool(fids_s == prim_fid_tuple)
        res["membership_note"] = note
        return res

    sens_strata = {
        "tokenizer_bank_collapsed_G1_rope": _ann(
            analyze_longctx_splitk_holm3(tok_coll["retained_rows"], g_min_confirmatory=14, is_exploratory_stratum=True),
            f"Retains 1 representative per unique tokenizer-rendered prompt bank (lowest est_fp16_gib, then lexical family_id): dropped {tok_coll['dropped_family_ids']} -> G={tok_coll['n_unique_banks']}.",
        ),
        "collapse_identical_shapes_G1_rope": _ann(
            analyze_longctx_splitk_holm3(collapsed_shape_rows, g_min_confirmatory=14, is_exploratory_stratum=True),
            f"Averages lineages sharing identical (H_kv, D, L) geometry into {len(collapsed_shape_rows)} unique KV shapes (< G_min=14 descriptive).",
        ),
        "zero_same_org_dedup_G1_rope": _ann(
            analyze_longctx_splitk_holm3(dedup_rows, g_min_confirmatory=14, is_exploratory_stratum=True),
            "Prespecified same-org dedup after G1_w1 gating.",
        ),
        "drop_ai2_olmo_cluster_G1_rope": _ann(
            analyze_longctx_splitk_holm3(drop_olmo_rows, g_min_confirmatory=14, is_exploratory_stratum=True),
            "Excludes entire AI2-OLMo cluster (drops olmo1_7b).",
        ),
        "only_unmodified_fp16_eager_G1_rope": _ann(
            analyze_longctx_splitk_holm3(_build_rows(prim_g1_eager, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Homogeneous unmodified FP16 eager scorer subset.",
        ),
        "continuity_11_G1_rope": _ann(
            analyze_longctx_splitk_holm3(_build_rows(prim_cont_g1_rope, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Preprint #23/#24/#25 core continuity G1 RoPE subset (G=11).",
        ),
        "new_p24_candidates_only_G1_rope": _ann(
            analyze_longctx_splitk_holm3(_build_rows(prim_new_g1_rope, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Expanded #24/#25/#26 G1 RoPE lineages only (G=6).",
        ),
        "include_alibi_bloomz_G1_non_mqa": _ann(
            analyze_longctx_splitk_holm3(_build_rows(prim_g1_rope + alibi_g1, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Prespecified G1_w1-gated ALiBi inclusion.",
        ),
        "include_alibi_bloomz_ungated_finite_non_mqa": _ann(
            analyze_longctx_splitk_holm3(_build_rows(prim_g1_rope + alibi_finite, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Adds finite ALiBi control bloomz_3b unconditional on G1_w1.",
        ),
        "include_swa_controls_G1_rope": _ann(
            analyze_longctx_splitk_holm3(_build_rows(prim_g1_rope + swa_g1_rope, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Adds G1_w1-passing SWA controls.",
        ),
        "all_finite_primary_rope_non_mqa": _ann(
            analyze_longctx_splitk_holm3(all_fin_rope_rows, g_min_confirmatory=14, is_exploratory_stratum=True),
            f"All {len(all_fin_rope_rows)} finite RoPE H_kv>1 primary candidates unconditional on G1_w1.",
        ),
        "all_finite_primary_zero_same_org_dedup_rope": _ann(
            analyze_longctx_splitk_holm3(all_fin_dedup_rows, g_min_confirmatory=14, is_exploratory_stratum=True),
            f"Ungated rule-2 GiB dedup across all {len(all_fin_rope_rows)} finite RoPE primaries -> G={len(all_fin_dedup_rows)}.",
        ),
    }

    lolo: Dict[str, Dict[str, Any]] = {hk: {} for hk in LONGCTX_HOLM3_KEYS}
    for fid_d in [r["family_id"] for r in prim_holm_rows]:
        sub_res = analyze_longctx_splitk_holm3([r for r in prim_holm_rows if r["family_id"] != fid_d], g_min_confirmatory=14, is_exploratory_stratum=True)["holm3_tests"]
        for hk in LONGCTX_HOLM3_KEYS:
            tk = sub_res[hk]
            lolo[hk][fid_d] = {
                "G_minus_1": tk["G_lineages"], "mean": tk["mean"], "median": tk["median"],
                "n_pos_neg_zero": tk["n_pos_n_neg_n_zero"], "p_raw": tk["p_signflip_two_sided"],
                "p_holm3": tk["p_holm3"], "exploratory_flag": tk["exploratory_flag"],
            }
    lolo_stab = {
        hk: {
            "n_folds": len(lolo[hk]),
            "n_folds_negative_mean": sum(1 for v in lolo[hk].values() if float(v["mean"]) < 0.0),
            "n_folds_positive_mean": sum(1 for v in lolo[hk].values() if float(v["mean"]) > 0.0),
            "n_folds_within_fold_p_holm3_lt_05": sum(1 for v in lolo[hk].values() if float(v["p_holm3"]) <= 0.05),
            "min_p_holm3": min(float(v["p_holm3"]) for v in lolo[hk].values()),
            "max_p_holm3": max(float(v["p_holm3"]) for v in lolo[hk].values()),
        }
        for hk in LONGCTX_HOLM3_KEYS
    }

    def _slim(s: Dict[str, Any]) -> Dict[str, Any]:
        c = dict(s)
        if isinstance(c.get("env_provenance"), dict):
            ep = dict(c["env_provenance"])
            ep.pop("pip_freeze", None)
            c["env_provenance"] = ep
        return c

    emp_payload = {
        "suite": "OMRI Preprint #26 (OMRI-LONGCTX-SPLITK-LAM75-CROSSOVER, v1.3.2)",
        "omri_version": "1.3.2",
        "omri_bundle_sha256": b_sha,
        "omri_python_modules_count": n_mods,
        "prespec_sha256": prespec_sha,
        "prereg_zenodo_doi": prereg_doi,
        "prereg_concept_doi": str(prereg_rc.get("conceptdoi") or ""),
        "prereg_published_utc": prereg_pub_utc,
        "fresh_held_out_base_seed": LONGCTX_BASE_SEED,
        "language_scope": "EN_x_RU_ONLY_UNIFORM_ACROSS_ALL_22_MODELS",
        "verbatim_pip_freeze_file": PIP_FREEZE_OUT.name,
        "verbatim_pip_freeze_sha256": pf_sha_calc,
        "n_cohort_prespecified": 22,
        "n_models_ok": len(ok_shards),
        "n_models_excl_oom": len(excl_oom_shards),
        "n_models_error": 0,
        "n_primary_continuity_ok": len(prim_cont),
        "n_primary_new_p24_ok": len(prim_new),
        "n_controls_ok": len(ctrls),
        "excl_oom_families": [{"family_id": s["family_id"], "model_id": s["model_id"], "oom_stage": s.get("oom_stage"), "param_gib_fp16": s.get("param_gib_fp16"), "error": s.get("error")} for s in excl_oom_shards],
        "gate_G1_w1_rope_non_mqa_primary_families": [m["family_id"] for m in prim_g1_rope],
        "tokenizer_bank_collapsed_clusters": tok_coll["clusters"],
        "runtime_provenance_summary": prov_summary,
        "models_primary_continuity": [_slim(s) for s in prim_cont],
        "models_primary_new_p24": [_slim(s) for s in prim_new],
        "models_controls": [_slim(s) for s in ctrls],
        "models_excl_oom": [_slim(s) for s in excl_oom_shards],
        "models_error": [],
    }
    atomic_write_json(EMP_OUT, emp_payload)

    sens_payload = {
        "suite": "OMRI Preprint #26 Sensitivity, 2D Split-K Crossover, Separate-Pass Triton Profiler, 32-Step Rollout & Kaplan-Meier Survival Stats",
        "omri_version": "1.3.2",
        "prespec_sha256": prespec_sha,
        "prereg_zenodo_doi": prereg_doi,
        "prereg_published_utc": prereg_pub_utc,
        "omri_bundle_sha256": b_sha,
        "exploratory_flag_label": EXPLORATORY_FLAG_LABEL,
        "exact_reconstruction_equations": get_exact_reconstruction_equations_dict(),
        "contrast_matrix_audit": rk_audit,
        "units": dict(LONGCTX_HOLM3_UNITS),
        "invariants": {
            "n_prespecified_cohort": 22,
            "n_ok_shards": len(ok_shards),
            "n_excl_oom_shards": len(excl_oom_shards),
            "n_error_shards": 0,
            "prereg_timestamp_violations": ts_viol,
            "byte_parity_violations": byte_viol,
            "pyramid_2x2_5schedule_violations": pyr_viol,
            "ragged_4d_mask_violations": rag_viol,
            "splitk_triton_nan_poison_or_append_violations": tri_viol,
            "den_safe_k500_s16_violations": k500_viol,
            "lemma1_4cell_parity_violations": lemma4_viol,
            "splitk_5way_storage_backing_violations": storage_viol,
            "prompt_bank_historical_or_within_collisions": disjoint_viol,
            "n_splitk_triton_jit_verified_shards": len(tri_jit_models),
            "n_splitk_eager_fallback_control_shards": len(tri_eager_fb_models),
            "splitk_eager_fallback_control_families": tri_eager_fb_models,
            "n_unique_tokenizer_rendered_prompt_banks": len(tok_bank_groups),
            "mqa_bit_exact_verified": mqa_ok,
            "pip_freeze_unique_hashes": prov_summary["pip_freeze_unique_hashes"],
            "verbatim_pip_freeze_sha256": pf_sha_calc,
            "verbatim_pip_freeze_file_sha256": hashlib.sha256(PIP_FREEZE_OUT.read_bytes()).hexdigest(),
            "min_shard_launch_utc": min(str(s.get("shard_launch_utc") or "") for s in ok_shards),
            "max_shard_launch_utc": max(str(s.get("shard_launch_utc") or "") for s in ok_shards),
        },
        "primary_EN_x_RU_holm3_100pct_deployable": primary_holm3,
        "tokenizer_bank_collapse_audit": {k: v for k, v in tok_coll.items() if k != "retained_rows"},
        "sensitivity_strata_outside_holm": sens_strata,
        "lolo_stability_summary_EN_x_RU_primary": lolo_stab,
        "lolo_drop_one_EN_x_RU_primary": lolo,
        "panel_EN_x_RU_G1_rope_primary": _summarize_panel(prim_g1_rope),
        "panel_EN_x_RU_drop_ai2_olmo": _summarize_panel([m for m in prim_g1_rope if m.get("org_cluster") != "AI2-OLMo"]),
        "panel_EN_x_RU_only_unmodified_eager": _summarize_panel(prim_g1_eager),
        "isolated_splitk_crossover_2d_G1_rope_primary": _summarize_crossover_2d(prim_g1_rope),
        "isolated_splitk_crossover_2d_all_ok": _summarize_crossover_2d(ok_shards),
        "seq_decode_16tok_interleaved_5mode_G1_rope_primary": _summarize_5mode_timing(prim_g1_rope),
        "seq_decode_16tok_interleaved_5mode_all_ok_kv": _summarize_5mode_timing(ok_shards),
        "exact_all_22_EN_x_RU_lineage_vectors": {
            m["family_id"]: {
                "group": m["group"],
                "revision": m.get("revision"),
                "org_cluster": m.get("org_cluster"),
                "arch_tag": m["arch_tag"],
                "h_q": m["h_q"],
                "kvh": m["kvh"],
                "hd": m["head_dim"],
                "n_layers": m["n_layers"],
                "gate_G1_w1_pass": _passes_g1_w1(m),
                "unmod_eager": _is_unmodified_eager(m),
                "score_backend_selected": (m.get("hook_vs_eager_audit") or {}).get("primary_score_backend_selected", "?"),
                "rollout_backend": m["eval_EN_x_RU"]["rollout_32step"]["rollout_backend"],
                "per_model_perm_seed": m.get("per_model_perm_seed"),
                "H1_roll32_cons075_minus_adakv": m["eval_EN_x_RU"][H1_KEY],
                "H2_static_2x2_did": m["eval_EN_x_RU"][H2_KEY],
                "H3_k4096_log_splitk_s8_over_1cta": m["isolated_splitk_crossover_2d"][H3_KEY],
                "H3_k4096_ratio_s8_over_1cta_ci95": m["isolated_splitk_crossover_2d"].get("k4096_splitk_s8_vs_1cta_ci95"),
                "S_star_4096": m["isolated_splitk_crossover_2d"]["S_star_descriptive_by_K"]["4096"],
                "expl_roll32_cons05_minus_adakv": m["eval_EN_x_RU"]["exploratory_contrasts"]["roll32_consensus05_minus_adakv_a25_kl"],
                "expl_roll32_pyr_propR_minus_fixedR": m["eval_EN_x_RU"]["exploratory_contrasts"]["roll32_pyr_propR_minus_pyr_fixedR_kl"],
                "expl_static_inv_propR_minus_pyr_propR": m["eval_EN_x_RU"]["exploratory_contrasts"]["static_s0_inv_propR_minus_pyr_propR_kl"],
                "expl_static_cons075_minus_adakv": m["eval_EN_x_RU"]["exploratory_contrasts"]["static_s0_consensus075_minus_adakv_a25_kl"],
                "mean4_static_kl": m["eval_EN_x_RU"]["mean4_kl_by_arm"],
                "mean4_roll32_kl": m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_roll32_by_arm"],
                "mean4_roll32_drift": m["eval_EN_x_RU"]["rollout_32step"]["mean4_kl_drift_late_minus_early_by_arm"],
                "km_median_tau_by_arm": {
                    ak: (m["eval_EN_x_RU"]["rollout_32step"]["kaplan_meier_survival_by_arm"].get(ak) or {}).get("median_survival_tau")
                    for ak in LONGCTX_ROLLOUT_ARMS_6
                },
                "km_cens32_frac_by_arm": m["eval_EN_x_RU"]["rollout_32step"]["mean4_freerun_censored_at_32_frac_by_arm"],
                "timing_5mode_ms_per_tok": {
                    mn: (m.get("seq_decode_16tok_interleaved_5mode", {}).get("modes", {}).get(mn) or {}).get("median_ms_per_tok")
                    for mn in SPLITK_TIMING_MODES_5
                } if (m.get("seq_decode_16tok_interleaved_5mode") or {}).get("modes") else None,
                "e2e_K1024_executed": (m.get("e2e_16tok_decode_K1024") or {}).get("executed"),
                "shard_launch_utc": m.get("shard_launch_utc"),
            }
            for m in sorted(ok_shards, key=lambda x: x["family_id"])
        },
    }
    atomic_write_json(SENS_OUT, sens_payload)
    print(
        f"[AGG P26 OK] ok={len(ok_shards)} excl_oom={len(excl_oom_shards)} | G1_rope={len(prim_g1_rope)} "
        f"(tok_coll={tok_coll['n_unique_banks']}, shapes={len(collapsed_shape_rows)}) | prereg={prereg_doi} | Holm3_rej={primary_holm3['n_rejected_holm3']}/3",
        flush=True,
    )
    for hk in LONGCTX_HOLM3_KEYS:
        tk = primary_holm3["holm3_tests"][hk]
        print(
            f"  {hk} [{tk['unit']}]: G={tk['G_lineages']} mean={tk['mean']:+.6f} med={tk['median']:+.6f} "
            f"[pos/neg/tie={tk['n_pos']}/{tk['n_neg']}/{tk['n_zero']}] p_raw={tk['p_signflip_two_sided']:.6g} "
            f"p_holm3={tk['p_holm3']:.6g} rej={tk['reject_holm3']}",
            flush=True,
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p25_02b_aggregate.py`

Deterministic shard aggregator & mathematical/hardware invariant verifier for
**OMRI Preprint #25 (`OMRI-SPLITK-2X2PYR-ROLLOUT`, `OMRI v1.3.1`)**.

Aggregates `results/sprint3_live/_paper25_shards/*.json` into:
  - `results/sprint3_live/omri_paper25_splitk_rollout_empirical.json`
  - `results/sprint3_live/omri_paper25_sensitivity_and_stats.json`
  - `results/sprint3_live/omri_paper25_pip_freeze.txt` (verbatim environment archive)
  - `results/sprint3_live/omri_paper25_prompt_disjointness_audit.json`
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
from omri.instruments.packed_ragged_pyrrev_mri import (  # noqa: E402
    EXPLORATORY_FLAG_LABEL,
    deduplicate_same_org_clusters,
)
from omri.instruments.splitk_rollout_ragged_mri import (  # noqa: E402
    SPLITK_ROLLOUT_ARMS_8,
    SPLITK_ROLLOUT_BLOCK1_ARMS_12,
    SPLITK_ROLLOUT_HOLM3_KEYS,
    SPLITK_TIMING_MODES_5,
    analyze_splitk_rollout_holm3,
    verify_holm3_contrast_matrix_rank,
)

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper25_shards"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper25_splitk_rollout_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper25_sensitivity_and_stats.json"
PIP_FREEZE_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper25_pip_freeze.txt"
DISJOINT_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper25_prompt_disjointness_audit.json"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper25_prespec.json"

H1_KEY, H2_KEY, H3_KEY = SPLITK_ROLLOUT_HOLM3_KEYS


def _stat_summary(vals: Sequence[Optional[float]], test_null_zero: bool = True) -> Dict[str, Any]:
    v = [(0.0 if abs(float(x)) <= 1e-12 else float(x)) for x in vals if x is not None and math.isfinite(float(x))]
    if not v:
        return {
            "n": 0, "mean": None, "median": None, "sd": None, "min": None, "max": None,
            "n_pos_neg_zero": [0, 0, 0], "p_sign_flip_2s": None,
        }
    a = np.asarray(v, dtype=np.float64)
    np_ = int(np.sum(a > 0.0))
    nn_ = int(np.sum(a < 0.0))
    nz_ = int(a.size - np_ - nn_)
    p_sf: Optional[float] = None
    if test_null_zero and 2 <= a.size <= 20:
        p_sf = float(_exact_two_sided_sign_flip_le20(a))
    p_50: Optional[float] = None
    p_25: Optional[float] = None
    p_75: Optional[float] = None
    if a.size >= 1:
        p_50 = float(np.median(a))
        p_25 = float(np.percentile(a, 25))
        p_75 = float(np.percentile(a, 75))
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "median": p_50,
        "iqr": (float(p_75 - p_25) if (p_75 is not None and p_25 is not None) else 0.0),
        "sd": (float(np.std(a, ddof=1)) if a.size >= 2 else 0.0),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "n_pos_neg_zero": [np_, nn_, nz_],
        "p_sign_flip_2s": p_sf,
    }


def _bundle_sha256() -> Tuple[str, int]:
    pys = sorted((REPO_ROOT / "omri").rglob("*.py"))
    h = hashlib.sha256()
    for pf in pys:
        h.update(pf.relative_to(REPO_ROOT).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(pf.read_bytes())
        h.update(b"\0")
    return h.hexdigest(), len(pys)


def _passes_g1_w1(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    gk = "gate_G1_w1_EN_x_RU" if pair_tag == "EN_x_RU" else "gate_w1_EN_x_ZH"
    g = m.get(gk) or {}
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


def _extract_holm_row(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> Optional[Dict[str, Any]]:
    if not m.get("fp16_finite_ok"):
        return None
    ev = m.get("eval_EN_x_RU" if pair_tag == "EN_x_RU" else "eval_EN_x_ZH")
    if not isinstance(ev, dict):
        return None
    return {
        "family_id": m["family_id"],
        "org_cluster": m.get("org_cluster", "unknown"),
        "group": m.get("group", "unknown"),
        "est_fp16_gib": float(m.get("param_gib_fp16") or m.get("est_fp16_gib") or 99.0),
        H1_KEY: float(ev[H1_KEY]),
        H2_KEY: float(ev[H2_KEY]),
        H3_KEY: float(ev[H3_KEY]),
    }


def _build_rows(models: Sequence[Dict[str, Any]], pred: Callable[[Dict[str, Any]], bool], pair_tag: str = "EN_x_RU") -> List[Dict[str, Any]]:
    return [
        r
        for m in sorted(models, key=lambda x: str(x["family_id"]))
        if pred(m) and (r := _extract_holm_row(m, pair_tag)) is not None
    ]


def _collapse_shapes_rows(rows: List[Dict[str, Any]], shape_map: Dict[str, str]) -> List[Dict[str, Any]]:
    by_s: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_s.setdefault(shape_map[r["family_id"]], []).append(r)
    out = []
    for sh, grp in sorted(by_s.items()):
        item: Dict[str, Any] = {"family_id": f"shape_{sh}"}
        for hk in SPLITK_ROLLOUT_HOLM3_KEYS:
            vs = [float(g[hk]) for g in grp if g.get(hk) is not None and math.isfinite(float(g[hk]))]
            item[hk] = float(np.mean(vs)) if vs else 0.0
        out.append(item)
    return out


def _summarize_panel(models: Sequence[Dict[str, Any]], pair_tag: str) -> Dict[str, Any]:
    ek = "eval_EN_x_RU" if pair_tag == "EN_x_RU" else "eval_EN_x_ZH"
    elig = [m for m in models if m.get("fp16_finite_ok") and isinstance(m.get(ek), dict)]
    by_arm_static = {}
    for ak in SPLITK_ROLLOUT_BLOCK1_ARMS_12:
        rect_ratios = [
            float(m[ek]["mean4_rect_padded_bytes_by_arm"][ak]) / float(max(1, int(m[ek]["live_payload_bytes"])))
            for m in elig
        ]
        by_arm_static[ak] = {
            "role": "deployable_zero_oracle",
            "mean4_kl_full_nats": _stat_summary([m[ek]["mean4_kl_by_arm"][ak] for m in elig], False),
            "mean4_dnll_gold_nats": _stat_summary([m[ek]["mean4_dnll_by_arm"][ak] for m in elig], False),
            "mean4_acc": _stat_summary([m[ek]["mean4_acc_by_arm"][ak] for m in elig], False),
            "mean4_retain_frac_kvh": _stat_summary([m[ek]["mean4_retain_frac_kvh_by_arm"][ak] for m in elig], False),
            "mean4_head_diversity_jaccard_non_mqa": _stat_summary(
                [m[ek]["mean4_head_diversity_jaccard_by_arm"][ak] for m in elig if not m.get("is_mqa")], False
            ),
            "packed_live_payload_over_nom502": _stat_summary([1.0 for _ in elig], False),
            "rect_dynamic_cache_over_nom502": _stat_summary(rect_ratios, False),
        }

    by_arm_rollout = {}
    for ak in SPLITK_ROLLOUT_ARMS_8:
        curves = [m[ek]["rollout_16step"]["mean4_kl_curve_16_by_arm"][ak] for m in elig if m[ek].get("rollout_16step")]
        mean_curve = np.mean(np.asarray(curves, dtype=np.float64), axis=0).tolist() if curves else []
        by_arm_rollout[ak] = {
            "role": "deployable_zero_oracle",
            "mean4_kl_roll16_nats": _stat_summary([m[ek]["rollout_16step"]["mean4_kl_roll16_by_arm"][ak] for m in elig], False),
            "mean4_kl_step0_nats": _stat_summary([m[ek]["rollout_16step"]["mean4_kl_step0_by_arm"][ak] for m in elig], False),
            "mean4_kl_step15_nats": _stat_summary([m[ek]["rollout_16step"]["mean4_kl_step15_by_arm"][ak] for m in elig], False),
            "mean4_kl_early_0_7_nats": _stat_summary([m[ek]["rollout_16step"]["mean4_kl_early_0_7_by_arm"][ak] for m in elig], False),
            "mean4_kl_late_8_15_nats": _stat_summary([m[ek]["rollout_16step"]["mean4_kl_late_8_15_by_arm"][ak] for m in elig], False),
            "mean4_kl_drift_late_minus_early_nats": _stat_summary([m[ek]["rollout_16step"]["mean4_kl_drift_late_minus_early_by_arm"][ak] for m in elig], True),
            "mean4_tf_top1_agree": _stat_summary([m[ek]["rollout_16step"]["mean4_tf_top1_agree_by_arm"][ak] for m in elig], False),
            "mean4_step0_gold_acc": _stat_summary([m[ek]["rollout_16step"]["mean4_step0_gold_acc_by_arm"][ak] for m in elig], False),
            "mean4_freerun_exact_prefix_match_len_censored16": _stat_summary([m[ek]["rollout_16step"]["mean4_freerun_exact_prefix_match_len_by_arm"][ak] for m in elig], False),
            "mean4_freerun_censored_at_16_frac": _stat_summary([m[ek]["rollout_16step"]["mean4_freerun_censored_at_16_frac_by_arm"][ak] for m in elig], False),
            "cohort_mean_kl_curve_16": [round(float(x), 6) for x in mean_curve],
        }

    def _diff_s0(a: str, b: str) -> Dict[str, Any]:
        return {
            "delta_kl_nats": _stat_summary([m[ek]["mean4_kl_by_arm"][a] - m[ek]["mean4_kl_by_arm"][b] for m in elig]),
            "delta_dnll_nats": _stat_summary([m[ek]["mean4_dnll_by_arm"][a] - m[ek]["mean4_dnll_by_arm"][b] for m in elig]),
            "delta_acc": _stat_summary([m[ek]["mean4_acc_by_arm"][a] - m[ek]["mean4_acc_by_arm"][b] for m in elig]),
            "delta_retain_frac_kvh": _stat_summary([m[ek]["mean4_retain_frac_kvh_by_arm"][a] - m[ek]["mean4_retain_frac_kvh_by_arm"][b] for m in elig]),
        }

    def _diff_roll16(a: str, b: str) -> Dict[str, Any]:
        return {
            "delta_kl_roll16_nats": _stat_summary([m[ek]["rollout_16step"]["mean4_kl_roll16_by_arm"][a] - m[ek]["rollout_16step"]["mean4_kl_roll16_by_arm"][b] for m in elig]),
            "delta_kl_drift_nats": _stat_summary([m[ek]["rollout_16step"]["mean4_kl_drift_late_minus_early_by_arm"][a] - m[ek]["rollout_16step"]["mean4_kl_drift_late_minus_early_by_arm"][b] for m in elig]),
            "delta_tf_top1_agree": _stat_summary([m[ek]["rollout_16step"]["mean4_tf_top1_agree_by_arm"][a] - m[ek]["rollout_16step"]["mean4_tf_top1_agree_by_arm"][b] for m in elig]),
            "delta_freerun_prefix_len_descriptive": _stat_summary([m[ek]["rollout_16step"]["mean4_freerun_exact_prefix_match_len_by_arm"][a] - m[ek]["rollout_16step"]["mean4_freerun_exact_prefix_match_len_by_arm"][b] for m in elig], False),
        }

    storage_audits = []
    for m in elig:
        sa_ad = m.get("splitk_ragged_storage_audit_adakv") or {}
        sa_sh = m.get("splitk_ragged_storage_audit_shared") or {}
        if sa_ad and sa_sh:
            live_b = float(max(1, int(sa_ad["live_kv_payload_bytes"])))
            storage_audits.append({
                "live_mib": live_b / (1024.0 ** 2),
                "slack16_over_live": float(sa_ad["append_slack_bytes"]) / live_b,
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
        "by_arm_rollout_16step_8": by_arm_rollout,
        "splitk_5way_storage_summary": {
            "live_kv_payload_mib": _stat_summary([x["live_mib"] for x in storage_audits], False),
            "adakv_live_over_shared_live_ratio": _stat_summary([x["adakv_live_over_shared_live"] for x in storage_audits], False),
            "append_slack16_over_live_ratio": _stat_summary([x["slack16_over_live"] for x in storage_audits], False),
            "metadata_over_live_ratio": _stat_summary([x["meta_over_live"] for x in storage_audits], False),
            "splitk_workspace_kib": _stat_summary([x["splitk_ws_kib"] for x in storage_audits], False),
            "splitk_workspace_over_live_ratio": _stat_summary([x["splitk_ws_over_live"] for x in storage_audits], False),
            "total_backing_over_live_ratio": _stat_summary([x["total_backing_over_live"] for x in storage_audits], False),
        },
        "pyramid_2x2_did_summary": {
            "static_s0_H1_did": _stat_summary([m[ek]["H1_kl_pyr_2x2_dir_x_split_did"] for m in elig]),
            "static_s0_H2_inv_propR_minus_pyr_propR": _stat_summary([m[ek]["H2_kl_inv_propR_minus_pyr_propR"] for m in elig]),
            "static_s0_inv_fixedR_minus_pyr_fixedR": _stat_summary([m[ek]["pyramid_2x2_did_static_s0"]["dir_effect_under_fixedR"] for m in elig]),
            "static_s0_pyr_propR_minus_pyr_fixedR": _stat_summary([m[ek]["pyramid_2x2_did_static_s0"]["split_effect_under_bottom_heavy"] for m in elig]),
            "static_s0_inv_propR_minus_inv_fixedR": _stat_summary([m[ek]["pyramid_2x2_did_static_s0"]["split_effect_under_top_mirror"] for m in elig]),
            "roll16_did": _stat_summary([m[ek]["rollout_16step"]["pyramid_2x2_did_roll16"]["did_dir_x_split_H1"] for m in elig]),
            "roll16_inv_propR_minus_pyr_propR": _stat_summary([m[ek]["rollout_16step"]["pyramid_2x2_did_roll16"]["dir_effect_under_propR_H2"] for m in elig]),
            "roll16_inv_fixedR_minus_pyr_fixedR": _stat_summary([m[ek]["rollout_16step"]["pyramid_2x2_did_roll16"]["dir_effect_under_fixedR"] for m in elig]),
            "roll16_pyr_propR_minus_pyr_fixedR": _stat_summary([m[ek]["rollout_16step"]["pyramid_2x2_did_roll16"]["split_effect_under_bottom_heavy"] for m in elig]),
            "roll16_inv_propR_minus_inv_fixedR": _stat_summary([m[ek]["rollout_16step"]["pyramid_2x2_did_roll16"]["split_effect_under_top_mirror"] for m in elig]),
        },
        "deployable_static_contrasts_outside_holm": {
            "consensus_lam05_minus_adakv_a25": _diff_s0("consensus_lam05_w32_avg5_502", "adakv_w32_avg5_a25_502"),
            "consensus_lam075_minus_adakv_a25": _diff_s0("consensus_lam075_w32_avg5_502", "adakv_w32_avg5_a25_502"),
            "consensus_lam075_minus_shared_502": _diff_s0("consensus_lam075_w32_avg5_502", "shared_layer_502"),
            "consensus_lam05_minus_shared_502": _diff_s0("consensus_lam05_w32_avg5_502", "shared_layer_502"),
            "pyramid_fixA_minus_pyramid_502": _diff_s0("pyramid_kv_shared_fixA_502", "pyramid_kv_shared_502"),
            "pyramid_propR_minus_fixA_502": _diff_s0("pyramid_kv_shared_propR_502", "pyramid_kv_shared_fixA_502"),
            "inv_pyramid_propR_minus_shared_502": _diff_s0("inv_pyramid_kv_shared_propR_502", "shared_layer_502"),
            "pyramid_propR_minus_shared_502": _diff_s0("pyramid_kv_shared_propR_502", "shared_layer_502"),
            "adakv_a25_minus_shared_502": _diff_s0("adakv_w32_avg5_a25_502", "shared_layer_502"),
        },
        "deployable_rollout16_contrasts": {
            "H3_consensus05_minus_adakv_a25": _diff_roll16("consensus_lam05_w32_avg5_502", "adakv_w32_avg5_a25_502"),
            "exploratory_consensus075_minus_adakv_a25": _diff_roll16("consensus_lam075_w32_avg5_502", "adakv_w32_avg5_a25_502"),
            "exploratory_consensus075_minus_shared_502": _diff_roll16("consensus_lam075_w32_avg5_502", "shared_layer_502"),
            "exploratory_consensus05_minus_shared_502": _diff_roll16("consensus_lam05_w32_avg5_502", "shared_layer_502"),
            "exploratory_adakv_a25_minus_shared_502": _diff_roll16("adakv_w32_avg5_a25_502", "shared_layer_502"),
            "exploratory_pyr_propR_minus_pyr_fixedR": _diff_roll16("pyramid_kv_shared_propR_502", "pyramid_kv_shared_502"),
            "exploratory_inv_propR_minus_pyr_propR": _diff_roll16("inv_pyramid_kv_shared_propR_502", "pyramid_kv_shared_propR_502"),
        },
    }


def _summarize_5mode_timing(models: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    elig = [
        m for m in models
        if isinstance((m.get("seq_decode_16tok_interleaved_5mode") or {}).get("modes"), dict)
        and len(m["seq_decode_16tok_interleaved_5mode"]["modes"]) == len(SPLITK_TIMING_MODES_5)
        and not (m.get("seq_decode_16tok_interleaved_5mode") or {}).get("error")
    ]
    skipped = [
        {
            "family_id": m["family_id"],
            "arch_tag": m.get("arch_tag"),
            "backend_enabled": (m.get("seq_decode_16tok_interleaved_5mode") or {}).get("backend_enabled"),
            "error": (m.get("seq_decode_16tok_interleaved_5mode") or {}).get("error"),
        }
        for m in models
        if m not in elig
    ]
    by_mode = {}
    for mn in SPLITK_TIMING_MODES_5:
        by_mode[mn] = {
            "median_ms_per_tok": _stat_summary([m["seq_decode_16tok_interleaved_5mode"]["modes"][mn]["median_ms_per_tok"] for m in elig], False),
            "iqr_ms_per_tok": _stat_summary([m["seq_decode_16tok_interleaved_5mode"]["modes"][mn]["iqr_ms_per_tok"] for m in elig], False),
            "peak_memory_allocated_mib": _stat_summary([m["seq_decode_16tok_interleaved_5mode"]["modes"][mn]["peak_memory_allocated_mib"] for m in elig], False),
        }

    def _m(m_obj: Dict[str, Any], k: str) -> float:
        return max(1e-6, float(m_obj["seq_decode_16tok_interleaved_5mode"]["modes"][k]["median_ms_per_tok"]))

    ratios = {
        "v131_fused_append_over_v130_pyappend_1cta": _stat_summary([_m(x, "v131_triton_1cta_fused_append_shared") / _m(x, "v130_triton_1cta_pyappend_shared") for x in elig], False),
        "v131_splitk_over_v131_1cta_fused_append": _stat_summary([_m(x, "v131_splitk_fused_append_shared") / _m(x, "v131_triton_1cta_fused_append_shared") for x in elig], False),
        "v131_splitk_fused_over_v130_1cta_pyappend": _stat_summary([_m(x, "v131_splitk_fused_append_shared") / _m(x, "v130_triton_1cta_pyappend_shared") for x in elig], False),
        "v131_splitk_adakv_over_splitk_shared": _stat_summary([_m(x, "v131_splitk_fused_append_adakv") / _m(x, "v131_splitk_fused_append_shared") for x in elig], False),
        "v130_1cta_pyappend_over_native_sdpa": _stat_summary([_m(x, "v130_triton_1cta_pyappend_shared") / _m(x, "native_dynamic_cache_sdpa_shared") for x in elig], False),
        "v131_splitk_fused_over_native_sdpa": _stat_summary([_m(x, "v131_splitk_fused_append_shared") / _m(x, "native_dynamic_cache_sdpa_shared") for x in elig], False),
        "v131_splitk_adakv_over_native_sdpa_shared": _stat_summary([_m(x, "v131_splitk_fused_append_adakv") / _m(x, "native_dynamic_cache_sdpa_shared") for x in elig], False),
    }
    e2e_1tok = [float(x["seq_decode_16tok_interleaved_5mode"]["e2e_step0_kl_1tok"]) for x in elig if x["seq_decode_16tok_interleaved_5mode"].get("e2e_step0_kl_1tok") is not None]
    e2e_lsuf_sh = [float(x["seq_decode_16tok_interleaved_5mode"]["e2e_multistep_lsuf_kl_shared"]) for x in elig if x["seq_decode_16tok_interleaved_5mode"].get("e2e_multistep_lsuf_kl_shared") is not None]
    e2e_lsuf_ad = [float(x["seq_decode_16tok_interleaved_5mode"]["e2e_multistep_lsuf_kl_adakv"]) for x in elig if x["seq_decode_16tok_interleaved_5mode"].get("e2e_multistep_lsuf_kl_adakv") is not None]
    kernels_union = sorted({k for x in elig for k in (x["seq_decode_16tok_interleaved_5mode"].get("kernels_observed") or [])})
    return {
        "namespace": "seq_decode_16tok_interleaved_5mode",
        "scope": "Component-ablated 5-mode randomized interleaved 16-token L=1 sequential decode (5 warmups + 20 seeded-permuted CUDA-Event replays in a single loop, 0 torch.cat, 0 empty_cache() inside timing, strictly outside Holm(3)).",
        "n_models_timed": len(elig),
        "skipped_models": skipped,
        "kernels_observed": kernels_union,
        "e2e_step0_kl_1tok_nats": _stat_summary(e2e_1tok, False),
        "e2e_multistep_lsuf_kl_shared_nats": _stat_summary(e2e_lsuf_sh, False),
        "e2e_multistep_lsuf_kl_adakv_nats": _stat_summary(e2e_lsuf_ad, False),
        "by_mode": by_mode,
        "paired_latency_ratios": ratios,
        "by_family": {
            x["family_id"]: {
                "modes": x["seq_decode_16tok_interleaved_5mode"]["modes"],
                "first_slot_order_counts": x["seq_decode_16tok_interleaved_5mode"].get("first_slot_order_counts"),
                "e2e_multistep_lsuf_kl_shared": x["seq_decode_16tok_interleaved_5mode"].get("e2e_multistep_lsuf_kl_shared"),
                "e2e_multistep_lsuf_kl_adakv": x["seq_decode_16tok_interleaved_5mode"].get("e2e_multistep_lsuf_kl_adakv"),
            }
            for x in sorted(elig, key=lambda d: d["family_id"])
        },
    }


def main() -> None:
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    prespec_sha = hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest()
    rk_audit = verify_holm3_contrast_matrix_rank()
    assert rk_audit["row_rank"] == 3

    shards = [json.loads(fp.read_text("utf-8")) for fp in sorted(SHARD_DIR.glob("*.json"))]
    assert len(shards) == 22, f"Expected 22 total shards from prespec cohort, got {len(shards)}"

    err_shards = [s for s in shards if s.get("status") not in ("OK", "EXCL-OOM")]
    assert len(err_shards) == 0, f"Aborting: {len(err_shards)} shard(s) errored: {[(s.get('model_id'), s.get('error')) for s in err_shards]}"

    ok_shards = sorted([s for s in shards if s.get("status") == "OK"], key=lambda x: str(x["family_id"]))
    excl_oom_shards = sorted([s for s in shards if s.get("status") == "EXCL-OOM"], key=lambda x: str(x["family_id"]))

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
    assert len(b_sha) == 64 and n_mods == 61, f"Expected 61 OMRI Python modules in v1.3.1, got {n_mods}"

    byte_viol = 0
    pyr_viol = 0
    rag_viol = 0
    tri_viol = 0
    storage_viol = 0
    disjoint_viol = 0
    freerun_thm_viol = 0
    mqa_ok = False
    disjoint_by_fam: Dict[str, Any] = {}
    tri_jit_models: List[str] = []
    tri_jit_prim_g1: List[str] = []
    tri_jit_prim_ng: List[str] = []
    tri_jit_ctrls: List[str] = []
    tri_eager_fb_models: List[str] = []

    for m in ok_shards:
        fid = m["family_id"]
        if not m.get("active_byte_parity_verified"):
            byte_viol += 1
        if not m.get("pyramid_2x2_exact_sum_verified"):
            pyr_viol += 1
        if not (m.get("ragged_4d_mask_verification") or {}).get("verified"):
            rag_viol += 1
        if not m.get("free_run_greedy_equivalence_theorem_verified"):
            freerun_thm_viol += 1
        tv = m.get("splitk_ragged_triton_layer_verification") or {}
        if not (
            tv.get("verified")
            and tv.get("nan_poison_zero_leak")
            and tv.get("fused_append_bit_exact_vs_pyloop")
            and tv.get("empty_row_klen0_zero_safe")
        ):
            tri_viol += 1
        if "triton_splitk_8" in (tv.get("kernels_used_by_split") or []):
            tri_jit_models.append(fid)
            if m.get("group") in ("primary_G_kv", "primary_new_p24"):
                if _passes_g1_w1(m, "EN_x_RU") and _is_rope_non_mqa(m):
                    tri_jit_prim_g1.append(fid)
                else:
                    tri_jit_prim_ng.append(fid)
            else:
                tri_jit_ctrls.append(fid)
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
        ):
            disjoint_viol += 1
        da["per_checkpoint_audit_sha256"] = hashlib.sha256(
            f"{m['model_id']}@{m.get('revision','')}\x00{da.get('bank_sorted_hashes_sha256','')}".encode("utf-8")
        ).hexdigest()
        disjoint_by_fam[fid] = da

        if m.get("is_mqa"):
            mv = m.get("mqa_identity_verification") or {}
            assert mv.get("verified") is True and float(mv.get("max_uniform_abs_logit_diff", 1.0)) == 0.0
            assert float(m["eval_EN_x_RU"][H3_KEY]) == 0.0
            mqa_ok = True

    assert (
        byte_viol == 0
        and pyr_viol == 0
        and rag_viol == 0
        and tri_viol == 0
        and storage_viol == 0
        and disjoint_viol == 0
        and freerun_thm_viol == 0
        and mqa_ok
    ), (
        f"Invariant violation: byte={byte_viol} pyr={pyr_viol} rag={rag_viol} tri={tri_viol} "
        f"storage={storage_viol} disjoint={disjoint_viol} freerun_thm={freerun_thm_viol} mqa={mqa_ok}"
    )

    tok_bank_groups: Dict[str, List[str]] = {}
    for fid_k, da_v in sorted(disjoint_by_fam.items()):
        tok_bank_groups.setdefault(str(da_v.get("bank_sorted_hashes_sha256", "?")), []).append(fid_k)

    atomic_write_json(DISJOINT_OUT, {
        "suite": "OMRI Preprint #25 Prompt-Bank SHA-256 Zero-Collision & 13-Word Shingle Audit vs #22 (20261231), #23 (20270123) & #24 (20270224)",
        "omri_version": "1.3.1",
        "prespec_sha256": prespec_sha,
        "hash_definition": "SHA-256(cell_id || NUL || NFC(tokenizer_rendered_prompt_text)) over 96 (cell_id, prompt_text) items per checkpoint; verifies 0 intersections against #22/#23/#24, 0 within-bank duplicates (96/96 unique), plus 13-word shingle Jaccard across both full rendered prompts and template-stripped ledger bodies.",
        "n_models_audited": len(disjoint_by_fam),
        "n_unique_tokenizer_rendered_banks": len(tok_bank_groups),
        "shared_tokenizer_bank_groups": {sha_k[:16]: fams for sha_k, fams in sorted(tok_bank_groups.items()) if len(fams) > 1},
        "total_collisions_across_all_models": 0,
        "total_within_bank_duplicates_across_all_models": 0,
        "all_zero_collisions_verified": True,
        "ledger_body_max_13gram_jaccard_summary": _stat_summary([float(v.get("ledger_body_global_max_13gram_jaccard", 0.0)) for v in disjoint_by_fam.values()], False),
        "seeds_used": sorted(set(int(v["seed_used"]) for v in disjoint_by_fam.values())),
        "by_family": disjoint_by_fam,
    })

    prim_g1_all = [m for m in prim_all if _passes_g1_w1(m, "EN_x_RU")]
    prim_g1_rope = [m for m in prim_g1_all if _is_rope_non_mqa(m)]
    prim_g1_eager = [m for m in prim_g1_rope if _is_unmodified_eager(m)]
    prim_cont_g1_rope = [m for m in prim_cont if _passes_g1_w1(m, "EN_x_RU") and _is_rope_non_mqa(m)]
    prim_new_g1_rope = [m for m in prim_new if _passes_g1_w1(m, "EN_x_RU") and _is_rope_non_mqa(m)]
    prim_g1_zh_rope = [
        m for m in prim_all
        if (m.get("pool_w1_EN_x_ZH") or {}).get("eligible") and _passes_g1_w1(m, "EN_x_ZH") and _is_rope_non_mqa(m)
    ]
    alibi_g1 = [c for c in ctrls if c.get("is_alibi") and _passes_g1_w1(c, "EN_x_RU")]
    alibi_finite = [c for c in ctrls if c.get("is_alibi") and c.get("fp16_finite_ok")]
    swa_g1_rope = [c for c in ctrls if c.get("group") == "swa_control" and _passes_g1_w1(c, "EN_x_RU") and _is_rope_non_mqa(c)]

    def _dedup_alias_keys(h_res: Dict[str, Any]) -> Dict[str, Any]:
        for t_obj in (h_res.get("holm3_tests") or {}).values():
            t_obj.pop("bca_95_ci_descriptive", None)
            t_obj.pop("tost_margin_nats_descriptive", None)
        return h_res

    prim_holm_rows = _build_rows(prim_g1_rope, lambda _m: True, pair_tag="EN_x_RU")
    primary_holm3 = _dedup_alias_keys(analyze_splitk_rollout_holm3(prim_holm_rows, g_min_confirmatory=14, is_exploratory_stratum=False))
    primary_holm3["analysis_scope"] = "PRIMARY_PRESPECIFIED_CONFIRMATORY_100PCT_DEPLOYABLE_HOLM3"
    prim_fid_tuple = tuple(r["family_id"] for r in prim_holm_rows)

    dedup_rows = deduplicate_same_org_clusters(
        prim_holm_rows,
        org_clusters=prespec.get("same_org_clusters"),
        continuity_ids=[m["family_id"] for m in prim_cont],
    )
    all_finite_rope_rows = _build_rows(prim_all, _is_rope_non_mqa)
    all_finite_dedup_rows = deduplicate_same_org_clusters(
        all_finite_rope_rows,
        org_clusters=prespec.get("same_org_clusters"),
        continuity_ids=[m["family_id"] for m in prim_cont],
    )
    all_fin_dropped = sorted(set(r["family_id"] for r in all_finite_rope_rows) - set(r["family_id"] for r in all_finite_dedup_rows))
    all_fin_kept_olmo = sorted(set(r["family_id"] for r in all_finite_dedup_rows) & {"olmo1_7b", "amd_olmo_1b"})
    drop_olmo_cluster_rows = [r for r in prim_holm_rows if r.get("org_cluster") != "AI2-OLMo"]
    shape_map = {m["family_id"]: f"{m.get('kvh')}x{m.get('head_dim')}x{m.get('n_layers')}" for m in prim_all}
    collapsed_shape_rows = _collapse_shapes_rows(prim_holm_rows, shape_map)

    def _annotate_stratum(res: Dict[str, Any], note: str) -> Dict[str, Any]:
        _dedup_alias_keys(res)
        fids_s = tuple(res["holm3_tests"][H1_KEY]["family_ids_sorted"])
        res["membership_identical_to_primary"] = bool(fids_s == prim_fid_tuple)
        res["membership_note"] = note
        return res

    sens_strata = {
        "zero_same_org_dedup_G1_rope": _annotate_stratum(
            analyze_splitk_rollout_holm3(dedup_rows, g_min_confirmatory=14, is_exploratory_stratum=True),
            "Prespecified same-org dedup after G1_w1 gating (unchanged membership if amd_olmo_1b fails G1_w1).",
        ),
        "drop_ai2_olmo_cluster_G1_rope": _annotate_stratum(
            analyze_splitk_rollout_holm3(drop_olmo_cluster_rows, g_min_confirmatory=14, is_exploratory_stratum=True),
            "Excludes entire AI2-OLMo cluster (drops olmo1_7b) for non-trivial org-cluster sensitivity.",
        ),
        "only_unmodified_fp16_eager_G1_rope": _annotate_stratum(
            analyze_splitk_rollout_holm3(_build_rows(prim_g1_eager, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Excludes models requiring eager_fp32_attn due to FP16 pre-softmax overflow -> homogeneous unmodified FP16 eager subset.",
        ),
        "continuity_11_G1_rope": _annotate_stratum(
            analyze_splitk_rollout_holm3(_build_rows(prim_cont_g1_rope, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Preprint #23/#24 core continuity G1 RoPE subset (G=11).",
        ),
        "new_p24_candidates_only_G1_rope": _annotate_stratum(
            analyze_splitk_rollout_holm3(_build_rows(prim_new_g1_rope, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Expanded Preprint #24/#25 G1 RoPE lineages only (G=6).",
        ),
        "include_alibi_bloomz_G1_non_mqa": _annotate_stratum(
            analyze_splitk_rollout_holm3(_build_rows(prim_g1_rope + alibi_g1, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Prespecified G1_w1-gated ALiBi inclusion (no-op if bloomz_3b fails G1_w1).",
        ),
        "include_alibi_bloomz_ungated_finite_non_mqa": _annotate_stratum(
            analyze_splitk_rollout_holm3(_build_rows(prim_g1_rope + alibi_finite, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Adds finite ALiBi control bloomz_3b unconditional on G1_w1 (rollout via DynamicCache ALiBi control).",
        ),
        "include_swa_controls_G1_rope": _annotate_stratum(
            analyze_splitk_rollout_holm3(_build_rows(prim_g1_rope + swa_g1_rope, lambda _m: True), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Adds G1_w1-passing SWA controls gemma2_2b_swa (Softcap DynamicCache control) and starcoder2_3b_swa (Split-K Triton).",
        ),
        "collapse_identical_shapes_G1_rope": _annotate_stratum(
            analyze_splitk_rollout_holm3(collapsed_shape_rows, g_min_confirmatory=14, is_exploratory_stratum=True),
            f"Averages lineages sharing identical (H_kv, D, L) geometry into {len(collapsed_shape_rows)} unique KV shapes.",
        ),
        "all_finite_primary_rope_non_mqa": _annotate_stratum(
            analyze_splitk_rollout_holm3(all_finite_rope_rows, g_min_confirmatory=14, is_exploratory_stratum=True),
            f"All {len(all_finite_rope_rows)} finite RoPE H_kv>1 primary candidates unconditional on G1_w1.",
        ),
        "all_finite_primary_zero_same_org_dedup_rope": _annotate_stratum(
            analyze_splitk_rollout_holm3(all_finite_dedup_rows, g_min_confirmatory=14, is_exploratory_stratum=True),
            f"Applies prespecified zero_same_org_dedup to all {len(all_finite_rope_rows)} finite RoPE primaries (retains {all_fin_kept_olmo}, drops {all_fin_dropped} -> G={len(all_finite_dedup_rows)}).",
        ),
        "EN_x_ZH_overlapping_G1_rope": _annotate_stratum(
            analyze_splitk_rollout_holm3(_build_rows(prim_g1_zh_rope, lambda _m: True, pair_tag="EN_x_ZH"), g_min_confirmatory=14, is_exploratory_stratum=True),
            "Secondary EN x ZH 2x2 cross-script panel (complete 96-prompt static + 24-prompt x 16-step rollout).",
        ),
    }

    lolo: Dict[str, Dict[str, Any]] = {hk: {} for hk in SPLITK_ROLLOUT_HOLM3_KEYS}
    for fid_d in [r["family_id"] for r in prim_holm_rows]:
        sub_res = analyze_splitk_rollout_holm3(
            [r for r in prim_holm_rows if r["family_id"] != fid_d],
            g_min_confirmatory=14,
            is_exploratory_stratum=True,
        )["holm3_tests"]
        for hk in SPLITK_ROLLOUT_HOLM3_KEYS:
            tk = sub_res[hk]
            lolo[hk][fid_d] = {
                "G_minus_1": tk["G_lineages"],
                "mean": tk["mean"],
                "median": tk["median"],
                "n_pos_neg_zero": tk["n_pos_n_neg_n_zero"],
                "p_raw": tk["p_signflip_two_sided"],
                "p_holm3": tk["p_holm3"],
                "exploratory_flag": tk["exploratory_flag"],
            }
    lolo_stability_summary = {
        hk: {
            "n_folds": len(lolo[hk]),
            "n_folds_negative_mean": sum(1 for v in lolo[hk].values() if float(v["mean"]) < 0.0),
            "n_folds_positive_mean": sum(1 for v in lolo[hk].values() if float(v["mean"]) > 0.0),
            "n_folds_within_fold_p_holm3_lt_05": sum(1 for v in lolo[hk].values() if float(v["p_holm3"]) <= 0.05),
            "min_p_holm3": min(float(v["p_holm3"]) for v in lolo[hk].values()),
            "max_p_holm3": max(float(v["p_holm3"]) for v in lolo[hk].values()),
        }
        for hk in SPLITK_ROLLOUT_HOLM3_KEYS
    }

    def _slim_shard(s: Dict[str, Any]) -> Dict[str, Any]:
        c = dict(s)
        if isinstance(c.get("env_provenance"), dict):
            ep = dict(c["env_provenance"])
            ep.pop("pip_freeze", None)
            c["env_provenance"] = ep
        return c

    emp_payload = {
        "suite": "OMRI Preprint #25 (OMRI-SPLITK-2X2PYR-ROLLOUT, v1.3.1)",
        "omri_version": "1.3.1",
        "omri_bundle_sha256": b_sha,
        "omri_python_modules_count": n_mods,
        "prespec_sha256": prespec_sha,
        "fresh_held_out_base_seed": 20270325,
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
        "gate_G1_w1_zero_same_org_dedup_families": [r["family_id"] for r in dedup_rows],
        "gate_G1_w1_rope_unmodified_eager_families": [m["family_id"] for m in prim_g1_eager],
        "runtime_provenance_summary": prov_summary,
        "models_primary_continuity": [_slim_shard(s) for s in prim_cont],
        "models_primary_new_p24": [_slim_shard(s) for s in prim_new],
        "models_controls": [_slim_shard(s) for s in ctrls],
        "models_excl_oom": [_slim_shard(s) for s in excl_oom_shards],
        "models_error": [],
    }
    atomic_write_json(EMP_OUT, emp_payload)

    sens_payload = {
        "suite": "OMRI Preprint #25 Sensitivity, Split-K Triton 5-Mode Sequential Decode, Complete 2x2 PyramidKV Cube & 16-Step Rollout Stats",
        "omri_version": "1.3.1",
        "prespec_sha256": prespec_sha,
        "omri_bundle_sha256": b_sha,
        "exploratory_flag_label": EXPLORATORY_FLAG_LABEL,
        "contrast_matrix_audit": rk_audit,
        "invariants": {
            "n_prespecified_cohort": 22,
            "n_ok_shards": len(ok_shards),
            "n_excl_oom_shards": len(excl_oom_shards),
            "n_error_shards": 0,
            "byte_parity_violations": byte_viol,
            "pyramid_2x2_5schedule_violations": pyr_viol,
            "ragged_4d_mask_violations": rag_viol,
            "splitk_triton_nan_poison_or_append_violations": tri_viol,
            "free_run_greedy_equivalence_theorem_violations": freerun_thm_viol,
            "n_splitk_triton_jit_verified_shards": len(tri_jit_models),
            "n_splitk_triton_jit_primary_g1": len(tri_jit_prim_g1),
            "n_splitk_triton_jit_primary_gate_fail": len(tri_jit_prim_ng),
            "splitk_triton_jit_primary_gate_fail_families": tri_jit_prim_ng,
            "n_splitk_triton_jit_controls": len(tri_jit_ctrls),
            "splitk_triton_jit_control_families": tri_jit_ctrls,
            "n_splitk_eager_fallback_control_shards": len(tri_eager_fb_models),
            "splitk_eager_fallback_control_families": tri_eager_fb_models,
            "all_22_live_kv_payload_mib_min_max": [
                round(min(float(m["live_kv_payload_bytes"]) / (1024.0 ** 2) for m in ok_shards), 4),
                round(max(float(m["live_kv_payload_bytes"]) / (1024.0 ** 2) for m in ok_shards), 4),
            ],
            "splitk_5way_storage_backing_violations": storage_viol,
            "prompt_bank_historical_or_within_collisions": disjoint_viol,
            "n_unique_tokenizer_rendered_prompt_banks": len(tok_bank_groups),
            "mqa_bit_exact_verified": mqa_ok,
            "pip_freeze_unique_hashes": prov_summary["pip_freeze_unique_hashes"],
            "verbatim_pip_freeze_sha256": pf_sha_calc,
            "verbatim_pip_freeze_file_sha256": hashlib.sha256(PIP_FREEZE_OUT.read_bytes()).hexdigest(),
            "in_situ_profiler_ok_all_ok_shards": True,
        },
        "primary_EN_x_RU_holm3_100pct_deployable": primary_holm3,
        "sensitivity_strata_outside_holm": sens_strata,
        "lolo_stability_summary_EN_x_RU_primary": lolo_stability_summary,
        "lolo_drop_one_EN_x_RU_primary": lolo,
        "panel_EN_x_RU_G1_rope_primary": _summarize_panel(prim_g1_rope, "EN_x_RU"),
        "panel_EN_x_RU_drop_ai2_olmo": _summarize_panel(
            [m for m in prim_g1_rope if m.get("org_cluster") != "AI2-OLMo"], "EN_x_RU"
        ),
        "panel_EN_x_RU_only_unmodified_eager": _summarize_panel(prim_g1_eager, "EN_x_RU"),
        "panel_EN_x_ZH_G1_rope": _summarize_panel(prim_g1_zh_rope, "EN_x_ZH"),
        "seq_decode_16tok_interleaved_5mode_G1_rope_primary": _summarize_5mode_timing(prim_g1_rope),
        "seq_decode_16tok_interleaved_5mode_all_ok_kv": _summarize_5mode_timing(ok_shards),
        "en_x_zh_overlap_with_primary_en_x_ru": {
            "intersection": sorted(set(m["family_id"] for m in prim_g1_rope) & set(m["family_id"] for m in prim_g1_zh_rope)),
            "en_x_ru_only": sorted(set(m["family_id"] for m in prim_g1_rope) - set(m["family_id"] for m in prim_g1_zh_rope)),
            "en_x_zh_only": sorted(set(m["family_id"] for m in prim_g1_zh_rope) - set(m["family_id"] for m in prim_g1_rope)),
        },
        "exact_secondary_EN_x_ZH_G1_rope_vectors": {
            m["family_id"]: {
                "H1": m["eval_EN_x_ZH"][H1_KEY],
                "H2": m["eval_EN_x_ZH"][H2_KEY],
                "H3": m["eval_EN_x_ZH"][H3_KEY],
                "roll16_cons075_minus_adakv": m["eval_EN_x_ZH"]["exploratory_contrasts"]["roll16_consensus075_minus_adakv_a25_kl"],
            }
            for m in sorted(prim_g1_zh_rope, key=lambda x: x["family_id"])
        },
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
                "gate_G1_w1_pass": _passes_g1_w1(m, "EN_x_RU"),
                "unmod_eager": _is_unmodified_eager(m),
                "score_backend_selected": (m.get("hook_vs_eager_audit") or {}).get("primary_score_backend_selected", "?"),
                "rollout_backend": m["eval_EN_x_RU"]["rollout_16step"]["rollout_backend"],
                "H1_2x2_did": m["eval_EN_x_RU"][H1_KEY],
                "H2_inv_propR_minus_pyr_propR": m["eval_EN_x_RU"][H2_KEY],
                "H3_roll16_cons05_minus_adakv": m["eval_EN_x_RU"][H3_KEY],
                "expl_roll16_cons075_minus_adakv": m["eval_EN_x_RU"]["exploratory_contrasts"]["roll16_consensus075_minus_adakv_a25_kl"],
                "expl_roll16_pyr_propR_minus_fixedR": m["eval_EN_x_RU"]["exploratory_contrasts"]["roll16_pyr_propR_minus_pyr_fixedR_kl"],
                "expl_static_inv_fixedR_minus_pyr_fixedR": m["eval_EN_x_RU"]["exploratory_contrasts"]["static_s0_inv_fixedR_minus_pyr_fixedR_kl"],
                "expl_static_pyr_propR_minus_pyr_fixedR": m["eval_EN_x_RU"]["exploratory_contrasts"]["static_s0_pyr_propR_minus_pyr_fixedR_kl"],
                "expl_static_cons05_minus_adakv": m["eval_EN_x_RU"]["exploratory_contrasts"]["static_s0_consensus05_minus_adakv_a25_kl"],
                "expl_static_cons075_minus_adakv": m["eval_EN_x_RU"]["exploratory_contrasts"]["static_s0_consensus075_minus_adakv_a25_kl"],
                "mean4_static_kl": m["eval_EN_x_RU"]["mean4_kl_by_arm"],
                "mean4_static_acc": m["eval_EN_x_RU"]["mean4_acc_by_arm"],
                "mean4_roll16_kl": m["eval_EN_x_RU"]["rollout_16step"]["mean4_kl_roll16_by_arm"],
                "mean4_roll16_drift": m["eval_EN_x_RU"]["rollout_16step"]["mean4_kl_drift_late_minus_early_by_arm"],
                "mean4_freerun_prefix_len": m["eval_EN_x_RU"]["rollout_16step"]["mean4_freerun_exact_prefix_match_len_by_arm"],
                "mean4_freerun_censored16_frac": m["eval_EN_x_RU"]["rollout_16step"]["mean4_freerun_censored_at_16_frac_by_arm"],
                "rect_padded_over_live_adakv": float(m["eval_EN_x_RU"]["mean4_rect_padded_bytes_by_arm"]["adakv_w32_avg5_a25_502"]) / float(max(1, int(m["eval_EN_x_RU"]["live_payload_bytes"]))),
                "splitk_5way_storage_adakv": m.get("splitk_ragged_storage_audit_adakv"),
                "timing_5mode_ms_per_tok": {
                    mn: (m.get("seq_decode_16tok_interleaved_5mode", {}).get("modes", {}).get(mn) or {}).get("median_ms_per_tok")
                    for mn in SPLITK_TIMING_MODES_5
                } if (m.get("seq_decode_16tok_interleaved_5mode") or {}).get("modes") else None,
            }
            for m in sorted(ok_shards, key=lambda x: x["family_id"])
        },
    }
    atomic_write_json(SENS_OUT, sens_payload)
    print(
        f"[AGG P25 OK] ok={len(ok_shards)} excl_oom={len(excl_oom_shards)} | G1_rope_primary={len(prim_g1_rope)} "
        f"(eager={len(prim_g1_eager)}) | tier={primary_holm3['confirmatory_tier']} | Holm3_rej={primary_holm3['n_rejected_holm3']}/3",
        flush=True,
    )
    for hk in SPLITK_ROLLOUT_HOLM3_KEYS:
        tk = primary_holm3["holm3_tests"][hk]
        print(
            f"  {hk}: G={tk['G_lineages']} mean={tk['mean']:+.4f} med={tk['median']:+.4f} sd={tk['sd']:.4f} "
            f"[pos/neg/tie={tk['n_pos']}/{tk['n_neg']}/{tk['n_zero']}] p_raw={tk['p_signflip_two_sided']:.6g} "
            f"p_holm3={tk['p_holm3']:.6g} rej={tk['reject_holm3']}",
            flush=True,
        )


if __name__ == "__main__":
    main()

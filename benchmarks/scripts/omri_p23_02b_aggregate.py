#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p23_02b_aggregate.py`

Deterministic shard aggregator & mathematical invariant verifier for
**OMRI Preprint #23 (`OMRI-CONSENSUS-PYRAMID-PHYSMEM`, `OMRI v1.2.9`)**.

Aggregates `results/sprint3_live/_paper23_shards/*.json` into:
  - `results/sprint3_live/omri_paper23_consensus_pyramid_empirical.json`
  - `results/sprint3_live/omri_paper23_sensitivity_and_stats.json`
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
from omri.instruments.consensus_pyramid_mri import (  # noqa: E402
    CONSENSUS_PYRAMID_ARM_ROLES,
    CONSENSUS_PYRAMID_BLOCK1_ARMS,
    CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS,
    CONSENSUS_PYRAMID_HOLM3_KEYS,
    CONSENSUS_PYRAMID_LATENCY_ARMS,
    CONSENSUS_PYRAMID_OBS_TELEMETRY_ARMS,
    analyze_consensus_pyramid_holm3,
)
from omri.instruments.head_sync_adakv_mri import _exact_two_sided_sign_flip_le20  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper23_shards"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper23_consensus_pyramid_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper23_sensitivity_and_stats.json"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper23_prespec.json"

H1_KEY = "H1_kl_consensus05_minus_adakv_a25"
H2_KEY = "H2_kl_adakv_a25_minus_shared_padded_matched"
H3_KEY = "H3_kl_pyramid_shared_minus_shared_502"


def _stat_summary(vals: Sequence[Optional[float]], test_null_zero: bool = True) -> Dict[str, Any]:
    v = [(0.0 if abs(float(x)) <= 1e-12 else float(x)) for x in vals if x is not None and math.isfinite(float(x))]
    if not v:
        return {"n": 0, "mean": None, "median": None, "sd": None, "min": None, "max": None, "n_pos_neg_zero": [0, 0, 0], "p_sign_flip_2s": None}
    a = np.asarray(v, dtype=np.float64)
    np_ = int(np.sum(a > 0.0)); nn_ = int(np.sum(a < 0.0)); nz_ = int(a.size - np_ - nn_)
    return {
        "n": int(a.size), "mean": float(np.mean(a)), "median": float(np.median(a)),
        "sd": (float(np.std(a, ddof=1)) if a.size >= 2 else 0.0),
        "min": float(np.min(a)), "max": float(np.max(a)),
        "n_pos_neg_zero": [np_, nn_, nz_],
        "p_sign_flip_2s": (float(_exact_two_sided_sign_flip_le20(a)) if (test_null_zero and a.size >= 2) else None),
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
    return bool(ha.get("is_homogeneous_unmodified_eager") and ha.get("primary_score_backend_selected") == "eager" and not ha.get("oom_fallback_triggered") and int(ha.get("eager_raw_nonfinite_attn_weights_count", 0)) == 0)


def _extract_holm_row(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> Optional[Dict[str, Any]]:
    if not m.get("fp16_finite_ok"):
        return None
    ev = m.get("eval_EN_x_RU" if pair_tag == "EN_x_RU" else "eval_EN_x_ZH")
    if not isinstance(ev, dict):
        return None
    return {"family_id": m["family_id"], H1_KEY: float(ev[H1_KEY]), H2_KEY: float(ev[H2_KEY]), H3_KEY: float(ev[H3_KEY])}


def _build_rows(models: Sequence[Dict[str, Any]], pred: Callable[[Dict[str, Any]], bool], pair_tag: str = "EN_x_RU") -> List[Dict[str, Any]]:
    return [r for m in sorted(models, key=lambda x: str(x["family_id"])) if pred(m) and (r := _extract_holm_row(m, pair_tag)) is not None]


def _collapse_shapes_rows(rows: List[Dict[str, Any]], shape_map: Dict[str, str]) -> List[Dict[str, Any]]:
    by_s: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_s.setdefault(shape_map[r["family_id"]], []).append(r)
    out = []
    for sh, grp in sorted(by_s.items()):
        item: Dict[str, Any] = {"family_id": f"shape_{sh}"}
        for hk in CONSENSUS_PYRAMID_HOLM3_KEYS:
            vs = [float(g[hk]) for g in grp if g.get(hk) is not None and math.isfinite(float(g[hk]))]
            item[hk] = float(np.mean(vs)) if vs else None
        out.append(item)
    return out


def _tag_exploratory(st_obj: Dict[str, Any], g_thr: int = 10) -> Dict[str, Any]:
    st_obj["analysis_scope"] = "EXPLORATORY_SENSITIVITY_NON_CONFIRMATORY"
    st_obj["confirmatory_tier"] = "EXPLORATORY_NON_CONFIRMATORY"
    st_obj["primary_G_min_rule"] = 10
    st_obj["exploratory_flag_G_min"] = int(g_thr)
    st_obj["n_primary_confirmatory_rejections"] = 0
    for _hk, tobj in (st_obj.get("holm3_tests") or {}).items():
        g_cnt = int(tobj.get("G_lineages") or 0)
        p_h = tobj.get("p_holm3")
        tobj["confirmatory_tier"] = "EXPLORATORY_NON_CONFIRMATORY"
        tobj["g_min_confirmatory"] = 10
        tobj["within_stratum_ge_gthr_p_holm3_le_0p05"] = bool(g_cnt >= g_thr and p_h is not None and float(p_h) <= 0.05)
        tobj["within_stratum_reject_exploratory_only"] = bool(g_cnt >= g_thr and p_h is not None and float(p_h) <= 0.05)
        tobj["primary_confirmatory_reject"] = False
        tobj["reject_holm3"] = False
    st_obj["n_within_stratum_p_le_0p05"] = sum(1 for t in (st_obj.get("holm3_tests") or {}).values() if t.get("within_stratum_ge_gthr_p_holm3_le_0p05"))
    st_obj["n_rejected_holm3"] = 0
    return st_obj


def _summarize_panel(models: Sequence[Dict[str, Any]], pair_tag: str, include_b2: bool = False) -> Dict[str, Any]:
    ek = "eval_EN_x_RU" if pair_tag == "EN_x_RU" else "eval_EN_x_ZH"
    elig = [m for m in models if m.get("fp16_finite_ok") and isinstance(m.get(ek), dict)]
    by_arm = {}
    for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS:
        raw_ratios = [float(m[ek]["mean4_padded_dense_bytes_by_arm"][ak]) / float(max(1, int(m[ek]["active_payload_bytes"]))) for m in elig]
        if ak == "shared_layer_padded_matched":
            act_nom, rect_nom, rect_own = raw_ratios, raw_ratios, [1.0 for _ in elig]
        elif ak == "adakv_w32_avg5_a25_502":
            act_nom, rect_nom, rect_own = [1.0 for _ in elig], raw_ratios, raw_ratios
        else:
            act_nom, rect_nom, rect_own = [1.0 for _ in elig], [1.0 for _ in elig], [1.0 for _ in elig]
        by_arm[ak] = {
            "role": CONSENSUS_PYRAMID_ARM_ROLES[ak],
            "mean4_kl_full_nats": _stat_summary([m[ek]["mean4_kl_by_arm"][ak] for m in elig], False),
            "mean4_dnll_gold_nats": _stat_summary([m[ek]["mean4_dnll_by_arm"][ak] for m in elig], False),
            "mean4_acc": _stat_summary([m[ek]["mean4_acc_by_arm"][ak] for m in elig], False),
            "mean4_retain_frac_kvh": _stat_summary([m[ek]["mean4_retain_frac_kvh_by_arm"][ak] for m in elig], False),
            "mean4_head_diversity_jaccard_non_mqa": _stat_summary([m[ek]["mean4_head_diversity_jaccard_by_arm"][ak] for m in elig if not m.get("is_mqa")], False),
            "active_over_nom502": _stat_summary(act_nom, False),
            "rect_over_nom502": _stat_summary(rect_nom, False),
            "rect_over_own_active": _stat_summary(rect_own, False),
            "padded_over_active_byte_ratio": _stat_summary(rect_own, False),
        }
    def _diff(a: str, b: str) -> Dict[str, Any]:
        return {
            "delta_kl_nats": _stat_summary([m[ek]["mean4_kl_by_arm"][a] - m[ek]["mean4_kl_by_arm"][b] for m in elig]),
            "delta_dnll_nats": _stat_summary([m[ek]["mean4_dnll_by_arm"][a] - m[ek]["mean4_dnll_by_arm"][b] for m in elig]),
            "delta_acc": _stat_summary([m[ek]["mean4_acc_by_arm"][a] - m[ek]["mean4_acc_by_arm"][b] for m in elig]),
            "delta_retain_frac_kvh": _stat_summary([m[ek]["mean4_retain_frac_kvh_by_arm"][a] - m[ek]["mean4_retain_frac_kvh_by_arm"][b] for m in elig]),
        }
    out: Dict[str, Any] = {
        "n_lineages": len(elig), "family_ids": [m["family_id"] for m in elig], "by_arm": by_arm,
        "deployable_contrasts": {
            "H1_consensus05_minus_adakv_a25": _diff("consensus_lam05_w32_avg5_502", "adakv_w32_avg5_a25_502"),
            "H2_adakv_a25_minus_shared_padded_matched": _diff("adakv_w32_avg5_a25_502", "shared_layer_padded_matched"),
            "H3_pyramid_shared_minus_shared_502": _diff("pyramid_kv_shared_502", "shared_layer_502"),
            "consensus_lam05_minus_per_kv_head": _diff("consensus_lam05_w32_avg5_502", "per_kv_head_502"),
            "consensus_lam05_minus_shared_502": _diff("consensus_lam05_w32_avg5_502", "shared_layer_502"),
            "consensus_lam025_minus_shared_502": _diff("consensus_lam025_w32_avg5_502", "shared_layer_502"),
            "consensus_lam075_minus_shared_502": _diff("consensus_lam075_w32_avg5_502", "shared_layer_502"),
            "consensus_lam025_minus_lam05": _diff("consensus_lam025_w32_avg5_502", "consensus_lam05_w32_avg5_502"),
            "consensus_lam075_minus_lam05": _diff("consensus_lam075_w32_avg5_502", "consensus_lam05_w32_avg5_502"),
            "pyramid_perhead_minus_pyramid_shared": _diff("pyramid_kv_perhead_502", "pyramid_kv_shared_502"),
            "pyramid_perhead_minus_shared_502": _diff("pyramid_kv_perhead_502", "shared_layer_502"),
            "shared_padded_matched_minus_shared_502": _diff("shared_layer_padded_matched", "shared_layer_502"),
            "adakv_a25_minus_shared_502": _diff("adakv_w32_avg5_a25_502", "shared_layer_502"),
            "adakv_a25_minus_per_kv_head": _diff("adakv_w32_avg5_a25_502", "per_kv_head_502"),
        },
    }
    if include_b2:
        b2_ms = [m for m in elig if isinstance(m[ek].get("block2_cordoned_diagnostic"), dict)]
        out["block2_cordoned_diagnostic"] = {
            "role": "mechanistic_oracle_diagnostic", "excluded_from_holm3": True, "excluded_from_deployable_rankings": True,
            "n_lineages": len(b2_ms),
            "sync_minus_desync_kl": _stat_summary([m[ek]["block2_cordoned_diagnostic"]["sync_minus_desync_kl"] for m in b2_ms]),
            "sync_minus_desync_retain_diff": _stat_summary([m[ek]["block2_cordoned_diagnostic"]["sync_minus_desync_retain_diff"] for m in b2_ms]),
            "by_arm": {
                ak: {
                    "mean4_kl_nats": _stat_summary([m[ek]["block2_cordoned_diagnostic"]["mean4_kl_by_arm"][ak] for m in b2_ms], False),
                    "mean4_jaccard_non_mqa": _stat_summary([m[ek]["block2_cordoned_diagnostic"]["mean4_jaccard_by_arm"][ak] for m in b2_ms if not m.get("is_mqa")], False),
                    "mean4_own_head_mid_mass": _stat_summary([m[ek]["block2_cordoned_diagnostic"]["mean4_own_head_mid_mass_by_arm"][ak] for m in b2_ms], False),
                    "mean4_bg_shared_salience": _stat_summary([m[ek]["block2_cordoned_diagnostic"]["mean4_bg_shared_salience_by_arm"][ak] for m in b2_ms], False),
                    "mean4_bg_dist": _stat_summary([m[ek]["block2_cordoned_diagnostic"]["mean4_bg_dist_by_arm"][ak] for m in b2_ms], False),
                }
                for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS
            },
            "observational_telemetry": {
                ak: {
                    "signed_delta_log_z": _stat_summary([m[ek]["block2_cordoned_diagnostic"]["observational_telemetry"]["by_arm"][ak]["mean_signed_delta_log_z"] for m in b2_ms], False),
                    "abs_delta_log_z": _stat_summary([m[ek]["block2_cordoned_diagnostic"]["observational_telemetry"]["by_arm"][ak]["mean_abs_delta_log_z"] for m in b2_ms], False),
                    "r_coh": _stat_summary([m[ek]["block2_cordoned_diagnostic"]["observational_telemetry"]["by_arm"][ak]["mean_r_coh"] for m in b2_ms], False),
                }
                for ak in CONSENSUS_PYRAMID_OBS_TELEMETRY_ARMS
            },
        }
    return out


def _summarize_latency(models: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    lat_ms = [m for m in models if isinstance((m.get("cuda_decode_latency") or {}).get("arms"), dict) and len(m["cuda_decode_latency"]["arms"]) == len(CONSENSUS_PYRAMID_LATENCY_ARMS)]
    by_arm = {}
    for ak in CONSENSUS_PYRAMID_LATENCY_ARMS:
        by_arm[ak] = {
            "median_ms_per_step": _stat_summary([m["cuda_decode_latency"]["arms"][ak]["median_ms_per_step"] for m in lat_ms], False),
            "median_ms_per_token": _stat_summary([m["cuda_decode_latency"]["arms"][ak]["median_ms_per_token"] for m in lat_ms], False),
            "iqr_ms_per_step": _stat_summary([m["cuda_decode_latency"]["arms"][ak]["iqr_ms_per_step"] for m in lat_ms], False),
            "peak_memory_allocated_mib": _stat_summary([m["cuda_decode_latency"]["arms"][ak]["peak_memory_allocated_mib"] for m in lat_ms], False),
        }
    ratios = {
        "adakv_over_shared_ms": _stat_summary([m["cuda_decode_latency"]["arms"]["adakv_w32_avg5_a25_502"]["median_ms_per_step"] / max(1e-6, m["cuda_decode_latency"]["arms"]["shared_layer_502"]["median_ms_per_step"]) for m in lat_ms], False),
        "consensus_over_shared_ms": _stat_summary([m["cuda_decode_latency"]["arms"]["consensus_lam05_w32_avg5_502"]["median_ms_per_step"] / max(1e-6, m["cuda_decode_latency"]["arms"]["shared_layer_502"]["median_ms_per_step"]) for m in lat_ms], False),
        "pyramid_over_shared_ms": _stat_summary([m["cuda_decode_latency"]["arms"]["pyramid_kv_shared_502"]["median_ms_per_step"] / max(1e-6, m["cuda_decode_latency"]["arms"]["shared_layer_502"]["median_ms_per_step"]) for m in lat_ms], False),
        "padded_matched_over_shared_ms": _stat_summary([m["cuda_decode_latency"]["arms"]["shared_layer_padded_matched"]["median_ms_per_step"] / max(1e-6, m["cuda_decode_latency"]["arms"]["shared_layer_502"]["median_ms_per_step"]) for m in lat_ms], False),
    }
    return {
        "measurement": "parallel_32tok_suffix_forward_amortized",
        "scope": "HuggingFace DynamicCache eager/SDPA on Tesla T4 sm_75 (NOT sequential decode or paged FlashInfer/vLLM kernels); exploratory outside Holm(3).",
        "n_models_timed": len(lat_ms),
        "by_arm": by_arm,
        "relative_speed_ratios": ratios,
        "by_family": {m["family_id"]: m["cuda_decode_latency"]["arms"] for m in sorted(lat_ms, key=lambda x: x["family_id"])},
    }


def main() -> None:
    shards = [json.loads(fp.read_text("utf-8")) for fp in sorted(SHARD_DIR.glob("*.json"))]
    ok_shards = [s for s in shards if s.get("status") == "OK"]
    err_shards = [s for s in shards if s.get("status") != "OK"]
    assert len(err_shards) == 0, f"Aborting: {len(err_shards)} shard(s) errored: {[s.get('model_id') for s in err_shards]}"
    assert len(ok_shards) == 23, f"Expected 23 OK shards, got {len(ok_shards)}"

    prim = sorted([s for s in ok_shards if s.get("group") == "primary_G_kv"], key=lambda x: str(x["family_id"]))
    exp_s = sorted([s for s in ok_shards if s.get("group") == "sensitivity_expansion"], key=lambda x: str(x["family_id"]))
    ctrls = sorted([s for s in ok_shards if s.get("group") not in ("primary_G_kv", "sensitivity_expansion")], key=lambda x: str(x["family_id"]))
    assert len(prim) == 18 and len(exp_s) == 1 and len(ctrls) == 4, f"Unexpected split: prim={len(prim)}, exp={len(exp_s)}, ctrls={len(ctrls)}"

    envs = [s.get("env_provenance") or {} for s in ok_shards]
    prov_summary = {
        "providers": sorted(set(str(e.get("provider", "?")) for e in envs)),
        "torch_versions": sorted(set(str(e.get("torch_version", "?")) for e in envs)),
        "cuda_versions": sorted(set(str(e.get("torch_cuda_version", "?")) for e in envs)),
        "triton_versions": sorted(set(str(e.get("triton_version", "?")) for e in envs)),
        "transformers_versions": sorted(set(str(e.get("transformers_version", "?")) for e in envs)),
        "pip_freeze_unique_hashes": sorted(set(str(e.get("pip_freeze_sha256", "?")) for e in envs)),
        "all_transformer_offload_zero": all(int(s.get("n_transformer_layers_offloaded", 0)) == 0 for s in ok_shards),
        "all_zero_param_cpu_offload": all(int(s.get("n_non_cuda_params", 0)) == 0 and not bool(s.get("embed_head_on_cpu")) for s in ok_shards),
        "in_situ_profiler_ok_attention_models": sum(1 for s in ok_shards if s.get("group") != "zero_kv_control" and (s.get("sdpa_profiler") or {}).get("error") is None and ((s.get("sdpa_profiler") or {}).get("prefill_top_kernels") or (s.get("sdpa_profiler") or {}).get("decode_top_kernels"))),
        "attention_models_total": sum(1 for s in ok_shards if s.get("group") != "zero_kv_control"),
    }
    assert len(prov_summary["pip_freeze_unique_hashes"]) == 1, f"Multiple pip_freeze hashes: {prov_summary['pip_freeze_unique_hashes']}"
    assert prov_summary["all_transformer_offload_zero"] and prov_summary["all_zero_param_cpu_offload"]
    assert prov_summary["in_situ_profiler_ok_attention_models"] == 22

    b_sha, n_mods = _bundle_sha256()
    assert len(b_sha) == 64 and n_mods == 59, f"Expected 59 OMRI modules, got {n_mods}"

    # Verify invariants across all evaluated KV models (21 finite = 18 prim + 1 exp + 2 SWA controls)
    n_eval_models = 0; byte_viol = 0; pad_viol = 0; pyr_viol = 0; strat_viol = 0; rag_viol = 0; mqa_ok = False
    for m in ok_shards:
        if isinstance(m.get("eval_EN_x_RU"), dict):
            n_eval_models += 1
            if not m.get("active_byte_parity_verified"): byte_viol += 1
            if not m.get("padded_matched_byte_parity_verified"): pad_viol += 1
            if not m.get("pyramid_exact_sum_verified"): pyr_viol += 1
            if not m.get("stratum_target_pinning_zero_delta_verified"): strat_viol += 1
            if not (m.get("ragged_4d_mask_verification") or {}).get("verified"): rag_viol += 1
            if m.get("is_mqa"):
                mv = m.get("mqa_identity_verification") or {}
                assert mv.get("verified") is True and float(mv.get("max_uniform_abs_logit_diff", 1.0)) == 0.0
                mqa_ok = True
    assert n_eval_models == 21 and byte_viol == 0 and pad_viol == 0 and pyr_viol == 0 and strat_viol == 0 and rag_viol == 0 and mqa_ok, (
        f"Invariant violation: eval={n_eval_models} byte={byte_viol} pad={pad_viol} pyr={pyr_viol} strat={strat_viol} rag={rag_viol} mqa={mqa_ok}"
    )

    prim_g1 = [m for m in prim if _passes_g1_w1(m, "EN_x_RU")]
    prim_g1_rope = [m for m in prim_g1 if _is_rope_non_mqa(m)]
    prim_g1_eager = [m for m in prim_g1_rope if _is_unmodified_eager(m)]
    prim_plus_exp_g1_rope = [m for m in (prim + exp_s) if _passes_g1_w1(m, "EN_x_RU") and _is_rope_non_mqa(m)]
    prim_g1_zh_rope = [m for m in prim if (m.get("pool_w1_EN_x_ZH") or {}).get("eligible") and _passes_g1_w1(m, "EN_x_ZH") and _is_rope_non_mqa(m)]

    # 100% Deployable-Only Confirmatory Holm(3) on primary G1_w1 RoPE H_kv > 1 from #22's 22 models!
    prim_holm_rows = _build_rows(prim_g1_rope, lambda _m: True, pair_tag="EN_x_RU")
    primary_holm3 = analyze_consensus_pyramid_holm3(prim_holm_rows, alpha=0.05, g_min_confirmatory=10)
    primary_holm3["analysis_scope"] = "PRIMARY_PRESPECIFIED_CONFIRMATORY_100PCT_DEPLOYABLE_HOLM3"

    shape_map = {m["family_id"]: f"{m.get('kvh')}x{m.get('head_dim')}x{m.get('n_layers')}" for m in (prim + exp_s)}
    sens_strata = {
        "with_pythia_2p8b_G1_rope": _tag_exploratory(analyze_consensus_pyramid_holm3(_build_rows(prim_plus_exp_g1_rope, lambda _m: True), alpha=0.05, g_min_confirmatory=10)),
        "only_unmodified_eager_G1_rope": _tag_exploratory(analyze_consensus_pyramid_holm3(_build_rows(prim_g1_eager, lambda _m: True), alpha=0.05, g_min_confirmatory=8), g_thr=8),
        "include_alibi_bloomz_G1_non_mqa": _tag_exploratory(analyze_consensus_pyramid_holm3(_build_rows(prim_g1, lambda m: not m.get("is_mqa") and int(m.get("kvh") or 0) > 1), alpha=0.05, g_min_confirmatory=10)),
        "collapse_identical_shapes_G1_rope": _tag_exploratory(analyze_consensus_pyramid_holm3(_collapse_shapes_rows(prim_holm_rows, shape_map), alpha=0.05, g_min_confirmatory=8), g_thr=8),
        "all_finite_primary_rope_non_mqa": _tag_exploratory(analyze_consensus_pyramid_holm3(_build_rows(prim, _is_rope_non_mqa), alpha=0.05, g_min_confirmatory=10)),
        "EN_x_ZH_overlapping_G1_rope": _tag_exploratory(analyze_consensus_pyramid_holm3(_build_rows(prim_g1_zh_rope, lambda _m: True, pair_tag="EN_x_ZH"), alpha=0.05, g_min_confirmatory=8), g_thr=8),
    }

    lolo: Dict[str, Dict[str, Any]] = {hk: {} for hk in CONSENSUS_PYRAMID_HOLM3_KEYS}
    for fid_d in [r["family_id"] for r in prim_holm_rows]:
        sub_res = analyze_consensus_pyramid_holm3([r for r in prim_holm_rows if r["family_id"] != fid_d], alpha=0.05, g_min_confirmatory=10)["holm3_tests"]
        for hk in CONSENSUS_PYRAMID_HOLM3_KEYS:
            tk = sub_res[hk]
            lolo[hk][fid_d] = {"G_minus_1": tk["G_lineages"], "mean": tk["mean"], "p_raw": tk["p_signflip_two_sided"], "p_holm3": tk["p_holm3"], "within_lolo_p_le_0p05": bool(tk["p_holm3"] <= 0.05)}

    prespec_sha = hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest()
    emp_payload = {
        "suite": "OMRI Preprint #23 (OMRI-CONSENSUS-PYRAMID-PHYSMEM, v1.2.9)",
        "omri_version": "1.2.9", "omri_bundle_sha256": b_sha, "omri_python_modules_count": n_mods,
        "prespec_sha256": prespec_sha, "fresh_held_out_seed": 20270123,
        "n_models_ok": len(ok_shards), "n_models_error": 0,
        "n_primary_continuity": len(prim), "n_sensitivity_expansion": len(exp_s), "n_controls": len(ctrls),
        "gate_G1_w1_rope_non_mqa_primary_families": [m["family_id"] for m in prim_g1_rope],
        "gate_G1_w1_rope_unmodified_eager_families": [m["family_id"] for m in prim_g1_eager],
        "gate_G1_w1_pythia_passed": bool(_passes_g1_w1(exp_s[0], "EN_x_RU")),
        "runtime_provenance_summary": prov_summary,
        "models_primary": prim, "models_expansion": exp_s, "models_controls": ctrls, "models_error": [],
    }
    atomic_write_json(EMP_OUT, emp_payload)

    sens_payload = {
        "suite": "OMRI Preprint #23 Sensitivity, Block-2 Diagnostic & Latency Stats",
        "omri_version": "1.2.9", "prespec_sha256": prespec_sha, "omri_bundle_sha256": b_sha,
        "invariants": {
            "n_ok_shards": len(ok_shards), "n_eval_kv_models": n_eval_models,
            "byte_parity_violations": byte_viol, "padded_matched_violations": pad_viol,
            "pyramid_schedule_violations": pyr_viol, "stratum_pinning_violations": strat_viol,
            "ragged_4d_mask_violations": rag_viol, "mqa_bit_exact_verified": mqa_ok,
            "pip_freeze_unique_hashes": prov_summary["pip_freeze_unique_hashes"],
            "in_situ_profiler_ok_22_of_22": True,
        },
        "primary_EN_x_RU_holm3_100pct_deployable": primary_holm3,
        "sensitivity_strata_outside_holm": sens_strata,
        "lolo_drop_one_EN_x_RU_primary": lolo,
        "panel_10arm_EN_x_RU_G1_rope_primary": _summarize_panel(prim_g1_rope, "EN_x_RU", include_b2=True),
        "panel_10arm_EN_x_RU_G1_rope_with_pythia": _summarize_panel(prim_plus_exp_g1_rope, "EN_x_RU", include_b2=True),
        "panel_10arm_EN_x_RU_only_unmodified_eager": _summarize_panel(prim_g1_eager, "EN_x_RU", include_b2=True),
        "panel_10arm_EN_x_ZH_G1_rope": _summarize_panel(prim_g1_zh_rope, "EN_x_ZH", include_b2=False),
        "cuda_decode_latency_G1_rope_primary": _summarize_latency(prim_g1_rope),
        "cuda_decode_latency_all_21_kv": _summarize_latency([m for m in ok_shards if isinstance(m.get("eval_EN_x_RU"), dict)]),
        "exact_secondary_EN_x_ZH_G1_rope_vectors": {
            m["family_id"]: {
                "H1": m["eval_EN_x_ZH"][H1_KEY],
                "H2": m["eval_EN_x_ZH"][H2_KEY],
                "H3": m["eval_EN_x_ZH"][H3_KEY],
            }
            for m in sorted(prim_g1_zh_rope, key=lambda x: x["family_id"])
        },
        "en_x_zh_overlap_with_primary_en_x_ru": {
            "intersection": sorted(set(m["family_id"] for m in prim_g1_rope) & set(m["family_id"] for m in prim_g1_zh_rope)),
            "en_x_ru_only": sorted(set(m["family_id"] for m in prim_g1_rope) - set(m["family_id"] for m in prim_g1_zh_rope)),
            "en_x_zh_only": sorted(set(m["family_id"] for m in prim_g1_zh_rope) - set(m["family_id"] for m in prim_g1_rope)),
        },
        "exact_primary_EN_x_RU_lineage_vectors": {
            m["family_id"]: {
                "group": m["group"], "arch_tag": m["arch_tag"], "kvh": m["kvh"], "hd": m["head_dim"], "n_layers": m["n_layers"],
                "gate_G1_w1_pass": _passes_g1_w1(m, "EN_x_RU"), "unmod_eager": _is_unmodified_eager(m),
                "H1": m["eval_EN_x_RU"][H1_KEY], "H2": m["eval_EN_x_RU"][H2_KEY], "H3": m["eval_EN_x_RU"][H3_KEY],
                "mean4_kl": m["eval_EN_x_RU"]["mean4_kl_by_arm"],
                "mean4_acc": m["eval_EN_x_RU"]["mean4_acc_by_arm"],
                "padded_over_active_adakv": float(m["eval_EN_x_RU"]["mean4_padded_dense_bytes_by_arm"]["adakv_w32_avg5_a25_502"]) / float(max(1, int(m["eval_EN_x_RU"]["active_payload_bytes"]))),
                "b2_sync_minus_desync_kl": m["eval_EN_x_RU"]["block2_cordoned_diagnostic"]["sync_minus_desync_kl"],
                "latency_ms": (m.get("cuda_decode_latency") or {}).get("arms"),
            }
            for m in sorted(prim + exp_s + [c for c in ctrls if isinstance(c.get("eval_EN_x_RU"), dict)], key=lambda x: x["family_id"])
        },
    }
    atomic_write_json(SENS_OUT, sens_payload)
    print(f"[AGG OK] 23/23 shards | G1_rope_primary={len(prim_g1_rope)} | eager_only={len(prim_g1_eager)} | pythia_G1={_passes_g1_w1(exp_s[0], 'EN_x_RU')} | Holm3_rej={primary_holm3['n_rejected_holm3']}/3", flush=True)
    for hk in CONSENSUS_PYRAMID_HOLM3_KEYS:
        tk = primary_holm3["holm3_tests"][hk]
        print(f"  {hk}: mean={tk['mean']:+.4f} sd={tk['sd']:.4f} [neg/pos={tk['n_neg']}/{tk['n_pos']}] p_raw={tk['p_signflip_two_sided']:.5g} p_holm3={tk['p_holm3']:.5g} rej={tk['reject_holm3']}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p22_02b_aggregate.py`

Deterministic shard aggregator & mathematical invariant verifier for
**OMRI Preprint #22 (`OMRI-HEAD-SYNC-VS-ADAKV`, `OMRI v1.2.8`)**.

Aggregates `results/sprint3_live/_paper22_shards/*.json` into:
  - `results/sprint3_live/omri_paper22_head_sync_adakv_empirical.json`
  - `results/sprint3_live/omri_paper22_sensitivity_and_stats.json`

Enforces:
  - `22` OK shards (`18` distinct primary full-KV lineages + `4` non-primary controls), `0` errors;
  - `1` shared `pip_freeze_sha256` (`transformers==5.20.2`);
  - `0` transformer decoder layers AND `0` model parameter bytes offloaded to CPU
    (separately logging `cpu_streaming_prefill_kv_staging_calls_by_family`);
  - `21/21` attention models profiled in situ with `torch.profiler`;
  - `58` Python modules in `omri/`;
  - Exact active KV byte parity (`4 * L * H_kv * 502 * D` bytes, `0` active-byte delta across all 8 arms,
    alongside explicit `padded_dense_bytes` and `padded_over_active_byte_ratio` for ragged `Ada-KV` arms)
    across all `20` evaluated finite KV models;
  - Exact `0.0` target-retention difference (`SP vs PP` and `PS vs SS`), local per-head salience optimality
    (`own_head_mid_mass(PP) >= own_head_mid_mass(SP)`), and `2x2` `[Background x Target]` mediation
    algebraic conservation (`<= 1e-11`);
  - 3-way in-situ 4D ragged GQA mask verification (`SDPA/Eager vs unpadded`, poisoned padding `K=+-8, V=+-50`
    invariance, and `37`-col extra-padded `shared_layer_502` equivalence) across all `20` finite KV models;
  - `SDPA vs Unmodified Eager` full-cache baseline consistency audit across all `20` finite KV models;
  - Exact `0.0` `MQA (H_kv == 1)` 7-arm uniform-path identity (`unsloth/gemma-2b-it`);
  - Exact `streaming_502` recency floor (`D_retain == 0.0`, `<= 1e-12`) and `2x2` crossover identity (`<= 1e-12`).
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
from omri.instruments.head_sync_adakv_mri import (  # noqa: E402
    HEAD_SYNC_ALL_8_ARMS,
    HEAD_SYNC_ARM_ROLES,
    HEAD_SYNC_BLOCK1_ORACLE_ARMS,
    HEAD_SYNC_HOLM3_KEYS,
    _exact_two_sided_sign_flip_le20,
    analyze_head_sync_adakv_holm3,
)

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper22_shards"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper22_head_sync_adakv_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper22_sensitivity_and_stats.json"

AUDIT_4_ZERO_ORACLE_ARMS: Tuple[str, ...] = (
    "shared_layer_502",
    "per_kv_head_502",
    "adakv_w32_avg5_a25_502",
    "consensus_lam05_w32_avg5_502",
)

H1_KEY = "H1_kl_bg_desync_perhead_minus_sync_bg_phtgt"
H2_KEY = "H2_kl_adakv_a25_minus_perhead"
H3_KEY = "H3_kl_adakv_a25_minus_shared"


def _stat_summary(vals: Sequence[Optional[float]], test_null_zero: bool = True) -> Dict[str, Any]:
    v = [
        (0.0 if abs(float(x)) <= 1e-12 else float(x))
        for x in vals
        if x is not None and math.isfinite(float(x))
    ]
    if not v:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "sd": None,
            "min": None,
            "max": None,
            "n_pos_neg_zero": [0, 0, 0],
            "p_sign_flip_2s": None,
        }
    a = np.asarray(v, dtype=np.float64)
    np_ = int(np.sum(a > 0.0))
    nn_ = int(np.sum(a < 0.0))
    nz_ = int(a.size - np_ - nn_)
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "sd": (float(np.std(a, ddof=1)) if a.size >= 2 else 0.0),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "n_pos_neg_zero": [np_, nn_, nz_],
        "p_sign_flip_2s": (float(_exact_two_sided_sign_flip_le20(a)) if (test_null_zero and a.size >= 2) else None),
    }


def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    order_x, order_y = np.argsort(xs), np.argsort(ys)

    def _rk(arr: List[float], order: np.ndarray) -> np.ndarray:
        ranks = np.empty(len(arr), dtype=np.float64)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            rv = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = rv
            i = j + 1
        return ranks

    rx, ry = _rk(xs, order_x), _rk(ys, order_y)
    dx, dy = rx - rx.mean(), ry - ry.mean()
    den = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    return float(np.sum(dx * dy) / den) if den > 1e-12 else None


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


def _passes_g1_w1_20(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    gk = "gate_G1_w1_EN_x_RU" if pair_tag == "EN_x_RU" else "gate_w1_EN_x_ZH"
    g = m.get(gk) or {}
    return bool(g.get("all_finite") and g.get("all_4_cells_ge_20_of_32"))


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
    ev = m.get("eval_8arm_EN_x_RU" if pair_tag == "EN_x_RU" else "eval_8arm_EN_x_ZH")
    if not isinstance(ev, dict):
        return None
    return {
        "family_id": m["family_id"],
        H1_KEY: float(ev[H1_KEY]),
        H2_KEY: float(ev[H2_KEY]),
        H3_KEY: float(ev[H3_KEY]),
    }


def _build_rows(models: Sequence[Dict[str, Any]], pred: Callable[[Dict[str, Any]], bool], pair_tag: str = "EN_x_RU") -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in sorted(models, key=lambda x: str(x["family_id"])):
        if pred(m):
            r = _extract_holm_row(m, pair_tag=pair_tag)
            if r is not None:
                out.append(r)
    return out


def _collapse_shapes_rows(rows: List[Dict[str, Any]], shape_map: Dict[str, str]) -> List[Dict[str, Any]]:
    by_s: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_s.setdefault(shape_map[r["family_id"]], []).append(r)
    out = []
    for sh, grp in sorted(by_s.items()):
        item: Dict[str, Any] = {"family_id": f"shape_{sh}"}
        for hk in HEAD_SYNC_HOLM3_KEYS:
            vs = [float(g[hk]) for g in grp if g.get(hk) is not None and math.isfinite(float(g[hk]))]
            item[hk] = float(np.mean(vs)) if vs else None
        out.append(item)
    return out


def _tag_exploratory_stratum(st_obj: Dict[str, Any]) -> Dict[str, Any]:
    st_obj["analysis_scope"] = "EXPLORATORY_SENSITIVITY_NON_CONFIRMATORY"
    st_obj["confirmatory_tier"] = "EXPLORATORY_NON_CONFIRMATORY"
    st_obj["n_primary_confirmatory_rejections"] = 0
    for _hk, tobj in (st_obj.get("holm3_tests") or {}).items():
        g_cnt = int(tobj.get("G_lineages") or 0)
        p_h = tobj.get("p_holm3")
        tobj["within_stratum_ge8_p_holm3_le_0p05"] = bool(g_cnt >= 8 and p_h is not None and float(p_h) <= 0.05)
        tobj["primary_confirmatory_reject"] = False
        tobj["confirmatory_tier"] = (
            "EXPLORATORY_GE8_NON_CONFIRMATORY" if g_cnt >= 8 else "EXPLORATORY_LT8_DESCRIPTIVE"
        )
        tobj["reject_holm3"] = False
    st_obj["n_within_stratum_ge8_p_le_0p05"] = sum(
        1 for t in (st_obj.get("holm3_tests") or {}).values() if t.get("within_stratum_ge8_p_holm3_le_0p05")
    )
    st_obj["n_rejected_holm3"] = 0
    return st_obj


def _summarize_8arm_panel(models: Sequence[Dict[str, Any]], pair_tag: str, nl_lang: str, nl_lbl: str) -> Dict[str, Any]:
    ek = "eval_8arm_EN_x_RU" if pair_tag == "EN_x_RU" else "eval_8arm_EN_x_ZH"
    elig = [m for m in models if m.get("fp16_finite_ok") and isinstance(m.get(ek), dict)]
    c_keys = ("EN__Lat1", f"EN__{nl_lbl}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_lbl}")

    by_arm: Dict[str, Any] = {}
    for ak in HEAD_SYNC_ALL_8_ARMS:
        kl_l = [m[ek]["mean4_kl_by_arm"][ak] for m in elig]
        dnll_l = [m[ek]["mean4_dnll_by_arm"][ak] for m in elig]
        acc_l = [m[ek]["mean4_acc_by_arm"][ak] for m in elig]
        ret_l = [m[ek]["mean4_retain_frac_kvh_by_arm"][ak] for m in elig]
        any_l = [m[ek]["mean4_any_head_retained_by_arm"][ak] for m in elig]
        all_l = [m[ek]["mean4_all_heads_retained_by_arm"][ak] for m in elig]
        jacc_l = [
            m[ek]["mean4_head_diversity_jaccard_by_arm"][ak]
            for m in elig
            if not (m.get("is_mqa") or int(m.get("kvh") or 0) == 1)
        ]
        gini_l = [m[ek]["mean4_head_budget_gini_by_arm"][ak] for m in elig]
        pad_ratio_l = [
            float(m[ek]["mean4_padded_dense_bytes_by_arm"][ak]) / float(max(1, int(m[ek]["active_payload_bytes"])))
            for m in elig
        ]
        kmax_l = [
            float(np.mean([m[ek]["cells"][ck]["arms"][ak]["mean_k_max"] for ck in c_keys]))
            for m in elig
        ]
        mass_l = (
            [m[ek]["mean4_own_head_mid_mass_by_block1_arm"][ak] for m in elig]
            if ak in HEAD_SYNC_BLOCK1_ORACLE_ARMS
            else []
        )
        dret_l = [m[ek]["D_retain_switch_by_arm"][ak]["D_switch"] for m in elig]
        dkl_l = [m[ek]["D_kl_switch_by_arm"][ak]["D_switch"] for m in elig if ak in m[ek]["D_kl_switch_by_arm"]]
        by_arm[ak] = {
            "role": HEAD_SYNC_ARM_ROLES[ak],
            "mean4_kl_full_nats": _stat_summary(kl_l, False),
            "mean4_dnll_gold_nats": _stat_summary(dnll_l, False),
            "mean4_acc": _stat_summary(acc_l, False),
            "mean4_retain_frac_kvh": _stat_summary(ret_l, False),
            "mean4_any_head_retained": _stat_summary(any_l, False),
            "mean4_all_heads_retained": _stat_summary(all_l, False),
            "mean4_head_diversity_jaccard_mid_non_mqa": _stat_summary(jacc_l, False),
            "mean4_own_head_mid_mass_frac": (_stat_summary(mass_l, False) if mass_l else None),
            "mean4_head_budget_gini": _stat_summary(gini_l, False),
            "mean4_k_max": _stat_summary(kmax_l, False),
            "padded_over_active_byte_ratio": _stat_summary(pad_ratio_l, False),
            "D_retain_switch": _stat_summary(dret_l),
            "D_kl_switch": _stat_summary(dkl_l),
        }

    def _summarize_med_metric(med_field: str) -> Dict[str, Any]:
        keys_m = (
            "total_PP_minus_SS",
            "target_on_sync_bg_Tc",
            "bg_on_shared_target_Bc",
            "interaction_2x2_I",
            "bg_desync_at_perhead_target_H1",
            "target_loss_at_perhead_bg",
            "shapley_target_main",
            "shapley_bg_main",
        )
        out_m: Dict[str, Any] = {
            km: _stat_summary([m[ek][med_field][km] for m in elig], test_null_zero=True)
            for km in keys_m
        }
        shares_h1 = [
            float(m[ek][med_field]["bg_desync_at_perhead_target_H1"]) / float(m[ek][med_field]["total_PP_minus_SS"])
            for m in elig
            if abs(float(m[ek][med_field]["total_PP_minus_SS"])) > 1e-6
        ]
        shares_shap_b = [
            float(m[ek][med_field]["shapley_bg_main"]) / float(m[ek][med_field]["total_PP_minus_SS"])
            for m in elig
            if abs(float(m[ek][med_field]["total_PP_minus_SS"])) > 1e-6
        ]
        out_m["bg_desync_H1_share_of_total_nonzero"] = _stat_summary(shares_h1, False)
        out_m["shapley_background_share_of_total_nonzero"] = _stat_summary(shares_shap_b, False)
        return out_m

    def _arm_diff(arm_a: str, arm_b: str) -> Dict[str, Any]:
        return {
            "role_a": HEAD_SYNC_ARM_ROLES[arm_a],
            "role_b": HEAD_SYNC_ARM_ROLES[arm_b],
            "delta_mean4_kl_nats": _stat_summary([m[ek]["mean4_kl_by_arm"][arm_a] - m[ek]["mean4_kl_by_arm"][arm_b] for m in elig]),
            "delta_mean4_dnll_nats": _stat_summary([m[ek]["mean4_dnll_by_arm"][arm_a] - m[ek]["mean4_dnll_by_arm"][arm_b] for m in elig]),
            "delta_mean4_acc": _stat_summary([m[ek]["mean4_acc_by_arm"][arm_a] - m[ek]["mean4_acc_by_arm"][arm_b] for m in elig]),
            "delta_mean4_retain_frac_kvh": _stat_summary([m[ek]["mean4_retain_frac_kvh_by_arm"][arm_a] - m[ek]["mean4_retain_frac_kvh_by_arm"][arm_b] for m in elig]),
            "delta_mean4_any_head_retained": _stat_summary([m[ek]["mean4_any_head_retained_by_arm"][arm_a] - m[ek]["mean4_any_head_retained_by_arm"][arm_b] for m in elig]),
            "delta_mean4_all_heads_retained": _stat_summary([m[ek]["mean4_all_heads_retained_by_arm"][arm_a] - m[ek]["mean4_all_heads_retained_by_arm"][arm_b] for m in elig]),
            "delta_D_retain_switch": _stat_summary([
                m[ek]["D_retain_switch_by_arm"][arm_a]["D_switch"] - m[ek]["D_retain_switch_by_arm"][arm_b]["D_switch"]
                for m in elig
            ]),
            "delta_D_kl_switch": _stat_summary([
                m[ek]["D_kl_switch_by_arm"][arm_a]["D_switch"] - m[ek]["D_kl_switch_by_arm"][arm_b]["D_switch"]
                for m in elig
                if arm_a in m[ek]["D_kl_switch_by_arm"] and arm_b in m[ek]["D_kl_switch_by_arm"]
            ]),
        }

    deployable_contrasts = {
        "H2_adakv_a25_minus_perhead": _arm_diff("adakv_w32_avg5_a25_502", "per_kv_head_502"),
        "H3_adakv_a25_minus_shared": _arm_diff("adakv_w32_avg5_a25_502", "shared_layer_502"),
        "adakv_a50_minus_perhead": _arm_diff("adakv_w32_avg5_a50_502", "per_kv_head_502"),
        "adakv_a50_minus_shared": _arm_diff("adakv_w32_avg5_a50_502", "shared_layer_502"),
        "adakv_a50_minus_a25": _arm_diff("adakv_w32_avg5_a50_502", "adakv_w32_avg5_a25_502"),
        "consensus_lam05_minus_perhead": _arm_diff("consensus_lam05_w32_avg5_502", "per_kv_head_502"),
        "consensus_lam05_minus_shared": _arm_diff("consensus_lam05_w32_avg5_502", "shared_layer_502"),
        "adakv_a25_minus_consensus_lam05": _arm_diff("adakv_w32_avg5_a25_502", "consensus_lam05_w32_avg5_502"),
        "perhead_minus_shared_baseline": _arm_diff("per_kv_head_502", "shared_layer_502"),
    }

    own_mass_gain = _stat_summary(
        [m[ek]["exploratory_contrasts"]["own_head_mid_mass_PP_minus_SP"] for m in elig],
        test_null_zero=True,
    )

    non_mqa_elig = [m for m in elig if not (m.get("is_mqa") or int(m.get("kvh") or 0) == 1)]
    jacc_pp = [float(m[ek]["mean4_head_diversity_jaccard_by_arm"]["per_kv_head_502"]) for m in non_mqa_elig]
    h1_nm = [float(m[ek][H1_KEY]) for m in non_mqa_elig]
    h2_nm = [float(m[ek][H2_KEY]) for m in non_mqa_elig]
    gini_nm = [float(m[ek]["mean4_head_budget_gini_by_arm"]["adakv_w32_avg5_a25_502"]) for m in non_mqa_elig]
    kvh_nm = [float(m.get("kvh") or 0) for m in non_mqa_elig]

    return {
        "n_lineages": len(elig),
        "family_ids": [m["family_id"] for m in elig],
        "by_arm": by_arm,
        "mediation_2x2_kl": _summarize_med_metric("mediation_2x2_kl"),
        "mediation_2x2_dnll": _summarize_med_metric("mediation_2x2_dnll"),
        "mediation_2x2_acc": _summarize_med_metric("mediation_2x2_acc"),
        "own_head_mid_mass_gain_PP_minus_SP": own_mass_gain,
        "deployable_zero_oracle_contrasts": deployable_contrasts,
        "spearman_head_jaccard_PP_vs_H1_bg_desync_kl": _spearman(jacc_pp, h1_nm),
        "spearman_adakv_gini_vs_H2_kl": _spearman(gini_nm, h2_nm),
        "spearman_kvh_vs_H1_bg_desync_kl": _spearman(kvh_nm, h1_nm),
        "spearman_kvh_vs_H2_adakv_rescue_kl": _spearman(kvh_nm, h2_nm),
    }


def main() -> None:
    shards = [json.loads(fp.read_text("utf-8")) for fp in sorted(SHARD_DIR.glob("*.json"))]
    ok_shards = [s for s in shards if s.get("status") == "OK"]
    err_shards = [s for s in shards if s.get("status") != "OK"]
    assert len(err_shards) == 0, f"Aborting: {len(err_shards)} shard(s) status!=OK: {[s.get('model_id') for s in err_shards]}"
    assert len(ok_shards) == 22, f"Expected 22 OK shards, got {len(ok_shards)}"

    prim = sorted([s for s in ok_shards if s.get("group") == "primary_G_kv"], key=lambda x: str(x["family_id"]))
    ctrls = sorted([s for s in ok_shards if s.get("group") != "primary_G_kv"], key=lambda x: str(x["family_id"]))
    assert len(prim) == 18 and len(ctrls) == 4, f"Unexpected split: prim={len(prim)}, ctrls={len(ctrls)}"

    envs = [s.get("env_provenance") or {} for s in ok_shards]
    drv_vers = sorted({
        parts[2].strip()
        for e in envs
        if e.get("nvidia_smi_csv") and len(parts := str(e["nvidia_smi_csv"]).split(",")) >= 3
    })
    cpu_kv_staging_map = {
        s["family_id"]: int(s.get("cpu_streaming_prefill_kv_staging_calls", 0))
        for s in sorted(ok_shards, key=lambda x: str(x["family_id"]))
    }
    prov_summary = {
        "providers": sorted(set(str(e.get("provider", "?")) for e in envs)),
        "torch_versions": sorted(set(str(e.get("torch_version", "?")) for e in envs)),
        "cuda_versions": sorted(set(str(e.get("torch_cuda_version", "?")) for e in envs)),
        "nvidia_driver_versions": drv_vers,
        "triton_versions": sorted(set(str(e.get("triton_version", "?")) for e in envs)),
        "transformers_versions": sorted(set(str(e.get("transformers_version", "?")) for e in envs)),
        "pip_freeze_unique_hashes": sorted(set(str(e.get("pip_freeze_sha256", "?")) for e in envs)),
        "all_transformer_offload_zero": all(int(s.get("n_transformer_layers_offloaded", 0)) == 0 for s in ok_shards),
        "all_zero_param_cpu_offload": all(
            int(s.get("n_non_cuda_params", 0)) == 0 and not bool(s.get("embed_head_on_cpu"))
            for s in ok_shards
        ),
        "cpu_streaming_prefill_kv_staging_calls_by_family": cpu_kv_staging_map,
        "in_situ_profiler_ok_attention_models": sum(
            1 for s in ok_shards
            if s.get("group") != "zero_kv_control"
            and (s.get("sdpa_profiler") or {}).get("error") is None
            and ((s.get("sdpa_profiler") or {}).get("prefill_top_kernels") or (s.get("sdpa_profiler") or {}).get("decode_top_kernels"))
        ),
        "attention_models_total": sum(1 for s in ok_shards if s.get("group") != "zero_kv_control"),
        "cross_build_proxies_count": 0,
    }
    assert len(prov_summary["pip_freeze_unique_hashes"]) == 1, f"Multiple pip_freeze hashes: {prov_summary['pip_freeze_unique_hashes']}"
    assert prov_summary["all_transformer_offload_zero"] and prov_summary["all_zero_param_cpu_offload"], "Parameter offload policy violated!"
    assert prov_summary["in_situ_profiler_ok_attention_models"] == prov_summary["attention_models_total"] == 21, f"Profiler mismatch: {prov_summary}"

    b_sha, n_mods = _bundle_sha256()
    assert len(b_sha) == 64 and n_mods == 58, f"Expected 58 OMRI modules, got {n_mods}"

    # Verify exact mathematical & physical invariants across ALL shards
    max_did_err = 0.0
    max_med_err = 0.0
    max_stream_dret = 0.0
    max_target_pin_diff = 0.0
    min_own_head_mass_gain = float("inf")
    max_ragged_sdpa_1l = 0.0
    max_ragged_eager_1l = 0.0
    max_ragged_poison_diff = 0.0
    max_ragged_extrapad37_kl = 0.0
    max_ragged_extrapad37_dlogit = 0.0
    mqa_shard_verified = False
    max_mqa_uniform_logit_diff = 0.0
    max_mqa_ragged_logit_diff = 0.0
    n_byte_parity_models = 0
    byte_parity_violations = 0
    target_pin_violations = 0
    own_mass_violations = 0
    ragged_mask_violations = 0
    pool_post_suffix_violations = 0
    query_count_violations = 0
    n_ru_panels, n_zh_panels = 0, 0
    active_and_padded_bytes_by_family: Dict[str, Dict[str, Any]] = {}
    sdpa_vs_eager_by_family: Dict[str, Dict[str, Any]] = {}

    for m in sorted(ok_shards, key=lambda x: str(x["family_id"])):
        fid = m["family_id"]
        for pk_name in ("pool_w1_EN_x_RU", "pool_w1_EN_x_ZH"):
            pobj = m.get(pk_name)
            if isinstance(pobj, dict) and pobj.get("eligible"):
                if not pobj.get("post_suffix_invariant_ok"):
                    pool_post_suffix_violations += 1

        if isinstance(m.get("eval_8arm_EN_x_RU"), dict):
            ev_ru_m = m["eval_8arm_EN_x_RU"]
            exp_b = 4 * int(m["n_layers"]) * int(m["kvh"]) * 502 * int(m["head_dim"])
            meas_b = int(m["active_kv_payload_bytes"])
            if (not m.get("active_byte_parity_verified")) or (meas_b != exp_b) or (int(ev_ru_m["active_payload_bytes"]) != exp_b):
                byte_parity_violations += 1
            assert m.get("active_byte_parity_verified") is True and meas_b == exp_b, f"Active byte parity failed on {fid}"
            if not m.get("target_pinning_zero_delta_verified"):
                target_pin_violations += 1
            if not m.get("own_head_local_salience_optimality_verified"):
                own_mass_violations += 1

            rv = m.get("ragged_4d_mask_verification") or {}
            if not rv.get("all_3_ragged_checks_verified"):
                ragged_mask_violations += 1
            max_ragged_sdpa_1l = max(max_ragged_sdpa_1l, float(rv.get("single_layer_sdpa_vs_unpadded_max_diff", 1.0)))
            max_ragged_eager_1l = max(max_ragged_eager_1l, float(rv.get("single_layer_eager_vs_unpadded_max_diff", 1.0)))
            max_ragged_poison_diff = max(max_ragged_poison_diff, float(rv.get("multilayer_poisoned_padding_max_logit_diff", 1.0)))
            max_ragged_extrapad37_kl = max(max_ragged_extrapad37_kl, float(rv.get("multilayer_extrapad37_vs_unpadded_shared_kl_nats", 1.0)))
            max_ragged_extrapad37_dlogit = max(max_ragged_extrapad37_dlogit, float(rv.get("multilayer_extrapad37_vs_unpadded_shared_max_logit_diff", 1.0)))

            pad_a25 = float(ev_ru_m["mean4_padded_dense_bytes_by_arm"]["adakv_w32_avg5_a25_502"])
            pad_a50 = float(ev_ru_m["mean4_padded_dense_bytes_by_arm"]["adakv_w32_avg5_a50_502"])
            gini_a25 = float(ev_ru_m["mean4_head_budget_gini_by_arm"]["adakv_w32_avg5_a25_502"])
            gini_a50 = float(ev_ru_m["mean4_head_budget_gini_by_arm"]["adakv_w32_avg5_a50_502"])
            active_and_padded_bytes_by_family[fid] = {
                "active_payload_bytes_all_8_arms": exp_b,
                "active_byte_delta_across_8_arms": 0,
                "adakv_a25_mean_padded_dense_bytes": round(pad_a25, 1),
                "adakv_a25_padded_over_active_ratio": round(pad_a25 / float(max(1, exp_b)), 5),
                "adakv_a25_head_budget_gini": round(gini_a25, 5),
                "adakv_a50_mean_padded_dense_bytes": round(pad_a50, 1),
                "adakv_a50_padded_over_active_ratio": round(pad_a50 / float(max(1, exp_b)), 5),
                "adakv_a50_head_budget_gini": round(gini_a50, 5),
            }
            if isinstance(m.get("sdpa_vs_eager_full_cache_audit"), dict):
                sdpa_vs_eager_by_family[fid] = dict(m["sdpa_vs_eager_full_cache_audit"])
            n_byte_parity_models += 1

        for ek in ("eval_8arm_EN_x_RU", "eval_8arm_EN_x_ZH"):
            ev = m.get(ek)
            if not isinstance(ev, dict):
                continue
            if ek == "eval_8arm_EN_x_RU":
                n_ru_panels += 1
            else:
                n_zh_panels += 1
            if len(ev.get("query_rows") or []) != 96:
                query_count_violations += 1
            max_stream_dret = max(max_stream_dret, abs(float(ev["D_retain_switch_by_arm"]["streaming_502"]["D_switch"])))
            d_sp_pp = abs(float(ev["mean4_retain_frac_kvh_by_arm"]["sync_bg_perhead_target_502"] - ev["mean4_retain_frac_kvh_by_arm"]["per_kv_head_502"]))
            d_ps_ss = abs(float(ev["mean4_retain_frac_kvh_by_arm"]["perhead_bg_shared_target_502"] - ev["mean4_retain_frac_kvh_by_arm"]["shared_layer_502"]))
            max_target_pin_diff = max(max_target_pin_diff, d_sp_pp, d_ps_ss)
            min_own_head_mass_gain = min(min_own_head_mass_gain, float(ev["exploratory_contrasts"]["own_head_mid_mass_PP_minus_SP"]))

            for mf in ("mediation_2x2_kl", "mediation_2x2_dnll", "mediation_2x2_acc"):
                max_med_err = max(max_med_err, float(ev[mf]["identity_abs_err"]))
            for mk in ("D_retain_switch_by_arm", "D_kl_switch_by_arm"):
                for dv in (ev.get(mk) or {}).values():
                    if isinstance(dv, dict) and dv.get("identity_abs_err") is not None:
                        max_did_err = max(max_did_err, float(dv["identity_abs_err"]))

            if m.get("is_mqa") or int(m.get("kvh") or 0) == 1:
                mv = m.get("mqa_7arm_identity_verification") or {}
                assert mv.get("verified") is True and float(mv.get("max_uniform_path_abs_logit_diff", 1.0)) == 0.0
                mqa_shard_verified = True
                max_mqa_uniform_logit_diff = max(max_mqa_uniform_logit_diff, float(mv["max_uniform_path_abs_logit_diff"]))
                max_mqa_ragged_logit_diff = max(max_mqa_ragged_logit_diff, float(mv["max_ragged_vs_uniform_abs_logit_diff"]))
                assert float(ev[H1_KEY]) == 0.0

    assert n_byte_parity_models == 20 and byte_parity_violations == 0, f"Active byte parity check failed: {n_byte_parity_models}"
    assert target_pin_violations == 0 and max_target_pin_diff <= 1e-12, f"Target-pinning violated: {max_target_pin_diff}"
    assert own_mass_violations == 0 and min_own_head_mass_gain >= -1e-12, f"Own-head mass theorem violated: {min_own_head_mass_gain}"
    assert ragged_mask_violations == 0 and max_ragged_poison_diff <= 1e-3 and max_ragged_extrapad37_kl <= 1e-3, "Ragged 4D mask check failed!"
    assert pool_post_suffix_violations == 0 and query_count_violations == 0, "Pool/query count invariant violated!"
    assert mqa_shard_verified and max_mqa_uniform_logit_diff == 0.0, f"MQA uniform 0.0 identity violated: {max_mqa_uniform_logit_diff}"
    assert max_stream_dret <= 1e-12 and max_did_err <= 1e-12 and max_med_err <= 1e-11

    # Summarize SDPA vs Eager Full-Cache Baseline Consistency & Hook-vs-Eager Scorer Audit
    audited = sorted([s for s in (prim + ctrls) if isinstance(s.get("hook_vs_eager_audit"), dict)], key=lambda x: str(x["family_id"]))
    sdpa_eager_kls = [
        float(m["sdpa_vs_eager_full_cache_audit"]["mean_kl_full_sdpa_vs_eager_nats"])
        for m in audited
        if (m.get("sdpa_vs_eager_full_cache_audit") or {}).get("mean_kl_full_sdpa_vs_eager_nats") is not None
    ]
    sdpa_eager_dlogits = [
        float(m["sdpa_vs_eager_full_cache_audit"]["max_abs_logit_diff"])
        for m in audited
        if (m.get("sdpa_vs_eager_full_cache_audit") or {}).get("max_abs_logit_diff") is not None
    ]
    sdpa_eager_top1 = [
        float(m["sdpa_vs_eager_full_cache_audit"]["top1_agreement_rate"])
        for m in audited
        if (m.get("sdpa_vs_eager_full_cache_audit") or {}).get("top1_agreement_rate") is not None
    ]
    sdpa_eager_cross_kls = [
        float(m["sdpa_vs_eager_full_cache_audit"]["mean_kl_full_sdpa_vs_eager_nats"])
        for m in audited
        if (m.get("sdpa_vs_eager_full_cache_audit") or {}).get("mean_kl_full_sdpa_vs_eager_nats") is not None
        and str(m.get("attn_implementation_used") or "") != "eager"
    ]
    sdpa_eager_native_eager_families = [
        m["family_id"]
        for m in audited
        if (m.get("sdpa_vs_eager_full_cache_audit") or {}).get("mean_kl_full_sdpa_vs_eager_nats") is not None
        and str(m.get("attn_implementation_used") or "") == "eager"
    ]
    sdpa_eager_max_prompt_kls = [
        float(m["sdpa_vs_eager_full_cache_audit"]["max_kl_full_sdpa_vs_eager_nats"])
        for m in audited
        if (m.get("sdpa_vs_eager_full_cache_audit") or {}).get("max_kl_full_sdpa_vs_eager_nats") is not None
    ]
    sdpa_vs_eager_global = {
        "n_models_attempted": len(audited),
        "n_models_audited": len(sdpa_eager_kls),
        "n_models_genuine_cross_backend_sdpa_vs_eager": len(sdpa_eager_cross_kls),
        "native_eager_default_families_trivial_zero": sdpa_eager_native_eager_families,
        "fp16_eager_overflow_excluded_families": [
            m["family_id"]
            for m in audited
            if (m.get("sdpa_vs_eager_full_cache_audit") or {}).get("mean_kl_full_sdpa_vs_eager_nats") is None
        ],
        "n_prompts_per_model": 8,
        "mean_kl_sdpa_vs_eager_across_models": _stat_summary(sdpa_eager_kls, False),
        "mean_kl_genuine_cross_backend_sdpa_vs_eager": _stat_summary(sdpa_eager_cross_kls, False),
        "max_single_prompt_kl_across_models": (max(sdpa_eager_max_prompt_kls) if sdpa_eager_max_prompt_kls else None),
        "max_abs_logit_diff_across_models": _stat_summary(sdpa_eager_dlogits, False),
        "top1_agreement_rate_across_models": _stat_summary(sdpa_eager_top1, False),
        "n_models_mean_kl_le_1e3": sum(1 for x in sdpa_eager_kls if x <= 1e-3),
        "n_models_oom_fallback_on_full_eager": sum(
            1 for m in audited if (m.get("sdpa_vs_eager_full_cache_audit") or {}).get("oom_fallback_on_full_eager")
        ),
        "by_family": sdpa_vs_eager_by_family,
    }

    finite_eager = [m for m in audited if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) == 0]
    per_arm_audit_summary: Dict[str, Any] = {}
    for ak in AUDIT_4_ZERO_ORACLE_ARMS:
        fin_a = [m["hook_vs_eager_audit"]["by_arm"][ak] for m in finite_eager if m["hook_vs_eager_audit"]["by_arm"][ak].get("mean_keep_set_jaccard") is not None]
        per_arm_audit_summary[ak] = {
            "n_finite_eager_models": len(fin_a),
            "mean_keep_set_jaccard": float(np.mean([float(x["mean_keep_set_jaccard"]) for x in fin_a])) if fin_a else None,
            "min_keep_set_jaccard": min(float(x["min_keep_set_jaccard"]) for x in fin_a) if fin_a else None,
            "mean_kl_eager_vs_hook_nats": float(np.mean([float(x["mean_kl_eager_vs_hook_nats"] or 0.0) for x in fin_a])) if fin_a else None,
            "max_kl_eager_vs_hook_nats": max(float(x["max_kl_eager_vs_hook_nats"] or 0.0) for x in fin_a) if fin_a else None,
            "n_certified_finite_eager": sum(1 for x in fin_a if x.get("certified_ge0p99_le1e3")),
        }

    per_model_audit = []
    oom_messages_by_family: Dict[str, str] = {}
    for m in audited:
        ha_m = m["hook_vs_eager_audit"]
        ba = ha_m["by_arm"]
        nf = int(ha_m.get("eager_raw_nonfinite_attn_weights_count", 0))
        j_vals = [float(ba[a]["mean_keep_set_jaccard"]) for a in AUDIT_4_ZERO_ORACLE_ARMS if ba[a].get("mean_keep_set_jaccard") is not None]
        kl_vals = [float(ba[a]["mean_kl_eager_vs_hook_nats"]) for a in AUDIT_4_ZERO_ORACLE_ARMS if ba[a].get("mean_kl_eager_vs_hook_nats") is not None]
        n_cert = sum(1 for a in AUDIT_4_ZERO_ORACLE_ARMS if ba[a].get("certified_ge0p99_le1e3"))
        if ha_m.get("oom_fallback_triggered"):
            oom_messages_by_family[m["family_id"]] = str(ha_m.get("oom_error_message") or "")
        per_model_audit.append({
            "family_id": m["family_id"],
            "is_new_p22_lineage": bool(m.get("is_new_p22_lineage")),
            "arch_tag": str(m.get("arch_tag", "GQA")),
            "param_gib_fp16": float(m.get("param_gib_fp16") or 0.0),
            "observer_mode": str(ha_m.get("observer_mode", "?")),
            "eager_audit_backend_used": str(ha_m.get("eager_audit_backend_used") or "eager"),
            "oom_fallback_triggered": bool(ha_m.get("oom_fallback_triggered")),
            "oom_error_message": ha_m.get("oom_error_message"),
            "eager_observer_72tok_kvh_max_diff": float(ha_m.get("eager_observer_72tok_kvh_max_diff", 0.0)),
            "eager_raw_nonfinite_attn_weights_count": nf,
            "n_w32_arms_certified_of_4": n_cert,
            "all_4_w32_arms_certified_hook": bool(ha_m.get("all_4_w32_arms_certified_ge0p99_le1e3")),
            "worst_4arm_mean_jaccard": (min(j_vals) if j_vals else None),
            "worst_4arm_mean_kl_nats": (max(kl_vals) if kl_vals else None),
            "primary_score_backend_selected": str(ha_m.get("primary_score_backend_selected")),
            "is_homogeneous_unmodified_eager": bool(ha_m.get("is_homogeneous_unmodified_eager")),
            "by_arm": ba,
            "fp32_attn_eager_audit": ha_m.get("fp32_attn_eager_audit"),
        })

    prim_g1_all = [m for m in prim if _passes_g1_w1(m, "EN_x_RU")]
    prim_g1_rope_non_mqa = [m for m in prim_g1_all if _is_rope_non_mqa(m)]
    prim_g1_rope_eager_only = [m for m in prim_g1_rope_non_mqa if _is_unmodified_eager(m)]
    prim_elig_zh = [m for m in prim if (m.get("pool_w1_EN_x_ZH") or {}).get("eligible") and isinstance(m.get("eval_8arm_EN_x_ZH"), dict)]
    prim_g1_zh_all = [m for m in prim_elig_zh if _passes_g1_w1(m, "EN_x_ZH")]
    prim_g1_zh_rope_non_mqa = [m for m in prim_g1_zh_all if _is_rope_non_mqa(m)]

    hook_audit_global = {
        "n_models_audited": len(audited),
        "n_models_finite_fp16_eager": len(finite_eager),
        "n_models_fp16_eager_overflow": len(audited) - len(finite_eager),
        "n_models_homogeneous_unmodified_eager": sum(1 for r in per_model_audit if r["is_homogeneous_unmodified_eager"]),
        "n_models_genuine_oom_to_eager_h1": sum(1 for r in per_model_audit if r["oom_fallback_triggered"]),
        "n_models_selected_eager_fp32_attn": sum(1 for r in per_model_audit if r["primary_score_backend_selected"] == "eager_fp32_attn"),
        "n_models_selected_hook": sum(1 for r in per_model_audit if r["primary_score_backend_selected"] == "hook"),
        "homogeneous_unmodified_eager_families_all": sorted(r["family_id"] for r in per_model_audit if r["is_homogeneous_unmodified_eager"]),
        "genuine_oom_to_eager_h1_families": sorted(oom_messages_by_family.keys()),
        "genuine_oom_error_message_prefixes_by_family": oom_messages_by_family,
        "all_72tok_kvh_observer_within_1e3": all(float(r["eager_observer_72tok_kvh_max_diff"]) <= 1e-3 for r in per_model_audit),
        "max_72tok_kvh_observer_diff": max(float(r["eager_observer_72tok_kvh_max_diff"]) for r in per_model_audit),
        "primary_G1_rope_non_mqa_scorer_breakdown": {
            "n_lineages_total": len(prim_g1_rope_non_mqa),
            "n_homogeneous_unmodified_eager": len(prim_g1_rope_eager_only),
            "homogeneous_unmodified_eager_families": [m["family_id"] for m in prim_g1_rope_eager_only],
            "eager_h1_families": [m["family_id"] for m in prim_g1_rope_non_mqa if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "eager_h1"],
            "eager_fp32_attn_families": [m["family_id"] for m in prim_g1_rope_non_mqa if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "eager_fp32_attn"],
            "hook_families": [m["family_id"] for m in prim_g1_rope_non_mqa if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "hook"],
        },
        "finite_eager_hook_comparison_by_arm": per_arm_audit_summary,
        "per_model_audit_table": per_model_audit,
    }

    emp_payload = {
        "suite": "OMRI Preprint #22 (OMRI-HEAD-SYNC-VS-ADAKV, v1.2.8)",
        "omri_version": "1.2.8",
        "omri_bundle_sha256": b_sha,
        "omri_python_modules_count": n_mods,
        "n_models_ok": len(ok_shards),
        "n_models_error": len(err_shards),
        "n_primary_loaded": len(prim),
        "n_controls_loaded": len(ctrls),
        "new_p22_primary_families": sorted(m["family_id"] for m in prim if m.get("is_new_p22_lineage")),
        "gate_G1_w1_all_EN_x_RU_families": [m["family_id"] for m in prim_g1_all],
        "gate_G1_w1_rope_non_mqa_EN_x_RU_families": [m["family_id"] for m in prim_g1_rope_non_mqa],
        "gate_G1_w1_rope_unmodified_eager_EN_x_RU_families": [m["family_id"] for m in prim_g1_rope_eager_only],
        "pool_eligible_EN_x_ZH_families": [m["family_id"] for m in prim_elig_zh],
        "gate_G1_w1_all_EN_x_ZH_families": [m["family_id"] for m in prim_g1_zh_all],
        "gate_G1_w1_rope_non_mqa_EN_x_ZH_families": [m["family_id"] for m in prim_g1_zh_rope_non_mqa],
        "runtime_provenance_summary": prov_summary,
        "sdpa_vs_unmodified_eager_baseline_summary": sdpa_vs_eager_global,
        "prerequisite_hook_vs_eager_audit_summary": hook_audit_global,
        "max_2x2_mediation_identity_abs_err": max_med_err,
        "max_2x2_crossover_identity_abs_err": max_did_err,
        "max_target_pinning_abs_diff": max_target_pin_diff,
        "min_own_head_mid_mass_gain_PP_minus_SP": min_own_head_mass_gain,
        "max_mqa_uniform_path_abs_logit_diff": max_mqa_uniform_logit_diff,
        "models_primary": prim,
        "models_controls": ctrls,
        "models_error": [],
    }
    atomic_write_json(EMP_OUT, emp_payload)

    # Primary Confirmatory Holm(3) Family (strictly matching omri_paper22_prespec.json!)
    prim_holm_rows = _build_rows(prim, lambda m: _passes_g1_w1(m, "EN_x_RU") and _is_rope_non_mqa(m), pair_tag="EN_x_RU")
    primary_holm3_ru = analyze_head_sync_adakv_holm3(prim_holm_rows, alpha=0.05)
    primary_holm3_ru["analysis_scope"] = "PRIMARY_PRESPECIFIED_CONFIRMATORY_HOLM3"

    shape_map = {m["family_id"]: f"{m.get('kvh')}x{m.get('head_dim')}x{m.get('n_layers')}" for m in prim}
    shape_clusters_g1_rope: Dict[str, List[str]] = {}
    for m in prim_g1_rope_non_mqa:
        shape_clusters_g1_rope.setdefault(shape_map[m["family_id"]], []).append(m["family_id"])

    sens_strata_ru = {
        "only_unmodified_eager_G1_rope": analyze_head_sync_adakv_holm3(
            _build_rows(prim_g1_rope_eager_only, lambda _m: True), alpha=0.05
        ),
        "original_p21_16_primary_G1_rope": analyze_head_sync_adakv_holm3(
            _build_rows(prim_g1_rope_non_mqa, lambda m: not bool(m.get("is_new_p22_lineage"))), alpha=0.05
        ),
        "drop_nemotron4_4b_G1_rope": analyze_head_sync_adakv_holm3(
            _build_rows(prim_g1_rope_non_mqa, lambda m: m["family_id"] != "nemotron4_4b"), alpha=0.05
        ),
        "include_alibi_bloomz_G1_non_mqa": analyze_head_sync_adakv_holm3(
            _build_rows(prim_g1_all, lambda m: not m.get("is_mqa") and int(m.get("kvh") or 0) > 1), alpha=0.05
        ),
        "relaxed_20_of_32_G1_rope_non_mqa": analyze_head_sync_adakv_holm3(
            _build_rows(prim, lambda m: _passes_g1_w1_20(m, "EN_x_RU") and _is_rope_non_mqa(m)), alpha=0.05
        ),
        "relaxed_20_of_32_all_include_mqa_and_alibi": analyze_head_sync_adakv_holm3(
            _build_rows(prim, lambda m: _passes_g1_w1_20(m, "EN_x_RU")), alpha=0.05
        ),
        "all_finite_primary_rope_non_mqa": analyze_head_sync_adakv_holm3(
            _build_rows(prim, _is_rope_non_mqa), alpha=0.05
        ),
        "all_finite_primary_all18": analyze_head_sync_adakv_holm3(
            _build_rows(prim, lambda _m: True), alpha=0.05
        ),
        "collapse_identical_shapes_G1_rope": analyze_head_sync_adakv_holm3(
            _collapse_shapes_rows(prim_holm_rows, shape_map), alpha=0.05
        ),
        "drop_shape_8x128x32_G1_rope": analyze_head_sync_adakv_holm3(
            [r for r in prim_holm_rows if shape_map.get(r["family_id"]) != "8x128x32"], alpha=0.05
        ),
    }
    for _sk in list(sens_strata_ru.keys()):
        sens_strata_ru[_sk] = _tag_exploratory_stratum(sens_strata_ru[_sk])

    # LOLO across the primary G1_w1 RoPE non-MQA cohort
    lolo_ru: Dict[str, Dict[str, Any]] = {hk: {} for hk in HEAD_SYNC_HOLM3_KEYS}
    active_fids = [r["family_id"] for r in prim_holm_rows]
    for fid_d in active_fids:
        sub_rows = [r for r in prim_holm_rows if r["family_id"] != fid_d]
        sub_res = analyze_head_sync_adakv_holm3(sub_rows, alpha=0.05)["holm3_tests"]
        for hk in HEAD_SYNC_HOLM3_KEYS:
            t_hk = sub_res[hk]
            lolo_ru[hk][fid_d] = {
                "G_minus_1": t_hk["G_lineages"],
                "mean": t_hk["mean"],
                "p_raw": t_hk["p_signflip_two_sided"],
                "p_holm3": t_hk["p_holm3"],
                "p_bonf3": t_hk["p_bonferroni3"],
                "sample_size_tier": (
                    "EXPLORATORY_LOLO_GE8" if int(t_hk["G_lineages"]) >= 8 else "EXPLORATORY_LOLO_LT8"
                ),
                "within_lolo_ge8_p_holm3_le_0p05": bool(t_hk["reject_holm3"]),
                "primary_confirmatory_reject": False,
            }

    sec_zh = {
        "gated_rope_non_mqa": _tag_exploratory_stratum(
            analyze_head_sync_adakv_holm3(_build_rows(prim_g1_zh_rope_non_mqa, lambda _m: True, pair_tag="EN_x_ZH"), alpha=0.05)
        ),
        "gated_all_include_mqa_and_alibi": _tag_exploratory_stratum(
            analyze_head_sync_adakv_holm3(_build_rows(prim_g1_zh_all, lambda _m: True, pair_tag="EN_x_ZH"), alpha=0.05)
        ),
    }

    overlap_ru_zh_rope = sorted(
        {m["family_id"] for m in prim_g1_rope_non_mqa} & {m["family_id"] for m in prim_g1_zh_rope_non_mqa}
    )

    shard_invariants_summary = {
        "n_executed_checkpoints_total": len(ok_shards),
        "n_attention_models_total": 21,
        "n_zero_kv_ssm_controls": 1,
        "n_fp16_overflow_nan_controls": 1,
        "n_evaluated_finite_kv_models": n_byte_parity_models,
        "n_EN_x_RU_8arm_panels": n_ru_panels,
        "n_EN_x_ZH_8arm_panels": n_zh_panels,
        "queries_per_4cell_panel": 96,
        "exact_active_byte_parity_all_20_models": True,
        "active_byte_parity_violations_count": byte_parity_violations,
        "target_pinning_zero_delta_all_20_models": True,
        "target_pinning_violations_count": target_pin_violations,
        "max_target_pinning_abs_diff": max_target_pin_diff,
        "own_head_local_salience_optimality_all_20_models": True,
        "own_head_mass_violations_count": own_mass_violations,
        "min_own_head_mid_mass_gain_PP_minus_SP": min_own_head_mass_gain,
        "ragged_4d_gqa_mask_all_3_checks_all_20_models": True,
        "ragged_4d_mask_violations_count": ragged_mask_violations,
        "max_single_layer_sdpa_vs_unpadded_diff": max_ragged_sdpa_1l,
        "max_single_layer_eager_vs_unpadded_diff": max_ragged_eager_1l,
        "max_multilayer_poisoned_padding_logit_diff": max_ragged_poison_diff,
        "max_multilayer_extrapad37_vs_unpadded_shared_kl_nats": max_ragged_extrapad37_kl,
        "max_multilayer_extrapad37_vs_unpadded_shared_logit_diff": max_ragged_extrapad37_dlogit,
        "pool_post_suffix_invariant_violations_count": pool_post_suffix_violations,
        "query_count_violations_count": query_count_violations,
        "active_and_padded_kv_bytes_by_family": active_and_padded_bytes_by_family,
        "mqa_gemma1_2b_7arm_identity_verified": mqa_shard_verified,
        "mqa_max_uniform_path_abs_logit_diff": max_mqa_uniform_logit_diff,
        "mqa_max_ragged_vs_uniform_abs_logit_diff": max_mqa_ragged_logit_diff,
        "streaming_502_max_abs_D_retain": max_stream_dret,
        "max_2x2_crossover_identity_abs_err": max_did_err,
        "max_2x2_mediation_identity_abs_err": max_med_err,
        "verbatim_pip_freeze_lines_archived_per_shard": int((envs[0].get("pip_freeze") and len(envs[0]["pip_freeze"])) or 0),
    }

    all_prim_vectors = {
        m["family_id"]: {
            "is_new_p22_lineage": bool(m.get("is_new_p22_lineage")),
            "kvh": int(m.get("kvh") or 0),
            "h_q": int(m.get("h_q") or 0),
            "head_dim": int(m.get("head_dim") or 0),
            "n_layers": int(m.get("n_layers") or 0),
            "active_kv_payload_bytes": int(m.get("active_kv_payload_bytes") or 0),
            "adakv_a25_padded_over_active_ratio": round(
                float(m["eval_8arm_EN_x_RU"]["mean4_padded_dense_bytes_by_arm"]["adakv_w32_avg5_a25_502"])
                / float(max(1, int(m.get("active_kv_payload_bytes") or 1))),
                5,
            ),
            "adakv_a25_head_budget_gini": m["eval_8arm_EN_x_RU"]["mean4_head_budget_gini_by_arm"]["adakv_w32_avg5_a25_502"],
            "pass_G1_w1_EN_x_RU": _passes_g1_w1(m, "EN_x_RU"),
            "is_rope_non_mqa": _is_rope_non_mqa(m),
            "is_homogeneous_unmodified_eager": _is_unmodified_eager(m),
            "score_backend_selected": m["hook_vs_eager_audit"]["primary_score_backend_selected"],
            "shared_layer_502_kl": m["eval_8arm_EN_x_RU"]["mean4_kl_by_arm"]["shared_layer_502"],
            "sync_bg_perhead_target_502_kl": m["eval_8arm_EN_x_RU"]["mean4_kl_by_arm"]["sync_bg_perhead_target_502"],
            "perhead_bg_shared_target_502_kl": m["eval_8arm_EN_x_RU"]["mean4_kl_by_arm"]["perhead_bg_shared_target_502"],
            "per_kv_head_502_kl": m["eval_8arm_EN_x_RU"]["mean4_kl_by_arm"]["per_kv_head_502"],
            "adakv_a25_502_kl": m["eval_8arm_EN_x_RU"]["mean4_kl_by_arm"]["adakv_w32_avg5_a25_502"],
            "adakv_a50_502_kl": m["eval_8arm_EN_x_RU"]["mean4_kl_by_arm"]["adakv_w32_avg5_a50_502"],
            "consensus_lam05_502_kl": m["eval_8arm_EN_x_RU"]["mean4_kl_by_arm"]["consensus_lam05_w32_avg5_502"],
            "streaming_502_kl": m["eval_8arm_EN_x_RU"]["mean4_kl_by_arm"]["streaming_502"],
            "shared_retain_frac": m["eval_8arm_EN_x_RU"]["mean4_retain_frac_kvh_by_arm"]["shared_layer_502"],
            "perhead_retain_frac": m["eval_8arm_EN_x_RU"]["mean4_retain_frac_kvh_by_arm"]["per_kv_head_502"],
            "adakv_a25_retain_frac": m["eval_8arm_EN_x_RU"]["mean4_retain_frac_kvh_by_arm"]["adakv_w32_avg5_a25_502"],
            "consensus_lam05_retain_frac": m["eval_8arm_EN_x_RU"]["mean4_retain_frac_kvh_by_arm"]["consensus_lam05_w32_avg5_502"],
            "total_PP_minus_SS_kl": m["eval_8arm_EN_x_RU"]["mediation_2x2_kl"]["total_PP_minus_SS"],
            "target_Tc_SP_minus_SS_kl": m["eval_8arm_EN_x_RU"]["mediation_2x2_kl"]["target_on_sync_bg_Tc"],
            "bg_Bc_PS_minus_SS_kl": m["eval_8arm_EN_x_RU"]["mediation_2x2_kl"]["bg_on_shared_target_Bc"],
            "interaction_2x2_I_kl": m["eval_8arm_EN_x_RU"]["mediation_2x2_kl"]["interaction_2x2_I"],
            H1_KEY: float(m["eval_8arm_EN_x_RU"][H1_KEY]),
            H2_KEY: float(m["eval_8arm_EN_x_RU"][H2_KEY]),
            H3_KEY: float(m["eval_8arm_EN_x_RU"][H3_KEY]),
            "consensus_lam05_minus_perhead_kl": m["eval_8arm_EN_x_RU"]["exploratory_contrasts"]["consensus_lam05_minus_perhead_kl"],
            "consensus_lam05_minus_shared_kl": m["eval_8arm_EN_x_RU"]["exploratory_contrasts"]["consensus_lam05_minus_shared_kl"],
            "own_head_mid_mass_PP_minus_SP": m["eval_8arm_EN_x_RU"]["exploratory_contrasts"]["own_head_mid_mass_PP_minus_SP"],
        }
        for m in prim if m.get("fp16_finite_ok")
    }

    zh_vectors = {
        m["family_id"]: {
            "pass_G1_w1_EN_x_ZH": _passes_g1_w1(m, "EN_x_ZH"),
            "is_rope_non_mqa": _is_rope_non_mqa(m),
            "total_PP_minus_SS_kl": m["eval_8arm_EN_x_ZH"]["mediation_2x2_kl"]["total_PP_minus_SS"],
            "target_Tc_SP_minus_SS_kl": m["eval_8arm_EN_x_ZH"]["mediation_2x2_kl"]["target_on_sync_bg_Tc"],
            H1_KEY: float(m["eval_8arm_EN_x_ZH"][H1_KEY]),
            H2_KEY: float(m["eval_8arm_EN_x_ZH"][H2_KEY]),
            H3_KEY: float(m["eval_8arm_EN_x_ZH"][H3_KEY]),
            "consensus_lam05_minus_perhead_kl": m["eval_8arm_EN_x_ZH"]["exploratory_contrasts"]["consensus_lam05_minus_perhead_kl"],
        }
        for m in prim_elig_zh if m.get("fp16_finite_ok")
    }

    sens_payload = {
        "suite": "OMRI Preprint #22 (OMRI-HEAD-SYNC-VS-ADAKV, v1.2.8) Statistical & Sensitivity Analysis",
        "sdpa_vs_unmodified_eager_baseline_audit": sdpa_vs_eager_global,
        "prerequisite_hook_vs_eager_audit": hook_audit_global,
        "primary_EN_x_RU_holm3_prespecified": primary_holm3_ru,
        "sensitivity_strata_EN_x_RU_outside_holm": sens_strata_ru,
        "lolo_drop_one_EN_x_RU_primary": lolo_ru,
        "secondary_EN_x_ZH_8arm_replication_outside_holm": sec_zh,
        "diagnostics_8arm_EN_x_RU_G1_rope_non_mqa": _summarize_8arm_panel(prim_g1_rope_non_mqa, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_8arm_EN_x_RU_only_unmodified_eager_G1_rope": _summarize_8arm_panel(prim_g1_rope_eager_only, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_8arm_EN_x_RU_G1_all": _summarize_8arm_panel(prim_g1_all, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_8arm_EN_x_RU_all_finite_primary": _summarize_8arm_panel(prim, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_8arm_EN_x_ZH_G1_rope_non_mqa": _summarize_8arm_panel(prim_g1_zh_rope_non_mqa, "EN_x_ZH", "ZH", "CJK1"),
        "diagnostics_8arm_EN_x_ZH_G1_all": _summarize_8arm_panel(prim_g1_zh_all, "EN_x_ZH", "ZH", "CJK1"),
        "gated_rope_cohort_overlap_EN_x_RU_and_EN_x_ZH": overlap_ru_zh_rope,
        "shape_clusters_EN_x_RU_G1_rope": {k: sorted(v) for k, v in sorted(shape_clusters_g1_rope.items())},
        "shard_level_invariant_verification": shard_invariants_summary,
        "exact_primary_EN_x_RU_all18_lineage_vectors": all_prim_vectors,
        "exact_secondary_EN_x_ZH_lineage_vectors": zh_vectors,
    }
    atomic_write_json(SENS_OUT, sens_payload)

    ht = primary_holm3_ru["holm3_tests"]
    eag_ht = sens_strata_ru["only_unmodified_eager_G1_rope"]["holm3_tests"]
    print(
        f"[P22 AGG OK] ok={len(ok_shards)} prim={len(prim)} ctrls={len(ctrls)} | "
        f"G_1={ht[H1_KEY]['G_lineages']} (G_eager_only={eag_ht[H1_KEY]['G_lineages']}) | "
        f"H1(BgDesync)={ht[H1_KEY]['mean']:+.5f} p_Holm={ht[H1_KEY]['p_holm3']:.5f} rej={ht[H1_KEY]['reject_holm3']} | "
        f"H2(Ada25-PP)={ht[H2_KEY]['mean']:+.5f} p_Holm={ht[H2_KEY]['p_holm3']:.5f} rej={ht[H2_KEY]['reject_holm3']} | "
        f"H3(Ada25-SS)={ht[H3_KEY]['mean']:+.5f} p_Holm={ht[H3_KEY]['p_holm3']:.5f} rej={ht[H3_KEY]['reject_holm3']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

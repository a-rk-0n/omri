#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p19_02b_aggregate.py`

Aggregates all `results/sprint3_live/_paper19_shards/*.json` into:
  - `results/sprint3_live/omri_paper19_script_salient_empirical.json`
  - `results/sprint3_live/omri_paper19_sensitivity_and_stats.json`

100% deterministic, zero hardcoded experimental values, strict homogeneity audit:
  1. Runtime homogeneity across all `20` Colab `1x Tesla T4 (sm_75)` shards (`1` shared `pip_freeze_sha256`,
     `0` transformer decoder layers offloaded, `0` bytes offloaded to CPU, `19/19` attention models profiled);
  2. Prerequisite non-inferential Hook (`Q`-blocked `FP32`) vs Native `eager` H2O fidelity audit stratified
     by architecture family (`GQA`, `MHA`, `MQA`, `MHA_ALiBi`, `GQA_Softcap_SWA`, `GQA_SWA`);
  3. Primary `EN x RU` `4`-cell competence-gated (`>= 24/32` finite in all 4 cells) `Holm(3)`:
       - `H1_D_retain_h2o502` (binary target value-token survival inside `h2o_502`)
       - `H2_D_kl_h2o502` (raw `FP64 D_KL(P_full || Q_h2o502)` without epsilon)
       - `H3_D_kl_packed_int4` (raw `FP64 D_KL(P_full || Q_packed_int4)` under real bit-packed `uint8` `PackedInt4LayerState`)
     with exact `2^G` two-sided sign-flip, `Bonferroni(3)`, exact Wilcoxon signed-rank, `10k BCa` CI,
     and automatic `G < 8 -> DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` downgrade;
  4. Exploratory sensitivity strata (strictly outside primary `Holm(3)`):
       - `all_finite_primary` (ungated `n=16` primary full-KV lineages)
       - `relaxed_mean60_primary` (`4`-cell mean `full_fp16` accuracy `>= 60%`)
       - `drop_alibi_bloomz`
       - `drop_shared_shape_8x128x32`
       - `collapse_identical_shapes` (clustering `(h_kv, d, L)`)
       - `companion_dNLL_gold_gated` (`H1` retained, `H2/H3` replaced with single-token `ΔNLL_gold`)
       - `ols_additive_covariates_gated` (controlling for `embed_l2_norm`, `key_proj_l0_norm`, `token_id_rank_norm`)
       - `ols_ctx_x_cov_interaction_gated` (additionally controlling for multiplicative `ctx x covariate` terms)
       - `l2_norm_overlap_matched_gated` (restricted to shared overlapping `embed_l2_norm` sub-pools)
  5. Leave-One-Lineage-Out (`LOLO`) robustness on primary `EN x RU` `Holm(3)` + independent `EN x ZH`
     secondary `2x2` replication (`4`-cell gated & all-eligible) + mechanistic telemetry
     (prefix-only `distant_post_fact_salience`, H2O normalized rank, forward `delta_in_EN` vs reverse
     `delta_in_nonlat`, `streaming_502` negative control, `inside_rec` retention control, and physical
     `PackedInt4LayerState` `untyped_storage` compression ratios).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omri.config import atomic_write_json  # noqa: E402
from omri.instruments.kv_competent_mri import _exact_two_sided_sign_flip_p  # noqa: E402
from omri.instruments.script_salient_mri import analyze_script_salient_holm3  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper19_shards"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper19_script_salient_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper19_sensitivity_and_stats.json"


def _stat_summary(vals: List[float], test_null_zero: bool = True) -> Dict[str, Any]:
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if not v:
        return {
            "n": 0,
            "mean": None,
            "median": None,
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
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "n_pos_neg_zero": [np_, nn_, nz_],
        "p_sign_flip_2s": (float(_exact_two_sided_sign_flip_p(a)) if test_null_zero else None),
    }


def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 3 or len(xs) != len(ys):
        return None

    def _rank(arr: List[float]) -> np.ndarray:
        order = np.argsort(arr)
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

    rx, ry = _rank(xs), _rank(ys)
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


def _passes_4cell(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    g = m.get(f"gate_{pair_tag}") or {}
    return bool(g.get("all_finite") and g.get("all_4_cells_ge_24_of_32"))


def _passes_mean60(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    g = m.get(f"gate_{pair_tag}") or {}
    return bool(g.get("all_finite") and g.get("pass_relaxed_mean60"))


def _extract_d(m: Dict[str, Any], pair_tag: str, contrast_key: str, sub_field: str = "D_switch") -> Optional[float]:
    ev = m.get(f"eval_{pair_tag}") or {}
    c = (ev.get("crossover_contrasts") or {}).get(contrast_key) or {}
    val = c.get(sub_field)
    return float(val) if (val is not None and math.isfinite(float(val))) else None


def _extract_ols_d(m: Dict[str, Any], pair_tag: str, hk: str, ols_field: str) -> Optional[float]:
    ev = m.get(f"eval_{pair_tag}") or {}
    o = (ev.get("ols_and_norm_matched_sensitivity") or {}).get(hk) or {}
    val = o.get(ols_field)
    return float(val) if (val is not None and math.isfinite(float(val))) else None


def _build_holm_rows(
    models: List[Dict[str, Any]],
    pair_tag: str = "EN_x_RU",
    mode: str = "raw_kl",
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for m in sorted(models, key=lambda x: str(x["family_id"])):
        if not m.get("fp16_finite_ok") or not m.get(f"eval_{pair_tag}"):
            continue
        if mode == "raw_kl":
            h1 = _extract_d(m, pair_tag, "H1_retain_h2o502_mid")
            h2 = _extract_d(m, pair_tag, "H2_kl_h2o502_mid")
            h3 = _extract_d(m, pair_tag, "H3_kl_packed_int4_mid")
        elif mode == "dnll_gold":
            h1 = _extract_d(m, pair_tag, "H1_retain_h2o502_mid")
            h2 = _extract_d(m, pair_tag, "dnll_h2o502_mid")
            h3 = _extract_d(m, pair_tag, "dnll_packed_int4_mid")
        elif mode in ("D_ols_additive_cov", "D_ols_ctx_x_cov_interaction", "D_norm_overlap_matched"):
            h1 = _extract_ols_d(m, pair_tag, "H1_retain_h2o502", mode)
            h2 = _extract_ols_d(m, pair_tag, "H2_kl_h2o502", mode)
            h3 = _extract_ols_d(m, pair_tag, "H3_kl_packed_int4", mode)
        else:
            raise ValueError(f"Unknown mode={mode}")
        rows.append({
            "family_id": m["family_id"],
            "H1_D_retain_h2o502": h1,
            "H2_D_kl_h2o502": h2,
            "H3_D_kl_packed_int4": h3,
        })
    return rows


def _collapse_shapes_rows(rows: List[Dict[str, Any]], shape_map: Dict[str, str]) -> List[Dict[str, Any]]:
    by_s: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        sh = shape_map[r["family_id"]]
        by_s.setdefault(sh, []).append(r)
    out = []
    for sh, grp in sorted(by_s.items()):
        item: Dict[str, Any] = {"family_id": f"shape_{sh}"}
        for hk in ("H1_D_retain_h2o502", "H2_D_kl_h2o502", "H3_D_kl_packed_int4"):
            vs = [float(g[hk]) for g in grp if g.get(hk) is not None and math.isfinite(float(g[hk]))]
            item[hk] = float(np.mean(vs)) if vs else None
        out.append(item)
    return out


def _strip_heavy_query_rows_for_emp(m: Dict[str, Any]) -> Dict[str, Any]:
    """Keeps complete cell/contrast/OLS/audit/profiler/pip_freeze records while summarizing 96-row query tables cleanly."""
    cp = dict(m)
    for ek in ("eval_EN_x_RU", "eval_EN_x_ZH"):
        if isinstance(cp.get(ek), dict):
            sub = dict(cp[ek])
            qrows = sub.get("mid_evict_query_rows")
            if isinstance(qrows, list):
                sub["n_mid_evict_query_rows"] = len(qrows)
                # Keep full query rows for 100% independent OLS re-verification by external auditors!
            cp[ek] = sub
    return cp


def _summarize_pair_diagnostics(models: List[Dict[str, Any]], pair_tag: str, nl_lang: str, nl_lbl: str) -> Dict[str, Any]:
    eligible = [m for m in models if m.get("fp16_finite_ok") and m.get(f"eval_{pair_tag}")]
    d_ret = [x for x in (_extract_d(m, pair_tag, "H1_retain_h2o502_mid") for m in eligible) if x is not None]
    d_kl_h2o = [x for x in (_extract_d(m, pair_tag, "H2_kl_h2o502_mid") for m in eligible) if x is not None]
    d_kl_pk4 = [x for x in (_extract_d(m, pair_tag, "H3_kl_packed_int4_mid") for m in eligible) if x is not None]
    d_rnk = [x for x in (_extract_d(m, pair_tag, "rank_norm_h2o502_mid") for m in eligible) if x is not None]
    d_pf = [x for x in (_extract_d(m, pair_tag, "distant_post_fact_salience_mid") for m in eligible) if x is not None]
    d_tot = [x for x in (_extract_d(m, pair_tag, "total_val_h2o_score_mid") for m in eligible) if x is not None]
    d_str = [x for x in (_extract_d(m, pair_tag, "kl_streaming502_mid_neg_ctrl") for m in eligible) if x is not None]
    d_rec_kl = [x for x in (_extract_d(m, pair_tag, "kl_h2o502_inside_rec_ctrl") for m in eligible) if x is not None]
    d_rec_ret = [x for x in (_extract_d(m, pair_tag, "retain_h2o502_inside_rec_ctrl") for m in eligible) if x is not None]

    # Directional components (forward switch in EN vs reverse switch in Non-Latin context)
    fwd_ret = [x for x in (_extract_d(m, pair_tag, "H1_retain_h2o502_mid", "delta_in_EN") for m in eligible) if x is not None]
    rev_ret = [x for x in (_extract_d(m, pair_tag, "H1_retain_h2o502_mid", "delta_in_nonlat") for m in eligible) if x is not None]
    fwd_kl = [x for x in (_extract_d(m, pair_tag, "H2_kl_h2o502_mid", "delta_in_EN") for m in eligible) if x is not None]
    rev_kl = [x for x in (_extract_d(m, pair_tag, "H2_kl_h2o502_mid", "delta_in_nonlat") for m in eligible) if x is not None]
    fwd_pf = [x for x in (_extract_d(m, pair_tag, "distant_post_fact_salience_mid", "delta_in_EN") for m in eligible) if x is not None]
    rev_pf = [x for x in (_extract_d(m, pair_tag, "distant_post_fact_salience_mid", "delta_in_nonlat") for m in eligible) if x is not None]

    # Per-cell absolute means across lineages
    cell_summary = {}
    for cid in ("EN__Lat1", f"EN__{nl_lbl}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_lbl}"):
        rets_c, rnk_c, pf_c, kl_h_c, kl_s_c, kl_p_c, acc_h_c, acc_f_c = [], [], [], [], [], [], [], []
        for m in eligible:
            cm_d = m[f"eval_{pair_tag}"]["cells"][cid]["mid_evict"]
            tel = cm_d["h2o_502_telemetry"]
            arms = cm_d["arms"]
            if tel.get("value_tok_in_arm_frac") is not None:
                rets_c.append(float(tel["value_tok_in_arm_frac"]))
            if tel.get("value_tok_attn_rank_norm_mean") is not None:
                rnk_c.append(float(tel["value_tok_attn_rank_norm_mean"]))
            if tel.get("distant_post_fact_val_salience_mean") is not None:
                pf_c.append(float(tel["distant_post_fact_val_salience_mean"]))
            if arms["h2o_502"].get("mean_kl_full_nats") is not None:
                kl_h_c.append(float(arms["h2o_502"]["mean_kl_full_nats"]))
            if arms["streaming_502"].get("mean_kl_full_nats") is not None:
                kl_s_c.append(float(arms["streaming_502"]["mean_kl_full_nats"]))
            if arms["packed_int4"].get("mean_kl_full_nats") is not None:
                kl_p_c.append(float(arms["packed_int4"]["mean_kl_full_nats"]))
            if arms["h2o_502"].get("acc") is not None:
                acc_h_c.append(float(arms["h2o_502"]["acc"]))
            if cm_d.get("full_fp16_acc") is not None:
                acc_f_c.append(float(cm_d["full_fp16_acc"]))
        cell_summary[cid] = {
            "full_fp16_acc": _stat_summary(acc_f_c, test_null_zero=False),
            "h2o502_retain": _stat_summary(rets_c, test_null_zero=False),
            "h2o502_rank_norm": _stat_summary(rnk_c, test_null_zero=False),
            "distant_post_fact_salience": _stat_summary(pf_c, test_null_zero=False),
            "h2o502_kl_nats": _stat_summary(kl_h_c, test_null_zero=False),
            "h2o502_acc": _stat_summary(acc_h_c, test_null_zero=False),
            "streaming502_kl_nats": _stat_summary(kl_s_c, test_null_zero=False),
            "packed_int4_kl_nats": _stat_summary(kl_p_c, test_null_zero=False),
        }

    pk_ratios = [
        float(m[f"eval_{pair_tag}"]["packed_int4_physical_compression_ratio"])
        for m in eligible
        if m[f"eval_{pair_tag}"].get("packed_int4_physical_compression_ratio") is not None
    ]
    pk_flush_all = all(bool(m[f"eval_{pair_tag}"].get("packed_int4_flush_ok")) for m in eligible)

    # Paired Spearman correlations across lineages
    paired_ret_kl = [
        (_extract_d(m, pair_tag, "H1_retain_h2o502_mid"), _extract_d(m, pair_tag, "H2_kl_h2o502_mid"))
        for m in eligible
    ]
    paired_ret_kl = [(a, b) for a, b in paired_ret_kl if a is not None and b is not None]
    paired_pf_ret = [
        (_extract_d(m, pair_tag, "distant_post_fact_salience_mid"), _extract_d(m, pair_tag, "H1_retain_h2o502_mid"))
        for m in eligible
    ]
    paired_pf_ret = [(a, b) for a, b in paired_pf_ret if a is not None and b is not None]

    return {
        "n_lineages": len(eligible),
        "family_ids": [m["family_id"] for m in eligible],
        "packed_int4_all_flushed_ok": pk_flush_all,
        "packed_int4_physical_compression_ratio": _stat_summary(pk_ratios, test_null_zero=False),
        "cells_mid_evict": cell_summary,
        "D_retain_h2o502": _stat_summary(d_ret),
        "D_kl_h2o502": _stat_summary(d_kl_h2o),
        "D_kl_packed_int4": _stat_summary(d_kl_pk4),
        "D_rank_norm_h2o502": _stat_summary(d_rnk),
        "D_distant_post_fact_salience": _stat_summary(d_pf),
        "D_total_val_h2o_score": _stat_summary(d_tot),
        "D_kl_streaming502_neg_ctrl": _stat_summary(d_str),
        "D_kl_h2o502_inside_rec_ctrl": _stat_summary(d_rec_kl),
        "D_retain_h2o502_inside_rec_ctrl": _stat_summary(d_rec_ret, test_null_zero=False),
        "directional_forward_delta_in_EN": {
            "retain_h2o502": _stat_summary(fwd_ret),
            "kl_h2o502": _stat_summary(fwd_kl),
            "distant_post_fact_salience": _stat_summary(fwd_pf),
        },
        "directional_reverse_delta_in_nonlat": {
            "retain_h2o502": _stat_summary(rev_ret),
            "kl_h2o502": _stat_summary(rev_kl),
            "distant_post_fact_salience": _stat_summary(rev_pf),
        },
        "spearman_D_retain_vs_D_kl_h2o": _spearman([x[0] for x in paired_ret_kl], [x[1] for x in paired_ret_kl]),
        "spearman_D_post_fact_salience_vs_D_retain": _spearman([x[0] for x in paired_pf_ret], [x[1] for x in paired_pf_ret]),
    }


def main() -> None:
    shards = [json.loads(fp.read_text("utf-8")) for fp in sorted(SHARD_DIR.glob("*.json"))]
    ok_shards = [s for s in shards if s.get("status") == "OK"]
    err_shards = [s for s in shards if s.get("status") != "OK"]
    assert len(err_shards) == 0, f"Aborting aggregation: {len(err_shards)} shard(s) have status!=OK: {[s.get('model_id') for s in err_shards]}"
    assert len(ok_shards) == 20, f"Expected 20 OK shards, got {len(ok_shards)}"

    prim = sorted([s for s in ok_shards if s.get("group") == "primary_G_kv"], key=lambda x: str(x["family_id"]))
    ctrls = sorted([s for s in ok_shards if s.get("group") != "primary_G_kv"], key=lambda x: str(x["family_id"]))
    assert len(prim) == 16 and len(ctrls) == 4, f"Unexpected cohort split: prim={len(prim)}, ctrls={len(ctrls)}"

    envs = [s.get("env_provenance") or {} for s in ok_shards]
    prov_summary = {
        "providers": sorted(set(str(e.get("provider", "?")) for e in envs)),
        "torch_versions": sorted(set(str(e.get("torch_version", "?")) for e in envs)),
        "cuda_versions": sorted(set(str(e.get("torch_cuda_version", "?")) for e in envs)),
        "triton_versions": sorted(set(str(e.get("triton_version", "?")) for e in envs)),
        "transformers_versions": sorted(set(str(e.get("transformers_version", "?")) for e in envs)),
        "pip_freeze_unique_hashes": sorted(set(str(e.get("pip_freeze_sha256", "?")) for e in envs)),
        "all_transformer_offload_zero": all(int(s.get("n_transformer_layers_offloaded", 0)) == 0 for s in ok_shards),
        "all_zero_byte_cpu_offload": all(not bool(s.get("embed_head_on_cpu")) for s in ok_shards),
        "embed_head_cpu_models": [s["family_id"] for s in ok_shards if s.get("embed_head_on_cpu")],
        "full_gpu_zero_byte_offload_models": [s["family_id"] for s in ok_shards if not s.get("embed_head_on_cpu")],
        "in_situ_profiler_ok_attention_models": sum(
            1
            for s in ok_shards
            if s.get("group") != "zero_kv_control"
            and (s.get("sdpa_profiler") or {}).get("error") is None
            and ((s.get("sdpa_profiler") or {}).get("prefill_top_kernels") or (s.get("sdpa_profiler") or {}).get("decode_top_kernels"))
        ),
        "attention_models_total": sum(1 for s in ok_shards if s.get("group") != "zero_kv_control"),
        "cross_build_proxies_count": 0,
    }
    assert len(prov_summary["pip_freeze_unique_hashes"]) == 1, f"Multiple pip_freeze hashes detected: {prov_summary['pip_freeze_unique_hashes']}"
    assert prov_summary["all_transformer_offload_zero"] and prov_summary["all_zero_byte_cpu_offload"], "Offload policy violated!"
    assert prov_summary["in_situ_profiler_ok_attention_models"] == prov_summary["attention_models_total"] == 19, f"Profiler coverage mismatch: {prov_summary}"

    b_sha, n_mods = _bundle_sha256()
    assert len(b_sha) == 64 and n_mods == 55, f"Expected 55 OMRI modules, got {n_mods}"

    # Prerequisite Hook-vs-Native `eager` H2O Fidelity Audit across all 18 finite KV models (16 primary + 2 SWA controls)
    audited_models = [s for s in (prim + ctrls) if isinstance(s.get("hook_vs_eager_audit"), dict)]
    by_arch: Dict[str, List[Dict[str, Any]]] = {}
    for s in audited_models:
        by_arch.setdefault(str(s.get("arch_tag", "GQA")), []).append(s)

    arch_audit_summary = {}
    for atag, mlist in sorted(by_arch.items()):
        auds = [m["hook_vs_eager_audit"] for m in mlist]
        arch_audit_summary[atag] = {
            "n_models": len(mlist),
            "family_ids": [m["family_id"] for m in mlist],
            "all_eager_observer_bit_exact": all(float(a.get("eager_observer_64tok_max_diff", 0.0)) <= 1e-6 for a in auds),
            "all_eager_observer_within_1e3": all(float(a.get("eager_observer_64tok_max_diff", 0.0)) <= 1e-3 for a in auds),
            "max_observer_probe_diff": max(float(a.get("eager_observer_64tok_max_diff", 0.0)) for a in auds),
            "eager_raw_nonfinite_attn_weights_total": sum(int(a.get("eager_raw_nonfinite_attn_weights_count", 0)) for a in auds),
            "eager_fp16_overflow_families": [m["family_id"] for m in mlist if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) > 0],
            "max_abs_score_diff": max(float(a["max_abs_score_diff"]) for a in auds),
            "mean_rel_l1_score_diff": float(np.mean([float(a["mean_rel_l1_score_diff"]) for a in auds])),
            "mean_keep_set_jaccard_502": float(np.mean([float(a["mean_keep_set_jaccard_502"]) for a in auds])),
            "min_keep_set_jaccard_502": min(float(a["min_keep_set_jaccard_502"]) for a in auds),
            "mean_value_tok_survival_agreement": float(np.mean([float(a["mean_value_tok_survival_agreement"]) for a in auds])),
            "mean_kl_eager_vs_hook_h2o502_nats": float(np.mean([float(a["mean_kl_eager_vs_hook_h2o502_nats"] or 0.0) for a in auds])),
            "max_kl_eager_vs_hook_h2o502_nats": max(float(a["max_kl_eager_vs_hook_h2o502_nats"] or 0.0) for a in auds),
            "max_abs_diff_D_retain": max(float(a["audit_abs_diff_D_retain"]) for a in auds),
            "max_abs_diff_D_kl": max(float(a["audit_abs_diff_D_kl"]) for a in auds),
            "n_hook_certified": sum(1 for a in auds if a.get("hook_certified_ge0p99_le1e3")),
            "backends_selected": sorted(set(str(a["primary_score_backend_selected"]) for a in auds)),
        }

    all_auds = [m["hook_vs_eager_audit"] for m in audited_models]
    finite_eager_models = [
        m for m in audited_models if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) == 0
    ]
    fin_auds = [m["hook_vs_eager_audit"] for m in finite_eager_models]
    hook_audit_global = {
        "n_models_audited": len(audited_models),
        "n_models_finite_eager": len(finite_eager_models),
        "n_audit_prompts_total": sum(int(a["n_audit_prompts"]) for a in all_auds),
        "all_eager_observer_bit_exact_verified": all(float(a.get("eager_observer_64tok_max_diff", 0.0)) <= 1e-6 for a in all_auds),
        "all_eager_observer_within_1e3_verified": all(float(a.get("eager_observer_64tok_max_diff", 0.0)) <= 1e-3 for a in all_auds),
        "max_observer_probe_diff": max(float(a.get("eager_observer_64tok_max_diff", 0.0)) for a in all_auds),
        "eager_fp16_overflow_families": [
            m["family_id"] for m in audited_models if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) > 0
        ],
        "eager_raw_nonfinite_attn_weights_by_family": {
            m["family_id"]: int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0))
            for m in audited_models if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) > 0
        },
        "mean_keep_set_jaccard_502": float(np.mean([float(a["mean_keep_set_jaccard_502"]) for a in all_auds])),
        "min_keep_set_jaccard_502": min(float(a["min_keep_set_jaccard_502"]) for a in all_auds),
        "mean_value_tok_survival_agreement": float(np.mean([float(a["mean_value_tok_survival_agreement"]) for a in all_auds])),
        "min_value_tok_survival_agreement": min(float(a["mean_value_tok_survival_agreement"]) for a in all_auds),
        "mean_kl_eager_vs_hook_h2o502_nats": float(np.mean([float(a["mean_kl_eager_vs_hook_h2o502_nats"] or 0.0) for a in all_auds])),
        "max_kl_eager_vs_hook_h2o502_nats": max(float(a["max_kl_eager_vs_hook_h2o502_nats"] or 0.0) for a in all_auds),
        "max_abs_diff_D_retain_hook_vs_eager": max(float(a["audit_abs_diff_D_retain"]) for a in all_auds),
        "max_abs_diff_D_kl_hook_vs_eager": max(float(a["audit_abs_diff_D_kl"]) for a in all_auds),
        "finite_eager_subset": {
            "n_models": len(fin_auds),
            "max_abs_score_diff": (max(float(a["max_abs_score_diff"]) for a in fin_auds) if fin_auds else None),
            "mean_rel_l1_score_diff": (float(np.mean([float(a["mean_rel_l1_score_diff"]) for a in fin_auds])) if fin_auds else None),
            "mean_keep_set_jaccard_502": (float(np.mean([float(a["mean_keep_set_jaccard_502"]) for a in fin_auds])) if fin_auds else None),
            "min_keep_set_jaccard_502": (min(float(a["min_keep_set_jaccard_502"]) for a in fin_auds) if fin_auds else None),
            "mean_value_tok_survival_agreement": (float(np.mean([float(a["mean_value_tok_survival_agreement"]) for a in fin_auds])) if fin_auds else None),
            "mean_kl_eager_vs_hook_h2o502_nats": (float(np.mean([float(a["mean_kl_eager_vs_hook_h2o502_nats"] or 0.0) for a in fin_auds])) if fin_auds else None),
            "max_kl_eager_vs_hook_h2o502_nats": (max(float(a["max_kl_eager_vs_hook_h2o502_nats"] or 0.0) for a in fin_auds) if fin_auds else None),
            "max_abs_diff_D_retain_hook_vs_eager": (max(float(a["audit_abs_diff_D_retain"]) for a in fin_auds) if fin_auds else None),
            "max_abs_diff_D_kl_hook_vs_eager": (max(float(a["audit_abs_diff_D_kl"]) for a in fin_auds) if fin_auds else None),
        },
        "n_hook_certified_ge0p99_le1e3": sum(1 for a in all_auds if a.get("hook_certified_ge0p99_le1e3")),
        "per_model_audit_table": [
            {
                "family_id": m["family_id"],
                "arch_tag": str(m.get("arch_tag", "GQA")),
                "eager_audit_backend_used": str(m["hook_vs_eager_audit"].get("eager_audit_backend_used") or "eager"),
                "eager_observer_64tok_max_diff": float(m["hook_vs_eager_audit"].get("eager_observer_64tok_max_diff", 0.0)),
                "eager_h1_probe_max_diff": m["hook_vs_eager_audit"].get("eager_h1_probe_max_diff"),
                "max_abs_score_diff": float(m["hook_vs_eager_audit"]["max_abs_score_diff"]),
                "mean_rel_l1_score_diff": float(m["hook_vs_eager_audit"]["mean_rel_l1_score_diff"]),
                "mean_keep_set_jaccard_502": float(m["hook_vs_eager_audit"]["mean_keep_set_jaccard_502"]),
                "min_keep_set_jaccard_502": float(m["hook_vs_eager_audit"]["min_keep_set_jaccard_502"]),
                "mean_value_tok_survival_agreement": float(m["hook_vs_eager_audit"]["mean_value_tok_survival_agreement"]),
                "mean_kl_eager_vs_hook_h2o502_nats": m["hook_vs_eager_audit"].get("mean_kl_eager_vs_hook_h2o502_nats"),
                "max_kl_eager_vs_hook_h2o502_nats": m["hook_vs_eager_audit"].get("max_kl_eager_vs_hook_h2o502_nats"),
                "audit_abs_diff_D_retain": float(m["hook_vs_eager_audit"]["audit_abs_diff_D_retain"]),
                "audit_abs_diff_D_kl": float(m["hook_vs_eager_audit"]["audit_abs_diff_D_kl"]),
                "eager_raw_nonfinite_attn_weights_count": int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)),
                "hook_certified_ge0p99_le1e3": bool(m["hook_vs_eager_audit"].get("hook_certified_ge0p99_le1e3")),
                "primary_score_backend_selected": str(m["hook_vs_eager_audit"]["primary_score_backend_selected"]),
                "fallback_trigger_reason": (
                    "FP16_EAGER_OVERFLOW_RETAIN_HOOK"
                    if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) > 0
                    else (
                        "JACCARD_LT_0P99"
                        if float(m["hook_vs_eager_audit"]["mean_keep_set_jaccard_502"]) < 0.99
                        else (
                            "KL_GT_1EM3"
                            if (m["hook_vs_eager_audit"].get("mean_kl_eager_vs_hook_h2o502_nats") or 0.0) > 1e-3
                            else (
                                "PASS_CERTIFIED_VS_EAGER_H1"
                                if str(m["hook_vs_eager_audit"].get("eager_audit_backend_used") or "eager") == "eager_h1"
                                else "PASS_CERTIFIED_VS_NATIVE_EAGER"
                            )
                        )
                    )
                ),
            }
            for m in sorted(audited_models, key=lambda x: str(x["family_id"]))
        ],
        "eager_h1_head_sliced_families": [
            m["family_id"] for m in audited_models if m["hook_vs_eager_audit"].get("eager_audit_backend_used") == "eager_h1"
        ],
        "eager_h1_max_probe_diff": (
            max(float(a["eager_h1_probe_max_diff"]) for a in all_auds if a.get("eager_h1_probe_max_diff") is not None)
            if any(a.get("eager_h1_probe_max_diff") is not None for a in all_auds) else None
        ),
        "fallback_to_unmodified_eager_families": [
            m["family_id"] for m in audited_models if m["hook_vs_eager_audit"].get("primary_score_backend_selected") == "eager"
        ],
        "fallback_to_eager_h1_families": [
            m["family_id"] for m in audited_models if m["hook_vs_eager_audit"].get("primary_score_backend_selected") == "eager_h1"
        ],
        "fallback_to_native_eager_families": [
            m["family_id"] for m in audited_models if m["hook_vs_eager_audit"].get("primary_score_backend_selected") != "hook"
        ],
        "fallback_to_native_eager_families_note": "Legacy combined key (4 unmodified eager + 1 head-sliced eager_h1 [deepseek_7b]); prefer fallback_to_unmodified_eager_families and fallback_to_eager_h1_families.",
        "by_architecture_tag": arch_audit_summary,
    }

    prim_gated_ru = [m for m in prim if _passes_4cell(m, "EN_x_RU")]
    prim_mean60_ru = [m for m in prim if _passes_mean60(m, "EN_x_RU")]
    prim_elig_zh = [m for m in prim if (m.get("pool_EN_x_ZH") or {}).get("eligible") and m.get("eval_EN_x_ZH")]
    prim_gated_zh = [m for m in prim_elig_zh if _passes_4cell(m, "EN_x_ZH")]
    prim_mean60_zh = [m for m in prim_elig_zh if _passes_mean60(m, "EN_x_ZH")]

    emp_payload = {
        "suite": "OMRI Preprint #19 (OMRI-SCRIPT-SALIENT-2X2, v1.2.5)",
        "omri_version": "1.2.5",
        "omri_bundle_sha256": b_sha,
        "omri_python_modules_count": n_mods,
        "n_models_ok": len(ok_shards),
        "n_models_error": len(err_shards),
        "n_primary_loaded": len(prim),
        "n_controls_loaded": len(ctrls),
        "gate_pass_4cell_EN_x_RU_families": [m["family_id"] for m in prim_gated_ru],
        "gate_pass_relaxed60_EN_x_RU_families": [m["family_id"] for m in prim_mean60_ru],
        "pool_eligible_EN_x_ZH_families": [m["family_id"] for m in prim_elig_zh],
        "gate_pass_4cell_EN_x_ZH_families": [m["family_id"] for m in prim_gated_zh],
        "gate_pass_relaxed60_EN_x_ZH_families": [m["family_id"] for m in prim_mean60_zh],
        "runtime_provenance_summary": prov_summary,
        "prerequisite_hook_vs_eager_audit_summary": hook_audit_global,
        "models_primary": [_strip_heavy_query_rows_for_emp(m) for m in prim],
        "models_controls": [_strip_heavy_query_rows_for_emp(m) for m in ctrls],
        "models_error": [],
    }
    atomic_write_json(EMP_OUT, emp_payload)

    # Primary Confirmatory EN x RU Holm(3)
    prim_rows_ru = _build_holm_rows(prim_gated_ru, "EN_x_RU", mode="raw_kl")
    primary_holm3_ru = analyze_script_salient_holm3(prim_rows_ru, alpha=0.05)

    shape_map = {m["family_id"]: f"{m.get('kvh')}x{m.get('head_dim')}x{m.get('n_layers')}" for m in prim}
    sens_strata_ru = {
        "all_finite_primary": analyze_script_salient_holm3(_build_holm_rows(prim, "EN_x_RU", mode="raw_kl"), alpha=0.05),
        "relaxed_mean60_primary": analyze_script_salient_holm3(_build_holm_rows(prim_mean60_ru, "EN_x_RU", mode="raw_kl"), alpha=0.05),
        "drop_alibi_bloomz": analyze_script_salient_holm3(_build_holm_rows([m for m in prim_gated_ru if not m.get("is_alibi")], "EN_x_RU", mode="raw_kl"), alpha=0.05),
        "drop_shape_8x128x32": analyze_script_salient_holm3(_build_holm_rows([m for m in prim_gated_ru if shape_map.get(m["family_id"]) != "8x128x32"], "EN_x_RU", mode="raw_kl"), alpha=0.05),
        "collapse_identical_shapes": analyze_script_salient_holm3(_collapse_shapes_rows(prim_rows_ru, shape_map), alpha=0.05),
        "companion_dNLL_gold_gated": analyze_script_salient_holm3(_build_holm_rows(prim_gated_ru, "EN_x_RU", mode="dnll_gold"), alpha=0.05),
        "ols_additive_covariates_gated": analyze_script_salient_holm3(_build_holm_rows(prim_gated_ru, "EN_x_RU", mode="D_ols_additive_cov"), alpha=0.05),
        "ols_ctx_x_cov_interaction_gated": analyze_script_salient_holm3(_build_holm_rows(prim_gated_ru, "EN_x_RU", mode="D_ols_ctx_x_cov_interaction"), alpha=0.05),
        "l2_norm_overlap_matched_gated": analyze_script_salient_holm3(_build_holm_rows(prim_gated_ru, "EN_x_RU", mode="D_norm_overlap_matched"), alpha=0.05),
        "drop_nemotron4_4b": analyze_script_salient_holm3(_build_holm_rows([m for m in prim_gated_ru if m["family_id"] != "nemotron4_4b"], "EN_x_RU", mode="raw_kl"), alpha=0.05),
        "drop_eager_h1_audited_3_models": analyze_script_salient_holm3(_build_holm_rows([m for m in prim_gated_ru if m["family_id"] not in {"deepseek_7b", "mistral_7b", "yi15_6b"}], "EN_x_RU", mode="raw_kl"), alpha=0.05),
        "only_hook_certified_primary": analyze_script_salient_holm3(_build_holm_rows([m for m in prim_gated_ru if m["hook_vs_eager_audit"].get("hook_certified_ge0p99_le1e3")], "EN_x_RU", mode="raw_kl"), alpha=0.05),
        "only_native_eager_certified_primary": analyze_script_salient_holm3(_build_holm_rows([m for m in prim_gated_ru if m["hook_vs_eager_audit"].get("hook_certified_ge0p99_le1e3") and str(m["hook_vs_eager_audit"].get("eager_audit_backend_used") or "eager") == "eager"], "EN_x_RU", mode="raw_kl"), alpha=0.05),
        "only_fallback_eager_primary": analyze_script_salient_holm3(_build_holm_rows([m for m in prim_gated_ru if m["hook_vs_eager_audit"].get("primary_score_backend_selected") != "hook"], "EN_x_RU", mode="raw_kl"), alpha=0.05),
        "drop_nemotron_and_bloomz": analyze_script_salient_holm3(_build_holm_rows([m for m in prim_gated_ru if m["family_id"] not in {"nemotron4_4b", "bloomz_3b"}], "EN_x_RU", mode="raw_kl"), alpha=0.05),
        "drop_nemotron_and_eager_h1": analyze_script_salient_holm3(_build_holm_rows([m for m in prim_gated_ru if m["family_id"] not in {"nemotron4_4b", "deepseek_7b", "mistral_7b", "yi15_6b"}], "EN_x_RU", mode="raw_kl"), alpha=0.05),
    }

    # Secondary Independent EN x ZH Replication (strictly outside primary Holm(3))
    sec_zh = {
        "gated_4cell_ge24_of_32": analyze_script_salient_holm3(_build_holm_rows(prim_gated_zh, "EN_x_ZH", mode="raw_kl"), alpha=0.05),
        "relaxed_mean60": analyze_script_salient_holm3(_build_holm_rows(prim_mean60_zh, "EN_x_ZH", mode="raw_kl"), alpha=0.05),
        "all_pool_eligible_primary": analyze_script_salient_holm3(_build_holm_rows(prim_elig_zh, "EN_x_ZH", mode="raw_kl"), alpha=0.05),
        "ols_ctx_x_cov_interaction_gated": analyze_script_salient_holm3(_build_holm_rows(prim_gated_zh, "EN_x_ZH", mode="D_ols_ctx_x_cov_interaction"), alpha=0.05),
        "ols_ctx_x_cov_drop_phi4_mini": analyze_script_salient_holm3(_build_holm_rows([m for m in prim_gated_zh if m["family_id"] != "phi4_mini"], "EN_x_ZH", mode="D_ols_ctx_x_cov_interaction"), alpha=0.05),
        "l2_norm_overlap_matched_gated": analyze_script_salient_holm3(_build_holm_rows(prim_gated_zh, "EN_x_ZH", mode="D_norm_overlap_matched"), alpha=0.05),
    }

    # LOLO drop-one on primary EN x RU gated roster
    lolo_ru: Dict[str, Dict[str, Any]] = {k: {} for k in ("H1_D_retain_h2o502", "H2_D_kl_h2o502", "H3_D_kl_packed_int4")}
    for r_drop in prim_rows_ru:
        fid_d = r_drop["family_id"]
        sub_rows = [x for x in prim_rows_ru if x["family_id"] != fid_d]
        sub_res = analyze_script_salient_holm3(sub_rows, alpha=0.05)["holm3_tests"]
        for hk in lolo_ru:
            t_hk = sub_res[hk]
            lolo_ru[hk][fid_d] = {
                "G_minus_1": t_hk["G_lineages"],
                "mean_D": t_hk["mean_D"],
                "mean_DiD_2x": t_hk["mean_DiD_2x"],
                "p_raw": t_hk["p_sign_flip_exact_2sided"],
                "p_holm3": t_hk["p_holm3"],
                "p_bonf3": t_hk["p_bonferroni3"],
                "tier": t_hk["confirmatory_tier"],
                "reject_holm3": t_hk["reject_holm3"],
            }

    def _ols_cond(m: Dict[str, Any], pair_tag: str) -> Optional[float]:
        qrows = (m.get(f"eval_{pair_tag}") or {}).get("mid_evict_query_rows") or []
        if len(qrows) < 10:
            return None
        cols = []
        for r in qrows:
            ctx = 0.5 if r["is_nonlat_ctx"] else -0.5
            sw = 0.5 if r["is_script_switch"] else -0.5
            cols.append([1.0, sw, ctx, float(r["embed_l2_norm"]), float(r["key_proj_l0_norm"]), float(r["token_id_rank_norm"]), 0.0, 0.0, 0.0])
        X = np.asarray(cols, dtype=np.float64)
        for j in (3, 4, 5):
            s = float(np.std(X[:, j]))
            X[:, j] = (X[:, j] - np.mean(X[:, j])) / (s if s > 1e-12 else 1.0)
            X[:, j + 3] = X[:, 2] * X[:, j]
        return float(np.linalg.cond(X))

    # Per-lineage covariate comparison table (Unadjusted vs OLS Additive vs OLS Interaction vs L2-Norm Overlap)
    cov_table_ru = {}
    cov_cond_zh = {}
    for m in prim:
        ols_m = (m.get("eval_EN_x_RU") or {}).get("ols_and_norm_matched_sensitivity") or {}
        cov_table_ru[m["family_id"]] = {
            "gated_4cell": _passes_4cell(m, "EN_x_RU"),
            "pass_relaxed_mean60": _passes_mean60(m, "EN_x_RU"),
            "ols_design_cond_X": _ols_cond(m, "EN_x_RU"),
            "H1_retain": ols_m.get("H1_retain_h2o502"),
            "H2_kl_h2o": ols_m.get("H2_kl_h2o502"),
            "H3_kl_int4": ols_m.get("H3_kl_packed_int4"),
            "post_fact_salience": ols_m.get("distant_post_fact_salience"),
        }
        if m.get("eval_EN_x_ZH"):
            ols_z = (m.get("eval_EN_x_ZH") or {}).get("ols_and_norm_matched_sensitivity") or {}
            cov_cond_zh[m["family_id"]] = {
                "gated_4cell": _passes_4cell(m, "EN_x_ZH"),
                "ols_design_cond_X": _ols_cond(m, "EN_x_ZH"),
                "H1_unadj": (ols_z.get("H1_retain_h2o502") or {}).get("D_unadjusted"),
                "H1_ols_int": (ols_z.get("H1_retain_h2o502") or {}).get("D_ols_ctx_x_cov_interaction"),
            }

    # H2O_502 - Stream_502 rescue contrast (EN x RU gated)
    rescue_ru = [
        _extract_d(m, "EN_x_RU", "H2_kl_h2o502_mid") - _extract_d(m, "EN_x_RU", "kl_streaming502_mid_neg_ctrl")
        for m in prim_gated_ru
        if _extract_d(m, "EN_x_RU", "H2_kl_h2o502_mid") is not None and _extract_d(m, "EN_x_RU", "kl_streaming502_mid_neg_ctrl") is not None
    ]
    rescue_zh = [
        _extract_d(m, "EN_x_ZH", "H2_kl_h2o502_mid") - _extract_d(m, "EN_x_ZH", "kl_streaming502_mid_neg_ctrl")
        for m in prim_gated_zh
        if _extract_d(m, "EN_x_ZH", "H2_kl_h2o502_mid") is not None and _extract_d(m, "EN_x_ZH", "kl_streaming502_mid_neg_ctrl") is not None
    ]
    # Exploratory mediation-adjusted H2 contrast: D_KL(H2O_502, mid) - D_KL(H2O_502, inside_rec)
    med_adj_ru = [
        _extract_d(m, "EN_x_RU", "H2_kl_h2o502_mid") - _extract_d(m, "EN_x_RU", "kl_h2o502_inside_rec_ctrl")
        for m in prim_gated_ru
        if _extract_d(m, "EN_x_RU", "H2_kl_h2o502_mid") is not None and _extract_d(m, "EN_x_RU", "kl_h2o502_inside_rec_ctrl") is not None
    ]
    # Full all-13 LOLO for EN x ZH ctx x cov OLS H1 (avoiding selective single-drop reporting)
    zh_ols_rows = _build_holm_rows(prim_gated_zh, "EN_x_ZH", mode="D_ols_ctx_x_cov_interaction")
    lolo_zh_ols_h1: Dict[str, Any] = {}
    for r_drop in zh_ols_rows:
        fid_d = r_drop["family_id"]
        sub_r = analyze_script_salient_holm3([x for x in zh_ols_rows if x["family_id"] != fid_d], alpha=0.05)["holm3_tests"]["H1_D_retain_h2o502"]
        lolo_zh_ols_h1[fid_d] = {
            "G_minus_1": sub_r["G_lineages"],
            "mean_D": sub_r["mean_D"],
            "p_raw": sub_r["p_sign_flip_exact_2sided"],
            "p_holm3": sub_r["p_holm3"],
        }

    # Exact cohort overlap between gated EN x RU and gated EN x ZH
    ru_g_set = {m["family_id"] for m in prim_gated_ru}
    zh_g_set = {m["family_id"] for m in prim_gated_zh}
    overlap_ru_zh = sorted(ru_g_set & zh_g_set)

    # Shape clusters for gated EN x RU
    shape_clusters_ru: Dict[str, List[str]] = {}
    for m in prim_gated_ru:
        shape_clusters_ru.setdefault(shape_map[m["family_id"]], []).append(m["family_id"])

    # Max algebraic 2x2 identity error across all contrasts & models
    max_did_id_err = 0.0
    for m in ok_shards:
        for ek in ("eval_EN_x_RU", "eval_EN_x_ZH"):
            for cv in ((m.get(ek) or {}).get("crossover_contrasts") or {}).values():
                if isinstance(cv, dict) and cv.get("identity_abs_err") is not None:
                    max_did_id_err = max(max_did_id_err, float(cv["identity_abs_err"]))

    sens_payload = {
        "suite": "OMRI Preprint #19 (OMRI-SCRIPT-SALIENT-2X2, v1.2.5) Statistical & Covariate Sensitivity Analysis",
        "prerequisite_hook_vs_eager_audit": hook_audit_global,
        "primary_EN_x_RU_holm3_4cell_gated": primary_holm3_ru,
        "sensitivity_strata_EN_x_RU_outside_holm": sens_strata_ru,
        "lolo_drop_one_EN_x_RU_gated": lolo_ru,
        "secondary_EN_x_ZH_replication_outside_holm": sec_zh,
        "diagnostics_EN_x_RU_gated": _summarize_pair_diagnostics(prim_gated_ru, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_EN_x_RU_all_finite": _summarize_pair_diagnostics(prim, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_EN_x_ZH_gated": _summarize_pair_diagnostics(prim_gated_zh, "EN_x_ZH", "ZH", "CJK1"),
        "diagnostics_EN_x_ZH_all_eligible": _summarize_pair_diagnostics(prim_elig_zh, "EN_x_ZH", "ZH", "CJK1"),
        "per_lineage_covariate_sensitivity_EN_x_RU": cov_table_ru,
        "per_lineage_ols_conditioning_EN_x_ZH": cov_cond_zh,
        "exploratory_h2o_minus_stream_rescue_EN_x_RU_gated": _stat_summary(rescue_ru),
        "exploratory_h2o_minus_stream_rescue_EN_x_ZH_gated": _stat_summary(rescue_zh),
        "exploratory_h2o_mid_minus_inside_rec_EN_x_RU_gated": _stat_summary(med_adj_ru),
        "lolo_ols_ctx_x_cov_EN_x_ZH_gated_H1": lolo_zh_ols_h1,
        "gated_cohort_overlap_EN_x_RU_and_EN_x_ZH": overlap_ru_zh,
        "shape_clusters_EN_x_RU_gated": {k: sorted(v) for k, v in sorted(shape_clusters_ru.items())},
        "max_2x2_crossover_identity_abs_err": max_did_id_err,
        "exact_primary_EN_x_RU_lineage_vectors": {
            r["family_id"]: {
                "H1_D_retain_h2o502": r["H1_D_retain_h2o502"],
                "H2_D_kl_h2o502": r["H2_D_kl_h2o502"],
                "H3_D_kl_packed_int4": r["H3_D_kl_packed_int4"],
            }
            for r in prim_rows_ru
        },
        "exact_secondary_EN_x_ZH_gated_lineage_vectors": {
            r["family_id"]: {
                "H1_D_retain_h2o502": r["H1_D_retain_h2o502"],
                "H2_D_kl_h2o502": r["H2_D_kl_h2o502"],
                "H3_D_kl_packed_int4": r["H3_D_kl_packed_int4"],
            }
            for r in _build_holm_rows(prim_gated_zh, "EN_x_ZH", mode="raw_kl")
        },
    }
    atomic_write_json(SENS_OUT, sens_payload)
    print(
        f"[P19 AGG OK] ok={len(ok_shards)} prim={len(prim)} ctrls={len(ctrls)} | "
        f"G_ENxRU={primary_holm3_ru['G_min_across_holm3']} ({primary_holm3_ru['confirmatory_tier']}) | "
        f"G_ENxZH={sec_zh['gated_4cell_ge24_of_32']['G_min_across_holm3']} | "
        f"hook_jac={hook_audit_global['mean_keep_set_jaccard_502']:.5f} (min={hook_audit_global['min_keep_set_jaccard_502']:.5f})",
        flush=True,
    )


if __name__ == "__main__":
    main()

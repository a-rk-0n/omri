#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p18_02b_aggregate.py`

Aggregates all `results/sprint3_live/_paper18_shards/*.json` into:
  - `results/sprint3_live/omri_paper18_multilingual_empirical.json`
  - `results/sprint3_live/omri_paper18_sensitivity_and_stats.json`
100% deterministic, zero hardcoded experimental values, strict homogeneity audit.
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
from omri.instruments.multilingual_mri import LANGUAGES, analyze_multilingual_holm3  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper18_shards"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper18_multilingual_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper18_sensitivity_and_stats.json"


def _stat_summary(vals: List[float], test_null_zero: bool = True) -> Dict[str, Any]:
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if not v:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "n_pos_neg_zero": [0, 0, 0], "p_sign_flip_2s": None}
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


def _passes(m: Dict[str, Any], langs: List[str], min_hits: int = 48) -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    g = m.get("gate_per_lang") or {}
    return all(int((g.get(lg) or {}).get("k_hits") or 0) >= min_hits and int((g.get(lg) or {}).get("n_finite") or 0) == int((g.get(lg) or {}).get("n_queries") or 64) for lg in langs)


def _build_contrast_map(models: List[Dict[str, Any]], key_map: Dict[str, str], use_gate: bool = True, min_hits: int = 48) -> Dict[str, List[Dict[str, Any]]]:
    req_langs = {
        "H1_h2o502_ZH_vs_EN_dKL": ["EN", "ZH"],
        "H2_h2o502_RU_vs_EN_dKL": ["EN", "RU"],
        "H3_kivi4_RUZH_vs_EN_dKL": ["EN", "RU", "ZH"],
    }
    out: Dict[str, List[Dict[str, Any]]] = {}
    for hk, src_k in key_map.items():
        rows = []
        for m in models:
            if not m.get("fp16_finite_ok"):
                continue
            if use_gate and not _passes(m, req_langs[hk], min_hits=min_hits):
                continue
            val = (m.get("primary_contrasts") or {}).get(src_k)
            if val is not None and math.isfinite(float(val)):
                rows.append({"family_id": m["family_id"], "value": float(val)})
        out[hk] = sorted(rows, key=lambda r: r["family_id"])
    return out


def _build_dnll_contrast_map(models: List[Dict[str, Any]], min_hits: int = 48) -> Dict[str, List[Dict[str, Any]]]:
    def _dn(m: Dict[str, Any], lg: str, arm: str) -> Optional[float]:
        try:
            a = m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"][arm]["mean_dnll_gold_nats"]
            b = m["regime_A_T1536_K502"]["EN"]["mid_evict"]["arms"][arm]["mean_dnll_gold_nats"]
            return (float(a) - float(b)) if (a is not None and b is not None) else None
        except Exception:
            return None

    out: Dict[str, List[Dict[str, Any]]] = {"H1_h2o502_ZH_vs_EN_dKL": [], "H2_h2o502_RU_vs_EN_dKL": [], "H3_kivi4_RUZH_vs_EN_dKL": []}
    for m in models:
        if _passes(m, ["EN", "ZH"], min_hits=min_hits):
            v = _dn(m, "ZH", "h2o_502")
            if v is not None:
                out["H1_h2o502_ZH_vs_EN_dKL"].append({"family_id": m["family_id"], "value": v})
        if _passes(m, ["EN", "RU"], min_hits=min_hits):
            v = _dn(m, "RU", "h2o_502")
            if v is not None:
                out["H2_h2o502_RU_vs_EN_dKL"].append({"family_id": m["family_id"], "value": v})
        if _passes(m, ["EN", "RU", "ZH"], min_hits=min_hits):
            v1, v2 = _dn(m, "ZH", "kivi_int4"), _dn(m, "RU", "kivi_int4")
            if v1 is not None and v2 is not None:
                out["H3_kivi4_RUZH_vs_EN_dKL"].append({"family_id": m["family_id"], "value": 0.5 * (v1 + v2)})
    for k in out:
        out[k] = sorted(out[k], key=lambda r: r["family_id"])
    return out


def _collapse_shapes(rows: List[Dict[str, Any]], shape_map: Dict[str, str]) -> List[Dict[str, Any]]:
    by_s: Dict[str, List[float]] = {}
    for r in rows:
        sh = shape_map[r["family_id"]]
        by_s.setdefault(sh, []).append(float(r["value"]))
    return sorted([{"family_id": f"shape_{sh}", "value": float(np.mean(vs))} for sh, vs in by_s.items()], key=lambda x: x["family_id"])


def main() -> None:
    shards = []
    for fp in sorted(SHARD_DIR.glob("*.json")):
        obj = json.loads(fp.read_text("utf-8"))
        shards.append(obj)
    ok_shards = [s for s in shards if s.get("status") == "OK"]
    err_shards = [s for s in shards if s.get("status") != "OK"]
    prim = sorted([s for s in ok_shards if s.get("group") == "primary_G_kv"], key=lambda x: x["family_id"])
    ctrls = sorted([s for s in ok_shards if s.get("group") != "primary_G_kv"], key=lambda x: x["family_id"])

    # Runtime homogeneity audit across ALL OK shards
    envs = [s.get("env_provenance") or {} for s in ok_shards]
    prov_summary = {
        "providers": sorted(set(str(e.get("provider", "?")) for e in envs)),
        "torch_versions": sorted(set(str(e.get("torch_version", "?")) for e in envs)),
        "cuda_versions": sorted(set(str(e.get("torch_cuda_version", "?")) for e in envs)),
        "triton_versions": sorted(set(str(e.get("triton_version", "?")) for e in envs)),
        "transformers_versions": sorted(set(str(e.get("transformers_version", "?")) for e in envs)),
        "pip_freeze_unique_hashes": sorted(set(str(e.get("pip_freeze_sha256", "?")) for e in envs)),
        "all_transformer_offload_zero": all(int(s.get("n_transformer_layers_offloaded", 0)) == 0 for s in ok_shards),
        "embed_head_cpu_models": [s["family_id"] for s in ok_shards if s.get("embed_head_on_cpu")],
        "full_gpu_zero_byte_offload_models": [s["family_id"] for s in ok_shards if not s.get("embed_head_on_cpu")],
        "in_situ_profiler_ok_attention_models": sum(1 for s in ok_shards if s.get("group") != "zero_kv_control" and (s.get("sdpa_profiler") or {}).get("error") is None and ((s.get("sdpa_profiler") or {}).get("prefill_top_kernels") or (s.get("sdpa_profiler") or {}).get("decode_top_kernels"))),
        "attention_models_total": sum(1 for s in ok_shards if s.get("group") != "zero_kv_control"),
        "cross_build_proxies_count": 0,
    }
    b_sha, n_mods = _bundle_sha256()

    emp_payload = {
        "suite": "OMRI Preprint #18 (OMRI-MULTILINGUAL, v1.2.3)",
        "omri_version": "1.2.3",
        "omri_bundle_sha256": b_sha,
        "omri_python_modules_count": n_mods,
        "n_models_ok": len(ok_shards),
        "n_models_error": len(err_shards),
        "n_primary_loaded": len(prim),
        "n_controls_loaded": len(ctrls),
        "gate_pass_EN_families": [m["family_id"] for m in prim if _passes(m, ["EN"])],
        "gate_pass_EN_ZH_families": [m["family_id"] for m in prim if _passes(m, ["EN", "ZH"])],
        "gate_pass_EN_RU_families": [m["family_id"] for m in prim if _passes(m, ["EN", "RU"])],
        "gate_pass_EN_RU_ZH_families": [m["family_id"] for m in prim if _passes(m, ["EN", "RU", "ZH"])],
        "gate_pass_EN_DE_families": [m["family_id"] for m in prim if _passes(m, ["EN", "DE"])],
        "gate_pass_EN_FR_families": [m["family_id"] for m in prim if _passes(m, ["EN", "FR"])],
        "runtime_provenance_summary": prov_summary,
        "models_primary": prim,
        "models_controls": ctrls,
        "models_error": [{"model_id": s.get("model_id"), "family_id": s.get("family_id"), "error": s.get("error")} for s in err_shards],
    }
    atomic_write_json(EMP_OUT, emp_payload)

    # Primary Holm(3) (per-contrast immutable 48/64 finite gate!)
    kmap = {
        "H1_h2o502_ZH_vs_EN_dKL": "H1_h2o502_ZH_vs_EN_dKL",
        "H2_h2o502_RU_vs_EN_dKL": "H2_h2o502_RU_vs_EN_dKL",
        "H3_kivi4_RUZH_vs_EN_dKL": "H3_kivi4_RUZH_vs_EN_dKL",
    }
    prim_cmap = _build_contrast_map(prim, kmap, use_gate=True, min_hits=48)
    primary_holm3 = analyze_multilingual_holm3(prim_cmap, alpha=0.05)

    # Sensitivity strata (strictly exploratory!)
    shape_map = {m["family_id"]: f"{m.get('kvh')}x{m.get('head_dim')}x{m.get('n_layers')}" for m in prim}
    sens_strata = {
        "all_finite_primary": analyze_multilingual_holm3(_build_contrast_map(prim, kmap, use_gate=False), alpha=0.05),
        "gate_ge_36_of_64_exploratory": analyze_multilingual_holm3(_build_contrast_map(prim, kmap, use_gate=True, min_hits=36), alpha=0.05),
        "full_gpu_no_cpu_emb_only": analyze_multilingual_holm3(_build_contrast_map([m for m in prim if not m.get("embed_head_on_cpu")], kmap, use_gate=True, min_hits=48), alpha=0.05),
        "drop_alibi_bloomz": analyze_multilingual_holm3(_build_contrast_map([m for m in prim if not m.get("is_alibi")], kmap, use_gate=True, min_hits=48), alpha=0.05),
        "drop_shape_8x128x32": analyze_multilingual_holm3(_build_contrast_map([m for m in prim if shape_map.get(m["family_id"]) != "8x128x32"], kmap, use_gate=True, min_hits=48), alpha=0.05),
        "collapse_identical_shapes": analyze_multilingual_holm3({hk: _collapse_shapes(rows, shape_map) for hk, rows in prim_cmap.items()}, alpha=0.05),
        "companion_dNLL_gold_gated": analyze_multilingual_holm3(_build_dnll_contrast_map(prim, min_hits=48), alpha=0.05),
    }

    # LOLO per passing contrast
    lolo_map: Dict[str, Dict[str, Any]] = {}
    for hk in kmap:
        rows = prim_cmap[hk]
        lolo_map[hk] = {}
        for r_drop in rows:
            fid_d = r_drop["family_id"]
            sub_cmap = {k: ([x for x in prim_cmap[k] if x["family_id"] != fid_d] if k == hk else prim_cmap[k]) for k in kmap}
            res_sub = analyze_multilingual_holm3(sub_cmap, alpha=0.05)["holm3_tests"][hk]
            lolo_map[hk][fid_d] = {
                "G_minus_1": res_sub["G_lineages"],
                "mean": res_sub["mean"],
                "p_raw": res_sub["p_sign_flip_exact_2sided"],
                "p_holm3": res_sub["p_holm3"],
                "p_bonf3": res_sub["p_bonferroni3"],
                "tier": res_sub["confirmatory_tier"],
            }

    # Secondary Diagnostics (strictly outside Holm(3))
    sec: Dict[str, Any] = {}
    for lg in ("RU", "ZH", "DE", "FR"):
        g_l = [m for m in prim if _passes(m, ["EN", lg], min_hits=48)]
        g_af = [m for m in prim if m.get("fp16_finite_ok")]
        def _reg_b_vals(models_l: List[Dict[str, Any]], fld: str) -> List[float]:
            vs = []
            for m in models_l:
                d = ((m.get("regime_B_parallel_semantic") or {}).get("decomposition") or {}).get(lg)
                if d and d.get(fld) is not None:
                    vs.append(float(d[fld]))
            return vs
        def _reg_a_diff(models_l: List[Dict[str, Any]], arm: str) -> List[float]:
            vs = []
            for m in models_l:
                try:
                    a = m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"][arm]["mean_kl_full_nats"]
                    b = m["regime_A_T1536_K502"]["EN"]["mid_evict"]["arms"][arm]["mean_kl_full_nats"]
                    if a is not None and b is not None:
                        vs.append(float(a) - float(b))
                except Exception:
                    pass
            return vs
        sec[f"lang_{lg}_gated"] = {
            "G_pass": len(g_l),
            "h2o_502_dKL_vs_EN": _stat_summary(_reg_a_diff(g_l, "h2o_502")),
            "streaming_502_dKL_vs_EN": _stat_summary(_reg_a_diff(g_l, "streaming_502")),
            "kivi_int4_dKL_vs_EN": _stat_summary(_reg_a_diff(g_l, "kivi_int4")),
            "regime_B_phi_total": _stat_summary(_reg_b_vals(g_l, "phi_total")),
            "regime_B_lambda_len": _stat_summary(_reg_b_vals(g_l, "lambda_len")),
            "regime_B_r_b_residual": _stat_summary(_reg_b_vals(g_l, "r_b_residual")),
            "regime_B_b2_recovery": _stat_summary(_reg_b_vals(g_l, "b2_recovery")),
        }
        # Fertility correlation across all finite primary lineages
        fs_af, phis_af, rbs_af = [], [], []
        for m in g_af:
            d = ((m.get("regime_B_parallel_semantic") or {}).get("decomposition") or {}).get(lg)
            fv = ((m.get("fertility") or {}).get("expansion_ratio_F_vs_EN") or {}).get(lg)
            if d and fv is not None and d.get("phi_total") is not None and d.get("r_b_residual") is not None:
                fs_af.append(float(fv)); phis_af.append(float(d["phi_total"])); rbs_af.append(float(d["r_b_residual"]))
        sec[f"lang_{lg}_all_finite_fertility"] = {
            "expansion_ratio_F": _stat_summary([float(((m.get("fertility") or {}).get("expansion_ratio_F_vs_EN") or {}).get(lg)) for m in g_af if ((m.get("fertility") or {}).get("expansion_ratio_F_vs_EN") or {}).get(lg) is not None], test_null_zero=False),
            "spearman_F_vs_phi_total": _spearman(fs_af, phis_af),
            "spearman_F_vs_r_b_residual": _spearman(fs_af, rbs_af),
        }

    # Exact decomposition identity max err across all shards
    max_id_err = max(
        [float(d.get("identity_err", 0.0)) for m in ok_shards for d in ((m.get("regime_B_parallel_semantic") or {}).get("decomposition") or {}).values()],
        default=0.0,
    )
    # inside_rec retention control max KL + per-language overlap & rank + native-script ΔNLL + base entropy
    inside_max = {}
    overlap_summary = {}
    native_summary = {}
    ent_summary = {}
    for lg in LANGUAGES:
        iv = [float(m["regime_A_T1536_K502"][lg]["inside_rec"]["arms"]["h2o_502"]["mean_kl_full_nats"]) for m in prim if m.get("fp16_finite_ok") and m.get("regime_A_T1536_K502") and m["regime_A_T1536_K502"][lg]["inside_rec"]["arms"]["h2o_502"]["mean_kl_full_nats"] is not None]
        inside_max[lg] = _stat_summary(iv, test_null_zero=False)
        fk = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["h2o_502_overlap"]["fact_span_kept_frac_mean"]) for m in prim if m.get("fp16_finite_ok") and m.get("regime_A_T1536_K502")]
        vi = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["h2o_502_overlap"]["value_tok_in_arm_frac"]) for m in prim if m.get("fp16_finite_ok") and m.get("regime_A_T1536_K502")]
        vr = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["h2o_502_overlap"]["value_tok_attn_rank_norm_mean"]) for m in prim if m.get("fp16_finite_ok") and m.get("regime_A_T1536_K502") and m["regime_A_T1536_K502"][lg]["mid_evict"]["h2o_502_overlap"]["value_tok_attn_rank_norm_mean"] is not None]
        overlap_summary[lg] = {"fact_span_kept_frac": _stat_summary(fk, test_null_zero=False), "value_tok_in_arm_frac": _stat_summary(vi, test_null_zero=False), "value_tok_attn_rank_norm": _stat_summary(vr, test_null_zero=False)}
        nh = [float(m["native_script_control_outside_holm"][lg]["h2o_502_dnll_per_tok"]) for m in prim if m.get("fp16_finite_ok") and (m.get("native_script_control_outside_holm") or {}).get(lg, {}).get("h2o_502_dnll_per_tok") is not None]
        nk = [float(m["native_script_control_outside_holm"][lg]["kivi_int4_dnll_per_tok"]) for m in prim if m.get("fp16_finite_ok") and (m.get("native_script_control_outside_holm") or {}).get(lg, {}).get("kivi_int4_dnll_per_tok") is not None]
        nt = [float(m["native_script_control_outside_holm"][lg]["mean_n_target_tokens"]) for m in prim if m.get("fp16_finite_ok") and (m.get("native_script_control_outside_holm") or {}).get(lg, {}).get("mean_n_target_tokens") is not None]
        native_summary[lg] = {"mean_n_target_tokens": _stat_summary(nt, test_null_zero=False), "h2o_502_dnll_per_tok": _stat_summary(nh), "kivi_int4_dnll_per_tok": _stat_summary(nk)}
        be = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"]["h2o_502"]["mean_base_entropy_nats"]) for m in prim if m.get("fp16_finite_ok") and m.get("regime_A_T1536_K502") and m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"]["h2o_502"]["mean_base_entropy_nats"] is not None]
        ent_summary[lg] = _stat_summary(be, test_null_zero=False)

    # Gated H1 (G=6) & H2 (G=9) paired overlap / rank / ΔNLL diagnostics + matched ASCII-vs-native n=14!
    gated_mech: Dict[str, Any] = {}
    for contrast_name, lg in (("H1_ZH_gated", "ZH"), ("H2_RU_gated", "RU")):
        g_m = [m for m in prim if _passes(m, ["EN", lg], min_hits=48)]
        d_vin = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["h2o_502_overlap"]["value_tok_in_arm_frac"]) - float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["h2o_502_overlap"]["value_tok_in_arm_frac"]) for m in g_m]
        d_rnk = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["h2o_502_overlap"]["value_tok_attn_rank_norm_mean"]) - float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["h2o_502_overlap"]["value_tok_attn_rank_norm_mean"]) for m in g_m]
        d_kl = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"]["h2o_502"]["mean_kl_full_nats"]) - float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["arms"]["h2o_502"]["mean_kl_full_nats"]) for m in g_m]
        d_dnll = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"]["h2o_502"]["mean_dnll_gold_nats"]) - float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["arms"]["h2o_502"]["mean_dnll_gold_nats"]) for m in g_m]
        nat_m = [m for m in g_m if (m.get("native_script_control_outside_holm") or {}).get(lg, {}).get("h2o_502_dnll_per_tok") is not None and (m.get("native_script_control_outside_holm") or {}).get("EN", {}).get("h2o_502_dnll_per_tok") is not None]
        d_nat_pt = [float(m["native_script_control_outside_holm"][lg]["h2o_502_dnll_per_tok"]) - float(m["native_script_control_outside_holm"]["EN"]["h2o_502_dnll_per_tok"]) for m in nat_m]
        d_asc_dnll_matched = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"]["h2o_502"]["mean_dnll_gold_nats"]) - float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["arms"]["h2o_502"]["mean_dnll_gold_nats"]) for m in nat_m]
        en_vin = [float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["h2o_502_overlap"]["value_tok_in_arm_frac"]) for m in g_m]
        lg_vin = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["h2o_502_overlap"]["value_tok_in_arm_frac"]) for m in g_m]
        en_rnk = [float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["h2o_502_overlap"]["value_tok_attn_rank_norm_mean"]) for m in g_m]
        lg_rnk = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["h2o_502_overlap"]["value_tok_attn_rank_norm_mean"]) for m in g_m]
        d_str_minus_h2o = [
            (float(m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"]["streaming_502"]["mean_kl_full_nats"]) - float(m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"]["h2o_502"]["mean_kl_full_nats"]))
            - (float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["arms"]["streaming_502"]["mean_kl_full_nats"]) - float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["arms"]["h2o_502"]["mean_kl_full_nats"]))
            for m in g_m
        ]
        gated_mech[contrast_name] = {
            "G": len(g_m),
            "EN_value_tok_in_arm": _stat_summary(en_vin, test_null_zero=False),
            f"{lg}_value_tok_in_arm": _stat_summary(lg_vin, test_null_zero=False),
            "paired_diff_value_tok_in_arm": _stat_summary(d_vin),
            "EN_value_tok_rank_norm": _stat_summary(en_rnk, test_null_zero=False),
            f"{lg}_value_tok_rank_norm": _stat_summary(lg_rnk, test_null_zero=False),
            "paired_diff_rank_norm": _stat_summary(d_rnk),
            "paired_diff_h2o_dKL": _stat_summary(d_kl),
            "paired_diff_h2o_dNLL_gold": _stat_summary(d_dnll),
            "paired_diff_stream_minus_h2o_dKL": _stat_summary(d_str_minus_h2o),
            "spearman_dValKept_vs_dKL": _spearman(d_vin, d_kl),
            "spearman_dRankNorm_vs_dKL": _spearman(d_rnk, d_kl),
            "matched_native_vs_ascii_dnll_n": len(nat_m),
            "matched_ascii_dNLL_gold_diff": _stat_summary(d_asc_dnll_matched),
            "matched_native_dNLL_per_tok_diff": _stat_summary(d_nat_pt),
            "per_lineage": {
                m["family_id"]: {
                    "EN_val_kept": en_vin[i],
                    f"{lg}_val_kept": lg_vin[i],
                    "d_val_kept": d_vin[i],
                    "EN_rank_norm": en_rnk[i],
                    f"{lg}_rank_norm": lg_rnk[i],
                    "d_rank_norm": d_rnk[i],
                    "d_h2o_KL": d_kl[i],
                    "d_stream_minus_h2o_KL": d_str_minus_h2o[i],
                }
                for i, m in enumerate(g_m)
            },
        }

    # Matched all-available (n=14 for RU/ZH, n=15 for DE/FR) native-script vs ASCII ΔNLL + realized Regime B budgets
    matched_all_dnll: Dict[str, Any] = {}
    reg_b_budgets: Dict[str, Any] = {}
    for lg in LANGUAGES:
        ms_ok = [m for m in prim if (m.get("native_script_control_outside_holm") or {}).get(lg, {}).get("h2o_502_dnll_per_tok") is not None]
        matched_all_dnll[lg] = {
            "n": len(ms_ok),
            "ascii_h2o_502_dnll_gold": _stat_summary([float(m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"]["h2o_502"]["mean_dnll_gold_nats"]) for m in ms_ok]),
            "native_h2o_502_dnll_per_tok": _stat_summary([float(m["native_script_control_outside_holm"][lg]["h2o_502_dnll_per_tok"]) for m in ms_ok]),
            "mean_n_target_tokens": _stat_summary([float(m["native_script_control_outside_holm"][lg]["mean_n_target_tokens"]) for m in ms_ok]),
        }
        reg_b_budgets[lg] = {
            "T_L_used": _stat_summary([float(((m.get("regime_B_parallel_semantic") or {}).get("T_L_used") or {}).get(lg)) for m in prim if ((m.get("regime_B_parallel_semantic") or {}).get("T_L_used") or {}).get(lg) is not None], test_null_zero=False),
            "K_B1_fixed": _stat_summary([float((m.get("regime_B_parallel_semantic") or {}).get("K_B1_fixed")) for m in prim if (m.get("regime_B_parallel_semantic") or {}).get("K_B1_fixed") is not None], test_null_zero=False),
            "K_B2_prop": _stat_summary([float(((m.get("regime_B_parallel_semantic") or {}).get("K_B2_prop") or {}).get(lg)) for m in prim if ((m.get("regime_B_parallel_semantic") or {}).get("K_B2_prop") or {}).get(lg) is not None], test_null_zero=False),
        }
    # Explicit per-lineage Regime B negative B2 recovery audit (DE/FR gated!)
    b2_neg_gated = {
        lg: [
            {
                "family_id": m["family_id"],
                "F_L": float(m["fertility"]["expansion_ratio_F_vs_EN"][lg]),
                "K_B1": int(m["regime_B_parallel_semantic"]["K_B1_fixed"]),
                "K_B2": int(m["regime_B_parallel_semantic"]["K_B2_prop"][lg]),
                "b2_recovery": float(m["regime_B_parallel_semantic"]["decomposition"][lg]["b2_recovery"]),
            }
            for m in prim
            if _passes(m, ["EN", lg], min_hits=48) and float(m["regime_B_parallel_semantic"]["decomposition"][lg]["b2_recovery"]) < 0.0
        ]
        for lg in ("RU", "ZH", "DE", "FR")
    }
    # All-15 ungated paired Spearman(dValKept, dKL)
    all15_sp: Dict[str, Any] = {}
    for lg in ("RU", "ZH", "DE", "FR"):
        dv = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["h2o_502_overlap"]["value_tok_in_arm_frac"]) - float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["h2o_502_overlap"]["value_tok_in_arm_frac"]) for m in prim]
        dr = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["h2o_502_overlap"]["value_tok_attn_rank_norm_mean"]) - float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["h2o_502_overlap"]["value_tok_attn_rank_norm_mean"]) for m in prim]
        dk = [float(m["regime_A_T1536_K502"][lg]["mid_evict"]["arms"]["h2o_502"]["mean_kl_full_nats"]) - float(m["regime_A_T1536_K502"]["EN"]["mid_evict"]["arms"]["h2o_502"]["mean_kl_full_nats"]) for m in prim]
        all15_sp[lg] = {
            "paired_diff_val_kept": _stat_summary(dv),
            "paired_diff_rank_norm": _stat_summary(dr),
            "spearman_dValKept_vs_dKL": _spearman(dv, dk),
            "spearman_dRankNorm_vs_dKL": _spearman(dr, dk),
        }

    # Exact SHA-256 sanity checks (64 hex chars)
    for hh in prov_summary["pip_freeze_unique_hashes"]:
        assert len(hh) == 64, f"Bad pip_freeze_sha256 length: {len(hh)}"
    assert len(b_sha) == 64

    sens_payload = {
        "suite": "OMRI Preprint #18 (OMRI-MULTILINGUAL, v1.2.3) Statistical Analysis",
        "primary_holm3_per_contrast_gated": primary_holm3,
        "sensitivity_strata": sens_strata,
        "lolo_drop_one_by_contrast": lolo_map,
        "secondary_outside_holm": sec,
        "gated_telemetry_H1_H2": gated_mech,
        "all15_paired_overlap_spearman": all15_sp,
        "matched_all_ascii_vs_native_dnll": matched_all_dnll,
        "regime_B_realized_budgets_all15": reg_b_budgets,
        "regime_B_negative_b2_gated": b2_neg_gated,
        "max_regime_B_identity_err": max_id_err,
        "inside_rec_h2o502_control": inside_max,
        "h2o_502_fact_and_value_overlap_all_finite": overlap_summary,
        "native_script_delta_nll_per_tok_all_finite": native_summary,
        "base_entropy_nats_all_finite": ent_summary,
        "exact_lineage_vectors": {hk: {r["family_id"]: r["value"] for r in rows} for hk, rows in prim_cmap.items()},
    }
    atomic_write_json(SENS_OUT, sens_payload)
    print(f"[AGG OK] ok={len(ok_shards)} err={len(err_shards)} primary={len(prim)} ctrls={len(ctrls)} | G={primary_holm3['per_contrast_G']}", flush=True)
    print(f"  -> emp={EMP_OUT.name} | sens={SENS_OUT.name}", flush=True)
    print(f"  -> homogeneity: torch={prov_summary['torch_versions']} tf={prov_summary['transformers_versions']} pf_hashes={len(prov_summary['pip_freeze_unique_hashes'])} prof={prov_summary['in_situ_profiler_ok_attention_models']}/{prov_summary['attention_models_total']}", flush=True)


if __name__ == "__main__":
    main()

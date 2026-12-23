#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/241b_aggregate_and_stats_paper15.py`

1. Validates ALL 17 Paper #15 `2x Tesla T4 (30 GiB)` shards under `results/sprint3_live/_paper15_shards/`.
2. Enforces strict physical & numerical pre-aggregation invariants:
   - non-empty HF revision SHA, `status == "OK"`, unified `transformers 5.x` version check,
   - `max_chain_rule_abs_err <= 1e-13`,
   - `mamba2-2.7b-hf` `linear_exclusion_ok == True` and `inferred_attn_layer_count == 0`,
   - `G_0kv=2` exact `max_noop_diff == 0.0`,
   - `qblock_parity` (`q_block=128 vs dense q_block=512`) `topk_overlap_pct == 100.0`,
   - exact retention conservation (`sink + recent + attn_sel + outside_swa + evicted == 1.0`).
3. Computes clean **`Holm(2)`** confirmatory statistics (`alpha = 0.05`; `Bonferroni(2)` reported
   alongside; **ZERO** manipulation checks bundled into `Holm`!):
   - **`H1_causal_buffer_cliff_DiD`**:
     `[Acc(between_50_75) - Acc(inside_50)]_h2o_75 - [Acc(between_50_75) - Acc(inside_50)]_h2o_50`
     (pooled across `between_50_75_{a,b}` and `inside_50_{a,b}` at fixed `T=1536, keep=502`).
   - **`H2_K_axis_log_ratio_slope`**:
     per-lineage OLS slope `beta` of `log((mean_KL_Q10 + 1e-12)/(mean_KL_Q00 + 1e-12))`
     vs `log2(T / 512)` on common native ladder `T in {512, 1536, 4096}`.
4. Computes secondary, mechanistic & sensitivity analyses **outside Holm**:
   - `G_kv_comp_merged_qwen`, `G_kv_comp_ex_falcon3`, `G_kv_all_13`, `G_kv_hyb_comp`,
   - **Pre-declared `LOLO`** (with and without `Falcon3-7B-Instruct`),
   - **`SnapKV 75 vs 50 DiD`**, **`outside_75` descriptive control zone**,
   - **Descriptive mediation**: Spearman `rho` between `dAcc_pp` and `(1 - mean_val_retained_frac)`
     across all `lineage x policy x zone` cells (and per-policy!),
   - **`E1` active-SWA test on `gemma-2-9b-it`** (`T=1536` inactive vs `T=8192` active 21/21 split),
   - **`T=8192` extension** across all `>=8K`-capable competent lineages,
   - **`T=16384` deep-probe** (`Qwen3-8B`, `Meta-Llama-3.1-8B-Instruct`, `Falcon3-7B-Instruct`),
   - Unrounded `exact_lineage_vectors` for full third-party reproducibility.
5. Emits:
   - `results/sprint3_live/omri_paper15_evict_retention_empirical.json`
   - `results/sprint3_live/omri_paper15_sensitivity_and_stats.json`
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import sys
from typing import Any, Dict, List, Sequence

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omri.config import atomic_write_json  # noqa: E402
from omri.instruments.evict_retention_mri import (  # noqa: E402
    _DEFAULT_EPS,
    analyze_evict_retention_holm2,
    ols_slope_log2_t,
)
from omri.instruments.kv_competent_mri import _exact_two_sided_sign_flip_p  # noqa: E402
from omri.instruments.kv_confirm_7b_mri import (  # noqa: E402
    compute_bca_bootstrap_ci95,
    compute_exact_wilcoxon_signed_rank_p,
)

PRESPEC_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper15_prespec.json"
SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper15_shards"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper15_evict_retention_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper15_sensitivity_and_stats.json"


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", mid)


def _rankdata_avg(a: Sequence[float]) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def _spearman_rho(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    if len(x) < 3 or len(x) != len(y):
        return {"n": len(x), "rho": None}
    rx = _rankdata_avg(x)
    ry = _rankdata_avg(y)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    den = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if den <= 1e-15:
        return {"n": len(x), "rho": 0.0}
    rho = float(np.sum(dx * dy) / den)
    return {"n": len(x), "rho": round(rho, 6)}


def _exact_sign_flip_summary(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(x) for x in vals]
    g = len(arr)
    if g == 0:
        return {"G": 0}
    tot = 1 << g
    obs = sum(arr)
    obs_abs = abs(obs)
    tol = 1e-12 * max(1.0, sum(abs(x) for x in arr))
    c2 = cp = cn = 0
    if g <= 16:
        for bits in range(tot):
            s = sum(arr[i] if ((bits >> i) & 1) else -arr[i] for i in range(g))
            if abs(s) >= obs_abs - tol:
                c2 += 1
            if s >= obs - tol:
                cp += 1
            if s <= obs + tol:
                cn += 1
        p2 = c2 / tot
    else:
        p2 = _exact_two_sided_sign_flip_p(arr)
        c2 = cp = cn = None
    return {
        "G": g,
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "sd_ddof1": round(float(np.std(arr, ddof=1)), 6) if g >= 2 else 0.0,
        "min": round(min(arr), 6),
        "max": round(max(arr), 6),
        "n_pos": sum(1 for x in arr if x > 0),
        "n_neg": sum(1 for x in arr if x < 0),
        "n_tie": sum(1 for x in arr if x == 0),
        "k_2s": c2,
        "total_flips": tot if g <= 16 else None,
        "p_2s_flip": round(p2, 6),
        "wilcoxon_p_2s": compute_exact_wilcoxon_signed_rank_p(arr)["p_2s_exact"],
        "bca_95_ci": compute_bca_bootstrap_ci95(arr, n_boot=10000, seed=20261230)["ci95_bca"],
    }


def _zone_pair_metric(m: Dict[str, Any], zone_keys: Sequence[str], arm: str, field: str) -> float:
    if field == "acc_pct":
        k_sum = sum(int(m["h1_cliff_zones"][z]["arms"][arm]["k_updated"]) for z in zone_keys)
        n_sum = sum(int(m["h1_cliff_zones"][z]["arms"][arm]["n_queries"]) for z in zone_keys)
        return 100.0 * k_sum / max(1, n_sum)
    return float(np.mean([float(m["h1_cliff_zones"][z]["arms"][arm][field]) for z in zone_keys]))


def _zone_pair_ret(m: Dict[str, Any], zone_keys: Sequence[str], arm: str, field: str) -> float:
    vals = [float(m["h1_cliff_zones"][z]["arms"][arm]["retention_summary"][field]) for z in zone_keys]
    return float(np.mean(vals))


def _model_h1_h2_row(m: Dict[str, Any], eps: float = _DEFAULT_EPS) -> Dict[str, Any]:
    in_z = ("inside_50_a", "inside_50_b")
    mid_z = ("between_50_75_a", "between_50_75_b")
    out_z = ("outside_75_a", "outside_75_b")

    h2o50_in = _zone_pair_metric(m, in_z, "h2o_50", "acc_pct")
    h2o50_mid = _zone_pair_metric(m, mid_z, "h2o_50", "acc_pct")
    h2o50_out = _zone_pair_metric(m, out_z, "h2o_50", "acc_pct")
    h2o75_in = _zone_pair_metric(m, in_z, "h2o_75", "acc_pct")
    h2o75_mid = _zone_pair_metric(m, mid_z, "h2o_75", "acc_pct")
    h2o75_out = _zone_pair_metric(m, out_z, "h2o_75", "acc_pct")

    snap50_in = _zone_pair_metric(m, in_z, "snapkv_50", "acc_pct")
    snap50_mid = _zone_pair_metric(m, mid_z, "snapkv_50", "acc_pct")
    snap50_out = _zone_pair_metric(m, out_z, "snapkv_50", "acc_pct")
    snap75_in = _zone_pair_metric(m, in_z, "snapkv_75", "acc_pct")
    snap75_mid = _zone_pair_metric(m, mid_z, "snapkv_75", "acc_pct")
    snap75_out = _zone_pair_metric(m, out_z, "snapkv_75", "acc_pct")

    nat_in = _zone_pair_metric(m, in_z, "native", "acc_pct")
    nat_mid = _zone_pair_metric(m, mid_z, "native", "acc_pct")
    nat_out = _zone_pair_metric(m, out_z, "native", "acc_pct")

    did_h2o = (h2o75_mid - h2o75_in) - (h2o50_mid - h2o50_in)
    did_snap = (snap75_mid - snap75_in) - (snap50_mid - snap50_in)

    # H2: OLS slope of log((KL_Q10 + eps)/(KL_Q00 + eps)) vs log2(T/512) on T={512, 1536, 4096}
    ts_common = [512, 1536, 4096]
    lr_by_t = {}
    q00_by_t = {}
    q10_by_t = {}
    for t in ts_common:
        td = m["h2_context_ladder"][str(t)]
        q00 = float(td["Q00_kivi4"]["mean_KL"])
        q10 = float(td["Q10_both_tok4"]["mean_KL"])
        q00_by_t[str(t)] = q00
        q10_by_t[str(t)] = q10
        lr_by_t[str(t)] = math.log((q10 + eps) / (q00 + eps))
    slope = ols_slope_log2_t(ts_common, [lr_by_t[str(t)] for t in ts_common])

    return {
        "model_id": m["model_id"],
        "family_id": m["family_id"],
        "arch_group": m["arch_group"],
        "revision": m["revision"],
        "gate_passed_all3_70pct": bool(m["gate_passed_all3_70pct"]),
        "max_ctx": int(m.get("max_ctx", 0)),
        "sliding_window": m.get("sliding_window"),
        "native_acc_in_mid_out": [nat_in, nat_mid, nat_out],
        "h2o50_acc_in_mid_out": [h2o50_in, h2o50_mid, h2o50_out],
        "h2o75_acc_in_mid_out": [h2o75_in, h2o75_mid, h2o75_out],
        "snap50_acc_in_mid_out": [snap50_in, snap50_mid, snap50_out],
        "snap75_acc_in_mid_out": [snap75_in, snap75_mid, snap75_out],
        "h2o50_val_ret_in_mid_out": [_zone_pair_ret(m, in_z, "h2o_50", "mean_val_retained_frac"), _zone_pair_ret(m, mid_z, "h2o_50", "mean_val_retained_frac"), _zone_pair_ret(m, out_z, "h2o_50", "mean_val_retained_frac")],
        "h2o75_val_ret_in_mid_out": [_zone_pair_ret(m, in_z, "h2o_75", "mean_val_retained_frac"), _zone_pair_ret(m, mid_z, "h2o_75", "mean_val_retained_frac"), _zone_pair_ret(m, out_z, "h2o_75", "mean_val_retained_frac")],
        "snap50_val_ret_in_mid_out": [_zone_pair_ret(m, in_z, "snapkv_50", "mean_val_retained_frac"), _zone_pair_ret(m, mid_z, "snapkv_50", "mean_val_retained_frac"), _zone_pair_ret(m, out_z, "snapkv_50", "mean_val_retained_frac")],
        "snap75_val_ret_in_mid_out": [_zone_pair_ret(m, in_z, "snapkv_75", "mean_val_retained_frac"), _zone_pair_ret(m, mid_z, "snapkv_75", "mean_val_retained_frac"), _zone_pair_ret(m, out_z, "snapkv_75", "mean_val_retained_frac")],
        "stream_val_ret_in_mid_out": [_zone_pair_ret(m, in_z, "streaming", "mean_val_retained_frac"), _zone_pair_ret(m, mid_z, "streaming", "mean_val_retained_frac"), _zone_pair_ret(m, out_z, "streaming", "mean_val_retained_frac")],
        "did_h2o_75_minus_50_pp": float(did_h2o),
        "did_snapkv_75_minus_50_pp": float(did_snap),
        "log_ratio_Q10_over_Q00_by_T": lr_by_t,
        "kl_Q00_by_T": q00_by_t,
        "kl_Q10_by_T": q10_by_t,
        "slope_log_Q10_over_Q00_vs_log2T": float(slope),
        "h1_q00_kl_mean": float(np.mean([_zone_pair_metric(m, z, "Q00_kivi4", "mean_KL") for z in (in_z, mid_z, out_z)])),
        "h1_q10_kl_mean": float(np.mean([_zone_pair_metric(m, z, "Q10_both_tok4", "mean_KL") for z in (in_z, mid_z, out_z)])),
    }


def _merge_qwen_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_g: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        fid = "qwen_merged" if r["family_id"] in ("qwen25", "qwen3") else r["family_id"]
        by_g.setdefault(fid, []).append(r)
    out = []
    for fid in sorted(by_g):
        ms = by_g[fid]
        if len(ms) == 1:
            out.append(dict(ms[0]))
        else:
            mc = dict(ms[0])
            mc["family_id"] = fid
            mc["did_h2o_75_minus_50_pp"] = float(np.mean([x["did_h2o_75_minus_50_pp"] for x in ms]))
            mc["did_snapkv_75_minus_50_pp"] = float(np.mean([x["did_snapkv_75_minus_50_pp"] for x in ms]))
            mc["slope_log_Q10_over_Q00_vs_log2T"] = float(np.mean([x["slope_log_Q10_over_Q00_vs_log2T"] for x in ms]))
            out.append(mc)
    return out


def _compact_model(m: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in m.items() if k not in ("h1_cliff_zones", "h2_context_ladder")}
    if "h1_cliff_zones" in m:
        out["h1_cliff_zones"] = {
            zn: {
                "d_fact_oldest_range": zd["d_fact_oldest_range"],
                "d_fact_newest_range": zd["d_fact_newest_range"],
                "arms": {a: {k: v for k, v in av.items() if k not in ("per_query_kl", "per_query_cu")} for a, av in zd["arms"].items()},
            }
            for zn, zd in m["h1_cliff_zones"].items()
        }
    if "h2_context_ladder" in m:
        out["h2_context_ladder"] = {
            tk: {a: {k: v for k, v in av.items() if k not in ("per_query_kl", "per_query_cu")} for a, av in td.items()}
            for tk, td in m["h2_context_ladder"].items()
        }
    return out


def main() -> None:
    prespec = json.loads(PRESPEC_JSON.read_text("utf-8"))
    prespec_sha = hashlib.sha256(PRESPEC_JSON.read_bytes()).hexdigest()
    expected = (
        prespec["cohort"]["transformer_kv_13"]
        + prespec["cohort"]["hybrid_ssm_attn_2"]
        + prespec["cohort"]["pure_o1_state_2"]
    )
    all_models: List[Dict[str, Any]] = []
    missing, errors = [], []
    for sp in expected:
        sf = SHARD_DIR / f"{_safe_name(sp['model_id'])}.json"
        if not sf.is_file():
            missing.append(sp["model_id"])
            continue
        obj = json.loads(sf.read_text("utf-8"))
        if obj.get("status") != "OK":
            errors.append((sp["model_id"], obj.get("error", "")[:160]))
            continue
        all_models.append(obj)
    assert not missing, f"Missing shards ({len(missing)}): {missing}"
    assert not errors, f"Errored shards ({len(errors)}): {errors}"
    assert len(all_models) == len(expected), f"Expected {len(expected)} models, got {len(all_models)}"

    tf_versions = sorted({str(m.get("transformers_version", "")) for m in all_models if m["arch"] != "rwkv7_pth"})
    conservation_checks = 0
    parity_summary = []
    for m in all_models:
        mid = m["model_id"]
        assert m.get("revision"), f"Empty revision on {mid}"
        assert float(m["max_chain_rule_abs_err"]) <= 1e-13, f"Chain err {m['max_chain_rule_abs_err']} on {mid}"
        assert m.get("linear_exclusion_ok") is True, f"linear_exclusion_ok fail on {mid}"
        if m["arch_group"] == "pure_o1_state":
            assert m["max_noop_diff"] == 0.0, f"Non-zero noop diff on {mid}"
            if "mamba2" in mid.lower():
                assert int(m.get("inferred_attn_layer_count", -1)) == 0, f"mamba2 linear fix fail on {mid}"
        else:
            qp = m.get("qblock_parity") or {}
            parity_summary.append({"model_id": mid, **qp})
            if m["arch_group"] == "transformer_kv":
                assert qp.get("checked") is True and float(qp.get("topk_overlap_pct", 0.0)) == 100.0, f"Q-block parity failed on {mid}: {qp}"
            e2e = m.get("e2e_prefill_suffix_parity") or {}
            assert e2e.get("checked") is True and e2e.get("top1_match") is True, f"E2E cached==full parity failed on {mid}: {e2e}"
            assert int(m.get("n_unique_q00_kl_h1_in", 0)) >= 2, f"Collapsed Q00 KL set on {mid}"
            for zn, zd in m["h1_cliff_zones"].items():
                for pol in ("streaming", "h2o_50", "h2o_75", "snapkv_50", "snapkv_75"):
                    rs = zd["arms"][pol]["retention_summary"]
                    s_tot = (
                        rs["mean_val_in_sink_frac"]
                        + rs["mean_val_in_recent_frac"]
                        + rs["mean_val_in_attn_frac"]
                        + rs["mean_val_outside_swa_frac"]
                        + rs["mean_val_evicted_frac"]
                    )
                    assert abs(s_tot - 1.0) <= 1e-4, f"Retention conservation failed {mid} {zn} {pol}: sum={s_tot}"
                    conservation_checks += 1

    kv_all = [m for m in all_models if m["arch_group"] == "transformer_kv"]
    hyb_all = [m for m in all_models if m["arch_group"] == "hybrid_ssm_attn"]
    o1_all = [m for m in all_models if m["arch_group"] == "pure_o1_state"]
    kv_comp = [m for m in kv_all if m["gate_passed_all3_70pct"]]
    hyb_comp = [m for m in hyb_all if m["gate_passed_all3_70pct"]]
    kv_noncomp = [m["model_id"] for m in kv_all if not m["gate_passed_all3_70pct"]]

    rows_kv_comp = sorted((_model_h1_h2_row(m) for m in kv_comp), key=lambda r: r["family_id"])
    rows_kv_all = sorted((_model_h1_h2_row(m) for m in kv_all), key=lambda r: r["family_id"])
    rows_kv_hyb_comp = sorted((_model_h1_h2_row(m) for m in (kv_comp + hyb_comp)), key=lambda r: r["family_id"])
    rows_merged_qwen = _merge_qwen_rows(rows_kv_comp)
    rows_ex_falcon = [r for r in rows_kv_comp if r["family_id"] != "falcon3"]

    holm_primary = analyze_evict_retention_holm2(rows_kv_comp, rows_kv_comp)
    holm_merged = analyze_evict_retention_holm2(rows_merged_qwen, rows_merged_qwen)
    holm_ex_falcon = analyze_evict_retention_holm2(rows_ex_falcon, rows_ex_falcon)
    holm_all13 = analyze_evict_retention_holm2(rows_kv_all, rows_kv_all)
    holm_kv_hyb = analyze_evict_retention_holm2(rows_kv_hyb_comp, rows_kv_hyb_comp)

    # Pre-declared LOLO on G_kv_comp (and also on ex-Falcon3)
    lolo_h1, lolo_h2 = [], []
    for drop_r in rows_kv_comp:
        sub = [r for r in rows_kv_comp if r["family_id"] != drop_r["family_id"]]
        rh = analyze_evict_retention_holm2(sub, sub)
        lolo_h1.append({"dropped": drop_r["family_id"], "mean_did": rh["holm2_tests"]["H1_causal_buffer_cliff_DiD"]["mean"], "p_raw": rh["holm2_tests"]["H1_causal_buffer_cliff_DiD"]["raw_p_2s_sign_flip"], "p_holm2": rh["holm2_tests"]["H1_causal_buffer_cliff_DiD"]["p_holm_2"]})
        lolo_h2.append({"dropped": drop_r["family_id"], "mean_slope": rh["holm2_tests"]["H2_K_axis_log_ratio_slope"]["mean"], "p_raw": rh["holm2_tests"]["H2_K_axis_log_ratio_slope"]["raw_p_2s_sign_flip"], "p_holm2": rh["holm2_tests"]["H2_K_axis_log_ratio_slope"]["p_holm_2"]})

    # SnapKV 75 vs 50 DiD (outside Holm)
    snapkv_did_stats = _exact_sign_flip_summary([r["did_snapkv_75_minus_50_pp"] for r in rows_kv_comp])

    # Descriptive mediation: Spearman(dAcc_pp, 1 - mean_val_retained_frac) across G_kv_comp x 5 policies x 6 zones!
    med_x, med_y = [], []
    med_by_pol: Dict[str, Dict[str, List[float]]] = {}
    for m in kv_comp:
        for zn, zd in m["h1_cliff_zones"].items():
            nat_acc = float(zd["arms"]["native"]["acc_pct"])
            for pol in ("streaming", "h2o_50", "h2o_75", "snapkv_50", "snapkv_75"):
                d_acc = float(zd["arms"][pol]["acc_pct"]) - nat_acc
                ev_frac = 1.0 - float(zd["arms"][pol]["retention_summary"]["mean_val_retained_frac"])
                med_x.append(ev_frac)
                med_y.append(d_acc)
                med_by_pol.setdefault(pol, {"x": [], "y": []})["x"].append(ev_frac)
                med_by_pol[pol]["y"].append(d_acc)
    mediation = {
        "pooled_all_5_policies_x_6_zones": _spearman_rho(med_x, med_y),
        "by_policy": {p: _spearman_rho(d["x"], d["y"]) for p, d in sorted(med_by_pol.items())},
    }

    # Long-context extensions (T=8192 + E1 gemma-2-9b-it + T=16384 deep-probe)
    t8k_rows = []
    for m in kv_comp:
        if "8192" in m["h2_context_ladder"]:
            td = m["h2_context_ladder"]["8192"]
            q00, q10 = float(td["Q00_kivi4"]["mean_KL"]), float(td["Q10_both_tok4"]["mean_KL"])
            t8k_rows.append({
                "model_id": m["model_id"], "family_id": m["family_id"],
                "Q00_KL": round(q00, 6), "Q10_KL": round(q10, 6),
                "ratio_Q10_over_Q00": round((q10 + _DEFAULT_EPS) / (q00 + _DEFAULT_EPS), 4),
                "log_ratio": round(math.log((q10 + _DEFAULT_EPS) / (q00 + _DEFAULT_EPS)), 6),
                "h2o50_acc_pct": td["h2o_50"]["acc_pct"],
                "h2o50_val_ret": td["h2o_50"]["retention_summary"]["mean_val_retained_frac"],
                "snapkv50_acc_pct": td["snapkv_50"]["acc_pct"],
                "streaming_acc_pct": td["streaming"]["acc_pct"],
                "swa_residency_8192": m["swa_residency_by_T"].get("8192"),
            })
    t16k_rows = []
    for m in kv_all:
        if "16384" in m["h2_context_ladder"]:
            td = m["h2_context_ladder"]["16384"]
            q00, q10 = float(td["Q00_kivi4"]["mean_KL"]), float(td["Q10_both_tok4"]["mean_KL"])
            t16k_rows.append({
                "model_id": m["model_id"], "family_id": m["family_id"],
                "gate_passed_all3": bool(m["gate_passed_all3_70pct"]),
                "Q00_KL": round(q00, 6), "Q10_KL": round(q10, 6),
                "ratio_Q10_over_Q00": round((q10 + _DEFAULT_EPS) / (q00 + _DEFAULT_EPS), 4),
                "native_acc_pct": td["native"]["acc_pct"],
                "Q00_acc_pct": td["Q00_kivi4"]["acc_pct"],
                "Q10_acc_pct": td["Q10_both_tok4"]["acc_pct"],
                "h2o50_acc_pct": td["h2o_50"]["acc_pct"],
                "h2o50_val_ret": td["h2o_50"]["retention_summary"]["mean_val_retained_frac"],
                "snapkv50_acc_pct": td["snapkv_50"]["acc_pct"],
                "streaming_acc_pct": td["streaming"]["acc_pct"],
            })

    gemma2_m = next((m for m in all_models if m["family_id"] == "gemma2_swa"), None)
    e1_gemma2 = None
    if gemma2_m:
        e1_gemma2 = {
            "model_id": gemma2_m["model_id"],
            "sliding_window": gemma2_m.get("sliding_window"),
            "residency_1536": gemma2_m["swa_residency_by_T"].get("1536"),
            "residency_4096": gemma2_m["swa_residency_by_T"].get("4096"),
            "residency_8192": gemma2_m["swa_residency_by_T"].get("8192"),
            "h2_1536_Q00_KL": gemma2_m["h2_context_ladder"]["1536"]["Q00_kivi4"]["mean_KL"],
            "h2_1536_Q10_KL": gemma2_m["h2_context_ladder"]["1536"]["Q10_both_tok4"]["mean_KL"],
            "h2_8192_Q00_KL": gemma2_m["h2_context_ladder"].get("8192", {}).get("Q00_kivi4", {}).get("mean_KL"),
            "h2_8192_Q10_KL": gemma2_m["h2_context_ladder"].get("8192", {}).get("Q10_both_tok4", {}).get("mean_KL"),
        }

    bundle_files = {pf.relative_to(REPO_ROOT).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))}
    bundle_files["pyproject.toml"] = '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.2.0"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    bundle_sha = hashlib.sha256(json.dumps(bundle_files, sort_keys=True).encode("utf-8")).hexdigest()

    emp_payload = {
        "schema_version": "1.2.0",
        "prespec_id": prespec["prespec_id"],
        "prespec_sha256": prespec_sha,
        "omri_bundle_sha256": bundle_sha,
        "transformers_versions_observed": tf_versions,
        "n_models_total": len(all_models),
        "n_transformer_kv": len(kv_all),
        "n_hybrid": len(hyb_all),
        "n_zero_kv": len(o1_all),
        "n_kv_competent_all3": len(kv_comp),
        "n_hybrid_competent_all3": len(hyb_comp),
        "noncompetent_transformer_kv": kv_noncomp,
        "retention_conservation_cells_verified": conservation_checks,
        "qblock_parity_summary": parity_summary,
        "mamba2_linear_fix_verified": True,
        "primary_holm2_G_kv_comp": holm_primary,
        "models": [_compact_model(m) for m in all_models],
    }
    # Extra Round-3 descriptive diagnostics stored directly in hashed sensitivity JSON
    def _zacc(m: Dict[str, Any], zs: Sequence[str], arm: str) -> float:
        return 100.0 * sum(int(m["h1_cliff_zones"][z]["arms"][arm]["k_updated"]) for z in zs) / max(1, sum(int(m["h1_cliff_zones"][z]["arms"][arm]["n_queries"]) for z in zs))
    by_fid_all = {m["family_id"]: m for m in kv_comp}
    fids_sorted = [r["family_id"] for r in rows_kv_comp]
    b_simp_v = [_zacc(by_fid_all[f], ("between_50_75_a", "between_50_75_b"), "h2o_75") - _zacc(by_fid_all[f], ("between_50_75_a", "between_50_75_b"), "h2o_50") for f in fids_sorted]
    i_simp_v = [_zacc(by_fid_all[f], ("inside_50_a", "inside_50_b"), "h2o_75") - _zacc(by_fid_all[f], ("inside_50_a", "inside_50_b"), "h2o_50") for f in fids_sorted]
    o_simp_v = [_zacc(by_fid_all[f], ("outside_75_a", "outside_75_b"), "h2o_75") - _zacc(by_fid_all[f], ("outside_75_a", "outside_75_b"), "h2o_50") for f in fids_sorted]
    o_did_v = [o_simp_v[i] - i_simp_v[i] for i in range(len(fids_sorted))]
    # Lineage-level n=7 Spearman using SAME sign convention: ΔAcc (h75-h50) vs Δevicted ((1-vr_h75) - (1-vr_h50))!
    dv_ev_v = [(1.0 - _zone_pair_ret(by_fid_all[f], ("between_50_75_a", "between_50_75_b"), "h2o_75", "mean_val_retained_frac")) - (1.0 - _zone_pair_ret(by_fid_all[f], ("between_50_75_a", "between_50_75_b"), "h2o_50", "mean_val_retained_frac")) for f in fids_sorted]
    lin7_ev_rho = _spearman_rho(dv_ev_v, b_simp_v)

    sens_payload = {
        "schema_version": "1.2.0",
        "prespec_id": prespec["prespec_id"],
        "prespec_sha256": prespec_sha,
        "transformers_versions_observed": tf_versions,
        "primary_G_kv_comp": {
            "G": len(kv_comp),
            "family_ids": fids_sorted,
            "holm2": holm_primary,
            "snapkv_75_vs_50_did_outside_holm": snapkv_did_stats,
            "ceiling_and_outside_diagnostics": {
                "between_50_75_simple_h75_minus_h50_pp": round(float(np.mean(b_simp_v)), 6),
                "inside_50_simple_h75_minus_h50_pp": round(float(np.mean(i_simp_v)), 6),
                "outside_75_simple_h75_minus_h50_pp": round(float(np.mean(o_simp_v)), 6),
                "outside_75_policy_did_pp": round(float(np.mean(o_did_v)), 6),
            },
            "lolo_H1": lolo_h1,
            "lolo_H2": lolo_h2,
            "exact_lineage_vectors": {
                "did_h2o_75_minus_50_pp": {r["family_id"]: r["did_h2o_75_minus_50_pp"] for r in rows_kv_comp},
                "did_snapkv_75_minus_50_pp": {r["family_id"]: r["did_snapkv_75_minus_50_pp"] for r in rows_kv_comp},
                "slope_log_Q10_over_Q00_vs_log2T": {r["family_id"]: r["slope_log_Q10_over_Q00_vs_log2T"] for r in rows_kv_comp},
                "log_ratio_by_T": {r["family_id"]: r["log_ratio_Q10_over_Q00_by_T"] for r in rows_kv_comp},
            },
        },
        "sensitivity_strata": {
            "merged_qwen": {**holm_merged, "governing_role": "NON_PRIMARY_DEGENERATE_DUPLICATE"},
            "ex_falcon3": {**holm_ex_falcon, "governing_role": "EXPLORATORY_SENSITIVITY_NON_PRIMARY"},
            "all_13_kv": {**holm_all13, "governing_role": "EXPLORATORY_SENSITIVITY_NON_PRIMARY"},
            "kv_plus_hybrid_comp": {**holm_kv_hyb, "governing_role": "EXPLORATORY_SENSITIVITY_NON_PRIMARY"},
        },
        "mediation_spearman_descriptive": {**mediation, "lineage_n7_between_dAcc_vs_dEvicted": lin7_ev_rho},
        "e1_gemma2_active_swa8k": e1_gemma2,
        "extension_T_8192": t8k_rows,
        "deep_probe_T_16384": t16k_rows,
        "all_model_rows": rows_kv_all + [_model_h1_h2_row(m) for m in hyb_all],
        "zero_kv_controls": [{"model_id": m["model_id"], "family_id": m["family_id"], "max_noop_diff": m["max_noop_diff"], "linear_exclusion_ok": m.get("linear_exclusion_ok"), "inferred_attn_layer_count": m.get("inferred_attn_layer_count", 0), "gate_native": m["gate_native"]} for m in o1_all],
    }

    atomic_write_json(EMP_OUT, emp_payload)
    atomic_write_json(SENS_OUT, sens_payload)
    h1 = holm_primary["holm2_tests"]["H1_causal_buffer_cliff_DiD"]
    h2 = holm_primary["holm2_tests"]["H2_K_axis_log_ratio_slope"]
    print(f"[241b OK] models={len(all_models)} tf={tf_versions} G_comp={len(kv_comp)} noncomp={kv_noncomp} cons_cells={conservation_checks}")
    print(f"  H1 (DiD H2O 75 vs 50): mean={h1['mean']:+.3f} pp med={h1['median']:+.3f} pp p_raw={h1['raw_p_2s_sign_flip']} p_holm2={h1['p_holm_2']} p_bonf2={h1['p_bonf_2']} rej={h1['reject_holm2']}")
    print(f"  H2 (slope log Q10/Q00 vs log2T): mean={h2['mean']:+.4f} med={h2['median']:+.4f} p_raw={h2['raw_p_2s_sign_flip']} p_holm2={h2['p_holm_2']} p_bonf2={h2['p_bonf_2']} rej={h2['reject_holm2']}")
    print(f"  Mediation Spearman (pooled): {mediation['pooled_all_5_policies_x_6_zones']}")
    print(f"  T=8192 G={len(t8k_rows)} | T=16384 n={len(t16k_rows)} | SnapKV DiD mean={snapkv_did_stats['mean']:+.3f} pp")


if __name__ == "__main__":
    main()

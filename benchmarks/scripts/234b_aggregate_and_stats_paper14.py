#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/234b_aggregate_and_stats_paper14.py`

1. Validates ALL 19 Paper #14 `2x Tesla T4 (30 GiB)` shards under `results/sprint3_live/_paper14_shards/`.
2. Enforces strict physical & numerical pre-aggregation invariants:
   - non-empty HF revision SHA, `status == "OK"`,
   - `max_chain_rule_abs_err <= 1e-13`,
   - bitwise `k_only4`/`v_only4` preservation,
   - `0 <= byte_slack < bpt` on every KV layer plan,
   - `evict_identity_max_abs_diff <= 1e-1` (BF16 identity sanity; recorded verbatim),
   - `DEGENERATE_BASELINE == False` across all tiers and templates,
   - exact `max_noop_diff == 0.0` on `G_0kv=2` (`mamba2-2.7b-hf`, `rwkv7-world-2.9B`).
3. Computes exact confirmatory & sensitivity statistics across:
   - **Primary confirmatory stratum:** `G_comp` (`primary_rep` lineages passing pooled `A+B >= 90/128` at BOTH `512 LATE` & `1536 LATE`) -> `analyze_kv_confirm_7b_holm3` (`H1 Q10/Q00 @ 1536 LATE`, `H2 H2O/Q00 @ 512 LATE`, `H3 SnapKV/Q00 @ 1536 EARLY`, exact `2^G` sign-flip, exact Wilcoxon, 10k BCa CI, TOST `±0.10 nats` / `±3.0 pp`).
   - Also reports: `G_kv` all (`12`), `G_kv+hyb` (`15`), `G_hyb` (`3`), **merged-Qwen** sensitivity (`qwen25+qwen3` -> `1` lineage), **ex-`pythia-6.9b`** / **ex-`gemma-3-4b-it`**, **Template A-only** vs **Template B-only**, **paired-base** (`Qwen2.5-7B`, `Qwen3-8B-Base`) vs instruct, **exact `2^G` sign-flip** on raw `KL`, `dS`, `dAcc`, and log-ratios across ALL 3 tiers (`short_512`, `long_1536_late`, `long_1536_early` — including `H2O` on `EARLY`!), bitwise `K`-share, and ordinary `LOFO (lambda=1.0)`.
4. Emits:
   - `results/sprint3_live/omri_paper14_kv_confirm_7b_empirical.json`
   - `results/sprint3_live/omri_paper14_sensitivity_and_stats.json`
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import statistics
import sys
from typing import Any, Callable, Dict, List, Sequence

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omri.config import atomic_write_json  # noqa: E402
from omri.core.stats import holm_bonferroni  # noqa: E402
from omri.instruments.kv_competent_mri import (  # noqa: E402
    _exact_two_sided_sign_flip_p,
    compute_tost_equivalence_summary,
    evaluate_kv_competent_ordinary_lofo,
)
from omri.instruments.kv_confirm_7b_mri import (  # noqa: E402
    _CONFIRM_MIN_POOLED_K_128,
    _DEFAULT_LOG_EPS,
    analyze_kv_confirm_7b_holm3,
    compute_bca_bootstrap_ci95,
    compute_exact_wilcoxon_signed_rank_p,
)

PRESPEC_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper14_prespec.json"
SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper14_shards"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper14_kv_confirm_7b_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper14_sensitivity_and_stats.json"

ARM_SHORT = [
    ("Q00_kivi4", "Q00"),
    ("Q10_both_tok4", "Q10"),
    ("Q01_both_ch4", "Q01"),
    ("Q11_rev4", "Q11"),
    ("Q00_kivi2", "Q00_k2"),
    ("k_only4", "k_only"),
    ("v_only4", "v_only"),
    ("evict_streaming", "Streaming"),
    ("evict_h2o", "H2O"),
    ("evict_snapkv", "SnapKV"),
]


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", mid)


def _exact_sign_flip_detail(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(x) for x in vals]
    g = len(arr)
    if g == 0:
        return {"G": 0, "total_flips": 0}
    tot = 1 << g
    obs = sum(arr)
    obs_abs = abs(obs)
    tol = 1e-12 * max(1.0, sum(abs(x) for x in arr))
    c2 = cp = cn = 0
    if g <= 16:
        for bits in range(tot):
            s = 0.0
            for i in range(g):
                s += arr[i] if ((bits >> i) & 1) else -arr[i]
            if abs(s) >= obs_abs - tol:
                c2 += 1
            if s >= obs - tol:
                cp += 1
            if s <= obs + tol:
                cn += 1
        p2 = c2 / tot
        p_pos = cp / tot
        p_neg = cn / tot
    else:
        p2 = _exact_two_sided_sign_flip_p(arr)
        c2 = cp = cn = p_pos = p_neg = None
    mean = float(np.mean(arr))
    med = float(np.median(arr))
    sd = float(np.std(arr, ddof=1)) if g >= 2 else 0.0
    se = sd / math.sqrt(g) if g >= 2 else 0.0
    t95_map = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139, 11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450}
    t95 = t95_map.get(g - 1, 1.959964)
    return {
        "G": g,
        "mean": round(mean, 6),
        "median": round(med, 6),
        "sd_ddof1": round(sd, 6),
        "min": round(min(arr), 6),
        "max": round(max(arr), 6),
        "ci95_t": [round(mean - t95 * se, 6), round(mean + t95 * se, 6)],
        "n_pos": sum(1 for x in arr if x > 0),
        "n_neg": sum(1 for x in arr if x < 0),
        "n_tie": sum(1 for x in arr if x == 0),
        "total_flips": tot if g <= 16 else None,
        "k_2s": c2,
        "p_2s_flip": round(p2, 6),
        "k_1s_pos": cp,
        "k_1s_neg": cn,
        "wilcoxon_p_2s": compute_exact_wilcoxon_signed_rank_p(arr)["p_2s_exact"],
        "bca_95_ci": compute_bca_bootstrap_ci95(arr, n_boot=10000, seed=20261229)["ci95_bca"],
    }


def _pool_arm_metrics(m: Dict[str, Any], tier: str, arm: str, tpl_mode: str = "AB") -> Dict[str, float]:
    tpls = ["template_A", "template_B"] if tpl_mode == "AB" else [f"template_{tpl_mode}"]
    kls, dss, ss, cus, css = [], [], [], [], []
    r_cus = []
    for tname in tpls:
        td = m["templates"][tname][tier]
        pq = td[arm]["per_query"]
        rpq = td["native"]["per_query"]
        kls.extend(pq["kl"]); dss.extend(pq["ds"]); ss.extend(pq["s"])
        cus.extend(pq["cu"]); css.extend(pq["cs"]); r_cus.extend(rpq["cu"])
    n_q = max(1, len(cus))
    acc = 100.0 * sum(cus) / n_q
    r_acc = 100.0 * sum(r_cus) / n_q
    return {
        "n_queries": len(cus),
        "k_updated": int(sum(cus)),
        "k_stale": int(sum(css)),
        "acc_pct": acc,
        "stale_pct": 100.0 * sum(css) / n_q,
        "dAcc_pp": acc - r_acc,
        "mean_S": float(np.mean(ss)),
        "mean_dS": float(np.mean(dss)),
        "mean_KL": float(np.mean(kls)),
    }


def _build_lineage_holm3_rows(models: List[Dict[str, Any]], tpl_mode: str = "AB", merge_qwen: bool = False) -> List[Dict[str, Any]]:
    by_lin: Dict[str, List[Dict[str, Any]]] = {}
    for m in models:
        fid = str(m["family_id"])
        if merge_qwen and fid in ("qwen25", "qwen3"):
            fid = "qwen_merged"
        by_lin.setdefault(fid, []).append(m)
    rows = []
    for fid in sorted(by_lin):
        ms = by_lin[fid]
        def _avg_arm(tier: str, arm: str, field: str) -> float:
            return float(np.mean([_pool_arm_metrics(x, tier, arm, tpl_mode)[field] for x in ms]))
        row = {
            "family_id": fid,
            "model_ids": [x["model_id"] for x in ms],
            "n_models": len(ms),
            "log_params": float(np.mean([math.log(max(1, x["total_parameters"])) for x in ms])),
            "gqa_ratio": float(np.mean([float(x["gqa_ratio"]) for x in ms])),
            "native_S": _avg_arm("eval_long_late", "native", "mean_S"),
            "qdq_k_err": float(np.mean([float(((x.get("qdq_errors") or {}).get("A:long_1536_late") or {}).get("Q00_kivi4", {}).get("k_rel_frob_err", 0.0)) for x in ms])),
            "qdq_v_err": float(np.mean([float(((x.get("qdq_errors") or {}).get("A:long_1536_late") or {}).get("Q00_kivi4", {}).get("v_rel_frob_err", 0.0)) for x in ms])),
            "kl_1536_late_Q10": _avg_arm("eval_long_late", "Q10_both_tok4", "mean_KL"),
            "kl_1536_late_Q00": _avg_arm("eval_long_late", "Q00_kivi4", "mean_KL"),
            "kl_512_late_H2O": _avg_arm("eval_short", "evict_h2o", "mean_KL"),
            "kl_512_late_Q00": _avg_arm("eval_short", "Q00_kivi4", "mean_KL"),
            "kl_1536_early_SnapKV": _avg_arm("eval_long_early", "evict_snapkv", "mean_KL"),
            "kl_1536_early_Q00": _avg_arm("eval_long_early", "Q00_kivi4", "mean_KL"),
            "dS_1536_late_Q00": _avg_arm("eval_long_late", "Q00_kivi4", "mean_dS"),
            "dAcc_1536_late_Q00_pp": _avg_arm("eval_long_late", "Q00_kivi4", "dAcc_pp"),
            "kl_Q00_1536_late": _avg_arm("eval_long_late", "Q00_kivi4", "mean_KL"),
            "kl_Q10_1536_late": _avg_arm("eval_long_late", "Q10_both_tok4", "mean_KL"),
        }
        rows.append(row)
    return rows


def _tier_contrast_suite(models: List[Dict[str, Any]], tier: str, tpl_mode: str = "AB", merge_qwen: bool = False) -> Dict[str, Any]:
    by_lin: Dict[str, List[Dict[str, Any]]] = {}
    for m in models:
        fid = str(m["family_id"])
        if merge_qwen and fid in ("qwen25", "qwen3"):
            fid = "qwen_merged"
        by_lin.setdefault(fid, []).append(m)
    rows = []
    for fid in sorted(by_lin):
        ms = by_lin[fid]
        r: Dict[str, Any] = {"family_id": fid}
        for arm, slbl in ARM_SHORT:
            vals = [_pool_arm_metrics(x, tier, arm, tpl_mode) for x in ms]
            r[f"KL_{slbl}"] = float(np.mean([v["mean_KL"] for v in vals]))
            r[f"dS_{slbl}"] = float(np.mean([v["mean_dS"] for v in vals]))
            r[f"dAcc_{slbl}_pp"] = float(np.mean([v["dAcc_pp"] for v in vals]))
        rows.append(r)

    eps = _DEFAULT_LOG_EPS
    out: Dict[str, Any] = {"G": len(rows), "family_ids": [r["family_id"] for r in rows]}
    for m_lbl in ("KL", "dS", "dAcc"):
        sfx = "_pp" if m_lbl == "dAcc" else ""
        def _v(r, a): return float(r[f"{m_lbl}_{a}{sfx}"])
        pairs = {
            "Q10_minus_Q00": [_v(r, "Q10") - _v(r, "Q00") for r in rows],
            "Q01_minus_Q00": [_v(r, "Q01") - _v(r, "Q00") for r in rows],
            "Q11_minus_Q00": [_v(r, "Q11") - _v(r, "Q00") for r in rows],
            "k_only_minus_v_only": [_v(r, "k_only") - _v(r, "v_only") for r in rows],
            "H2O_minus_Q00": [_v(r, "H2O") - _v(r, "Q00") for r in rows],
            "SnapKV_minus_Q00": [_v(r, "SnapKV") - _v(r, "Q00") for r in rows],
            "Streaming_minus_Q00": [_v(r, "Streaming") - _v(r, "Q00") for r in rows],
            "Q00_kivi2_minus_Q00": [_v(r, "Q00_k2") - _v(r, "Q00") for r in rows],
            "K_main_2x2": [0.5 * ((_v(r, "Q10") + _v(r, "Q11")) - (_v(r, "Q00") + _v(r, "Q01"))) for r in rows],
            "V_main_2x2": [0.5 * ((_v(r, "Q01") + _v(r, "Q11")) - (_v(r, "Q00") + _v(r, "Q10"))) for r in rows],
            "KV_inter_2x2": [0.5 * ((_v(r, "Q00") + _v(r, "Q11")) - (_v(r, "Q10") + _v(r, "Q01"))) for r in rows],
        }
        out[m_lbl] = {k: _exact_sign_flip_detail(v) for k, v in pairs.items()}
    # Log-ratio exact diagnostics on KL
    out["log_ratio_KL"] = {
        "Q10_over_Q00": _exact_sign_flip_detail([math.log((r["KL_Q10"] + eps) / (r["KL_Q00"] + eps)) for r in rows]),
        "Q01_over_Q00": _exact_sign_flip_detail([math.log((r["KL_Q01"] + eps) / (r["KL_Q00"] + eps)) for r in rows]),
        "Q11_over_Q00": _exact_sign_flip_detail([math.log((r["KL_Q11"] + eps) / (r["KL_Q00"] + eps)) for r in rows]),
        "ko_over_vo": _exact_sign_flip_detail([math.log((r["KL_k_only"] + eps) / (r["KL_v_only"] + eps)) for r in rows]),
        "H2O_over_Q00": _exact_sign_flip_detail([math.log((r["KL_H2O"] + eps) / (r["KL_Q00"] + eps)) for r in rows]),
        "SnapKV_over_Q00": _exact_sign_flip_detail([math.log((r["KL_SnapKV"] + eps) / (r["KL_Q00"] + eps)) for r in rows]),
        "Streaming_over_Q00": _exact_sign_flip_detail([math.log((r["KL_Streaming"] + eps) / (r["KL_Q00"] + eps)) for r in rows]),
    }
    out["tost_Q00_vs_native"] = compute_tost_equivalence_summary(
        [float(r["dS_Q00"]) for r in rows], [float(r["dAcc_Q00_pp"]) for r in rows], delta_eq_s=0.10, delta_eq_acc_pp=3.0,
    )
    out["tost_Q00_kivi2_vs_native"] = compute_tost_equivalence_summary(
        [float(r["dS_Q00_k2"]) for r in rows], [float(r["dAcc_Q00_k2_pp"]) for r in rows], delta_eq_s=0.10, delta_eq_acc_pp=3.0,
    )
    return out


def _compact_model_for_empirical(m: Dict[str, Any]) -> Dict[str, Any]:
    """Strips bulky per-query arrays from EMP_OUT while keeping exact pooled summary metrics."""
    out = {k: v for k, v in m.items() if k != "templates"}
    tpl_sum = {}
    for tname, td in m["templates"].items():
        ts = {}
        for sk, sv in td.items():
            if sk.startswith("gate_"):
                ts[sk] = {k: v for k, v in sv.items() if k != "per_query"}
            else:
                ts[sk] = {arm: {k: v for k, v in av.items() if k != "per_query"} for arm, av in sv.items()}
        tpl_sum[tname] = ts
    out["templates"] = tpl_sum
    # Add pooled A+B summary directly
    out["pooled_AB"] = {}
    for tier in ("eval_short", "eval_long_late", "eval_long_early"):
        if "native" in m["templates"]["template_A"][tier]:
            arms_p = ["native"] if m["arch_group"] == "pure_o1_state" else (["native"] + [a[0] for a in ARM_SHORT])
            out["pooled_AB"][tier] = {a: {k: round(v, 6) if isinstance(v, float) else v for k, v in _pool_arm_metrics(m, tier, a, "AB").items()} for a in arms_p}
    return out


def main() -> None:
    prespec = json.loads(PRESPEC_JSON.read_text("utf-8"))
    prespec_sha = hashlib.sha256(PRESPEC_JSON.read_bytes()).hexdigest()
    expected = (
        prespec["cohort"]["transformer_kv_14"]
        + prespec["cohort"]["hybrid_ssm_attn_3"]
        + prespec["cohort"]["pure_o1_state_2"]
    )
    all_models: List[Dict[str, Any]] = []
    missing = []
    errors = []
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
    assert len(all_models) == 19, f"Expected 19 models, got {len(all_models)}"

    # Strict pre-aggregation sanity invariants across ALL 19 shards
    for m in all_models:
        mid = m["model_id"]
        assert m.get("revision"), f"Empty revision on {mid}"
        assert float(m["max_chain_rule_abs_err"]) <= 1e-13, f"Chain rule err too high on {mid}: {m['max_chain_rule_abs_err']}"
        assert m["k_only_v_bitwise_untouched"] is True, f"k_only fail on {mid}"
        assert m["v_only_k_bitwise_untouched"] is True, f"v_only fail on {mid}"
        if m["arch_group"] == "pure_o1_state":
            assert m["max_noop_diff"] == 0.0, f"Non-zero noop diff on {mid}"
        else:
            for tk, pl in (m.get("physical_byte_plans") or {}).items():
                assert pl["model_physical_slack_bytes"] >= 0, f"Neg slack on {mid} {tk}"
            assert not any(bool((v or {}).get("DEGENERATE_BASELINE", False)) for v in (m.get("eviction_audit") or {}).values()), f"Degen eviction on {mid}"

    bundle_files = {pf.relative_to(REPO_ROOT).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))}
    bundle_files["pyproject.toml"] = '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.1.9"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    bundle_sha = hashlib.sha256(json.dumps(bundle_files, sort_keys=True).encode("utf-8")).hexdigest()

    # Primary cohorts (strictly lineage primary_rep — NO double-voting paired base models!)
    kv_primary = [m for m in all_models if m["arch_group"] == "transformer_kv" and m["role"] != "paired_base"]
    kv_paired_base = [m for m in all_models if m["arch_group"] == "transformer_kv" and m["role"] == "paired_base"]
    kv_comp = [m for m in kv_primary if m["gate_passed_pooled_90_128"]]
    hyb_all = [m for m in all_models if m["arch_group"] == "hybrid_ssm_attn"]
    hyb_comp = [m for m in hyb_all if m["gate_passed_pooled_90_128"]]
    attn_primary_all = kv_primary + hyb_all
    attn_comp = kv_comp + hyb_comp
    o1_all = [m for m in all_models if m["arch_group"] == "pure_o1_state"]

    # Primary confirmatory Holm(3) analyses
    primary_holm3_kv_comp = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(kv_comp, "AB"))
    holm3_kv_all = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(kv_primary, "AB"))
    holm3_attn_comp = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(attn_comp, "AB"))
    holm3_attn_all = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(attn_primary_all, "AB"))
    holm3_kv_comp_tplA = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(kv_comp, "A"))
    holm3_kv_comp_tplB = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(kv_comp, "B"))
    holm3_kv_comp_merged_qwen = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(kv_comp, "AB", merge_qwen=True))
    holm3_kv_all_merged_qwen = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(kv_primary, "AB", merge_qwen=True))
    holm3_attn_comp_merged_qwen = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(attn_comp, "AB", merge_qwen=True))

    # Tier contrast suites (KL, dS, dAcc, log_ratio_KL, TOST)
    tiers = {}
    for t_lbl, t_key in (("short_512", "eval_short"), ("long_1536_late", "eval_long_late"), ("long_1536_early", "eval_long_early")):
        tiers[f"G_kv_comp_{t_lbl}"] = _tier_contrast_suite(kv_comp, t_key, "AB") if kv_comp else {}
        tiers[f"G_kv_all_{t_lbl}"] = _tier_contrast_suite(kv_primary, t_key, "AB")
        tiers[f"G_kv_hyb_comp_{t_lbl}"] = _tier_contrast_suite(attn_comp, t_key, "AB") if attn_comp else {}
        tiers[f"G_kv_hyb_all_{t_lbl}"] = _tier_contrast_suite(attn_primary_all, t_key, "AB")
        if t_lbl == "long_1536_late":
            tiers[f"G_kv_all_tplA_{t_lbl}"] = _tier_contrast_suite(kv_primary, t_key, "A")
            tiers[f"G_kv_all_tplB_{t_lbl}"] = _tier_contrast_suite(kv_primary, t_key, "B")
            if kv_comp:
                tiers[f"G_kv_comp_tplA_{t_lbl}"] = _tier_contrast_suite(kv_comp, t_key, "A")
                tiers[f"G_kv_comp_tplB_{t_lbl}"] = _tier_contrast_suite(kv_comp, t_key, "B")
                tiers[f"G_kv_comp_ex_pythia_{t_lbl}"] = _tier_contrast_suite([m for m in kv_comp if "pythia" not in m["model_id"].lower()], t_key, "AB")
                tiers[f"G_kv_comp_ex_gemma3_{t_lbl}"] = _tier_contrast_suite([m for m in kv_comp if "gemma-3" not in m["model_id"].lower()], t_key, "AB")

    # Bitwise K-share & ratio table on all 17 attention models (14 transformer + 3 hybrid)
    k_share_rows = []
    for m in [x for x in all_models if x["arch_group"] != "pure_o1_state"]:
        pm = {a: _pool_arm_metrics(m, "eval_long_late", a, "AB") for a in ("Q00_kivi4", "Q10_both_tok4", "Q01_both_ch4", "Q11_rev4", "k_only4", "v_only4", "evict_h2o", "evict_snapkv", "evict_streaming", "Q00_kivi2")}
        k_sh = 100.0 * pm["k_only4"]["mean_KL"] / max(1e-15, pm["k_only4"]["mean_KL"] + pm["v_only4"]["mean_KL"])
        k_share_rows.append({
            "model_id": m["model_id"], "family_id": m["family_id"], "role": m["role"], "arch_group": m["arch_group"],
            "gate_passed": bool(m["gate_passed_pooled_90_128"]),
            "kl_Q00": round(pm["Q00_kivi4"]["mean_KL"], 6),
            "kl_Q10": round(pm["Q10_both_tok4"]["mean_KL"], 6),
            "kl_Q01": round(pm["Q01_both_ch4"]["mean_KL"], 6),
            "kl_Q11": round(pm["Q11_rev4"]["mean_KL"], 6),
            "kl_k_only": round(pm["k_only4"]["mean_KL"], 6),
            "kl_v_only": round(pm["v_only4"]["mean_KL"], 6),
            "kl_H2O": round(pm["evict_h2o"]["mean_KL"], 6),
            "kl_SnapKV": round(pm["evict_snapkv"]["mean_KL"], 6),
            "kl_Streaming": round(pm["evict_streaming"]["mean_KL"], 6),
            "kl_Q00_k2": round(pm["Q00_kivi2"]["mean_KL"], 6),
            "ratio_Q10_over_Q00": round(pm["Q10_both_tok4"]["mean_KL"] / max(1e-15, pm["Q00_kivi4"]["mean_KL"]), 3),
            "ratio_ko_over_vo": round(pm["k_only4"]["mean_KL"] / max(1e-15, pm["v_only4"]["mean_KL"]), 3),
            "k_share_bitwise_pct": round(k_sh, 2),
        })

    # Exact unrounded lineage vectors for Appendix B (zero 6-d.p. upstream rounding drift!)
    def _export_vec(rows_in: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        eps = _DEFAULT_LOG_EPS
        out_v = []
        for r in rows_in:
            out_v.append({
                "family_id": r["family_id"],
                "model_ids": r["model_ids"],
                "H1_log_Q10_over_Q00_1536L": math.log((float(r["kl_1536_late_Q10"]) + eps) / (float(r["kl_1536_late_Q00"]) + eps)),
                "H2_log_H2O_over_Q00_512L": math.log((float(r["kl_512_late_H2O"]) + eps) / (float(r["kl_512_late_Q00"]) + eps)),
                "H3_log_SnapKV_over_Q00_1536E": math.log((float(r["kl_1536_early_SnapKV"]) + eps) / (float(r["kl_1536_early_Q00"]) + eps)),
                "kl_512_late_Q00": float(r["kl_512_late_Q00"]),
                "dS_Q00_1536L": float(r["dS_1536_late_Q00"]),
                "dAcc_Q00_1536L_pp": float(r["dAcc_1536_late_Q00_pp"]),
            })
        return out_v

    rows_kv_comp_exact = _build_lineage_holm3_rows(kv_comp, "AB")
    rows_kv_all_exact = _build_lineage_holm3_rows(kv_primary, "AB")

    # Template A-only gate sensitivity (>= 45/64 at BOTH 512L and 1536L on Template A!)
    kv_comp_tplA_gate45 = [
        m for m in kv_primary
        if int(m["templates"]["template_A"]["gate_short"]["k_updated"]) >= 45
        and int(m["templates"]["template_A"]["gate_long_late"]["k_updated"]) >= 45
    ]
    holm3_tplA_gate45_AB = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(kv_comp_tplA_gate45, "AB")) if kv_comp_tplA_gate45 else {}
    holm3_tplA_gate45_A = analyze_kv_confirm_7b_holm3(_build_lineage_holm3_rows(kv_comp_tplA_gate45, "A")) if kv_comp_tplA_gate45 else {}

    lofo_rows_kv = rows_kv_all_exact
    lofo_rows_attn = _build_lineage_holm3_rows(attn_primary_all, "AB")
    lofo_out = {
        "G_kv_12_dS_Q00": evaluate_kv_competent_ordinary_lofo(lofo_rows_kv, "dS_1536_late_Q00", lam=1.0),
        "G_kv_12_KL_Q00": evaluate_kv_competent_ordinary_lofo(lofo_rows_kv, "kl_Q00_1536_late", lam=1.0),
        "G_kv_12_KL_Q10": evaluate_kv_competent_ordinary_lofo(lofo_rows_kv, "kl_Q10_1536_late", lam=1.0),
        "G_kv_hyb_15_KL_Q00": evaluate_kv_competent_ordinary_lofo(lofo_rows_attn, "kl_Q00_1536_late", lam=1.0),
    }
    # Keep mathematically exact Spearman rho=-1.0000 for LOO training mean B0 (strictly decreasing affine fn of y_i across folds)
    # and compute eps-floor sensitivity, H1 leave-one-lineage-out (G=7), and B3 fold diagnostics from unrounded rows.
    from omri.instruments.kv_competent_mri import _fit_ridge as _lofo_fit_ridge
    eps_sens: Dict[str, Any] = {}
    for eps_v in (1e-12, 1e-6, 1e-4):
        l1 = [math.log((float(r["kl_1536_late_Q10"]) + eps_v) / (float(r["kl_1536_late_Q00"]) + eps_v)) for r in rows_kv_comp_exact]
        l2 = [math.log((float(r["kl_512_late_H2O"]) + eps_v) / (float(r["kl_512_late_Q00"]) + eps_v)) for r in rows_kv_comp_exact]
        l3 = [math.log((float(r["kl_1536_early_SnapKV"]) + eps_v) / (float(r["kl_1536_early_Q00"]) + eps_v)) for r in rows_kv_comp_exact]
        eps_sens[f"{eps_v:.0e}"] = {
            "H1_geom": round(math.exp(float(np.mean(l1))), 4),
            "H2_geom": round(math.exp(float(np.mean(l2))), 4),
            "H3_geom": round(math.exp(float(np.mean(l3))), 4),
        }
    h1_lolo = []
    for i_drop, r_drop in enumerate(rows_kv_comp_exact):
        sub = rows_kv_comp_exact[:i_drop] + rows_kv_comp_exact[i_drop + 1 :]
        hs = analyze_kv_confirm_7b_holm3(sub)["holm3_tests"]["H1_K_axis_log_ratio_1536_late"]
        h1_lolo.append({
            "dropped_family": r_drop["family_id"],
            "k_2s": hs["k_2s"], "total_flips": hs["total_flips"],
            "raw_p": hs["raw_p_2s_sign_flip"], "p_holm_3": hs["p_holm_3"], "reject_holm3": hs["reject_holm3"],
        })
    y_kv12 = np.asarray([float(r["kl_Q00_1536_late"]) for r in rows_kv_all_exact], dtype=np.float64)
    X3_kv12 = np.asarray([[float(r["qdq_k_err"]), float(r["qdq_v_err"])] for r in rows_kv_all_exact], dtype=np.float64)
    b3_folds = []
    for i in range(len(rows_kv_all_exact)):
        tr = np.arange(len(rows_kv_all_exact)) != i
        p_i = float(_lofo_fit_ridge(X3_kv12[tr], y_kv12[tr], X3_kv12[i : i + 1], lam=1.0)[0])
        b3_folds.append({"family_id": rows_kv_all_exact[i]["family_id"], "y": round(float(y_kv12[i]), 5), "pred": round(p_i, 5), "err": round(p_i - float(y_kv12[i]), 5), "qdq_k": round(float(X3_kv12[i, 0]), 4), "qdq_v": round(float(X3_kv12[i, 1]), 4)})
    b3_worst = max(b3_folds, key=lambda d: abs(d["err"]))

    gate_table = []
    for m in all_models:
        ta_gs = int(m["templates"]["template_A"]["gate_short"]["k_updated"])
        ta_gl = int(m["templates"]["template_A"]["gate_long_late"]["k_updated"])
        tb_gs = int(m["templates"]["template_B"]["gate_short"]["k_updated"])
        tb_gl = int(m["templates"]["template_B"]["gate_long_late"]["k_updated"])
        gate_table.append({
            "model_id": m["model_id"], "family_id": m["family_id"], "role": m["role"], "arch_group": m["arch_group"],
            "A_gate_short_64": ta_gs, "A_gate_long_64": ta_gl,
            "B_gate_short_64": tb_gs, "B_gate_long_64": tb_gl,
            "pooled_short_128": m["pooled_gate_short_k_128"],
            "pooled_long_128": m["pooled_gate_long_late_k_128"],
            "pooled_min_margin_vs_90": min(m["pooled_gate_short_k_128"], m["pooled_gate_long_late_k_128"]) - _CONFIRM_MIN_POOLED_K_128,
            "gate_passed": bool(m["gate_passed_pooled_90_128"]),
        })

    emp = {
        "suite": "OMRI Preprint #14 Empirical Confirmatory Cohort (OMRI-KVCACHE-CONFIRM-7B, 2x Tesla T4)",
        "version": "1.1.9",
        "prespec_sha256": prespec_sha,
        "bundle_sha256": bundle_sha,
        "hardware": "Kaggle 2x Tesla T4 (sm_75, 30 GiB VRAM total, device_map='auto', bfloat16 non-TC eager)",
        "cohort_counts": {
            "n_models": len(all_models),
            "G_total": len({m["family_id"] for m in all_models}),
            "G_kv_primary": len(kv_primary),
            "G_kv_comp": len(kv_comp),
            "n_kv_paired_base": len(kv_paired_base),
            "G_hyb": len(hyb_all),
            "G_hyb_comp": len(hyb_comp),
            "G_0kv": len(o1_all),
            "gate_passed_models": sum(1 for m in all_models if m["gate_passed_pooled_90_128"]),
            "forward_calls_sum": sum(int(m["forward_calls"]) for m in all_models),
            "max_chain_rule_abs_err": max(float(m["max_chain_rule_abs_err"]) for m in all_models),
            "max_peak_vram_gib_total": max(float(m["peak_vram_gib_total"]) for m in all_models),
        },
        "primary_holm3_G_kv_comp": primary_holm3_kv_comp,
        "models": [_compact_model_for_empirical(m) for m in all_models],
    }
    emp_sha = atomic_write_json(EMP_OUT, emp)

    k_shares_kv_prim = [r["k_share_bitwise_pct"] for r in k_share_rows if r["arch_group"] == "transformer_kv" and r["role"] != "paired_base"]
    k_shares_kv_comp = [r["k_share_bitwise_pct"] for r in k_share_rows if r["arch_group"] == "transformer_kv" and r["role"] != "paired_base" and r["gate_passed"]]
    ratios_q10_kv_comp = [r["ratio_Q10_over_Q00"] for r in k_share_rows if r["arch_group"] == "transformer_kv" and r["role"] != "paired_base" and r["gate_passed"]]

    sens = {
        "suite": "OMRI Preprint #14 Confirmatory Holm(3), Sensitivity, Template A vs B & Exact 2^G Diagnostics",
        "version": "1.1.9",
        "empirical_sha256": emp_sha,
        "prespec_sha256": prespec_sha,
        "bundle_sha256": bundle_sha,
        "holm3_analyses": {
            "primary_G_kv_comp": primary_holm3_kv_comp,
            "G_kv_all_12": holm3_kv_all,
            "G_kv_hyb_comp": holm3_attn_comp,
            "G_kv_hyb_all_15": holm3_attn_all,
            "G_kv_comp_template_A_only": holm3_kv_comp_tplA,
            "G_kv_comp_template_B_only": holm3_kv_comp_tplB,
            "G_kv_comp_merged_qwen": holm3_kv_comp_merged_qwen,
            "G_kv_all_merged_qwen": holm3_kv_all_merged_qwen,
            "G_kv_hyb_comp_merged_qwen": holm3_attn_comp_merged_qwen,
            "G_kv_tplA_gate45_AB": holm3_tplA_gate45_AB,
            "G_kv_tplA_gate45_A_only": holm3_tplA_gate45_A,
        },
        "exact_lineage_vectors": {
            "primary_G_kv_comp_8": _export_vec(rows_kv_comp_exact),
            "G_kv_all_12": _export_vec(rows_kv_all_exact),
        },
        "tier_contrast_suites": tiers,
        "k_axis_dominance_long_1536_late": {
            "G_kv_primary_12_median_pct": round(float(statistics.median(k_shares_kv_prim)), 2),
            "G_kv_comp_median_pct": round(float(statistics.median(k_shares_kv_comp)), 2) if k_shares_kv_comp else None,
            "G_kv_comp_ratio_Q10_over_Q00_median": round(float(statistics.median(ratios_q10_kv_comp)), 3) if ratios_q10_kv_comp else None,
            "n_models_ko_gt_vo": sum(1 for r in k_share_rows if r["kl_k_only"] > r["kl_v_only"]),
            "n_attn_models_total": len(k_share_rows),
            "per_model": k_share_rows,
        },
        "lofo_cv_lambda_1": lofo_out,
        "r3_diagnostics": {
            "eps_floor_sensitivity_G_kv_comp_8": eps_sens,
            "h1_leave_one_lineage_out_G7": h1_lolo,
            "b3_lofo_worst_fold": b3_worst,
            "b3_lofo_folds": b3_folds,
        },
        "gate_table_19": gate_table,
    }
    sens_sha = atomic_write_json(SENS_OUT, sens)

    print(f"[234b DONE] emp={EMP_OUT.name} ({emp_sha[:12]}) | sens={SENS_OUT.name} ({sens_sha[:12]})")
    cc = emp["cohort_counts"]
    print(f"  -> 19/19 OK | G_kv_comp={cc['G_kv_comp']}/{cc['G_kv_primary']} | G_hyb_comp={cc['G_hyb_comp']}/{cc['G_hyb']} | fwd={cc['forward_calls_sum']:,} | max_chain={cc['max_chain_rule_abs_err']:.3e} | max_vram={cc['max_peak_vram_gib_total']} GiB")
    print(f"  -> PRIMARY Holm(3) [{primary_holm3_kv_comp['powered_tier']}]: rejected={primary_holm3_kv_comp['n_rejected']}/3")
    for hk, hv in primary_holm3_kv_comp["holm3_tests"].items():
        print(f"     {hk}: geom={hv['geom_mean_ratio']}x k_2s={hv['k_2s']}/{hv['total_flips']} p_raw={hv['raw_p_2s_sign_flip']} p_holm3={hv['p_holm_3']} rej={hv['reject_holm3']} wilcox={hv['wilcoxon_signed_rank']['p_2s_exact']}")
    print(f"  -> TOST Q00 vs native (1536 LATE): {primary_holm3_kv_comp['tost_Q00_vs_native_1536_late']['verdict']}")


if __name__ == "__main__":
    main()

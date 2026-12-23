#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p16_02b_aggregate.py`

1. Auto-merges any downloaded `_v3_raw/*.json`, `_v4_raw/*.json`, and optional `_v5_raw/*.json`
   (chunked prefill + pre-allocated `_PreallocFP16Cache` anti-strawman baseline + leak-free
   assertions + optional `EFFICIENT_ATTENTION` rerun) into `_paper16_shards/*.json` while
   preserving `v2` quality/gate/T512/T1536 data and storing `v2_orig_bs4_T4096_locked`.
2. Validates ALL 17 rule-compliant Paper #16 `Tesla T4 (sm_75, native FP16 + SDPA)` models
   (honestly recording `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` as post-load exclusion because
   `transformers 5.20.2` requires `trust_remote_code=True`, leaving `omri_paper16_prespec.json`
   untouched!).
3. Computes clean **`Holm(3)`** confirmatory statistics (`alpha = 0.05`; `Bonferroni(3)` alongside;
   exact `2^G` two-sided sign-flip, Wilcoxon, `10k BCa` sorted by `family_id`, `G < 8` downgrade;
   zero manipulation checks inside Holm!):
   - `H1_streaming_peak_kv_delta_log_ratio`: `ln(peak_KV_delta(Triton_stream) / peak_KV_delta(FP16_static))`
   - `H2_quality_packed_kivi_minus_matched_h2o_kl`: `KL(PackedInt4_KIVI) - KL(matched_byte_H2O_FP16)`
   - `H3_decode32_latency_log_ratio_triton_vs_fp16`: `ln(t_decode_32(Triton_stream) / t_decode_32(FP16_static))`
   PLUS exact `4-way` allocator decomposition (per-GPU & sum), `65/65` storage cell manifest,
   `weights_baseline_alloc_b` vs `2 * total_parameters` CPU-offload audit, `T4` `torch.equal(uint16)`
   roundtrip summary, `H2O` exact byte-budget examples, `geom_mean_ratio` + `median_ratio`,
   `H2` drop-`phi4` (`G=12`) sensitivity, and `52`-module SHA-256 manifest.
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
from omri.instruments.kv_competent_mri import _exact_two_sided_sign_flip_p  # noqa: E402
from omri.instruments.kv_confirm_7b_mri import (  # noqa: E402
    compute_bca_bootstrap_ci95,
    compute_exact_wilcoxon_signed_rank_p,
)
from omri.instruments.kv_packed_int4_mri import (  # noqa: E402
    analyze_packed_int4_holm3,
    compute_packed_int4_analytical_bytes,
)

PRESPEC_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper16_prespec.json"
SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper16_shards"
V3_RAW_DIR = SHARD_DIR / "_v3_raw"
V4_RAW_DIR = SHARD_DIR / "_v4_raw"
V5_RAW_DIR = SHARD_DIR / "_v5_raw"
T4_VERIFY_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_v1_2_1_t4_verification_report.json"
EXT_PARITY_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_v1_2_1_extended_parity_t4.json"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper16_packed_int4_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper16_sensitivity_and_stats.json"

POST_LOAD_EXCLUDED = {
    "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct": "Requires trust_remote_code=True in transformers 5.20.2 (violates pre-declared inclusion rule; discovered at model load time)"
}


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", mid)


def _merge_raw_passes() -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for rdir, key_name in ((V3_RAW_DIR, "v3_systems"), (V4_RAW_DIR, "v4_systems"), (V5_RAW_DIR, "v5_systems")):
        n_m = 0
        if not rdir.is_dir():
            counts[key_name] = 0
            continue
        for vp in sorted(rdir.glob("*.json")):
            vo = json.loads(vp.read_text("utf-8"))
            if vo.get("status") != "OK":
                continue
            tp = SHARD_DIR / vp.name
            if not tp.is_file():
                continue
            orig = json.loads(tp.read_text("utf-8"))
            if orig.get("status") != "OK":
                continue
            orig.setdefault("systems", {})
            for ck, cv in (vo.get(key_name) or {}).items():
                if ck == "bs4_T4096_locked" and ck in orig["systems"] and "v2_orig_bs4_T4096_locked" not in orig:
                    orig["v2_orig_bs4_T4096_locked"] = orig["systems"][ck]
                if key_name == "v5_systems" and ck == "bs4_T4096_locked" and "v4_orig_bs4_T4096_locked" not in orig:
                    orig["v4_orig_bs4_T4096_locked"] = orig["systems"][ck]
                orig["systems"][ck] = cv
            if key_name == "v5_systems":
                orig["v5_efficient_sdpa_patched"] = True
                orig["v5_triton_version"] = str(vo.get("triton_version") or orig.get("triton_version") or "")
                orig["v5_torch_version"] = str(vo.get("torch_version") or "")
                orig["v5_transformers_version"] = str(vo.get("transformers_version") or orig.get("transformers_version") or "")
                orig["v5_sdpa_mode"] = str(vo.get("sdpa_mode") or "efficient_attention")
                if "hf_device_map_clean" in vo:
                    orig["hf_device_map_clean"] = bool(vo["hf_device_map_clean"])
                    orig["hf_device_map_values"] = vo.get("hf_device_map_values")
            elif key_name == "v4_systems":
                orig["v4_leak_free_patched"] = True
                orig["v4_triton_version"] = str(vo.get("triton_version") or orig.get("triton_version") or "")
                orig["v4_transformers_version"] = str(vo.get("transformers_version") or orig.get("transformers_version") or "")
                if vo.get("torch_version"):
                    orig["v4_torch_version"] = str(vo["torch_version"])
            else:
                orig["v3_static_patched"] = True
            atomic_write_json(tp, orig)
            n_m += 1
        counts[key_name] = n_m
    return counts


def _exact_sign_flip_stats(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(x) for x in vals]
    g = len(arr)
    if g == 0:
        return {"G": 0}
    tot = 1 << g
    obs = sum(arr)
    obs_abs = abs(obs)
    tol = 1e-12 * max(1.0, sum(abs(x) for x in arr))
    if g <= 16:
        c2 = sum(1 for bits in range(tot) if abs(sum(arr[i] if ((bits >> i) & 1) else -arr[i] for i in range(g))) >= obs_abs - tol)
        p2 = c2 / tot
    else:
        c2 = None
        p2 = _exact_two_sided_sign_flip_p(arr)
    return {
        "G": g,
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "geom_mean_ratio_exp_mean": round(float(math.exp(float(np.mean(arr)))), 4),
        "median_ratio_exp_median": round(float(math.exp(float(np.median(arr)))), 4),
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


def _extract_primary_row(m: Dict[str, Any]) -> Dict[str, Any]:
    c = (m.get("systems") or {}).get("bs4_T4096_locked") or {}
    wb = [int(x) for x in (m.get("weights_baseline_alloc_b") or [])]
    tot_p = int(m.get("total_parameters") or 0)
    sys_tri = str(m.get("v5_triton_version") or m.get("v4_triton_version") or m.get("triton_version") or "")
    sys_torch = str(m.get("v5_torch_version") or m.get("v4_torch_version") or "")
    row: Dict[str, Any] = {
        "model_id": m["model_id"],
        "family_id": m["family_id"],
        "group": m["group"],
        "gpu_tier": m["gpu_tier"],
        "kvh": int(m.get("kvh", 0)),
        "head_dim": int(m.get("head_dim", 0)),
        "n_layers": int(m.get("n_layers", 0)),
        "total_parameters": tot_p,
        "weights_baseline_alloc_b": wb,
        "weights_sum_b": sum(wb),
        "weights_fp16_theoretical_b": tot_p * 2,
        "weights_overhead_vs_2N_b": sum(wb) - (tot_p * 2),
        "hf_device_map_clean": m.get("hf_device_map_clean"),
        "sys_pass": "v5_efficient_sdpa" if m.get("v5_efficient_sdpa_patched") else ("v4_leak_free" if m.get("v4_leak_free_patched") else "v2"),
        "sys_triton_version": sys_tri,
        "sys_torch_version": sys_torch,
        "attn_type": "MHA_kvh32" if int(m.get("kvh", 0)) >= 32 else "GQA_le8",
        "fp16_finite_ok": bool(m.get("fp16_finite_ok", False)),
        "gate_acc_pct": float((m.get("gate_T4096") or {}).get("acc_pct", 0.0)),
        "gate_k_updated": int((m.get("gate_T4096") or {}).get("k_updated", 0)),
        "gate_n_queries": int((m.get("gate_T4096") or {}).get("n_queries", 0)),
        "bs4_status": str(c.get("status") or "MISSING"),
        "v3_static_patched": bool(m.get("v3_static_patched", False)),
        "triton_used_k": bool(((c.get("packed_kivi") or {}).get("triton_used_k"))),
        "triton_used_v": bool(((c.get("packed_kivi") or {}).get("triton_used_v"))),
    }
    if c.get("status") == "OK":
        nat = c["fp16_native"]
        pk = c["packed_kivi"]
        tm = c.get("timing") or {}
        ns_obj = nat.get("decode_peak_static") or nat["decode_peak"]
        nd_obj = nat["decode_peak"]
        pr_obj = pk["decode_peak_triton_raw"]
        nat_pk_dyn = int(nd_obj["sum_peak_delta_b"])
        nat_pk_stat = int(ns_obj["sum_peak_delta_b"])
        tri_pk = int(pk["decode_peak_triton_net_b"])
        eag_pk = int(pk["decode_peak_eager_net_b"])
        nat_dyn_ms = float(tm["fp16_native"]["median_ms_step"])
        nat_stat_ms = float((tm.get("fp16_static") or tm["fp16_native"])["median_ms_step"])
        nat_stat_iqr = float((tm.get("fp16_static") or tm["fp16_native"])["iqr_ms_step"])
        tri_ms = float(tm["triton_stream"]["median_ms_step"])
        eag_ms = float(tm["eager_stream_n5"]["median_ms_step"]) if tm.get("eager_stream_n5") else None
        eag_iqr = float(tm["eager_stream_n5"]["iqr_ms_step"]) if tm.get("eager_stream_n5") else None
        q = m.get("quality_T4096") or {}
        kl_pk = q.get("packed_kivi", {}).get("mean_KL")
        kl_h2o = q.get("h2o_matched_bytes", {}).get("mean_KL")
        kl_q10 = q.get("packed_q10", {}).get("mean_KL")
        kl_fk = q.get("fake_qdq_kivi", {}).get("mean_KL")
        kl_st = q.get("streaming_matched_bytes", {}).get("mean_KL")
        full_ab = pk.get("full_unpack_ablation_peak") or {}
        row.update({
            "eligible_holm3": bool(kl_pk is not None and kl_h2o is not None and nat_pk_stat > 0 and tri_pk > 0 and nat_stat_ms > 0 and tri_ms > 0),
            "nat_persistent_b": int(nat["persistent_storage_b"]),
            "nat_logical_b": int(nat.get("logical_kv_b", nat["persistent_storage_b"])),
            "pk_persistent_b": int(pk["persistent_storage_b"]),
            "pk_analytical_b": int(pk["analytical_bytes"]),
            "exact_storage_match_analytical": bool(pk["exact_storage_match_analytical"]),
            "leak_check_delta_b": int(pk.get("leak_check_delta_b", 0)),
            "workspace_1layer_b": int(pk["workspace_1layer_bytes"]),
            "nat_steady_b": int(nat["steady_post_prefill"]["sum_alloc_delta_b"]),
            "nat_static_alloc_delta_b": int(ns_obj["sum_alloc_delta_b"]),
            "pk_steady_only_b": int(pk["steady_post_pack_net_b"]),
            "pk_steady_plus_ws_b": int(pk["steady_post_pack_plus_ws_b"]),
            "pk_triton_alloc_delta_b": int(pr_obj["sum_alloc_delta_b"]),
            "nat_decode_peak_b": nat_pk_stat,
            "nat_decode_peak_dynamic_b": nat_pk_dyn,
            "pk_decode_peak_triton_b": tri_pk,
            "pk_decode_peak_eager_b": eag_pk,
            "nat_reserved_b": int(ns_obj["sum_reserved_b"]),
            "pk_reserved_b": int(pr_obj["sum_reserved_b"]),
            "nat_inactive_split_b": int(ns_obj["sum_inactive_split_b"]),
            "pk_inactive_split_b": int(pr_obj["sum_inactive_split_b"]),
            "nat_per_gpu": ns_obj.get("per_gpu") or [],
            "pk_per_gpu": pr_obj.get("per_gpu") or [],
            "full_unpack_peak_b": int(full_ab["sum_peak_delta_b"]) if "sum_peak_delta_b" in full_ab else None,
            "full_unpack_status": str(full_ab.get("status", "OK")),
            "compression_storage_x": round(int(nat["persistent_storage_b"]) / max(1, int(pk["persistent_storage_b"])), 4),
            "compression_decode_peak_x": round(nat_pk_stat / max(1, tri_pk), 4),
            "compression_decode_peak_vs_dyn_x": round(nat_pk_dyn / max(1, tri_pk), 4),
            "nat_median_ms_step": nat_stat_ms,
            "nat_iqr_ms_step": nat_stat_iqr,
            "nat_dyn_median_ms_step": nat_dyn_ms,
            "tri_median_ms_step": tri_ms,
            "tri_iqr_ms_step": float(tm["triton_stream"]["iqr_ms_step"]),
            "eag_median_ms_step": eag_ms,
            "eag_iqr_ms_step": eag_iqr,
            "speedup_triton_vs_eager": round(eag_ms / max(1e-6, tri_ms), 4) if eag_ms else None,
            "overhead_triton_vs_fp16_x": round(tri_ms / max(1e-6, nat_stat_ms), 4),
            "overhead_triton_vs_dyn_x": round(tri_ms / max(1e-6, nat_dyn_ms), 4),
            "kl_packed_kivi": float(kl_pk) if kl_pk is not None else None,
            "kl_packed_q10": float(kl_q10) if kl_q10 is not None else None,
            "kl_fake_qdq_kivi": float(kl_fk) if kl_fk is not None else None,
            "kl_h2o_matched_bytes": float(kl_h2o) if kl_h2o is not None else None,
            "kl_streaming_matched_bytes": float(kl_st) if kl_st is not None else None,
            "acc_native_pct": float(q.get("native", {}).get("acc_pct", 0.0)),
            "acc_packed_kivi_pct": float(q.get("packed_kivi", {}).get("acc_pct", 0.0)),
            "acc_packed_q10_pct": float(q.get("packed_q10", {}).get("acc_pct", 0.0)),
            "acc_h2o_matched_pct": float(q.get("h2o_matched_bytes", {}).get("acc_pct", 0.0)),
            "acc_streaming_matched_pct": float(q.get("streaming_matched_bytes", {}).get("acc_pct", 0.0)),
            "parity_max_abs_logit_diff": float((m.get("parity_packed_vs_fake_qdq") or {}).get("max_abs_logit_diff", 0.0)),
            "parity_top1_match_all": bool((m.get("parity_packed_vs_fake_qdq") or {}).get("top1_match_all", False)),
            "H1_streaming_peak_kv_delta_log_ratio": math.log(tri_pk / nat_pk_stat) if (nat_pk_stat > 0 and tri_pk > 0) else None,
            "H2_quality_packed_kivi_minus_matched_h2o_kl": (float(kl_pk) - float(kl_h2o)) if (kl_pk is not None and kl_h2o is not None) else None,
            "H3_decode32_latency_log_ratio_triton_vs_fp16": math.log(tri_ms / nat_stat_ms) if (nat_stat_ms > 0 and tri_ms > 0) else None,
            "H1_vs_dyn_log_ratio": math.log(tri_pk / nat_pk_dyn) if (nat_pk_dyn > 0 and tri_pk > 0) else None,
            "H3_vs_dyn_log_ratio": math.log(tri_ms / nat_dyn_ms) if (nat_dyn_ms > 0 and tri_ms > 0) else None,
        })
    else:
        row["eligible_holm3"] = False
        row["bs4_error"] = str(c.get("error", ""))[:160]
    return row


def _compact_model(m: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(m)
    if "quality_T4096" in m:
        out["quality_T4096"] = {a: {k: v for k, v in av.items() if k not in ("per_query_kl", "per_query_cu")} for a, av in m["quality_T4096"].items()}
    return out


def _compute_h2o_budget_examples(p_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    ex = []
    seen = set()
    for r in p_rows:
        key = (int(r["kvh"]), int(r["head_dim"]))
        if key in seen:
            continue
        seen.add(key)
        kvh, hd = key
        kl = 4096
        bud = compute_packed_int4_analytical_bytes(1, kvh, kl, hd, 32, 32, 2, "per_channel", "per_token")
        bpt = 2 * kvh * hd * 2
        oh_b = 4 * kl
        avail = max(bpt * 8, bud["packed_total_bytes"] - oh_b)
        kk = min(kl, avail // bpt)
        while kk > 8 and (kk * bpt + oh_b + kk * 4) > bud["packed_total_bytes"]:
            kk -= 1
        ex.append({
            "example_family": r["family_id"],
            "kvh": kvh, "head_dim": hd, "seq_len": kl, "bpt_bytes": bpt,
            "packed_layer_bytes": bud["packed_total_bytes"],
            "native_layer_bytes": bud["native_bytes"],
            "h2o_score_vec_bytes": oh_b,
            "h2o_idx_vec_bytes": kk * 4,
            "h2o_kept_tokens": kk,
            "h2o_total_bytes": kk * bpt + oh_b + kk * 4,
            "h2o_slack_bytes": bud["packed_total_bytes"] - (kk * bpt + oh_b + kk * 4),
            "per_head_h2o_would_score_bytes": 4 * kvh * kl,
        })
    return ex


def main() -> None:
    merge_counts = _merge_raw_passes()
    prespec = json.loads(PRESPEC_JSON.read_text("utf-8"))
    prespec_sha = hashlib.sha256(PRESPEC_JSON.read_bytes()).hexdigest()
    expected = [
        sp for sp in (
            prespec["cohort"]["primary_G_kv_full_14"]
            + prespec["cohort"]["swa_controls_3"]
            + prespec["cohort"]["zero_kv_control_1"]
        )
        if sp["model_id"] not in POST_LOAD_EXCLUDED
    ]
    all_models: List[Dict[str, Any]] = []
    missing, errors = [], []
    for sp in expected:
        sf = SHARD_DIR / f"{_safe_name(sp['model_id'])}.json"
        if not sf.is_file():
            missing.append(sp["model_id"]); continue
        obj = json.loads(sf.read_text("utf-8"))
        if obj.get("status") != "OK":
            errors.append((sp["model_id"], obj.get("error", "")[:160])); continue
        all_models.append(obj)
    assert not missing, f"Missing shards ({len(missing)}): {missing}"
    assert not errors, f"Errored shards ({len(errors)}): {errors}"

    tf_versions = sorted({str(m.get("transformers_version", "")) for m in all_models})
    triton_versions = sorted({str(m.get("triton_version", "")) for m in all_models})
    sys_triton_versions = sorted({str(m.get("v5_triton_version") or m.get("v4_triton_version") or m.get("triton_version") or "") for m in all_models if m.get("group") == "primary_G_kv"})
    sys_passes_used = sorted({("v5_efficient_sdpa" if m.get("v5_efficient_sdpa_patched") else ("v4_leak_free" if m.get("v4_leak_free_patched") else "v2")) for m in all_models if m.get("group") == "primary_G_kv"})

    storage_manifest: List[Dict[str, Any]] = []
    n_exact_ok = n_exact_tot = 0
    n_finite_parity_ok = n_finite_models = 0
    for m in all_models:
        mid = m["model_id"]
        assert m.get("revision"), f"Empty revision on {mid}"
        if m["group"] == "zero_kv_control":
            assert m.get("linear_exclusion_ok") is True and int(m.get("inferred_attn_layer_count", -1)) == 0
            assert m.get("max_noop_diff") == 0.0
        else:
            assert float(m.get("max_chain_rule_abs_err", 1.0)) <= 1e-13, f"Chain err on {mid}"
            if m.get("fp16_finite_ok"):
                n_finite_models += 1
                assert float((m.get("parity_packed_vs_fake_qdq") or {}).get("max_abs_logit_diff", 1.0)) == 0.0, f"pk!=fake on {mid}"
                assert bool((m.get("parity_packed_vs_fake_qdq") or {}).get("top1_match_all", False)), f"top1 mismatch on {mid}"
                n_finite_parity_ok += 1
            for ck, cv in sorted((m.get("systems") or {}).items()):
                if cv.get("status") == "OK":
                    n_exact_tot += 1
                    pk = cv["packed_kivi"]
                    nat_p = int(cv["fp16_native"]["persistent_storage_b"])
                    pk_p = int(pk["persistent_storage_b"])
                    ana_p = int(pk["analytical_bytes"])
                    ok_e = bool(pk["exact_storage_match_analytical"]) and (pk_p == ana_p)
                    assert ok_e, f"Storage mismatch {mid} {ck}: {pk_p} vs {ana_p}"
                    n_exact_ok += 1
                    storage_manifest.append({
                        "model_id": mid, "cell": ck,
                        "nat_persistent_b": nat_p, "pk_persistent_b": pk_p, "analytical_b": ana_p, "exact_match": ok_e,
                    })

    primary_raw = [m for m in all_models if m["group"] == "primary_G_kv"]
    swa_raw = [m for m in all_models if m["group"] == "swa_control"]
    o1_raw = [m for m in all_models if m["group"] == "zero_kv_control"]
    p_rows = sorted((_extract_primary_row(m) for m in primary_raw), key=lambda r: r["family_id"])
    elig_rows = [r for r in p_rows if r.get("eligible_holm3")]
    oom_rows = [r["model_id"] for r in p_rows if not r.get("eligible_holm3")]

    holm_primary = analyze_packed_int4_holm3(elig_rows)
    # Attach explicit geom_mean_ratio & median_ratio for log-ratio hypotheses H1 and H3
    for hk in ("H1_streaming_peak_kv_delta_log_ratio", "H3_decode32_latency_log_ratio_triton_vs_fp16"):
        hv = holm_primary["holm3_tests"][hk]
        hv["geom_mean_ratio_exp_mean"] = round(float(math.exp(float(hv["mean"]))), 4)
        hv["median_ratio_exp_median"] = round(float(math.exp(float(hv["median"]))), 4)

    strata = {
        "primary_all_eligible": holm_primary,
        "fp16_finite_only": analyze_packed_int4_holm3([r for r in elig_rows if r["fp16_finite_ok"]]),
        "gate_pass_70pct_only": analyze_packed_int4_holm3([r for r in elig_rows if r["gate_acc_pct"] >= 70.0]),
        "tier_1xT4": analyze_packed_int4_holm3([r for r in elig_rows if r["gpu_tier"] == "1xT4"]),
        "tier_2xT4": analyze_packed_int4_holm3([r for r in elig_rows if r["gpu_tier"] == "2xT4"]),
        "attn_GQA_le8": analyze_packed_int4_holm3([r for r in elig_rows if r["attn_type"] == "GQA_le8"]),
        "attn_MHA_kvh32": analyze_packed_int4_holm3([r for r in elig_rows if r["attn_type"] == "MHA_kvh32"]),
        "triton_both_kv_only": analyze_packed_int4_holm3([r for r in elig_rows if r["triton_used_k"] and r["triton_used_v"]]),
    }
    for sk, sv in strata.items():
        sv["tier_gated_reject_note"] = (
            "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES overrides nominal p_holm_3 < 0.05 (reject_holm3=false when G < 8)"
            if sv["confirmatory_tier"] != "CONFIRMATORY_GE8" else "G >= 8 tier eligible for alpha=0.05 rejection"
        )

    lolo = []
    for dr in elig_rows:
        rh = analyze_packed_int4_holm3([r for r in elig_rows if r["family_id"] != dr["family_id"]])["holm3_tests"]
        lolo.append({"dropped": dr["family_id"], "H1_p_holm3": rh["H1_streaming_peak_kv_delta_log_ratio"]["p_holm_3"], "H2_p_holm3": rh["H2_quality_packed_kivi_minus_matched_h2o_kl"]["p_holm_3"], "H3_p_holm3": rh["H3_decode32_latency_log_ratio_triton_vs_fp16"]["p_holm_3"]})

    h2_no_phi4_rows = [r for r in elig_rows if r["family_id"] != "phi4"]
    h2_no_phi4_stats = analyze_packed_int4_holm3(h2_no_phi4_rows)["holm3_tests"]["H2_quality_packed_kivi_minus_matched_h2o_kl"]

    q10_minus_kivi = [r["kl_packed_q10"] - r["kl_packed_kivi"] for r in elig_rows if r.get("kl_packed_q10") is not None]
    tri_vs_eag = [math.log(r["tri_median_ms_step"] / r["eag_median_ms_step"]) for r in elig_rows if r.get("eag_median_ms_step")]
    kivi_vs_stream = [r["kl_packed_kivi"] - r["kl_streaming_matched_bytes"] for r in elig_rows if r.get("kl_streaming_matched_bytes") is not None]
    h1_vs_dyn = [r["H1_vs_dyn_log_ratio"] for r in elig_rows if r.get("H1_vs_dyn_log_ratio") is not None]
    h3_vs_dyn = [r["H3_vs_dyn_log_ratio"] for r in elig_rows if r.get("H3_vs_dyn_log_ratio") is not None]

    swa_summary = []
    for m in swa_raw:
        q = m.get("quality_T4096") or {}
        c1 = (m.get("systems") or {}).get("bs1_T4096") or {}
        c8 = (m.get("systems") or {}).get("bs1_T8192") or {}
        swa_summary.append({
            "model_id": m["model_id"], "family_id": m["family_id"], "sliding_window": m.get("sliding_window"),
            "fp16_finite_ok": bool(m.get("fp16_finite_ok")), "gate_acc_pct": (m.get("gate_T4096") or {}).get("acc_pct"),
            "bs1_T4096_status": c1.get("status"), "bs1_T4096_storage_x": (c1.get("packed_kivi") or {}).get("compression_storage_x"),
            "bs1_T4096_peak_x": (c1.get("packed_kivi") or {}).get("compression_decode_peak_x"),
            "bs1_T8192_storage_x": (c8.get("packed_kivi") or {}).get("compression_storage_x"),
            "bs1_T8192_status": c8.get("status"), "bs1_T8192_error": str(c8.get("error", ""))[:120],
            "kl_packed_kivi": (q.get("packed_kivi") or {}).get("mean_KL"), "kl_h2o_matched": (q.get("h2o_matched_bytes") or {}).get("mean_KL"),
            "kl_packed_q10": (q.get("packed_q10") or {}).get("mean_KL"),
            "parity_max_abs_logit_diff": (m.get("parity_packed_vs_fake_qdq") or {}).get("max_abs_logit_diff"),
        })

    # Clean-room T4 torch.equal(uint16) roundtrip summary
    t4_rt_summary: Dict[str, Any] = {}
    if T4_VERIFY_JSON.is_file():
        t4o = json.loads(T4_VERIFY_JSON.read_text("utf-8"))
        rt = t4o.get("packed_int4_cuda_roundtrip") or {}
        t4_rt_summary = {
            "gpu_environment": t4o.get("gpu_environment"),
            "triton_available": bool(t4o.get("triton_available")),
            "all_passed": bool(rt.get("all_passed")),
            "n_boundary_rows": len(rt.get("rows") or []),
            "n_exact_bit_eq": sum(1 for x in (rt.get("rows") or []) if x.get("triton_bit_eq") and x.get("k_max_diff") == 0.0 and x.get("v_max_diff") == 0.0),
            "n_exact_byte_match": sum(1 for x in (rt.get("rows") or []) if x.get("exact_byte_match")),
            "check_method": "torch.equal(kt.view(torch.uint16), ku.view(torch.uint16)) & same for v",
        }

    ext_par_summary: Dict[str, Any] = {}
    if EXT_PARITY_JSON.is_file():
        ext_par_summary = json.loads(EXT_PARITY_JSON.read_text("utf-8"))

    # Per-model storage cell counts for Table 1a & Table 6
    cell_counts: Dict[str, int] = {}
    for sm in storage_manifest:
        cell_counts[sm["model_id"]] = cell_counts.get(sm["model_id"], 0) + 1
    for r in p_rows:
        r["exact_storage_cell_count"] = cell_counts.get(r["model_id"], 0)

    bundle_files = {pf.relative_to(REPO_ROOT).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))}
    bundle_files["pyproject.toml"] = '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.2.1"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    bundle_sha = hashlib.sha256(json.dumps(bundle_files, sort_keys=True).encode("utf-8")).hexdigest()
    mod_manifest = [pf.relative_to(REPO_ROOT).as_posix() for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))]

    emp_payload = {
        "schema_version": "1.2.1", "prespec_id": prespec["prespec_id"], "prespec_sha256": prespec_sha,
        "omri_bundle_sha256": bundle_sha, "omri_python_modules_count": len(mod_manifest), "omri_module_manifest": mod_manifest,
        "raw_pass_merge_counts": merge_counts, "sys_passes_used_primary": sys_passes_used,
        "transformers_versions_observed": tf_versions, "triton_versions_observed": triton_versions,
        "v4_systems_triton_versions_observed": sys_triton_versions,
        "post_load_excluded_by_rule": POST_LOAD_EXCLUDED,
        "n_models_total": len(all_models), "n_primary_G_kv": len(primary_raw),
        "n_primary_eligible_holm3": len(elig_rows), "oom_or_ineligible_primary": oom_rows,
        "n_swa_controls": len(swa_raw), "n_zero_kv_controls": len(o1_raw),
        "exact_storage_cells_verified": f"{n_exact_ok}/{n_exact_tot}",
        "finite_logit_parity_verified": f"{n_finite_parity_ok}/{n_finite_models}",
        "mamba2_zero_kv_verified": True,
        "t4_cuda_triton_uint16_roundtrip": t4_rt_summary,
        "extended_head_dim_parity_t4": ext_par_summary,
        "exact_storage_counts_per_model": cell_counts,
        "h2o_matched_byte_examples": _compute_h2o_budget_examples(p_rows),
        "exact_storage_manifest": storage_manifest,
        "primary_baseline_arm": "fp16_static (pre-allocated contiguous buffer, zero torch.cat per step)",
        "primary_holm3_G_kv": holm_primary, "primary_rows": p_rows,
        "swa_controls_summary": swa_summary, "zero_kv_controls": o1_raw,
        "models": [_compact_model(m) for m in all_models],
    }
    sens_payload = {
        "schema_version": "1.2.1", "prespec_id": prespec["prespec_id"], "prespec_sha256": prespec_sha,
        "transformers_versions_observed": tf_versions, "triton_versions_observed": triton_versions,
        "v4_systems_triton_versions_observed": sys_triton_versions,
        "statistical_reproducibility_params": {
            "bca_rng": "numpy.random.default_rng(20261230) (PCG64)",
            "bca_n_boot": 10000,
            "bca_sort_order": "family_id ascending",
            "bca_quantile_method": "numpy.quantile default (linear)",
            "bca_inv_norm": "Acklam rational approximation (~1e-9)",
            "bca_acceleration": "delete-1 jackknife",
            "sign_flip_tail_tol_primary": "1e-15 on mean (kv_competent_mri.py)",
            "sign_flip_tail_tol_secondary": "1e-12 * max(1.0, sum(|x|)) on sum",
            "wilcoxon_zero_and_tie_tol": "1e-15; w_stat = min(W+, W-); tail tol 1e-12",
            "tost_equivalence_test": "NOT_TESTED (no equivalence margin prespecified)",
        },
        "primary_holm3": holm_primary, "sensitivity_strata": strata, "lolo_drop_one": lolo,
        "h2_drop_phi4_G12_sensitivity": h2_no_phi4_stats,
        "lolo_h2_p_range": [min(x["H2_p_holm3"] for x in lolo), max(x["H2_p_holm3"] for x in lolo)],
        "secondary_outside_holm_uncorrected_5_tests": {
            "kl_Q10_minus_KIVI": _exact_sign_flip_stats(q10_minus_kivi),
            "kl_KIVI_minus_Streaming_matched": _exact_sign_flip_stats(kivi_vs_stream),
            "log_latency_Triton_over_Eager_bs4": _exact_sign_flip_stats(tri_vs_eag),
            "H1_vs_DynamicCache_cat_log_ratio": _exact_sign_flip_stats(h1_vs_dyn),
            "H3_vs_DynamicCache_cat_log_ratio": _exact_sign_flip_stats(h3_vs_dyn),
        },
        # Keep backward-compatible key alias for external scripts
        "secondary_outside_holm": {
            "kl_Q10_minus_KIVI": _exact_sign_flip_stats(q10_minus_kivi),
            "kl_KIVI_minus_Streaming_matched": _exact_sign_flip_stats(kivi_vs_stream),
            "log_latency_Triton_over_Eager_bs4": _exact_sign_flip_stats(tri_vs_eag),
            "H1_vs_DynamicCache_cat_log_ratio": _exact_sign_flip_stats(h1_vs_dyn),
            "H3_vs_DynamicCache_cat_log_ratio": _exact_sign_flip_stats(h3_vs_dyn),
        },
        "exact_lineage_vectors": {
            "H1_streaming_peak_kv_delta_log_ratio": {r["family_id"]: r["H1_streaming_peak_kv_delta_log_ratio"] for r in elig_rows},
            "H2_quality_packed_kivi_minus_matched_h2o_kl": {r["family_id"]: r["H2_quality_packed_kivi_minus_matched_h2o_kl"] for r in elig_rows},
            "H3_decode32_latency_log_ratio_triton_vs_fp16": {r["family_id"]: r["H3_decode32_latency_log_ratio_triton_vs_fp16"] for r in elig_rows},
        },
    }
    s1 = atomic_write_json(EMP_OUT, emp_payload)
    s2 = atomic_write_json(SENS_OUT, sens_payload)
    print(f"[AGG DONE] merges={merge_counts} emp={s1[:16]} sens={s2[:16]} G_elig={len(elig_rows)}/{len(primary_raw)} storage={n_exact_ok}/{n_exact_tot} finite_parity={n_finite_parity_ok}/{n_finite_models} tf={tf_versions} sys_tri={sys_triton_versions} passes={sys_passes_used}")
    for hk, hv in holm_primary["holm3_tests"].items():
        print(f"  {hk}: G={hv['G']} mean={hv['mean']} med={hv['median']} gmr={hv.get('geom_mean_ratio_exp_mean')} medr={hv.get('median_ratio_exp_median')} pos/neg={hv['n_pos']}/{hv['n_neg']} p_raw={hv['raw_p_2s_sign_flip']} p_holm3={hv['p_holm_3']} p_bonf3={hv['p_bonf_3']} rej={hv['reject_holm3']}")


if __name__ == "__main__":
    main()

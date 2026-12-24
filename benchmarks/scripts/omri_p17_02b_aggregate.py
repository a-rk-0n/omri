#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p17_02b_aggregate.py`

Pure-NumPy aggregator & statistical sensitivity suite for
**OMRI Preprint #17 (`OMRI-ISOLATED-RECENT-SWEEP`, `v1.2.2`)**.
Reads `results/sprint3_live/_paper17_shards/*.json`, validates SHA-256 provenance,
enforces the immutable 32-pair (`>= 48/64`, `finite=True`) `full_fp16` competence gate,
and emits:
  - `results/sprint3_live/omri_paper17_isolated_recent_empirical.json`
  - `results/sprint3_live/omri_paper17_sensitivity_and_stats.json`
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import time
from typing import Any, Dict, List

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omri.config import atomic_write_json  # noqa: E402
from omri.instruments.isolated_recent_mri import analyze_isolated_recent_holm3  # noqa: E402
from omri.instruments.kv_competent_mri import _exact_two_sided_sign_flip_p  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper17_shards"
PRESPEC_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper17_prespec.json"
OUT_EMP = REPO_ROOT / "results" / "sprint3_live" / "omri_paper17_isolated_recent_empirical.json"
OUT_SENS = REPO_ROOT / "results" / "sprint3_live" / "omri_paper17_sensitivity_and_stats.json"


def _stat_vec(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "n_pos_neg_zero": [0, 0, 0], "p_sign_flip_2s": None}
    a = np.asarray(vals, dtype=np.float64)
    p = float(_exact_two_sided_sign_flip_p(a)) if a.size <= 18 else None
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "n_pos_neg_zero": [int(np.sum(a > 0)), int(np.sum(a < 0)), int(np.sum(a == 0))],
        "p_sign_flip_2s": p,
    }


def _arm_kl(m: Dict[str, Any], stratum: str, arm: str) -> float | None:
    try:
        v = m["template_A_T1536_d124"][stratum]["arms"][arm]["mean_kl_full_nats"]
        return float(v) if v is not None else None
    except Exception:
        return None


def main() -> None:
    assert SHARD_DIR.is_dir(), f"Missing shard dir: {SHARD_DIR}"
    prespec_sha = hashlib.sha256(PRESPEC_JSON.read_bytes()).hexdigest()
    raw_files = sorted(SHARD_DIR.glob("*.json"))
    models: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    for p in raw_files:
        obj = json.loads(p.read_text(encoding="utf-8"))
        if obj.get("status") != "OK":
            errors.append({"file": p.name, "model_id": obj.get("model_id"), "error": obj.get("error")})
        else:
            models.append(obj)

    primary_all = sorted([m for m in models if m.get("group") == "primary_G_kv"], key=lambda x: str(x["family_id"]))
    controls = sorted([m for m in models if m.get("group") != "primary_G_kv"], key=lambda x: str(x["family_id"]))

    # Immutable pre-registered gate: full_fp16 >= 48/64 (0.75) AND all logits finite
    gate_pass_primary = [m for m in primary_all if bool((m.get("gate_T1536") or {}).get("pass_ge_0p75_finite"))]
    gate_fail_primary = [m for m in primary_all if m not in gate_pass_primary]
    finite_all_primary = [m for m in primary_all if bool(m.get("fp16_finite_ok"))]

    def _to_holm_rows(mlist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows = []
        for m in mlist:
            pc = m.get("primary_contrasts") or {}
            if all(pc.get(k) is not None for k in ("H1_plus_B_on_between_dKL", "H2_minus_Alo_on_outside_dKL", "H3_interaction_2x2_outside_dKL")):
                rows.append({"family_id": str(m["family_id"]), **{k: float(pc[k]) for k in ("H1_plus_B_on_between_dKL", "H2_minus_Alo_on_outside_dKL", "H3_interaction_2x2_outside_dKL")}})
        return rows

    # Primary confirmatory cohort = gate-passing primary lineages (immutable prespec!)
    prim_rows = _to_holm_rows(gate_pass_primary)
    primary_holm3 = analyze_isolated_recent_holm3(prim_rows, alpha=0.05)

    # Sensitivity strata (strictly outside primary confirmatory claim)
    sens_all_finite = analyze_isolated_recent_holm3(_to_holm_rows(finite_all_primary), alpha=0.05)
    sens_drop_llama = analyze_isolated_recent_holm3(_to_holm_rows([m for m in gate_pass_primary if m["family_id"] != "llama31"]), alpha=0.05)
    sens_drop_mistral = analyze_isolated_recent_holm3(_to_holm_rows([m for m in gate_pass_primary if m["family_id"] != "mistral"]), alpha=0.05)
    # Genuine grouped shape deletion: drop ALL 4 gate-pass lineages sharing (h_kv, d, L) == (8, 128, 32)
    shape_8_128_32 = {"llama31", "mistral", "nemotron4", "phi4"}
    sens_drop_shape_8_128_32 = analyze_isolated_recent_holm3(
        _to_holm_rows([m for m in gate_pass_primary if m["family_id"] not in shape_8_128_32]), alpha=0.05
    )
    # Shape-collapsed sensitivity: average identical (kvh, head_dim, n_layers) geometries into 1 group unit (G_shapes = 5)
    by_shape: Dict[tuple, List[Dict[str, Any]]] = {}
    for m in gate_pass_primary:
        sk = (int(m.get("kvh", 0)), int(m.get("head_dim", 0)), int(m.get("n_layers", 0)))
        by_shape.setdefault(sk, []).append(m)
    collapsed_rows = []
    for sk, grp_ms in sorted(by_shape.items()):
        sub_r = _to_holm_rows(grp_ms)
        if sub_r:
            collapsed_rows.append({
                "family_id": f"shape_{sk[0]}x{sk[1]}x{sk[2]}",
                "H1_plus_B_on_between_dKL": float(np.mean([r["H1_plus_B_on_between_dKL"] for r in sub_r])),
                "H2_minus_Alo_on_outside_dKL": float(np.mean([r["H2_minus_Alo_on_outside_dKL"] for r in sub_r])),
                "H3_interaction_2x2_outside_dKL": float(np.mean([r["H3_interaction_2x2_outside_dKL"] for r in sub_r])),
            })
    sens_collapse_shapes = analyze_isolated_recent_holm3(collapsed_rows, alpha=0.05)
    # Near-threshold gate sensitivity (k_hits >= 47/64 adds falcon3 & granite3_kv -> G = 10, exploratory)
    gate47_primary = [m for m in finite_all_primary if int((m.get("gate_T1536") or {}).get("k_hits") or 0) >= 47]
    sens_gate_ge47 = analyze_isolated_recent_holm3(_to_holm_rows(gate47_primary), alpha=0.05)
    sens_2xt4_only = analyze_isolated_recent_holm3(_to_holm_rows([m for m in gate_pass_primary if m.get("use_gpus") == 2]), alpha=0.05)
    sens_1xt4_only = analyze_isolated_recent_holm3(_to_holm_rows([m for m in gate_pass_primary if m.get("use_gpus") == 1]), alpha=0.05)

    # LOLO drop-one on primary cohort
    lolo = {}
    for drop_m in gate_pass_primary:
        fid = str(drop_m["family_id"])
        sub = [m for m in gate_pass_primary if str(m["family_id"]) != fid]
        lolo[fid] = analyze_isolated_recent_holm3(_to_holm_rows(sub), alpha=0.05)["holm3_tests"]

    # Secondary mechanistic diagnostics (strictly outside Holm(3)!)
    def _collect_secondary(mlist: List[Dict[str, Any]]) -> Dict[str, Any]:
        swap_bw, swap_ou, int_bw = [], [], []
        plac_add_bw, plac_add_vs_B_bw = [], []
        plac_drop_ou, plac_drop_vs_Alo_ou = [], []
        bridge_bw, bridge_ou, bridge_recov_pct, inside_max = [], [], [], []
        plac_drop_bw = []
        stream_bw, snap_bw, ov_meds = [], [], []
        tmpl_b_h1, tmpl_b_h2, tmpl_b_h3 = [], [], []
        t3840_h1, t3840_h2, t3840_h3 = [], [], []
        sw64_h1, sw186_h1, sw64_h2, sw186_h2 = [], [], [], []
        for m in mlist:
            b00, b10, b01, b11 = (_arm_kl(m, "between_50_75", a) for a in ("A00", "A10", "A01", "A11"))
            o00, o10, o01, o11 = (_arm_kl(m, "outside_75", a) for a in ("A00", "A10", "A01", "A11"))
            bp = _arm_kl(m, "between_50_75", "placebo_add_rand")
            op_d = _arm_kl(m, "outside_75", "placebo_drop_rand")
            b50s = _arm_kl(m, "between_50_75", "h2o_50_std")
            o50s = _arm_kl(m, "outside_75", "h2o_50_std")
            bst = _arm_kl(m, "between_50_75", "streaming_base")
            bsn = _arm_kl(m, "between_50_75", "snapkv_50")
            if None not in (b00, b11): swap_bw.append(b11 - b00)
            if None not in (o00, o11): swap_ou.append(o11 - o00)
            if None not in (b00, b10, b01, b11): int_bw.append((b11 - b10) - (b01 - b00))
            if None not in (b00, bp): plac_add_bw.append(b00 - bp)
            if None not in (b10, bp): plac_add_vs_B_bw.append(bp - b10)  # >0 means B beats random +124!
            if None not in (o00, op_d): plac_drop_ou.append(op_d - o00)
            if None not in (o01, op_d): plac_drop_vs_Alo_ou.append(o01 - op_d)  # >0 means dropping A_lo hurts MORE than random drop!
            bp_d_bw = _arm_kl(m, "between_50_75", "placebo_drop_rand")
            if None not in (b00, b50s): bridge_bw.append(b50s - b00)
            if None not in (b00, b10, b50s) and abs(b00 - b10) > 1e-9:
                bridge_recov_pct.append(100.0 * (b00 - b50s) / (b00 - b10))
            if None not in (b00, bp_d_bw):
                plac_drop_bw.append(bp_d_bw - b00)
            if None not in (o00, o50s): bridge_ou.append(o50s - o00)
            if None not in (b00, bst): stream_bw.append(bst - b00)
            if None not in (b00, bsn): snap_bw.append(bsn - b00)
            in_vals = [_arm_kl(m, "inside_50", a) for a in ("A00", "A10", "A01", "A11")]
            in_vals = [v for v in in_vals if v is not None]
            if in_vals: inside_max.append(max(in_vals))
            ov = (m.get("overlap_h2o50_std_cap_B_stats") or {}).get("median")
            if ov is not None: ov_meds.append(float(ov))

            tb = m.get("secondary_template_B_T1536") or {}
            if "between_50_75" in tb and "outside_75" in tb:
                tb_b, tb_o = tb["between_50_75"], tb["outside_75"]
                if None not in (tb_b.get("A00"), tb_b.get("A10")): tmpl_b_h1.append(tb_b["A00"] - tb_b["A10"])
                if None not in (tb_o.get("A01"), tb_o.get("A00")): tmpl_b_h2.append(tb_o["A01"] - tb_o["A00"])
                if all(tb_o.get(k) is not None for k in ("A00", "A10", "A01", "A11")):
                    tmpl_b_h3.append((tb_o["A11"] - tb_o["A10"]) - (tb_o["A01"] - tb_o["A00"]))

            t3 = m.get("secondary_scaling_T3840") or {}
            if "between_50_75" in t3 and "outside_75" in t3:
                t3_b, t3_o = t3["between_50_75"], t3["outside_75"]
                if None not in (t3_b.get("A00"), t3_b.get("A10")): t3840_h1.append(t3_b["A00"] - t3_b["A10"])
                if None not in (t3_o.get("A01"), t3_o.get("A00")): t3840_h2.append(t3_o["A01"] - t3_o["A00"])
                if all(t3_o.get(k) is not None for k in ("A00", "A10", "A01", "A11")):
                    t3840_h3.append((t3_o["A11"] - t3_o["A10"]) - (t3_o["A01"] - t3_o["A00"]))

            sw = m.get("secondary_sweep_T1536") or {}
            if "64" in sw and "between_50_75" in sw["64"]:
                if None not in (sw["64"]["between_50_75"].get("A00"), sw["64"]["between_50_75"].get("A10")):
                    sw64_h1.append(sw["64"]["between_50_75"]["A00"] - sw["64"]["between_50_75"]["A10"])
                if None not in (sw["64"]["outside_75"].get("A01"), sw["64"]["outside_75"].get("A00")):
                    sw64_h2.append(sw["64"]["outside_75"]["A01"] - sw["64"]["outside_75"]["A00"])
            if "186" in sw and "between_50_75" in sw["186"]:
                if None not in (sw["186"]["between_50_75"].get("A00"), sw["186"]["between_50_75"].get("A10")):
                    sw186_h1.append(sw["186"]["between_50_75"]["A00"] - sw["186"]["between_50_75"]["A10"])
                if None not in (sw["186"]["outside_75"].get("A01"), sw["186"]["outside_75"].get("A00")):
                    sw186_h2.append(sw["186"]["outside_75"]["A01"] - sw["186"]["outside_75"]["A00"])

        return {
            "swap_A11_minus_A00_between": _stat_vec(swap_bw),
            "swap_A11_minus_A00_outside": _stat_vec(swap_ou),
            "interaction_2x2_between": _stat_vec(int_bw),
            "placebo_add_A00_minus_rand_between": _stat_vec(plac_add_bw),
            "identity_B_advantage_rand_minus_A10_between": _stat_vec(plac_add_vs_B_bw),
            "placebo_drop_rand_minus_A00_outside": _stat_vec(plac_drop_ou),
            "identity_Alo_penalty_A01_minus_rand_outside": _stat_vec(plac_drop_vs_Alo_ou),
            "bridge_h2o50std_minus_A00_between": _stat_vec(bridge_bw),
            "bridge_h2o50std_per_lineage_recovery_pct_between": _stat_vec(bridge_recov_pct),
            "placebo_drop_rand_minus_A00_between": _stat_vec(plac_drop_bw),
            "bridge_h2o50std_minus_A00_outside": _stat_vec(bridge_ou),
            "streaming_minus_A00_between": _stat_vec(stream_bw),
            "snapkv50_minus_A00_between": _stat_vec(snap_bw),
            "inside_50_max_kl_across_arms": _stat_vec(inside_max),
            "overlap_h2o50_std_cap_B_median_tokens": _stat_vec(ov_meds),
            "template_B_H1_H2_H3": {"H1": _stat_vec(tmpl_b_h1), "H2": _stat_vec(tmpl_b_h2), "H3": _stat_vec(tmpl_b_h3)},
            "scaling_T3840_H1_H2_H3": {"H1": _stat_vec(t3840_h1), "H2": _stat_vec(t3840_h2), "H3": _stat_vec(t3840_h3)},
            "sweep_d64_d186": {"d64_H1": _stat_vec(sw64_h1), "d186_H1": _stat_vec(sw186_h1), "d64_H2": _stat_vec(sw64_h2), "d186_H2": _stat_vec(sw186_h2)},
        }

    # Summarize runtime provenance across ALL OK shards (closing #16's gap!)
    torch_vers = sorted({str((m.get("env_provenance") or {}).get("torch_version")) for m in models})
    cuda_vers = sorted({str((m.get("env_provenance") or {}).get("torch_cuda_version")) for m in models})
    triton_vers = sorted({str((m.get("env_provenance") or {}).get("triton_version")) for m in models})
    tf_vers = sorted({str((m.get("env_provenance") or {}).get("transformers_version")) for m in models})
    omri_py_files = sorted((REPO_ROOT / "omri").rglob("*.py"))
    omri_bundle_h = hashlib.sha256(
        json.dumps({p.relative_to(REPO_ROOT).as_posix(): p.read_text("utf-8") for p in omri_py_files}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    exact_vecs = {
        k: {r["family_id"]: float(r[k]) for r in sorted(prim_rows, key=lambda x: x["family_id"])}
        for k in ("H1_plus_B_on_between_dKL", "H2_minus_Alo_on_outside_dKL", "H3_interaction_2x2_outside_dKL")
    }
    sdpa_prof_insitu_n = sum(
        1 for m in models if m.get("group") != "zero_kv_control" and (m.get("sdpa_profiler") or {}).get("error") is None and bool((m.get("sdpa_profiler") or {}).get("prefill_top_kernels"))
    )
    sdpa_prof_supp_n = sum(
        1 for m in models if m.get("group") != "zero_kv_control" and (m.get("sdpa_profiler_colab_sm75_torch214") or {}).get("error") is None and bool((m.get("sdpa_profiler_colab_sm75_torch214") or {}).get("prefill_top_kernels"))
    )
    sdpa_prof_ok_n = sum(
        1 for m in models
        if m.get("group") != "zero_kv_control"
        and (
            ((m.get("sdpa_profiler") or {}).get("error") is None and bool((m.get("sdpa_profiler") or {}).get("prefill_top_kernels")))
            or ((m.get("sdpa_profiler_colab_sm75_torch214") or {}).get("error") is None and bool((m.get("sdpa_profiler_colab_sm75_torch214") or {}).get("prefill_top_kernels")))
        )
    )
    sdpa_prof_backfill_n = sum(1 for m in models if bool((m.get("sdpa_profiler") or {}).get("backfilled_same_provider")))

    emp_obj = {
        "suite": "OMRI Preprint #17 (OMRI-ISOLATED-RECENT-SWEEP, v1.2.2) Empirical Master Dataset",
        "omri_version": "1.2.2",
        "omri_python_modules_count": len(omri_py_files),
        "omri_bundle_sha256": omri_bundle_h,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prespec_sha256": prespec_sha,
        "n_models_ok": len(models),
        "n_errors": len(errors),
        "errors": errors,
        "n_primary_loaded": len(primary_all),
        "n_primary_finite": len(finite_all_primary),
        "n_primary_gate_pass": len(gate_pass_primary),
        "gate_pass_families": [str(m["family_id"]) for m in gate_pass_primary],
        "gate_fail_families": [str(m["family_id"]) for m in gate_fail_primary],
        "runtime_provenance_summary": {
            "torch_versions": torch_vers,
            "cuda_versions": cuda_vers,
            "triton_versions": triton_vers,
            "transformers_versions": tf_vers,
            "all_a11_eq_h2o75_std": all(bool(m.get("a11_equals_h2o75_std_all_layers")) for m in primary_all),
            "sdpa_profiler_ok_attention_models": sdpa_prof_ok_n,
            "sdpa_profiler_insitu_or_same_build_count": sdpa_prof_insitu_n,
            "sdpa_profiler_supplemental_colab_torch214_count": sdpa_prof_supp_n,
            "sdpa_profiler_total_attention_models": sum(1 for m in models if m.get("group") != "zero_kv_control"),
            "sdpa_profiler_backfilled_same_provider_count": sdpa_prof_backfill_n,
            "all_offload_layer_count_zero": all(int(m.get("offload_layer_count") or 0) == 0 for m in models),
        },
        "models_primary": primary_all,
        "models_controls": controls,
    }
    sens_obj = {
        "suite": "OMRI Preprint #17 (OMRI-ISOLATED-RECENT-SWEEP, v1.2.2) Primary Holm(3) & Sensitivity Analysis",
        "prespec_sha256": prespec_sha,
        "primary_holm3_gate_pass": primary_holm3,
        "exact_lineage_vectors": exact_vecs,
        "sensitivity_strata": {
            "all_finite_primary": sens_all_finite,
            "gate_ge_47_of_64_exploratory": sens_gate_ge47,
            "drop_llama31_cpu_boundary": sens_drop_llama,
            "drop_mistral_single_lineage": sens_drop_mistral,
            "drop_all_4_shape_8x128x32": sens_drop_shape_8_128_32,
            "collapse_identical_shapes_G5": sens_collapse_shapes,
            "tier_2xT4_only": sens_2xt4_only,
            "tier_1xT4_only": sens_1xt4_only,
        },
        "lolo_drop_one_gate_pass": lolo,
        "secondary_outside_holm_gate_pass": _collect_secondary(gate_pass_primary),
        "secondary_outside_holm_all_finite": _collect_secondary(finite_all_primary),
    }

    s_emp = atomic_write_json(OUT_EMP, emp_obj)
    s_sens = atomic_write_json(OUT_SENS, sens_obj)
    print(f"SAVED {OUT_EMP} (SHA-256: {s_emp})")
    print(f"SAVED {OUT_SENS} (SHA-256: {s_sens})")
    print(f"MODELS OK={len(models)} ERR={len(errors)} | primary_total={len(primary_all)} finite={len(finite_all_primary)} gate_pass={len(gate_pass_primary)}")
    print(f"ENV torch={torch_vers} cuda={cuda_vers} triton={triton_vers} transformers={tf_vers}")
    print(f"TIER={primary_holm3['confirmatory_tier']} REJ={primary_holm3['n_rejected_holm3']}/3")
    for k, v in primary_holm3["holm3_tests"].items():
        print(f"  {k}: G={v['G_lineages']} mean={v['mean']:.6f} med={v['median']:.6f} +/-={v['n_pos_n_neg_n_zero']} p_raw={v['p_sign_flip_exact_2sided']:.6f} p_Holm3={v['p_holm3']:.6f} rej={v['reject_holm3']}")


if __name__ == "__main__":
    main()

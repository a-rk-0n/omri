#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/183b_enrich_paper9_audit_blocks.py`

Adds complete, byte-traceable derived audit blocks directly inside
`results/sprint3_live/omri_paper9_quant_mri_v2_empirical.json` so EVERY single number
in Preprint #9 (`docs/33`, `paper/*.tex`) traces directly to a top-level JSON field
(fixing all P0/P1/P2 auditability items raised by the Frontier Consilium).
Does NOT mutate any of the 19 raw GPU model records!
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omri.config import atomic_write_json  # noqa: E402
from omri.core.stats import holm_bonferroni, sign_flip_pvalue  # noqa: E402
from omri.instruments.factorial_anova import _paired_contrast_with_raw_p, _student_t_two_sided_pvalue_exact, paired_contrast_summary  # noqa: E402
from omri.instruments.quant_mri import YATES_8_CODES, analyze_quant_yates_2x2x2_cohort  # noqa: E402

EMP_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper9_quant_mri_v2_empirical.json"


def _fam_contrast(recs: List[Dict[str, Any]], pol_a: str, pol_b: str, field_fn) -> Dict[str, Any]:
    by_a: Dict[str, List[float]] = {}
    by_b: Dict[str, List[float]] = {}
    for r in recs:
        rp = r["repair_policies_2hop_12rule"]
        if pol_a in rp and pol_b in rp:
            fid = r["family_id"]
            by_a.setdefault(fid, []).append(float(field_fn(rp[pol_a])))
            by_b.setdefault(fid, []).append(float(field_fn(rp[pol_b])))
    fams = sorted(set(by_a) & set(by_b))
    deltas = [float(np.mean(by_a[f]) - np.mean(by_b[f])) for f in fams]
    res = paired_contrast_summary(deltas, f"{pol_a}_minus_{pol_b}")
    res["n_families"] = len(fams)
    res["exact_sign_flip_p_two_sided"] = round(float(sign_flip_pvalue(deltas)), 10)
    res["n_neg"] = sum(1 for d in deltas if d < 0)
    res["n_pos"] = sum(1 for d in deltas if d > 0)
    res["n_zero"] = sum(1 for d in deltas if d == 0)
    return res


def main() -> None:
    d = json.loads(EMP_JSON.read_text(encoding="utf-8"))
    models = d["models"]
    assert len(models) == 19, f"Expected 19 models, got {len(models)}"

    # 1. Canonical Joint Holm(11) over 7 Yates CE + 4 Repair contrasts (G=15), UNROUNDED float64 inputs!
    fam_ids = sorted({m["family_id"] for m in models})
    fam_cells = {
        fid: {
            c: float(np.mean([float(m["yates_cells"][c]["ce_eval_nats"]) for m in models if m["family_id"] == fid]))
            for c in YATES_8_CODES
        }
        for fid in fam_ids
    }
    fam_pol = {
        fid: {
            pid: float(np.mean([float(m["repair_policies_2hop_12rule"][pid]["ce_eval_nats"]) for m in models if m["family_id"] == fid]))
            for pid in models[0]["repair_policies_2hop_12rule"].keys()
        }
        for fid in fam_ids
    }

    def _yates_contrast_vec(idx_bits: List[int]) -> List[float]:
        out_v = []
        for fid in fam_ids:
            pos_vals, neg_vals = [], []
            for c in YATES_8_CODES:
                parity = sum(1 for bi in idx_bits if c[bi] == "1")
                s = 1 if (parity % 2 == 0) else -1
                if len(idx_bits) == 1:
                    s = 1 if c[idx_bits[0]] == "1" else -1
                if s > 0:
                    pos_vals.append(fam_cells[fid][c])
                else:
                    neg_vals.append(fam_cells[fid][c])
            out_v.append(float(np.mean(pos_vals) - np.mean(neg_vals)))
        return out_v

    raw_yates_specs = [
        ("yates:main_A_OMRI_Top25_MixedPrecision_vs_Uniform_LowBit", _yates_contrast_vec([0])),
        ("yates:main_B_1Hop_DirectLookup_vs_2Hop_Compositional", _yates_contrast_vec([1])),
        ("yates:main_C_Low_4Rule_vs_High_12Rule_Interference", _yates_contrast_vec([2])),
        ("yates:int_AxB", _yates_contrast_vec([0, 1])),
        ("yates:int_AxC", _yates_contrast_vec([0, 2])),
        ("yates:int_BxC", _yates_contrast_vec([1, 2])),
        ("yates:int_AxBxC", _yates_contrast_vec([0, 1, 2])),
    ]
    # Verify sign alignment against existing yates_2x2x2_ce_nats_anova means
    yc = d["yates_2x2x2_cohort"]
    ye = yc["yates_2x2x2_ce_nats_anova"]["orthogonal_yates_effects"]
    ye_vals = list(ye.values())
    for i_ys, ((nm_ys, dv_ys), ev_ys) in enumerate(zip(raw_yates_specs, ye_vals)):
        if (float(np.mean(dv_ys)) * float(ev_ys["mean"])) < 0.0:
            raw_yates_specs[i_ys] = (nm_ys, [-x for x in dv_ys])
        assert abs(float(np.mean(raw_yates_specs[i_ys][1])) - float(ev_ys["mean"])) < 1e-4, f"Sign/mean mismatch on {nm_ys}: {np.mean(raw_yates_specs[i_ys][1])} vs {ev_ys['mean']}"

    raw_repair_specs = [
        ("repair:omri_top25_minus_uniform_w3_ce_contrast", [fam_pol[f]["omri_top25_fp16_w3"] - fam_pol[f]["uniform_w3_g64"] for f in fam_ids]),
        ("repair:omri_top25_minus_bottom25_0bit_diff_ce_contrast", [fam_pol[f]["omri_top25_fp16_w3"] - fam_pol[f]["control_bottom25_fp16_w3"] for f in fam_ids]),
        ("repair:omri_top25_minus_static_rms_top25_0bit_diff_ce_contrast", [fam_pol[f]["omri_top25_fp16_w3"] - fam_pol[f]["control_rms_top25_fp16_w3"] for f in fam_ids]),
        ("repair:uniform_nf4_minus_fp16_ce_contrast", [fam_pol[f]["uniform_nf4_g64"] - fam_pol[f]["fp16_reference"] for f in fam_ids]),
    ]
    all11 = []
    for nm, dv in raw_yates_specs + raw_repair_specs:
        arr = np.asarray(dv, dtype=np.float64)
        mn = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        t_st = abs(mn / (sd / math.sqrt(float(len(arr)))))
        pt_raw = float(_student_t_two_sided_pvalue_exact(t_st, len(arr) - 1))
        pf_raw = float(sign_flip_pvalue(dv))
        n_neg = int(np.sum(arr < 0.0))
        n_pos = int(np.sum(arr > 0.0))
        n_zero = int(np.sum(arr == 0.0))
        dir_lbl = f"{n_pos}/15 > 0" if mn > 0 else f"{n_neg}/15 < 0"
        all11.append((nm, mn, pt_raw, pf_raw, n_neg, n_pos, n_zero, dir_lbl))

    pt_adj, pt_rej = holm_bonferroni([x[2] for x in all11])
    pf_adj, pf_rej = holm_bonferroni([x[3] for x in all11])
    d["joint_yates7_plus_repair4_holm11"] = {
        "n_holm_comparisons": 11,
        "n_families_G": 15,
        "computed_from_unrounded_float64_deltas": True,
        "contrasts": {
            nm: {
                "mean_ce_nats": round(mn, 6),
                "n_neg": n_neg,
                "n_pos": n_pos,
                "n_zero": n_zero,
                "direction_label": dir_lbl,
                "direction": dir_lbl,
                "raw_p_student_t": float(f"{pt:.12g}"),
                "p_holm_11_student_t": round(float(ha_t), 6),
                "reject_holm11_student_t": bool(rj_t),
                "raw_p_sign_flip": float(f"{pf:.12g}"),
                "p_holm_11_sign_flip": round(float(ha_f), 6),
                "p_holm_11_sign_flip_exact": float(f"{ha_f:.12g}"),
                "reject_holm11_sign_flip": bool(rj_f),
            }
            for (nm, mn, pt, pf, n_neg, n_pos, n_zero, dir_lbl), ha_t, rj_t, ha_f, rj_f in zip(all11, pt_adj, pt_rej, pf_adj, pf_rej)
        },
    }

    # 2. Canonical Joint Holm(12) over LOFO-CV Yates-152 + All-342 (explicit n_holm_comparisons=12)
    j12_items = []
    for pool in ("cv_yates_orthogonal", "cv_all_multi_scheme"):
        comps = d[pool]["leave_one_family_out_cv"]["paired_baseline_comparisons"]
        for ck, cv in sorted(comps.items()):
            j12_items.append((pool, ck, float(cv["delta_q2"]), float(cv["fold_paired_sign_flip_p"])))
    a12, r12 = holm_bonferroni([x[3] for x in j12_items])
    d["joint_lofo_y152_plus_a342_holm12"] = {
        "n_holm_comparisons": 12,
        "n_families_G": 15,
        "formula_q2_oof": "1 - sum((y_i - y_hat_oof_i)^2) / sum((y_i - y_bar_train_i)^2)",
        "theoretical_floor": round(12.0 * 2.0 / (2 ** 15), 8),
        "comparisons": {
            f"{pool}:{ck}": {
                "delta_q2": round(dq, 4),
                "raw_fold_sign_flip_p": round(rp, 10),
                "p_holm_12": round(float(ap), 6),
                "reject_holm12": bool(rj),
            }
            for (pool, ck, dq, rp), ap, rj in zip(j12_items, a12, r12)
        },
    }

    # 3. Module A complete CE, percentage-point Accuracy contrasts & explicit Holm(6) manifest (G=15)
    ce_fn = lambda x: x["ce_eval_nats"]
    acc_pp_fn = lambda x: x["acc_eval_summary"]["accuracy_pct"]
    mod_a_acc_pp = {
        "shapley_op_vs_uniform_w3_acc_pp": _fam_contrast(models, "omri_op_shapley_knapsack_w3", "uniform_w3_g64", acc_pp_fn),
        "shapley_op_vs_layer_top25_acc_pp": _fam_contrast(models, "omri_op_shapley_knapsack_w3", "omri_top25_fp16_w3", acc_pp_fn),
        "shapley_op_vs_solo_op_acc_pp": _fam_contrast(models, "omri_op_shapley_knapsack_w3", "omri_op_solo_knapsack_w3", acc_pp_fn),
        "shapley_op_vs_bottom25_acc_pp": _fam_contrast(models, "omri_op_shapley_knapsack_w3", "control_bottom25_fp16_w3", acc_pp_fn),
        "shapley_op_vs_rms25_acc_pp": _fam_contrast(models, "omri_op_shapley_knapsack_w3", "control_rms_top25_fp16_w3", acc_pp_fn),
        "solo_op_vs_layer_top25_acc_pp": _fam_contrast(models, "omri_op_solo_knapsack_w3", "omri_top25_fp16_w3", acc_pp_fn),
    }
    d["module_a_operator_shapley_acc_pp_contrasts_g15"] = mod_a_acc_pp
    h6_specs = [
        ("shapley_op_vs_uniform_w3_ce", "omri_op_shapley_knapsack_w3", "uniform_w3_g64"),
        ("shapley_op_vs_layer_top25_ce", "omri_op_shapley_knapsack_w3", "omri_top25_fp16_w3"),
        ("shapley_op_vs_solo_op_ce", "omri_op_shapley_knapsack_w3", "omri_op_solo_knapsack_w3"),
        ("shapley_op_vs_bottom25_ce", "omri_op_shapley_knapsack_w3", "control_bottom25_fp16_w3"),
        ("shapley_op_vs_rms25_ce", "omri_op_shapley_knapsack_w3", "control_rms_top25_fp16_w3"),
        ("nf4_vs_fp16_ce", "uniform_nf4_g64", "fp16_reference"),
    ]
    h6_raw = []
    for lbl, pa, pb in h6_specs:
        dvs = [fam_pol[f][pa] - fam_pol[f][pb] for f in fam_ids]
        h6_raw.append((lbl, float(np.mean(dvs)), float(sign_flip_pvalue(dvs))))
    h6_adj, h6_rej = holm_bonferroni([x[2] for x in h6_raw])
    d["module_a_holm6_manifest"] = {
        "n_holm_comparisons": 6,
        "computed_from_unrounded_float64_deltas": True,
        "member_contrasts": [x[0] for x in h6_specs],
        "results": {
            lbl: {
                "mean_ce_nats": round(mn, 6),
                "raw_exact_sign_flip_p": float(f"{rp:.12g}"),
                "p_holm_6_sign_flip": round(float(ap), 6),
                "reject_holm6": bool(rj),
            }
            for (lbl, mn, rp), ap, rj in zip(h6_raw, h6_adj, h6_rej)
        },
    }
    d["module_a_non_degenerate_2player_audit"] = {
        "total_decoder_layers": sum(int(m["n_layers"]) for m in models),
        "non_degenerate_2player_layers": sum(int(m["n_layers"]) for m in models if m["family_id"] != "mamba2_ssm"),
        "degenerate_1player_ssm_layers": sum(int(m["n_layers"]) for m in models if m["family_id"] == "mamba2_ssm"),
        "degenerate_models": ["AntonV/mamba2-1.3b-hf"],
        "degenerate_reason": "Pure SSM stack (no separate FFN/MLP submodule; F_ffn === 0.0, 100.0/0.0/0.0 trivial case).",
        "max_shapley_conservation_abs_err_all_550": max(float(m["shapley_operator_decomposition"]["shapley_conservation_max_abs_err"]) for m in models),
        "max_shapley_conservation_abs_err_non_degenerate_502": max(
            float(m["shapley_operator_decomposition"]["shapley_conservation_max_abs_err"]) for m in models if m["family_id"] != "mamba2_ssm"
        ),
        "super_additive_layers": sum(int(m["shapley_operator_decomposition"]["n_super_additive_layers"]) for m in models),
        "sub_additive_layers": sum(int(m["shapley_operator_decomposition"]["n_sub_additive_layers"]) for m in models),
    }

    # 4. Complete G=14 sensitivity excluding weight-tied Zyphra/Zamba2-1.2B
    m14 = [m for m in models if "Zamba2" not in m["model_id"]]
    f14 = sorted({m["family_id"] for m in m14})
    y14 = analyze_quant_yates_2x2x2_cohort(m14)
    z = [m for m in models if "Zamba2" in m["model_id"]][0]
    z_pl = z["shapley_operator_decomposition"]["per_layer"]
    d["zamba2_weight_tying_audit"] = {
        "model_id": z["model_id"],
        "n_layers": int(z["n_layers"]),
        "total_unique_parameters": int(z["total_parameters"]),
        "summed_per_layer_numel": sum(int(r["numel_attn"] + r["numel_ffn"]) for r in z_pl),
        "unique_layer_sizes_m": sorted({round((r["numel_attn"] + r["numel_ffn"]) / 1e6, 2) for r in z_pl}),
        "l25_eff_bits": z["repair_policies_2hop_12rule"]["omri_top25_fp16_w3"]["eff_bits"],
        "op_shapley_eff_bits": z["repair_policies_2hop_12rule"]["omri_op_shapley_knapsack_w3"]["eff_bits"],
        "bot25_eff_bits": z["repair_policies_2hop_12rule"]["control_bottom25_fp16_w3"]["eff_bits"],
        "ffn_shapley_share_pct": z["shapley_operator_decomposition"]["ffn_shapley_share_pct"],
        "interaction_share_of_full_pct": z["shapley_operator_decomposition"]["interaction_share_of_full_pct"],
    }
    d["g14_sensitivity_excluding_zamba2"] = {
        "n_models": len(m14),
        "n_families_G": len(f14),
        "excluded_model": "Zyphra/Zamba2-1.2B",
        "op_shapley_bpw_range": [
            min(m["repair_policies_2hop_12rule"]["omri_op_shapley_knapsack_w3"]["eff_bits"] for m in m14),
            max(m["repair_policies_2hop_12rule"]["omri_op_shapley_knapsack_w3"]["eff_bits"] for m in m14),
        ],
        "op_shapley_bpw_mean": round(float(np.mean([m["repair_policies_2hop_12rule"]["omri_op_shapley_knapsack_w3"]["eff_bits"] for m in m14])), 4),
        "l25_bpw_range": [
            min(m["repair_policies_2hop_12rule"]["omri_top25_fp16_w3"]["eff_bits"] for m in m14),
            max(m["repair_policies_2hop_12rule"]["omri_top25_fp16_w3"]["eff_bits"] for m in m14),
        ],
        "l25_bpw_mean": round(float(np.mean([m["repair_policies_2hop_12rule"]["omri_top25_fp16_w3"]["eff_bits"] for m in m14])), 4),
        "nf4_sqfr_family_mean": round(
            float(np.mean([np.mean([m["repair_policies_2hop_12rule"]["uniform_nf4_g64"]["silent_fracture_ratio_target_over_neutral_prose"] for m in m14 if m["family_id"] == f]) for f in f14])), 2
        ),
        "yates_main_A_ce": y14["yates_2x2x2_ce_nats_anova"]["orthogonal_yates_effects"]["main_A_OMRI_Top25_MixedPrecision_vs_Uniform_LowBit"],
        "repair_l25_minus_rms25_ce": y14["closed_loop_2hop_12rule_repair_contrasts"]["omri_top25_minus_static_rms_top25_0bit_diff_ce_contrast"],
        "repair_l25_minus_bot25_ce": y14["closed_loop_2hop_12rule_repair_contrasts"]["omri_top25_minus_bottom25_0bit_diff_ce_contrast"],
        "module_a_ce": {
            "opsh_minus_uw3": _fam_contrast(m14, "omri_op_shapley_knapsack_w3", "uniform_w3_g64", ce_fn),
            "opsh_minus_l25": _fam_contrast(m14, "omri_op_shapley_knapsack_w3", "omri_top25_fp16_w3", ce_fn),
            "opsh_minus_opsolo": _fam_contrast(m14, "omri_op_shapley_knapsack_w3", "omri_op_solo_knapsack_w3", ce_fn),
            "opsh_minus_rms25": _fam_contrast(m14, "omri_op_shapley_knapsack_w3", "control_rms_top25_fp16_w3", ce_fn),
            "opsh_minus_bot25": _fam_contrast(m14, "omri_op_shapley_knapsack_w3", "control_bottom25_fp16_w3", ce_fn),
        },
        "module_a_acc_pp": {
            "opsh_minus_uw3": _fam_contrast(m14, "omri_op_shapley_knapsack_w3", "uniform_w3_g64", acc_pp_fn),
            "opsh_minus_l25": _fam_contrast(m14, "omri_op_shapley_knapsack_w3", "omri_top25_fp16_w3", acc_pp_fn),
            "opsh_minus_opsolo": _fam_contrast(m14, "omri_op_shapley_knapsack_w3", "omri_op_solo_knapsack_w3", acc_pp_fn),
            "opsh_minus_rms25": _fam_contrast(m14, "omri_op_shapley_knapsack_w3", "control_rms_top25_fp16_w3", acc_pp_fn),
            "opsh_minus_bot25": _fam_contrast(m14, "omri_op_shapley_knapsack_w3", "control_bottom25_fp16_w3", acc_pp_fn),
        },
    }

    # 5. Module B raw kernel means + explicit excluded model
    b_i8_s, b_i8_r, b_i8_sa, b_i8_ra = [], [], [], []
    b_n4_s, b_n4_r, b_n4_sa, b_n4_ra = [], [], [], []
    excluded_bnb = []
    for m in models:
        sc = (m.get("real_cuda_bitsandbytes_audit") or {}).get("schemes") or {}
        if not sc:
            excluded_bnb.append(m["model_id"])
            continue
        if (sc.get("bnb_int8_llm") or {}).get("ok"):
            b_i8_s.append(float(m["repair_policies_2hop_12rule"]["w8_per_channel"]["quant_fracture_target_kl_nats"]))
            b_i8_r.append(float(sc["bnb_int8_llm"]["quant_fracture_target_kl_nats"]))
            b_i8_sa.append(float(m["repair_policies_2hop_12rule"]["w8_per_channel"]["acc_eval_summary"]["accuracy_pct"]))
            b_i8_ra.append(float(sc["bnb_int8_llm"]["acc_eval_pct"]))
        if (sc.get("bnb_nf4_dq") or {}).get("ok"):
            b_n4_s.append(float(m["repair_policies_2hop_12rule"]["uniform_nf4_g64"]["quant_fracture_target_kl_nats"]))
            b_n4_r.append(float(sc["bnb_nf4_dq"]["quant_fracture_target_kl_nats"]))
            b_n4_sa.append(float(m["repair_policies_2hop_12rule"]["uniform_nf4_g64"]["acc_eval_summary"]["accuracy_pct"]))
            b_n4_ra.append(float(sc["bnb_nf4_dq"]["acc_eval_pct"]))
    mean_i8_s = float(np.mean(b_i8_s))
    mean_i8_r = float(np.mean(b_i8_r))
    d["module_b_real_cuda_bnb_vs_simulated"].update({
        "excluded_non_hf_models": excluded_bnb,
        "int8_mean_sim_fracture_kl_nats": round(mean_i8_s, 5),
        "int8_mean_real_bnb_fracture_kl_nats": round(mean_i8_r, 5),
        "int8_ratio_real_over_sim_exact": round(mean_i8_r / mean_i8_s, 2),
        "int8_mean_acc_sim_pct": round(float(np.mean(b_i8_sa)), 2),
        "int8_mean_acc_bnb_pct": round(float(np.mean(b_i8_ra)), 2),
        "nf4_mean_sim_fracture_kl_nats": round(float(np.mean(b_n4_s)), 5),
        "nf4_mean_real_bnb_fracture_kl_nats": round(float(np.mean(b_n4_r)), 5),
    })

    # 6. Module C per-policy summary (19 models) — BOTH exact pooled k/N AND mean per-model share!
    mc_pols = {}
    for pol in ("uniform_w3_g64", "control_bottom25_fp16_w3", "control_rms_top25_fp16_w3", "omri_top25_fp16_w3", "omri_op_solo_knapsack_w3", "omri_op_shapley_knapsack_w3", "uniform_w4_g128", "uniform_nf4_g64", "w8_per_channel"):
        fl = [int(m["margin_calibration_2hop_12rule"][pol]["n_flipped_correct_to_wrong"]) for m in models]
        rs = [int(m["margin_calibration_2hop_12rule"][pol]["n_rescued_wrong_to_correct"]) for m in models]
        ec = [float(m["margin_calibration_2hop_12rule"][pol]["ece_10bin"]) for m in models]
        br = [float(m["margin_calibration_2hop_12rule"][pol]["brier_top1_score"]) for m in models]
        fr_per_model = [float(m["margin_calibration_2hop_12rule"][pol]["fragile_margin_band_lt_1p5_share_of_flips_pct"]) for m in models if int(m["margin_calibration_2hop_12rule"][pol]["n_flipped_correct_to_wrong"]) > 0]
        pooled_frag = sum(
            int(b["n_flipped_wrong"])
            for m in models
            for b in m["margin_calibration_2hop_12rule"][pol]["hazard_buckets"]
            if b["fp16_margin_band"] in ("(0.0,0.5]", "(0.5,1.5]")
        )
        tot_fl = sum(fl)
        mc_pols[pol] = {
            "total_flips_correct_to_wrong": tot_fl,
            "total_rescued_wrong_to_correct": sum(rs),
            "pooled_fragile_le_1p5_flips": pooled_frag,
            "pooled_fragile_le_1p5_share_of_flips_pct": round(100.0 * pooled_frag / tot_fl, 2) if tot_fl > 0 else 0.0,
            "n_models_with_flips_gt_0": len(fr_per_model),
            "zero_flip_model_rule": "excluded_from_per_model_share_mean",
            "mean_per_model_fragile_le_1p5_share_of_flips_pct": round(float(np.mean(fr_per_model)), 2) if fr_per_model else 0.0,
            "mean_ece_10bin": round(float(np.mean(ec)), 4),
            "mean_brier_top1": round(float(np.mean(br)), 4),
        }
    d["module_c_margin_calibration_summary"]["per_policy_19m"] = mc_pols

    # 7. Pillar & Base/Instruct pair summary
    jacs = [float(m["pillar_selection"]["pillar_vs_static_rms_jaccard_overlap"]) for m in models]
    ehyp = [float(m["pillar_selection"]["hypergeometric_random_null_expected_jaccard"]) for m in models]
    tsh = [float(m["pillar_selection"]["top_pillars_share_of_total_fracture_kl_pct"]) for m in models]
    gins = [float(m["pillar_selection"]["layer_fracture_gini_concentration"]) for m in models]
    pairs_out = {}
    for pid in ("qwen25_1p5b", "qwen3_0p6b"):
        pr = sorted([m for m in models if m.get("pair_id") == pid], key=lambda x: x["is_post_trained"])
        s0 = set(pr[0]["pillar_selection"]["omri_top_fracture_pillar_layers"])
        s1 = set(pr[1]["pillar_selection"]["omri_top_fracture_pillar_layers"])
        pairs_out[pid] = {
            "shared_pillars": len(s0 & s1),
            "union_pillars": len(s0 | s1),
            "jaccard": round(len(s0 & s1) / len(s0 | s1), 4),
            "base_attn_shapley_pct": pr[0]["shapley_operator_decomposition"]["attn_shapley_share_pct"],
            "instruct_attn_shapley_pct": pr[1]["shapley_operator_decomposition"]["attn_shapley_share_pct"],
        }
    d["pillar_and_pair_cohort_summary"] = {
        "mean_top25_fracture_share_pct": round(float(np.mean(tsh)), 2),
        "mean_gini_concentration": round(float(np.mean(gins)), 4),
        "mean_observed_jaccard_vs_rms": round(float(np.mean(jacs)), 4),
        "mean_expected_hypergeometric_jaccard": round(float(np.mean(ehyp)), 4),
        "jaccard_vs_null_sign_flip_p": round(float(sign_flip_pvalue([a - b for a, b in zip(jacs, ehyp)])), 4),
        "base_vs_instruct_pairs": pairs_out,
    }

    # 8. Paper #8 overlap cross-check & explicit RWKV-7 0.0004 note
    p8 = json.loads((REPO_ROOT / "results" / "sprint3_live" / "omri_paper8_quant_mri_empirical.json").read_text(encoding="utf-8"))
    m8 = {m["model_id"]: m for m in p8["models"]}
    m9 = {m["model_id"]: m for m in models}
    ov = {}
    for mid in sorted(set(m8) & set(m9)):
        r8, r9 = m8[mid]["repair_policies_2hop_12rule"], m9[mid]["repair_policies_2hop_12rule"]
        ov[mid] = {
            "fp16_ce_diff": round(abs(float(r9["fp16_reference"]["ce_eval_nats"]) - float(r8["fp16_reference"]["ce_eval_nats"])), 4),
            "uw3_ce_diff": round(abs(float(r9["uniform_w3_g64"]["ce_eval_nats"]) - float(r8["uniform_w3_g64"]["ce_eval_nats"])), 4),
            "l25_ce_diff": round(abs(float(r9["omri_top25_fp16_w3"]["ce_eval_nats"]) - float(r8["omri_top25_fp16_w3"]["ce_eval_nats"])), 4),
        }
    d["paper8_overlap_parity_audit"] = ov

    # 9. Canonical hash-locked headline cohort aggregates (separates model-weighted bpw n=19 vs family-weighted G=15!)
    all_pols = ("fp16_reference", "w8_per_channel", "uniform_w4_g128", "uniform_nf4_g64", "uniform_w3_g64", "control_bottom25_fp16_w3", "control_rms_top25_fp16_w3", "omri_top25_fp16_w3", "omri_op_solo_knapsack_w3", "omri_op_shapley_knapsack_w3")
    pure_tx = [m for m in models if m["family_id"] not in ("granite4_hybrid", "lfm2_hybrid", "zamba2_hybrid", "mamba2_ssm", "rwkv7_dplr")]
    hyb_m = [m for m in models if m["family_id"] in ("granite4_hybrid", "lfm2_hybrid", "zamba2_hybrid")]
    cls_3b = [m for m in models if float(m["total_parameters"]) >= 2.5e9]
    b_ratios = [
        float(m["repair_policies_2hop_12rule"]["omri_op_shapley_knapsack_w3"]["protected_fp16_numel"]) / float(m["top25_layer_budget_numel"])
        for m in models
    ]
    b_excess = [
        int(m["repair_policies_2hop_12rule"]["omri_op_shapley_knapsack_w3"]["protected_fp16_numel"]) - int(m["top25_layer_budget_numel"])
        for m in models
    ]
    nf4_sqfr_f = [
        float(np.mean([float(m["repair_policies_2hop_12rule"]["uniform_nf4_g64"]["silent_fracture_ratio_target_over_neutral_prose"]) for m in models if m["family_id"] == f]))
        for f in fam_ids
    ]
    d["headline_cohort_aggregates"] = {
        "raw_19_model_records_sha256_before_enrichment": "c779ec10bf5aa0da228a22daaf46c2db8d22e2cba6eb86ddd42f84be1a7894b9",
        "budget_accounting_convention": "per_layer_operator_reference_count (Zamba2-1.2B ties global 172.11M-param attention blocks; see zamba2_weight_tying_audit)",
        "budget_utilization_b_opsh_over_b_l25_19m": {
            "n_within_ceiling": sum(1 for e in b_excess if e <= 0),
            "max_excess_numel": max(b_excess),
            "mean_ratio": round(float(np.mean(b_ratios)), 4),
            "min_ratio": round(float(np.min(b_ratios)), 4),
            "max_ratio": round(float(np.max(b_ratios)), 4),
        },
        "model_weighted_mean_bpw_19m": {
            p: round(float(np.mean([float(m["repair_policies_2hop_12rule"][p]["eff_bits"]) for m in models])), 2)
            for p in all_pols
        },
        "family_weighted_means_g15": {
            p: {
                "bpw": round(float(np.mean([np.mean([float(m["repair_policies_2hop_12rule"][p]["eff_bits"]) for m in models if m["family_id"] == f]) for f in fam_ids])), 2),
                "acc_pct": round(float(np.mean([np.mean([float(m["repair_policies_2hop_12rule"][p]["acc_eval_summary"]["accuracy_pct"]) for m in models if m["family_id"] == f]) for f in fam_ids])), 2),
                "ce_nats": round(float(np.mean([fam_pol[f][p] for f in fam_ids])), 3),
            }
            for p in all_pols
        },
        "pure_transformers_n13_attn_shapley_pct": {
            "n_models": len(pure_tx),
            "mean": round(float(np.mean([float(m["shapley_operator_decomposition"]["attn_shapley_share_pct"]) for m in pure_tx])), 2),
            "median": round(float(np.median([float(m["shapley_operator_decomposition"]["attn_shapley_share_pct"]) for m in pure_tx])), 2),
            "min": round(float(np.min([float(m["shapley_operator_decomposition"]["attn_shapley_share_pct"]) for m in pure_tx])), 2),
            "max": round(float(np.max([float(m["shapley_operator_decomposition"]["attn_shapley_share_pct"]) for m in pure_tx])), 2),
        },
        "hybrids_n4_attn_shapley_pct": {
            "n_models": len(hyb_m),
            "n_families": len({m["family_id"] for m in hyb_m}),
            "mean": round(float(np.mean([float(m["shapley_operator_decomposition"]["attn_shapley_share_pct"]) for m in hyb_m])), 2),
            "min": round(float(np.min([float(m["shapley_operator_decomposition"]["attn_shapley_share_pct"]) for m in hyb_m])), 2),
            "max": round(float(np.max([float(m["shapley_operator_decomposition"]["attn_shapley_share_pct"]) for m in hyb_m])), 2),
        },
        "class_3b_n5_summary": {
            "n_models": len(cls_3b),
            "model_ids": [m["model_id"] for m in cls_3b],
            "fp16_acc_pct": round(float(np.mean([float(m["repair_policies_2hop_12rule"]["fp16_reference"]["acc_eval_summary"]["accuracy_pct"]) for m in cls_3b])), 1),
            "uw3_acc_pct": round(float(np.mean([float(m["repair_policies_2hop_12rule"]["uniform_w3_g64"]["acc_eval_summary"]["accuracy_pct"]) for m in cls_3b])), 1),
            "l25_acc_pct": round(float(np.mean([float(m["repair_policies_2hop_12rule"]["omri_top25_fp16_w3"]["acc_eval_summary"]["accuracy_pct"]) for m in cls_3b])), 1),
            "opsolo_acc_pct": round(float(np.mean([float(m["repair_policies_2hop_12rule"]["omri_op_solo_knapsack_w3"]["acc_eval_summary"]["accuracy_pct"]) for m in cls_3b])), 1),
            "opshap_acc_pct": round(float(np.mean([float(m["repair_policies_2hop_12rule"]["omri_op_shapley_knapsack_w3"]["acc_eval_summary"]["accuracy_pct"]) for m in cls_3b])), 1),
            "l25_bpw_mean": round(float(np.mean([float(m["repair_policies_2hop_12rule"]["omri_top25_fp16_w3"]["eff_bits"]) for m in cls_3b])), 2),
            "opshap_bpw_mean": round(float(np.mean([float(m["repair_policies_2hop_12rule"]["omri_op_shapley_knapsack_w3"]["eff_bits"]) for m in cls_3b])), 2),
        },
        "nf4_sqfr_g15": {
            "mean": round(float(np.mean(nf4_sqfr_f)), 2),
            "median": round(float(np.median(nf4_sqfr_f)), 2),
        },
        "opsh_worse_than_opsolo_acc_models": sorted([
            m["model_id"]
            for m in models
            if float(m["repair_policies_2hop_12rule"]["omri_op_shapley_knapsack_w3"]["acc_eval_summary"]["accuracy_pct"])
            < float(m["repair_policies_2hop_12rule"]["omri_op_solo_knapsack_w3"]["acc_eval_summary"]["accuracy_pct"])
        ]),
    }

    sha_new = atomic_write_json(EMP_JSON, d)
    print(f"ENRICHED_OK sha256={sha_new}")
    print("INT8_RATIO_EXACT:", d["module_b_real_cuda_bnb_vs_simulated"]["int8_ratio_real_over_sim_exact"])
    print("J11_KEYS:", len(d["joint_yates7_plus_repair4_holm11"]["contrasts"]))
    print("J11_RMS_FLIP:", d["joint_yates7_plus_repair4_holm11"]["contrasts"]["repair:omri_top25_minus_static_rms_top25_0bit_diff_ce_contrast"]["p_holm_11_sign_flip"])
    print("J11_NF4_DIR:", d["joint_yates7_plus_repair4_holm11"]["contrasts"]["repair:uniform_nf4_minus_fp16_ce_contrast"]["direction"])
    print("J12_ALL_REJ:", all(v["reject_holm12"] for v in d["joint_lofo_y152_plus_a342_holm12"]["comparisons"].values()))
    print("HEADLINE:", json.dumps(d["headline_cohort_aggregates"], indent=2))
    print("G14_BPW:", d["g14_sensitivity_excluding_zamba2"]["op_shapley_bpw_range"], "mean=", d["g14_sensitivity_excluding_zamba2"]["op_shapley_bpw_mean"])


if __name__ == "__main__":
    main()

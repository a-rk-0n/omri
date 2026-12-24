# SPDX-License-Identifier: Apache-2.0
"""
OMRI-QUANT v2 Analytical & Live Shapley Operator Primitives (`omri.instruments.quant_v2` — OMRI v1.2.4, introduced in v1.1.4 / Preprint #9).

Pure-NumPy, zero-external-database extensions over `OMRI-QUANT v1` (`quant_mri.py`):
  1. `compute_two_player_shapley_operator_decomposition`:
     Exact 2-player cooperative Shapley attribution separating sequence-mixer (`Attention / Mamba-2 /
     Conv / RWKV-7 TimeMix`) vs channel-mixer (`MLP / FFN / MoE / ChannelMix`) quantization
     fracture and quantifying cross-operator super-additivity `I_l = F_full - (F_attn + F_ffn)`.
  2. `select_operator_exact_byte_budget_fp16`:
     Deterministic greedy density selector protecting `(layer_idx, op_kind)` submodules in `FP16`
     within one model-wide parameter ceiling using per-layer reference accounting (`<= max_fp16_numel`,
     not an optimal 0/1 DP knapsack; ranks whatever float attributions are supplied).
  3. `compute_margin_calibration_diagnostics`:
     Per-trial `gold - rival` logit-margin collapse, fragile-margin flip-hazard curves,
     `CE-vs-argmax` divergence diagnostics, `Brier` score, and `ECE` (`10`-bin).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def compute_two_player_shapley_operator_decomposition(
    f_full: Sequence[float],
    f_attn: Sequence[float],
    f_ffn: Sequence[float],
    numel_attn: Sequence[int],
    numel_ffn: Sequence[int],
) -> Dict[str, Any]:
    """
    Exact 2-player Shapley decomposition per decoder layer:
      phi_l,attn = 0.5 * (F_l,attn + (F_l,full - F_l,ffn))
      phi_l,ffn  = 0.5 * (F_l,ffn  + (F_l,full - F_l,attn))
      phi_l,attn + phi_l,ffn == F_l,full  (exact conservation!)
    """
    n = len(f_full)
    if not (len(f_attn) == n and len(f_ffn) == n and len(numel_attn) == n and len(numel_ffn) == n):
        raise ValueError("All per-layer operator arrays must share identical length")

    rows: List[Dict[str, Any]] = []
    max_cons_err = 0.0
    tot_attn_phi = 0.0
    tot_ffn_phi = 0.0
    tot_inter = 0.0
    tot_full = 0.0
    n_super = 0
    n_sub = 0

    for li in range(n):
        ff = float(f_full[li])
        fa = float(f_attn[li])
        fm = float(f_ffn[li])
        na = int(numel_attn[li])
        nm = int(numel_ffn[li])
        phi_a = 0.5 * (fa + (ff - fm))
        phi_m = 0.5 * (fm + (ff - fa))
        inter = ff - (fa + fm)
        cons_err = abs((phi_a + phi_m) - ff)
        if cons_err > max_cons_err:
            max_cons_err = cons_err
        if inter > 1e-6:
            n_super += 1
        elif inter < -1e-6:
            n_sub += 1
        tot_attn_phi += phi_a
        tot_ffn_phi += phi_m
        tot_inter += inter
        tot_full += ff
        rows.append(
            {
                "layer_idx": li,
                "f_full_kl": round(ff, 7),
                "f_attn_solo_kl": round(fa, 7),
                "f_ffn_solo_kl": round(fm, 7),
                "interaction_I_kl": round(inter, 7),
                "shapley_phi_attn": round(phi_a, 7),
                "shapley_phi_ffn": round(phi_m, 7),
                "conservation_err": float(f"{cons_err:.3e}"),
                "numel_attn": na,
                "numel_ffn": nm,
                "solo_density_attn_per_m": round(fa * 1e6 / max(1, na), 6),
                "solo_density_ffn_per_m": round(fm * 1e6 / max(1, nm), 6),
                "shapley_density_attn_per_m": round(phi_a * 1e6 / max(1, na), 6),
                "shapley_density_ffn_per_m": round(phi_m * 1e6 / max(1, nm), 6),
            }
        )

    denom_abs = max(abs(tot_full), 1e-9)
    return {
        "n_layers": n,
        "shapley_conservation_max_abs_err": float(f"{max_cons_err:.3e}"),
        "total_f_full_kl": round(tot_full, 7),
        "total_shapley_phi_attn": round(tot_attn_phi, 7),
        "total_shapley_phi_ffn": round(tot_ffn_phi, 7),
        "total_cross_operator_interaction_kl": round(tot_inter, 7),
        "attn_shapley_share_pct": round(100.0 * tot_attn_phi / denom_abs, 2),
        "ffn_shapley_share_pct": round(100.0 * tot_ffn_phi / denom_abs, 2),
        "interaction_share_of_full_pct": round(100.0 * tot_inter / denom_abs, 2),
        "n_super_additive_layers": n_super,
        "n_sub_additive_layers": n_sub,
        "per_layer": rows,
    }


def select_operator_exact_byte_budget_fp16(
    op_rows: Sequence[Mapping[str, Any]],
    max_fp16_numel: int,
    ranking_mode: str = "shapley_density",
) -> Dict[str, Any]:
    """
    Deterministic greedy density selector protecting `(layer_idx, op_kind)` submodules in FP16
    within one model-wide parameter ceiling using per-layer reference accounting (`<= max_fp16_numel`;
    not an optimal 0/1 DP knapsack, and does not deduplicate tied parameters across layers).

    `ranking_mode`:
      - `"shapley_density"`: exact 2-player Shapley value per parameter (`phi_op / numel_op`);
      - `"solo_density"`: additive 1D solo fracture per parameter (`F_op / numel_op`).
    """
    if ranking_mode not in ("shapley_density", "solo_density"):
        raise ValueError(f"Unsupported ranking_mode: {ranking_mode!r}")

    items: List[Tuple[float, int, str, int]] = []
    for r in op_rows:
        li = int(r["layer_idx"])
        na = int(r["numel_attn"])
        nm = int(r["numel_ffn"])
        if ranking_mode == "shapley_density":
            sa = float(r["shapley_phi_attn"]) / max(1, na)
            sm = float(r["shapley_phi_ffn"]) / max(1, nm)
        else:
            sa = float(r["f_attn_solo_kl"]) / max(1, na)
            sm = float(r["f_ffn_solo_kl"]) / max(1, nm)
        if na > 0:
            items.append((sa, li, "attn", na))
        if nm > 0:
            items.append((sm, li, "ffn", nm))

    items.sort(key=lambda x: (-x[0], x[1], x[2]))
    used = 0
    selected: List[Tuple[int, str]] = []
    for _score, li, kind, numel in items:
        if used + numel <= int(max_fp16_numel):
            selected.append((li, kind))
            used += numel

    return {
        "ranking_mode": ranking_mode,
        "budget_max_fp16_numel": int(max_fp16_numel),
        "selected_fp16_numel": int(used),
        "budget_utilization_pct": round(100.0 * used / max(1, int(max_fp16_numel)), 2),
        "within_budget": bool(used <= int(max_fp16_numel)),
        "selected_ops": [{"layer_idx": li, "op_kind": k} for li, k in sorted(selected)],
        "n_attn_ops_protected": sum(1 for _, k in selected if k == "attn"),
        "n_ffn_ops_protected": sum(1 for _, k in selected if k == "ffn"),
    }


def compute_margin_calibration_diagnostics(
    fp16_margins: Sequence[float],
    q_margins: Sequence[float],
    fp16_hits: Sequence[int],
    q_hits: Sequence[int],
    q_top1_probs: Optional[Sequence[float]] = None,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Computes `gold - rival` logit-margin collapse, flip/rescue dynamics, fragile-margin hazard
    buckets, Brier score, and 10-bin ECE explaining `CE` vs `argmax` divergence.
    """
    if int(n_bins) < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins!r}")
    n_bins_i = int(n_bins)
    m_ref = np.asarray(fp16_margins, dtype=np.float64)
    m_q = np.asarray(q_margins, dtype=np.float64)
    h_ref = np.asarray(fp16_hits, dtype=np.int64)
    h_q = np.asarray(q_hits, dtype=np.int64)
    if m_ref.ndim != 1 or m_q.ndim != 1 or h_ref.ndim != 1 or h_q.ndim != 1:
        raise ValueError("All margin and hit inputs must be 1-D arrays")
    n = int(m_ref.shape[0])
    if n == 0 or not (m_q.shape[0] == n and h_ref.shape[0] == n and h_q.shape[0] == n):
        raise ValueError("Mismatched or empty margin/hit arrays")
    if not (np.all(np.isfinite(m_ref)) and np.all(np.isfinite(m_q))):
        raise ValueError("Margin arrays must contain only finite values")

    dm = m_q - m_ref
    flips = int(np.sum((h_ref == 1) & (h_q == 0)))
    rescues = int(np.sum((h_ref == 0) & (h_q == 1)))
    ref_ok = int(np.sum(h_ref == 1))
    ref_bad = int(np.sum(h_ref == 0))

    buckets: List[Dict[str, Any]] = []
    edges = [(-1e9, 0.0, "<=0.0"), (0.0, 0.5, "(0.0,0.5]"), (0.5, 1.5, "(0.5,1.5]"), (1.5, 3.0, "(1.5,3.0]"), (3.0, 1e9, ">3.0")]
    for lo, hi, lbl in edges:
        mask = (m_ref > lo) & (m_ref <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            fl_b = int(np.sum(mask & (h_ref == 1) & (h_q == 0)))
            ok_b = int(np.sum(mask & (h_ref == 1)))
            buckets.append(
                {
                    "fp16_margin_band": lbl,
                    "n_trials": cnt,
                    "n_fp16_correct": ok_b,
                    "n_flipped_wrong": fl_b,
                    "flip_rate_given_correct_pct": round(100.0 * fl_b / ok_b, 2) if ok_b > 0 else None,
                    "mean_margin_shift": round(float(np.mean(dm[mask])), 4),
                }
            )

    ece_val: Optional[float] = None
    brier_val: Optional[float] = None
    if q_top1_probs is not None:
        p_arr = np.asarray(q_top1_probs, dtype=np.float64)
        if p_arr.ndim != 1 or p_arr.shape[0] != n:
            raise ValueError(f"q_top1_probs must be 1-D of length {n}, got shape {p_arr.shape}")
        if not np.all(np.isfinite(p_arr)):
            raise ValueError("q_top1_probs must contain only finite values")
        p_arr = np.clip(p_arr, 0.0, 1.0)
        brier_val = round(float(np.mean((p_arr - h_q.astype(np.float64)) ** 2)), 5)
        ece_acc = 0.0
        for b in range(n_bins_i):
            lo_b = b / float(n_bins_i)
            hi_b = (b + 1) / float(n_bins_i)
            mb = (p_arr >= lo_b) & (p_arr < hi_b if b < n_bins_i - 1 else p_arr <= hi_b)
            cb = int(np.sum(mb))
            if cb > 0:
                ece_acc += (cb / float(n)) * abs(float(np.mean(h_q[mb])) - float(np.mean(p_arr[mb])))
        ece_val = round(ece_acc, 5)

    out_diag: Dict[str, Any] = {
        "n_trials": n,
        "n_bins": n_bins_i,
        "mean_fp16_margin": round(float(np.mean(m_ref)), 4),
        "mean_quant_margin": round(float(np.mean(m_q)), 4),
        "mean_margin_shift": round(float(np.mean(dm)), 4),
        "median_margin_shift": round(float(np.median(dm)), 4),
        "n_flipped_correct_to_wrong": flips,
        "n_rescued_wrong_to_correct": rescues,
        "flip_rate_given_fp16_correct_pct": round(100.0 * flips / ref_ok, 2) if ref_ok > 0 else 0.0,
        "rescue_rate_given_fp16_wrong_pct": round(100.0 * rescues / ref_bad, 2) if ref_bad > 0 else 0.0,
        "fragile_margin_band_lt_1p5_share_of_flips_pct": round(
            100.0 * int(np.sum((m_ref > 0.0) & (m_ref <= 1.5) & (h_ref == 1) & (h_q == 0))) / max(1, flips), 2
        )
        if flips > 0
        else 0.0,
        "brier_top1_score": brier_val,
        "ece_value": ece_val,
        f"ece_{n_bins_i}bin": ece_val,
        "hazard_buckets": buckets,
    }
    if n_bins_i == 10:
        out_diag["ece_10bin"] = ece_val
    return out_diag


def run_quant_v2_mri_suite(
    model: Any,
    forward_prompts_fn: Any,
    encode_fn: Any,
    lowbit_scheme: str = "w3_g64",
    fp16_budget_frac: float = 0.25,
    n_cal: int = 4,
    n_eval: int = 8,
    seed: int = 20261220,
) -> Dict[str, Any]:
    """
    Live single-session `OMRI-QUANT v2` (`--quant-v2`) scan:
      1. 2-player cooperative Shapley operator decomposition (`seq_mixer` vs `channel_mixer` vs `full` layer)
         with exact CPU backup restore (`max_weight_restore_abs_drift == 0.0` asserted in `finally:`);
      2. Exact parameter-budget greedy FP16 operator protection (`shapley_density` vs `solo_density`);
      3. `gold - rival` logit-margin collapse, hazard bands, Brier score, and 10-bin ECE on eval trials.
    """
    import torch

    from .._version import __version__
    from ..core.numerics import log_softmax_fp64
    from ..core.session import locate_sequence_and_channel_submodules, resolve_hf_backbone_anatomy
    from .quant_mri import (
        build_quant_mri_benchmark_prompts,
        decompose_quant_fracture_subspace_kl,
        quantize_dequantize_torch,
    )

    try:
        layers = list(resolve_hf_backbone_anatomy(model)["layers"])
    except Exception:
        raw_l = getattr(model, "layers", None) or getattr(getattr(model, "model", None), "layers", None)
        if raw_l is None:
            raise
        layers = list(raw_l)
    if len(layers) < 1:
        raise ValueError("OMRI-QUANT v2 requires >= 1 decoder layer")

    seq_params: List[List[Tuple[str, Any, Any]]] = []
    ch_params: List[List[Tuple[str, Any, Any]]] = []
    numel_attn: List[int] = []
    numel_ffn: List[int] = []

    for blk in layers:
        seq_m, ch_m, _, _ = locate_sequence_and_channel_submodules(blk)
        seq_ids = {id(p) for _, p in seq_m.named_parameters()} if seq_m is not None else set()
        ch_ids = {id(p) for _, p in ch_m.named_parameters()} if ch_m is not None else set()
        s_ent: List[Tuple[str, Any, Any]] = []
        c_ent: List[Tuple[str, Any, Any]] = []
        na, nm = 0, 0
        for pname, p in blk.named_parameters():
            if not (p.is_floating_point() and p.ndim >= 2):
                continue
            bak = p.detach().cpu().clone()
            if id(p) in seq_ids:
                s_ent.append((pname, p, bak))
                na += int(p.numel())
            elif id(p) in ch_ids or not seq_ids:
                c_ent.append((pname, p, bak))
                nm += int(p.numel())
            else:
                c_ent.append((pname, p, bak))
                nm += int(p.numel())
        seq_params.append(s_ent)
        ch_params.append(c_ent)
        numel_attn.append(na)
        numel_ffn.append(nm)

    tot_numel = max(1, sum(numel_attn) + sum(numel_ffn))
    max_fp16_numel = int(round(float(fp16_budget_frac) * tot_numel))

    bench = build_quant_mri_benchmark_prompts(
        encode_fn, m_candidates=16, high_rules=12, low_rules=4, n_cal=n_cal, n_eval=n_eval, seed=seed
    )
    tids_b = bench["bridge_tids_B"]
    tids_y = bench["target_tids_Y"]
    c2_12 = bench["conditions"]["2hop_12rule"]
    cal_ps = [pr["p_clean"] for pr in c2_12["calib_probes"]]
    ev_trials = list(c2_12["eval_trials"])
    ev_ps = [tr["prompt"] for tr in ev_trials]

    def _restore_entries(entries: Sequence[Tuple[str, Any, Any]]) -> float:
        md = 0.0
        with torch.no_grad():
            for _, p, bak in entries:
                p.copy_(bak.to(device=p.device, dtype=p.dtype))
                d = float((p.detach().cpu() - bak).abs().max().item())
                if d > md:
                    md = d
        return md

    def _quant_entries(entries: Sequence[Tuple[str, Any, Any]], sch: str) -> None:
        with torch.no_grad():
            for _, p, bak in entries:
                src = bak.to(device=p.device, dtype=p.dtype)
                qt, _ = quantize_dequantize_torch(src, scheme=sch)
                p.copy_(qt)

    def _mean_target_kl(ref_vecs: Sequence[Any], q_vecs: Sequence[Any]) -> Tuple[float, float]:
        kls: List[float] = []
        m_err = 0.0
        for zr, zq in zip(ref_vecs, q_vecs):
            dec = decompose_quant_fracture_subspace_kl(zr, zq, tids_b, tids_y)
            kls.append(float(dec["kl_cond_target_Y"]))
            m_err = max(m_err, float(dec["chain_rule_abs_err"]))
        return (float(np.mean(kls)) if kls else 0.0), m_err

    max_restore_drift = 0.0
    max_chain_err = 0.0
    try:
        ref_all = list(forward_prompts_fn(cal_ps + ev_ps))
        ref_cal = ref_all[: len(cal_ps)]
        ref_ev = ref_all[len(cal_ps) :]

        f_attn_l: List[float] = []
        f_ffn_l: List[float] = []
        f_full_l: List[float] = []
        for li in range(len(layers)):
            if seq_params[li]:
                _quant_entries(seq_params[li], lowbit_scheme)
                ka, ea = _mean_target_kl(ref_cal, list(forward_prompts_fn(cal_ps)))
                max_restore_drift = max(max_restore_drift, _restore_entries(seq_params[li]))
                max_chain_err = max(max_chain_err, ea)
            else:
                ka = 0.0
            if ch_params[li]:
                _quant_entries(ch_params[li], lowbit_scheme)
                km, em = _mean_target_kl(ref_cal, list(forward_prompts_fn(cal_ps)))
                max_restore_drift = max(max_restore_drift, _restore_entries(ch_params[li]))
                max_chain_err = max(max_chain_err, em)
            else:
                km = 0.0
            both_e = list(seq_params[li]) + list(ch_params[li])
            if both_e:
                _quant_entries(both_e, lowbit_scheme)
                kf, ef = _mean_target_kl(ref_cal, list(forward_prompts_fn(cal_ps)))
                max_restore_drift = max(max_restore_drift, _restore_entries(both_e))
                max_chain_err = max(max_chain_err, ef)
            else:
                kf = 0.0
            f_attn_l.append(ka)
            f_ffn_l.append(km)
            f_full_l.append(kf)

        shap = compute_two_player_shapley_operator_decomposition(f_full_l, f_attn_l, f_ffn_l, numel_attn, numel_ffn)
        sel_shap = select_operator_exact_byte_budget_fp16(shap["per_layer"], max_fp16_numel, ranking_mode="shapley_density")
        sel_solo = select_operator_exact_byte_budget_fp16(shap["per_layer"], max_fp16_numel, ranking_mode="solo_density")
        prot_set = {(int(o["layer_idx"]), str(o["op_kind"])) for o in sel_shap["selected_ops"]}

        # Evaluate Shapley-protected mixed-precision model on eval_trials for margin & calibration diagnostics
        q_entries_mixed: List[Tuple[str, Any, Any]] = []
        for li in range(len(layers)):
            if (li, "attn") not in prot_set:
                q_entries_mixed.extend(seq_params[li])
            if (li, "ffn") not in prot_set:
                q_entries_mixed.extend(ch_params[li])
        _quant_entries(q_entries_mixed, lowbit_scheme)
        q_ev = list(forward_prompts_fn(ev_ps))
        max_restore_drift = max(max_restore_drift, _restore_entries(q_entries_mixed))
    finally:
        for li in range(len(layers)):
            max_restore_drift = max(max_restore_drift, _restore_entries(list(seq_params[li]) + list(ch_params[li])))

    if max_restore_drift > 0.0:
        raise RuntimeError(f"OMRI-QUANT v2 bit-exact weight restore failed: drift={max_restore_drift}")

    y_arr = [int(t) for t in tids_y]
    fp16_margins: List[float] = []
    q_margins: List[float] = []
    fp16_hits: List[int] = []
    q_hits: List[int] = []
    q_probs: List[float] = []
    for tr, zr_raw, zq_raw in zip(ev_trials, ref_ev, q_ev):
        gtid = int(tr.get("target_tid", tr.get("gold_tid", y_arr[0])))
        zr = np.asarray(zr_raw, dtype=np.float64).reshape(-1)
        zq = np.asarray(zq_raw, dtype=np.float64).reshape(-1)
        rivals_r = [zr[t] for t in y_arr if t != gtid and t < zr.size] or [float(np.max(np.delete(zr, gtid)))]
        rivals_q = [zq[t] for t in y_arr if t != gtid and t < zq.size] or [float(np.max(np.delete(zq, gtid)))]
        fp16_margins.append(float(zr[gtid] - max(rivals_r)))
        q_margins.append(float(zq[gtid] - max(rivals_q)))
        fp16_hits.append(int(int(np.argmax(zr)) == gtid))
        pred_q = int(np.argmax(zq))
        q_hits.append(int(pred_q == gtid))
        lp_q = log_softmax_fp64(zq)
        q_probs.append(float(np.exp(lp_q[pred_q])))

    margin_diag = compute_margin_calibration_diagnostics(fp16_margins, q_margins, fp16_hits, q_hits, q_top1_probs=q_probs)
    return {
        "enabled": True,
        "instrument": "quant_v2",
        "instrument_version": __version__,
        "lowbit_scheme": lowbit_scheme,
        "zero_weight_restore_drift_verified": max_restore_drift == 0.0,
        "max_weight_restore_abs_drift": max_restore_drift,
        "subspace_kl_chain_rule_max_abs_err": float(f"{max_chain_err:.3e}"),
        "shapley_operator_decomposition": shap,
        "operator_fp16_selection_shapley": sel_shap,
        "operator_fp16_selection_solo": sel_solo,
        "margin_and_calibration_diagnostics": margin_diag,
    }

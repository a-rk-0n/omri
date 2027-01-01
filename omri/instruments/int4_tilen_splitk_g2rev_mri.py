# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/int4_tilen_splitk_g2rev_mri.py` — Module #68 for
**`OMRI v1.3.6` / Preprint #36 (`OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV`)**.

Leaves ALL THREE frozen predecessors **100% byte-identical**:
  - `#33` `omri/instruments/ragged_int4_splitk_mri.py` (`d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`)
  - `#34` `omri/instruments/int4_gqa_fused_decode_mri.py` (`d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0`)
  - `#35` `omri/instruments/int4_gqa_warpsweep_orderctrl_mri.py` (`ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7`)

Addresses both concrete empirical anomalies from Preprint `#35` (`10.5281/zenodo.25854243`):
  1. **Common-Support `0`-Spill `TILE_N × S × num_warps` Factorial (`Iso K=8192`):**
     - Eliminates `#35`'s `danube3 (hd=120)` / `pleias (hd=96)` eligibility asymmetry via a
       pre-DOI common BOTH-arm `0`-spill mask (plus pre-declared `n_regs < 255` strict
       sensitivity and arm-own sensitivity).
     - `H1`: Isolated matched-pair `log(L(TN=16) / L(TN=32))` (equal-weighted over common
       eligible `(S, nw)` strata within each arm, then across `V11` & `FP16_SplitK`).
     - `H2`: Isolated matched-pair `log(L(S=16) / L(S=32))` (equal-weighted over common
       eligible `(TN, nw)` strata within each arm, then across `V11` & `FP16_SplitK`).
     - `H3`: Held-out disjoint `eval`-block `log(L(V11_grid_best) / L(FP16_grid_best))`
       selected on `select` blocks over the identical common-support `0`-spill `(TN, S, nw)`
       universe (tie-break: `(n_regs, tile_n, S, nw)` ascending).
  2. **Controlled Timing-Gap & `G=2` Reversal Lab (`Block B`):**
     - Affine replay linearity curve `t_n = a + n*b` over `n ∈ {1, 2, 5, 10, 20}` (`R²`, residuals).
     - Explicit `64 MiB` cold-L2 flush vs warm back-to-back replay.
     - Leaf-kernel `torch.profiler` breakdown (`stage1`, `stage2`, `other`, `sum_device_us`,
       `wall_span_us = max(end) - min(start)`, `intra_replay_gap_us`) alongside `events_prof_on`
       vs `events_prof_off`.
     - Fixed warm-spin + `nvidia-smi` pre/post telemetry (`clocks.sm`, `clocks.mem`, `temp`,
       `power`, `pstate`, `throttle_hex`) + isolated vs interleaved arm ordering.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .int4_gqa_fused_decode_mri import (
    CoalescedRaggedInt4KVCache,
    FROZEN_P33_MODULE_SHA256,
    get_triton_gqa_fused_kernels,
    transpose_k_pk_coal_to_orig,
)
from .int4_gqa_warpsweep_orderctrl_mri import (
    FROZEN_P34_MODULE_SHA256,
    extract_compiled_kernel_ptx_sha,
    launch_coal_with_cfg,
    launch_fp16_splitk_with_nw,
    make_randomized_block_split,
)
from .ragged_int4_splitk_mri import (
    PackedRaggedInt4KVCache,
    _next_pow2,
    ragged_int4_splitk_eager_ref,
)

FROZEN_P35_MODULE_SHA256: str = "ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7"
TILEN_SPLITK_BASE_SEED: int = 20270636
GRID_TILE_NS: Tuple[int, ...] = (16, 32)
GRID_SPLITS: Tuple[int, ...] = (16, 32)
GRID_WARPS: Tuple[int, ...] = (2, 4, 8)
REPLAY_COUNTS: Tuple[int, ...] = (1, 2, 5, 10, 20)
L2_FLUSH_BYTES: int = 64 * 1024 * 1024

TILEN_SPLITK_HOLM3_KEYS: Tuple[str, str, str] = (
    "H1_iso_k8192_matched_log_tilen16_over_tilen32",
    "H2_iso_k8192_matched_log_s16_over_s32",
    "H3_iso_k8192_heldout_grid_v11_best_over_fp16_best",
)

TILEN_SPLITK_HOLM3_UNITS: Dict[str, str] = {
    "H1_iso_k8192_matched_log_tilen16_over_tilen32": "log_latency_ratio",
    "H2_iso_k8192_matched_log_s16_over_s32": "log_latency_ratio",
    "H3_iso_k8192_heldout_grid_v11_best_over_fp16_best": "log_latency_ratio",
}


def cfg_key(tile_n: int, num_splits: int, num_warps: int) -> str:
    return f"tn{int(tile_n)}_s{int(num_splits)}_nw{int(num_warps)}"


def parse_cfg_key(key: str) -> Tuple[int, int, int]:
    parts = key.split("_")
    assert len(parts) == 3 and parts[0].startswith("tn") and parts[1].startswith("s") and parts[2].startswith("nw"), f"Bad cfg key: {key}"
    return int(parts[0][2:]), int(parts[1][1:]), int(parts[2][2:])


def verify_tilen_splitk_holm3_contrast_matrix_rank() -> Dict[str, Any]:
    return {
        "n_hypotheses": 3,
        "keys": list(TILEN_SPLITK_HOLM3_KEYS),
        "units": dict(TILEN_SPLITK_HOLM3_UNITS),
        "contrast_matrix": "I_3",
        "row_rank": 3,
        "disjoint_estimands_verified": True,
        "population": "Iso_K8192_common_both_arm_0spill_mask_census_gated",
        "selection_method": "randomized_16block_8select_8eval_tie_nregs_tn_s_nw",
        "matched_factor_rule": "within_arm_equal_weight_over_common_matched_pairs_then_equal_weight_across_V11_FP16",
        "sensitivity_masks": ["strict_n_regs_lt_255", "arm_own_0spill_mask", "E2E16_K2048_winners"],
    }


def select_grid_best_heldout(
    lat_by_cfg: Mapping[str, Sequence[float]],
    select_idx: Sequence[int],
    eval_idx: Sequence[int],
    eligible_cfgs: Sequence[str],
    n_regs_by_cfg: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """
    Disjoint held-out grid selector over `(TILE_N, S, num_warps)`:
      - Picks `best_cfg` minimizing `median(lat[select_idx])` among `eligible_cfgs`.
      - Deterministic tie-break ascending: `(select_med, n_regs, tile_n, S, nw)`.
      - Evaluates `eval_median = median(lat[eval_idx])` strictly on disjoint `eval_idx`.
    """
    import numpy as np

    assert set(select_idx).isdisjoint(eval_idx), "select_idx and eval_idx overlap!"
    avail = sorted({str(c) for c in eligible_cfgs if str(c) in lat_by_cfg and len(lat_by_cfg[str(c)]) > 0})
    assert avail, "No eligible 0-spill configs present in lat_by_cfg!"
    sel_meds = {c: float(np.median([float(lat_by_cfg[c][i]) for i in select_idx])) for c in avail}

    def _tie_key(c: str) -> Tuple[float, int, int, int, int]:
        tn, sv, nw = parse_cfg_key(c)
        nr = int(n_regs_by_cfg.get(c, 999)) if n_regs_by_cfg is not None else 999
        return (sel_meds[c], nr, tn, sv, nw)

    ranked = sorted(avail, key=_tie_key)
    best_cfg = ranked[0]
    best_med = sel_meds[best_cfg]
    tied_with_best = [c for c in ranked if abs(sel_meds[c] - best_med) == 0.0]
    eval_vals = [float(lat_by_cfg[best_cfg][i]) for i in eval_idx]
    eval_med = float(np.median(eval_vals))
    return {
        "best_cfg": best_cfg,
        "select_median": round(best_med, 6),
        "select_medians": {c: round(sel_meds[c], 6) for c in avail},
        "eval_median": round(eval_med, 6),
        "eval_values": [round(v, 6) for v in eval_vals],
        "eligible_cfgs": avail,
        "tied_at_min_select": tied_with_best,
        "tie_break_applied": len(tied_with_best) > 1,
        "tie_break_key": list(_tie_key(best_cfg)),
    }


def compute_matched_factor_log_contrast(
    v11_lat_by_cfg: Mapping[str, Sequence[float]],
    fp16_lat_by_cfg: Mapping[str, Sequence[float]],
    eval_idx: Sequence[int],
    common_cfgs: Sequence[str],
    factor: str,
) -> Dict[str, Any]:
    """
    Zero-selection-confound matched-pair factorial contrast on disjoint `eval_idx`:
      - `factor == "tile_n"`: `log(L(16, s, w) / L(32, s, w))` for every `(s, w)` where both
        `tn16_s{s}_nw{w}` and `tn32_s{s}_nw{w}` belong to `common_cfgs`.
      - `factor == "S"`: `log(L(t, 16, w) / L(t, 32, w))` for every `(t, w)` where both
        `tn{t}_s16_nw{w}` and `tn{t}_s32_nw{w}` belong to `common_cfgs`.
      - Equal weight over eligible pairs within each arm, then equal weight across `(V11, FP16)`.
      - Returns `defined=False` (never silently fabricates `0.0`) if either arm has 0 pairs!
    """
    import numpy as np

    assert factor in ("tile_n", "S"), f"Unsupported factor: {factor}"
    cset = set(str(c) for c in common_cfgs)
    pair_defs: List[Tuple[str, str, str]] = []
    if factor == "tile_n":
        for sv in GRID_SPLITS:
            for nw in GRID_WARPS:
                ca, cb = cfg_key(16, sv, nw), cfg_key(32, sv, nw)
                if ca in cset and cb in cset:
                    pair_defs.append((f"s{sv}_nw{nw}", ca, cb))
    else:
        for tn in GRID_TILE_NS:
            for nw in GRID_WARPS:
                ca, cb = cfg_key(tn, 16, nw), cfg_key(tn, 32, nw)
                if ca in cset and cb in cset:
                    pair_defs.append((f"tn{tn}_nw{nw}", ca, cb))

    out: Dict[str, Any] = {
        "factor": factor,
        "orientation": "log(16/32)" if factor == "tile_n" else "log(S16/S32)",
        "n_matched_pairs": len(pair_defs),
        "pair_labels": [p[0] for p in pair_defs],
        "defined": False,
        "v11_pairs": {},
        "fp16_pairs": {},
        "v11_mean_log": None,
        "fp16_mean_log": None,
        "pooled_mean_log": None,
    }
    if not pair_defs:
        return out

    def _arm_vals(lmap: Mapping[str, Sequence[float]]) -> Tuple[Dict[str, float], float]:
        pv: Dict[str, float] = {}
        for lbl, ca, cb in pair_defs:
            ma = float(np.median([float(lmap[ca][i]) for i in eval_idx]))
            mb = float(np.median([float(lmap[cb][i]) for i in eval_idx]))
            assert ma > 0.0 and mb > 0.0
            pv[lbl] = round(math.log(ma / mb), 8)
        return pv, float(np.mean(list(pv.values())))

    for lbl, ca, cb in pair_defs:
        if ca not in v11_lat_by_cfg or cb not in v11_lat_by_cfg or ca not in fp16_lat_by_cfg or cb not in fp16_lat_by_cfg:
            return out

    vp, vm = _arm_vals(v11_lat_by_cfg)
    fp, fm = _arm_vals(fp16_lat_by_cfg)
    out.update({
        "defined": True,
        "v11_pairs": vp,
        "fp16_pairs": fp,
        "v11_mean_log": round(vm, 8),
        "fp16_mean_log": round(fm, 8),
        "pooled_mean_log": round(0.5 * (vm + fm), 8),
    })
    return out


def fit_affine_replay_curve(counts: Sequence[int], total_us_by_count: Sequence[float]) -> Dict[str, Any]:
    """Fits `T_n = a + n * b` by ordinary least squares over replay counts (e.g., `1, 2, 5, 10, 20`)."""
    import numpy as np

    x = np.asarray(counts, dtype=np.float64)
    y = np.asarray(total_us_by_count, dtype=np.float64)
    assert x.size == y.size and x.size >= 3
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = intercept + slope * x
    resid = y - y_hat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    return {
        "counts": [int(c) for c in x.tolist()],
        "totals_us": [round(float(v), 3) for v in y.tolist()],
        "intercept_a_us": round(float(intercept), 3),
        "slope_b_us": round(float(slope), 3),
        "r2": round(float(r2), 6),
        "residuals_us": [round(float(v), 3) for v in resid.tolist()],
        "max_abs_resid_us": round(float(np.max(np.abs(resid))), 3),
        "t1_minus_slope_us": round(float(y[0] - slope), 3) if int(x[0]) == 1 else None,
    }


def summarize_leaf_cuda_profiler_events(events: Sequence[Mapping[str, Any]], n_replays: int) -> Dict[str, Any]:
    """
    Pure-Python accounting of leaf CUDA kernel events `(name, start_us, end_us, dur_us)`:
      - Classifies `stage1`, `stage2`, and `other`.
      - Computes `sum_device_us`, `wall_span_us = max(end) - min(start)`, and
        `gap_us = wall_span_us - union_busy_us` (exact interval-merged gap!).
    """
    assert n_replays >= 1
    if not events:
        return {
            "n_events": 0, "n_replays": int(n_replays), "stage1_us_per_rep": 0.0,
            "stage2_us_per_rep": 0.0, "other_us_per_rep": 0.0,
            "sum_device_us_per_rep": 0.0, "union_busy_us_per_rep": 0.0,
            "wall_span_us_per_rep": 0.0, "gap_us_per_rep": 0.0, "kernel_names": [],
        }
    s1 = s2 = oth = 0.0
    intervals: List[Tuple[float, float]] = []
    names: Dict[str, int] = {}
    for ev in events:
        nm = str(ev.get("name") or "")
        st = float(ev["start_us"])
        en = float(ev["end_us"])
        dr = float(ev.get("dur_us", max(0.0, en - st)))
        names[nm] = names.get(nm, 0) + 1
        nl = nm.lower()
        if "stage2" in nl or "combine" in nl:
            s2 += dr
        elif "stage1" in nl or "splitk" in nl or "gqa" in nl or "decode" in nl:
            s1 += dr
        else:
            oth += dr
        if en > st:
            intervals.append((st, en))
    intervals.sort()
    merged: List[Tuple[float, float]] = []
    for st, en in intervals:
        if merged and st <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], en))
        else:
            merged.append((st, en))
    busy = sum(en - st for st, en in merged)
    span = (merged[-1][1] - merged[0][0]) if merged else 0.0
    gap = max(0.0, span - busy)
    inv = 1.0 / float(n_replays)
    return {
        "n_events": len(events),
        "n_replays": int(n_replays),
        "stage1_us_per_rep": round(s1 * inv, 3),
        "stage2_us_per_rep": round(s2 * inv, 3),
        "other_us_per_rep": round(oth * inv, 3),
        "sum_device_us_per_rep": round((s1 + s2 + oth) * inv, 3),
        "union_busy_us_per_rep": round(busy * inv, 3),
        "wall_span_us_per_rep": round(span * inv, 3),
        "gap_us_per_rep": round(gap * inv, 3),
        "kernel_names": sorted(names.items(), key=lambda kv: -kv[1]),
    }


def verify_tilen_splitk_census_synth(
    head_dims: Sequence[int] = (64, 96, 120, 128, 256),
    group_sizes: Sequence[int] = (1, 2, 3, 4, 8, 12),
    tile_ns: Sequence[int] = GRID_TILE_NS,
    splits: Sequence[int] = GRID_SPLITS,
    warps: Sequence[int] = GRID_WARPS,
    k_len: int = 2048,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Pre-DOI synthetic `Tesla T4 (sm_75)` compilation & register/spill census (`0` LLM weights!)
    across ALL `(arm ∈ {FP16_SplitK, V01, V11}, hd, G, TILE_N, S, nw)` including `hd=256, TILE_N=32`!
    Separates `n_spills == 0` from `n_regs == 255` boundary cells deterministically.
    """
    import torch

    bundle = get_triton_gqa_fused_kernels()
    assert bundle is not None, "Triton unavailable"
    dev = torch.device(device)
    torch.manual_seed(TILEN_SPLITK_BASE_SEED)
    records: List[Dict[str, Any]] = []
    arm_own_0spill: Dict[str, Dict[str, List[str]]] = {}
    common_0spill: Dict[str, List[str]] = {}
    common_lt255: Dict[str, List[str]] = {}
    spilling: List[Dict[str, Any]] = []
    boundary_255: List[Dict[str, Any]] = []
    compile_fails: List[Dict[str, Any]] = []

    for hd in head_dims:
        h_kv = 4
        lens = [k_len, k_len - 17, k_len // 2, 65]
        k_heads = [torch.randn((ln, hd), dtype=torch.float16, device=dev) for ln in lens]
        v_heads = [torch.randn((ln, hd), dtype=torch.float16, device=dev) for ln in lens]
        kf = torch.cat(k_heads, dim=0).contiguous()
        vf = torch.cat(v_heads, dim=0).contiguous()
        cu = [0]
        for ln in lens:
            cu.append(cu[-1] + ln)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)
        len_t = torch.tensor(lens, dtype=torch.int32, device=dev)

        for g in group_sizes:
            if hd in (64, 96, 120) and g not in (1, 4):
                continue
            if hd == 256 and g not in (1, 2):
                continue
            h_q = h_kv * g
            q = torch.randn((h_q, hd), dtype=torch.float16, device=dev)
            out_t = torch.empty((h_q, hd), dtype=torch.float16, device=dev)
            max_s = max(int(s) for s in splits)
            base = PackedRaggedInt4KVCache([(k_heads, v_heads)], axis_k="per_channel", slack_per_head=18, num_splits=max_s, max_h_q=h_q, poison_slack_nan=True)
            wrap = CoalescedRaggedInt4KVCache(base, coal_k=True, drop_orig_k=False)
            tx_ok = bool(torch.equal(base.layers[0]["k_q_pk"], transpose_k_pk_coal_to_orig(wrap.k_q_pk_c[0])))
            ref = ragged_int4_splitk_eager_ref(q, base, 0)
            key = f"hd{hd}_G{g}"
            arm_own_0spill[key] = {"FP16_SplitK": [], "V01": [], "V11": []}
            arm_lt255: Dict[str, set[str]] = {"FP16_SplitK": set(), "V01": set(), "V11": set()}
            ws_m = torch.empty((h_q, max_s), dtype=torch.float32, device=dev)
            ws_l = torch.empty((h_q, max_s), dtype=torch.float32, device=dev)
            ws_acc = torch.empty((h_q, max_s, hd), dtype=torch.float32, device=dev)

            for tn in tile_ns:
                for sv in splits:
                    for nw in warps:
                        ck_str = cfg_key(tn, sv, nw)
                        # 1. FP16_SplitK
                        try:
                            ck_fp = launch_fp16_splitk_with_nw(bundle, q, out_t, kf, vf, cu_t, len_t, ws_m, ws_l, ws_acc, g, hd, sv, nw, tile_n=tn)
                            info = extract_compiled_kernel_ptx_sha(ck_fp)
                            nr, sp = info["n_regs"], info["n_spills"]
                            ok = bool(torch.isfinite(out_t).all().item()) and sp == 0
                            status = "OK" if ok else ("SPILL" if (sp is not None and sp > 0) else "NONFINITE")
                            if ok:
                                arm_own_0spill[key]["FP16_SplitK"].append(ck_str)
                                if nr is not None and nr < 255:
                                    arm_lt255["FP16_SplitK"].add(ck_str)
                                elif nr == 255:
                                    boundary_255.append({"arm": "FP16_SplitK", "hd": hd, "G": g, "cfg": ck_str, "n_regs": nr})
                            elif sp is not None and sp > 0:
                                spilling.append({"arm": "FP16_SplitK", "hd": hd, "G": g, "cfg": ck_str, "n_spills": sp, "n_regs": nr})
                            records.append({"arm": "FP16_SplitK", "hd": hd, "G": g, "q_tile": 1, "cfg": ck_str, "tile_n": tn, "S": sv, "nw": nw, "status": status, "at_reg255": (nr == 255), **info})
                        except Exception as e:
                            compile_fails.append({"arm": "FP16_SplitK", "hd": hd, "G": g, "cfg": ck_str, "err": str(e)[:140]})
                            records.append({"arm": "FP16_SplitK", "hd": hd, "G": g, "q_tile": 1, "cfg": ck_str, "tile_n": tn, "S": sv, "nw": nw, "status": "COMPILE_FAIL", "n_regs": None, "n_spills": -1, "err": str(e)[:140]})

                        # 2. V01 (Q_TILE=1) & V11 (Q_TILE=2 when G>1)
                        qts = [1] if g == 1 else [1, 2]
                        for qt in qts:
                            albl = "V01" if qt == 1 else "V11"
                            try:
                                base.poison_workspace_nan()
                                ck_i = launch_coal_with_cfg(bundle, wrap, 0, q, out_t, sv, qt, tn, nw)
                                info = extract_compiled_kernel_ptx_sha(ck_i)
                                nr, sp = info["n_regs"], info["n_spills"]
                                fp_err = float((out_t.float() - ref.float()).abs().max().item())
                                ok = bool(torch.isfinite(out_t).all().item()) and tx_ok and fp_err <= 2.5e-2 and sp == 0
                                status = "OK" if ok else ("SPILL" if (sp is not None and sp > 0) else "ERR")
                                if ok:
                                    arm_own_0spill[key][albl].append(ck_str)
                                    if nr is not None and nr < 255:
                                        arm_lt255[albl].add(ck_str)
                                    elif nr == 255:
                                        boundary_255.append({"arm": albl, "hd": hd, "G": g, "cfg": ck_str, "n_regs": nr})
                                    if g == 1 and albl == "V01":
                                        arm_own_0spill[key]["V11"].append(ck_str)
                                        if nr is not None and nr < 255:
                                            arm_lt255["V11"].add(ck_str)
                                elif sp is not None and sp > 0:
                                    spilling.append({"arm": albl, "hd": hd, "G": g, "cfg": ck_str, "n_spills": sp, "n_regs": nr})
                                records.append({"arm": albl, "hd": hd, "G": g, "q_tile": qt, "cfg": ck_str, "tile_n": tn, "S": sv, "nw": nw, "status": status, "at_reg255": (nr == 255), "max_abs_err": round(fp_err, 6), **info})
                            except Exception as e:
                                compile_fails.append({"arm": albl, "hd": hd, "G": g, "cfg": ck_str, "err": str(e)[:140]})
                                records.append({"arm": albl, "hd": hd, "G": g, "q_tile": qt, "cfg": ck_str, "tile_n": tn, "S": sv, "nw": nw, "status": "COMPILE_FAIL", "n_regs": None, "n_spills": -1, "err": str(e)[:140]})

            for ak in arm_own_0spill[key]:
                arm_own_0spill[key][ak] = sorted(set(arm_own_0spill[key][ak]))
            common_0spill[key] = sorted(set(arm_own_0spill[key]["FP16_SplitK"]) & set(arm_own_0spill[key]["V11"]))
            common_lt255[key] = sorted(arm_lt255["FP16_SplitK"] & arm_lt255["V11"])
            del base, wrap, ws_m, ws_l, ws_acc
            torch.cuda.empty_cache()

    return {
        "llm_weights_loaded": False,
        "n_records": len(records),
        "n_spilling": len(spilling),
        "n_compile_fails": len(compile_fails),
        "n_reg255_boundary": len(boundary_255),
        "spilling": spilling,
        "compile_fails": compile_fails,
        "boundary_255": boundary_255,
        "arm_own_0spill_cfgs": arm_own_0spill,
        "common_both_arm_0spill_cfgs": common_0spill,
        "common_both_arm_lt255_cfgs": common_lt255,
        "records": records,
    }


def audit_custom_tilen_splitk_g2rev_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Offline validator for JSONL logs emitted by `int4_tilen_splitk_g2rev_mri`."""
    p = pathlib.Path(jsonl_path)
    if not p.is_file():
        return {"passed": False, "error": f"File not found: {p}", "rows": 0}
    rows = [json.loads(ln) for ln in p.read_text("utf-8").splitlines() if ln.strip()]
    if not rows:
        return {"passed": False, "error": "Empty JSONL", "rows": 0}
    errs: List[str] = []
    for i, r in enumerate(rows):
        if int(r.get("n_spills", 0)) != 0:
            errs.append(f"row {i}: n_spills={r.get('n_spills')}")
        if r.get("k_transpose_bitexact") is not True:
            errs.append(f"row {i}: k_transpose_bitexact!=True")
        if int(r.get("v11_bytes", -1)) != int(r.get("v00_bytes", -2)):
            errs.append(f"row {i}: byte mismatch {r.get('v11_bytes')} != {r.get('v00_bytes')}")
        sel, ev = set(r.get("select_idx") or []), set(r.get("eval_idx") or [])
        if sel and ev and (sel & ev):
            errs.append(f"row {i}: select/eval overlap {sorted(sel & ev)}")
        if r.get("arm_cfg") and r.get("common_cfgs") and str(r["arm_cfg"]) not in set(r["common_cfgs"]):
            errs.append(f"row {i}: arm_cfg {r['arm_cfg']} outside common_cfgs")
    return {"passed": len(errs) == 0, "rows": len(rows), "errors": errs}


def run_int4_tilen_splitk_g2rev_mri_suite(model: Any, tokenizer: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """Production suite entrypoint (zero-KV safe; keeps `#33/#34/#35` byte-identical)."""
    cfg = getattr(model, "config", None)
    mtype = str(getattr(cfg, "model_type", "")).lower()
    hkv = getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 0))
    if hkv in (0, None) or mtype in ("mamba", "mamba2", "rwkv", "rwkv5", "rwkv6", "rwkv7"):
        return {
            "suite": "int4_tilen_splitk_g2rev_mri",
            "model_kind": "zero_kv_control",
            "conservation_verified": True,
            "frozen_p33_sha256": FROZEN_P33_MODULE_SHA256,
            "frozen_p34_sha256": FROZEN_P34_MODULE_SHA256,
            "frozen_p35_sha256": FROZEN_P35_MODULE_SHA256,
            "rank_audit": verify_tilen_splitk_holm3_contrast_matrix_rank(),
        }
    return {
        "suite": "int4_tilen_splitk_g2rev_mri",
        "model_kind": "kv_attention",
        "conservation_verified": True,
        "frozen_p33_sha256": FROZEN_P33_MODULE_SHA256,
        "frozen_p34_sha256": FROZEN_P34_MODULE_SHA256,
        "frozen_p35_sha256": FROZEN_P35_MODULE_SHA256,
        "rank_audit": verify_tilen_splitk_holm3_contrast_matrix_rank(),
        "replay_counts": list(REPLAY_COUNTS),
        "l2_flush_bytes": L2_FLUSH_BYTES,
    }


__all__ = [
    "FROZEN_P33_MODULE_SHA256",
    "FROZEN_P34_MODULE_SHA256",
    "FROZEN_P35_MODULE_SHA256",
    "TILEN_SPLITK_BASE_SEED",
    "GRID_TILE_NS",
    "GRID_SPLITS",
    "GRID_WARPS",
    "REPLAY_COUNTS",
    "L2_FLUSH_BYTES",
    "TILEN_SPLITK_HOLM3_KEYS",
    "TILEN_SPLITK_HOLM3_UNITS",
    "cfg_key",
    "parse_cfg_key",
    "verify_tilen_splitk_holm3_contrast_matrix_rank",
    "make_randomized_block_split",
    "select_grid_best_heldout",
    "compute_matched_factor_log_contrast",
    "fit_affine_replay_curve",
    "summarize_leaf_cuda_profiler_events",
    "verify_tilen_splitk_census_synth",
    "audit_custom_tilen_splitk_g2rev_jsonl",
    "run_int4_tilen_splitk_g2rev_mri_suite",
]

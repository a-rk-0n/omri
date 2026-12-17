# SPDX-License-Identifier: Apache-2.0
"""
Lagrangian Rate-Distortion Pareto Optimal KV-Cache Allocator (`--rate-distortion`, `Qwen §3.4`).

Replaces ad-hoc uniform heuristics ("top 15% full, rest local-64") with exact convex-hull
Rate-Distortion optimization across measured per-layer `(ByteRate_l(m), Distortion_KL_l(m))`
pairs under an additive surrogate `sum_l D_l(m_l)` (which is then verified jointly end-to-end
by `omri/recipes/verify_slim.py` with Split-Conformal & Clopper-Pearson bounds!).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .kivi_snapkv import compute_kivi_exact_byte_budget


def solve_lagrangian_pareto_kv_allocation(
    layer_rd_table: Sequence[Dict[str, Any]],
    target_retention_budgets_pct: Sequence[float] = (20.0, 30.0, 40.0, 50.0, 75.0),
) -> Dict[str, Any]:
    """
    Given `layer_rd_table`, where each entry corresponds to one attention layer `li`:
      `{"layer_idx": li, "full_bytes": B_full, "modes": [{"mode": str, "bytes": int, "kl_mean": float}, ...]}`
    computes:
      1. The exact lower convex hull of the additive single-layer surrogate Rate-Distortion objective
         `min_{m_l} sum_l (D_l(m_l) + lambda * R_l(m_l))` by pruning each layer to its monotone 2D
         lower convex hull vertices and sweeping all exact midpoint & boundary Lagrangian multipliers
         between consecutive hull segment slopes `(D_r - D_{r+1}) / (R_{r+1} - R_r)`.
      2. For each requested `target_retention_budgets_pct`, selects the feasible convex-hull vertex
         with `total_bytes <= target_fraction * total_full_bytes` and applies 1-pass greedy marginal
         refinement inside any discrete remaining byte slack (joint non-additive multi-layer distortion
         is subsequently certified on held-out splits by `omri/recipes/verify_slim.py`).
    """
    if not layer_rd_table:
        return {"enabled": False, "pareto_frontier": [], "budget_allocations": {}}

    total_full_bytes = sum(int(row["full_bytes"]) for row in layer_rd_table)
    if total_full_bytes <= 0:
        return {"enabled": False, "pareto_frontier": [], "budget_allocations": {}}

    # 1. Prune dominated modes and compute exact 2D monotone lower convex hull per layer
    pruned_layers: List[Tuple[int, int, List[Dict[str, Any]]]] = []
    hull_breakpoints: List[float] = []

    for row in layer_rd_table:
        li = int(row["layer_idx"])
        fb = int(row["full_bytes"])
        modes = sorted(row["modes"], key=lambda m: (int(m["bytes"]), float(m["kl_mean"])))
        undom: List[Dict[str, Any]] = []
        best_kl = float("inf")
        for m in modes:
            kl_v = float(m["kl_mean"])
            if not undom:
                undom.append(m)
                best_kl = kl_v
            elif int(m["bytes"]) == int(undom[-1]["bytes"]):
                if kl_v < float(undom[-1]["kl_mean"]):
                    undom[-1] = m
                    best_kl = min(best_kl, kl_v)
            elif kl_v < best_kl - 1e-12:
                undom.append(m)
                best_kl = kl_v

        # Monotone-chain lower convex hull on decreasing distortion D(R):
        # segment slopes `-dD / dR > 0` MUST be strictly decreasing along the lower hull!
        hull: List[Dict[str, Any]] = []
        for pt in undom:
            while len(hull) >= 2:
                a, b = hull[-2], hull[-1]
                dab_kl = float(a["kl_mean"]) - float(b["kl_mean"])
                dab_b = float(int(b["bytes"]) - int(a["bytes"]))
                dbc_kl = float(b["kl_mean"]) - float(pt["kl_mean"])
                dbc_b = float(int(pt["bytes"]) - int(b["bytes"]))
                # Slope(a->b) <= Slope(b->pt) means `b` lies on or above chord `a->pt` (dominated on convex hull)
                if dab_kl * dbc_b <= dbc_kl * dab_b + 1e-18:
                    hull.pop()
                else:
                    break
            hull.append(pt)

        for idx_h in range(len(hull) - 1):
            db = float(int(hull[idx_h + 1]["bytes"]) - int(hull[idx_h]["bytes"]))
            dk = float(hull[idx_h]["kl_mean"]) - float(hull[idx_h + 1]["kl_mean"])
            if db > 0.0 and dk > 0.0:
                hull_breakpoints.append(dk / db)

        # Keep full undominated set for discrete greedy slack refinement while hull_breakpoints enumerate exact hull vertices
        pruned_layers.append((li, fb, undom))

    bp_sorted = sorted(set(x for x in hull_breakpoints if x > 0.0))
    slopes: List[float] = [0.0]
    if bp_sorted:
        slopes.append(bp_sorted[0] * 0.5)
        for i_bp, bp_v in enumerate(bp_sorted):
            slopes.append(bp_v)
            if i_bp + 1 < len(bp_sorted):
                slopes.append(0.5 * (bp_v + bp_sorted[i_bp + 1]))
        slopes.append(bp_sorted[-1] * 2.0 + 1.0)
    else:
        slopes.extend([1e-6, 1.0])

    unique_lams = sorted(set(max(0.0, float(x)) for x in slopes))
    seen_scheds: set[Tuple[Tuple[int, str], ...]] = set()
    frontier: List[Dict[str, Any]] = []

    for lam in unique_lams:
        sched: Dict[int, Dict[str, Any]] = {}
        tot_b = 0
        tot_kl = 0.0
        sig_list: List[Tuple[int, str]] = []
        for li, _fb, modes in pruned_layers:
            best_m = min(modes, key=lambda m: float(m["kl_mean"]) + lam * float(m["bytes"]))
            sched[li] = best_m
            tot_b += int(best_m["bytes"])
            tot_kl += float(best_m["kl_mean"])
            sig_list.append((li, str(best_m["mode"])))
        sig = tuple(sig_list)
        if sig not in seen_scheds:
            seen_scheds.add(sig)
            ret_pct = 100.0 * float(tot_b) / float(total_full_bytes)
            frontier.append(
                {
                    "lambda_nats_per_byte": round(lam, 12),
                    "total_bytes": int(tot_b),
                    "retention_pct_of_full": round(ret_pct, 2),
                    "savings_pct": round(100.0 - ret_pct, 2),
                    "additive_surrogate_kl_nats": round(tot_kl, 6),
                    "per_layer_mode": {str(li): str(sched[li]["mode"]) for li in sorted(sched)},
                }
            )

    frontier.sort(key=lambda r: (r["total_bytes"], r["additive_surrogate_kl_nats"]))

    # Build targeted budget allocations with greedy slack refinement
    mode_lookup = {li: {str(m["mode"]): m for m in modes} for li, _fb, modes in pruned_layers}
    all_modes_by_layer = {li: modes for li, _fb, modes in pruned_layers}
    allocations: Dict[str, Any] = {}

    for b_pct in target_retention_budgets_pct:
        cap_bytes = int(round(total_full_bytes * (float(b_pct) / 100.0)))
        feasible = [pt for pt in frontier if pt["total_bytes"] <= cap_bytes]
        base_pt = min(feasible, key=lambda r: r["additive_surrogate_kl_nats"]) if feasible else frontier[0]
        cur_choice: Dict[int, Dict[str, Any]] = {
            li: mode_lookup[li][base_pt["per_layer_mode"][str(li)]] for li, _, _ in pruned_layers
        }
        cur_bytes = sum(int(m["bytes"]) for m in cur_choice.values())

        # Greedy upgrade within remaining slack `cap_bytes - cur_bytes`
        while True:
            best_gain_per_byte = 0.0
            best_upgrade: Tuple[int, Dict[str, Any]] | None = None
            for li, modes in all_modes_by_layer.items():
                cm = cur_choice[li]
                for cand in modes:
                    db = int(cand["bytes"]) - int(cm["bytes"])
                    dkl = float(cm["kl_mean"]) - float(cand["kl_mean"])
                    if db > 0 and cur_bytes + db <= cap_bytes and dkl > 1e-9:
                        ratio = dkl / float(db)
                        if ratio > best_gain_per_byte:
                            best_gain_per_byte = ratio
                            best_upgrade = (li, cand)
            if best_upgrade is None:
                break
            u_li, u_m = best_upgrade
            cur_bytes += int(u_m["bytes"]) - int(cur_choice[u_li]["bytes"])
            cur_choice[u_li] = u_m

        fin_kl = sum(float(m["kl_mean"]) for m in cur_choice.values())
        ret_f = 100.0 * float(cur_bytes) / float(total_full_bytes)
        mode_hist: Dict[str, int] = {}
        for m in cur_choice.values():
            mn = str(m["mode"])
            mode_hist[mn] = mode_hist.get(mn, 0) + 1

        allocations[f"budget_{int(round(b_pct))}pct"] = {
            "target_budget_pct": float(b_pct),
            "budget_infeasible": bool(not feasible),
            "achieved_retention_pct": round(ret_f, 2),
            "achieved_kv_savings_pct": round(100.0 - ret_f, 2),
            "allocated_bytes": int(cur_bytes),
            "full_bytes": int(total_full_bytes),
            "additive_surrogate_kl_nats": round(fin_kl, 6),
            "mode_counts": mode_hist,
            "per_layer_schedule": {str(li): str(cur_choice[li]["mode"]) for li in sorted(cur_choice)},
        }

    return {
        "enabled": True,
        "n_attention_layers": len(pruned_layers),
        "full_kv_bytes_at_eval_len": int(total_full_bytes),
        "n_pareto_hull_vertices": len(frontier),
        "pareto_frontier": frontier,
        "budget_allocations": allocations,
    }


def build_layer_rd_candidates_from_measurements(
    attn_layer_indices: Sequence[int],
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    fp_elem_bytes: int,
    layer_local64_kls: Dict[int, Sequence[float]],
    layer_local128_kls: Dict[int, Sequence[float]],
    layer_kivi4_kls: Dict[int, Sequence[float]],
    layer_kivi2_kls: Optional[Dict[int, Sequence[float]]] = None,
) -> List[Dict[str, Any]]:
    """Constructs the exact `(bytes, mean_KL)` table per attention layer for Pareto optimization."""
    full_1l = 2 * 1 * num_kv_heads * seq_len * head_dim * fp_elem_bytes
    b_loc64 = 2 * 1 * num_kv_heads * min(seq_len, 68) * head_dim * fp_elem_bytes
    b_loc128 = 2 * 1 * num_kv_heads * min(seq_len, 132) * head_dim * fp_elem_bytes
    b_kivi4 = compute_kivi_exact_byte_budget(
        1, num_kv_heads, seq_len, head_dim, bits=4, group_size=32, residual_len=32, fp_elem_bytes=fp_elem_bytes
    )["kivi_bytes"]
    b_kivi2 = compute_kivi_exact_byte_budget(
        1, num_kv_heads, seq_len, head_dim, bits=2, group_size=32, residual_len=32, fp_elem_bytes=fp_elem_bytes
    )["kivi_bytes"]

    table: List[Dict[str, Any]] = []
    for li in attn_layer_indices:
        modes: List[Dict[str, Any]] = [{"mode": "full_fp16", "bytes": int(full_1l), "kl_mean": 0.0}]
        if layer_kivi4_kls.get(li):
            modes.append({"mode": "kivi_int4_g32_r32", "bytes": int(b_kivi4), "kl_mean": float(np.mean(layer_kivi4_kls[li]))})
        if layer_local128_kls.get(li):
            modes.append({"mode": "sink4_local128", "bytes": int(b_loc128), "kl_mean": float(np.mean(layer_local128_kls[li]))})
        if layer_local64_kls.get(li):
            modes.append({"mode": "sink4_local64", "bytes": int(b_loc64), "kl_mean": float(np.mean(layer_local64_kls[li]))})
        if layer_kivi2_kls and layer_kivi2_kls.get(li):
            modes.append({"mode": "kivi_int2_g32_r32", "bytes": int(b_kivi2), "kl_mean": float(np.mean(layer_kivi2_kls[li]))})
        table.append({"layer_idx": int(li), "full_bytes": int(full_1l), "modes": modes})
    return table

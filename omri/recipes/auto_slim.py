# SPDX-License-Identifier: Apache-2.0
"""
OMRI Auto-Slim v1.1 (`omri.recipes.auto_slim`) — Adaptive Per-Layer KV & Weight Compression Planner
with `Focused-Contest Token-Difficulty KL`, `Dense-Expert Hessian`, and `Worst-Class Exact-Byte Knapsack`.

Pure `NumPy` core (`torch` optional). Acknowledges the MIT-licensed `LookAtMyQuant` token-difficulty
weighting formulation (`ShinMegamiBoson/lookatmyquant`, `accuracy_quant.py`).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.numerics import log_softmax_fp64

TIER_CONFIGS: Dict[str, Dict[str, Any]] = {
    "lossless_safe": {
        "cum_kl_target_concentrated": 0.80,
        "cum_kl_target_distributed": 0.88,
        "min_pillar_frac_concentrated": 0.22,
        "min_pillar_frac_distributed": 0.45,
        "max_pillar_frac": 0.65,
        "sink_tokens": 4,
        "local_window_tokens": 128,
        "key_group_size": 64,
    },
    "balanced_prod": {
        "cum_kl_target_concentrated": 0.72,
        "cum_kl_target_distributed": 0.85,
        "min_pillar_frac_concentrated": 0.22,
        "min_pillar_frac_distributed": 0.45,
        "max_pillar_frac": 0.56,
        "sink_tokens": 4,
        "local_window_tokens": 128,
        "key_group_size": 32,
    },
    "ultra_slim": {
        "cum_kl_target_concentrated": 0.50,
        "cum_kl_target_distributed": 0.65,
        "min_pillar_frac_concentrated": 0.12,
        "min_pillar_frac_distributed": 0.25,
        "max_pillar_frac": 0.36,
        "sink_tokens": 4,
        "local_window_tokens": 64,
        "key_group_size": 64,
    },
}


# ------------------------------------------------------------------------------
# 1. Focused-Contest Token-Difficulty Weighting & KL (MIT LookAtMyQuant formula)
# ------------------------------------------------------------------------------


def compute_focused_contest_token_weights(
    teacher_logits: np.ndarray,
    is_think: Optional[np.ndarray] = None,
    is_boundary: Optional[np.ndarray] = None,
    is_post: Optional[np.ndarray] = None,
    is_code_or_digit: Optional[np.ndarray] = None,
    uniform: bool = False,
) -> np.ndarray:
    """
    Computes token-difficulty weights `w_t` `[N]` emphasizing tight top1-vs-top2 decision margins,
    high teacher entropy, reasoning `<think>` spans, structural boundaries, and code/digit tokens:

      w_t = (1 + 0.45 / (0.3 + (z_(1) - z_(2))) + 0.12 * H_t)
            * (1 + 0.4 * I_think + 0.85 * I_boundary + 0.14 * I_post + 0.35 * I_code_digit)
    """
    lg = np.asarray(teacher_logits, dtype=np.float64)
    if lg.ndim == 1:
        lg = lg[None, :]
    if lg.ndim != 2 or lg.shape[1] < 2:
        raise ValueError(f"Expected teacher_logits shape [N, V>=2], got {lg.shape}")
    n_tok = lg.shape[0]
    if uniform:
        return np.ones(n_tok, dtype=np.float64)

    part = np.partition(lg, -2, axis=-1)
    top1 = part[:, -1]
    top2 = part[:, -2]
    margin = np.maximum(0.0, top1 - top2)

    lsm = log_softmax_fp64(lg)
    probs = np.exp(lsm)
    entropy = -np.sum(probs * lsm, axis=-1)
    entropy = np.maximum(0.0, entropy)

    def _mask(arr: Optional[np.ndarray]) -> np.ndarray:
        if arr is None:
            return np.zeros(n_tok, dtype=np.float64)
        m = np.asarray(arr, dtype=np.float64).reshape(-1)
        if m.shape[0] != n_tok:
            raise ValueError(f"Mask length {m.shape[0]} != n_tokens {n_tok}")
        return np.clip(m, 0.0, 1.0)

    base = 1.0 + (0.45 / (0.3 + margin)) + (0.12 * entropy)
    mult = (
        1.0
        + 0.40 * _mask(is_think)
        + 0.85 * _mask(is_boundary)
        + 0.14 * _mask(is_post)
        + 0.35 * _mask(is_code_or_digit)
    )
    return base * mult


def compute_focused_contest_kl(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    token_weights: Optional[np.ndarray] = None,
    **mask_kwargs: Any,
) -> Dict[str, Any]:
    """
    Computes exact `FP64` weighted `KL_contest(P_teacher || P_student)` alongside unweighted `KL_mean`.
    """
    tl = np.asarray(teacher_logits, dtype=np.float64)
    sl = np.asarray(student_logits, dtype=np.float64)
    if tl.ndim == 1:
        tl = tl[None, :]
        sl = sl[None, :]
    if tl.shape != sl.shape:
        raise ValueError(f"Logit shape mismatch: {tl.shape} vs {sl.shape}")

    lt = log_softmax_fp64(tl)
    ls = log_softmax_fp64(sl)
    pt = np.exp(lt)
    per_tok_kl = np.maximum(0.0, np.sum(pt * (lt - ls), axis=-1))

    if token_weights is None:
        w = compute_focused_contest_token_weights(tl, **mask_kwargs)
    else:
        w = np.asarray(token_weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != tl.shape[0]:
            raise ValueError(f"Weight length {w.shape[0]} != n_tokens {tl.shape[0]}")
        w = np.maximum(0.0, w)

    w_sum = float(np.sum(w))
    kl_contest = float(np.sum(w * per_tok_kl) / w_sum) if w_sum > 1e-12 else float(np.mean(per_tok_kl))
    kl_unif = float(np.mean(per_tok_kl))
    return {
        "n_tokens": int(tl.shape[0]),
        "focused_contest_kl_nats": round(kl_contest, 8),
        "uniform_mean_kl_nats": round(kl_unif, 8),
        "weight_mean": round(float(np.mean(w)), 5),
        "weight_max": round(float(np.max(w)), 5),
    }


def compute_dense_expert_hessian_scores(
    expert_inputs: np.ndarray,
    token_weights: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """
    Computes dense-expert diagonal Hessian proxy `h_j = sum_t w_t * x_{t,j}^2 / sum_t w_t` over ALL
    calibration tokens (so rare specialist experts are scored accurately without routing starvation).
    """
    x = np.asarray(expert_inputs, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected expert_inputs [N_tokens, D_in], got {x.shape}")
    n_tok = x.shape[0]
    w = np.ones(n_tok, dtype=np.float64) if token_weights is None else np.maximum(0.0, np.asarray(token_weights, dtype=np.float64).reshape(-1))
    if w.shape[0] != n_tok:
        raise ValueError(f"Weight length {w.shape[0]} != N_tokens {n_tok}")
    denom = max(float(np.sum(w)), eps)
    diag_h = np.sum((w[:, None]) * (x * x), axis=0) / denom
    return {
        "n_tokens_evaluated": int(n_tok),
        "dim_in": int(x.shape[1]),
        "hessian_diag_mean": round(float(np.mean(diag_h)), 8),
        "hessian_diag_max": round(float(np.max(diag_h)), 8),
        "hessian_trace": round(float(np.sum(diag_h)), 8),
        "hessian_diag": [float(v) for v in diag_h],
    }


def exact_packed_int_layer_bytes(
    n_elements: int,
    bits: int,
    group_size: int = 32,
    header_bytes: int = 64,
    scale_zp_bytes_per_group: int = 4,
) -> int:
    """Exact packed byte size including payload, FP16 (scale, zp) metadata, and tensor header."""
    if n_elements <= 0:
        return 0
    if bits >= 16:
        return int(n_elements * 2 + header_bytes)
    payload_bytes = (n_elements * bits + 7) // 8
    n_groups = (n_elements + group_size - 1) // group_size
    return int(payload_bytes + n_groups * scale_zp_bytes_per_group + header_bytes)


def solve_worst_class_exact_byte_knapsack(
    layer_options: Sequence[Mapping[str, Any]],
    byte_budget: int,
    max_class_ratio: float = 1.25,
) -> Dict[str, Any]:
    """
    Greedy Lagrangian exact-byte knapsack assigning one precision option per layer under a hard
    `byte_budget`, minimizing the **worst domain distortion ratio** (e.g. `prose`, `code`, `math`,
    `tools`, `multilingual`) first and mean distortion second.

    Each entry of `layer_options` has:
      - `layer_idx`: int
      - `options`: list of dicts `{id, bytes, class_kl: {domain: float}}`
    """
    if not layer_options:
        return {"selected": [], "total_bytes": 0, "byte_budget": int(byte_budget), "within_budget": True, "worst_class_kl": 0.0}

    domains = sorted({d for item in layer_options for opt in item["options"] for d in (opt.get("class_kl") or {})})
    if not domains:
        domains = ["default"]

    # Start at lowest-byte option for every layer (feasible anchor)
    chosen_idx: List[int] = []
    for item in layer_options:
        opts = item["options"]
        best_i = min(range(len(opts)), key=lambda i: (int(opts[i]["bytes"]), float(sum((opts[i].get("class_kl") or {"default": 0.0}).values()))))
        chosen_idx.append(best_i)

    def _agg_bytes(idxs: Sequence[int]) -> int:
        return sum(int(layer_options[li]["options"][oi]["bytes"]) for li, oi in enumerate(idxs))

    def _agg_class_kl(idxs: Sequence[int]) -> Dict[str, float]:
        tot = {d: 0.0 for d in domains}
        for li, oi in enumerate(idxs):
            ck = layer_options[li]["options"][oi].get("class_kl") or {}
            for d in domains:
                tot[d] += max(0.0, float(ck.get(d, 0.0)))
        return tot

    cur_bytes = _agg_bytes(chosen_idx)
    cur_kl = _agg_class_kl(chosen_idx)
    # Reference best-possible KL per domain (minimum across each layer's options)
    best_possible = {d: 0.0 for d in domains}
    for item in layer_options:
        for d in domains:
            best_possible[d] += min(max(0.0, float((o.get("class_kl") or {}).get(d, 0.0))) for o in item["options"])

    # Iteratively apply highest worst-class distortion reduction per extra byte
    while cur_bytes < byte_budget:
        cur_worst_val = max(cur_kl.values())
        cur_mean_val = sum(cur_kl.values()) / max(len(domains), 1)
        best_move: Optional[Tuple[float, int, int, int]] = None  # (score, li, oi, dbytes)
        for li, item in enumerate(layer_options):
            cur_oi = chosen_idx[li]
            cur_opt = item["options"][cur_oi]
            cur_b = int(cur_opt["bytes"])
            cur_ck = cur_opt.get("class_kl") or {}
            for oi, opt in enumerate(item["options"]):
                if oi == cur_oi:
                    continue
                db = int(opt["bytes"]) - cur_b
                if db <= 0 or (cur_bytes + db) > byte_budget:
                    continue
                new_ck = opt.get("class_kl") or {}
                cand_kl = {d: max(0.0, cur_kl[d] - max(0.0, float(cur_ck.get(d, 0.0))) + max(0.0, float(new_ck.get(d, 0.0)))) for d in domains}
                new_worst = max(cand_kl.values())
                new_mean = sum(cand_kl.values()) / max(len(domains), 1)
                gain = (cur_worst_val - new_worst) * 0.7 + (cur_mean_val - new_mean) * 0.3
                if gain <= 1e-12:
                    continue
                score = gain / float(db)
                if best_move is None or score > best_move[0]:
                    best_move = (score, li, oi, db)
        if best_move is None:
            break
        _, b_li, b_oi, b_db = best_move
        old_ck = layer_options[b_li]["options"][chosen_idx[b_li]].get("class_kl") or {}
        new_ck = layer_options[b_li]["options"][b_oi].get("class_kl") or {}
        chosen_idx[b_li] = b_oi
        cur_bytes += b_db
        for d in domains:
            cur_kl[d] = max(0.0, cur_kl[d] - max(0.0, float(old_ck.get(d, 0.0))) + max(0.0, float(new_ck.get(d, 0.0))))

    class_ratios = {
        d: round((cur_kl[d] + 1e-9) / (best_possible[d] + 1e-9), 4) if best_possible[d] > 1e-9 else 1.0
        for d in domains
    }
    worst_ratio = max(class_ratios.values()) if class_ratios else 1.0
    selected = [
        {
            "layer_idx": int(layer_options[li]["layer_idx"]),
            "option_id": layer_options[li]["options"][oi]["id"],
            "bytes": int(layer_options[li]["options"][oi]["bytes"]),
        }
        for li, oi in enumerate(chosen_idx)
    ]
    return {
        "selected": selected,
        "total_bytes": int(cur_bytes),
        "byte_budget": int(byte_budget),
        "within_budget": bool(cur_bytes <= byte_budget),
        "domain_kl_totals": {d: round(v, 6) for d, v in cur_kl.items()},
        "domain_vs_best_ratios": class_ratios,
        "worst_class_ratio": round(float(worst_ratio), 4),
        "max_class_ratio_target": float(max_class_ratio),
        "worst_class_guard_passed": bool(worst_ratio <= max_class_ratio + 1e-9),
    }


# ------------------------------------------------------------------------------
# 2. Adaptive Stratified Auto-Slim Plan & Deployment Config Exporters
# ------------------------------------------------------------------------------


def _select_stratified_pillars(
    kv_layer_kls: List[Tuple[int, float]],
    n_total_layers: int,
    cum_target: float,
    min_count: int,
    max_count: int,
    enforce_three_zones: bool = True,
) -> List[int]:
    if not kv_layer_kls:
        return []
    n_kv = len(kv_layer_kls)
    min_c = max(1, min(min_count, n_kv))
    max_c = max(min_c, min(max_count, n_kv))
    ranked = sorted(kv_layer_kls, key=lambda x: x[1], reverse=True)
    tot_kl = sum(max(0.0, v) for _, v in ranked)

    chosen: List[int] = []
    cum = 0.0
    for l_idx, val in ranked:
        if len(chosen) >= max_c:
            break
        chosen.append(l_idx)
        if tot_kl > 1e-12:
            cum += max(0.0, val) / tot_kl
        if len(chosen) >= min_c and cum >= cum_target:
            break
    while len(chosen) < min_c and len(chosen) < len(ranked):
        nxt = ranked[len(chosen)][0]
        if nxt not in chosen:
            chosen.append(nxt)

    if enforce_three_zones and n_kv >= 6:
        t1 = max(1, n_total_layers // 3)
        t2 = max(t1 + 1, (2 * n_total_layers) // 3)
        zones = [
            [l for l, _ in ranked if l < t1],
            [l for l, _ in ranked if t1 <= l < t2],
            [l for l, _ in ranked if l >= t2],
        ]
        for z_list in zones:
            if z_list and not any(l in chosen for l in z_list):
                best_z = z_list[0]
                if len(chosen) < max_c:
                    chosen.append(best_z)
                elif len(chosen) > 3:
                    for cand_rem in reversed(chosen):
                        other = [x for x in chosen if x != cand_rem]
                        z_rem = 0 if cand_rem < t1 else (1 if cand_rem < t2 else 2)
                        if sum(1 for x in other if x in zones[z_rem]) >= 1:
                            chosen.remove(cand_rem)
                            chosen.append(best_z)
                            break
    return sorted(set(chosen))


def export_deployment_configs(
    model_id: str,
    pillar_layers: Sequence[int],
    window_layers: Sequence[int],
    n_sink: int,
    w_local: int,
    hi_weight_layers: Sequence[int],
    lo_weight_layers: Sequence[int],
    n_kv_layers: int,
) -> Dict[str, Any]:
    """Emits vendor-neutral `llama.cpp`, `vLLM`, and generic JSON mixed-precision deployment specs."""
    tensor_flags: List[str] = []
    for li in sorted(hi_weight_layers):
        tensor_flags.append(f"--tensor-type blk\\.{li}\\..*=q6_K")
    for li in sorted(lo_weight_layers):
        tensor_flags.append(f"--tensor-type blk\\.{li}\\..*=q3_K")
    kv_cli = "--cache-type-k q4_0 --cache-type-v q4_0" if n_kv_layers > 0 else "# Zero-KV recurrent model"
    return {
        "llama_cpp": {
            "quantize_flags": " ".join(tensor_flags) if tensor_flags else "default Q4_K_M",
            "server_kv_flags": kv_cli,
        },
        "vllm_profile": {
            "model": model_id,
            "kv_cache_dtype": "fp8_e4m3" if n_kv_layers > 0 else "none",
            "full_horizon_pillar_layers": list(pillar_layers),
            "windowed_layers": list(window_layers),
            "sink_tokens": int(n_sink),
            "local_window_tokens": int(w_local),
        },
    }


def compile_omri_slim_plan(
    unified_rep: Mapping[str, Any],
    tier: str = "balanced_prod",
    target_context_len: int = 131072,
    target_batch_size: int = 16,
    max_class_ratio: float = 1.25,
) -> Dict[str, Any]:
    """Compiles a complete `OMRI Auto-Slim v1.1` KV + Weight compression plan from a Unified JSON report."""
    if tier not in TIER_CONFIGS:
        raise ValueError(f"Unknown tier `{tier}`; expected one of {list(TIER_CONFIGS)}")
    tcfg = TIER_CONFIGS[tier]

    pp = unified_rep.get("unified_physical_passport") or {}
    bp = unified_rep.get("unified_slim_and_transplant_blueprint") or {}
    layer_rep = unified_rep.get("standalone_omri_layer_report") or {}
    jts = unified_rep.get("per_layer_joint_tomography") or []

    model_id = str(unified_rep.get("model_id") or pp.get("model_id") or "unknown")
    total_params = int(pp.get("total_parameters") or layer_rep.get("total_parameters") or 0)
    n_layers = int(pp.get("n_total_layers") or layer_rep.get("n_layers") or max(1, len(jts)))
    n_kv_layers = int(pp.get("n_attention_kv_layers") or sum(1 for r in jts if r.get("has_kv_cache")))
    n_rec_layers = int(pp.get("n_recurrent_state_layers") or max(0, n_layers - n_kv_layers))
    d_model = int(layer_rep.get("hidden_size") or 2048)

    kv_kib_per_tok = float(pp.get("kv_growth_kib_per_token") or 0.0)
    state_2k_mib = float(pp.get("operational_state_mib_at_2048_b1") or 0.0)
    rec_const_mib_b1 = max(0.0, state_2k_mib - (kv_kib_per_tok * 2048.0) / 1024.0)

    pk_full = pp.get("passkey_8key_full_kv_acc_pct")
    pk_pil15 = pp.get("passkey_8key_omri_pillar_hybrid_acc_pct")
    nope_svd_ok = bool(((bp.get("kv_cache_schedule") or {}).get("low_rank_svd_time_compression_eligible")))

    kv_rows = [r for r in jts if r.get("has_kv_cache")]
    kv_kls: List[Tuple[int, float]] = [
        (int(r["layer_idx"]), float(((r.get("kv_cache_operational_physics") or {}).get("long_kv_eviction_kl_mean")) or 0.0))
        for r in kv_rows
    ]

    is_sparse_hybrid = (0 < n_kv_layers <= 6) and (n_rec_layers >= n_kv_layers)
    if n_kv_layers == 0:
        retrieval_topology = "ZERO_KV_RECURRENT_O1"
        pillar_layers: List[int] = []
        window_layers: List[int] = []
    elif is_sparse_hybrid:
        retrieval_topology = "SPARSE_HYBRID_KV_ANCHORS"
        ranked_hyb = [l for l, _ in sorted(kv_kls, key=lambda x: x[1], reverse=True)]
        if tier == "lossless_safe":
            keep_n = n_kv_layers
        elif tier == "balanced_prod":
            keep_n = max(2, n_kv_layers - 1) if (isinstance(pk_pil15, (int, float)) and pk_pil15 < 85.0) else max(1, n_kv_layers // 2)
        else:
            keep_n = max(1, n_kv_layers // 2)
        pillar_layers = sorted(ranked_hyb[:keep_n])
        window_layers = sorted(l for l, _ in kv_kls if l not in pillar_layers)
    else:
        sorted_vals = sorted((max(0.0, v) for _, v in kv_kls), reverse=True)
        tot_v = sum(sorted_vals) or 1e-9
        top20_cnt = max(1, int(math.ceil(0.20 * len(sorted_vals))))
        top20_share = sum(sorted_vals[:top20_cnt]) / tot_v
        pil15_drop_large = isinstance(pk_full, (int, float)) and isinstance(pk_pil15, (int, float)) and (float(pk_full) - float(pk_pil15)) > 10.0
        is_distributed = pil15_drop_large or (top20_share < 0.55)
        retrieval_topology = "DISTRIBUTED_COALITION_KV" if is_distributed else "CONCENTRATED_PILLAR_KV"
        cum_target = float(tcfg["cum_kl_target_distributed"] if is_distributed else tcfg["cum_kl_target_concentrated"])
        min_frac = float(tcfg["min_pillar_frac_distributed"] if is_distributed else tcfg["min_pillar_frac_concentrated"])
        min_cnt = max(2, int(math.ceil(min_frac * n_kv_layers)))
        max_cnt = max(min_cnt, int(math.ceil(float(tcfg["max_pillar_frac"]) * n_kv_layers)))
        pillar_layers = _select_stratified_pillars(kv_kls, n_layers, cum_target, min_cnt, max_cnt, True)
        window_layers = sorted(l for l, _ in kv_kls if l not in pillar_layers)

    n_sink = int(tcfg["sink_tokens"])
    w_local = int(tcfg["local_window_tokens"])
    k_group = int(tcfg["key_group_size"])
    kept_window_tokens = n_sink + w_local

    raw_kls = [float(((r.get("weights_and_causal_anatomy") or {}).get("causal_resample_kl_mean")) or 0.0) for r in jts] or [0.0] * n_layers
    max_rkl = max(max(raw_kls), 1e-6)
    sens_scores: List[Tuple[int, float]] = []
    for idx in range(n_layers):
        jt = jts[idx] if idx < len(jts) else {"layer_idx": idx, "has_kv_cache": False}
        wa = jt.get("weights_and_causal_anatomy") or {}
        rkl = float(wa.get("causal_resample_kl_mean") or 0.0) / max_rkl
        hydra = float(wa.get("hydra_self_repair_ratio") if wa.get("hydra_self_repair_ratio") is not None else 0.85)
        seq_er = float(wa.get("seq_entropic_rank") or 0.0)
        ffn_er = float(wa.get("ffn_entropic_rank") or 0.0)
        er_norm = min(1.0, ((0.5 * seq_er + 0.5 * ffn_er) / max(float(d_model), 64.0)) / 0.65)
        sens_scores.append((idx, 0.55 * rkl + 0.25 * max(0.0, 1.0 - hydra) + 0.20 * er_norm))

    ranked_sens = [i for i, _ in sorted(sens_scores, key=lambda x: x[1], reverse=True)]
    n_hi_w = max(2, int(math.ceil(0.20 * n_layers)))
    n_lo_w = max(1, int(math.floor(0.20 * n_layers))) if tier != "lossless_safe" else 0
    hi_weight_set = set(ranked_sens[:n_hi_w]) | {0, n_layers - 1} | set(pillar_layers[: max(2, len(pillar_layers) // 2)])
    lo_weight_set = {i for i in ranked_sens[-n_lo_w:] if i not in hi_weight_set} if n_lo_w > 0 else set()

    per_layer_plan: List[Dict[str, Any]] = []
    bpw_list: List[float] = []
    for idx in range(n_layers):
        jt = jts[idx] if idx < len(jts) else {"layer_idx": idx, "has_kv_cache": False}
        wa = jt.get("weights_and_causal_anatomy") or {}
        kv_phys = jt.get("kv_cache_operational_physics") or {}
        has_kv = bool(jt.get("has_kv_cache"))
        if not has_kv:
            kv_mode, k_q, v_q, max_tok = "RECURRENT_CONSTANT_STATE_O1", "NONE", "NONE", 0
        elif idx in pillar_layers:
            kv_mode, k_q, v_q, max_tok = "FULL_HORIZON_PILLAR", f"INT4_PER_CHANNEL_G{k_group}", "INT4_PER_TOKEN", target_context_len
        else:
            kv_mode, k_q, v_q, max_tok = f"SINK{n_sink}_PLUS_LOCAL{w_local}", f"INT4_PER_CHANNEL_G{k_group}", "INT4_PER_TOKEN", min(target_context_len, kept_window_tokens)
        if idx in hi_weight_set:
            w_tier, w_bpw = "W8A16_Q6_K", 6.5
        elif idx in lo_weight_set:
            w_tier, w_bpw = "W3A16_Q3_K_M", 3.5
        else:
            w_tier, w_bpw = "W4A16_Q4_K_M", 4.5
        bpw_list.append(w_bpw)
        ffn_inact = wa.get("ffn_contrib_lt_1e3_pct")
        per_layer_plan.append(
            {
                "layer_idx": idx,
                "layer_1based": idx + 1,
                "has_kv_cache": has_kv,
                "kv_horizon_policy": kv_mode,
                "key_quantization": k_q,
                "value_quantization": v_q,
                "nope_svd_rank16_eligible": bool(has_kv and nope_svd_ok),
                "max_kv_tokens_retained": max_tok,
                "long_kv_eviction_kl_nats": kv_phys.get("long_kv_eviction_kl_mean"),
                "key_channel_outlier_ratio": kv_phys.get("key_channel_outlier_ratio"),
                "weight_quant_tier": w_tier,
                "weight_effective_bpw": w_bpw,
                "moe_or_relu2_sparse_candidate": bool(isinstance(ffn_inact, (int, float)) and ffn_inact >= 88.0),
            }
        )

    int4_byte_ratio = (5.0 / 16.0) if k_group <= 32 else (4.5 / 16.0)
    fp16_kv_gib = (kv_kib_per_tok * float(target_context_len) * float(target_batch_size)) / (1024.0 ** 2)
    rec_state_gib = (rec_const_mib_b1 * float(target_batch_size)) / 1024.0
    if n_kv_layers > 0 and fp16_kv_gib > 0:
        p_frac = float(len(pillar_layers)) / float(n_kv_layers)
        w_frac = float(len(window_layers)) / float(n_kv_layers)
        win_len_ratio = min(1.0, float(kept_window_tokens) / max(1.0, float(target_context_len)))
        slim_kv_gib = fp16_kv_gib * (p_frac + w_frac * win_len_ratio) * int4_byte_ratio
        kv_savings_pct = round(100.0 * (1.0 - (slim_kv_gib / fp16_kv_gib)), 2)
    else:
        slim_kv_gib = 0.0
        kv_savings_pct = 0.0

    avg_bpw = float(np.mean(bpw_list)) if bpw_list else 4.5
    fp16_weights_gib = (float(total_params) * 2.0) / (1024.0 ** 3)
    slim_weights_gib = (float(total_params) * (avg_bpw / 8.0)) / (1024.0 ** 3)
    tot_ev_kl = sum(max(0.0, v) for _, v in kv_kls)
    cov_ev_kl = sum(max(0.0, v) for l, v in kv_kls if l in pillar_layers)
    kl_cov_pct = round(100.0 * (cov_ev_kl / tot_ev_kl), 2) if tot_ev_kl > 1e-12 else 100.0

    return {
        "suite_module": "omri_auto_slim",
        "instrument_version": __version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": model_id,
        "tier": tier,
        "max_class_ratio_policy": float(max_class_ratio),
        "retrieval_topology": retrieval_topology,
        "n_total_layers": n_layers,
        "n_attention_kv_layers": n_kv_layers,
        "n_recurrent_state_layers": n_rec_layers,
        "kv_compression_policy": {
            "full_horizon_pillar_layers": pillar_layers,
            "n_full_horizon_pillars": len(pillar_layers),
            "windowed_kv_layers": window_layers,
            "n_windowed_kv_layers": len(window_layers),
            "sink_tokens": n_sink,
            "local_window_tokens": w_local,
            "key_quant_format": f"UINT8_PACKED_INT4_PER_CHANNEL_G{k_group}" if n_kv_layers > 0 else "NONE_ZERO_KV",
            "value_quant_format": "UINT8_PACKED_INT4_PER_TOKEN" if n_kv_layers > 0 else "NONE_ZERO_KV",
            "nope_time_svd_eligible": nope_svd_ok,
            "cumulative_eviction_kl_coverage_pct": kl_cov_pct,
        },
        "weight_compression_policy": {
            "average_effective_bpw": round(avg_bpw, 3),
            "high_precision_q6_layers": sorted(hi_weight_set),
            "low_precision_q3_layers": sorted(lo_weight_set),
            "fp16_weights_gib": round(fp16_weights_gib, 3),
            "slim_nonuniform_weights_gib": round(slim_weights_gib, 3),
            "weight_vram_savings_pct": round(100.0 * (1.0 - avg_bpw / 16.0), 2),
        },
        "projected_server_footprint": {
            "target_context_len": target_context_len,
            "target_batch_size": target_batch_size,
            "baseline_fp16_kv_gib": round(fp16_kv_gib, 3),
            "slim_packed_kv_gib": round(slim_kv_gib, 3),
            "kv_vram_savings_pct": kv_savings_pct,
            "recurrent_constant_state_gib": round(rec_state_gib, 3),
            "baseline_total_vram_gib": round(fp16_weights_gib + fp16_kv_gib + rec_state_gib, 3),
            "slim_kv_with_fp16_weights_vram_gib": round(fp16_weights_gib + slim_kv_gib + rec_state_gib, 3),
            "slim_kv_plus_slim_weights_vram_gib": round(slim_weights_gib + slim_kv_gib + rec_state_gib, 3),
        },
        "per_layer_schedule": per_layer_plan,
        "deployment_exports": export_deployment_configs(
            model_id, pillar_layers, window_layers, n_sink, w_local, sorted(hi_weight_set), sorted(lo_weight_set), n_kv_layers
        ),
    }

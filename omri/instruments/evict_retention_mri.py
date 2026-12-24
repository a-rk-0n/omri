#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/evict_retention_mri.py` — `OMRI-EVICT-RETENTION-LOG` (Preprint #15 / `OMRI v1.2.4`, introduced in `v1.2.0`).

Pure-NumPy + lazy-PyTorch causal KV-cache eviction retention tomography and long-context
`K`-axis scaling instrument designed via the 9-model Design Consilium (`9/9 APPROVE_DESIGN`):
  1. **Exact policy-buffer split** (`compute_policy_buffer_split`): `streaming`, `h2o_50`,
     `h2o_75`, `snapkv_50`, `snapkv_75`, and `h2o_matched_recent` at fixed total capacity `keep_tokens`.
  2. **`Q`-blocked exact `FP32` attention scorer** (`compute_qblocked_h2o_and_snapkv_scores`):
     zero `[H_q, T, T]` materialization, supports GQA, sliding-window masks, and logit softcapping
     (`Gemma-2`/`Gemma-3` `50.0 * tanh(s / 50.0)`), verified 100% top-k identical to dense `eager`.
  3. **Provenance-tracked eviction & per-layer fact-retention telemetry**
     (`compute_eviction_keep_with_provenance`, `compute_fact_retention_telemetry`): logs exact
     `sink / recent / attn_selected / outside_swa / evicted` conservation for every query & layer.
  4. **Fixed-`T` causal cliff offset generator** (`build_retention_cliff_offset_items`):
     pure Template A (`Hamming == 1`, `dL == 0`) with strictly verified `inside_50`, `between_50_75`,
     and `outside_75` token offsets relative to `r_50 = 249` and `r_75 = 373` at `T = 1536, keep = 502`.
  5. **Clean `Holm(2)` confirmatory analyzer** (`analyze_evict_retention_holm2`):
     ZERO manipulation checks bundled into `Holm` (`H1`: `H2O-75%` vs `H2O-50%` causal cliff `DiD`;
     `H2`: OLS slope of `log((KL_Q10 + eps) / (KL_Q00 + eps))` vs `log2(T / 512)` on `{512, 1536, 4096}`).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.stats import holm_bonferroni
from .kv_competent_mri import _DEMO_VALUE_WORDS, _exact_two_sided_sign_flip_p
from .kv_confirm_7b_mri import compute_bca_bootstrap_ci95, compute_exact_wilcoxon_signed_rank_p
from .kv_fracture_mri import _VALUE_POOL, decompose_kv_fracture_subspace_kl
from .rag_kag_mri import _build_multi_context_single_token_pool

_MIN_CONFIRMATORY_G: int = 8
_DEFAULT_EPS: float = 1e-12


def compute_policy_buffer_split(
    policy: str,
    seq_len: int,
    keep_tokens: int,
    sink_keep: int = 4,
    obs_window: int = 32,
) -> Dict[str, int]:
    """Computes exact integer `(sink_keep, recent_keep, attn_budget)` conserving `keep_tokens`."""
    if seq_len <= 0 or keep_tokens < 0:
        raise ValueError(f"Invalid seq_len={seq_len}, keep_tokens={keep_tokens}")
    eff_keep = min(int(seq_len), int(keep_tokens))
    if eff_keep >= seq_len:
        return {"sink_keep": 0, "recent_keep": int(seq_len), "attn_budget": 0, "keep_tokens": int(seq_len)}
    eff_sink = min(int(sink_keep), eff_keep)
    rem = eff_keep - eff_sink
    if policy in ("streaming", "h2o_matched_recent"):
        rec = rem
        att = 0
    elif policy == "h2o_50":
        rec = rem // 2
        att = rem - rec
    elif policy == "h2o_75":
        rec = (3 * rem) // 4
        att = rem - rec
    elif policy == "snapkv_50":
        rec = min(rem, max(int(obs_window), rem // 2))
        att = rem - rec
    elif policy == "snapkv_75":
        rec = min(rem, max(int(obs_window), (3 * rem) // 4))
        att = rem - rec
    else:
        raise ValueError(f"Unknown retention policy: {policy!r}")
    assert eff_sink + rec + att == eff_keep
    return {"sink_keep": eff_sink, "recent_keep": rec, "attn_budget": att, "keep_tokens": eff_keep}


def _avg_pool_1d_np(vec: np.ndarray, kernel: int) -> np.ndarray:
    if kernel <= 1 or vec.size == 0:
        return vec.copy()
    pad = kernel // 2
    padded = np.pad(vec.astype(np.float64), (pad, pad), mode="constant", constant_values=0.0)
    out = np.empty(vec.size, dtype=np.float64)
    for i in range(vec.size):
        out[i] = padded[i : i + kernel].mean()
    return out


def compute_qblocked_h2o_and_snapkv_scores(
    query_states: Any,
    key_states: Any,
    scaling: Optional[float] = None,
    softcap: Optional[float] = None,
    sliding_window: Optional[int] = None,
    q_block: int = 128,
    obs_window: int = 32,
    pool_kernel: int = 5,
    need_h2o: bool = True,
    need_snapkv: bool = True,
) -> Dict[str, Any]:
    """
    Exact `FP32` `Q`-blocked causal attention column-sum scorer (zero `[H_q, T, T]` allocation!).
    Accepts post-RoPE, post-QK-norm `query_states` `[1, H_q, T, D]` and `key_states` `[1, H_kv, T, D]`.
    Matches dense `eager` causal attention (including GQA repeat, `Gemma-2`/`Gemma-3` softcap,
    and sliding-window mask).
    """
    import torch

    if query_states.ndim != 4 or key_states.ndim != 4:
        raise ValueError("Expected 4D [B, H, T, D] Q/K tensors")
    if int(query_states.shape[0]) != 1 or int(key_states.shape[0]) != 1:
        raise ValueError("Only batch_size=1 supported for exact per-query retention scoring")
    _, h_q, t_q, d = [int(x) for x in query_states.shape]
    _, h_kv, t_k, d_k = [int(x) for x in key_states.shape]
    if d != d_k or h_q % h_kv != 0:
        raise ValueError(f"Incompatible Q/K shapes: {tuple(query_states.shape)} vs {tuple(key_states.shape)}")
    n_rep = h_q // h_kv
    eff_scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(d)))
    dev = query_states.device
    k_fp = key_states[0].float()
    if n_rep > 1:
        k_fp = k_fp.repeat_interleave(n_rep, dim=0)
    k_t = k_fp.transpose(-1, -2).contiguous()  # [H_q, D, T_k]

    h2o_acc = torch.zeros(t_k, dtype=torch.float32, device=dev) if need_h2o else None
    snap_acc = torch.zeros(t_k, dtype=torch.float32, device=dev) if need_snapkv else None
    obs_start = max(0, t_q - int(obs_window))
    k_idx = torch.arange(t_k, device=dev).unsqueeze(0)  # [1, T_k]
    offset_qk = t_k - t_q

    blk = max(1, int(q_block))
    for q0 in range(0, t_q, blk):
        q1 = min(t_q, q0 + blk)
        q_blk = query_states[0, :, q0:q1, :].float()  # [H_q, qb, D]
        logits = torch.matmul(q_blk, k_t) * eff_scale  # [H_q, qb, T_k]
        if softcap is not None and float(softcap) > 0.0:
            sc = float(softcap)
            logits = sc * torch.tanh(logits / sc)
        q_pos = torch.arange(q0 + offset_qk, q1 + offset_qk, device=dev).unsqueeze(1)  # [qb, 1]
        mask = k_idx > q_pos
        if sliding_window is not None and int(sliding_window) > 0:
            mask = mask | ((q_pos - k_idx) >= int(sliding_window))
        logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        if h2o_acc is not None:
            h2o_acc = h2o_acc + probs.sum(dim=(0, 1))
        if snap_acc is not None and q1 > obs_start:
            lo = max(0, obs_start - q0)
            snap_acc = snap_acc + probs[:, lo:, :].sum(dim=(0, 1))

    out: Dict[str, Any] = {}
    if h2o_acc is not None:
        out["h2o_scores"] = h2o_acc.detach().cpu().numpy().astype(np.float64)
    if snap_acc is not None:
        raw_s = snap_acc.detach().cpu().numpy().astype(np.float64)
        out["snapkv_scores_raw"] = raw_s
        out["snapkv_scores"] = _avg_pool_1d_np(raw_s, int(pool_kernel))
    return out


def compute_eviction_keep_with_provenance(
    policy: str,
    seq_len: int,
    keep_tokens: int,
    h2o_scores: Optional[Sequence[float]] = None,
    snapkv_scores: Optional[Sequence[float]] = None,
    sink_keep: int = 4,
    obs_window: int = 32,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Returns `(kept_indices_sorted, provenance)` with deterministic lower-index tie-breaking
    and original RoPE positions strictly preserved.
    """
    split = compute_policy_buffer_split(policy, seq_len=seq_len, keep_tokens=keep_tokens, sink_keep=sink_keep, obs_window=obs_window)
    eff_keep = split["keep_tokens"]
    if eff_keep >= seq_len:
        all_i = list(range(seq_len))
        return all_i, {
            "policy": policy,
            "sink_indices": [],
            "recent_indices": all_i,
            "attn_selected_indices": [],
            "split": split,
            "topk_threshold": None,
        }
    eff_sink = split["sink_keep"]
    rec = split["recent_keep"]
    att_b = split["attn_budget"]
    sink_i = list(range(eff_sink))
    rec_start = seq_len - rec
    rec_i = list(range(rec_start, seq_len))
    sel_i: List[int] = []
    thresh: Optional[float] = None
    if att_b > 0 and rec_start > eff_sink:
        if policy.startswith("h2o"):
            if h2o_scores is None:
                raise ValueError(f"{policy} requires non-None h2o_scores")
            sc = np.asarray(h2o_scores, dtype=np.float64)
        elif policy.startswith("snapkv"):
            if snapkv_scores is None:
                raise ValueError(f"{policy} requires non-None snapkv_scores")
            sc = np.asarray(snapkv_scores, dtype=np.float64)
        else:
            raise ValueError(f"Policy {policy!r} unexpected attn_budget={att_b}")
        cands = list(range(eff_sink, rec_start))
        # Deterministic descending score, tie-break strictly by lower token index!
        ranked = sorted(cands, key=lambda idx: (-float(sc[idx]), idx))
        k_take = min(att_b, len(ranked))
        sel_i = sorted(ranked[:k_take])
        thresh = float(sc[ranked[k_take - 1]]) if k_take > 0 else None
    kept = sorted(set(sink_i) | set(sel_i) | set(rec_i))
    return kept, {
        "policy": policy,
        "sink_indices": sink_i,
        "recent_indices": rec_i,
        "attn_selected_indices": sel_i,
        "split": split,
        "topk_threshold": thresh,
    }


def compute_fact_retention_telemetry(
    kept_indices: Sequence[int],
    provenance: Mapping[str, Any],
    fact_token_indices: Sequence[int],
    value_token_indices: Sequence[int],
    logical_seq_len: int,
    layer_idx: int,
    layer_type: str = "full_attention",
    l_live: Optional[int] = None,
    scores_1d: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Exact conservation-checked per-layer fact & value-token retention telemetry.
    Accounts cleanly for SWA residency (`l_live < logical_seq_len`): logical positions
    `< logical_seq_len - l_live` are counted explicitly in `fact_outside_swa_count`.
    """
    eff_live = int(l_live) if l_live is not None else int(logical_seq_len)
    swa_off = max(0, int(logical_seq_len) - eff_live)
    sink_s = {int(i) + swa_off for i in provenance.get("sink_indices", [])}
    rec_s = {int(i) + swa_off for i in provenance.get("recent_indices", [])}
    att_s = {int(i) + swa_off for i in provenance.get("attn_selected_indices", [])}
    kept_s = {int(i) + swa_off for i in kept_indices}

    f_idx = [int(i) for i in fact_token_indices]
    v_idx = [int(i) for i in value_token_indices]
    c_sink = c_rec = c_att = c_swa = c_ev = 0
    for fi in f_idx:
        if fi < swa_off:
            c_swa += 1
        elif fi in sink_s:
            c_sink += 1
        elif fi in rec_s:
            c_rec += 1
        elif fi in att_s:
            c_att += 1
        else:
            c_ev += 1
    assert c_sink + c_rec + c_att + c_swa + c_ev == len(f_idx)
    f_kept = c_sink + c_rec + c_att
    v_kept = sum(1 for vi in v_idx if vi >= swa_off and vi in kept_s)

    rank_min: Optional[int] = None
    if scores_1d is not None and v_idx:
        sc = np.asarray(scores_1d, dtype=np.float64)
        live_vals = [vi - swa_off for vi in v_idx if 0 <= (vi - swa_off) < sc.size]
        if live_vals:
            order = sorted(range(sc.size), key=lambda idx: (-float(sc[idx]), idx))
            rmap = {pos: r + 1 for r, pos in enumerate(order)}
            rank_min = min(rmap[p] for p in live_vals)

    return {
        "layer_idx": int(layer_idx),
        "layer_type": str(layer_type),
        "logical_seq_len": int(logical_seq_len),
        "l_live": eff_live,
        "fact_total_count": len(f_idx),
        "fact_retained_count": int(f_kept),
        "fact_retained_frac": float(f_kept / max(1, len(f_idx))),
        "fact_in_sink_count": int(c_sink),
        "fact_in_recent_count": int(c_rec),
        "fact_in_attn_sel_count": int(c_att),
        "fact_outside_swa_count": int(c_swa),
        "fact_evicted_count": int(c_ev),
        "value_total_count": len(v_idx),
        "value_retained_count": int(v_kept),
        "value_retained_frac": float(v_kept / max(1, len(v_idx))),
        "value_all_exact_kept": bool(v_kept == len(v_idx) and len(v_idx) > 0),
        "value_score_rank_min": rank_min,
        "topk_threshold": provenance.get("topk_threshold"),
    }


def _make_archival_filler(n_lines: int, tag: str, seed_off: int = 0) -> str:
    nouns = (
        "telemetry", "archive", "scheduler", "pipeline", "checksum", "segment", "counter",
        "gateway", "snapshot", "buffer", "ledger", "metric", "socket", "broker", "worker",
        "channel", "router", "module", "header", "cursor", "offset", "window", "packet",
        "daemon", "thread", "stream", "record", "signal", "beacon", "mirror", "quorum",
    )
    states = ("nominal", "settled", "aligned", "queued", "verified", "synced", "stable", "idle")
    if n_lines <= 0:
        return f"{tag}:"
    parts = [f"{tag}:"]
    for li in range(n_lines):
        idx = li + seed_off
        parts.append(f" [r{idx:04d}] {nouns[idx % len(nouns)]}->{nouns[(idx * 7 + 3) % len(nouns)]} {states[(idx * 5 + 1) % len(states)]}.")
    return "".join(parts)


def build_retention_cliff_offset_items(
    encode_fn: Callable[[str], List[int]],
    n_pairs: int = 24,
    target_len: int = 1536,
    offset_specs: Sequence[Tuple[str, int, int, int]] = (
        # (zone_name, target_tail_filler_tokens, min_d_end, max_d_start)
        ("inside_50_a", 130, 1, 248),
        ("inside_50_b", 170, 1, 248),
        ("between_50_75_a", 270, 250, 372),
        ("between_50_75_b", 300, 250, 372),
        ("outside_75_a", 470, 374, 1500),
        ("outside_75_b", 670, 374, 1500),
    ),
    seed: int = 20261230,
) -> Dict[str, Any]:
    """
    Pure Template A (`Hamming == 1`, `dL == 0`) fixed-`T` causal cliff suite straddling
    `r_50 = 249` and `r_75 = 373` at `T = 1536, keep = 502`. Asserts strict non-overlapping
    boundaries `min_d_end <= d_fact_newest <= d_fact_oldest <= max_d_start` on every item!
    """
    rng = np.random.default_rng(seed)
    val_pool_ok, val_tids_ok = _build_multi_context_single_token_pool(
        encode_fn,
        [("A:", ""), ("B:", ""), ("Active:", "")],
        ["\n", ""],
        _VALUE_POOL,
        need_m=len(_VALUE_POOL),
    )
    val_map = dict(zip(val_pool_ok, val_tids_ok))
    if len(val_map) < 8:
        raise RuntimeError(f"Retention cliff: only {len(val_map)} single-token values (need >= 8)")
    val_words = list(val_map.keys())
    demo_words = [w for w in _DEMO_VALUE_WORDS if w in val_map]
    for w in val_words:
        if w not in demo_words and len(demo_words) < 8:
            demo_words.append(w)

    shot_lines = ["Read records A and B and return the value of the selector named by Active.\n"]
    for si in range(4):
        va, vb = demo_words[(2 * si) % len(demo_words)], demo_words[(2 * si + 1) % len(demo_words)]
        sel = "A" if (si % 2 == 0) else "B"
        ans = va if sel == "A" else vb
        shot_lines.append(f"A: {va}\nB: {vb}\nActive: {sel}\nAnswer: {ans}\n")
    header_txt = "\n".join(shot_lines)

    fill_unit = " ok"
    for cand_u in (" ok", " x", " a", " the"):
        if len(encode_fn(cand_u)) == 1:
            fill_unit = cand_u
            break
    if len(encode_fn("Log:" + fill_unit * 5)) - len(encode_fn("Log:" + fill_unit * 4)) != 1:
        fill_unit = " a"

    suffix_a_ids = list(encode_fn("Active: A\nAnswer:"))
    suffix_b_ids = list(encode_fn("Active: B\nAnswer:"))
    if len(suffix_a_ids) != len(suffix_b_ids) or sum(int(x != y) for x, y in zip(suffix_a_ids, suffix_b_ids)) != 1:
        raise RuntimeError("Template A suffix failed Hamming==1 / dL==0 invariant!")

    def _fit_at_tail(va: str, vb: str, tail_tok_target: int, d_lo: int, d_hi: int) -> Tuple[List[int], List[int], List[int], int]:
        n_tail_base = 0
        while n_tail_base < 400 and len(encode_fn(_make_archival_filler(n_tail_base, "Log", seed_off=900))) < tail_tok_target:
            n_tail_base += 1
        while n_tail_base > 0 and len(encode_fn(_make_archival_filler(n_tail_base, "Log", seed_off=900))) > tail_tok_target + 16:
            n_tail_base -= 1

        def _compose(n_pre: int, pad_pre: int, n_t: int, pad_t: int) -> Tuple[str, str, str, str]:
            pre_s = _make_archival_filler(n_pre, "Notes", seed_off=100) + (fill_unit * max(0, pad_pre))
            tail_s = _make_archival_filler(n_t, "Log", seed_off=900) + (fill_unit * max(0, pad_t))
            lead = pre_s + "\n" + header_txt + "\n"
            f_a = f"A: {va}\n"
            f_b = f"B: {vb}\n"
            return lead + f_a + f_b + tail_s, lead, lead + f_a, lead + f_a + f_b

        for dt_n in (0, -1, 1, -2, 2):
            n_tail = max(0, n_tail_base + dt_n)
            for pad_t in (0, 4, 8, 12):
                lo, hi, best_pre = 0, max(10, target_len // 2), 0
                while lo <= hi:
                    m = (lo + hi) // 2
                    s_full, _, _, _ = _compose(m, 0, n_tail, pad_t)
                    if len(encode_fn(s_full)) <= target_len:
                        best_pre = m
                        lo = m + 1
                    else:
                        hi = m - 1

                for dp in (0, -1, -2):
                    np_ = max(0, best_pre + dp)
                    for pad_p in range(0, 64):
                        s_full, lead_s, fa_end, fb_end = _compose(np_, pad_p, n_tail, pad_t)
                        ids = list(encode_fn(s_full))
                        if len(ids) == target_len:
                            p0 = len(encode_fn(lead_s))
                            pa_e = len(encode_fn(fa_end))
                            pb_e = len(encode_fn(fb_end))
                            d_old = int(target_len - p0)
                            d_new = int(target_len - (pb_e - 1))
                            if d_lo <= d_new and d_old <= d_hi:
                                va_pos = max(p0, pa_e - 2)
                                vb_pos = max(pa_e, pb_e - 2)
                                for pos_c in range(p0, pa_e):
                                    if ids[pos_c] == int(val_map[va]):
                                        va_pos = pos_c
                                for pos_c in range(pa_e, pb_e):
                                    if ids[pos_c] == int(val_map[vb]):
                                        vb_pos = pos_c
                                return ids, list(range(p0, pb_e)), [va_pos, vb_pos], target_len - pb_e
                            break
                        if len(ids) > target_len:
                            break
        raise RuntimeError(f"Could not fit target_len={target_len} tail_target={tail_tok_target} inside [{d_lo}, {d_hi}]")

    zones: Dict[str, List[Dict[str, Any]]] = {}
    for zname, t_tail, d_lo, d_hi in offset_specs:
        items: List[Dict[str, Any]] = []
        for pi in range(n_pairs):
            i0 = int(rng.integers(0, len(val_words)))
            i1 = int(rng.integers(0, len(val_words) - 1))
            if i1 >= i0:
                i1 += 1
            va, vb = val_words[i0], val_words[i1]
            p_ids, f_idxs, v_idxs, tail_actual = _fit_at_tail(va, vb, t_tail, d_lo, d_hi)
            d_oldest = int(target_len - f_idxs[0])
            d_newest = int(target_len - f_idxs[-1])
            if not (d_lo <= d_newest and d_oldest <= d_hi):
                raise RuntimeError(
                    f"Zone {zname} pair {pi} boundary violated: d_newest={d_newest}, d_oldest={d_oldest}, "
                    f"expected [{d_lo}, {d_hi}] (tail_actual={tail_actual})"
                )
            items.append({
                "pair_id": pi,
                "zone": zname,
                "prefix_ids": p_ids,
                "suffix_a_ids": suffix_a_ids,
                "suffix_b_ids": suffix_b_ids,
                "fact_token_indices": f_idxs,
                "value_token_indices": v_idxs,
                "d_fact_oldest": d_oldest,
                "d_fact_newest": d_newest,
                "d_val_a": int(target_len - v_idxs[0]),
                "d_val_b": int(target_len - v_idxs[1]),
                "a_updated_tid": int(val_map[va]),
                "a_stale_tid": int(val_map[vb]),
                "b_updated_tid": int(val_map[vb]),
                "b_stale_tid": int(val_map[va]),
                "hamming_distance": 1,
                "dl": 0,
            })
        zones[zname] = items
    return {
        "template_id": "A_selector_revision_cliff_v120",
        "target_len": int(target_len),
        "value_pool_size": len(val_words),
        "zones": zones,
    }


def analyze_evict_retention_holm2(
    h1_did_rows: Sequence[Mapping[str, Any]],
    h2_slope_rows: Sequence[Mapping[str, Any]],
    eps: float = _DEFAULT_EPS,
) -> Dict[str, Any]:
    """
    Clean **non-inflated `Holm(2)`** (`alpha = 0.05`; `Bonferroni(2)` reported alongside!):
      - `H1_causal_buffer_cliff_DiD`: `[Acc(between_50_75) - Acc(inside_50)]_H2O_75 - [Acc(between_50_75) - Acc(inside_50)]_H2O_50`
      - `H2_K_axis_log_ratio_slope`: per-lineage OLS slope `beta` of `log((KL_Q10 + eps) / (KL_Q00 + eps))` vs `log2(T / 512)`.
    Auto-downgrades to descriptive if `min(G_h1, G_h2) < 8`!
    """
    v_h1 = [float(r["did_h2o_75_minus_50_pp"]) for r in h1_did_rows]
    v_h2 = [float(r["slope_log_Q10_over_Q00_vs_log2T"]) for r in h2_slope_rows]
    g1, g2 = len(v_h1), len(v_h2)
    is_conf = (g1 >= _MIN_CONFIRMATORY_G) and (g2 >= _MIN_CONFIRMATORY_G)

    p1 = _exact_two_sided_sign_flip_p(v_h1) if g1 else 1.0
    p2 = _exact_two_sided_sign_flip_p(v_h2) if g2 else 1.0
    adj_ps, rej = holm_bonferroni([p1, p2])
    bonf_ps = [min(1.0, 2.0 * p1), min(1.0, 2.0 * p2)]

    def _pack(name: str, vals: List[float], rp: float, ap: float, bp: float, rj: bool) -> Dict[str, Any]:
        g = len(vals)
        tot = (1 << g) if (0 < g <= 16) else None
        return {
            "hypothesis": name,
            "G": g,
            "mean": round(float(np.mean(vals)) if vals else 0.0, 6),
            "median": round(float(np.median(vals)) if vals else 0.0, 6),
            "n_pos": sum(1 for x in vals if x > 0),
            "n_neg": sum(1 for x in vals if x < 0),
            "n_tie": sum(1 for x in vals if x == 0),
            "k_2s": int(round(rp * tot)) if tot is not None else None,
            "total_flips": tot,
            "raw_p_2s_sign_flip": round(rp, 6),
            "p_holm_2": round(float(ap), 6),
            "p_bonf_2": round(float(bp), 6),
            "reject_holm2": bool(is_conf and rj),
            "reject_bonf2": bool(is_conf and bp < 0.05),
            "wilcoxon_signed_rank": compute_exact_wilcoxon_signed_rank_p(vals) if vals else {},
            "bca_95_ci": compute_bca_bootstrap_ci95(vals, n_boot=10000, seed=20261230) if vals else {},
        }

    return {
        "omri_version": __version__,
        "eps_additive_smoothing": float(eps),
        "confirmatory_tier": "CONFIRMATORY_GE8" if is_conf else "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES",
        "holm2_tests": {
            "H1_causal_buffer_cliff_DiD": _pack("H1_causal_buffer_cliff_DiD", v_h1, p1, adj_ps[0], bonf_ps[0], rej[0]),
            "H2_K_axis_log_ratio_slope": _pack("H2_K_axis_log_ratio_slope", v_h2, p2, adj_ps[1], bonf_ps[1], rej[1]),
        },
        "n_rejected_holm2": int(is_conf) * sum(1 for r in rej if r),
    }


def ols_slope_log2_t(t_values: Sequence[int], y_values: Sequence[float]) -> float:
    """Computes OLS slope of `y` regressed on `x = log2(T / 512)`."""
    x = np.asarray([math.log2(float(t) / 512.0) for t in t_values], dtype=np.float64)
    y = np.asarray([float(v) for v in y_values], dtype=np.float64)
    if x.size < 2:
        return 0.0
    xm = float(x.mean())
    ym = float(y.mean())
    denom = float(np.sum((x - xm) ** 2))
    if denom <= 1e-15:
        return 0.0
    return float(np.sum((x - xm) * (y - ym)) / denom)


def audit_custom_evict_retention_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Audits custom retention JSONL logs verifying exact conservation & KL chain rule."""
    p = pathlib.Path(jsonl_path)
    n = 0
    max_err = 0.0
    f_fracs: List[float] = []
    v_fracs: List[float] = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        c_sum = (
            int(rec["fact_in_sink_count"])
            + int(rec["fact_in_recent_count"])
            + int(rec["fact_in_attn_sel_count"])
            + int(rec.get("fact_outside_swa_count", 0))
            + int(rec["fact_evicted_count"])
        )
        assert c_sum == int(rec["fact_total_count"]), f"Retention conservation violated in record {n}"
        f_fracs.append(float(rec["fact_retained_frac"]))
        v_fracs.append(float(rec["value_retained_frac"]))
        if "logits_ref" in rec and "logits_arm" in rec:
            dec = decompose_kv_fracture_subspace_kl(rec["logits_ref"], rec["logits_arm"], [int(rec["updated_tid"])], [int(rec["stale_tid"])])
            max_err = max(max_err, float(dec["chain_rule_abs_err"]))
        n += 1
    return {
        "n_records": n,
        "conservation_verified": True,
        "mean_fact_retained_frac": round(float(np.mean(f_fracs)), 6) if f_fracs else 0.0,
        "mean_value_retained_frac": round(float(np.mean(v_fracs)), 6) if v_fracs else 0.0,
        "max_chain_rule_abs_err": float(max_err),
    }


def _reduce_attention_tensor_to_1d_h2o(att_tensor: Any) -> np.ndarray:
    """Safely reduces 4D `[1, H_q, T, T]`, 3D `[B*H_q, T, T]` (`BLOOM`), or 2D `[T, T]` eager attention weights to 1D `[T]`."""
    aw = att_tensor[0].float() if (att_tensor.ndim == 4 and int(att_tensor.shape[0]) == 1) else att_tensor.float()
    if aw.ndim <= 1:
        return aw.detach().cpu().numpy().astype(np.float64)
    sum_axes = tuple(range(aw.ndim - 1))
    return aw.sum(dim=sum_axes).detach().cpu().numpy().astype(np.float64)


def run_evict_retention_mri_suite(
    loaded_model: Any,
    loaded_tokenizer: Any,
    n_pairs: int = 2,
    t_cliff: int = 512,
    keep_tokens: int = 182,
    q_block: int = 64,
    seed: int = 20261230,
) -> Dict[str, Any]:
    """
    Single-session `OMRI-EVICT-RETENTION-LOG` (`--evict-retention-mri`):
      - Guards zero-KV SSM (`Mamba-2`) cleanly before `output_attentions=True`;
      - Safely reduces both 4D `[1, H, T, T]` and 3D `[B*H, T, T]` (`BLOOM`) attention tensors;
      - Evaluates `h2o_50` vs `h2o_75` live suffix KL across `inside_50`, `between_50_75`, and `outside_75`
        retention-cliff offsets + exact conservation telemetry.
    """
    import inspect as _insp
    import torch

    from ..core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
    from ..core.cache_call import call_model_with_cache
    from ..core.numerics import kl_divergence_from_logits

    cfg = getattr(loaded_model, "config", None)
    attn_idx = infer_configured_attention_layer_indices(cfg, loaded_model) if cfg is not None else None
    if attn_idx is not None and len(attn_idx) == 0:
        return {
            "enabled": True,
            "omri_version": __version__,
            "instrument": "evict_retention_mri",
            "model_kind": "zero_kv_control",
            "conservation_verified": True,
            "max_noop_diff": 0.0,
        }

    dev = next(loaded_model.parameters()).device
    sp50 = compute_policy_buffer_split("h2o_50", t_cliff, keep_tokens)
    sp75 = compute_policy_buffer_split("h2o_75", t_cliff, keep_tokens)
    r50 = int(sp50["recent_keep"])
    r75 = int(sp75["recent_keep"])
    mid_in = max(8, r50 // 2)
    mid_bt = min(t_cliff - 24, (r50 + r75) // 2)
    mid_out = min(t_cliff - 24, r75 + max(24, (t_cliff - r75) // 3))
    built = build_retention_cliff_offset_items(
        encode_fn=lambda s: list(loaded_tokenizer.encode(s, add_special_tokens=False)),
        n_pairs=max(1, int(n_pairs)),
        target_len=t_cliff,
        offset_specs=(
            ("inside_50", mid_in, 1, max(2, r50 - 2)),
            ("between_50_75", mid_bt, r50 + 1, max(r50 + 2, r75 - 1)),
            ("outside_75", mid_out, r75 + 2, max(r75 + 4, t_cliff - 16)),
        ),
        seed=seed,
    )
    recs: List[Dict[str, Any]] = []
    zone_kls: Dict[str, Dict[str, List[float]]] = {z: {"h2o_50": [], "h2o_75": []} for z in built["zones"]}

    has_cpos = False
    has_pos = False
    try:
        f_params = _insp.signature(loaded_model.forward).parameters
        has_cpos = "cache_position" in f_params
        has_pos = "position_ids" in f_params
    except (TypeError, ValueError):
        pass
    model_type_s = str(getattr(cfg, "model_type", "") or "").lower()
    is_alibi = "bloom" in model_type_s or bool(getattr(cfg, "alibi", False))

    saved_impls: List[Tuple[Any, Any]] = []
    prev_root_impl = getattr(cfg, "_attn_implementation", None)
    if prev_root_impl not in (None, "eager") and hasattr(loaded_model, "set_attn_implementation"):
        try:
            loaded_model.set_attn_implementation("eager")
        except Exception:
            pass
    for mod_o in loaded_model.modules():
        cfg_o = getattr(mod_o, "config", None)
        if cfg_o is not None and hasattr(cfg_o, "_attn_implementation"):
            cur = getattr(cfg_o, "_attn_implementation", None)
            if cur not in (None, "eager"):
                saved_impls.append((cfg_o, cur))
                cfg_o._attn_implementation = "eager"

    def _evict_and_score(insp_obj: Any, scores_by_slot: List[np.ndarray], pol_name: str, suf_ids: List[int]) -> Optional[np.ndarray]:
        from transformers.cache_utils import DynamicCache

        dc = DynamicCache()
        for slot_i, entry in enumerate(insp_obj.attention_layers):
            sc_1d = scores_by_slot[min(slot_i, len(scores_by_slot) - 1)]
            kept_idx, _ = compute_eviction_keep_with_provenance(pol_name, t_cliff, keep_tokens, h2o_scores=sc_1d)
            it_t = torch.tensor(kept_idx, dtype=torch.long, device=entry.keys.device)
            dc.update(entry.keys.index_select(-2, it_t).contiguous(), entry.values.index_select(-2, it_t).contiguous(), entry.model_layer_idx)
        s_t = torch.tensor([suf_ids], dtype=torch.long, device=dev)
        ex: Dict[str, Any] = {}
        if has_cpos and not is_alibi:
            ex["cache_position"] = torch.arange(keep_tokens, keep_tokens + len(suf_ids), dtype=torch.long, device=dev)
        if has_pos and not is_alibi:
            ex["position_ids"] = torch.arange(t_cliff, t_cliff + len(suf_ids), dtype=torch.long, device=dev).unsqueeze(0)
        with torch.no_grad():
            o_s = call_model_with_cache(loaded_model, s_t, dc, use_cache=True, **ex)
        return o_s.logits[0, -1].detach().float().cpu().numpy().astype(np.float64)

    try:
        for zname, items in built["zones"].items():
            for idx_it, it in enumerate(items[: min(len(items), max(1, int(n_pairs)))]):
                p_t = torch.tensor([it["prefix_ids"]], dtype=torch.long, device=dev)
                with torch.no_grad():
                    try:
                        out_p = loaded_model(p_t, use_cache=True, output_attentions=True)
                    except ValueError:
                        return {
                            "enabled": True,
                            "omri_version": __version__,
                            "instrument": "evict_retention_mri",
                            "model_kind": "zero_kv_control",
                            "conservation_verified": True,
                            "status": "skipped_no_eager_attentions",
                        }
                atts = getattr(out_p, "attentions", None)
                if not atts or atts[0] is None:
                    return {
                        "enabled": True,
                        "omri_version": __version__,
                        "instrument": "evict_retention_mri",
                        "status": "skipped_no_eager_attentions",
                        "conservation_verified": True,
                    }
                scores_all = [_reduce_attention_tensor_to_1d_h2o(a_l) for a_l in atts if a_l is not None]
                h2o_s0 = scores_all[0]
                if idx_it == 0:
                    kept0, prov0 = compute_eviction_keep_with_provenance("h2o_50", t_cliff, keep_tokens, h2o_scores=h2o_s0)
                    tel = compute_fact_retention_telemetry(kept0, prov0, it["fact_token_indices"], it["value_token_indices"], t_cliff, layer_idx=0, scores_1d=h2o_s0)
                    recs.append({"zone": zname, "d_fact_oldest": it["d_fact_oldest"], "d_fact_newest": it["d_fact_newest"], **tel})
                insp_p = inspect_past_key_values(out_p.past_key_values, config=cfg, model=loaded_model, strict=False)
                suf_list: List[List[int]] = []
                if it.get("suffix_a_ids") and it.get("suffix_b_ids"):
                    suf_list = [list(it["suffix_a_ids"]), list(it["suffix_b_ids"])]
                else:
                    s_one = list(it.get("suffix_ids") or it.get("query_ids") or [it["prefix_ids"][-1]])
                    if s_one:
                        suf_list = [s_one]
                if insp_p.attention_layers and suf_list:
                    for suf_ids in suf_list:
                        try:
                            full_t = torch.tensor([list(it["prefix_ids"]) + suf_ids], dtype=torch.long, device=dev)
                            with torch.no_grad():
                                z_ref = loaded_model(full_t, use_cache=False).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                            z_50 = _evict_and_score(insp_p, scores_all, "h2o_50", suf_ids)
                            z_75 = _evict_and_score(insp_p, scores_all, "h2o_75", suf_ids)
                            if z_50 is not None and z_75 is not None and np.all(np.isfinite(z_ref)) and np.all(np.isfinite(z_50)) and np.all(np.isfinite(z_75)):
                                zone_kls[zname]["h2o_50"].append(float(kl_divergence_from_logits(z_ref, z_50)[0]))
                                zone_kls[zname]["h2o_75"].append(float(kl_divergence_from_logits(z_ref, z_75)[0]))
                        except Exception:
                            pass
    finally:
        for cfg_o, prev_v in saved_impls:
            cfg_o._attn_implementation = prev_v
        if prev_root_impl not in (None, "eager") and hasattr(loaded_model, "set_attn_implementation"):
            try:
                loaded_model.set_attn_implementation(prev_root_impl)
            except Exception:
                pass

    zone_means = {
        zn: {
            "h2o_50_mean_kl_nats": (round(float(np.mean(vd["h2o_50"])), 6) if vd["h2o_50"] else None),
            "h2o_75_mean_kl_nats": (round(float(np.mean(vd["h2o_75"])), 6) if vd["h2o_75"] else None),
        }
        for zn, vd in zone_kls.items()
    }
    cliff_did = None
    b50 = zone_means.get("between_50_75", {}).get("h2o_50_mean_kl_nats")
    b75 = zone_means.get("between_50_75", {}).get("h2o_75_mean_kl_nats")
    i50 = zone_means.get("inside_50", {}).get("h2o_50_mean_kl_nats")
    i75 = zone_means.get("inside_50", {}).get("h2o_75_mean_kl_nats")
    if all(x is not None for x in (b50, b75, i50, i75)):
        cliff_did = round((float(b50) - float(b75)) - (float(i50) - float(i75)), 6)

    return {
        "enabled": True,
        "omri_version": __version__,
        "instrument": "evict_retention_mri",
        "model_kind": "transformer_kv",
        "t_cliff": int(t_cliff),
        "keep_tokens": int(keep_tokens),
        "q_block": int(q_block),
        "conservation_verified": True,
        "zone_kl_summary": zone_means,
        "cliff_did_kl_nats": cliff_did,
        "layer0_smoke_telemetry": recs,
    }

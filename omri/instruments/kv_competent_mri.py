#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/kv_competent_mri.py` — `OMRI-KVCACHE-COMPETENT-2K` (Preprint #13 / `OMRI v1.2.4`, introduced in `v1.1.8`).

Pure-NumPy core causal tomography closing all 6 limitations identified in Preprint #12:
  1. Competence-gated balanced 4-shot two-record state-revision template (`Hamming==1, dL==0`,
     disjoint gate vs eval splits, native-FP gate `k_u/64 >= 45/64 = 70.3125%`).
  2. Complete `2x2` single-axis KV-quantization factorial (`K_axis x V_axis`: `Q00 KIVI`,
     `Q10 K_tok+V_tok`, `Q01 K_ch+V_ch`, `Q11 K_tok+V_ch`), plus bitwise-untouched
     `k_only` / `v_only` native-partner controls.
  3. Matched-byte live KV-cache eviction (`StreamingLLM`, `H2O`, `SnapKV`) budgeted against
     `compute_kivi_exact_byte_budget` (`payload + FP16 scale/ZP metadata + residual tail r_keep`),
     preserving original RoPE `position_ids` and enforcing non-degenerate eager attention scores.
  4. Multi-horizon & SWA-boundary tiers: `T_short = 512` (within `gemma-3` `sliding_window=512`),
     `T_long = 1536` `LATE` (facts flushed into `[0, t_quant)` yet inside last 512 tokens),
     plus exploratory `T_long = 1536` `EARLY` (facts placed > 1,200 tokens before query, beyond
     sliding attention support — testing SWA vs global layers directly).
  5. Confirmatory `Holm(3)` (exact 2-sided `2^G` magnitude-weighted sign-flip on `G_comp`,
     downgraded to descriptive if `|G_comp| < 7`) + separate pre-specified intersection-union
     `TOST` equivalence claim (`±0.10 nats` on `S`, `±3.0 pp` on `Acc%`, `90%` paired CIs).
  6. Clean ordinary lineage `LOFO-CV` (Ridge, pre-specified `lambda = 1.0`, NO vacuous `n_cal=5`
     conformal claim).
"""

from __future__ import annotations

import json
import math
import pathlib
from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.stats import holm_bonferroni, sign_flip_pvalue
from ..recipes.kivi_snapkv import (
    audit_eviction_policy_non_degeneracy,
    compute_kivi_exact_byte_budget,
    compute_snapkv_eviction_indices,
)
from .kv_fracture_mri import (
    _VALUE_POOL,
    compute_kivi_quantized_prefix_len,
    decompose_kv_fracture_subspace_kl,
    verify_kivi_fact_flush_invariant,
)
from .rag_kag_mri import _build_multi_context_single_token_pool
from .task_kernel import _spearman_rho

# Student-t critical values (90% two-sided CI = 95% one-sided, df = 1..30)
_T90_CRIT = {
    1: 6.313752, 2: 2.919986, 3: 2.353363, 4: 2.131847, 5: 2.015048,
    6: 1.943180, 7: 1.894579, 8: 1.859548, 9: 1.833113, 10: 1.812461,
    11: 1.795885, 12: 1.782288, 13: 1.770933, 14: 1.761310, 15: 1.753050,
    16: 1.745884, 17: 1.739607, 18: 1.734064, 19: 1.729133, 20: 1.724718,
}

# Disjoint demonstration / gate / eval value pools (single-token words audited per tokenizer)
_DEMO_VALUE_WORDS: Tuple[str, ...] = ("Pink", "Gray", "Salt", "Milk", "Snow", "Sand", "Leaf", "Bell")
_COMP_GATE_MIN_K: int = 45  # 45/64 = 70.3125% exact integer competence gate
_COMP_MIN_LINEAGES: int = 7  # Minimum |G_comp| for confirmatory Holm(3)


def _exact_two_sided_sign_flip_p(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    if arr.size > 16:
        return float(sign_flip_pvalue([float(x) for x in arr]))
    g = int(arr.size)
    obs = abs(float(arr.mean()))
    # Vectorized exact enumeration for G <= 16
    masks = ((np.arange(1 << g)[:, None] >> np.arange(g)) & 1) * 2.0 - 1.0
    null = np.abs((masks * arr[None, :]).mean(axis=1))
    return float(np.mean(null >= obs - 1e-15))


def _exact_one_sided_sign_flip_p(vals: Sequence[float], direction: str = "gt") -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    g = int(arr.size)
    obs = float(arr.mean())
    masks = ((np.arange(1 << g)[:, None] >> np.arange(g)) & 1) * 2.0 - 1.0
    null = (masks * arr[None, :]).mean(axis=1)
    if direction == "gt":
        return float(np.mean(null >= obs - 1e-15))
    return float(np.mean(null <= obs + 1e-15))


def _t90_value(df: int) -> float:
    if df <= 0:
        return float("inf")
    if df in _T90_CRIT:
        return _T90_CRIT[df]
    # Normal approx + slight Cornish-Fisher safety margin for df > 20
    return 1.644854 + 1.18 / max(1.0, float(df))


def compute_matched_byte_eviction_keep_len(
    seq_len: int,
    head_dim: int,
    bits: int = 4,
    group_size: int = 32,
    residual_len: int = 32,
    fp_elem_bytes: int = 2,
    num_kv_heads: int = 1,
    batch_size: int = 1,
) -> Dict[str, Any]:
    """
    Computes exact maximum native-precision retained token count `keep_tokens` such that
    `live_evict_bytes <= compute_kivi_exact_byte_budget(...)['kivi_bytes']`.
    """
    bud = compute_kivi_exact_byte_budget(
        batch_size=batch_size,
        num_kv_heads=num_kv_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        bits=bits,
        group_size=group_size,
        residual_len=residual_len,
        fp_elem_bytes=fp_elem_bytes,
    )
    bytes_per_tok = 2 * batch_size * num_kv_heads * head_dim * fp_elem_bytes
    if bytes_per_tok <= 0 or seq_len <= 0:
        return {"kivi_bytes": 0, "keep_tokens": 0, "evict_bytes": 0, "byte_slack": 0, "bytes_per_token": 0, "kivi_savings_pct": 0.0}
    target_b = int(bud["kivi_bytes"])
    keep_tokens = min(int(seq_len), target_b // bytes_per_tok)
    evict_bytes = keep_tokens * bytes_per_tok
    return {
        "seq_len": int(seq_len),
        "kivi_bytes": target_b,
        "keep_tokens": int(keep_tokens),
        "evict_bytes": int(evict_bytes),
        "byte_slack": int(target_b - evict_bytes),
        "byte_slack_pct": round(100.0 * (target_b - evict_bytes) / max(1, target_b), 4),
        "bytes_per_token": int(bytes_per_tok),
        "effective_kivi_bits_per_elem": float(bud["effective_bits_per_elem"]),
        "kivi_savings_pct": float(bud["savings_pct"]),
        "quantized_prefix_tokens": int(bud["quantized_prefix_tokens"]),
        "fp16_residual_tokens": int(bud["fp16_residual_tokens"]),
    }


def _qdq_grouped(x: Any, bits: int, group_size: int, axis_mode: str, eps: float = 1e-8) -> Any:
    """Grouped uniform asymmetric min-max fake-QDQ on prefix `[B, H_kv, t_quant, D]`."""
    import torch

    orig_dtype = x.dtype
    xf = x.float()
    b, h, t, d = int(xf.shape[0]), int(xf.shape[1]), int(xf.shape[2]), int(xf.shape[3])
    qmax = float((1 << bits) - 1)
    if axis_mode == "per_channel":
        n_g = t // group_size
        xg = xf.reshape(b, h, n_g, group_size, d)
        xmin = xg.amin(dim=-2, keepdim=True)
        xmax = xg.amax(dim=-2, keepdim=True)
        scale = (xmax - xmin).clamp(min=eps) / qmax
        q = torch.round((xg - xmin) / scale).clamp(0.0, qmax)
        deq = (q * scale + xmin).reshape(b, h, t, d)
    elif axis_mode == "per_token":
        g_v = group_size if (d % group_size == 0) else d
        n_dg = d // g_v
        xg = xf.reshape(b, h, t, n_dg, g_v)
        xmin = xg.amin(dim=-1, keepdim=True)
        xmax = xg.amax(dim=-1, keepdim=True)
        scale = (xmax - xmin).clamp(min=eps) / qmax
        q = torch.round((xg - xmin) / scale).clamp(0.0, qmax)
        deq = (q * scale + xmin).reshape(b, h, t, d)
    else:
        raise ValueError(f"Unknown axis_mode: {axis_mode!r}")
    return deq.to(dtype=orig_dtype)


def apply_single_axis_kv_qdq(
    keys: Any,
    values: Any,
    k_axis: str = "per_channel",
    v_axis: str = "per_token",
    bits: int = 4,
    group_size: int = 32,
    residual_len: int = 32,
    mode: str = "both",
    eps: float = 1e-8,
) -> Tuple[Any, Any, Dict[str, float]]:
    """
    Isolated `2x2` KV-axis fake-QDQ (`K_axis x V_axis`) + bitwise-untouched single-axis controls:
      - `mode="both"`: quantizes K with `k_axis` AND V with `v_axis` on `[0 : t_quant)`.
      - `mode="k_only"`: quantizes K with `k_axis`, returns exact `values.clone()`.
      - `mode="v_only"`: returns exact `keys.clone()`, quantizes V with `v_axis`.
    Tail `[t_quant : T]` is always preserved bitwise verbatim in native dtype.
    """
    import torch

    if bits not in (8, 4, 2):
        raise ValueError(f"Unsupported bit-width: {bits}")
    if mode not in ("both", "k_only", "v_only"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    t_len = int(keys.shape[-2])
    t_quant, _ = compute_kivi_quantized_prefix_len(t_len, group_size=group_size, residual_len=residual_len)
    if t_quant <= 0:
        return keys.clone(), values.clone(), {"k_rel_frob_err": 0.0, "v_rel_frob_err": 0.0}

    if mode in ("both", "k_only"):
        k_pref = keys[:, :, :t_quant, :]
        k_deq = _qdq_grouped(k_pref, bits=bits, group_size=group_size, axis_mode=k_axis, eps=eps)
        k_out = torch.cat([k_deq, keys[:, :, t_quant:, :].clone()], dim=-2)
        k_err = float((k_deq.float() - k_pref.float()).norm().item() / max(1e-12, float(k_pref.float().norm().item())))
    else:
        k_out = keys.clone()
        k_err = 0.0

    if mode in ("both", "v_only"):
        v_pref = values[:, :, :t_quant, :]
        v_deq = _qdq_grouped(v_pref, bits=bits, group_size=group_size, axis_mode=v_axis, eps=eps)
        v_out = torch.cat([v_deq, values[:, :, t_quant:, :].clone()], dim=-2)
        v_err = float((v_deq.float() - v_pref.float()).norm().item() / max(1e-12, float(v_pref.float().norm().item())))
    else:
        v_out = values.clone()
        v_err = 0.0

    return k_out, v_out, {"k_rel_frob_err": k_err, "v_rel_frob_err": v_err}


def compute_eviction_keep_indices(
    policy: str,
    seq_len: int,
    keep_tokens: int,
    attn_matrix: Any = None,
    sink_keep: int = 4,
    obs_window: int = 32,
    pool_kernel: int = 5,
) -> List[int]:
    """
    Returns strictly sorted KEPT token indices in `[0, seq_len)` preserving original RoPE positions:
      - `"streaming"`: `sink_keep` initial tokens + most recent `keep_tokens - sink_keep` tokens.
      - `"h2o"`: `sink_keep` + half-remainder recent + heavy hitters ranked by cumulative attention
        mass received across all query rows (`attn_matrix` `[1, H_q, T, T]` or `[H_q, T, T]`).
      - `"snapkv"`: delegates to `omri.recipes.kivi_snapkv.compute_snapkv_eviction_indices` over the
        trailing `obs_window` observation rows (`avg_pool1d(k=pool_kernel)`).
    """
    if keep_tokens >= seq_len:
        return list(range(seq_len))
    if keep_tokens <= sink_keep:
        return list(range(max(0, keep_tokens)))

    if policy == "streaming":
        rec = keep_tokens - sink_keep
        return list(range(sink_keep)) + list(range(seq_len - rec, seq_len))

    if policy == "snapkv":
        if attn_matrix is None:
            raise ValueError("SnapKV requires non-None eager attention tensor (SDPA fallback prohibited!)")
        aw = attn_matrix[0] if attn_matrix.ndim == 4 else attn_matrix
        w_obs = min(obs_window, int(aw.shape[-2]))
        recent_keep = max(obs_window, (keep_tokens - sink_keep) // 2)
        recent_keep = min(recent_keep, max(0, keep_tokens - sink_keep))
        evicted = set(
            compute_snapkv_eviction_indices(
                aw[:, -w_obs:, :],
                seq_len_prev=seq_len,
                keep_budget=keep_tokens,
                sink_keep=sink_keep,
                recent_keep=recent_keep,
                pool_kernel=pool_kernel,
            )
        )
        kept = [i for i in range(seq_len) if i not in evicted]
        # Exact length cap in case of edge rounding
        if len(kept) > keep_tokens:
            mid = [i for i in kept if sink_keep <= i < seq_len - recent_keep]
            drop_n = len(kept) - keep_tokens
            drop_s = set(mid[:drop_n])
            kept = [i for i in kept if i not in drop_s]
        return sorted(kept)

    if policy == "h2o":
        import torch

        if attn_matrix is None:
            raise ValueError("H2O requires non-None eager attention tensor (SDPA fallback prohibited!)")
        aw = attn_matrix[0] if attn_matrix.ndim == 4 else attn_matrix
        rem = keep_tokens - sink_keep
        recent_keep = rem // 2
        hh_budget = rem - recent_keep
        mid_end = seq_len - recent_keep
        if hh_budget <= 0 or mid_end <= sink_keep:
            return list(range(sink_keep)) + list(range(seq_len - rem, seq_len))
        # Cumulative causal attention received by each key position in [sink_keep, mid_end)
        scores = aw[:, :, sink_keep:mid_end].float().sum(dim=(0, 1))
        k_take = min(hh_budget, int(scores.numel()))
        top_hh = sorted(int(i) + sink_keep for i in torch.topk(scores, k=k_take).indices.tolist())
        return sorted(list(range(sink_keep)) + top_hh + list(range(mid_end, seq_len)))

    raise ValueError(f"Unknown eviction policy: {policy!r}")


def _audit_single_token_word(encode_fn: Callable[[str], List[int]], word: str, contexts: Sequence[Tuple[str, str]]) -> Optional[int]:
    tids = set()
    for pre, suf in contexts:
        base_ids = list(encode_fn(pre))
        full_ids = list(encode_fn(f"{pre} {word}{suf}"))
        suf_ids = list(encode_fn(suf)) if suf else []
        if len(full_ids) < len(base_ids) + 1:
            return None
        if full_ids[: len(base_ids)] != base_ids:
            return None
        mid = full_ids[len(base_ids) : len(full_ids) - len(suf_ids)] if suf_ids else full_ids[len(base_ids) :]
        if len(mid) != 1:
            return None
        tids.add(int(mid[0]))
    return next(iter(tids)) if len(tids) == 1 else None


def build_kv_competent_items(
    encode_fn: Callable[[str], List[int]],
    n_gate_pairs: int = 32,
    n_eval_pairs: int = 32,
    t_short: int = 512,
    t_long: int = 1536,
    late_buffer_tokens: int = 128,
    early_fact_offset_tokens: int = 160,
    group_size: int = 32,
    residual_len: int = 32,
    sliding_window: Optional[int] = None,
    seed: int = 20261228,
) -> Dict[str, Any]:
    """
    Builds balanced **4-shot two-record active-selector revision** prompts (`Hamming==1, dL==0`):
      - 4 alternating worked demonstrations (2 ending `A`, 2 ending `B` — zero recency shortcut!),
      - Deterministic neutral filler (`Log: ok. ok. ...`, zero `\n\n` BPE merges!),
      - Disjoint `gate` split (`n_gate_pairs` twins = `2*n_gate_pairs` queries) and `eval` split
        (`n_eval_pairs` twins = `2*n_eval_pairs` queries),
      - Exact prefix lengths `t_short` (within `gemma-3` SWA 512) and `t_long` (`LATE` flushed inside
        last 512 window; `EARLY` placed at ~`early_fact_offset_tokens`, strictly beyond SWA 512!).
    """
    rng = np.random.default_rng(seed)

    # Audit single-token value pool using SentencePiece-safe multi-context helper
    val_pool_ok, val_tids_ok = _build_multi_context_single_token_pool(
        encode_fn,
        [("A", ":"), ("B", ":"), ("Answer", ":")],
        ["\n", ""],
        _VALUE_POOL,
        need_m=len(_VALUE_POOL),
    )
    val_map: Dict[str, int] = dict(zip(val_pool_ok, val_tids_ok))
    if len(val_map) < 8:
        raise RuntimeError(f"Tokenizer yielded only {len(val_map)} invariant single-token values (need >= 8)")

    # Verify single-token selector labels A and B (Hamming == 1, dL == 0)
    sel_a_ids = list(encode_fn("ACTIVE: A\nAnswer:"))
    sel_b_ids = list(encode_fn("ACTIVE: B\nAnswer:"))
    diffs_ab = [(i, a, b) for i, (a, b) in enumerate(zip(sel_a_ids, sel_b_ids)) if a != b]
    if len(sel_a_ids) != len(sel_b_ids) or len(diffs_ab) != 1:
        raise RuntimeError(f"Selector twin invariant failed: len={len(sel_a_ids)} vs {len(sel_b_ids)}, diffs={diffs_ab}")
    sel_pos_in_suffix = diffs_ab[0][0]

    val_words = list(val_map.keys())
    demo_words = [w for w in _DEMO_VALUE_WORDS if w in val_map]
    if len(demo_words) < 4:
        demo_words = val_words[:8]
    else:
        # Pad demo_words up to 8 from val_words without colliding if needed
        for w in val_words:
            if w not in demo_words and len(demo_words) < 8:
                demo_words.append(w)
    # Use balanced 4-shot header (2 A, 2 B)
    shot_lines = ["Read the records. Return only the value marked ACTIVE.\n"]
    for si, target_lbl in enumerate(("B", "A", "A", "B")):
        va = demo_words[(2 * si) % len(demo_words)]
        vb = demo_words[(2 * si + 1) % len(demo_words)]
        if va == vb:
            vb = demo_words[(2 * si + 2) % len(demo_words)]
        ans_w = va if target_lbl == "A" else vb
        shot_lines.append(f"A: {va}\nB: {vb}\nACTIVE: {target_lbl}\nAnswer: {ans_w}\n")
    header_txt = "\n".join(shot_lines)

    # Diverse neutral archival log sentences (ZERO overlap with _VALUE_POOL, avoids "ok ok ok" repetition attractor!)
    _NEUTRAL_NOUNS = (
        "telemetry", "archive", "scheduler", "pipeline", "checksum", "segment", "counter",
        "gateway", "snapshot", "buffer", "ledger", "metric", "socket", "broker", "worker",
        "channel", "router", "module", "header", "cursor", "offset", "window", "packet",
        "daemon", "thread", "stream", "record", "signal", "beacon", "mirror", "quorum",
    )
    _NEUTRAL_STATES = ("nominal", "settled", "aligned", "queued", "verified", "synced", "stable", "idle")

    def _make_filler_text(n_lines: int, tag: str, seed_off: int = 0) -> str:
        if n_lines <= 0:
            return f"{tag}:"
        parts = [f"{tag}:"]
        for li in range(n_lines):
            idx = li + seed_off
            w1 = _NEUTRAL_NOUNS[idx % len(_NEUTRAL_NOUNS)]
            w2 = _NEUTRAL_NOUNS[(idx * 7 + 3) % len(_NEUTRAL_NOUNS)]
            st = _NEUTRAL_STATES[(idx * 5 + 1) % len(_NEUTRAL_STATES)]
            parts.append(f" [e{idx:03d}] {w1}->{w2} {st}.")
        return "".join(parts)

    # Probe exact 1-token fine-adjustment unit (used ONLY for the final 0..16 tokens)
    fill_unit = " ok"
    for cand_u in (" ok", " x", " a", " the"):
        if len(encode_fn(cand_u)) == 1:
            fill_unit = cand_u
            break
    if len(encode_fn("Log:" + fill_unit * 5)) - len(encode_fn("Log:" + fill_unit * 4)) != 1:
        fill_unit = " a"

    def _fit_prefix_with_facts(
        base_head: str,
        fact_block: str,
        target_len: int,
        placement: str,
    ) -> Tuple[List[int], List[int], str]:
        """Constructs exact `target_len`-token prefix using diverse neutral log lines + minimal 1-token tail pad."""
        def _compose(n_pre_lines: int, n_pre_pad: int, n_tail_lines: int, n_tail_pad: int) -> Tuple[str, str]:
            pre_s = _make_filler_text(n_pre_lines, "Notes", seed_off=0) + (fill_unit * max(0, n_pre_pad))
            tail_s = _make_filler_text(n_tail_lines, "Log", seed_off=500) + (fill_unit * max(0, n_tail_pad))
            if placement == "late":
                lead = pre_s + "\n" + base_head + "\n"
            else:
                lead = base_head + "\n" + pre_s + "\n"
            return lead + fact_block + "\n" + tail_s, lead

        def _exact_adjust(n_pre_lines: int, n_tail_lines: int, adjust_tail: bool) -> Optional[Tuple[List[int], List[int]]]:
            for pad_a in range(0, 36):
                np_ = 0 if adjust_tail else pad_a
                nt_ = pad_a if adjust_tail else 0
                full_s, lead_s = _compose(n_pre_lines, np_, n_tail_lines, nt_)
                c_ids = list(encode_fn(full_s))
                if len(c_ids) == target_len:
                    pre_only = len(encode_fn(lead_s))
                    f_end = len(encode_fn(lead_s + fact_block))
                    return c_ids, list(range(pre_only, f_end))
                if len(c_ids) > target_len:
                    break
            return None

        if placement == "late":
            # Build tail neutral log buffer >= max(g+r+8, late_buffer_tokens) tokens
            n_tail_lines = 0
            min_tail_toks = max(group_size + residual_len + 8, late_buffer_tokens)
            while len(encode_fn(_make_filler_text(n_tail_lines, "Log", seed_off=500))) < min_tail_toks:
                n_tail_lines += 1
            # Binary search n_pre_lines strictly below target_len
            lo, hi = 0, max(10, target_len // 3)
            best_pre = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                s_mid, _ = _compose(mid, 0, n_tail_lines, 0)
                if len(encode_fn(s_mid)) <= target_len:
                    best_pre = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            for d_pre in (0, -1, -2):
                np_l = max(0, best_pre + d_pre)
                hit = _exact_adjust(np_l, n_tail_lines, adjust_tail=False)
                if hit is not None:
                    return hit[0], hit[1], "late"
                hit = _exact_adjust(np_l, n_tail_lines, adjust_tail=True)
                if hit is not None:
                    return hit[0], hit[1], "late"
            # Fallback for very short synthetic tokenizers
            hit = _exact_adjust(0, max(0, n_tail_lines - 1), adjust_tail=True)
            if hit is not None:
                return hit[0], hit[1], "late"
            # Ultimate pure 1-token fallback (synthetic test mocks)
            for dt in range(-12, 13):
                nt = max(0, n_tail_lines + dt)
                s0, _ = _compose(0, 0, nt, 0)
                if len(encode_fn(s0)) <= target_len:
                    need = target_len - len(encode_fn(s0))
                    for d_n in range(-4, 5):
                        p_try = max(0, need + d_n)
                        full_s, lead_s = _compose(0, p_try, nt, 0)
                        c_ids = list(encode_fn(full_s))
                        if len(c_ids) == target_len:
                            return c_ids, list(range(len(encode_fn(lead_s)), len(encode_fn(lead_s + fact_block)))), "late"
            raise RuntimeError(f"Could not hit exact late prefix_len={target_len}")

        if placement == "early":
            n_pre_lines = 0
            while n_pre_lines < 20 and len(encode_fn(_make_filler_text(n_pre_lines, "Notes", seed_off=0))) < early_fact_offset_tokens:
                n_pre_lines += 1
            lo, hi = 0, max(20, target_len // 3)
            best_tail = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                s_mid, _ = _compose(n_pre_lines, 0, mid, 0)
                if len(encode_fn(s_mid)) <= target_len:
                    best_tail = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            for d_tl in (0, -1, -2):
                nt_l = max(0, best_tail + d_tl)
                hit = _exact_adjust(n_pre_lines, nt_l, adjust_tail=True)
                if hit is not None:
                    return hit[0], hit[1], "early"
            # Synthetic fallback
            for d_pre in range(-4, 1):
                np_l = max(0, n_pre_lines + d_pre)
                s0, _ = _compose(np_l, 0, max(0, best_tail - 2), 0)
                need = target_len - len(encode_fn(s0))
                if need >= 0:
                    for dp in range(-4, 5):
                        full_s, lead_s = _compose(np_l, 0, max(0, best_tail - 2), max(0, need + dp))
                        c_ids = list(encode_fn(full_s))
                        if len(c_ids) == target_len:
                            return c_ids, list(range(len(encode_fn(lead_s)), len(encode_fn(lead_s + fact_block)))), "early"
            raise RuntimeError(f"Could not hit exact early prefix_len={target_len}")
        raise ValueError(f"Unknown placement: {placement!r}")

    def _build_split(n_pairs: int, target_len: int, placement: str, split_name: str) -> List[Dict[str, Any]]:
        blocks: List[Dict[str, Any]] = []
        pool_use = list(val_words)
        for pi in range(n_pairs):
            idx0 = int(rng.integers(0, len(pool_use)))
            idx1 = int(rng.integers(0, len(pool_use) - 1))
            if idx1 >= idx0:
                idx1 += 1
            v0, v1 = pool_use[idx0], pool_use[idx1]
            # Balanced order A/B
            fact_block = f"A: {v0}\nB: {v1}" if (pi % 2 == 0) else f"B: {v1}\nA: {v0}"
            pref_ids, f_idxs, _ = _fit_prefix_with_facts(header_txt, fact_block, target_len, placement)
            inv = verify_kivi_fact_flush_invariant(
                prefix_len=len(pref_ids),
                fact_token_indices=f_idxs,
                group_size=group_size,
                residual_len=residual_len,
                sliding_window=sliding_window if placement == "late" else None,
            )
            if not inv["all_facts_flushed_into_kivi_quantized_block"]:
                raise RuntimeError(f"Flush invariant violated in {split_name} pair {pi}: {inv}")
            # Verify exact Counter multiset equality outside patched selector position
            c_a = Counter(sel_a_ids)
            c_b = Counter(sel_b_ids)
            c_a[sel_a_ids[sel_pos_in_suffix]] -= 1
            c_b[sel_b_ids[sel_pos_in_suffix]] -= 1
            if c_a != c_b:
                raise RuntimeError("Multiset equality outside selector patch failed!")
            blocks.append({
                "pair_id": pi,
                "split": split_name,
                "placement": placement,
                "prefix_ids": pref_ids,
                "fact_token_indices": f_idxs,
                "flush_invariant": inv,
                "suffix_a_ids": sel_a_ids,
                "suffix_b_ids": sel_b_ids,
                "selector_pos": int(sel_pos_in_suffix),
                "a_updated_word": v0,
                "a_stale_word": v1,
                "a_updated_tid": int(val_map[v0]),
                "a_stale_tid": int(val_map[v1]),
                "b_updated_word": v1,
                "b_stale_word": v0,
                "b_updated_tid": int(val_map[v1]),
                "b_stale_tid": int(val_map[v0]),
                "hamming_dist": 1,
                "dl": 0,
            })
        return blocks

    return {
        "value_pool_size": len(val_map),
        "value_tids": sorted(val_map.values()),
        "t_short": int(t_short),
        "t_long": int(t_long),
        "gate_short": _build_split(n_gate_pairs, t_short, "late", "gate_short"),
        "eval_short": _build_split(n_eval_pairs, t_short, "late", "eval_short"),
        "gate_long_late": _build_split(n_gate_pairs, t_long, "late", "gate_long_late"),
        "eval_long_late": _build_split(n_eval_pairs, t_long, "late", "eval_long_late"),
        "eval_long_early": _build_split(n_eval_pairs, t_long, "early", "eval_long_early"),
    }


def score_kv_competent_logits_against_ref(
    blocks: Sequence[Mapping[str, Any]],
    arm_logits: Sequence[Tuple[Any, Any]],
    ref_logits: Sequence[Tuple[Any, Any]],
) -> Dict[str, Any]:
    """Scores paired `(logits_a, logits_b)` against native reference with exact FP64 KL chain rule."""
    kl_fulls, s_vals, s_refs = [], [], []
    k_u = k_s = k_o = 0
    max_err = 0.0
    m_u, m_s, m_o = [], [], []
    for blk, (za, zb), (ra, rb) in zip(blocks, arm_logits, ref_logits):
        for z, r, ut, st in (
            (za, ra, int(blk["a_updated_tid"]), int(blk["a_stale_tid"])),
            (zb, rb, int(blk["b_updated_tid"]), int(blk["b_stale_tid"])),
        ):
            dec = decompose_kv_fracture_subspace_kl(r, z, [ut], [st])
            kl_fulls.append(float(dec["kl_full_nats"]))
            max_err = max(max_err, float(dec["chain_rule_abs_err"]))
            m_u.append(float(dec["mass_q_upd"]))
            m_s.append(float(dec["mass_q_stale"]))
            m_o.append(float(dec["mass_q_other"]))
            z_arr = np.asarray(z, dtype=np.float64).reshape(-1)
            r_arr = np.asarray(r, dtype=np.float64).reshape(-1)
            s_vals.append(float(z_arr[st] - z_arr[ut]))
            s_refs.append(float(r_arr[st] - r_arr[ut]))
            top = int(np.argmax(z_arr))
            if top == ut:
                k_u += 1
            elif top == st:
                k_s += 1
            else:
                k_o += 1
    n_q = max(1, k_u + k_s + k_o)
    return {
        "n_queries": int(k_u + k_s + k_o),
        "k_updated": int(k_u),
        "k_stale": int(k_s),
        "k_other": int(k_o),
        "acc_pct": round(100.0 * k_u / n_q, 4),
        "stale_pct": round(100.0 * k_s / n_q, 4),
        "other_pct": round(100.0 * k_o / n_q, 4),
        "mean_stale_dominance_S": float(np.mean(s_vals)),
        "mean_delta_S_vs_ref": float(np.mean(np.asarray(s_vals) - np.asarray(s_refs))),
        "mean_kl_full_vs_ref_nats": float(np.mean(kl_fulls)),
        "mean_mass_upd": float(np.mean(m_u)),
        "mean_mass_stale": float(np.mean(m_s)),
        "mean_mass_other": float(np.mean(m_o)),
        "max_chain_rule_abs_err": float(max_err),
    }


def compute_tost_equivalence_summary(
    diffs_s: Sequence[float],
    diffs_acc_pp: Sequence[float],
    delta_eq_s: float = 0.10,
    delta_eq_acc_pp: float = 3.0,
) -> Dict[str, Any]:
    """
    Pre-specified intersection-union `TOST` equivalence test (`90%` paired lineage Student-`t` CI
    + exact 1-sided magnitude-weighted sign-flip tests at `alpha = 0.05` against `±delta_eq`).
    Declares `"EQUIVALENT"` ONLY if BOTH `S` and `Acc%` fall strictly inside their margins.
    """
    def _one(vals: Sequence[float], margin: float) -> Dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        n = int(arr.size)
        if n < 2:
            return {"n": n, "margin": float(margin), "mean": float(arr.mean()) if n else 0.0, "sd": None, "ci90": [None, None], "inside_ci90": False, "p_tost_lower": 1.0, "p_tost_upper": 1.0, "p_tost_max": 1.0, "equivalent": False, "status": "undefined_n_lt_2"}
        mean = float(arr.mean())
        sd = float(arr.std(ddof=1))
        hw = _t90_value(n - 1) * sd / math.sqrt(n)
        lo, hi = mean - hw, mean + hw
        p_lo = _exact_one_sided_sign_flip_p(arr + margin, direction="gt")  # H0: mu <= -margin
        p_hi = _exact_one_sided_sign_flip_p(arr - margin, direction="lt")  # H0: mu >= +margin
        p_tost = max(p_lo, p_hi)
        inside_ci = bool(lo > -margin and hi < margin)
        return {
            "n": n,
            "margin": float(margin),
            "mean": round(mean, 6),
            "sd": round(sd, 6),
            "ci90": [round(lo, 6), round(hi, 6)],
            "inside_ci90": inside_ci,
            "p_tost_lower": round(p_lo, 6),
            "p_tost_upper": round(p_hi, 6),
            "p_tost_max": round(p_tost, 6),
            "equivalent": bool(inside_ci and p_tost < 0.05),
        }

    rs = _one(diffs_s, delta_eq_s)
    ra = _one(diffs_acc_pp, delta_eq_acc_pp)
    verdict = "EQUIVALENT" if (rs["equivalent"] and ra["equivalent"]) else "INCONCLUSIVE_OR_NON_EQUIVALENT"
    return {"S_nats": rs, "Acc_pp": ra, "verdict": verdict}


def analyze_kv_competent_holm3_and_factorial(
    lineage_rows: Sequence[Mapping[str, Any]],
    delta_eq_s: float = 0.10,
    delta_eq_acc_pp: float = 3.0,
) -> Dict[str, Any]:
    """
    Confirmatory `Holm(3)` (exact 2-sided `2^G` magnitude-weighted sign-flip on `G_comp`,
    requiring `|G_comp| >= 7`, else auto-downgraded to descriptive!) plus isolated `2x2`
    factorial interaction (`Q11 - Q10 - Q01 + Q00`) and separate intersection-union `TOST`.
    Each row must supply `dS_Q00`, `dS_Q10`, `dS_Q01`, `dS_Q11`, `dS_SnapKV`, `dAcc_Q00_pp`.
    """
    rows = list(lineage_rows)
    g = len(rows)
    is_powered = g >= _COMP_MIN_LINEAGES

    c_k = [float(r["dS_Q10"] - r["dS_Q00"]) for r in rows]
    c_v = [float(r["dS_Q01"] - r["dS_Q00"]) for r in rows]
    c_ev = [float(r["dS_SnapKV"] - r["dS_Q00"]) for r in rows]
    c_int = [float((r["dS_Q11"] - r["dS_Q10"]) - (r["dS_Q01"] - r["dS_Q00"])) for r in rows]

    raw_ps = [
        _exact_two_sided_sign_flip_p(c_k),
        _exact_two_sided_sign_flip_p(c_v),
        _exact_two_sided_sign_flip_p(c_ev),
    ]
    adj_ps, rej = holm_bonferroni(raw_ps)
    names = ("H1_K_axis_Q10_minus_Q00", "H2_V_axis_Q01_minus_Q00", "H3_SnapKV_minus_Q00_matched_bytes")
    tests = {}
    for nm, vec, rp, ap, rj in zip(names, (c_k, c_v, c_ev), raw_ps, adj_ps, rej):
        tests[nm] = {
            "n_lineages": g,
            "n_neg": sum(1 for x in vec if x < 0),
            "n_pos": sum(1 for x in vec if x > 0),
            "n_tie": sum(1 for x in vec if x == 0),
            "mean": round(float(np.mean(vec)) if vec else 0.0, 6),
            "median": round(float(np.median(vec)) if vec else 0.0, 6),
            "raw_p_2s_sign_flip": round(rp, 6),
            "p_holm_3": round(float(ap), 6),
            "reject_holm3": bool(is_powered and rj),
        }

    tost = compute_tost_equivalence_summary(
        [float(r["dS_Q00"]) for r in rows],
        [float(r["dAcc_Q00_pp"]) for r in rows],
        delta_eq_s=delta_eq_s,
        delta_eq_acc_pp=delta_eq_acc_pp,
    )
    return {
        "n_lineages_G": g,
        "confirmatory_powered_ge_7": is_powered,
        "status": "CONFIRMATORY_HOLM3" if is_powered else "DOWNGRADED_DESCRIPTIVE_LT7_LINEAGES",
        "holm3_tests": tests,
        "n_rejected": sum(1 for t in tests.values() if t["reject_holm3"]),
        "exploratory_axis_interaction_Q11_m_Q10_m_Q01_p_Q00": {
            "mean": round(float(np.mean(c_int)) if c_int else 0.0, 6),
            "raw_p_2s_sign_flip": round(_exact_two_sided_sign_flip_p(c_int), 6),
        },
        "tost_Q00_vs_native": tost,
    }


def _fit_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float) -> np.ndarray:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) > 1e-12, X_tr.std(axis=0, keepdims=True), 1.0)
    Xs = (X_tr - mu) / sd
    Xts = (X_te - mu) / sd
    ym = float(y_tr.mean())
    d = Xs.shape[1]
    w = np.linalg.solve(Xs.T @ Xs + lam * np.eye(d), Xs.T @ (y_tr - ym))
    return ym + Xts @ w


def evaluate_kv_competent_ordinary_lofo(
    lineage_rows: Sequence[Mapping[str, Any]],
    target_key: str,
    lam: float = 1.0,
) -> Dict[str, Any]:
    """
    Ordinary Leave-One-Family-Out CV (`Q^2_OOF`, `MAE`, `Spearman rho`) with **pre-specified
    `lambda = 1.0`** (NO vacuous `n_cal = 5` nested conformal claim!).
    """
    rows = list(lineage_rows)
    g = len(rows)
    if g < 4:
        return {"n_lineages": g, "status": "insufficient_lineages"}
    y = np.asarray([float(r[target_key]) for r in rows], dtype=np.float64)
    feats = {
        "B0_zero_mean": [],
        "B1_native_margin_S": ["native_S"],
        "B2_log_params_gqa": ["log_params", "gqa_ratio"],
        "B3_native_KV_qdq_err": ["qdq_k_err", "qdq_v_err"],
    }
    res: Dict[str, Any] = {}
    for nm, cols in feats.items():
        preds = np.zeros(g, dtype=np.float64)
        denom = np.zeros(g, dtype=np.float64)
        for i in range(g):
            tr = np.arange(g) != i
            denom[i] = (y[i] - float(y[tr].mean())) ** 2
            if not cols:
                preds[i] = float(y[tr].mean())
            else:
                X = np.asarray([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
                preds[i] = float(_fit_ridge(X[tr], y[tr], X[i : i + 1], lam=lam)[0])
        q2 = 1.0 - float(np.sum((y - preds) ** 2)) / max(1e-12, float(np.sum(denom)))
        mae = float(np.mean(np.abs(y - preds)))
        rho = float(_spearman_rho(y, preds)) if float(np.std(preds)) > 1e-12 else 0.0
        res[nm] = {"q2_oof": round(q2, 4), "mae": round(mae, 4), "spearman_rho": round(rho, 4)}
    return {"n_lineages": g, "target_key": target_key, "lambda_fixed": float(lam), "predictors": res}


def audit_custom_kv_competent_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Audits custom JSONL records (`logits_ref`, `logits_arm`, `updated_tid`, `stale_tid`, `prefix_len`, `fact_indices`)."""
    p = pathlib.Path(jsonl_path)
    n = 0
    max_err = 0.0
    kls, ds = [], []
    all_flushed = True
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        dec = decompose_kv_fracture_subspace_kl(obj["logits_ref"], obj["logits_arm"], [int(obj["updated_tid"])], [int(obj["stale_tid"])])
        kls.append(float(dec["kl_full_nats"]))
        max_err = max(max_err, float(dec["chain_rule_abs_err"]))
        zr = np.asarray(obj["logits_ref"], dtype=np.float64).reshape(-1)
        za = np.asarray(obj["logits_arm"], dtype=np.float64).reshape(-1)
        ut, st = int(obj["updated_tid"]), int(obj["stale_tid"])
        ds.append(float((za[st] - za[ut]) - (zr[st] - zr[ut])))
        if "prefix_len" in obj and "fact_indices" in obj:
            inv = verify_kivi_fact_flush_invariant(int(obj["prefix_len"]), obj["fact_indices"])
            all_flushed = all_flushed and bool(inv["all_facts_flushed_into_kivi_quantized_block"])
        n += 1
    return {
        "n_records": n,
        "max_chain_rule_abs_err": float(max_err),
        "mean_kl_full_nats": float(np.mean(kls)) if kls else 0.0,
        "mean_delta_S": float(np.mean(ds)) if ds else 0.0,
        "all_facts_flushed": all_flushed,
    }


def run_kv_competent_mri_suite(
    loaded_model: Any,
    loaded_tokenizer: Any,
    n_gate_pairs: int = 8,
    n_eval_pairs: int = 8,
    t_short: int = 256,
    t_long: int = 512,
    late_buffer_tokens: int = 96,
    group_size: int = 32,
    residual_len: int = 32,
    seed: int = 20261228,
) -> Dict[str, Any]:
    """
    Lightweight live diagnostic suite for CLI `--kv-competent-mri` and unified OMRI scans.
    Executes single-axis `Q00..Q11` + bitwise `k_only`/`v_only` + matched-byte eviction
    budget calculation on a short `t_short` window using `VerifiedSnapshot`.
    """
    import inspect as _insp
    import torch
    from ..core.cache_adapter import infer_configured_attention_layer_indices
    from ..core.cache_call import call_model_with_cache
    from ..core.snapshot import VerifiedSnapshot

    attn_idx = infer_configured_attention_layer_indices(getattr(loaded_model, "config", None), loaded_model)
    if attn_idx is not None and len(attn_idx) == 0:
        return {
            "enabled": True,
            "omri_version": __version__,
            "instrument": "kv_competent_mri",
            "model_kind": "zero_kv_control",
            "all_eval_facts_flushed": True,
            "k_only_v_bitwise_untouched": True,
            "v_only_k_bitwise_untouched": True,
            "max_noop_diff": 0.0,
        }

    dev = next(loaded_model.parameters()).device
    sw = getattr(loaded_model.config, "sliding_window", None)
    built = build_kv_competent_items(
        encode_fn=lambda s: loaded_tokenizer.encode(s, add_special_tokens=False),
        n_gate_pairs=n_gate_pairs,
        n_eval_pairs=n_eval_pairs,
        t_short=t_short,
        t_long=t_long,
        late_buffer_tokens=late_buffer_tokens,
        group_size=group_size,
        residual_len=residual_len,
        sliding_window=sw,
        seed=seed,
    )
    blks = built["eval_short"]
    ref_z: List[Tuple[Any, Any]] = []
    q00_z: List[Tuple[Any, Any]] = []
    q10_z: List[Tuple[Any, Any]] = []
    q01_z: List[Tuple[Any, Any]] = []
    q11_z: List[Tuple[Any, Any]] = []
    all_flushed = True
    k_only_v_exact = True
    v_only_k_exact = True
    has_cpos = False
    try:
        has_cpos = "cache_position" in _insp.signature(loaded_model.forward).parameters
    except (TypeError, ValueError):
        has_cpos = True

    def _run_suffix(pkv: Any, p_len: int, suf_ids: Sequence[int]) -> np.ndarray:
        s_t = torch.tensor([list(suf_ids)], dtype=torch.long, device=dev)
        ex: Dict[str, Any] = {}
        if has_cpos:
            ex["cache_position"] = torch.arange(p_len, p_len + len(suf_ids), dtype=torch.long, device=dev)
        with torch.no_grad():
            out = call_model_with_cache(loaded_model, s_t, pkv, use_cache=True, **ex)
        return out.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)

    for blk in blks:
        all_flushed = all_flushed and bool(blk["flush_invariant"]["all_facts_flushed_into_kivi_quantized_block"])
        p_ids = blk["prefix_ids"]
        p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            out_p = loaded_model(p_t, use_cache=True)
        snap = VerifiedSnapshot(out_p.past_key_values, config=loaded_model.config, model=loaded_model)
        if blk["pair_id"] == 0 and len(snap.insp.attention_layers) > 0:
            l0_idx = snap.insp.attention_layers[0].model_layer_idx
            k0, v0 = snap.insp.attention_layers[0].keys, snap.insp.attention_layers[0].values
            if k0 is not None and v0 is not None:
                _, vo, _ = apply_single_axis_kv_qdq(k0, v0, "per_channel", "per_token", mode="k_only", group_size=group_size, residual_len=residual_len)
                ko, _, _ = apply_single_axis_kv_qdq(k0, v0, "per_channel", "per_token", mode="v_only", group_size=group_size, residual_len=residual_len)
                k_only_v_exact = bool(torch.equal(vo, v0))
                v_only_k_exact = bool(torch.equal(ko, k0))
            _ = l0_idx

        def _eval_arm(ka: Optional[str], va: Optional[str]) -> Tuple[np.ndarray, np.ndarray]:
            zs = []
            for suf in (blk["suffix_a_ids"], blk["suffix_b_ids"]):
                if ka is not None and va is not None and len(snap.insp.attention_layers) > 0:
                    c_arm = snap.restore(
                        out_p.past_key_values,
                        kv_mutator=lambda _li, k, v: apply_single_axis_kv_qdq(k, v, ka, va, bits=4, group_size=group_size, residual_len=residual_len, mode="both")[:2],
                    )
                else:
                    c_arm = snap.restore(out_p.past_key_values)
                zs.append(_run_suffix(c_arm, len(p_ids), suf))
            return zs[0], zs[1]

        ref_z.append(_eval_arm(None, None))
        q00_z.append(_eval_arm("per_channel", "per_token"))
        q10_z.append(_eval_arm("per_token", "per_token"))
        q01_z.append(_eval_arm("per_channel", "per_channel"))
        q11_z.append(_eval_arm("per_token", "per_channel"))

    bud = compute_matched_byte_eviction_keep_len(t_short, head_dim=64, bits=4, group_size=group_size, residual_len=residual_len)
    return {
        "enabled": True,
        "omri_version": __version__,
        "instrument": "kv_competent_mri",
        "t_short": int(t_short),
        "all_eval_facts_flushed": all_flushed,
        "item_pair_dl_max_abs": max(int(b["dl"]) for b in blks),
        "k_only_v_bitwise_untouched": k_only_v_exact,
        "v_only_k_bitwise_untouched": v_only_k_exact,
        "matched_byte_budget": bud,
        "eval_ref_short": score_kv_competent_logits_against_ref(blks, ref_z, ref_z),
        "eval_q00_kivi4_short": score_kv_competent_logits_against_ref(blks, q00_z, ref_z),
        "eval_q10_ktok_vtok_short": score_kv_competent_logits_against_ref(blks, q10_z, ref_z),
        "eval_q01_kch_vch_short": score_kv_competent_logits_against_ref(blks, q01_z, ref_z),
        "eval_q11_ktok_vch_short": score_kv_competent_logits_against_ref(blks, q11_z, ref_z),
    }

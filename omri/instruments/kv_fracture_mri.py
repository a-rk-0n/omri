# SPDX-License-Identifier: Apache-2.0
"""
OMRI-KVCACHE-FRACTURE (`Live KV-Cache vs. Weight Quantization Under State Revision MRI`
— `omri.instruments.kv_fracture_mri`, Preprint #12 / `OMRI v1.1.7`).

Pure-NumPy, zero-external-database, zero-`LLM-as-a-Judge` causal tomography testing
whether live attention KV-cache quantization (`KIVI g=32, r=32`, `INT4` confirmatory;
`INT2`, `INT8`, wrong-axis `K`, and recurrent-state quantization exploratory) interacts
with weight quantization (`NF4 g=64`) on exact two-stage state-revision prompts:

  1. `Theorem 1 (Exact FP64 Disjoint Revision Subspace KL Chain Rule)`:
     `decompose_kv_fracture_subspace_kl` partitions `V = V_updated u V_stale u V_other`
     (strictly disjoint single-token IDs, zero top-k truncation, zero epsilon smoothing)
     and computes exact FP64 log-sum-exp conservation
     `KL(P || Q) == KL(pi_P || pi_Q) + sum_g pi_P(g) * KL(P(.|g) || Q(.|g))` (<= 1e-13 nats).
  2. `KIVI Flush Invariant (verify_kivi_fact_flush_invariant)`:
     For `t_quant = g * floor((T_p - r) / g)`, asserts `max_fact_idx < t_quant` (zero fact
     tokens left inside the unquantized FP16/FP32 rolling residual tail `r_keep <= r+g-1`).
     Requires `>= r + g = 64` neutral buffer tokens after the latest fact token (`96` short
     lag / `224` long lag in the frozen Preprint #12 design, keeping `T_p <= 448` inside
     sliding-window models such as `gemma-3-1b-pt`).
  3. Symmetric Two-Record `Hamming == 1`, `dL == 0` Selector Pairs (ZERO Padding):
     Each prefix binds two keys with swapped value roles:
       - `key_A: old=v0 -> new=v1` (stale `v0`, updated `v1`)
       - `key_B: old=v1 -> new=v0` (stale `v1`, updated `v0`)
     Both minimal-pair queries share the EXACT SAME quantized prefix KV cache and differ
     only at the single-token query selector (`key_A` vs `key_B`), eliminating prior-token
     frequency bias and preserving exact multiset equality outside the patched position.
     A separate `cal`-split `Hamming == 1` history-value patch (`v1 -> v2`) yields strictly
     independent native-cache KL predictors for `LOFO-CV`.
  4. Stratified Orthogonal `2^3` Yates Cube (`A: KV INT4 vs Native x B: Long vs Short
     Flushed Lag x C: Weight NF4 vs Native`):
     Reports exact strata `G_kv` (pure KV Transformers), `G_kv+hyb` (all attention-bearing),
     `G_hyb` (hybrid SSM+Attn descriptive), and `G_0kv` (exact `0.0`-drift KV no-op gate),
     never pooling `0`-KV models into a naive KV-effect denominator!
  5. `LOFO-CV` + True Nested Split-Conformal (`evaluate_kv_fracture_lofo_nested_conformal`):
     Pre-registers finite-sample `alpha = 0.20` (`80%` nominal) when `n_cal = 5`
     (`ceil(6 * 0.80) = 5 <= 5`, whereas `alpha = 0.10` yields vacuous `rank = 6 > 5`!).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.stats import holm_bonferroni, sign_flip_pvalue
from .factorial_anova import _paired_contrast_with_raw_p, compute_yates_2x2x2_factorial_anova
from .rag_kag_mri import _assert_exact_single_token_patch, _build_multi_context_single_token_pool
from .task_kernel import _spearman_rho

YATES_KV_FRACTURE_FACTOR_NAMES: Tuple[str, str, str] = (
    "A_KV_KIVI_INT4_vs_Native",
    "B_Long_Flushed_Lag_vs_Short_Flushed_Lag",
    "C_Weight_NF4_g64_vs_Native",
)

_KEY_POOL_CAL: Tuple[str, ...] = (
    "Alpha", "Bravo", "Delta", "Echo", "Golf", "Hotel", "India", "Mike",
    "Mark", "Paul", "John", "Alex", "Lisa", "Anna", "Sara", "Kate",
    "Adam", "Eric", "Jack", "Luke", "Ryan", "Nick", "Dan", "Ben",
    "Tom", "Sam", "Tim", "Jim", "Bob", "Joe", "Max", "Leo",
    "Amy", "Kim", "Lee", "Mary", "Jane", "Rose", "City", "Park",
    "Road", "Hill", "Tree", "Boat", "Room", "Door", "Book", "Team",
)
_KEY_POOL_EVAL: Tuple[str, ...] = (
    "Oscar", "Victor", "Atlas", "East", "West", "North", "South", "Lake",
    "Bank", "Home", "Work", "Open", "Plan", "Unit", "Case", "Item",
    "Node", "Code", "Name", "Word", "Time", "Date", "Year", "Week",
    "Day", "Ship", "Car", "Bus", "Map", "Box", "Bag", "Cup",
    "Hat", "Pen", "Dog", "Cat", "Sun", "Sky", "Sea", "Air",
    "Oil", "Gas", "Food", "Hand", "Head", "Wall", "Roof", "Gate",
)
_VALUE_POOL: Tuple[str, ...] = (
    "Red", "Blue", "Green", "Gold", "Silver", "Black", "White", "Brown",
    "Gray", "Pink", "Stone", "Wood", "Glass", "Salt", "Milk", "Night",
    "Noon", "Water", "Snow", "Ice", "Fire", "Wind", "Rain", "Sand",
    "Iron", "Star", "Moon", "Leaf", "Bell", "Ring", "King", "Port",
)


def _logsumexp_fp64(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def _log_softmax_fp64(logits: Any) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    if z.size == 0 or not np.all(np.isfinite(z)):
        raise ValueError("Logits must be non-empty finite 1-D values")
    return z - _logsumexp_fp64(z)


def compute_kivi_quantized_prefix_len(
    prefix_len: int,
    group_size: int = 32,
    residual_len: int = 32,
) -> Tuple[int, int]:
    """Returns `(t_quant, r_keep)` matching `quantize_dequantize_kivi_streaming` exactly."""
    if prefix_len <= 0:
        return 0, 0
    if group_size <= 0 or residual_len < 0:
        raise ValueError("group_size must be > 0 and residual_len must be >= 0")
    if prefix_len <= residual_len:
        return 0, int(prefix_len)
    n_groups = max(0, (int(prefix_len) - int(residual_len)) // int(group_size))
    t_quant = n_groups * int(group_size)
    return t_quant, int(prefix_len) - t_quant


def verify_kivi_fact_flush_invariant(
    prefix_len: int,
    fact_token_indices: Sequence[int],
    group_size: int = 32,
    residual_len: int = 32,
    sliding_window: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Hard check that EVERY fact token (`Val_stale`, `Val_updated`) in a prefix of length
    `prefix_len` lies strictly inside KIVI's quantized region `[0, t_quant)` (zero leakage
    into the FP16/FP32 rolling residual tail `r_keep`) AND remains resident inside any
    configured `sliding_window`.
    """
    if not fact_token_indices:
        raise ValueError("fact_token_indices must be non-empty")
    t_quant, r_keep = compute_kivi_quantized_prefix_len(prefix_len, group_size=group_size, residual_len=residual_len)
    max_idx = max(int(i) for i in fact_token_indices)
    min_idx = min(int(i) for i in fact_token_indices)
    if min_idx < 0 or max_idx >= prefix_len:
        raise ValueError(f"Fact index out of bounds [0, {prefix_len}): min={min_idx}, max={max_idx}")
    all_flushed = bool(max_idx < t_quant)
    n_unflushed = sum(1 for i in fact_token_indices if int(i) >= t_quant)
    swa_resident = True if (sliding_window is None or int(sliding_window) <= 0) else bool(prefix_len <= int(sliding_window))
    return {
        "prefix_len": int(prefix_len),
        "t_quant": int(t_quant),
        "r_keep": int(r_keep),
        "min_fact_idx": int(min_idx),
        "max_fact_idx": int(max_idx),
        "margin_to_residual_tokens": int(t_quant - 1 - max_idx),
        "n_fact_tokens_checked": len(fact_token_indices),
        "n_fact_tokens_unflushed": int(n_unflushed),
        "all_facts_flushed_into_kivi_quantized_block": all_flushed,
        "sliding_window": int(sliding_window) if (sliding_window is not None and int(sliding_window) > 0) else None,
        "all_facts_swa_resident": swa_resident,
    }


def decompose_kv_fracture_subspace_kl(
    logits_p: Any,
    logits_q: Any,
    updated_tids: Sequence[int],
    stale_tids: Sequence[int],
) -> Dict[str, float]:
    """
    Theorem 1 (`OMRI-KVCACHE-FRACTURE`): Exact FP64 Kullback-Cover-Thomas chain-rule
    partition across strictly disjoint vocabulary subspaces `V = V_updated u V_stale u V_other`
    (zero top-k truncation, zero epsilon smoothing):

      `KL(P || Q) == KL(pi_P || pi_Q) + pi_P(upd)*KL(P|_upd || Q|_upd)`
                                    `+ pi_P(stale)*KL(P|_stale || Q|_stale)`
                                    `+ pi_P(o)*KL(P|_o || Q|_o)`
    """
    log_p = _log_softmax_fp64(logits_p)
    log_q = _log_softmax_fp64(logits_q)
    if log_p.shape != log_q.shape:
        raise ValueError(f"Logit shape mismatch: {log_p.shape} vs {log_q.shape}")
    vocab = int(log_p.shape[0])
    u_set = sorted({int(t) for t in updated_tids})
    s_set = sorted({int(t) for t in stale_tids})
    if not u_set or not s_set:
        raise ValueError("updated_tids and stale_tids must be non-empty")
    overlap = set(u_set) & set(s_set)
    if overlap:
        raise ValueError(f"Subspaces must be disjoint! Overlap: {sorted(overlap)}")
    if any(t < 0 or t >= vocab for t in u_set + s_set):
        raise ValueError("Subspace token ID out of vocabulary range")

    mask_u = np.zeros(vocab, dtype=bool)
    mask_s = np.zeros(vocab, dtype=bool)
    mask_u[u_set] = True
    mask_s[s_set] = True
    mask_o = ~(mask_u | mask_s)
    if not np.any(mask_o):
        raise ValueError("Complement subspace V_other cannot be empty")

    p = np.exp(log_p)
    kl_full = float(np.sum(p * (log_p - log_q)))

    kl_coarse = 0.0
    kl_within_w: Dict[str, float] = {}
    masses_p: Dict[str, float] = {}
    masses_q: Dict[str, float] = {}
    for name, mk in (("upd", mask_u), ("stale", mask_s), ("o", mask_o)):
        lps = _logsumexp_fp64(log_p[mk])
        lqs = _logsumexp_fp64(log_q[mk])
        mp = math.exp(lps)
        mq = math.exp(lqs)
        masses_p[name] = mp
        masses_q[name] = mq
        kl_coarse += mp * (lps - lqs)
        lp_c = log_p[mk] - lps
        lq_c = log_q[mk] - lqs
        p_c = np.exp(lp_c)
        kc = float(np.sum(p_c * (lp_c - lq_c)))
        kl_within_w[name] = mp * kc

    kl_rec = kl_coarse + kl_within_w["upd"] + kl_within_w["stale"] + kl_within_w["o"]
    chain_err = abs(kl_full - kl_rec)

    def _bern_kl(pb: float, qb: float) -> float:
        p0 = min(max(pb, 1e-300), 1.0 - 1e-16)
        q0 = min(max(qb, 1e-300), 1.0 - 1e-16)
        return p0 * math.log(p0 / q0) + (1.0 - p0) * math.log((1.0 - p0) / (1.0 - q0))

    return {
        "kl_full_nats": kl_full,
        "kl_reconstructed_nats": kl_rec,
        "chain_rule_abs_err": chain_err,
        "kl_coarse_3way_nats": kl_coarse,
        "mass_p_upd": masses_p["upd"],
        "mass_p_stale": masses_p["stale"],
        "mass_p_other": masses_p["o"],
        "mass_q_upd": masses_q["upd"],
        "mass_q_stale": masses_q["stale"],
        "mass_q_other": masses_q["o"],
        "kl_within_upd_weighted_nats": kl_within_w["upd"],
        "kl_within_stale_weighted_nats": kl_within_w["stale"],
        "kl_within_other_weighted_nats": kl_within_w["o"],
        "target_block_kl_upd_nats": kl_within_w["upd"] + _bern_kl(masses_p["upd"], masses_q["upd"]),
        "target_block_kl_stale_nats": kl_within_w["stale"] + _bern_kl(masses_p["stale"], masses_q["stale"]),
        "delta_mass_upd": masses_q["upd"] - masses_p["upd"],
        "delta_mass_stale": masses_q["stale"] - masses_p["stale"],
        "delta_mass_other": masses_q["o"] - masses_p["o"],
    }


def _select_single_token_keys(
    encode_fn: Callable[[str], List[int]],
    candidates: Sequence[str],
    need: int,
    prefix: str = "Query:",
    suffix: str = " ->",
) -> List[str]:
    """Selects keys whose leading-space form ` <w>` tokenizes to EXACTLY 1 identical token across all prompt contexts."""
    ok: List[str] = []
    seen_tids: set[int] = set()
    ctxs = [
        (prefix, suffix),
        ("State", ": Red\n"),
        ("Update", ": Blue\n"),
    ]
    for w in candidates:
        tids_here: List[int] = []
        good = True
        for pre, suf in ctxs:
            b = encode_fn(pre + suf)
            f = encode_fn(pre + " " + w + suf)
            if len(f) != len(b) + 1:
                good = False
                break
            ins_idx = 0
            while ins_idx < len(b) and b[ins_idx] == f[ins_idx]:
                ins_idx += 1
            if f[:ins_idx] + f[ins_idx + 1 :] != b:
                good = False
                break
            tids_here.append(int(f[ins_idx]))
        if not good or len(set(tids_here)) != 1:
            continue
        tid = tids_here[0]
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        ok.append(w)
        if len(ok) >= need:
            return ok
    if len(ok) < need:
        raise ValueError(f"Tokenizer yielded only {len(ok)}/{need} context-invariant single-token keys")
    return ok


def _build_neutral_buffer(
    encode_fn: Callable[[str], List[int]],
    target_tokens: int,
    base_prefix_text: str,
) -> str:
    """
    Appends neutral telemetry filler (`Log: ok. ok. ...\n`) WITHOUT a double newline
    so BPE tokenizers never merge `\\n\\n` across the `body_facts`/`buffer` boundary.
    """
    unit = " ok."
    base_ids = encode_fn(base_prefix_text + "Log:")
    n_rep = 0
    buf = "Log:"
    while True:
        cur_len = len(encode_fn(base_prefix_text + buf + "\n")) - len(base_ids)
        if cur_len >= target_tokens:
            return buf + "\n"
        step = max(1, (target_tokens - cur_len) // 2)
        n_rep += step
        buf = "Log:" + (unit * n_rep)
        if n_rep > 4000:
            raise ValueError("Failed to reach neutral buffer length target")


def _find_subseq_positions(haystack: Sequence[int], needle: int) -> List[int]:
    return [i for i, t in enumerate(haystack) if int(t) == int(needle)]


def build_kv_fracture_items(
    encode_fn: Callable[[str], List[int]],
    n_cal_blocks: int = 8,
    n_eval_blocks: int = 16,
    short_lag_target_tokens: int = 96,
    long_lag_target_tokens: int = 224,
    group_size: int = 32,
    residual_len: int = 32,
    seed: int = 20261224,
) -> Dict[str, Any]:
    """
    Builds exact two-stage state-revision prompts with:
      - `Hamming == 1`, `dL == 0` selector pairs (`Query: <key_A> ->` vs `Query: <key_B> ->`)
        sharing the EXACT SAME quantized prefix KV cache!
      - Balanced record order (`AB` vs `BA`) and swapped value roles (`(v0->v1, v1->v0)`).
      - Verified KIVI flush: `all_facts_flushed_into_kivi_quantized_block == True` for BOTH
        `short_lag` (`>= 96` neutral tokens) and `long_lag` (`>= 224` neutral tokens).
      - Separate `cal`-split `Hamming == 1` history-update patch (`v1 -> v2`) for leak-free
        native-cache `LOFO-CV` predictors.
    """
    rng = np.random.default_rng(seed)
    val_pool, val_tids = _build_multi_context_single_token_pool(
        encode_fn,
        [("Old Alpha", ":"), ("New Alpha", ":"), ("Query: Alpha ->", ""), ("State Alpha", ":")],
        ["\n", " ", ".", ""],
        _VALUE_POOL,
        need_m=8,
    )
    if len(val_pool) < 8:
        raise ValueError(f"Need >= 8 context-invariant single-token values, got {len(val_pool)}")
    val_to_tid = dict(zip(val_pool, val_tids))
    # Verify single-token keys in exact prompt template positions
    keys_cal = _select_single_token_keys(encode_fn, _KEY_POOL_CAL, need=8)
    keys_eval = _select_single_token_keys(encode_fn, _KEY_POOL_EVAL, need=8)

    def _build_prefix_and_suffixes(
        k_a: str,
        k_b: str,
        v0: str,
        v1: str,
        lag_tokens: int,
        order_ab: bool,
        v_a_patch: Optional[str] = None,
    ) -> Dict[str, Any]:
        t1_line_a = f"State {k_a}: {v0}\n"
        t1_line_b = f"State {k_b}: {v1}\n"
        t2_line_a = f"Update {k_a}: {v_a_patch if v_a_patch is not None else v1}\n"
        t2_line_b = f"Update {k_b}: {v0}\n"
        header = "Ledger:\n"
        if order_ab:
            body_facts = header + t1_line_a + t1_line_b + t2_line_a + t2_line_b
        else:
            body_facts = header + t1_line_b + t1_line_a + t2_line_b + t2_line_a
        buf = _build_neutral_buffer(encode_fn, lag_tokens, body_facts)
        # Ensure prefix ends strictly on an exact token boundary `prefix_ids + suffix_ids`
        prefix_text = body_facts + buf
        suf_a = f"Query: {k_a} ->"
        suf_b = f"Query: {k_b} ->"
        full_a = prefix_text + suf_a
        full_b = prefix_text + suf_b
        pid = encode_fn(prefix_text)
        fa_ids = encode_fn(full_a)
        fb_ids = encode_fn(full_b)
        sa_ids = fa_ids[len(pid) :]
        sb_ids = fb_ids[len(pid) :]

        # Strict boundary & Hamming==1, dL==0 check on complete tokenized prompts
        assert fa_ids[: len(pid)] == pid and fb_ids[: len(pid)] == pid, "BPE boundary split across prefix/suffix!"
        assert len(fa_ids) == len(fb_ids), f"dL != 0: {len(fa_ids)} vs {len(fb_ids)}"
        diffs = [i for i in range(len(fa_ids)) if fa_ids[i] != fb_ids[i]]
        assert len(diffs) == 1 and diffs[0] >= len(pid), f"Expected 1 suffix diff, got {diffs} (len_pref={len(pid)})"
        # Token multiset equality outside the single patched query selector position
        from collections import Counter
        pos = diffs[0]
        assert Counter(fa_ids[:pos] + fa_ids[pos + 1 :]) == Counter(fb_ids[:pos] + fb_ids[pos + 1 :])

        # Locate exact fact value token indices inside `pid` (both v0 and v1 appear twice in the 4-line facts header)
        fact_end_ids = encode_fn(body_facts)
        assert pid[: len(fact_end_ids)] == fact_end_ids, "BPE merge crossed body_facts/buffer boundary!"
        v0_tid, v1_tid = val_to_tid[v0], val_to_tid[v1]
        v_check_tid = val_to_tid[v_a_patch] if v_a_patch is not None else v1_tid
        fact_val_positions = [
            i for i, t in enumerate(fact_end_ids) if int(t) in (v0_tid, v1_tid, v_check_tid)
        ]
        assert len(fact_val_positions) >= 4, f"Expected >=4 value token hits in facts, got {fact_val_positions}"
        # Also include the entire facts header span end for conservative flush guarantee
        fact_span_end = len(fact_end_ids) - 1
        flush = verify_kivi_fact_flush_invariant(
            prefix_len=len(pid),
            fact_token_indices=fact_val_positions + [fact_span_end],
            group_size=group_size,
            residual_len=residual_len,
        )
        assert flush["all_facts_flushed_into_kivi_quantized_block"], f"Flush invariant failed: {flush}"
        return {
            "prefix_text": prefix_text,
            "prefix_ids": [int(x) for x in pid],
            "suffix_a_text": suf_a,
            "suffix_b_text": suf_b,
            "suffix_a_ids": [int(x) for x in sa_ids],
            "suffix_b_ids": [int(x) for x in sb_ids],
            "full_a_ids": [int(x) for x in fa_ids],
            "full_b_ids": [int(x) for x in fb_ids],
            "patched_pos": int(pos),
            "fact_val_positions": fact_val_positions,
            "fact_span_end": int(fact_span_end),
            "flush_check": flush,
        }

    eval_blocks: List[Dict[str, Any]] = []
    max_dl = 0
    for bi in range(n_eval_blocks):
        ki = rng.choice(keys_eval, size=2, replace=False)
        vi = rng.choice(val_pool, size=2, replace=False)
        k_a, k_b = str(ki[0]), str(ki[1])
        v0, v1 = str(vi[0]), str(vi[1])
        order_ab = (bi % 2 == 0)
        sh = _build_prefix_and_suffixes(k_a, k_b, v0, v1, short_lag_target_tokens, order_ab)
        lg = _build_prefix_and_suffixes(k_a, k_b, v0, v1, long_lag_target_tokens, order_ab)
        max_dl = max(max_dl, abs(len(sh["full_a_ids"]) - len(sh["full_b_ids"])), abs(len(lg["full_a_ids"]) - len(lg["full_b_ids"])))
        eval_blocks.append({
            "block_id": bi,
            "key_a": k_a,
            "key_b": k_b,
            "v0": v0,
            "v1": v1,
            "v0_tid": int(val_to_tid[v0]),
            "v1_tid": int(val_to_tid[v1]),
            # For Query A: updated = v1, stale = v0. For Query B: updated = v0, stale = v1.
            "a_updated_tid": int(val_to_tid[v1]),
            "a_stale_tid": int(val_to_tid[v0]),
            "b_updated_tid": int(val_to_tid[v0]),
            "b_stale_tid": int(val_to_tid[v1]),
            "order_ab": order_ab,
            "short_lag": sh,
            "long_lag": lg,
        })

    cal_blocks: List[Dict[str, Any]] = []
    for bi in range(n_cal_blocks):
        ki = rng.choice(keys_cal, size=2, replace=False)
        vi = rng.choice(val_pool, size=3, replace=False)
        k_a, k_b = str(ki[0]), str(ki[1])
        v0, v1, v2 = str(vi[0]), str(vi[1]), str(vi[2])
        order_ab = (bi % 2 == 0)
        base_c = _build_prefix_and_suffixes(k_a, k_b, v0, v1, short_lag_target_tokens, order_ab, v_a_patch=None)
        pat_c = _build_prefix_and_suffixes(k_a, k_b, v0, v1, short_lag_target_tokens, order_ab, v_a_patch=v2)
        # Verify exact Hamming==1, dL==0 between base_c.full_a_ids and pat_c.full_a_ids
        assert len(base_c["full_a_ids"]) == len(pat_c["full_a_ids"])
        cdiffs = [i for i in range(len(base_c["full_a_ids"])) if base_c["full_a_ids"][i] != pat_c["full_a_ids"][i]]
        assert len(cdiffs) == 1, f"Cal patch expected Hamming==1, got {cdiffs}"
        cal_blocks.append({
            "block_id": bi,
            "key_a": k_a,
            "key_b": k_b,
            "v0": v0,
            "v1": v1,
            "v2": v2,
            "a_updated_tid": int(val_to_tid[v1]),
            "a_stale_tid": int(val_to_tid[v0]),
            "a_patch_tid": int(val_to_tid[v2]),
            "base": base_c,
            "patched": pat_c,
            "cal_patch_pos": int(cdiffs[0]),
        })

    sh_lens = [len(b["short_lag"]["prefix_ids"]) for b in eval_blocks]
    lg_lens = [len(b["long_lag"]["prefix_ids"]) for b in eval_blocks]
    return {
        "n_cal_blocks": int(n_cal_blocks),
        "n_eval_blocks": int(n_eval_blocks),
        "value_pool": list(val_pool),
        "value_tids": [int(t) for t in val_tids],
        "keys_cal": list(keys_cal),
        "keys_eval": list(keys_eval),
        "eval_blocks": eval_blocks,
        "cal_blocks": cal_blocks,
        "item_pair_dl_max_abs": int(max_dl),
        "short_prefix_tokens_min_max": [min(sh_lens), max(sh_lens)],
        "long_prefix_tokens_min_max": [min(lg_lens), max(lg_lens)],
        "all_eval_facts_flushed": True,
    }


def score_kv_fracture_logits_against_ref(
    eval_blocks: Sequence[Mapping[str, Any]],
    logits_arm: Sequence[Any],
    logits_ref: Sequence[Any],
    all_value_tids: Sequence[int],
    lag_key: str = "short_lag",
) -> Dict[str, Any]:
    """
    Scores `2 * n_eval_blocks` deterministic query readouts (`A, B` per block) in FP64:
      - Primary endpoint `stale_dominance_S = log P(V_stale) - log P(V_updated)`
        (exact binary log-odds per item using disjoint single-token `{upd_tid}` vs `{stale_tid}`!).
      - Also reports exact unrestricted full-vocab `k/N` counts (`updated`, `stale`, `other`),
        mean subspace masses, and Theorem 1 FP64 KL chain rule vs `logits_ref`.
    """
    if len(logits_arm) != 2 * len(eval_blocks) or len(logits_ref) != 2 * len(eval_blocks):
        raise ValueError("Expected exactly 2 logit vectors (query A, query B) per eval block")
    n_items = 2 * len(eval_blocks)
    val_set = set(int(t) for t in all_value_tids)
    k_upd = 0
    k_stale = 0
    k_other_val = 0
    k_unres_other = 0
    s_list: List[float] = []
    m_upd_l: List[float] = []
    m_stale_l: List[float] = []
    m_other_l: List[float] = []
    kl_full_l: List[float] = []
    kl_upd_l: List[float] = []
    kl_stale_l: List[float] = []
    chain_errs: List[float] = []

    for bi, blk in enumerate(eval_blocks):
        pairs = (
            (int(blk["a_updated_tid"]), int(blk["a_stale_tid"]), logits_arm[2 * bi], logits_ref[2 * bi]),
            (int(blk["b_updated_tid"]), int(blk["b_stale_tid"]), logits_arm[2 * bi + 1], logits_ref[2 * bi + 1]),
        )
        for upd_tid, stale_tid, za, zr in pairs:
            lp = _log_softmax_fp64(za)
            dec = decompose_kv_fracture_subspace_kl(zr, za, [upd_tid], [stale_tid])
            s_val = float(lp[stale_tid] - lp[upd_tid])
            s_list.append(s_val)
            m_upd_l.append(float(dec["mass_q_upd"]))
            m_stale_l.append(float(dec["mass_q_stale"]))
            m_other_l.append(float(dec["mass_q_other"]))
            kl_full_l.append(float(dec["kl_full_nats"]))
            kl_upd_l.append(float(dec["target_block_kl_upd_nats"]))
            kl_stale_l.append(float(dec["target_block_kl_stale_nats"]))
            chain_errs.append(float(dec["chain_rule_abs_err"]))
            top_tid = int(np.argmax(lp))
            if top_tid == upd_tid:
                k_upd += 1
            elif top_tid == stale_tid:
                k_stale += 1
            elif top_tid in val_set:
                k_other_val += 1
            else:
                k_unres_other += 1

    return {
        "lag_key": lag_key,
        "n_items": int(n_items),
        "k_updated": int(k_upd),
        "k_stale": int(k_stale),
        "k_other_value": int(k_other_val),
        "k_unres_other": int(k_unres_other),
        "updated_acc_pct": round(100.0 * k_upd / float(n_items), 4),
        "rev_err_pct": round(100.0 * (n_items - k_upd) / float(n_items), 4),
        "stale_rate_pct": round(100.0 * k_stale / float(n_items), 4),
        "unres_other_pct": round(100.0 * k_unres_other / float(n_items), 4),
        "mean_stale_dominance_S": round(float(np.mean(s_list)), 6),
        "mean_mass_upd": round(float(np.mean(m_upd_l)), 6),
        "mean_mass_stale": round(float(np.mean(m_stale_l)), 6),
        "mean_mass_other": round(float(np.mean(m_other_l)), 6),
        "mean_kl_full_vs_ref_nats": round(float(np.mean(kl_full_l)), 6),
        "mean_target_block_kl_upd_nats": round(float(np.mean(kl_upd_l)), 6),
        "mean_target_block_kl_stale_nats": round(float(np.mean(kl_stale_l)), 6),
        "max_chain_rule_abs_err": float(f"{max(chain_errs):.3e}"),
    }


def _aggregate_family_cells(
    models: Sequence[Mapping[str, Any]],
    metric_fn: Callable[[Mapping[str, Any], str], float],
) -> Tuple[List[str], Dict[str, List[float]]]:
    fams = sorted({str(m["family_id"]) for m in models})
    out: Dict[str, List[float]] = {}
    for code in ("000", "100", "010", "001", "110", "101", "011", "111"):
        out[code] = [float(np.mean([metric_fn(m, code) for m in models if m["family_id"] == fid])) for fid in fams]
    return fams, out


def analyze_kv_fracture_yates_2x2x2_stratum(
    per_model_records: Sequence[Mapping[str, Any]],
    stratum_label: str = "G_kv",
) -> Dict[str, Any]:
    """
    Family-clustered `2^3` Yates ANOVA across a single declared architecture stratum
    (`A: KIVI-INT4 vs Native x B: Long vs Short Flushed Lag x C: Weight NF4 vs Native`).
    """
    models = list(per_model_records)
    if not models:
        return {"stratum_label": stratum_label, "n_models": 0, "n_families_G": 0}

    def _cell(m: Mapping[str, Any], code: str) -> Mapping[str, Any]:
        # code[0] = A (KV INT4), code[1] = B (Long Lag), code[2] = C (Weight NF4)
        arm = (
            ("nf4_" if code[2] == "1" else "fp16_")
            + ("kivi4_" if code[0] == "1" else "kvfp16_")
            + ("long" if code[1] == "1" else "short")
        )
        return m["cells"][arm]

    fams, s_cube = _aggregate_family_cells(models, lambda m, c: float(_cell(m, c)["mean_stale_dominance_S"]))
    _, err_cube = _aggregate_family_cells(models, lambda m, c: float(_cell(m, c)["rev_err_pct"]))
    _, oth_cube = _aggregate_family_cells(models, lambda m, c: float(_cell(m, c)["unres_other_pct"]))
    _, kl_cube = _aggregate_family_cells(models, lambda m, c: float(_cell(m, c)["mean_kl_full_vs_ref_nats"]))

    # Direct Difference-in-Differences (= 2x Yates interaction effect!)
    def _mean_cell_s(c: str) -> np.ndarray:
        return np.asarray(s_cube[c], dtype=np.float64)

    h1_a = 0.25 * (
        (_mean_cell_s("100") - _mean_cell_s("000"))
        + (_mean_cell_s("110") - _mean_cell_s("010"))
        + (_mean_cell_s("101") - _mean_cell_s("001"))
        + (_mean_cell_s("111") - _mean_cell_s("011"))
    )
    h2_ab_did = 0.5 * (
        ((_mean_cell_s("110") - _mean_cell_s("010")) - (_mean_cell_s("100") - _mean_cell_s("000")))
        + ((_mean_cell_s("111") - _mean_cell_s("011")) - (_mean_cell_s("101") - _mean_cell_s("001")))
    )
    h3_ac_did = 0.5 * (
        ((_mean_cell_s("101") - _mean_cell_s("001")) - (_mean_cell_s("100") - _mean_cell_s("000")))
        + ((_mean_cell_s("111") - _mean_cell_s("011")) - (_mean_cell_s("110") - _mean_cell_s("010")))
    )

    def _dir_summary(vals: np.ndarray) -> Dict[str, Any]:
        vl = [float(x) for x in vals]
        n_pos = sum(1 for v in vl if v > 0.0)
        n_neg = sum(1 for v in vl if v < 0.0)
        n_tie = sum(1 for v in vl if v == 0.0)
        p_two = float(sign_flip_pvalue(vl)) if (n_pos + n_neg) > 0 else 1.0
        # Exact one-sided sign-flip p-value for pre-registered positive direction (> 0)
        nz = [v for v in vl if v != 0.0]
        if not nz:
            p_one = 1.0
        else:
            # Exact enumeration up to 2^16
            obs = sum(nz)
            n_nz = len(nz)
            hits = 0
            tot = 1 << n_nz
            for mask in range(tot):
                sm = sum(nz[i] if (mask & (1 << i)) else -nz[i] for i in range(n_nz))
                if sm >= obs - 1e-15:
                    hits += 1
            p_one = hits / float(tot)
        return {
            "n_families_G": len(vl),
            "n_neg": int(n_neg),
            "n_pos": int(n_pos),
            "n_tie": int(n_tie),
            "mean": round(float(np.mean(vl)), 6),
            "median": round(float(np.median(vl)), 6),
            "min": round(float(np.min(vl)), 6),
            "max": round(float(np.max(vl)), 6),
            "raw_sign_flip_p_one_sided_pos": float(f"{p_one:.12g}"),
            "raw_sign_flip_p_two_sided": float(f"{p_two:.12g}"),
        }

    return {
        "stratum_label": stratum_label,
        "n_models": len(models),
        "n_families_G": len(fams),
        "families": fams,
        "directional_hypotheses_on_S": {
            "H1_A_INT4_increases_S_stale": _dir_summary(h1_a),
            "H2_AxB_long_lag_amplifies_INT4_DiD": _dir_summary(h2_ab_did),
            "H3_AxC_NF4_amplifies_INT4_DiD": _dir_summary(h3_ac_did),
        },
        "yates_stale_dominance_S_anova": compute_yates_2x2x2_factorial_anova(s_cube, factor_names=YATES_KV_FRACTURE_FACTOR_NAMES, metric_name="stale_dominance_S"),
        "yates_rev_err_pct_anova": compute_yates_2x2x2_factorial_anova(err_cube, factor_names=YATES_KV_FRACTURE_FACTOR_NAMES, metric_name="rev_err_pct"),
        "yates_unres_other_pct_anova": compute_yates_2x2x2_factorial_anova(oth_cube, factor_names=YATES_KV_FRACTURE_FACTOR_NAMES, metric_name="unres_other_pct"),
        "yates_kl_full_vs_ref_anova": compute_yates_2x2x2_factorial_anova(kl_cube, factor_names=YATES_KV_FRACTURE_FACTOR_NAMES, metric_name="kl_full_vs_ref_nats"),
    }


def _fit_ridge_pred(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    A_tr = np.column_stack([np.ones(Z_tr.shape[0]), Z_tr])
    A_te = np.column_stack([np.ones(Z_te.shape[0]), Z_te])
    reg = np.eye(A_tr.shape[1], dtype=np.float64) * lam
    reg[0, 0] = 0.0
    w = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr)
    return A_te @ w


def evaluate_kv_fracture_lofo_nested_conformal(
    family_rows: Sequence[Mapping[str, Any]],
    target_key: str,
    challenger_keys: Sequence[str],
    baseline_feature_map: Mapping[str, Sequence[str]],
    n_fit_inner: int = 4,
    alpha: float = 0.20,
    lam: float = 1e-2,
) -> Dict[str, Any]:
    """
    Exact Leave-One-Family-Out CV (`Q^2_OOF`, `MAE`, `Spearman rho`) paired with
    **TRUE nested family-held-out split-conformal calibration** (ZERO outer-test leakage!).
    Pre-registers `alpha = 0.20` (`80%` nominal) when `n_cal = 5` (`ceil(6 * 0.80) = 5`),
    and explicitly flags `is_vacuous_infinite_bound` when `ceil((n_cal + 1) * (1 - alpha)) > n_cal`.
    """
    data = list(family_rows)
    fams = sorted({str(r["family_id"]) for r in data})
    g = len(fams)
    if g < n_fit_inner + 3:
        raise ValueError(f"Need G >= {n_fit_inner + 3} families for nested conformal, got {g}")

    y = np.asarray([float(r[target_key]) for r in data], dtype=np.float64)
    fam_arr = np.asarray([str(r["family_id"]) for r in data])

    all_preds: Dict[str, Optional[np.ndarray]] = {
        "OMRI_challenger": np.asarray([[float(r[k]) for k in challenger_keys] for r in data], dtype=np.float64)
    }
    for bname, cols in baseline_feature_map.items():
        all_preds[bname] = None if not cols else np.asarray([[float(r[k]) for k in cols] for r in data], dtype=np.float64)

    oof: Dict[str, np.ndarray] = {k: np.zeros(len(data), dtype=np.float64) for k in all_preds}
    denom_sq = np.zeros(len(data), dtype=np.float64)
    for fid in fams:
        te = fam_arr == fid
        tr = ~te
        ym = float(np.mean(y[tr]))
        denom_sq[te] = (y[te] - ym) ** 2
        for pk, X in all_preds.items():
            oof[pk][te] = ym if X is None else _fit_ridge_pred(X[tr], y[tr], X[te], lam=lam)

    tot_den = max(1e-12, float(np.sum(denom_sq)))
    summaries: Dict[str, Any] = {}
    for pk, yh in oof.items():
        num = float(np.sum((y - yh) ** 2))
        q2 = 1.0 - num / tot_den
        mae = float(np.mean(np.abs(y - yh)))
        rho = float(_spearman_rho(y, yh)) if float(np.std(yh)) > 1e-12 else 0.0
        summaries[pk] = {"q2_oof": round(q2, 4), "mae": round(mae, 4), "spearman_rho": round(rho, 4)}

    # True nested split-conformal on challenger
    X_ch = all_preds["OMRI_challenger"]
    assert X_ch is not None
    n_cal = g - 1 - n_fit_inner
    raw_rank = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    is_vacuous = raw_rank > n_cal
    cov_hits = 0
    widths: List[float] = []
    for fi, fid in enumerate(fams):
        rem = [f for f in fams if f != fid]
        rot = fi % len(rem)
        rem_rot = rem[rot:] + rem[:rot]
        fit_f = set(rem_rot[:n_fit_inner])
        cal_f = set(rem_rot[n_fit_inner:])
        mk_fit = np.isin(fam_arr, list(fit_f))
        mk_cal = np.isin(fam_arr, list(cal_f))
        mk_te = fam_arr == fid
        yh_cal = _fit_ridge_pred(X_ch[mk_fit], y[mk_fit], X_ch[mk_cal], lam=lam)
        yh_te = _fit_ridge_pred(X_ch[mk_fit], y[mk_fit], X_ch[mk_te], lam=lam)
        cal_scores = sorted(float(np.mean(np.abs(y[fam_arr == cf] - yh_cal[fam_arr[mk_cal] == cf]))) for cf in sorted(cal_f))
        if is_vacuous:
            cov_hits += 1
            widths.append(float("inf"))
        else:
            q_hat = cal_scores[raw_rank - 1]
            err_te = float(np.mean(np.abs(y[mk_te] - yh_te)))
            if err_te <= q_hat:
                cov_hits += 1
            widths.append(2.0 * q_hat)

    ref_yh = oof["OMRI_challenger"]
    comps: Dict[str, Any] = {}
    for bname in baseline_feature_map:
        byh = oof[bname]
        fd = [
            float(np.mean(np.abs(y[fam_arr == f] - byh[fam_arr == f])) - np.mean(np.abs(y[fam_arr == f] - ref_yh[fam_arr == f])))
            for f in fams
        ]
        comps[bname] = {
            "delta_q2": round(summaries["OMRI_challenger"]["q2_oof"] - summaries[bname]["q2_oof"], 4),
            "n_neg": sum(1 for v in fd if v < 0.0),
            "n_pos": sum(1 for v in fd if v > 0.0),
            "n_tie": sum(1 for v in fd if v == 0.0),
            "fold_mae_gain_mean": round(float(np.mean(fd)), 6),
            "raw_sign_flip_p": float(f"{sign_flip_pvalue(fd):.12g}"),
        }

    return {
        "n_families_G": g,
        "n_fit_inner": n_fit_inner,
        "n_cal_inner": n_cal,
        "alpha": alpha,
        "nominal_coverage_pct": round(100.0 * (1.0 - alpha), 1),
        "conformal_rank": raw_rank,
        "is_vacuous_infinite_bound": bool(is_vacuous),
        "target_key": target_key,
        "predictors": summaries,
        "paired_baseline_comparisons_mae": comps,
        "nested_conformal_exact_k_covered": int(cov_hits),
        "nested_conformal_exact_n_families": int(g),
        "nested_conformal_coverage_pct": round(100.0 * cov_hits / float(g), 2),
        "nested_conformal_mean_2q_width": None if is_vacuous else round(float(np.mean(widths)), 4),
    }


def apply_kivi_or_wrong_axis_to_tensors(
    keys: Any,
    values: Any,
    bits: int = 4,
    group_size: int = 32,
    residual_len: int = 32,
    wrong_axis: bool = False,
    eps: float = 1e-8,
) -> Tuple[Any, Any, Dict[str, float]]:
    """
    Applies exact `KIVI` (K per-channel within `g`, V per-token within `g_v`) OR
    wrong-axis ablation (K per-token, V per-channel) strictly to the flushed prefix
    `[0 : t_quant]`, returning `(k_out, v_out, qdq_rel_err_stats)` in native dtype.
    """
    import torch

    from ..recipes.kivi_snapkv import quantize_dequantize_kivi_streaming

    T = int(keys.shape[-2])
    t_quant, _ = compute_kivi_quantized_prefix_len(T, group_size=group_size, residual_len=residual_len)
    if t_quant == 0:
        return keys.clone(), values.clone(), {"k_rel_frob_err": 0.0, "v_rel_frob_err": 0.0, "t_quant": 0}

    if not wrong_axis:
        k_out, v_out = quantize_dequantize_kivi_streaming(keys, values, bits=bits, group_size=group_size, residual_len=residual_len, eps=eps)
    else:
        # Wrong-axis ablation over identical `t_quant` prefix: K per-token (`dim=-1`), V per-channel (`dim=-2`)
        qmax = float((1 << bits) - 1)
        B, H_kv = int(keys.shape[0]), int(keys.shape[1])
        D_k, D_v = int(keys.shape[-1]), int(values.shape[-1])
        n_groups = t_quant // group_size
        k_pref = keys[:, :, :t_quant, :].float()
        g_k = group_size if (D_k % group_size == 0) else D_k
        k_grp = k_pref.reshape(B, H_kv, t_quant, D_k // g_k, g_k)
        kmin = k_grp.amin(dim=-1, keepdim=True)
        kmax = k_grp.amax(dim=-1, keepdim=True)
        ksc = (kmax - kmin).clamp(min=eps) / qmax
        k_deq = (torch.round((k_grp - kmin) / ksc).clamp(0.0, qmax) * ksc + kmin).reshape(B, H_kv, t_quant, D_k).to(dtype=keys.dtype)
        k_out = torch.cat([k_deq, keys[:, :, t_quant:, :].clone()], dim=-2)

        v_pref = values[:, :, :t_quant, :].float().reshape(B, H_kv, n_groups, group_size, D_v)
        vmin = v_pref.amin(dim=-2, keepdim=True)
        vmax = v_pref.amax(dim=-2, keepdim=True)
        vsc = (vmax - vmin).clamp(min=eps) / qmax
        v_deq = (torch.round((v_pref - vmin) / vsc).clamp(0.0, qmax) * vsc + vmin).reshape(B, H_kv, t_quant, D_v).to(dtype=values.dtype)
        v_out = torch.cat([v_deq, values[:, :, t_quant:, :].clone()], dim=-2)

    k_ref = keys[:, :, :t_quant, :].float()
    v_ref = values[:, :, :t_quant, :].float()
    k_err = float((k_out[:, :, :t_quant, :].float() - k_ref).norm() / k_ref.norm().clamp(min=eps))
    v_err = float((v_out[:, :, :t_quant, :].float() - v_ref).norm() / v_ref.norm().clamp(min=eps))
    return k_out, v_out, {"k_rel_frob_err": k_err, "v_rel_frob_err": v_err, "t_quant": int(t_quant)}


def run_kv_fracture_mri_suite(
    forward_twostage_fn: Callable[[List[int], List[int], str], np.ndarray],
    encode_fn: Callable[[str], List[int]],
    n_cal_blocks: int = 4,
    n_eval_blocks: int = 8,
    short_lag_target_tokens: int = 96,
    long_lag_target_tokens: int = 224,
    seed: int = 20261224,
    custom_jsonl_path: Optional[str | pathlib.Path] = None,
) -> Dict[str, Any]:
    """
    Runs a compact live `OMRI-KVCACHE-FRACTURE` diagnostic (suitable inside `run_unified_omri_scan`
    and standalone `Tesla T4` verification) across `arm in ("kvfp16", "kivi4")`.
    `forward_twostage_fn(prefix_ids, suffix_ids, kv_arm) -> last_logits_1d`.
    """
    built = build_kv_fracture_items(
        encode_fn,
        n_cal_blocks=n_cal_blocks,
        n_eval_blocks=n_eval_blocks,
        short_lag_target_tokens=short_lag_target_tokens,
        long_lag_target_tokens=long_lag_target_tokens,
        seed=seed,
    )
    logits_ref: List[np.ndarray] = []
    logits_q4: List[np.ndarray] = []
    for b in built["eval_blocks"]:
        sh = b["short_lag"]
        logits_ref.append(forward_twostage_fn(sh["prefix_ids"], sh["suffix_a_ids"], "kvfp16"))
        logits_ref.append(forward_twostage_fn(sh["prefix_ids"], sh["suffix_b_ids"], "kvfp16"))
        logits_q4.append(forward_twostage_fn(sh["prefix_ids"], sh["suffix_a_ids"], "kivi4"))
        logits_q4.append(forward_twostage_fn(sh["prefix_ids"], sh["suffix_b_ids"], "kivi4"))
    rep_ref = score_kv_fracture_logits_against_ref(built["eval_blocks"], logits_ref, logits_ref, built["value_tids"], lag_key="short_lag")
    rep_q4 = score_kv_fracture_logits_against_ref(built["eval_blocks"], logits_q4, logits_ref, built["value_tids"], lag_key="short_lag")
    custom_rep = audit_custom_kv_fracture_jsonl(forward_twostage_fn, encode_fn, custom_jsonl_path) if custom_jsonl_path else None
    return {
        "enabled": True,
        "instrument_version": __version__,
        "zero_llm_as_a_judge_calls": True,
        "zero_external_db_dependencies": True,
        "item_pair_dl_max_abs": built["item_pair_dl_max_abs"],
        "all_eval_facts_flushed": built["all_eval_facts_flushed"],
        "short_prefix_tokens_min_max": built["short_prefix_tokens_min_max"],
        "long_prefix_tokens_min_max": built["long_prefix_tokens_min_max"],
        "eval_kvfp16_short": rep_ref,
        "eval_kivi4_short": rep_q4,
        "delta_stale_dominance_S_kivi4_minus_kvfp16": round(rep_q4["mean_stale_dominance_S"] - rep_ref["mean_stale_dominance_S"], 6),
        "custom_jsonl_trace_audit": custom_rep,
    }


def audit_custom_kv_fracture_jsonl(
    forward_twostage_fn: Callable[[List[int], List[int], str], np.ndarray],
    encode_fn: Callable[[str], List[int]],
    jsonl_path: str | pathlib.Path,
) -> Dict[str, Any]:
    """Audits custom `{trace_id, prefix, suffix, updated_word, stale_word}` JSONL traces under `kvfp16` vs `kivi4`."""
    jp = pathlib.Path(jsonl_path)
    traces = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows: List[Dict[str, Any]] = []
    for tr in traces:
        pre_ids = [int(x) for x in encode_fn(str(tr["prefix"]))]
        full_ids = [int(x) for x in encode_fn(str(tr["prefix"]) + str(tr["suffix"]))]
        suf_ids = full_ids[len(pre_ids) :]
        u_ids = encode_fn(" " + str(tr["updated_word"]))
        s_ids = encode_fn(" " + str(tr["stale_word"]))
        z_ref = forward_twostage_fn(pre_ids, suf_ids, "kvfp16")
        z_q4 = forward_twostage_fn(pre_ids, suf_ids, "kivi4")
        dec = decompose_kv_fracture_subspace_kl(z_ref, z_q4, [int(u_ids[-1])], [int(s_ids[-1])])
        lp_r = _log_softmax_fp64(z_ref)
        lp_q = _log_softmax_fp64(z_q4)
        sr = float(lp_r[int(s_ids[-1])] - lp_r[int(u_ids[-1])])
        sq = float(lp_q[int(s_ids[-1])] - lp_q[int(u_ids[-1])])
        rows.append({
            "trace_id": str(tr.get("trace_id", len(rows))),
            "stale_dominance_S_kvfp16": round(sr, 6),
            "stale_dominance_S_kivi4": round(sq, 6),
            "delta_S_kivi4_minus_kvfp16": round(sq - sr, 6),
            "kl_full_nats": round(float(dec["kl_full_nats"]), 6),
            "chain_rule_abs_err": float(f"{dec['chain_rule_abs_err']:.3e}"),
        })
    return {
        "enabled": True,
        "n_traces_audited": len(rows),
        "traces": rows,
    }

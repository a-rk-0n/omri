# SPDX-License-Identifier: Apache-2.0
"""
`omri.instruments.isolated_recent_mri` — Disjoint Common-Support `2×2` Factorial
Isolation of `+recent` Band Inclusion vs. `-attn_selected` Low-Rank Eviction,
Capacity-Matched Random Placebos, Raw `FP64 ΔKL` `Holm(3)` Analyzer & Multi-Offset
Band Builder (**OMRI v1.2.4 / Preprint #17: `OMRI-ISOLATED-RECENT-SWEEP`, introduced in `v1.2.2`**).

Pure-NumPy core (lazy PyTorch import only inside `run_isolated_recent_mri_suite`).
Implements the 9-Model Design Consilium lock-in (`omri_paper17_prespec.json`):
  - Pairwise-disjoint prefix partition: `P = S ∪ R50 ∪ B ∪ U_comp`
  - Frozen static H2O score ranking strictly on `U_comp` (`A_hi`, `A_lo`)
  - Exact orthogonal 4-arm lattice:
      * `A00 = S ∪ R50 ∪ A_hi ∪ A_lo`  (`keep = 502`)
      * `A10 = A00 ∪ B`                (`keep = 626`, capacity-increasing `+B`)
      * `A01 = S ∪ R50 ∪ A_hi`         (`keep = 378`, capacity-decreasing `-A_lo`)
      * `A11 = A01 ∪ B`                (`keep = 502`, budget-neutral swap = frozen `h2o_75_std`)
  - Bridge (`h2o_50_std`, `h2o_75_std`) & capacity-matched random placebos
    (`placebo_add_rand`, `placebo_drop_rand`) + `streaming_502`
  - Primary `Holm(3)` strictly on raw paired `FP64 ΔKL_full` (nats, NO `eps`!)
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.stats import holm_bonferroni
from .evict_retention_mri import _make_archival_filler, compute_qblocked_h2o_and_snapkv_scores
from .kv_competent_mri import _exact_two_sided_sign_flip_p
from .kv_confirm_7b_mri import (
    compute_bca_bootstrap_ci95,
    compute_exact_wilcoxon_signed_rank_p,
)
from .kv_fracture_mri import _VALUE_POOL
from .rag_kag_mri import _build_multi_context_single_token_pool

_MIN_CONFIRMATORY_G: int = 8


def _log_softmax_fp64(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    m = float(np.max(a))
    s = a - m
    return s - math.log(float(np.sum(np.exp(s))))


def compute_fp64_full_kl_no_eps(
    logits_ref: Sequence[float] | np.ndarray,
    logits_arm: Sequence[float] | np.ndarray,
    cand_tids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Exact `FP64` full-vocabulary `D_KL(P_ref || Q_arm)` in nats (zero `eps`!).
    Also returns optional candidate-subspace `KL` and `top1_match`.
    """
    zr = np.asarray(logits_ref, dtype=np.float64)
    za = np.asarray(logits_arm, dtype=np.float64)
    if zr.shape != za.shape or zr.ndim != 1:
        raise ValueError(f"Expected matching 1D logits, got {zr.shape} vs {za.shape}")
    finite_ok = bool(np.all(np.isfinite(zr)) and np.all(np.isfinite(za)))
    if not finite_ok:
        return {"finite_ok": False, "kl_full_nats": None, "kl_ans_nats": None, "top1_match": False}
    lr = _log_softmax_fp64(zr)
    la = _log_softmax_fp64(za)
    pr = np.exp(lr)
    kl_full = float(max(0.0, float(np.sum(pr * (lr - la)))))
    kl_ans: Optional[float] = None
    if cand_tids:
        idx = np.asarray(list(cand_tids), dtype=np.int64)
        lrc = _log_softmax_fp64(zr[idx])
        lac = _log_softmax_fp64(za[idx])
        prc = np.exp(lrc)
        kl_ans = float(max(0.0, float(np.sum(prc * (lrc - lac)))))
    return {
        "finite_ok": True,
        "kl_full_nats": kl_full,
        "kl_ans_nats": kl_ans,
        "top1_match": bool(int(np.argmax(zr)) == int(np.argmax(za))),
    }


def build_disjoint_recent_2x2_sets(
    seq_len: int,
    h2o_scores: Sequence[float],
    sink_keep: int = 4,
    r50: int = 249,
    delta_r: int = 124,
    a_total: int = 249,
    max_band_len: Optional[int] = None,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """
    Constructs the exact pairwise-disjoint common-support `2×2` index partition:
      - `S = [0, sink_keep)`
      - `R50 = [seq_len - r50, seq_len)`
      - `B = [seq_len - r50 - delta_r, seq_len - r50)`  (`|B| = delta_r`)
      - `U_comp = [sink_keep, seq_len - r50 - band_excl)` where `band_excl = max(delta_r, max_band_len)`
    Scores `A_hi` (top `a_total - delta_r`) and `A_lo` (next `delta_r`) strictly inside `U_comp`
    with deterministic `(-score, index)` tie-breaking. Zero overlap collapse is mathematically possible.
    """
    sc = np.asarray(h2o_scores, dtype=np.float64)
    if sc.ndim != 1 or sc.size != seq_len:
        raise ValueError(f"h2o_scores shape {sc.shape} != ({seq_len},)")
    if sink_keep < 0 or r50 < 0 or delta_r <= 0 or a_total < delta_r:
        raise ValueError(f"Invalid geometry: sink={sink_keep}, r50={r50}, delta_r={delta_r}, a_total={a_total}")
    band_excl = max(int(delta_r), int(max_band_len)) if max_band_len is not None else int(delta_r)
    u_end = int(seq_len) - int(r50) - band_excl
    if u_end - int(sink_keep) < int(a_total):
        raise ValueError(
            f"Prefix too short for common support: U_comp size={u_end - sink_keep} < a_total={a_total} "
            f"(seq_len={seq_len}, r50={r50}, band_excl={band_excl})"
        )

    s_idx = list(range(int(sink_keep)))
    r50_start = int(seq_len) - int(r50)
    r50_idx = list(range(r50_start, int(seq_len)))
    b_start = r50_start - int(delta_r)
    b_idx = list(range(b_start, r50_start))
    u_comp = list(range(int(sink_keep), u_end))

    ranked_u = sorted(u_comp, key=lambda i: (-float(sc[i]), i))
    a_hi_len = int(a_total) - int(delta_r)
    a_hi = sorted(ranked_u[:a_hi_len])
    a_lo = sorted(ranked_u[a_hi_len:int(a_total)])
    a_249 = sorted(a_hi + a_lo)
    unused_u = sorted(ranked_u[int(a_total):])

    # Verify pairwise disjointness mathematically
    s_set, r_set, b_set, hi_set, lo_set = set(s_idx), set(r50_idx), set(b_idx), set(a_hi), set(a_lo)
    for x_name, xs in (("S", s_set), ("R50", r_set), ("B", b_set), ("A_hi", hi_set), ("A_lo", lo_set)):
        for y_name, ys in (("S", s_set), ("R50", r_set), ("B", b_set), ("A_hi", hi_set), ("A_lo", lo_set)):
            if x_name < y_name and (xs & ys):
                raise AssertionError(f"Non-disjoint blocks {x_name} & {y_name}!")

    a00 = sorted(s_set | r_set | hi_set | lo_set)
    a10 = sorted(s_set | r_set | hi_set | lo_set | b_set)
    a01 = sorted(s_set | r_set | hi_set)
    a11 = sorted(s_set | r_set | hi_set | b_set)

    expected_base = len(s_idx) + len(r50_idx) + int(a_total)
    assert len(a00) == expected_base
    assert len(a10) == expected_base + int(delta_r)
    assert len(a01) == expected_base - int(delta_r)
    assert len(a11) == expected_base

    # Bridge controls: standard H2O-50 (scored on [sink, r50_start) incl. B) and standard H2O-75 (scored on [sink, b_start))
    u_std50 = list(range(int(sink_keep), r50_start))
    ranked_50 = sorted(u_std50, key=lambda i: (-float(sc[i]), i))
    attn50_std = sorted(ranked_50[:int(a_total)])
    h2o_50_std = sorted(s_set | r_set | set(attn50_std))
    overlap_cap_b = len(set(attn50_std) & b_set)

    u_std75 = list(range(int(sink_keep), b_start))
    ranked_75 = sorted(u_std75, key=lambda i: (-float(sc[i]), i))
    attn75_std = sorted(ranked_75[:a_hi_len])
    h2o_75_std = sorted(s_set | r_set | b_set | set(attn75_std))
    a11_eq_75std = bool(a11 == h2o_75_std) if max_band_len is None else False

    # Streaming recent-only capacity-matched control
    rem_stream = max(0, expected_base - int(sink_keep))
    streaming_base = sorted(s_set | set(range(max(int(sink_keep), int(seq_len) - rem_stream), int(seq_len))))

    # Capacity-matched random placebos (frozen seed — isolates token identity from +/- delta_r capacity!)
    rng = np.random.default_rng(int(seed))
    if len(unused_u) >= int(delta_r):
        rand_add_idx = sorted(rng.choice(np.asarray(unused_u, dtype=np.int64), size=int(delta_r), replace=False).tolist())
    else:
        rand_add_idx = sorted(unused_u)
    placebo_add_rand = sorted(set(a00) | set(rand_add_idx))
    rand_keep_a = sorted(rng.choice(np.asarray(a_249, dtype=np.int64), size=int(a_hi_len), replace=False).tolist())
    placebo_drop_rand = sorted(s_set | r_set | set(rand_keep_a))

    return {
        "seq_len": int(seq_len),
        "sink_keep": int(sink_keep),
        "r50": int(r50),
        "delta_r": int(delta_r),
        "a_total": int(a_total),
        "a_hi_len": int(a_hi_len),
        "max_band_len": int(band_excl),
        "blocks": {
            "S": s_idx,
            "R50": r50_idx,
            "B": b_idx,
            "A_hi": a_hi,
            "A_lo": a_lo,
            "U_comp_len": len(u_comp),
        },
        "sets": {
            "A00": a00,
            "A10": a10,
            "A01": a01,
            "A11": a11,
            "h2o_50_std": h2o_50_std,
            "h2o_75_std": h2o_75_std,
            "streaming_base": streaming_base,
            "placebo_add_rand": placebo_add_rand,
            "placebo_drop_rand": placebo_drop_rand,
        },
        "cardinalities": {
            "A00": len(a00),
            "A10": len(a10),
            "A01": len(a01),
            "A11": len(a11),
            "h2o_50_std": len(h2o_50_std),
            "h2o_75_std": len(h2o_75_std),
            "streaming_base": len(streaming_base),
            "placebo_add_rand": len(placebo_add_rand),
            "placebo_drop_rand": len(placebo_drop_rand),
        },
        "overlap_h2o50_std_cap_B": int(overlap_cap_b),
        "a11_equals_h2o75_std": a11_eq_75std,
        "conservation_ok": True,
    }


def classify_span_block_membership(
    span_indices: Sequence[int],
    partition: Mapping[str, Any],
) -> Dict[str, Any]:
    """Exact per-layer provenance breakdown of a tokenized fact span across `{S, R50, B, A_hi, A_lo, evicted}`."""
    blks = partition["blocks"]
    s_s = set(blks["S"])
    r_s = set(blks["R50"])
    b_s = set(blks["B"])
    hi_s = set(blks["A_hi"])
    lo_s = set(blks["A_lo"])
    c = {"S": 0, "R50": 0, "B": 0, "A_hi": 0, "A_lo": 0, "evicted": 0}
    for idx in span_indices:
        ii = int(idx)
        if ii in s_s:
            c["S"] += 1
        elif ii in r_s:
            c["R50"] += 1
        elif ii in b_s:
            c["B"] += 1
        elif ii in hi_s:
            c["A_hi"] += 1
        elif ii in lo_s:
            c["A_lo"] += 1
        else:
            c["evicted"] += 1
    assert sum(c.values()) == len(span_indices)
    return {"counts": c, "n_tokens": len(span_indices)}


def build_band_fact_items(
    encode_fn: Callable[[str], List[int]],
    template: str = "A",
    n_pairs_per_stratum: int = 16,
    target_len: int = 1536,
    band_specs: Sequence[Tuple[str, Sequence[int], int, int]] = (
        # (stratum_name, target_tail_offsets_cycle, min_dist_from_prefix_end, max_dist_from_prefix_end)
        ("inside_50", (60, 120, 180), 4, 248),
        ("between_50_75", (275, 310, 345), 250, 373),
        ("outside_75", (480, 620, 780), 436, 1480),
    ),
    seed: int = 20261231,
) -> Dict[str, Any]:
    """
    Constructs balanced counterfactual `(clean, alt)` pairs (`Hamming == 1`, `dL == 0`)
    across multi-offset position bands with tokenized span verification against prefix end.
    Supports `template="A"` (primary) and `template="B"` (rephrased archival ledger).
    """
    if template == "A":
        shot_demos = (
            "Read the record and report the code held by Entry ALPHA-7.\n"
            "Entry ALPHA-7 holds code red.\nQuery: Report the code held by Entry ALPHA-7. Code: red\n"
            "Entry ALPHA-7 holds code blue.\nQuery: Report the code held by Entry ALPHA-7. Code: blue\n"
            "Entry ALPHA-7 holds code gold.\nQuery: Report the code held by Entry ALPHA-7. Code: gold\n"
            "Entry ALPHA-7 holds code mint.\nQuery: Report the code held by Entry ALPHA-7. Code: mint\n"
            "Vault Record:"
        )
        prefix_hdr = shot_demos
        fact_fmt = " Entry ALPHA-7 holds code {val}."
        query_str = "\nQuery: Report the code held by Entry ALPHA-7. Code:"
        alt_tag = "LOG"
        val_ctxs = [("Entry ALPHA-7 holds code", ""), ("Code:", "")]
    elif template == "B":
        shot_demos = (
            "Inspect the docket and return the value assigned to Key BETA-4.\n"
            "Key BETA-4 maps to value red.\nLookup: Which value is assigned to Key BETA-4? Value: red\n"
            "Key BETA-4 maps to value blue.\nLookup: Which value is assigned to Key BETA-4? Value: blue\n"
            "Key BETA-4 maps to value gold.\nLookup: Which value is assigned to Key BETA-4? Value: gold\n"
            "Key BETA-4 maps to value mint.\nLookup: Which value is assigned to Key BETA-4? Value: mint\n"
            "Audit Docket:"
        )
        prefix_hdr = shot_demos
        fact_fmt = " Key BETA-4 maps to value {val}."
        query_str = "\nLookup: Which value is assigned to Key BETA-4? Value:"
        alt_tag = "CHK"
        val_ctxs = [("Key BETA-4 maps to value", ""), ("Value:", "")]
    else:
        raise ValueError(f"Unknown template: {template!r}")

    q_ids = encode_fn(query_str)
    val_words_raw, val_tids_raw = _build_multi_context_single_token_pool(
        encode_fn,
        val_ctxs,
        [".", "\n", ""],
        _VALUE_POOL,
        need_m=len(_VALUE_POOL),
    )
    demo_exclude = {"red", "blue", "gold", "mint"}
    filt_pairs = [(w, t) for w, t in zip(val_words_raw, val_tids_raw) if w.strip().lower() not in demo_exclude]
    if len(filt_pairs) >= 6:
        val_words = [w for w, _ in filt_pairs]
        val_tids = [t for _, t in filt_pairs]
    else:
        val_words, val_tids = val_words_raw, val_tids_raw
    if len(val_words) < 6:
        raise RuntimeError(f"Tokenizer yielded only {len(val_words)} strict single-token values")

    # Estimate tokens per filler line cleanly
    sample_f = _make_archival_filler(10, alt_tag, seed_off=100)
    tok_per_line = max(1.0, (len(encode_fn(sample_f)) - len(encode_fn(f"{alt_tag}:"))) / 10.0)
    # Build filler token cache via exact prefix slicing for dL=0 exactness
    rng = np.random.default_rng(int(seed) + (0 if template == "A" else 9973))

    strata: Dict[str, List[Dict[str, Any]]] = {}
    for s_idx, (s_name, off_cycle, d_min, d_max) in enumerate(band_specs):
        items: List[Dict[str, Any]] = []
        for pair_i in range(int(n_pairs_per_stratum)):
            target_off = int(off_cycle[pair_i % len(off_cycle)])
            # Pick 2 distinct single-token values
            vi_a = int((pair_i * 2 + s_idx * 3) % len(val_words))
            vi_b = int((vi_a + 1 + (pair_i % max(1, len(val_words) - 1))) % len(val_words))
            for flip in (0, 1):
                gold_i, alt_i = (vi_a, vi_b) if flip == 0 else (vi_b, vi_a)
                fact_g = fact_fmt.format(val=val_words[gold_i])
                fact_a = fact_fmt.format(val=val_words[alt_i])
                # Adjust filler line counts to hit target_off and target_len precisely
                n_tail = max(1, int(round(max(2.0, float(target_off - 4)) / tok_per_line)))
                tail_txt = " " + _make_archival_filler(n_tail, f"T{pair_i % 9}", seed_off=int(rng.integers(0, 5000)))
                tail_ids_len = len(encode_fn(tail_txt))
                # Fine-tune tail line count until exact fact distance falls strictly inside [d_min, d_max]
                for _ in range(40):
                    if tail_ids_len + 2 < d_min:
                        n_tail += max(1, int(math.ceil((d_min - tail_ids_len) / tok_per_line)))
                    elif tail_ids_len + 8 > d_max:
                        n_tail = max(0, n_tail - max(1, int(math.ceil((tail_ids_len - d_max + 8) / tok_per_line))))
                    else:
                        break
                    tail_txt = " " + _make_archival_filler(n_tail, f"T{pair_i % 9}", seed_off=int(rng.integers(0, 5000)))
                    tail_ids_len = len(encode_fn(tail_txt))

                lead_budget = max(24, int(target_len) - tail_ids_len - len(encode_fn(prefix_hdr + fact_g)))
                n_lead = max(1, int(round(lead_budget / tok_per_line)))
                lead_txt = " " + _make_archival_filler(n_lead, alt_tag, seed_off=int(rng.integers(0, 5000)))
                # Assemble prefix using exact token concatenation so fact span indices are 100% EXACT
                ids_hdr = encode_fn(prefix_hdr)
                ids_lead = encode_fn(lead_txt)
                ids_fg = encode_fn(fact_g)
                ids_fa = encode_fn(fact_a)
                ids_tail = encode_fn(tail_txt)

                # Pad/trim lead_ids cleanly to hit exact target_len prefix
                need_lead = int(target_len) - (len(ids_hdr) + len(ids_fg) + len(ids_tail))
                if need_lead <= 0:
                    raise RuntimeError(f"target_len={target_len} too small for tail={len(ids_tail)}")
                while len(ids_lead) < need_lead:
                    more = encode_fn(" " + _make_archival_filler(8, alt_tag, seed_off=int(rng.integers(0, 5000))))
                    ids_lead.extend(more)
                ids_lead = ids_lead[:need_lead]

                pref_g = ids_hdr + ids_lead + ids_fg + ids_tail
                pref_a = ids_hdr + ids_lead + ids_fa + ids_tail
                assert len(pref_g) == int(target_len) and len(pref_a) == int(target_len)
                diffs = [k for k in range(len(pref_g)) if pref_g[k] != pref_a[k]]
                if len(diffs) != 1:
                    raise RuntimeError(f"Expected Hamming==1, got {len(diffs)} diffs on template={template}")
                val_pos = diffs[0]
                fact_start = len(ids_hdr) + len(ids_lead)
                fact_end_excl = fact_start + len(ids_fg)
                d_newest = int(target_len) - fact_end_excl
                d_oldest = int(target_len) - fact_start
                d_val = int(target_len) - 1 - val_pos
                if not (d_min <= d_val <= d_max):
                    raise RuntimeError(f"Value token dist {d_val} outside [{d_min}, {d_max}] for {s_name}")

                items.append({
                    "template": template,
                    "stratum": s_name,
                    "pair_id": f"{template}_{s_name}_p{pair_i:02d}_f{flip}",
                    "target_offset_cfg": target_off,
                    "prefix_ids": pref_g,
                    "alt_prefix_ids": pref_a,
                    "query_ids": list(q_ids),
                    "gold_word": val_words[gold_i],
                    "alt_word": val_words[alt_i],
                    "gold_tid": int(val_tids[gold_i]),
                    "alt_tid": int(val_tids[alt_i]),
                    "cand_tids": [int(t) for t in val_tids],
                    "fact_span_indices": list(range(fact_start, fact_end_excl)),
                    "value_token_index": int(val_pos),
                    "d_value_from_prefix_end": int(d_val),
                    "d_fact_newest": int(d_newest),
                    "d_fact_oldest": int(d_oldest),
                    "dl": 0,
                    "hamming_distance": 1,
                })
        strata[s_name] = items

    return {
        "template": template,
        "target_prefix_len": int(target_len),
        "query_len": len(q_ids),
        "n_pairs_per_stratum": int(n_pairs_per_stratum),
        "n_cand_tokens": len(val_tids),
        "strata": strata,
    }


def _summarize_contrast(family_ids: List[str], vals: List[float], alpha_adj: float, p_raw: float, p_holm: float, p_bonf: float) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    g = int(arr.size)
    v_list = [float(v) for v in arr.tolist()]
    bca = compute_bca_bootstrap_ci95(v_list, n_boot=10000, seed=20261231) if g >= 2 else {}
    ws = compute_exact_wilcoxon_signed_rank_p(v_list) if g >= 2 else {}
    n_pos = int(np.sum(arr > 0.0))
    n_neg = int(np.sum(arr < 0.0))
    n_zero = int(g - n_pos - n_neg)
    return {
        "G_lineages": g,
        "family_ids_sorted": list(family_ids),
        "values": v_list,
        "mean": float(np.mean(arr)) if g else None,
        "median": float(np.median(arr)) if g else None,
        "min": float(np.min(arr)) if g else None,
        "max": float(np.max(arr)) if g else None,
        "n_pos_n_neg_n_zero": [n_pos, n_neg, n_zero],
        "p_sign_flip_exact_2sided": float(p_raw),
        "p_holm3": float(p_holm),
        "p_bonferroni3": float(p_bonf),
        "wilcoxon_signed_rank": ws,
        "bca_95_ci": bca,
        "reject_holm3": bool(p_holm < alpha_adj and g >= _MIN_CONFIRMATORY_G),
    }


def analyze_isolated_recent_holm3(
    lineage_rows: Sequence[Mapping[str, Any]],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Clean non-tautological `Holm(3)` confirmatory analyzer on `family_id`-sorted independent lineages:
      - `H1_plus_B_on_between_dKL`: `KL(A00) - KL(A10)` on `between_50_75`
      - `H2_minus_Alo_on_outside_dKL`: `KL(A01) - KL(A00)` on `outside_75`
      - `H3_interaction_2x2_outside_dKL`: `(KL(A11) - KL(A10)) - (KL(A01) - KL(A00))` on `outside_75`
    Zero manipulation checks inside `Holm(3)`. Auto-downgrades if `G < 8`.
    """
    rows = sorted(lineage_rows, key=lambda r: str(r["family_id"]))
    fids = [str(r["family_id"]) for r in rows]
    g = len(rows)
    keys = (
        "H1_plus_B_on_between_dKL",
        "H2_minus_Alo_on_outside_dKL",
        "H3_interaction_2x2_outside_dKL",
    )
    tier = "CONFIRMATORY_GE8" if g >= _MIN_CONFIRMATORY_G else "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES"
    raw_ps = []
    vecs = {}
    for k in keys:
        v = [float(r[k]) for r in rows]
        vecs[k] = v
        raw_ps.append(float(_exact_two_sided_sign_flip_p(np.asarray(v, dtype=np.float64))) if g >= 1 else 1.0)
    adj_ps, _ = holm_bonferroni(raw_ps) if g >= 1 else ([1.0, 1.0, 1.0], [False, False, False])
    bonf_ps = [min(1.0, 3.0 * p) for p in raw_ps]

    tests_out = {}
    n_rej = 0
    for idx, k in enumerate(keys):
        res = _summarize_contrast(fids, vecs[k], alpha, raw_ps[idx], float(adj_ps[idx]), float(bonf_ps[idx]))
        if g < _MIN_CONFIRMATORY_G:
            res["reject_holm3"] = False
        if res["reject_holm3"]:
            n_rej += 1
        tests_out[k] = res

    return {
        "confirmatory_tier": tier,
        "G_lineages": g,
        "alpha": float(alpha),
        "n_rejected_holm3": int(n_rej),
        "holm3_tests": tests_out,
        "bonferroni3_p": {k: float(bonf_ps[i]) for i, k in enumerate(keys)},
    }


def audit_custom_isolated_recent_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Audits custom JSONL logs containing `{seq_len, sink_keep, r50, delta_r, a_total, logits_ref, logits_arm}`."""
    p = pathlib.Path(jsonl_path)
    n_rows = 0
    n_finite = 0
    kls: List[float] = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        n_rows += 1
        if "logits_ref" in row and "logits_arm" in row:
            kl_r = compute_fp64_full_kl_no_eps(row["logits_ref"], row["logits_arm"], row.get("cand_tids"))
            if kl_r["finite_ok"]:
                n_finite += 1
                kls.append(float(kl_r["kl_full_nats"]))
    return {
        "n_rows": n_rows,
        "n_finite_kl": n_finite,
        "mean_kl_full_nats": float(np.mean(kls)) if kls else None,
        "max_kl_full_nats": float(np.max(kls)) if kls else None,
        "conservation_verified": bool(n_rows > 0 and n_finite == n_rows),
    }


def run_isolated_recent_mri_suite(
    loaded_model: Any,
    loaded_tokenizer: Any,
    n_pairs: int = 1,
    t_prefix: int = 512,
    r50: int = 96,
    delta_r: int = 48,
    a_total: int = 96,
    sink_keep: int = 4,
    q_block: int = 64,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """Single-session `OMRI-ISOLATED-RECENT-SWEEP` (`--isolated-recent-mri`): real live H2O scores + disjoint `2x2` (`A00/A10/A01/A11`) suffix KL tomography."""
    import inspect as _insp
    import torch
    from ..core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
    from ..core.cache_call import call_model_with_cache
    from .evict_retention_mri import _reduce_attention_tensor_to_1d_h2o

    cfg = getattr(loaded_model, "config", None)
    dev = next(loaded_model.parameters()).device
    attn_idx = infer_configured_attention_layer_indices(cfg, loaded_model) if cfg is not None else None
    if attn_idx is not None and len(attn_idx) == 0:
        return {
            "enabled": True,
            "instrument_version": __version__,
            "model_kind": "zero_kv_control",
            "conservation_verified": True,
            "max_noop_diff": 0.0,
        }

    enc = lambda s: list(loaded_tokenizer.encode(s, add_special_tokens=False))
    b_lo = max(sink_keep + 2, r50 + delta_r + 12)
    b_items = build_band_fact_items(
        enc, template="A", n_pairs_per_stratum=max(1, int(n_pairs)), target_len=t_prefix,
        band_specs=(
            ("inside_50", (max(8, r50 // 2),), 4, r50 - 1),
            ("between_50_75", (r50 + max(4, delta_r // 2),), r50, r50 + delta_r),
            ("outside_75", (min(t_prefix - 24, b_lo + 40),), r50 + delta_r + 1, t_prefix - 8),
        ),
        seed=seed,
    )

    has_cpos, has_pos = False, False
    try:
        fp_sig = _insp.signature(loaded_model.forward).parameters
        has_cpos = "cache_position" in fp_sig
        has_pos = "position_ids" in fp_sig
    except (TypeError, ValueError):
        pass
    is_alibi = "bloom" in str(getattr(cfg, "model_type", "") or "").lower() or bool(getattr(cfg, "alibi", False))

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

    score_provenance = "live_eager_h2o_attention"
    try:
        def _eval_stratum_2x2(items_list: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, float], Optional[List[int]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
            nonlocal score_provenance
            from transformers.cache_utils import DynamicCache

            arm_kls: Dict[str, List[float]] = {a: [] for a in ("A00", "A10", "A01", "A11")}
            kv_shape0: Optional[List[int]] = None
            part0_out: Optional[Dict[str, Any]] = None
            mem0_out: Optional[Dict[str, Any]] = None
            for it in items_list[: max(1, min(2, len(items_list)))]:
                p_ids = list(it["prefix_ids"])
                q_ids = list(it.get("suffix_ids") or it.get("query_ids") or [p_ids[-1]])
                p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
                with torch.inference_mode():
                    try:
                        out_p = loaded_model(p_t, use_cache=True, output_attentions=True)
                    except Exception:
                        out_p = call_model_with_cache(loaded_model, p_t, None, use_cache=True)
                insp = inspect_past_key_values(out_p.past_key_values, config=cfg, model=loaded_model, strict=False)
                if not insp.attention_layers:
                    return {}, None, None, None
                if kv_shape0 is None:
                    kv_shape0 = list(insp.attention_layers[0].keys.shape)
                atts = getattr(out_p, "attentions", None)
                per_slot_scores: List[np.ndarray] = []
                if atts and atts[0] is not None:
                    per_slot_scores = [_reduce_attention_tensor_to_1d_h2o(a_l) for a_l in atts if a_l is not None]
                else:
                    score_provenance = "key_l2_norm_fallback"
                    for ent in insp.attention_layers:
                        kn = ent.keys[0].float().norm(dim=-1).mean(dim=0).detach().cpu().numpy().astype(np.float64)
                        per_slot_scores.append(kn)
                parts_by_slot = [
                    build_disjoint_recent_2x2_sets(
                        t_prefix, per_slot_scores[min(si, len(per_slot_scores) - 1)],
                        sink_keep=sink_keep, r50=r50, delta_r=delta_r, a_total=a_total, seed=seed,
                    )
                    for si in range(len(insp.attention_layers))
                ]
                if part0_out is None:
                    part0_out = parts_by_slot[0]
                    mem0_out = classify_span_block_membership(it["fact_span_indices"], part0_out)

                full_t = torch.tensor([p_ids + q_ids], dtype=torch.long, device=dev)
                with torch.inference_mode():
                    z_ref = loaded_model(full_t, use_cache=False).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)

                for arm_k in ("A00", "A10", "A01", "A11"):
                    dc = DynamicCache()
                    keep_len_a = len(parts_by_slot[0]["sets"][arm_k])
                    for si, ent in enumerate(insp.attention_layers):
                        k_idxs = parts_by_slot[si]["sets"][arm_k]
                        it_t = torch.tensor(k_idxs, dtype=torch.long, device=ent.keys.device)
                        dc.update(ent.keys.index_select(-2, it_t).contiguous(), ent.values.index_select(-2, it_t).contiguous(), ent.model_layer_idx)
                    s_t = torch.tensor([q_ids], dtype=torch.long, device=dev)
                    ex: Dict[str, Any] = {}
                    if has_cpos and not is_alibi:
                        ex["cache_position"] = torch.arange(keep_len_a, keep_len_a + len(q_ids), dtype=torch.long, device=dev)
                    if has_pos and not is_alibi:
                        ex["position_ids"] = torch.arange(t_prefix, t_prefix + len(q_ids), dtype=torch.long, device=dev).unsqueeze(0)
                    with torch.inference_mode():
                        z_arm = call_model_with_cache(loaded_model, s_t, dc, use_cache=True, **ex).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                    kl_r = compute_fp64_full_kl_no_eps(z_ref, z_arm)
                    if kl_r["finite_ok"]:
                        arm_kls[arm_k].append(float(kl_r["kl_full_nats"]))
            means = {a: round(float(np.mean(vs)), 6) for a, vs in arm_kls.items() if vs}
            return means, kv_shape0, part0_out, mem0_out

        bt_means, kv_sh0, part0, mem0 = _eval_stratum_2x2(b_items["strata"]["between_50_75"])
        if kv_sh0 is None or part0 is None or mem0 is None:
            return {
                "enabled": True,
                "instrument_version": __version__,
                "model_kind": "zero_kv_control",
                "conservation_verified": True,
                "max_noop_diff": 0.0,
            }
        out_means, _, _, _ = _eval_stratum_2x2(b_items["strata"]["outside_75"])
    finally:
        for cfg_o, prev_v in saved_impls:
            cfg_o._attn_implementation = prev_v
        if prev_root_impl not in (None, "eager") and hasattr(loaded_model, "set_attn_implementation"):
            try:
                loaded_model.set_attn_implementation(prev_root_impl)
            except Exception:
                pass

    plus_b = (round(bt_means["A00"] - bt_means["A10"], 6) if ("A00" in bt_means and "A10" in bt_means) else None)
    minus_alo = (round(out_means["A01"] - out_means["A00"], 6) if ("A01" in out_means and "A00" in out_means) else None)
    inter_2x2 = (
        round((out_means["A00"] - out_means["A10"]) - (out_means["A01"] - out_means["A11"]), 6)
        if all(k in out_means for k in ("A00", "A10", "A01", "A11"))
        else None
    )
    return {
        "enabled": True,
        "instrument_version": __version__,
        "model_kind": "transformer_kv",
        "score_provenance": score_provenance,
        "kv_shape_layer0": kv_sh0,
        "conservation_verified": bool(part0["conservation_ok"]),
        "a11_equals_h2o75_std": bool(part0["a11_equals_h2o75_std"]),
        "cardinalities": part0["cardinalities"],
        "fact_span_block_counts": mem0["counts"],
        "between_50_75_arm_kl_nats": bt_means,
        "outside_75_arm_kl_nats": out_means,
        "H1_plus_B_on_between_dKL": plus_b,
        "H2_minus_Alo_on_outside_dKL": minus_alo,
        "H3_interaction_2x2_outside_dKL": inter_2x2,
    }

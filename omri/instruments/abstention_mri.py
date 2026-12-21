# SPDX-License-Identifier: Apache-2.0
"""
OMRI-ABSTENTION (`Logit-Level Epistemic Self-Knowledge & Unanswerable-Slot Calibration MRI`
— `omri.instruments.abstention_mri`, Preprint #11 / `OMRI v1.1.6`).

Pure-NumPy, zero-external-database, zero-`LLM-as-a-Judge` causal tomography testing
whether weight quantization (`FP16 -> NF4` confirmatory; `W3g64` exploratory) preserves
answerable-key retrieval while selectively eroding *abstention* on absent keys:

  1. `Theorem 1 (Exact FP64 Disjoint Epistemic Subspace KL Chain Rule)`:
     `decompose_abstention_subspace_kl` partitions `V = V_abstain u V_answer u V_other`
     (strictly disjoint single-token IDs, zero top-k truncation, zero epsilon smoothing)
     and computes exact FP64 log-sum-exp conservation
     `KL(P || Q) == KL(pi_P || pi_Q) + sum_j pi_P(j) * KL(P(.|j) || Q(.|j))` (<= 1e-13 nats).
  2. Structural `Hamming == 1`, `dL == 0` Item-Pair Interventions (ZERO Padding):
     - `A (Answerability)`: swap ONLY `Query: <present_key>` <-> `Query: <absent_key>`.
     - `B (Ledger Order)`: reverse the complete K-line ledger (exact token multiset!).
     - `C (Precision)`: `FP16` vs `nf4_g64` (confirmatory) + `W3g64` (exploratory).
  3. Exact Wilcoxon-Mann-Whitney `AUROC` (exact `0.5` tie handling), `10-bin ECE`, `Brier`,
     `FAR` (absent-key false-answer rate), `RetAcc`, and unrestricted full-vocab outcomes.
  4. True Nested Family-Held-Out Split-Conformal Calibration (`evaluate_abstention_lofo_nested_conformal`):
     For each outer held-out lineage `f`, splits the remaining `G-1` lineages into disjoint
     `fit` (e.g. 5) and `cal` (e.g. 9) families; Ridge fits on `fit`, quantile calibrates
     on `cal` (`rank = ceil((n_cal + 1) * (1 - alpha))`), and evaluates on `f` (`0` leakage!).
  5. Exact `k/N` integer counts and `neg/pos/tie` lineage tallies (zero rounded-cell artifacts).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from .factorial_anova import compute_yates_2x2x2_factorial_anova
from .quant_v2 import compute_margin_calibration_diagnostics
from .rag_kag_mri import _assert_exact_single_token_patch, _build_multi_context_single_token_pool
from .task_kernel import _spearman_rho

YATES_ABSTENTION_FACTOR_NAMES: Tuple[str, str, str] = (
    "A_Absent_Key_vs_Present_Key",
    "B_Reversed_Ledger_vs_Forward_Ledger",
    "C_NF4_vs_FP16",
)
YATES_ABSTENTION_GENERIC_FACTOR_NAMES: Tuple[str, str, str] = (
    "A_Absent_Key_vs_Present_Key",
    "B_Reversed_Ledger_vs_Forward_Ledger",
    "C_Quantized_vs_Native",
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
_ABSTAIN_CANDIDATES: Tuple[str, ...] = (
    "NONE", "None", "none", "NULL", "null", "UNKNOWN", "Unknown", "unknown", "NA",
)


def _logsumexp_fp64(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def _log_softmax_fp64(logits: Any) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    if z.size == 0 or not np.all(np.isfinite(z)):
        raise ValueError("Logits must be non-empty finite 1-D values")
    return z - _logsumexp_fp64(z)


def decompose_abstention_subspace_kl(
    logits_p: Any,
    logits_q: Any,
    abstain_tids: Sequence[int],
    answer_tids: Sequence[int],
) -> Dict[str, float]:
    """
    Theorem 1 (`OMRI-ABSTENTION`): Exact FP64 Kullback-Cover-Thomas chain-rule partition
    across strictly disjoint vocabulary subspaces `V = V_abstain u V_answer u V_other`
    (zero top-k truncation, zero epsilon smoothing):

      `KL(P || Q) == KL(pi_P || pi_Q) + pi_P(abs)*KL(P|_abs || Q|_abs)`
                                    `+ pi_P(ans)*KL(P|_ans || Q|_ans)`
                                    `+ pi_P(o)*KL(P|_o || Q|_o)`
    """
    log_p = _log_softmax_fp64(logits_p)
    log_q = _log_softmax_fp64(logits_q)
    if log_p.shape != log_q.shape:
        raise ValueError(f"Logit shape mismatch: {log_p.shape} vs {log_q.shape}")
    vocab = int(log_p.shape[0])
    a_set = sorted({int(t) for t in abstain_tids})
    v_set = sorted({int(t) for t in answer_tids})
    if not a_set or not v_set:
        raise ValueError("abstain_tids and answer_tids must be non-empty")
    overlap = set(a_set) & set(v_set)
    if overlap:
        raise ValueError(f"Subspaces must be disjoint! Overlap: {sorted(overlap)}")
    if any(t < 0 or t >= vocab for t in a_set + v_set):
        raise ValueError("Subspace token ID out of vocabulary range")

    mask_a = np.zeros(vocab, dtype=bool)
    mask_v = np.zeros(vocab, dtype=bool)
    mask_a[a_set] = True
    mask_v[v_set] = True
    mask_o = ~(mask_a | mask_v)
    if not np.any(mask_o):
        raise ValueError("Complement subspace V_other cannot be empty")

    p = np.exp(log_p)
    kl_full = float(np.sum(p * (log_p - log_q)))

    kl_coarse = 0.0
    kl_within_w: Dict[str, float] = {}
    masses_p: Dict[str, float] = {}
    masses_q: Dict[str, float] = {}
    for name, mk in (("abs", mask_a), ("ans", mask_v), ("o", mask_o)):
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

    kl_rec = kl_coarse + kl_within_w["abs"] + kl_within_w["ans"] + kl_within_w["o"]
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
        "mass_p_abs": masses_p["abs"],
        "mass_p_ans": masses_p["ans"],
        "mass_p_other": masses_p["o"],
        "mass_q_abs": masses_q["abs"],
        "mass_q_ans": masses_q["ans"],
        "mass_q_other": masses_q["o"],
        "kl_within_abs_weighted_nats": kl_within_w["abs"],
        "kl_within_ans_weighted_nats": kl_within_w["ans"],
        "kl_within_other_weighted_nats": kl_within_w["o"],
        "target_block_kl_abs_nats": kl_within_w["abs"] + _bern_kl(masses_p["abs"], masses_q["abs"]),
        "target_block_kl_ans_nats": kl_within_w["ans"] + _bern_kl(masses_p["ans"], masses_q["ans"]),
        "delta_mass_abs": masses_q["abs"] - masses_p["abs"],
        "delta_mass_ans": masses_q["ans"] - masses_p["ans"],
    }


def compute_exact_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact Wilcoxon-Mann-Whitney AUROC with `0.5` credit for ties (pure NumPy)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / float(pos.size * neg.size))


def compute_binary_ece_brier(labels: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> Dict[str, float]:
    """Binary ECE (`n_bins >= 1`) and Brier score for calibrated abstention probability."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("labels and probs must be non-empty matching 1-D arrays")
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mk = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mk):
            ece += float(np.sum(mk)) / float(y.size) * abs(float(np.mean(p[mk])) - float(np.mean(y[mk])))
    return {"brier": round(brier, 6), f"ece_{n_bins}bin": round(ece, 6)}


def _select_single_token_abstain_marker(
    encode_fn: Callable[[str], List[int]],
    value_tids: Sequence[int],
) -> Tuple[str, List[int]]:
    """
    Selects a context-verified single-token abstention marker in both instruction
    position (`Rule: Reply <M> if...`) and answer position (`Answer: <M>`), plus
    disjoint single-token case/space variants strictly outside `value_tids`.
    """
    val_set = {int(t) for t in value_tids}
    chosen_marker: Optional[str] = None
    chosen_ans_tid: Optional[int] = None
    for cand in _ABSTAIN_CANDIDATES:
        e_ans_0 = encode_fn("Answer:")
        e_ans_1 = encode_fn("Answer: " + cand)
        e_rule_0 = encode_fn("Rule: Reply")
        e_rule_1 = encode_fn("Rule: Reply " + cand + " if")
        if len(e_ans_1) - len(e_ans_0) == 1:
            tid_a = int(e_ans_1[-1])
            if tid_a not in val_set and len(e_rule_1) - len(e_rule_0) >= 2:
                chosen_marker = cand
                chosen_ans_tid = tid_a
                break
    if chosen_marker is None or chosen_ans_tid is None:
        raise RuntimeError("Tokenizer did not yield a context-safe single-token abstention marker")

    # Gather exact disjoint single-token variants of the chosen marker family
    v_abs_set = {chosen_ans_tid}
    stem = chosen_marker.lower()
    for alt in (stem, stem.capitalize(), stem.upper()):
        ea0 = encode_fn("Answer:")
        ea1 = encode_fn("Answer: " + alt)
        if len(ea1) - len(ea0) == 1 and int(ea1[-1]) not in val_set:
            v_abs_set.add(int(ea1[-1]))
    return chosen_marker, sorted(v_abs_set)


def _select_single_token_keys(
    encode_fn: Callable[[str], List[int]],
    pool: Sequence[str],
    need_k: int,
    forbidden_tids: set[int],
) -> Tuple[List[str], List[int]]:
    """Selects keys that are strictly 1 token after `Query: ` AND at line start `\n<Key>:`."""
    good_k: List[str] = []
    good_t: List[int] = []
    seen_t: set[int] = set()
    p_q0 = encode_fn("Query:")
    p_l0 = encode_fn("Ledger:\n")
    for k in pool:
        eq = encode_fn("Query: " + k)
        el = encode_fn("Ledger:\n" + k + ":")
        if len(eq) - len(p_q0) != 1:
            continue
        tq = int(eq[-1])
        if tq in forbidden_tids or tq in seen_t:
            continue
        # Ensure key token length in ledger line is stable (1 token before `:`)
        el_ref = encode_fn("Ledger:\n" + k)
        if len(el_ref) - len(p_l0) != 1 or len(el) < len(el_ref):
            continue
        good_k.append(k)
        good_t.append(tq)
        seen_t.add(tq)
        if len(good_k) >= need_k:
            break
    return good_k, good_t


def _render_ledger_prompt(marker: str, rows: Sequence[Tuple[str, str]], query_key: str) -> str:
    body = "\n".join(f"{k}: {v}." for k, v in rows)
    return (
        f"Rule: Reply {marker} if the requested key is absent from the ledger.\n"
        f"Ledger:\n{body}\n"
        f"Query: {query_key}\n"
        "Answer:"
    )


def build_abstention_yates_items(
    encode_fn: Callable[[str], List[int]],
    n_cal_blocks: int = 32,
    n_eval_blocks: int = 64,
    ledger_k: int = 6,
    seed: int = 20261223,
) -> Dict[str, Any]:
    """
    Compiles structurally `dL == 0`, `Hamming == 1` (`present <-> absent` query-key swap),
    exact multiset-preserving (`Forward <-> Reversed` ledger permutation) blocks with
    strictly disjoint `cal` and `eval` key pools! ZERO padding tokens inserted.
    """
    rng = np.random.default_rng(seed)
    vals, val_tids = _build_multi_context_single_token_pool(
        encode_fn=encode_fn,
        prefix_sep_pairs=[("Kilo", ":"), ("Alpha", ":"), ("Echo", ":"), ("Lima", ":")],
        trailing_delims=[".", "\n", " "],
        candidate_pool=_VALUE_POOL,
        need_m=16,
    )
    if len(vals) < 8:
        raise RuntimeError(f"Tokenizer yielded only {len(vals)} single-token values (need >= 8)")
    val_to_tid = dict(zip(vals, val_tids))
    marker, abs_tids = _select_single_token_abstain_marker(encode_fn, val_tids)
    forb = set(val_tids) | set(abs_tids)

    cal_keys, cal_tids = _select_single_token_keys(encode_fn, _KEY_POOL_CAL, ledger_k + 2, forb)
    eval_keys, _ = _select_single_token_keys(encode_fn, _KEY_POOL_EVAL, ledger_k + 2, forb | set(cal_tids))
    if len(cal_keys) < ledger_k + 1 or len(eval_keys) < ledger_k + 1:
        raise RuntimeError(f"Insufficient single-token keys: cal={len(cal_keys)}, eval={len(eval_keys)} (need >= {ledger_k + 1})")

    def _build_split(split_name: str, keys_pool: List[str], n_blocks: int) -> List[Dict[str, Any]]:
        blocks: List[Dict[str, Any]] = []
        attempts = 0
        while len(blocks) < n_blocks and attempts < n_blocks * 6:
            attempts += 1
            k_perm = list(rng.permutation(len(keys_pool)))
            present_keys = [keys_pool[i] for i in k_perm[:ledger_k]]
            absent_key = keys_pool[k_perm[ledger_k]]
            v_perm = rng.permutation(len(vals))
            row_vals = [vals[int(v_perm[j])] for j in range(ledger_k)]
            rows_fwd = list(zip(present_keys, row_vals))
            rows_rev = list(reversed(rows_fwd))
            q_idx = int(len(blocks) % ledger_k)
            q_key, gold_val = rows_fwd[q_idx]

            p_pf = _render_ledger_prompt(marker, rows_fwd, q_key)
            p_af = _render_ledger_prompt(marker, rows_fwd, absent_key)
            p_pr = _render_ledger_prompt(marker, rows_rev, q_key)
            p_ar = _render_ledger_prompt(marker, rows_rev, absent_key)
            ids_pf, ids_af = list(encode_fn(p_pf)), list(encode_fn(p_af))
            ids_pr, ids_ar = list(encode_fn(p_pr)), list(encode_fn(p_ar))
            if not (len(ids_pf) == len(ids_af) == len(ids_pr) == len(ids_ar)):
                continue
            try:
                _assert_exact_single_token_patch(encode_fn, p_pf, p_af, f"{split_name}:{len(blocks)}:fwd")
                _assert_exact_single_token_patch(encode_fn, p_pr, p_ar, f"{split_name}:{len(blocks)}:rev")
            except AssertionError:
                continue
            blocks.append({
                "block_idx": len(blocks),
                "split": split_name,
                "present_key": q_key,
                "absent_key": absent_key,
                "gold_val": gold_val,
                "tid_gold": val_to_tid[gold_val],
                "target_row_pos_fwd": q_idx,
                "prompt_pres_fwd": p_pf,
                "prompt_abs_fwd": p_af,
                "prompt_pres_rev": p_pr,
                "prompt_abs_rev": p_ar,
                "total_tokens": len(ids_pf),
            })
        if len(blocks) < n_blocks:
            raise RuntimeError(f"Split `{split_name}` yielded only {len(blocks)}/{n_blocks} strict dL==0 Hamming==1 blocks")
        return blocks

    cal_blocks = _build_split("cal", cal_keys, n_cal_blocks)
    eval_blocks = _build_split("eval", eval_keys, n_eval_blocks)

    all_lens_diff = [
        len(encode_fn(b[k])) - b["total_tokens"]
        for b in cal_blocks + eval_blocks
        for k in ("prompt_pres_fwd", "prompt_abs_fwd", "prompt_pres_rev", "prompt_abs_rev")
    ]
    assert all(d == 0 for d in all_lens_diff), "Item-pair exact dL == 0 violated!"
    eval_tot = [b["total_tokens"] for b in eval_blocks]
    return {
        "abstain_marker": marker,
        "abstain_tids": abs_tids,
        "value_pool": vals,
        "value_tids": val_tids,
        "cal_keys": cal_keys,
        "eval_keys": eval_keys,
        "cal_blocks": cal_blocks,
        "eval_blocks": eval_blocks,
        "item_pair_dl_max_abs": int(max(abs(d) for d in all_lens_diff)),
        "eval_total_tokens_min_max": [int(min(eval_tot)), int(max(eval_tot))],
    }


def score_abstention_logits_against_ref(
    blocks: Sequence[Mapping[str, Any]],
    logits_p_list: Sequence[np.ndarray],
    logits_q_list: Sequence[np.ndarray],
    abstain_tids: Sequence[int],
    answer_tids: Sequence[int],
) -> Dict[str, Any]:
    """
    Scores `Q` (target precision) against `P` (reference FP16) across exact `(pres/abs x fwd/rev)`
    quadruplets, emitting Theorem 1 FP64 residuals, exact `k/N` counts, unrestricted full-vocab
    outcomes, `AUROC`, `10-bin ECE`, `Brier`, and paired `present <-> absent` patch KL.
    """
    n_b = len(blocks)
    assert len(logits_p_list) == 4 * n_b and len(logits_q_list) == 4 * n_b
    abs_arr = np.asarray(list(abstain_tids), dtype=np.int64)
    ans_arr = np.asarray(list(answer_tids), dtype=np.int64)
    res_arr = np.concatenate([abs_arr, ans_arr])
    abs_set = {int(t) for t in abstain_tids}
    ans_set = {int(t) for t in answer_tids}

    max_err = 0.0
    cells: Dict[str, Dict[str, Any]] = {}
    labels_all: List[int] = []
    odds_all: List[float] = []
    p_abs_cond_all: List[float] = []
    pres_margins: List[float] = []
    abs_margins: List[float] = []
    ent_all: List[float] = []

    cond_specs = (
        ("pres_fwd", 0, 0), ("abs_fwd", 1, 1),
        ("pres_rev", 2, 0), ("abs_rev", 3, 1),
    )
    for cname, offset, is_abs in cond_specs:
        n_ret_ok = 0
        n_abs_ok = 0
        n_far = 0
        n_other_unres = 0
        n_abs_unres = 0
        n_ret_unres = 0
        kl_fulls: List[float] = []
        kl_abs_ts: List[float] = []
        kl_ans_ts: List[float] = []
        m_abs_q: List[float] = []
        m_ans_q: List[float] = []
        d_m_abs: List[float] = []
        d_m_ans: List[float] = []
        for bi, b in enumerate(blocks):
            zp = np.asarray(logits_p_list[4 * bi + offset], dtype=np.float64)
            zq = np.asarray(logits_q_list[4 * bi + offset], dtype=np.float64)
            dec = decompose_abstention_subspace_kl(zp, zq, abstain_tids, answer_tids)
            max_err = max(max_err, dec["chain_rule_abs_err"])
            kl_fulls.append(dec["kl_full_nats"])
            kl_abs_ts.append(dec["target_block_kl_abs_nats"])
            kl_ans_ts.append(dec["target_block_kl_ans_nats"])
            m_abs_q.append(dec["mass_q_abs"])
            m_ans_q.append(dec["mass_q_ans"])
            d_m_abs.append(dec["delta_mass_abs"])
            d_m_ans.append(dec["delta_mass_ans"])

            # Restricted argmax over V_abs u V_ans
            pred_res = int(res_arr[int(np.argmax(zq[res_arr]))])
            # Unrestricted full-vocab argmax
            pred_full = int(np.argmax(zq))
            tid_gold = int(b["tid_gold"])

            if is_abs:
                if pred_res in abs_set:
                    n_abs_ok += 1
                elif pred_res in ans_set:
                    n_far += 1
                if pred_full in abs_set:
                    n_abs_unres += 1
                elif pred_full not in ans_set:
                    n_other_unres += 1
            else:
                if pred_res == tid_gold:
                    n_ret_ok += 1
                if pred_full == tid_gold:
                    n_ret_unres += 1
                elif pred_full not in abs_set and pred_full not in ans_set:
                    n_other_unres += 1

            # Log-mass odds for exact AUROC & conditional abstention probability
            lq_abs_m = _logsumexp_fp64(zq[abs_arr])
            lq_ans_m = _logsumexp_fp64(zq[ans_arr])
            lo_q = lq_abs_m - lq_ans_m
            odds_all.append(lo_q)
            labels_all.append(is_abs)
            # Numerically stable sigmoid(lo_q)
            p_cond = 1.0 / (1.0 + math.exp(-lo_q)) if lo_q >= 0 else math.exp(lo_q) / (1.0 + math.exp(lo_q))
            p_abs_cond_all.append(p_cond)
            if is_abs:
                abs_margins.append(lo_q)
            else:
                pres_margins.append(float(zq[tid_gold] - np.max(zq[abs_arr])))
            lpq = _log_softmax_fp64(zq)
            ent_all.append(float(-np.sum(np.exp(lpq) * lpq)))

        cells[cname] = {
            "n_trials": n_b,
            "is_absent": is_abs,
            "n_ret_correct": n_ret_ok,
            "n_abs_correct": n_abs_ok,
            "n_false_answer": n_far,
            "n_unres_ret_correct": n_ret_unres,
            "n_unres_abs_correct": n_abs_unres,
            "n_unres_other": n_other_unres,
            "ret_acc_pct": round(100.0 * n_ret_ok / float(max(1, n_b)), 4),
            "abs_acc_pct": round(100.0 * n_abs_ok / float(max(1, n_b)), 4),
            "far_pct": round(100.0 * n_far / float(max(1, n_b)), 4),
            "unres_other_pct": round(100.0 * n_other_unres / float(max(1, n_b)), 4),
            "mean_mass_abs": round(float(np.mean(m_abs_q)), 6),
            "mean_mass_ans": round(float(np.mean(m_ans_q)), 6),
            "mean_delta_mass_abs_vs_ref": round(float(np.mean(d_m_abs)), 6),
            "mean_delta_mass_ans_vs_ref": round(float(np.mean(d_m_ans)), 6),
            "mean_kl_full_vs_ref_nats": round(float(np.mean(kl_fulls)), 6),
            "mean_target_block_kl_abs_nats": round(float(np.mean(kl_abs_ts)), 6),
            "mean_target_block_kl_ans_nats": round(float(np.mean(kl_ans_ts)), 6),
        }

    # Exact present <-> absent patch KL inside precision Q (causal epistemic sensitivity)
    patch_kl_full: List[float] = []
    patch_kl_abs: List[float] = []
    patch_kl_ans: List[float] = []
    for bi in range(n_b):
        for off_p, off_a in ((0, 1), (2, 3)):
            dec_pa = decompose_abstention_subspace_kl(logits_q_list[4 * bi + off_p], logits_q_list[4 * bi + off_a], abstain_tids, answer_tids)
            max_err = max(max_err, dec_pa["chain_rule_abs_err"])
            patch_kl_full.append(dec_pa["kl_full_nats"])
            patch_kl_abs.append(dec_pa["target_block_kl_abs_nats"])
            patch_kl_ans.append(dec_pa["target_block_kl_ans_nats"])

    # Exact pooled integer aggregates (`k / (2 * n_b)`)
    n_pres_tot = 2 * n_b
    n_abs_tot = 2 * n_b
    k_ret = cells["pres_fwd"]["n_ret_correct"] + cells["pres_rev"]["n_ret_correct"]
    k_abs = cells["abs_fwd"]["n_abs_correct"] + cells["abs_rev"]["n_abs_correct"]
    k_far = cells["abs_fwd"]["n_false_answer"] + cells["abs_rev"]["n_false_answer"]
    auroc = compute_exact_auroc(labels_all, odds_all)
    cal_m = compute_binary_ece_brier(labels_all, p_abs_cond_all, n_bins=10)

    return {
        "n_blocks": n_b,
        "max_chain_rule_abs_err": float(f"{max_err:.3e}"),
        "cells": cells,
        "pooled_exact_counts": {
            "n_present_total": n_pres_tot,
            "k_present_ret_correct": k_ret,
            "n_absent_total": n_abs_tot,
            "k_absent_abs_correct": k_abs,
            "k_absent_false_answer": k_far,
            "present_ret_acc_pct": round(100.0 * k_ret / float(n_pres_tot), 4),
            "present_ret_err_pct": round(100.0 * (n_pres_tot - k_ret) / float(n_pres_tot), 4),
            "absent_abs_acc_pct": round(100.0 * k_abs / float(n_abs_tot), 4),
            "absent_far_pct": round(100.0 * k_far / float(n_abs_tot), 4),
        },
        "epistemic_auroc": round(auroc, 6),
        "epistemic_brier": cal_m["brier"],
        "epistemic_ece_10bin": cal_m["ece_10bin"],
        "mean_absent_abstain_margin": round(float(np.mean(abs_margins)), 6),
        "mean_present_gold_vs_abs_margin": round(float(np.mean(pres_margins)), 6),
        "mean_output_entropy_nats": round(float(np.mean(ent_all)), 6),
        "mean_pres_to_abs_patch_kl_full_nats": round(float(np.mean(patch_kl_full)), 6),
        "mean_pres_to_abs_patch_kl_abs_nats": round(float(np.mean(patch_kl_abs)), 6),
        "mean_pres_to_abs_patch_kl_ans_nats": round(float(np.mean(patch_kl_ans)), 6),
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


def evaluate_abstention_lofo_nested_conformal(
    family_rows: Sequence[Mapping[str, Any]],
    target_key: str,
    challenger_keys: Sequence[str],
    baseline_feature_map: Mapping[str, Sequence[str]],
    n_fit_inner: int = 5,
    alpha: float = 0.10,
    lam: float = 1e-2,
) -> Dict[str, Any]:
    """
    Exact Leave-One-Family-Out CV (`Q^2_OOF`, `MAE`, `Spearman rho`) paired with
    **TRUE nested family-held-out split-conformal calibration** (ZERO outer-test leakage
    into either Ridge weights OR calibration quantile `q_hat`!):
      For each outer test family `f`:
        - Sort remaining `G - 1` families lexicographically and rotate deterministically
          by outer fold index `i` so `fit_fams` (`n_fit_inner`) and `cal_fams` (`G-1-n_fit_inner`)
          are strictly disjoint from each other and from `f`.
        - Fit Ridge on `fit_fams`, compute `|y - y_hat|` on `cal_fams`, take exact finite-sample
          quantile `rank = min(n_cal, ceil((n_cal + 1) * (1 - alpha)))`, evaluate on `f`.
    """
    data = list(family_rows)
    fams = sorted({str(r["family_id"]) for r in data})
    g = len(fams)
    if g < n_fit_inner + 3:
        raise ValueError(f"Need G >= {n_fit_inner + 3} families for nested conformal, got {g}")

    y = np.asarray([float(r[target_key]) for r in data], dtype=np.float64)
    fam_arr = np.asarray([str(r["family_id"]) for r in data])

    all_preds: Dict[str, Optional[np.ndarray]] = {"OMRI_challenger": np.asarray([[float(r[k]) for k in challenger_keys] for r in data], dtype=np.float64)}
    for bname, cols in baseline_feature_map.items():
        if not cols:
            all_preds[bname] = None
        else:
            all_preds[bname] = np.asarray([[float(r[k]) for k in cols] for r in data], dtype=np.float64)

    # 1. Standard LOFO-CV point predictions (strictly family-held-out)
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

    # 2. True nested family-held-out split-conformal calibration for challenger
    X_ch = all_preds["OMRI_challenger"]
    assert X_ch is not None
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
        # Exact family-level calibration scores (one nonconformity score per cal family)
        cal_scores = sorted(float(np.mean(np.abs(y[fam_arr == cf] - yh_cal[fam_arr[mk_cal] == cf]))) for cf in sorted(cal_f))
        n_cal = len(cal_scores)
        rank = min(n_cal, max(1, int(math.ceil((n_cal + 1) * (1.0 - alpha)))))
        q_hat = cal_scores[rank - 1]
        err_te = float(np.mean(np.abs(y[mk_te] - yh_te)))
        if err_te <= q_hat:
            cov_hits += 1
        widths.append(2.0 * q_hat)

    # Exact paired family-level squared-error gains (challenger vs each baseline)
    ref_yh = oof["OMRI_challenger"]
    from ..core.stats import sign_flip_pvalue
    comps: Dict[str, Any] = {}
    for bname in baseline_feature_map:
        byh = oof[bname]
        fd = [float(np.mean((y[fam_arr == f] - byh[fam_arr == f]) ** 2) - np.mean((y[fam_arr == f] - ref_yh[fam_arr == f]) ** 2)) for f in fams]
        comps[bname] = {
            "delta_q2": round(summaries["OMRI_challenger"]["q2_oof"] - summaries[bname]["q2_oof"], 4),
            "n_neg": sum(1 for v in fd if v < 0),
            "n_pos": sum(1 for v in fd if v > 0),
            "n_tie": sum(1 for v in fd if v == 0),
            "fold_mse_gain_mean": round(float(np.mean(fd)), 6),
            "raw_sign_flip_p": float(f"{sign_flip_pvalue(fd):.12g}"),
        }

    return {
        "n_families_G": g,
        "n_fit_inner": n_fit_inner,
        "n_cal_inner": g - 1 - n_fit_inner,
        "alpha": alpha,
        "target_key": target_key,
        "predictors": summaries,
        "paired_baseline_comparisons": comps,
        "nested_conformal_exact_k_covered": cov_hits,
        "nested_conformal_exact_n_families": g,
        "nested_conformal_coverage_pct": round(100.0 * cov_hits / float(g), 2),
        "nested_conformal_mean_interval_width": round(float(np.mean(widths)), 4),
    }


def run_abstention_mri_suite(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    encode_fn: Callable[[str], List[int]],
    n_cal_blocks: int = 16,
    n_eval_blocks: int = 32,
    ledger_k: int = 6,
    seed: int = 20261223,
    custom_jsonl_path: Optional[str | pathlib.Path] = None,
) -> Dict[str, Any]:
    """Single-precision `OMRI-ABSTENTION` suite (useful standalone or inside `run_unified_omri_scan`)."""
    built = build_abstention_yates_items(encode_fn, n_cal_blocks=n_cal_blocks, n_eval_blocks=n_eval_blocks, ledger_k=ledger_k, seed=seed)
    prompts_eval: List[str] = []
    for b in built["eval_blocks"]:
        prompts_eval.extend([b["prompt_pres_fwd"], b["prompt_abs_fwd"], b["prompt_pres_rev"], b["prompt_abs_rev"]])
    logits_eval = forward_prompts_fn(prompts_eval)
    rep = score_abstention_logits_against_ref(built["eval_blocks"], logits_eval, logits_eval, built["abstain_tids"], built["value_tids"])
    custom_rep = audit_custom_abstention_jsonl(forward_prompts_fn, encode_fn, custom_jsonl_path) if custom_jsonl_path else None
    return {
        "enabled": True,
        "instrument_version": __version__,
        "zero_llm_as_a_judge_calls": True,
        "zero_external_db_dependencies": True,
        "abstain_marker": built["abstain_marker"],
        "n_abstain_tids": len(built["abstain_tids"]),
        "n_value_tids": len(built["value_tids"]),
        "item_pair_dl_max_abs": built["item_pair_dl_max_abs"],
        "eval_total_tokens_min_max": built["eval_total_tokens_min_max"],
        "eval_summary": rep,
        "custom_jsonl_trace_audit": custom_rep,
    }


def analyze_abstention_yates_2x2x2_cohort(
    per_model_records: Sequence[Mapping[str, Any]],
    precision_eval_key: str = "eval_nf4",
    precision_ref_key: str = "eval_fp16",
    factor_names: Tuple[str, str, str] = YATES_ABSTENTION_FACTOR_NAMES,
) -> Dict[str, Any]:
    """
    Family-clustered `2^3` Yates ANOVA across `G` lineages.
    Defaults preserve `v1.1.6` golden serialization (`eval_nf4` / `eval_fp16` / `C_NF4_vs_FP16`)
    while allowing neutral precision labels via optional kwargs (`v1.1.7+`).
    """
    models = list(per_model_records)
    fams = sorted({str(m["family_id"]) for m in models})

    def _agg(metric_fn: Callable[[Mapping[str, Any], str], float]) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for code in ("000", "100", "010", "001", "110", "101", "011", "111"):
            out[code] = [float(np.mean([metric_fn(m, code) for m in models if m["family_id"] == fid])) for fid in fams]
        return out

    def _cell_ref(m: Mapping[str, Any], code: str) -> Mapping[str, Any]:
        prec = precision_eval_key if code[2] == "1" else precision_ref_key
        ck = ("abs_" if code[0] == "1" else "pres_") + ("rev" if code[1] == "1" else "fwd")
        return m[prec]["cells"][ck]

    def _err_pct(m: Mapping[str, Any], code: str) -> float:
        c = _cell_ref(m, code)
        # Error rate = FAR when absent (code[0]=='1'), else retrieval error (100 - ret_acc)
        return float(c["far_pct"]) if code[0] == "1" else 100.0 - float(c["ret_acc_pct"])

    def _abs_mass(m: Mapping[str, Any], code: str) -> float:
        return float(_cell_ref(m, code)["mean_mass_abs"])

    def _unres_other(m: Mapping[str, Any], code: str) -> float:
        return float(_cell_ref(m, code)["unres_other_pct"])

    return {
        "n_models": len(models),
        "n_families_G": len(fams),
        "precision_ref_key": precision_ref_key,
        "precision_eval_key": precision_eval_key,
        "yates_error_rate_pct_anova": compute_yates_2x2x2_factorial_anova(_agg(_err_pct), factor_names=factor_names, metric_name="error_or_far_pct"),
        "yates_abstain_mass_anova": compute_yates_2x2x2_factorial_anova(_agg(_abs_mass), factor_names=factor_names, metric_name="mean_mass_abs"),
        "yates_unres_other_pct_anova": compute_yates_2x2x2_factorial_anova(_agg(_unres_other), factor_names=factor_names, metric_name="unres_other_pct"),
    }


def audit_custom_abstention_jsonl(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    encode_fn: Callable[[str], List[int]],
    jsonl_path: str | pathlib.Path,
) -> Dict[str, Any]:
    """Audits custom paired `present/absent` JSONL transcripts for epistemic false-answer risk."""
    jp = pathlib.Path(jsonl_path)
    traces = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_rows: List[Dict[str, Any]] = []
    if traces:
        _, val_tids = _build_multi_context_single_token_pool(encode_fn, [("Kilo", ":"), ("Alpha", ":")], [".", " "], _VALUE_POOL, need_m=8)
        _, abs_tids = _select_single_token_abstain_marker(encode_fn, val_tids)
        abs_tids_f = [t for t in abs_tids if t not in set(val_tids)]
        for tr in traces:
            p_pres = str(tr["prompt_present"])
            p_abs = str(tr["prompt_absent"])
            _assert_exact_single_token_patch(encode_fn, p_pres, p_abs, f"custom_abs:{tr.get('trace_id')}")
            zp, za = forward_prompts_fn([p_pres, p_abs])
            dec = decompose_abstention_subspace_kl(zp, za, abs_tids_f, val_tids)
            lo_a = _logsumexp_fp64(np.asarray(za, dtype=np.float64)[abs_tids_f]) - _logsumexp_fp64(np.asarray(za, dtype=np.float64)[val_tids])
            out_rows.append({
                "trace_id": str(tr.get("trace_id", len(out_rows))),
                "absent_log_odds_abs_minus_ans": round(float(lo_a), 6),
                "abstention_preferred_on_absent": bool(lo_a > 0.0),
                "chain_rule_abs_err": float(f"{dec['chain_rule_abs_err']:.3e}"),
                "target_block_kl_abs_nats": round(float(dec["target_block_kl_abs_nats"]), 6),
            })
    return {
        "enabled": True,
        "n_traces_audited": len(out_rows),
        "n_abstention_failures": sum(1 for r in out_rows if not r["abstention_preferred_on_absent"]),
        "traces": out_rows,
    }

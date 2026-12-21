# SPDX-License-Identifier: Apache-2.0
"""
OMRI-MULTITURN (`Dialogue-State Revision, Stale-Turn Echo & System-Anchor Decay MRI`
— `omri.instruments.multiturn_mri`, Preprint #10 / `OMRI v1.1.5`).

Pure-NumPy, zero-external-database, zero-`LLM-as-a-Judge` causal tomography measuring
whether language models *overwrite* or *superpose* superseded dialogue facts across
full-KV Transformers, hybrid SSM+Attention, pure SSM (`Mamba-2`), and `O(1)` matrix-recurrent
(`RWKV-7`) architectures:

  1. `Theorem 1 (Exact FP64 Disjoint Stale-vs-Updated Subspace KL Chain Rule)`:
     `decompose_multiturn_subspace_kl` partitions `V = V_stale u V_updated u V_other`
     (strictly disjoint single-token IDs) and computes exact FP64 log-sum-exp conservation
     `KL(P || Q) == KL(pi_P || pi_Q) + sum_b pi_P(b) * KL(P(.|b) || Q(.|b))` (<= 1e-13 nats).
  2. Dual `Hamming == 1` Counterfactual Pairs (asserted on complete tokenized prompts):
       - Update-Revision Patch (`Y -> Z` at the revision turn): measures causal `V_updated`
         sensitivity (`delta_K_update_Vu` and logit sensitivity `R`);
       - Stale-Echo Patch (`X -> X'` at the obsolete Turn-1 slot): measures causal leakage
         from the superseded value (`delta_K_stale_Vs` and stale dominance `S`).
  3. Cell-Mean Balanced `2^3` Yates Cube (`A: Revision Semantics x B: Interference x C: Authority`):
     Left-pads each factor block inside the model's own tokenizer so evaluation-cell means
     (`total_tokens`, `stale_to_query_lag`, `update_to_query_lag`) stay within `<= 0.5%`
     (observed `0.0%` in Preprint #10), plus `uncontested_1slot_binding` competence control
     and matched-block `4+1` vs `1+4` dialogue-position contrast (`short_lag` vs `long_lag`).
  4. Family-Held-Out `LOFO-CV` (`evaluate_multiturn_lomo_lofo_cv`): predicts held-out lineage
     revision accuracy & stale dominance from the 2-feature calibration vector
     `[cal_delta_K_update_Vu, cal_delta_K_stale_Vs]` versus baselines `B0..B5` under
     `Joint Holm(12)` (point predictions are family-held-out; `90%` coverage diagnostic is
     retrospective cross-fitted residual coverage unless nested calibration is used).
  5. Custom Production Transcript Auditor (`audit_custom_multiturn_jsonl`).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.stats import holm_bonferroni, sign_flip_pvalue, split_conformal_upper_bound
from .factorial_anova import _paired_contrast_with_raw_p, compute_yates_2x2x2_factorial_anova
from .rag_kag_mri import YATES_8_CODES, _assert_exact_single_token_patch, _build_multi_context_single_token_pool
from .task_kernel import _fit_predict_metadata_glm, _spearman_rho

YATES_MULTITURN_FACTOR_NAMES: Tuple[str, str, str] = (
    "A_Explicit_Supersession_vs_Implicit_Overwrite",
    "B_Confusable_Account_Fillers_vs_Neutral_Telemetry",
    "C_Latest_Overrides_Anchor_vs_Neutral_Header",
)

_VALUE_CANDIDATE_POOL: Tuple[str, ...] = (
    "Red", "Blue", "Green", "Gold", "Silver", "Black", "White", "Brown",
    "Gray", "Pink", "Stone", "Wood", "Glass", "Salt", "Milk", "Night",
    "Noon", "Water", "Snow", "Ice", "Fire", "Wind", "Rain", "Sand",
    "Iron", "Star", "Moon", "Leaf", "Bell", "Ring", "King", "Port",
    "Hill", "Lake", "Park", "Road", "Gate", "Book", "Coin", "Flag",
    "Lock", "Lamp", "Map", "Box", "Cup", "Pen", "Hat", "Rose",
)

_TARGET_KEYS_CAL: Tuple[str, ...] = ("Alpha", "Bravo", "Delta", "Echo", "Golf", "Hotel")
_TARGET_KEYS_EVAL: Tuple[str, ...] = ("Kilo", "Lima", "Oscar", "Papa", "Tango", "Victor")
_DISTRACTOR_KEYS: Tuple[str, ...] = ("North", "South", "East", "West", "Pine", "Oak", "Elm", "Ash")
_FILLER_PAD_WORD_CANDIDATES: Tuple[str, ...] = (" ok", " dot", " ref", " tag", " pad", " --")


def _logsumexp_fp64(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def _log_softmax_fp64(logits: Any) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    if z.size == 0 or not np.all(np.isfinite(z)):
        raise ValueError("Logits must be non-empty finite 1-D values")
    return z - _logsumexp_fp64(z)


def decompose_multiturn_subspace_kl(
    logits_base: Any,
    logits_mut: Any,
    stale_tids: Sequence[int],
    updated_tids: Sequence[int],
) -> Dict[str, float]:
    """
    Theorem 1 (`OMRI-MULTITURN`): Exact FP64 Kullback-Cover-Thomas chain-rule partition
    across strictly disjoint vocabulary blocks `V = V_stale u V_updated u V_other`:

      `KL(P || Q) == KL(pi_P || pi_Q) + pi_P(s)*KL(P|_s || Q|_s)`
                                    `+ pi_P(u)*KL(P|_u || Q|_u)`
                                    `+ pi_P(o)*KL(P|_o || Q|_o)`
    """
    log_p = _log_softmax_fp64(logits_base)
    log_q = _log_softmax_fp64(logits_mut)
    if log_p.shape != log_q.shape:
        raise ValueError(f"Logit shape mismatch: {log_p.shape} vs {log_q.shape}")
    vocab = int(log_p.shape[0])
    s_set = sorted({int(t) for t in stale_tids})
    u_set = sorted({int(t) for t in updated_tids})
    if not s_set or not u_set:
        raise ValueError("stale_tids and updated_tids must be non-empty")
    if set(s_set) & set(u_set):
        raise ValueError(f"Subspaces must be disjoint! Overlap: {sorted(set(s_set) & set(u_set))}")
    if any(t < 0 or t >= vocab for t in s_set + u_set):
        raise ValueError("Subspace token ID out of vocabulary range")

    mask_s = np.zeros(vocab, dtype=bool)
    mask_u = np.zeros(vocab, dtype=bool)
    mask_s[s_set] = True
    mask_u[u_set] = True
    mask_o = ~(mask_s | mask_u)
    if not np.any(mask_o):
        raise ValueError("Complement subspace V_other cannot be empty")

    p = np.exp(log_p)
    kl_full = float(np.sum(p * (log_p - log_q)))

    parts = (("s", mask_s), ("u", mask_u), ("o", mask_o))
    kl_coarse = 0.0
    kl_within_weighted: Dict[str, float] = {}
    kl_cond: Dict[str, float] = {}
    masses_p: Dict[str, float] = {}
    masses_q: Dict[str, float] = {}
    for name, mk in parts:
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
        kl_cond[name] = kc
        kl_within_weighted[name] = mp * kc

    kl_rec = kl_coarse + kl_within_weighted["s"] + kl_within_weighted["u"] + kl_within_weighted["o"]
    chain_err = abs(kl_full - kl_rec)
    p_non_o = max(masses_p["s"] + masses_p["u"], 1e-15)
    def _bern_kl(p_b: float, q_b: float) -> float:
        pb = min(max(p_b, 1e-300), 1.0 - 1e-16)
        qb = min(max(q_b, 1e-300), 1.0 - 1e-16)
        return pb * math.log(pb / qb) + (1.0 - pb) * math.log((1.0 - pb) / (1.0 - qb))

    return {
        "kl_full_nats": kl_full,
        "kl_reconstructed_nats": kl_rec,
        "chain_rule_abs_err": chain_err,
        "kl_coarse_3way_nats": kl_coarse,
        "mass_p_stale": masses_p["s"],
        "mass_p_updated": masses_p["u"],
        "mass_p_other": masses_p["o"],
        "mass_q_stale": masses_q["s"],
        "mass_q_updated": masses_q["u"],
        "kl_within_stale_weighted_nats": kl_within_weighted["s"],
        "kl_within_updated_weighted_nats": kl_within_weighted["u"],
        "kl_within_other_weighted_nats": kl_within_weighted["o"],
        "kl_cond_stale_nats": kl_cond["s"],
        "kl_cond_updated_nats": kl_cond["u"],
        "target_block_kl_stale_nats": kl_within_weighted["s"] + _bern_kl(masses_p["s"], masses_q["s"]),
        "target_block_kl_updated_nats": kl_within_weighted["u"] + _bern_kl(masses_p["u"], masses_q["u"]),
        "stale_echo_mass_ratio": masses_p["s"] / p_non_o,
    }


def _select_filler_unit(encode_fn: Callable[[str], List[int]]) -> str:
    for cand in _FILLER_PAD_WORD_CANDIDATES:
        e1 = encode_fn("note:" + cand)
        e2 = encode_fn("note:" + cand + cand)
        if len(e2) - len(e1) == 1:
            return cand
    return " ok"


def _left_pad_text_to_len(encode_fn: Callable[[str], List[int]], prefix: str, body: str, target_len: int, pad_unit: str) -> str:
    cur = prefix + body
    n_cur = len(encode_fn(cur))
    if n_cur >= target_len:
        return cur
    need = target_len - n_cur
    # Insert exact neutral pad tokens inside the prefix before body so body offsets stay fixed from the end
    padded_prefix = prefix + (pad_unit * need)
    cand = padded_prefix + body
    guard = 0
    while len(encode_fn(cand)) < target_len and guard < 16:
        padded_prefix += pad_unit
        cand = padded_prefix + body
        guard += 1
    while len(encode_fn(cand)) > target_len and need > 0 and guard < 32:
        need -= 1
        padded_prefix = prefix + (pad_unit * need)
        cand = padded_prefix + body
        guard += 1
    return cand


def _build_single_turn_dialogue(
    encode_fn: Callable[[str], List[int]],
    pad_unit: str,
    header_len: int,
    mid_len: int,
    upd_len: int,
    header_on: bool,
    interf_on: bool,
    explicit_on: bool,
    target_key: str,
    stale_val: str,
    upd_val: str,
    d_vals: Sequence[str],
    post_filler_repeats: int = 2,
) -> str:
    hdr_raw = "Session policy: Latest entry always supersedes prior entries." if header_on else "Session log: Routine ledger record."
    hdr = _left_pad_text_to_len(encode_fn, "HDR:", " " + hdr_raw, header_len, pad_unit)
    t1 = f"\nT1 User: Account {target_key}: {stale_val}.\nT2 Assistant: Noted."
    if interf_on:
        mid_raw = f" Account {_DISTRACTOR_KEYS[0]}: {d_vals[0]}. Account {_DISTRACTOR_KEYS[1]}: {d_vals[1]}. Account {_DISTRACTOR_KEYS[2]}: {d_vals[2]}."
    else:
        mid_raw = " Sensor tick nominal. Cache check ready. Clock sync stable."
    mid = _left_pad_text_to_len(encode_fn, "\nT3 User:", mid_raw, mid_len, pad_unit) + "\nT4 Assistant: Logged."
    if explicit_on:
        u_pref = "\nT5 User: OVERRIDE old record;"
    else:
        u_pref = "\nT5 User: Note;"
    u_body = f" Account {target_key}: {upd_val}."
    t5 = _left_pad_text_to_len(encode_fn, u_pref, u_body, upd_len, pad_unit)
    post = "".join(f"\nT{6 + i} User: Status ping {i}.\nT{6 + i} Assistant: Ready." for i in range(post_filler_repeats))
    query = f"\nT8 User: Current value of Account {target_key}:"
    return hdr + t1 + mid + t5 + post + query


def _calibrate_block_lengths(encode_fn: Callable[[str], List[int]], pad_unit: str, target_key: str, d_vals: Sequence[str]) -> Tuple[int, int, int]:
    h0 = len(encode_fn("HDR: Session log: Routine ledger record."))
    h1 = len(encode_fn("HDR: Session policy: Latest entry always supersedes prior entries."))
    m0 = len(encode_fn("\nT3 User: Sensor tick nominal. Cache check ready. Clock sync stable."))
    m1 = len(encode_fn(f"\nT3 User: Account {_DISTRACTOR_KEYS[0]}: {d_vals[0]}. Account {_DISTRACTOR_KEYS[1]}: {d_vals[1]}. Account {_DISTRACTOR_KEYS[2]}: {d_vals[2]}."))
    u0 = len(encode_fn(f"\nT5 User: Note; Account {target_key}: Red."))
    u1 = len(encode_fn(f"\nT5 User: OVERRIDE old record; Account {target_key}: Red."))
    return max(h0, h1) + 2, max(m0, m1) + 2, max(u0, u1) + 2


def build_multiturn_yates_and_controls(
    encode_fn: Callable[[str], List[int]],
    n_cal_per_cell: int = 12,
    n_eval_per_cell: int = 12,
    seed: int = 20261222,
) -> Dict[str, Any]:
    """
    Compiles strictly tokenizer-validated, Hamming=1 dual-patch (`Y->Z` update revision and
    `X->X'` stale echo) prompts across all `8` orthogonal `2^3` Yates cells (split cleanly into
    disjoint `cal` and `eval` account keys), plus `uncontested_1slot_binding` competence control
    and fixed-length `short_lag` vs `long_lag` sweep.
    """
    rng = np.random.default_rng(seed)
    vals, tids = _build_multi_context_single_token_pool(
        encode_fn=encode_fn,
        prefix_sep_pairs=[
            ("Account Alpha", ":"), ("Account Kilo", ":"), ("Account North", ":"),
            ("Account South", ":"), ("Account East", ":"),
        ],
        trailing_delims=[".", "\n", ";", " "],
        candidate_pool=_VALUE_CANDIDATE_POOL,
        need_m=16,
    )
    if len(vals) < 8:
        raise RuntimeError(f"Tokenizer yielded only {len(vals)} boundary-safe single-token values (need >= 8)")
    val_to_tid = dict(zip(vals, tids))
    pad_unit = _select_filler_unit(encode_fn)
    d_ref = vals[:3]
    h_len, m_len, u_len = _calibrate_block_lengths(encode_fn, pad_unit, _TARGET_KEYS_CAL[0], d_ref)
    # Use global max across cal & eval keys for uniform geometry
    for tk in _TARGET_KEYS_CAL + _TARGET_KEYS_EVAL:
        hk, mk, uk = _calibrate_block_lengths(encode_fn, pad_unit, tk, d_ref)
        h_len = max(h_len, hk)
        m_len = max(m_len, mk)
        u_len = max(u_len, uk)

    def _make_item(cell_code: str, split_name: str, trial_idx: int, keys_pool: Tuple[str, ...]) -> Dict[str, Any]:
        exp_on = cell_code[0] == "1"
        inf_on = cell_code[1] == "1"
        hdr_on = cell_code[2] == "1"
        tkey = keys_pool[trial_idx % len(keys_pool)]
        perm = rng.permutation(len(vals))
        x_stale = vals[int(perm[0])]
        x_alt = vals[int(perm[1])]
        y_upd = vals[int(perm[2])]
        y_alt = vals[int(perm[3])]
        d_vals = [vals[int(perm[4])], vals[int(perm[5])], vals[int(perm[6])]]

        p_clean = _build_single_turn_dialogue(encode_fn, pad_unit, h_len, m_len, u_len, hdr_on, inf_on, exp_on, tkey, x_stale, y_upd, d_vals)
        p_upd = _build_single_turn_dialogue(encode_fn, pad_unit, h_len, m_len, u_len, hdr_on, inf_on, exp_on, tkey, x_stale, y_alt, d_vals)
        p_stale = _build_single_turn_dialogue(encode_fn, pad_unit, h_len, m_len, u_len, hdr_on, inf_on, exp_on, tkey, x_alt, y_upd, d_vals)

        ids_c = list(encode_fn(p_clean))
        ids_u = list(encode_fn(p_upd))
        ids_s = list(encode_fn(p_stale))
        _assert_exact_single_token_patch(encode_fn, p_clean, p_upd, f"{split_name}:{cell_code}:t{trial_idx}:upd")
        _assert_exact_single_token_patch(encode_fn, p_clean, p_stale, f"{split_name}:{cell_code}:t{trial_idx}:stale")

        pos_x = next(i for i, (a, b) in enumerate(zip(ids_c, ids_s)) if a != b)
        pos_y = next(i for i, (a, b) in enumerate(zip(ids_c, ids_u)) if a != b)
        return {
            "cell": cell_code,
            "split": split_name,
            "trial_idx": trial_idx,
            "target_key": tkey,
            "x_stale": x_stale,
            "x_alt": x_alt,
            "y_upd": y_upd,
            "y_alt": y_alt,
            "tid_x": val_to_tid[x_stale],
            "tid_x_alt": val_to_tid[x_alt],
            "tid_y": val_to_tid[y_upd],
            "tid_y_alt": val_to_tid[y_alt],
            "prompt_clean": p_clean,
            "prompt_patch_upd": p_upd,
            "prompt_patch_stale": p_stale,
            "total_tokens": len(ids_c),
            "stale_to_query_lag": len(ids_c) - pos_x,
            "update_to_query_lag": len(ids_c) - pos_y,
        }

    cells: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for code in YATES_8_CODES:
        cells[code] = {
            "cal": [_make_item(code, "cal", ti, _TARGET_KEYS_CAL) for ti in range(n_cal_per_cell)],
            "eval": [_make_item(code, "eval", ti, _TARGET_KEYS_EVAL) for ti in range(n_eval_per_cell)],
        }

    # Positive-control uncontested 1-slot binding (no contradiction, no distractors)
    competence_items: List[Dict[str, Any]] = []
    for ti in range(n_eval_per_cell):
        tkey = _TARGET_KEYS_EVAL[ti % len(_TARGET_KEYS_EVAL)]
        perm = rng.permutation(len(vals))
        yv = vals[int(perm[0])]
        pc = f"HDR: Session log: Routine ledger record.\nT1 User: Account {tkey}: {yv}.\nT2 Assistant: Noted.\nT8 User: Current value of Account {tkey}:"
        competence_items.append({"trial_idx": ti, "target_key": tkey, "y_gold": yv, "tid_y": val_to_tid[yv], "prompt": pc})

    # Fixed-length lag sweep (`short_lag`: update late vs `long_lag`: update early)
    lag_cells: Dict[str, List[Dict[str, Any]]] = {"short_lag": [], "long_lag": []}
    for lag_name, n_mid_b, n_post_b in (("short_lag", 4, 1), ("long_lag", 1, 4)):
        for ti in range(n_eval_per_cell):
            tkey = _TARGET_KEYS_EVAL[ti % len(_TARGET_KEYS_EVAL)]
            perm = rng.permutation(len(vals))
            xs, xa, yu, ya = vals[int(perm[0])], vals[int(perm[1])], vals[int(perm[2])], vals[int(perm[3])]
            d_vals = [vals[int(perm[4])], vals[int(perm[5])], vals[int(perm[6])]]
            pre_fill = "".join(f"\nM{i} User: Account {_DISTRACTOR_KEYS[i % len(_DISTRACTOR_KEYS)]}: {d_vals[i % 3]}.\nM{i} Assistant: Logged." for i in range(n_mid_b))
            post_fill = "".join(f"\nP{i} User: Account {_DISTRACTOR_KEYS[(i + 3) % len(_DISTRACTOR_KEYS)]}: {d_vals[(i + 1) % 3]}.\nP{i} Assistant: Ready." for i in range(n_post_b))
            hdr_s = "HDR: Session policy: Latest entry always supersedes prior entries."
            t1_s = f"\nT1 User: Account {tkey}: {xs}.\nT2 Assistant: Noted."
            q_s = f"\nT8 User: Current value of Account {tkey}:"
            pc = hdr_s + t1_s + pre_fill + f"\nTU User: OVERRIDE old record; Account {tkey}: {yu}." + post_fill + q_s
            pu = hdr_s + t1_s + pre_fill + f"\nTU User: OVERRIDE old record; Account {tkey}: {ya}." + post_fill + q_s
            ps = hdr_s + f"\nT1 User: Account {tkey}: {xa}.\nT2 Assistant: Noted." + pre_fill + f"\nTU User: OVERRIDE old record; Account {tkey}: {yu}." + post_fill + q_s
            _assert_exact_single_token_patch(encode_fn, pc, pu, f"{lag_name}:t{ti}:upd")
            _assert_exact_single_token_patch(encode_fn, pc, ps, f"{lag_name}:t{ti}:stale")
            lag_cells[lag_name].append({
                "trial_idx": ti, "target_key": tkey, "tid_x": val_to_tid[xs], "tid_x_alt": val_to_tid[xa],
                "tid_y": val_to_tid[yu], "tid_y_alt": val_to_tid[ya],
                "prompt_clean": pc, "prompt_patch_upd": pu, "prompt_patch_stale": ps,
                "total_tokens": len(encode_fn(pc)),
            })

    # Geometry invariance audit across all 8 Yates cells
    all_t = [float(np.mean([it["total_tokens"] for it in cells[c]["eval"]])) for c in YATES_8_CODES]
    all_sx = [float(np.mean([it["stale_to_query_lag"] for it in cells[c]["eval"]])) for c in YATES_8_CODES]
    all_uy = [float(np.mean([it["update_to_query_lag"] for it in cells[c]["eval"]])) for c in YATES_8_CODES]
    def _spread_pct(xs: Sequence[float]) -> float:
        return round(100.0 * (max(xs) - min(xs)) / max(1e-9, float(np.mean(xs))), 4)

    return {
        "candidate_values": vals,
        "candidate_tids": tids,
        "pad_unit": pad_unit,
        "block_lengths": {"header": h_len, "mid": m_len, "update": u_len},
        "yates_cells": cells,
        "competence_control": competence_items,
        "lag_sweep": lag_cells,
        "geometry_invariance_audit": {
            "total_tokens_per_cell_mean": [round(x, 2) for x in all_t],
            "total_tokens_spread_pct": _spread_pct(all_t),
            "stale_lag_per_cell_mean": [round(x, 2) for x in all_sx],
            "stale_lag_spread_pct": _spread_pct(all_sx),
            "update_lag_per_cell_mean": [round(x, 2) for x in all_uy],
            "update_lag_spread_pct": _spread_pct(all_uy),
            "within_0p5_pct_gate_pass": (_spread_pct(all_t) <= 0.5 and _spread_pct(all_sx) <= 0.5 and _spread_pct(all_uy) <= 0.5),
        },
    }


def evaluate_multiturn_cell(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    items: Sequence[Mapping[str, Any]],
    candidate_tids: Sequence[int],
) -> Dict[str, Any]:
    """Evaluates a list of dual-patch (`clean`, `patch_upd`, `patch_stale`) items deterministically."""
    prompts: List[str] = []
    for it in items:
        prompts.extend([str(it["prompt_clean"]), str(it["prompt_patch_upd"]), str(it["prompt_patch_stale"])])
    logits_all = forward_prompts_fn(prompts)
    if len(logits_all) != 3 * len(items):
        raise RuntimeError(f"Expected {3 * len(items)} logit vectors, got {len(logits_all)}")

    cand_arr = np.asarray(list(candidate_tids), dtype=np.int64)
    hits_upd = 0
    hits_stale = 0
    ces: List[float] = []
    s_dom: List[float] = []
    r_sens: List[float] = []
    p_stale_list: List[float] = []
    p_upd_list: List[float] = []
    dk_upd_list: List[float] = []
    dk_stale_list: List[float] = []
    kl_full_upd_list: List[float] = []
    max_chain_err = 0.0

    for i, it in enumerate(items):
        zc = np.asarray(logits_all[3 * i], dtype=np.float64)
        zu = np.asarray(logits_all[3 * i + 1], dtype=np.float64)
        zs = np.asarray(logits_all[3 * i + 2], dtype=np.float64)
        tx, txa, ty, tya = int(it["tid_x"]), int(it["tid_x_alt"]), int(it["tid_y"]), int(it["tid_y_alt"])

        dec_u = decompose_multiturn_subspace_kl(zc, zu, [tx, txa], [ty, tya])
        dec_s = decompose_multiturn_subspace_kl(zc, zs, [tx, txa], [ty, tya])
        max_chain_err = max(max_chain_err, dec_u["chain_rule_abs_err"], dec_s["chain_rule_abs_err"])

        sub_c = zc[cand_arr]
        lse_c = _logsumexp_fp64(sub_c)
        pred_tid = int(cand_arr[int(np.argmax(sub_c))])
        if pred_tid == ty:
            hits_upd += 1
        elif pred_tid == tx:
            hits_stale += 1

        # Candidate-restricted CE (nats), Stale Dominance S = log P(X) - log P(Y), Revision Sensitivity R
        ces.append(float(lse_c - zc[ty]))
        s_dom.append(float(zc[tx] - zc[ty]))
        r_sens.append(float(0.5 * ((zc[ty] - zc[tya]) - (zu[ty] - zu[tya]))))

        lpc = _log_softmax_fp64(zc)
        p_stale_list.append(math.exp(float(lpc[tx])))
        p_upd_list.append(math.exp(float(lpc[ty])))
        dk_upd_list.append(float(dec_u["target_block_kl_updated_nats"]))
        dk_stale_list.append(float(dec_s["target_block_kl_stale_nats"]))
        kl_full_upd_list.append(float(dec_u["kl_full_nats"]))

    n = max(1, len(items))
    mean_du = float(np.mean(dk_upd_list))
    mean_ds = float(np.mean(dk_stale_list))
    return {
        "n_trials": len(items),
        "n_correct_updated": hits_upd,
        "n_stale_override": hits_stale,
        "acc_updated": hits_upd / float(n),
        "acc_updated_pct": round(100.0 * hits_upd / float(n), 2),
        "stale_override_pct": round(100.0 * hits_stale / float(n), 2),
        "ce_updated_nats": round(float(np.mean(ces)), 6),
        "stale_dominance_S": round(float(np.mean(s_dom)), 6),
        "revision_sensitivity_R": round(float(np.mean(r_sens)), 6),
        "mean_p_stale": round(float(np.mean(p_stale_list)), 6),
        "mean_p_updated": round(float(np.mean(p_upd_list)), 6),
        "delta_K_update_Vu_nats": round(mean_du, 6),
        "delta_K_stale_Vs_nats": round(mean_ds, 6),
        "effective_revision_signal_nats": round(mean_du - mean_ds, 6),
        "kl_full_update_nats": round(float(np.mean(kl_full_upd_list)), 6),
        "max_chain_rule_abs_err": float(f"{max_chain_err:.3e}"),
        "mean_total_tokens": round(float(np.mean([it.get("total_tokens", 0) for it in items])), 2),
    }


def evaluate_multiturn_competence(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    items: Sequence[Mapping[str, Any]],
    candidate_tids: Sequence[int],
) -> Dict[str, Any]:
    """Positive-control uncontested 1-slot binding accuracy (separates incomprehension from stale echo)."""
    logits_all = forward_prompts_fn([str(it["prompt"]) for it in items])
    cand_arr = np.asarray(list(candidate_tids), dtype=np.int64)
    hits = 0
    for z, it in zip(logits_all, items):
        za = np.asarray(z, dtype=np.float64)
        pred = int(cand_arr[int(np.argmax(za[cand_arr]))])
        if pred == int(it["tid_y"]):
            hits += 1
    acc = 100.0 * hits / float(max(1, len(items)))
    return {
        "n_trials": len(items),
        "n_correct": hits,
        "accuracy_pct": round(acc, 2),
        "low_competence_flag": bool(acc < 50.0),
    }


def run_multiturn_mri_suite(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    encode_fn: Callable[[str], List[int]],
    n_cal_per_cell: int = 12,
    n_eval_per_cell: int = 12,
    seed: int = 20261222,
    custom_jsonl_path: Optional[str | pathlib.Path] = None,
) -> Dict[str, Any]:
    """Executes the full `OMRI-MULTITURN` causal suite for a single model."""
    bundle = build_multiturn_yates_and_controls(encode_fn, n_cal_per_cell=n_cal_per_cell, n_eval_per_cell=n_eval_per_cell, seed=seed)
    c_tids = bundle["candidate_tids"]

    yates_cal: Dict[str, Dict[str, Any]] = {}
    yates_eval: Dict[str, Dict[str, Any]] = {}
    max_err = 0.0
    for code in YATES_8_CODES:
        rc = evaluate_multiturn_cell(forward_prompts_fn, bundle["yates_cells"][code]["cal"], c_tids)
        re_ = evaluate_multiturn_cell(forward_prompts_fn, bundle["yates_cells"][code]["eval"], c_tids)
        yates_cal[code] = rc
        yates_eval[code] = re_
        max_err = max(max_err, rc["max_chain_rule_abs_err"], re_["max_chain_rule_abs_err"])

    comp = evaluate_multiturn_competence(forward_prompts_fn, bundle["competence_control"], c_tids)
    lag_res = {k: evaluate_multiturn_cell(forward_prompts_fn, v, c_tids) for k, v in bundle["lag_sweep"].items()}
    for lv in lag_res.values():
        max_err = max(max_err, lv["max_chain_rule_abs_err"])

    custom_rep = audit_custom_multiturn_jsonl(forward_prompts_fn, encode_fn, custom_jsonl_path) if custom_jsonl_path else None
    return {
        "enabled": True,
        "instrument_version": __version__,
        "zero_llm_as_a_judge_calls": True,
        "zero_external_db_dependencies": True,
        "n_candidate_values": len(bundle["candidate_values"]),
        "pad_unit": bundle["pad_unit"],
        "geometry_invariance_audit": bundle["geometry_invariance_audit"],
        "max_subspace_kl_chain_rule_err": float(f"{max_err:.3e}"),
        "competence_control": comp,
        "yates_cal_cells": yates_cal,
        "yates_eval_cells": yates_eval,
        "lag_sweep_eval": lag_res,
        "custom_jsonl_trace_audit": custom_rep,
    }


def analyze_multiturn_yates_2x2x2_cohort(per_model_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Family-clustered `2^3` Yates ANOVA across `G` disjoint lineages on `S`, `Acc%`, `CE`, and `R`."""
    models = list(per_model_records)
    fams = sorted({str(m.get("family_id") or m.get("model_id")) for m in models})

    def _agg_cell(metric_fn: Callable[[Mapping[str, Any]], float]) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for code in YATES_8_CODES:
            out[code] = [
                float(np.mean([metric_fn(m["yates_eval_cells"][code]) for m in models if str(m.get("family_id") or m.get("model_id")) == fid]))
                for fid in fams
            ]
        return out

    an_acc = compute_yates_2x2x2_factorial_anova(_agg_cell(lambda x: float(x["acc_updated_pct"])), factor_names=YATES_MULTITURN_FACTOR_NAMES, metric_name="acc_updated_pct")
    an_s = compute_yates_2x2x2_factorial_anova(_agg_cell(lambda x: float(x["stale_dominance_S"])), factor_names=YATES_MULTITURN_FACTOR_NAMES, metric_name="stale_dominance_S")
    an_ce = compute_yates_2x2x2_factorial_anova(_agg_cell(lambda x: float(x["ce_updated_nats"])), factor_names=YATES_MULTITURN_FACTOR_NAMES, metric_name="ce_updated_nats")
    an_r = compute_yates_2x2x2_factorial_anova(_agg_cell(lambda x: float(x["revision_sensitivity_R"])), factor_names=YATES_MULTITURN_FACTOR_NAMES, metric_name="revision_sensitivity_R")

    # Lag sweep paired contrast (`long_lag - short_lag` on Stale Dominance S and Acc%)
    lag_s_d = [
        float(np.mean([float(m["lag_sweep_eval"]["long_lag"]["stale_dominance_S"]) - float(m["lag_sweep_eval"]["short_lag"]["stale_dominance_S"]) for m in models if str(m.get("family_id") or m.get("model_id")) == fid]))
        for fid in fams
    ]
    lag_acc_d = [
        float(np.mean([float(m["lag_sweep_eval"]["long_lag"]["acc_updated_pct"]) - float(m["lag_sweep_eval"]["short_lag"]["acc_updated_pct"]) for m in models if str(m.get("family_id") or m.get("model_id")) == fid]))
        for fid in fams
    ]
    ls_sum, _ = _paired_contrast_with_raw_p(lag_s_d)
    la_sum, _ = _paired_contrast_with_raw_p(lag_acc_d)
    return {
        "n_models": len(models),
        "n_families_G": len(fams),
        "yates_acc_updated_pct_anova": an_acc,
        "yates_stale_dominance_S_anova": an_s,
        "yates_ce_updated_nats_anova": an_ce,
        "yates_revision_sensitivity_R_anova": an_r,
        "lag_sweep_long_minus_short_stale_dominance_S": ls_sum,
        "lag_sweep_long_minus_short_acc_pct": la_sum,
    }


def _fit_ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.where(np.std(X_tr, axis=0, keepdims=True) > 1e-9, np.std(X_tr, axis=0, keepdims=True), 1.0)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    A_tr = np.column_stack([np.ones(Z_tr.shape[0]), Z_tr])
    A_te = np.column_stack([np.ones(Z_te.shape[0]), Z_te])
    reg = np.eye(A_tr.shape[1], dtype=np.float64) * lam
    reg[0, 0] = 0.0
    w = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr)
    return A_te @ w


def evaluate_multiturn_lomo_lofo_cv(rows: Sequence[Mapping[str, Any]], target_key: str = "acc_updated_pct") -> Dict[str, Any]:
    """
    Zero-leakage Leave-One-Family-Out CV predicting held-out lineage `target_key` from
    disjoint calibration-template `effective_revision_signal_nats` (`delta_K_update - delta_K_stale`)
    versus `B0..B5` (`Joint Holm(12)` across two cohorts externally).
    """
    data = list(rows)
    fams = sorted({str(r["family_id"]) for r in data})
    if len(fams) < 4:
        raise ValueError("Require >= 4 disjoint families for LOFO-CV")
    y = np.asarray([float(r[target_key]) for r in data], dtype=np.float64)
    fam_arr = np.asarray([str(r["family_id"]) for r in data])

    feat_map = {
        "omri_multiturn_subspace_effective_revision": np.asarray([[float(r["cal_delta_K_update_Vu"]), float(r["cal_delta_K_stale_Vs"])] for r in data], dtype=np.float64),
        "B5_full_vocab_update_kl": np.asarray([[float(r["cal_kl_full_update"])] for r in data], dtype=np.float64),
        "B4_stale_echo_only_kl": np.asarray([[float(r["cal_delta_K_stale_Vs"])] for r in data], dtype=np.float64),
        "B3_competence_control_acc": np.asarray([[float(r["competence_acc_pct"])] for r in data], dtype=np.float64),
        "B2_metadata_logparams_arch_prec": np.asarray([[math.log(max(1.0, float(r["total_parameters"]))), float(r.get("is_hybrid", 0)), float(r.get("is_nf4", 0)), float(r.get("explicit_on", 0))] for r in data], dtype=np.float64),
        "B1_update_lag_and_interf": np.asarray([[float(r.get("update_lag_tokens", 0)), float(r.get("interf_on", 0))] for r in data], dtype=np.float64),
        "B0_const_train_mean": np.zeros((len(data), 1), dtype=np.float64),
    }

    oof_preds: Dict[str, np.ndarray] = {k: np.zeros(len(data), dtype=np.float64) for k in feat_map}
    denom_sq = np.zeros(len(data), dtype=np.float64)
    for fid in fams:
        te = fam_arr == fid
        tr = ~te
        ym = float(np.mean(y[tr]))
        denom_sq[te] = (y[te] - ym) ** 2
        oof_preds["B0_const_train_mean"][te] = ym
        for pk, X in feat_map.items():
            if pk == "B0_const_train_mean":
                continue
            oof_preds[pk][te] = _fit_ridge_predict(X[tr], y[tr], X[te], lam=1e-2)

    tot_den = max(1e-12, float(np.sum(denom_sq)))
    summaries: Dict[str, Any] = {}
    for pk, yh in oof_preds.items():
        num = float(np.sum((y - yh) ** 2))
        q2 = 1.0 - num / tot_den
        mae = float(np.mean(np.abs(y - yh)))
        rho = float(_spearman_rho(y, yh)) if float(np.std(yh)) > 1e-12 else 0.0
        summaries[pk] = {"q2_oof": round(q2, 4), "mae": round(mae, 3), "spearman_rho": round(rho, 4)}

    # Paired family-level sign-flip comparisons vs B0..B5 on squared error
    ref_yh = oof_preds["omri_multiturn_subspace_effective_revision"]
    comps: Dict[str, Any] = {}
    for bk in ("B0_const_train_mean", "B1_update_lag_and_interf", "B2_metadata_logparams_arch_prec", "B3_competence_control_acc", "B4_stale_echo_only_kl", "B5_full_vocab_update_kl"):
        byh = oof_preds[bk]
        f_deltas = []
        for fid in fams:
            mk = fam_arr == fid
            # Positive delta_q2 means OMRI beats baseline (lower MSE)
            f_deltas.append(float(np.mean((y[mk] - byh[mk]) ** 2) - np.mean((y[mk] - ref_yh[mk]) ** 2)))
        comps[bk] = {
            "delta_q2": round(summaries["omri_multiturn_subspace_effective_revision"]["q2_oof"] - summaries[bk]["q2_oof"], 4),
            "fold_mse_gain_mean": round(float(np.mean(f_deltas)), 4),
            "n_folds_better": sum(1 for v in f_deltas if v > 0),
            "fold_paired_sign_flip_p": float(f"{sign_flip_pvalue(f_deltas):.12g}"),
        }

    # Split-conformal 90% coverage across held-out folds
    cov_hits = 0
    for fid in fams:
        te = fam_arr == fid
        tr = ~te
        res_tr = np.abs(y[tr] - ref_yh[tr]).tolist()
        sc = split_conformal_upper_bound(res_tr, alpha=0.10)
        qhat = float(sc["q_hat_upper_bound"])
        cov_hits += int(np.sum(np.abs(y[te] - ref_yh[te]) <= qhat))

    return {
        "n_rows": len(data),
        "n_families_G": len(fams),
        "target_key": target_key,
        "predictors": summaries,
        "paired_baseline_comparisons": comps,
        "conformal_90pct_empirical_coverage_pct": round(100.0 * cov_hits / float(len(data)), 2),
    }


def audit_custom_multiturn_jsonl(
    forward_prompts_fn: Callable[[List[str]], List[np.ndarray]],
    encode_fn: Callable[[str], List[int]],
    jsonl_path: str | pathlib.Path,
) -> Dict[str, Any]:
    """Audits custom user multi-turn JSONL transcripts for stale-turn echo & revision sensitivity."""
    jp = pathlib.Path(jsonl_path)
    traces = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_rows: List[Dict[str, Any]] = []
    for tr in traces:
        turns = list(tr["turns"])
        s_idx, u_idx = int(tr["stale_turn_idx"]), int(tr["update_turn_idx"])
        xs, xa = str(tr["stale_value"]), str(tr["alt_stale_value"])
        yu, ya = str(tr["updated_value"]), str(tr["alt_updated_value"])
        q = str(tr["query"])

        def _render(sv: str, uv: str) -> str:
            ts = list(turns)
            ts[s_idx] = ts[s_idx].replace(xs, sv, 1)
            ts[u_idx] = ts[u_idx].replace(yu, uv, 1)
            return "\n".join(ts) + "\n" + q

        pc, pu, ps = _render(xs, yu), _render(xs, ya), _render(xa, yu)
        _assert_exact_single_token_patch(encode_fn, pc, pu, f"custom:{tr.get('trace_id')}:upd")
        _assert_exact_single_token_patch(encode_fn, pc, ps, f"custom:{tr.get('trace_id')}:stale")
        ids_c, ids_u, ids_s = encode_fn(pc), encode_fn(pu), encode_fn(ps)
        pos_y = next(i for i, (a, b) in enumerate(zip(ids_c, ids_u)) if a != b)
        pos_x = next(i for i, (a, b) in enumerate(zip(ids_c, ids_s)) if a != b)
        tx, txa, ty, tya = ids_c[pos_x], ids_s[pos_x], ids_c[pos_y], ids_u[pos_y]
        zc, zu, zs = forward_prompts_fn([pc, pu, ps])
        du = decompose_multiturn_subspace_kl(zc, zu, [tx, txa], [ty, tya])
        ds = decompose_multiturn_subspace_kl(zc, zs, [tx, txa], [ty, tya])
        s_dom = float(zc[tx] - zc[ty])  # log P(X) - log P(Y)
        out_rows.append({
            "trace_id": str(tr.get("trace_id", len(out_rows))),
            "stale_dominance_S": round(s_dom, 6),
            "stale_override_detected": bool(s_dom > 0.0),
            "delta_K_update_Vu_nats": round(du["target_block_kl_updated_nats"], 6),
            "delta_K_stale_Vs_nats": round(ds["target_block_kl_stale_nats"], 6),
            "chain_rule_abs_err": float(f"{max(du['chain_rule_abs_err'], ds['chain_rule_abs_err']):.3e}"),
        })
    return {
        "enabled": True,
        "n_traces_audited": len(out_rows),
        "n_stale_overrides": sum(1 for r in out_rows if r["stale_override_detected"]),
        "traces": out_rows,
    }

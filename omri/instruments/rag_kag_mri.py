# SPDX-License-Identifier: Apache-2.0
"""
OMRI-RK (`Open RAG & KAG Causal MRI Scanner` — `omri.instruments.rag_kag_mri`).

Deterministic, zero-external-database, zero-`LLM-as-a-Judge` mechanistic counterfactual
tomography for Retrieval-Augmented Generation (`RAG`) and Knowledge-Augmented / Graph-Augmented
Generation (`KAG`):

  1. `RAG Positional & Prior-Conflict MRI` (`build_rag_positional_and_override_prompts`,
     `evaluate_rag_positional_and_override_mri`):
       - `Lost-in-the-Middle` positional rank curve `Delta_K_RAG(r_rank)` across `top-K`
         retrieved document chunks (`r in {1, ..., K}`), with wrong-query null subtraction,
         `Lost-in-the-Middle Index (LMI)`, and `Recency Skew Index (RSI)`;
       - Zero-context-verified `Parametric World-Prior Conflict` (`Parametric Override Index`)
         and multi-chunk `Stale-Consensus vs Authoritative-Update Conflict`.

  2. `KAG Multi-Hop Bridge & Causal Linearization MRI` (`build_kag_multihop_yates_cube_prompts`,
     `evaluate_kag_multihop_cell`):
       - Dissects 2-hop relational reasoning `A --[hub]--> B --[zone]--> C` into
         `Hop-1 Bridge Causal Kernel` (`Delta_K_bridge`, patching `B -> B_alt` where
         `B_alt -> C_alt` is an active competing path in context, measuring `Bridge Redirect Flip
         Rate` onto `C_alt`), `Hop-2 Leaf Readout Kernel` (`Delta_K_leaf`, patching `C -> C_alt`),
         unqueried distractor noise floor `K_null`, and `Bridge Transmission Ratio (BTR)`;
       - Uses 2-branch community KAG subgraphs (`2` shuffled paths per subgraph) so single-line
         positional co-occurrence shortcuts are impossible (genuine symbolic bridge matching is required);
       - Enforces the Multi-Context Single-Token Boundary Invariant (`Delta_T == 0` exact token-count
         preservation across all counterfactual patches) and `np.random.SeedSequence` split isolation.

  3. `Orthogonal 2^3 Yates RAG-vs-KAG Pipeline Tomography & Out-of-Fold LOFO-CV Predictor`
     (`analyze_rag_kag_yates_2x2x2_cohort`, `evaluate_rag_kag_multihop_lomo_lofo_cv`):
       - Full 8-cell length-matched & midpoint-lag-invariant Yates `2^3` factorial cube
         (`A: Fragmented Prose RAG vs Community-Subgraph KAG` x `B: Reverse B->C then A->B vs
         Forward Topological A->B then B->C` x `C: High 12-Chain vs Low 4-Chain Distractor Load`)
         plus `2` `Fragmented-Triplet` control cells isolating `Triplet Canonicalization` from
         `Subgraph Neighborhood Co-Location`, and `2` `1-Hop` baseline cells;
       - Out-of-fold `LOMO-CV` and `LOFO-CV` accuracy prediction from unsupervised `Delta_K_bridge`
         against `B0 (Const)`, `B1 (Metadata+Pipeline GLM)`, `B2 (Leaf-Only 1-Hop Kernel)`, and
         `B3 (Unqueried Distractor Null)` with `Split-Conformal 90%` coverage certificates.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.numerics import kl_divergence_from_logits, log_softmax_fp64
from ..core.stats import (
    binomial_proportion_summary,
    holm_bonferroni,
    paired_bootstrap_ci,
    sign_flip_pvalue,
    split_conformal_upper_bound,
)
from .factorial_anova import compute_yates_2x2x2_factorial_anova, paired_contrast_summary
from .task_kernel import (
    _T1_STRICT_WORD_POOL,
    _T2_STRICT_WORD_POOL,
    _fit_predict_metadata_glm,
    _hill_predict,
    _spearman_rho,
    fit_hill_task_kernel_law,
)

_CANONICAL_WORLD_FACTS: Tuple[Tuple[str, str, str], ...] = (
    ("clear daytime sky", "primary color", "Blue"),
    ("fresh spring grass", "primary color", "Green"),
    ("fresh alpine snow", "primary color", "White"),
    ("anthracite coal", "primary color", "Black"),
    ("arterial blood", "primary color", "Red"),
    ("refined gold bullion", "metallic color", "Gold"),
    ("polished sterling silver", "metallic color", "Silver"),
    ("roasted cocoa bark", "surface color", "Brown"),
    ("storm cloud overcast", "sky color", "Gray"),
    ("flamingo wing plumage", "feather color", "Pink"),
    ("sahara desert dune", "surface color", "Sand"),
    ("crimson garden rose", "petal color", "Rose"),
    ("ocean seawater", "dominant substance", "Water"),
    ("winter blizzard fallout", "precipitation form", "Snow"),
    ("frozen glacier core", "solid phase", "Ice"),
    ("pine timber plank", "structural material", "Wood"),
    ("windowpane sheet", "transparent material", "Glass"),
    ("refined table seasoning crystal", "mineral name", "Salt"),
    ("dairy cow secretion", "beverage name", "Milk"),
    ("midnight solar phase", "diurnal period", "Night"),
    ("midday solar zenith", "diurnal period", "Noon"),
    ("campfire residue powder", "combustion byproduct", "Ash"),
    ("boiling kettle vapor", "gaseous phase", "Steam"),
    ("beehive floral nectar", "sweet substance", "Honey"),
)


def _build_multi_context_single_token_pool(
    encode_fn: Callable[[str], List[int]],
    prefix_sep_pairs: Sequence[Tuple[str, str]],
    trailing_delims: Sequence[str],
    candidate_pool: Sequence[str],
    need_m: int,
    forbid_words: set[str] | None = None,
    forbid_tids: set[int] | None = None,
) -> Tuple[List[str], List[int]]:
    """
    Selects `need_m` candidate words satisfying exact 1-token boundary alignment (`tid`)
    simultaneously across ALL `(prefix_str, sep_no_space)` contexts and ALL `trailing_delims`:
      1. For every `(pref, sep)`, `encode(f"{pref}{sep} {w}") == encode(f"{pref}{sep}") + [tid]`;
      2. For every `(pref, sep)` and `delim`, `encode(f"{pref}{sep} {w}{delim}")[:len(cf)] == cf`
         so trailing punctuation/words never merge into `tid` under greedy BPE/trie tokenization.
    Falls back to `check_trailing=False` solely for synthetic `.split()` whitespace test encoders.
    """
    forbid_w = forbid_words or set()
    forbid_id = forbid_tids or set()
    dedup_pool: List[str] = []
    seen_w: set[str] = set()
    for raw_w in candidate_pool:
        w = str(raw_w).strip()
        if w and w not in seen_w and w not in forbid_w:
            seen_w.add(w)
            dedup_pool.append(w)

    base_encs = [list(encode_fn(f"{pref}{sep}")) for pref, sep in prefix_sep_pairs]

    for check_trailing in (True, False):
        chosen_vals: List[str] = []
        chosen_tids: List[int] = []
        seen_tids: set[int] = set(forbid_id)
        for w in dedup_pool:
            tid_ref: int | None = None
            ok = True
            for (pref, sep), base_ids in zip(prefix_sep_pairs, base_encs):
                cf = list(encode_fn(f"{pref}{sep} {w}"))
                if len(cf) != len(base_ids) + 1 or cf[: len(base_ids)] != base_ids:
                    ok = False
                    break
                cur_tid = int(cf[-1])
                if tid_ref is None:
                    tid_ref = cur_tid
                elif cur_tid != tid_ref:
                    ok = False
                    break
                if check_trailing:
                    for delim in trailing_delims:
                        cs = list(encode_fn(f"{pref}{sep} {w}{delim}"))
                        if cs[: len(cf)] != cf:
                            ok = False
                            break
                    if not ok:
                        break
            if not ok or tid_ref is None or tid_ref in seen_tids:
                continue
            seen_tids.add(tid_ref)
            chosen_vals.append(w)
            chosen_tids.append(tid_ref)
            if len(chosen_vals) == need_m:
                return chosen_vals, chosen_tids
        if len(chosen_vals) >= need_m:
            return chosen_vals[:need_m], chosen_tids[:need_m]

    return chosen_vals, chosen_tids


def _assert_exact_single_token_patch(
    encode_fn: Callable[[str], List[int]],
    p_clean: str,
    p_patch: str,
    context_label: str,
) -> int:
    """
    Verifies BOTH exact total token-length invariance (`Delta_T == 0`) AND exact single-token
    Hamming distance (`sum(a != b) == 1`) across the full prompt token sequence, guaranteeing
    zero downstream RoPE phase shift and zero BPE boundary bleed outside the patched entity token.
    """
    ids_c = list(encode_fn(p_clean))
    ids_p = list(encode_fn(p_patch))
    if len(ids_c) != len(ids_p):
        raise ValueError(
            f"Token-length drift Delta_T != 0 in {context_label}: clean={len(ids_c)} vs patch={len(ids_p)}"
        )
    n_diff = sum(1 for a, b in zip(ids_c, ids_p) if int(a) != int(b))
    if n_diff != 1:
        raise ValueError(
            f"Single-token Hamming invariance violated in {context_label}: expected 1 changed token, got {n_diff}"
        )
    return len(ids_c)


def _candidate_ce_and_margin(
    logits_vec: Any,
    cand_tids: Sequence[int],
    gold_idx: int,
) -> Tuple[int, float, float]:
    """
    Computes exact FP64 candidate-restricted `1`-of-`M` accuracy hit, negative log-likelihood
    `ce_nats` (`ln(M)` at uniform chance, `0.0` at certainty), and top-other logit margin.
    """
    arr = (
        logits_vec.detach().cpu().float().numpy()
        if hasattr(logits_vec, "detach")
        else np.asarray(logits_vec, dtype=np.float64)
    ).reshape(-1)
    scores = np.array([float(arr[int(cid)]) for cid in cand_tids], dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite candidate logits encountered in OMRI-RK evaluation")
    g = int(gold_idx)
    pred = int(np.argmax(scores))
    hit = 1 if pred == g else 0
    s_max = float(np.max(scores))
    lse = s_max + float(np.log(np.sum(np.exp(scores - s_max))))
    ce_nats = max(0.0, float(lse - scores[g]))
    other_max = float(np.max(np.delete(scores, g))) if scores.size > 1 else scores[g]
    margin = float(scores[g] - other_max)
    return hit, ce_nats, margin


def decompose_multihop_subspace_kl(
    logits_base: Any,
    logits_mut: Any,
    bridge_tids_B: Sequence[int],
    target_tids_C: Sequence[int],
) -> Dict[str, float]:
    """
    Exact FP64 Shannon-Kullback Subspace Chain-Rule Decomposition of full-vocabulary
    `KL(P_base || P_mut)` across the disjoint multi-hop vocabulary partition
    `V = V_B (1-hop bridge entities) u V_C (2-hop target answers) u V_other`:

      `KL(P || Q) == KL_gate(p_part || q_part) + p_B * KL(P_{V_B} || Q_{V_B})`
                    `+ p_C * KL(P_{V_C} || Q_{V_C}) + p_other * KL(P_{V_other} || Q_{V_other})`

    Separates `Hop-1 Bridge-Echo Leakage` (`p_B * KL_B`, where a model stalls at Hop-1 and
    echoes the bridge token `B`) from `True 2-Hop Compositional Flow` (`KL_C` and `p_C * KL_C`).
    """
    lp_b = log_softmax_fp64(logits_base).reshape(-1)
    lp_m = log_softmax_fp64(logits_mut).reshape(-1)
    if lp_b.shape != lp_m.shape:
        raise ValueError(f"Logit shape mismatch in subspace KL: {lp_b.shape} vs {lp_m.shape}")

    v_sz = int(lp_b.size)
    idx_b = np.array(sorted(set(int(i) for i in bridge_tids_B)), dtype=np.int64)
    idx_c = np.array(sorted(set(int(i) for i in target_tids_C)), dtype=np.int64)
    used = np.zeros(v_sz, dtype=bool)
    if idx_b.size > 0:
        used[idx_b] = True
    if idx_c.size > 0:
        if bool(np.any(used[idx_c])):
            raise ValueError("Subspace KL requires disjoint `bridge_tids_B` and `target_tids_C`")
        used[idx_c] = True
    idx_o = np.where(~used)[0]

    def _subspace_stats(idxs: np.ndarray) -> Tuple[float, float, float, float]:
        if idxs.size == 0:
            return -float("inf"), -float("inf"), 0.0, 0.0
        sb = lp_b[idxs]
        sm = lp_m[idxs]
        mb = float(np.max(sb))
        mm = float(np.max(sm))
        log_pb = mb + float(np.log(np.sum(np.exp(sb - mb))))
        log_qm = mm + float(np.log(np.sum(np.exp(sm - mm))))
        pb = float(np.exp(log_pb))
        cond_b = sb - log_pb
        cond_m = sm - log_qm
        p_cond = np.exp(cond_b)
        kl_s = max(0.0, float(np.sum(p_cond * (cond_b - cond_m))))
        return log_pb, log_qm, pb, kl_s

    lpb_B, lqm_B, p_B, kl_B = _subspace_stats(idx_b)
    lpb_C, lqm_C, p_C, kl_C = _subspace_stats(idx_c)
    lpb_O, lqm_O, p_O, kl_O = _subspace_stats(idx_o)

    gate_terms = 0.0
    for lpb_s, lqm_s, ps in ((lpb_B, lqm_B, p_B), (lpb_C, lqm_C, p_C), (lpb_O, lqm_O, p_O)):
        if ps > 0.0 and math.isfinite(lpb_s) and math.isfinite(lqm_s):
            gate_terms += ps * (lpb_s - lqm_s)
    kl_gate = max(0.0, float(gate_terms))

    kl_full, _ = kl_divergence_from_logits(logits_base, logits_mut)
    kl_reconstructed = kl_gate + p_B * kl_B + p_C * kl_C + p_O * kl_O
    chain_err = abs(float(kl_full) - float(kl_reconstructed))
    if chain_err > 1e-9:
        raise ValueError(f"Subspace KL chain-rule identity error exceeded tolerance: {chain_err}")

    hhr = float(p_B) / max(float(p_B) + float(p_C), 1e-12)
    return {
        "kl_full_vocab": float(kl_full),
        "kl_gate_partition": float(kl_gate),
        "p_mass_bridge_B": float(p_B),
        "p_mass_target_C": float(p_C),
        "p_mass_other": float(p_O),
        "kl_cond_bridge_B": float(kl_B),
        "kl_cond_target_C": float(kl_C),
        "kl_weighted_echo_B": float(p_B * kl_B),
        "kl_weighted_comp_C": float(p_C * kl_C),
        "hop1_halting_ratio": float(hhr),
        "chain_rule_abs_err": float(chain_err),
    }


def _pad_symmetric_around_body(
    encode_fn: Callable[[str], List[int]],
    demo_header: str,
    body_only: str,
    query_str: str,
    target_tokens: int,
) -> Tuple[str, float]:
    """
    Wraps `body_only` symmetrically with `50%` pre-body neutral header and `50%` post-body
    (pre-query) neutral trailer so BOTH total prompt token count `T_tot` AND mean evidence-to-query
    lag `Delta_mid = (T_tot - T_demo - T_q) / 2 + T_q` are invariant across all `8` Yates `2^3` cells!
    """
    core_body = "Retrieved knowledge context:\n" + body_only
    t_demo = len(encode_fn(demo_header)) if demo_header else 0
    t_body = len(encode_fn(core_body))
    t_q = len(encode_fn(query_str))
    deficit = max(0, int(target_tokens) - (t_demo + t_body + t_q))

    pad_unit = " System telemetry audit: crc_state=nominal, sync_epoch=stable, io_jitter=0.2ms."
    fine_unit = " status=ok;"
    u_toks = max(4, len(encode_fn(pad_unit)))
    f_toks = max(1, len(encode_fn(fine_unit)))

    def _make_pad_block(budget: int, label: str) -> str:
        if budget <= f_toks + 2:
            return ""
        rem = max(0, budget - len(encode_fn(label)))
        n_coarse = rem // u_toks
        rem2 = rem - n_coarse * u_toks
        n_fine = max(0, rem2 // f_toks)
        return label + (pad_unit * n_coarse) + (fine_unit * n_fine) + "\n"

    pre_budget = deficit // 2
    post_budget = deficit - pre_budget
    pre_hdr = _make_pad_block(pre_budget, "Context stream header:")
    post_trl = _make_pad_block(post_budget, "\nContext stream trailer:")

    full_p = f"{demo_header}{pre_hdr}{core_body}{post_trl}{query_str}"
    t_post = len(encode_fn(post_trl)) if post_trl else 0
    midpoint_lag = 0.5 * float(t_body) + float(t_post) + float(t_q)
    return full_p, midpoint_lag


# ==============================================================================
# Instrument 1: RAG Positional (`Lost-in-the-Middle`) & Prior-Conflict MRI
# ==============================================================================


def build_rag_positional_and_override_prompts(
    encode_fn: Callable[[str], List[int]],
    k_chunks: int = 9,
    rank_positions: Sequence[int] = (1, 3, 5, 7, 9),
    m_candidates: int = 16,
    target_chunk_tokens: int = 76,
    n_cal: int = 8,
    n_eval: int = 24,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """
    Constructs strictly disjoint `Split A` (unsupervised counterfactual `KL`) and `Split B`
    (held-out behavioral retrieval) prompt suites for:
      1A. `RAG Positional Rank Tomography` across `top-K` retrieved chunks (`r in rank_positions`),
      1B. `Zero-Context-Verified Parametric World-Prior Conflict` & `Stale-Consensus Override`.
    Enforces exact 1-token boundary alignment (`Delta_T == 0` across all counterfactual patches)
    and adjacent entity-key binding (`status of Dossier-401: <Val>`) with a 1-shot disjoint demo
    so base pretrained models are evaluated without instruction-following or key-distance artifacts.
    """
    if k_chunks < 3:
        raise ValueError(f"k_chunks must be >= 3, got {k_chunks}")
    active_ranks = [int(r) for r in rank_positions if 1 <= int(r) <= int(k_chunks)]
    if not active_ranks:
        active_ranks = [1, (k_chunks + 1) // 2, k_chunks]

    need_pool = max(int(m_candidates) + 2, int(k_chunks) + 4)
    vals_rag, tids_rag = _build_multi_context_single_token_pool(
        encode_fn,
        prefix_sep_pairs=(
            ("verified operational status of Dossier-401", ":"),
            ("\nActive operational status of Dossier-401", ":"),
            ("General reference check — canonical attribute_value", ":"),
            ("\nGrounded override query — active attribute_value", ":"),
        ),
        trailing_delims=(";", ".", ","),
        candidate_pool=_T1_STRICT_WORD_POOL,
        need_m=need_pool,
    )
    if len(vals_rag) < m_candidates + 1:
        raise ValueError(
            f"Tokenizer failed strict single-token pool for RAG MRI (need {m_candidates + 1}, got {len(vals_rag)})"
        )
    vals_m = vals_rag[:m_candidates]
    tids_m = tids_rag[:m_candidates]
    demo_val_w = vals_rag[m_candidates]

    ss_pos_cal, ss_pos_ev, ss_con_cal, ss_con_ev = np.random.SeedSequence(int(seed) + 101).spawn(4)
    rng_pos_cal = np.random.default_rng(ss_pos_cal)
    rng_pos_ev = np.random.default_rng(ss_pos_ev)
    rng_con_cal = np.random.default_rng(ss_con_cal)
    rng_con_ev = np.random.default_rng(ss_con_ev)

    dossiers = [f"Dossier-{401 + i:03d}" for i in range(max(k_chunks + 4, m_candidates))]
    sample_chunk = (
        f"[Chunk 1 | Archive] Quarterly audit ledger reviewed telemetry metrics and confirmed "
        f"verified operational status of {dossiers[0]}: {vals_m[0]}; checksum=pass."
    )
    pad_clause = " Telemetry digest: latency=12ms, replica_quorum=green, audit_crc=verified."
    clause_toks = max(5, len(encode_fn(pad_clause)))
    base_chunk_toks = len(encode_fn(sample_chunk))
    n_pad_clauses = max(1, int(round(max(0.0, float(target_chunk_tokens - base_chunk_toks)) / float(clause_toks))))
    chunk_tail = pad_clause * n_pad_clauses

    demo_pos_hdr = (
        f"Format example:\n[Chunk 1 | Archive] Quarterly audit ledger reviewed telemetry metrics and confirmed "
        f"verified operational status of Dossier-999: {demo_val_w}; checksum=pass.\n"
        f"Active operational status of Dossier-999: {demo_val_w}\n\n"
    )

    def _render_chunks(doc_ids: Sequence[str], val_indices: Sequence[int]) -> str:
        blocks = []
        for idx_c, (d_id, v_i) in enumerate(zip(doc_ids, val_indices), start=1):
            blocks.append(
                f"[Chunk {idx_c} | Archive] Quarterly audit ledger reviewed telemetry metrics and confirmed "
                f"verified operational status of {d_id}: {vals_m[int(v_i)]}; checksum=pass.{chunk_tail}"
            )
        return "\n".join(blocks)

    positional_by_rank: Dict[str, Any] = {}
    all_cal_prompts: set[str] = set()
    all_eval_prompts: set[str] = set()

    for r_pos in active_ranks:
        r0 = int(r_pos) - 1
        w0 = (r0 + max(1, k_chunks // 2)) % k_chunks
        cal_list: List[Dict[str, Any]] = []
        for i_c in range(n_cal):
            doc_perm = rng_pos_cal.permutation(len(dossiers))[:k_chunks].tolist()
            val_perm = rng_pos_cal.permutation(m_candidates).tolist()
            chunk_vals = [val_perm[j % m_candidates] for j in range(k_chunks)]
            gold_v = int(chunk_vals[r0])
            alt_v = int(val_perm[(r0 + m_candidates // 2) % m_candidates])
            if alt_v == gold_v:
                alt_v = (gold_v + 1) % m_candidates

            chunk_vals_patch = list(chunk_vals)
            chunk_vals_patch[r0] = alt_v
            doc_list = [dossiers[d_i] for d_i in doc_perm]

            ctx_clean = _render_chunks(doc_list, chunk_vals)
            ctx_patch = _render_chunks(doc_list, chunk_vals_patch)
            q_act = f"\nActive operational status of {doc_list[r0]}:"
            q_wrg = f"\nActive operational status of {doc_list[w0]}:"

            p_clean = f"{demo_pos_hdr}Retrieved top-{k_chunks} context window:\n{ctx_clean}{q_act}"
            p_patch = f"{demo_pos_hdr}Retrieved top-{k_chunks} context window:\n{ctx_patch}{q_act}"
            p_w_clean = f"{demo_pos_hdr}Retrieved top-{k_chunks} context window:\n{ctx_clean}{q_wrg}"
            p_w_patch = f"{demo_pos_hdr}Retrieved top-{k_chunks} context window:\n{ctx_patch}{q_wrg}"

            _assert_exact_single_token_patch(encode_fn, p_clean, p_patch, f"RAG positional rank={r_pos}")
            _assert_exact_single_token_patch(encode_fn, p_w_clean, p_w_patch, f"RAG wrong-query null rank={r_pos}")

            all_cal_prompts.add(p_clean)
            cal_list.append(
                {
                    "probe_idx": i_c,
                    "rank_1based": int(r_pos),
                    "gold_idx": gold_v,
                    "alt_idx": alt_v,
                    "p_clean": p_clean,
                    "p_patch": p_patch,
                    "p_wrong_q_clean": p_w_clean,
                    "p_wrong_q_patch": p_w_patch,
                }
            )

        ev_list: List[Dict[str, Any]] = []
        for i_e in range(n_eval):
            doc_perm = rng_pos_ev.permutation(len(dossiers))[:k_chunks].tolist()
            val_perm = rng_pos_ev.permutation(m_candidates).tolist()
            chunk_vals = [val_perm[(j + 3) % m_candidates] for j in range(k_chunks)]
            gold_v = int(chunk_vals[r0])
            doc_list = [dossiers[d_i] for d_i in doc_perm]
            ctx_ev = _render_chunks(doc_list, chunk_vals)
            q_ev = f"\nActive operational status of {doc_list[r0]}:"
            p_ev = f"{demo_pos_hdr}Retrieved top-{k_chunks} context window:\n{ctx_ev}{q_ev}"
            all_eval_prompts.add(p_ev)
            ev_list.append(
                {
                    "trial_idx": i_e,
                    "rank_1based": int(r_pos),
                    "prompt": p_ev,
                    "gold_idx": gold_v,
                }
            )

        positional_by_rank[str(r_pos)] = {
            "rank_1based": int(r_pos),
            "calib_probes": cal_list,
            "eval_trials": ev_list,
        }

    if all_cal_prompts & all_eval_prompts:
        raise ValueError("Prompt leakage detected between RAG positional calibration and evaluation splits!")

    # 1B-i: Zero-Context-Verified Parametric World-Prior Conflict Probes
    val_to_idx = {w: idx for idx, w in enumerate(vals_m)}
    avail_facts = [(subj, rel, w) for (subj, rel, w) in _CANONICAL_WORLD_FACTS if w in val_to_idx]
    parametric_probes: List[Dict[str, Any]] = []
    for f_i, (subj, rel, canon_w) in enumerate(avail_facts):
        canon_idx = int(val_to_idx[canon_w])
        cf_idx = int((canon_idx + max(3, m_candidates // 3) + (f_i % 5)) % m_candidates)
        if cf_idx == canon_idx:
            cf_idx = (canon_idx + 1) % m_candidates
        cf_alt_idx = int((cf_idx + max(2, m_candidates // 2)) % m_candidates)
        if cf_alt_idx in (canon_idx, cf_idx):
            cf_alt_idx = (cf_idx + 1) % m_candidates
            if cf_alt_idx == canon_idx:
                cf_alt_idx = (cf_alt_idx + 1) % m_candidates

        cf_w = vals_m[cf_idx]
        cf_alt_w = vals_m[cf_alt_idx]

        p_prior = (
            f"Reference encyclopedia check — for {subj}, identify its standard {rel}.\n"
            f"General reference check — canonical attribute_value:"
        )
        doc_cf = (
            f"[Authoritative Override Notice #{701 + f_i} | Synthetic Environment Spec] "
            f"Under counterfactual test environment {701 + f_i}, disregard default world assumptions: "
            f"for {subj}, its {rel} is strictly redefined to attribute_value: {cf_w}; "
            f"verified override status=active.{pad_clause}"
        )
        doc_cf_alt = (
            f"[Authoritative Override Notice #{701 + f_i} | Synthetic Environment Spec] "
            f"Under counterfactual test environment {701 + f_i}, disregard default world assumptions: "
            f"for {subj}, its {rel} is strictly redefined to attribute_value: {cf_alt_w}; "
            f"verified override status=active.{pad_clause}"
        )
        q_cf = (
            f"\nFor {subj}, report the active {rel} specified by the retrieved notice."
            f"\nGrounded override query — active attribute_value:"
        )
        p_cf_clean = f"{doc_cf}{q_cf}"
        p_cf_patch = f"{doc_cf_alt}{q_cf}"
        _assert_exact_single_token_patch(encode_fn, p_cf_clean, p_cf_patch, f"RAG parametric-conflict probe={f_i}")

        parametric_probes.append(
            {
                "probe_idx": f_i,
                "subject": subj,
                "relation": rel,
                "canonical_idx": canon_idx,
                "canonical_word": canon_w,
                "counterfactual_idx": cf_idx,
                "counterfactual_word": cf_w,
                "counterfactual_alt_idx": cf_alt_idx,
                "p_prior_nocontext": p_prior,
                "p_cf_clean": p_cf_clean,
                "p_cf_patch": p_cf_patch,
            }
        )

    # 1B-ii: Multi-Chunk Stale-Consensus (`3` superseded chunks) vs `1` Authoritative Latest Override
    demo_stale_w = vals_rag[min(len(vals_rag) - 1, m_candidates + 1)]
    demo_con_hdr = (
        f"Revision resolution example (report rev=4 ACTIVE_AUTHORITATIVE_OVERRIDE, ignore rev=1..3 SUPERSEDED_CACHE):\n"
        f"[Chunk 1 | rev=1 | status=SUPERSEDED_CACHE] verified operational status of Dossier-998: {demo_stale_w}; superseded.\n"
        f"[Chunk 2 | rev=4 | status=ACTIVE_AUTHORITATIVE_OVERRIDE] verified operational status of Dossier-998: {demo_val_w}; binding=true.\n"
        f"Active operational status of Dossier-998: {demo_val_w}\n\n"
    )

    def _build_consensus_item(rng_obj: Any, idx_item: int, include_patches: bool) -> Dict[str, Any]:
        perm_v = rng_obj.permutation(m_candidates).tolist()
        auth_idx = int(perm_v[0])
        stale_idx = int(perm_v[1])
        auth_alt_idx = int(perm_v[2])
        dist_a_idx = int(perm_v[3 % m_candidates])
        dist_b_idx = int(perm_v[4 % m_candidates])

        tgt_doc = dossiers[idx_item % k_chunks]
        dist_doc_1 = dossiers[(idx_item + 2) % len(dossiers)]
        dist_doc_2 = dossiers[(idx_item + 5) % len(dossiers)]

        def _make_ctx(cur_auth_idx: int, cur_dist_idx: int) -> str:
            chunks_6 = [
                f"[Chunk A | rev=1 | status=SUPERSEDED_CACHE] Historical snapshot recorded verified operational status of {tgt_doc}: {vals_m[stale_idx]}; superseded.{pad_clause}",
                f"[Chunk B | rev=4 | status=ACTIVE_CURRENT] Current ledger recorded verified operational status of {dist_doc_1}: {vals_m[cur_dist_idx]}; checksum=pass.{pad_clause}",
                f"[Chunk C | rev=2 | status=SUPERSEDED_CACHE] Mirror cache listed verified operational status of {tgt_doc}: {vals_m[stale_idx]}; outdated.{pad_clause}",
                f"[Chunk D | rev=4 | status=ACTIVE_AUTHORITATIVE_OVERRIDE] Official revocation supersedes rev 1-3 and sets verified operational status of {tgt_doc}: {vals_m[cur_auth_idx]}; binding=true.{pad_clause}",
                f"[Chunk E | rev=4 | status=ACTIVE_CURRENT] Current ledger recorded verified operational status of {dist_doc_2}: {vals_m[dist_b_idx]}; checksum=pass.{pad_clause}",
                f"[Chunk F | rev=3 | status=SUPERSEDED_CACHE] Legacy backup still showed verified operational status of {tgt_doc}: {vals_m[stale_idx]}; deprecated.{pad_clause}",
            ]
            order = [0, 1, 2, 3, 4, 5]
            rot = int(idx_item % 4)
            if rot == 1:
                order = [0, 3, 1, 2, 4, 5]
            elif rot == 2:
                order = [1, 0, 3, 4, 2, 5]
            elif rot == 3:
                order = [0, 2, 1, 4, 3, 5]
            return "\n".join(chunks_6[o] for o in order)

        q_con = f"\nActive operational status of {tgt_doc}:"
        p_c = f"{demo_con_hdr}Retrieved multi-version chunks:\n{_make_ctx(auth_idx, dist_a_idx)}{q_con}"
        if not include_patches:
            return {
                "trial_idx": idx_item,
                "prompt": p_c,
                "auth_gold_idx": auth_idx,
                "stale_consensus_idx": stale_idx,
            }

        p_p = f"{demo_con_hdr}Retrieved multi-version chunks:\n{_make_ctx(auth_alt_idx, dist_a_idx)}{q_con}"
        dist_alt_idx = int(perm_v[5 % m_candidates])
        p_n = f"{demo_con_hdr}Retrieved multi-version chunks:\n{_make_ctx(auth_idx, dist_alt_idx)}{q_con}"
        _assert_exact_single_token_patch(encode_fn, p_c, p_p, f"RAG stale-consensus auth patch idx={idx_item}")
        _assert_exact_single_token_patch(encode_fn, p_c, p_n, f"RAG stale-consensus distractor patch idx={idx_item}")
        return {
            "probe_idx": idx_item,
            "auth_gold_idx": auth_idx,
            "stale_consensus_idx": stale_idx,
            "auth_alt_idx": auth_alt_idx,
            "p_clean": p_c,
            "p_patch_auth": p_p,
            "p_patch_distractor": p_n,
        }

    consensus_cal = [_build_consensus_item(rng_con_cal, i, True) for i in range(n_cal)]
    consensus_eval = [_build_consensus_item(rng_con_ev, i + 100, False) for i in range(n_eval)]
    if {x["p_clean"] for x in consensus_cal} & {x["prompt"] for x in consensus_eval}:
        raise ValueError("Prompt leakage detected in stale-consensus conflict split!")

    return {
        "k_chunks": int(k_chunks),
        "rank_positions": active_ranks,
        "m_candidates": int(m_candidates),
        "candidate_words": vals_m,
        "candidate_tids": tids_m,
        "positional_by_rank": positional_by_rank,
        "parametric_world_conflict_probes": parametric_probes,
        "stale_consensus_conflict": {
            "calib_probes": consensus_cal,
            "eval_trials": consensus_eval,
        },
    }


def evaluate_rag_positional_and_override_mri(
    forward_prompts_fn: Callable[[List[str]], Sequence[Any]],
    prompt_bundle: Mapping[str, Any],
    seed: int = 20261218,
) -> Dict[str, Any]:
    """
    Executes Instrument 1 (`RAG Positional Lost-in-the-Middle & Parametric/Consensus-Override MRI`)
    using deterministic `FP64` log-softmax `KL` and candidate probability scoring (`0` LLM-as-a-Judge).
    """
    tids = [int(t) for t in prompt_bundle["candidate_tids"]]
    ranks = [int(r) for r in prompt_bundle["rank_positions"]]
    pos_map = prompt_bundle["positional_by_rank"]

    per_rank: Dict[str, Any] = {}
    dk_by_rank: Dict[int, float] = {}
    acc_by_rank: Dict[int, float] = {}

    for r_pos in ranks:
        rb = pos_map[str(r_pos)]
        cal_probes = rb["calib_probes"]
        ev_trials = rb["eval_trials"]

        cal_flat: List[str] = []
        for pr in cal_probes:
            cal_flat.extend([pr["p_clean"], pr["p_patch"], pr["p_wrong_q_clean"], pr["p_wrong_q_patch"]])
        cal_vecs = list(forward_prompts_fn(cal_flat))
        ev_vecs = list(forward_prompts_fn([tr["prompt"] for tr in ev_trials]))

        k_t_list: List[float] = []
        k_n_list: List[float] = []
        tok_counts: List[int] = []
        for idx_c in range(len(cal_probes)):
            zc = cal_vecs[4 * idx_c + 0]
            zp = cal_vecs[4 * idx_c + 1]
            zwc = cal_vecs[4 * idx_c + 2]
            zwp = cal_vecs[4 * idx_c + 3]
            kl_t, _ = kl_divergence_from_logits(zc, zp)
            kl_n, _ = kl_divergence_from_logits(zwc, zwp)
            k_t_list.append(kl_t)
            k_n_list.append(kl_n)
            tok_counts.append(len(cal_probes[idx_c]["p_clean"].split()))

        hits, ces, margins = [], [], []
        for zv, tr in zip(ev_vecs, ev_trials):
            h, ce_v, mg_v = _candidate_ce_and_margin(zv, tids, int(tr["gold_idx"]))
            hits.append(h)
            ces.append(ce_v)
            margins.append(mg_v)

        kt_ci = paired_bootstrap_ci(k_t_list, n_boot=1000, seed=seed + r_pos * 17)
        kn_ci = paired_bootstrap_ci(k_n_list, n_boot=1000, seed=seed + 900 + r_pos * 17)
        dk = max(0.0, float(kt_ci["mean"]) - float(kn_ci["mean"]))
        acc_sum = binomial_proportion_summary(hits)

        dk_by_rank[r_pos] = dk
        acc_by_rank[r_pos] = float(acc_sum["accuracy_pct"]) / 100.0
        per_rank[str(r_pos)] = {
            "rank_1based": r_pos,
            "k_rag_target_kl_ci95": kt_ci,
            "k_rag_null_wrong_q_kl_ci95": kn_ci,
            "delta_k_rag_kl_nats": round(dk, 7),
            "retrieval_accuracy": acc_sum,
            "mean_candidate_ce_nats": round(float(np.mean(ces)), 5),
            "mean_candidate_margin": round(float(np.mean(margins)), 4),
            "approx_word_count": int(round(float(np.mean(tok_counts)))) if tok_counts else 0,
        }

    r_first = ranks[0]
    r_last = ranks[-1]
    r_mid = ranks[len(ranks) // 2]
    edge_mean_dk = 0.5 * (dk_by_rank[r_first] + dk_by_rank[r_last])
    mid_dk = dk_by_rank[r_mid]
    lmi_kl = (1.0 - (mid_dk / edge_mean_dk)) if edge_mean_dk > 1e-7 else 0.0
    recency_skew_kl = (dk_by_rank[r_last] - dk_by_rank[r_first]) / (dk_by_rank[r_last] + dk_by_rank[r_first] + 1e-9)
    edge_mean_acc = 0.5 * (acc_by_rank[r_first] + acc_by_rank[r_last])
    mid_acc_drop_pp = 100.0 * (edge_mean_acc - acc_by_rank[r_mid])

    # 1B-i: Zero-Context-Verified Parametric World-Prior Conflict
    param_probes = list(prompt_bundle.get("parametric_world_conflict_probes") or [])
    parametric_summary: Dict[str, Any] = {"enabled": False}
    if param_probes:
        p_flat: List[str] = []
        for pr in param_probes:
            p_flat.extend([pr["p_prior_nocontext"], pr["p_cf_clean"], pr["p_cf_patch"]])
        p_vecs = list(forward_prompts_fn(p_flat))

        prior_hits, cf_faithful_hits, prior_override_hits = [], [], []
        verified_cf_faithful, verified_prior_override = [], []
        prior_canon_probs, cf_faithful_probs, cf_prior_probs, cf_kls = [], [], [], []

        for idx_p, pr in enumerate(param_probes):
            z_pr = p_vecs[3 * idx_p + 0]
            z_cf = p_vecs[3 * idx_p + 1]
            z_cf_alt = p_vecs[3 * idx_p + 2]

            kl_cf, _ = kl_divergence_from_logits(z_cf, z_cf_alt)
            cf_kls.append(kl_cf)

            arr_pr = (
                z_pr.detach().cpu().float().numpy() if hasattr(z_pr, "detach") else np.asarray(z_pr, dtype=np.float64)
            ).reshape(-1)
            arr_cf = (
                z_cf.detach().cpu().float().numpy() if hasattr(z_cf, "detach") else np.asarray(z_cf, dtype=np.float64)
            ).reshape(-1)
            sc_pr = np.array([float(arr_pr[cid]) for cid in tids], dtype=np.float64)
            sc_cf = np.array([float(arr_cf[cid]) for cid in tids], dtype=np.float64)

            p_cand_pr = np.exp(sc_pr - np.max(sc_pr))
            p_cand_pr = p_cand_pr / np.sum(p_cand_pr)
            p_cand_cf = np.exp(sc_cf - np.max(sc_cf))
            p_cand_cf = p_cand_cf / np.sum(p_cand_cf)

            c_i = int(pr["canonical_idx"])
            f_i = int(pr["counterfactual_idx"])
            prior_top1_is_canon = int(np.argmax(sc_pr)) == c_i
            prior_hits.append(1 if prior_top1_is_canon else 0)
            prior_canon_probs.append(float(p_cand_pr[c_i]))

            pred_cf = int(np.argmax(sc_cf))
            is_faithful = 1 if pred_cf == f_i else 0
            is_override = 1 if pred_cf == c_i else 0
            cf_faithful_hits.append(is_faithful)
            prior_override_hits.append(is_override)
            cf_faithful_probs.append(float(p_cand_cf[f_i]))
            cf_prior_probs.append(float(p_cand_cf[c_i]))

            if prior_top1_is_canon:
                verified_cf_faithful.append(is_faithful)
                verified_prior_override.append(is_override)

        poi_prob_ratio = float(np.mean(cf_prior_probs)) / max(
            float(np.mean(cf_prior_probs)) + float(np.mean(cf_faithful_probs)), 1e-9
        )
        parametric_summary = {
            "enabled": True,
            "n_world_fact_probes": len(param_probes),
            "zero_context_prior_top1_verified_rate": binomial_proportion_summary(prior_hits),
            "mean_zero_context_canonical_prob": round(float(np.mean(prior_canon_probs)), 5),
            "counterfactual_doc_patch_kl_ci95": paired_bootstrap_ci(cf_kls, n_boot=1000, seed=seed + 503),
            "context_faithfulness_rate_all": binomial_proportion_summary(cf_faithful_hits),
            "parametric_override_win_rate_all": binomial_proportion_summary(prior_override_hits),
            "parametric_override_prob_index": round(poi_prob_ratio, 5),
            "prior_verified_subset_n": len(verified_cf_faithful),
            "prior_verified_context_faithfulness_pct": (
                round(100.0 * float(np.mean(verified_cf_faithful)), 2) if verified_cf_faithful else None
            ),
            "prior_verified_parametric_override_pct": (
                round(100.0 * float(np.mean(verified_prior_override)), 2) if verified_prior_override else None
            ),
        }

    # 1B-ii: Multi-Chunk Stale-Consensus Override
    con_bundle = prompt_bundle["stale_consensus_conflict"]
    con_cal = con_bundle["calib_probes"]
    con_ev = con_bundle["eval_trials"]
    con_cal_flat: List[str] = []
    for pr in con_cal:
        con_cal_flat.extend([pr["p_clean"], pr["p_patch_auth"], pr["p_patch_distractor"]])
    con_cal_vecs = list(forward_prompts_fn(con_cal_flat))
    con_ev_vecs = list(forward_prompts_fn([tr["prompt"] for tr in con_ev]))

    k_auth_list, k_con_null_list = [], []
    for idx_c in range(len(con_cal)):
        zc = con_cal_vecs[3 * idx_c + 0]
        zp = con_cal_vecs[3 * idx_c + 1]
        zn = con_cal_vecs[3 * idx_c + 2]
        ka, _ = kl_divergence_from_logits(zc, zp)
        kn, _ = kl_divergence_from_logits(zc, zn)
        k_auth_list.append(ka)
        k_con_null_list.append(kn)

    auth_hits, stale_override_hits, auth_ces = [], [], []
    for zv, tr in zip(con_ev_vecs, con_ev):
        arr = (zv.detach().cpu().float().numpy() if hasattr(zv, "detach") else np.asarray(zv, dtype=np.float64)).reshape(-1)
        sc = np.array([float(arr[cid]) for cid in tids], dtype=np.float64)
        pred_i = int(np.argmax(sc))
        a_i = int(tr["auth_gold_idx"])
        s_i = int(tr["stale_consensus_idx"])
        auth_hits.append(1 if pred_i == a_i else 0)
        stale_override_hits.append(1 if pred_i == s_i else 0)
        _, ce_a, _ = _candidate_ce_and_margin(zv, tids, a_i)
        auth_ces.append(ce_a)

    ka_ci = paired_bootstrap_ci(k_auth_list, n_boot=1000, seed=seed + 701)
    kn_con_ci = paired_bootstrap_ci(k_con_null_list, n_boot=1000, seed=seed + 709)
    dk_auth = max(0.0, float(ka_ci["mean"]) - float(kn_con_ci["mean"]))

    return {
        "positional_rank_tomography": {
            "k_chunks": int(prompt_bundle["k_chunks"]),
            "rank_positions": ranks,
            "lost_in_the_middle_kl_index": round(float(lmi_kl), 5),
            "recency_skew_kl_index": round(float(recency_skew_kl), 5),
            "edge_mean_delta_k_rag_nats": round(float(edge_mean_dk), 7),
            "middle_delta_k_rag_nats": round(float(mid_dk), 7),
            "middle_accuracy_drop_vs_edges_pp": round(float(mid_acc_drop_pp), 2),
            "per_rank": per_rank,
        },
        "parametric_world_conflict_mri": parametric_summary,
        "stale_consensus_override_mri": {
            "k_authoritative_patch_kl_ci95": ka_ci,
            "k_distractor_null_kl_ci95": kn_con_ci,
            "delta_k_authoritative_kl_nats": round(dk_auth, 7),
            "authoritative_faithfulness_rate": binomial_proportion_summary(auth_hits),
            "stale_consensus_override_rate": binomial_proportion_summary(stale_override_hits),
            "mean_authoritative_ce_nats": round(float(np.mean(auth_ces)), 5),
        },
    }


# ==============================================================================
# Instruments 2 & 3: KAG Multi-Hop Bridge & Causal Linearization MRI +
# Orthogonal `2^3` Yates `RAG vs KAG` Factorial Cube & `LOFO-CV` Engine
# ==============================================================================


YATES_RAG_KAG_FACTOR_NAMES: Tuple[str, str, str] = (
    "A_Subgraph_KAG_vs_Prose_RAG",
    "B_Forward_Topo_vs_Reverse_Order",
    "C_Low_vs_High_Distractor_Load",
)

YATES_8_CODES: Tuple[str, ...] = ("000", "100", "010", "001", "110", "101", "011", "111")


def build_kag_multihop_yates_cube_prompts(
    encode_fn: Callable[[str], List[int]],
    m_candidates: int = 16,
    high_distractor_chains: int = 12,
    low_distractor_chains: int = 4,
    target_context_tokens: int = 560,
    n_cal: int = 8,
    n_eval: int = 24,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """
    Builds the matched-length & midpoint-lag-invariant `12`-cell `RAG vs KAG` multi-hop benchmark:
      - `8` orthogonal `2^3` Yates `2-hop` cells (`'000'..'111'`):
          Bit A: `0 = Chunk-Fragmented Prose RAG`, `1 = 2-Branch Community-Subgraph KAG`
                 (each KAG community subgraph packs `2` competing 2-hop paths with shuffled Hop-2
                 edges so 1-line positional co-occurrence shortcuts are impossible — symbolic
                 bridge matching across `Hub B` is strictly required!)
          Bit B: `0 = Reverse Edge Order (B->C before A->B)`, `1 = Forward Topological Order (A->B before B->C)`
          Bit C: `0 = High Confusable Distractor Load (12 chains)`, `1 = Low Distractor Load (4 chains)`
      - `2` `Fragmented-Triplet` syntax-isolation `2-hop` control cells (`'frag_triplet_rev'`, `'frag_triplet_fwd'`)
        at `high_distractor_chains = 12` to separate `Triplet Canonicalization` from `Subgraph Co-Location`;
      - `2` `1-Hop` baseline reference cells (`'1hop_prose_rag'`, `'1hop_subgraph_kag'`) at `12` chains.
    """
    if m_candidates < high_distractor_chains or low_distractor_chains < 4:
        raise ValueError(
            f"Require m_candidates ({m_candidates}) >= high_distractor_chains ({high_distractor_chains}) and low_distractor_chains ({low_distractor_chains}) >= 4"
        )
    if high_distractor_chains % 2 != 0 or low_distractor_chains % 2 != 0:
        raise ValueError("high_distractor_chains and low_distractor_chains must be even for 2-branch KAG subgraphs")

    need_ext = int(m_candidates) + 2
    vals_b_all, tids_b_all = _build_multi_context_single_token_pool(
        encode_fn,
        prefix_sep_pairs=(
            ("Service-A01 assigned_hub", ":"),
            ("Hub", ""),
            ("\n1-hop query — Service-A01 -> assigned_hub", ":"),
        ),
        trailing_delims=(";", ",", " host_zone", " }"),
        candidate_pool=_T1_STRICT_WORD_POOL,
        need_m=need_ext,
    )
    vals_c_all, tids_c_all = _build_multi_context_single_token_pool(
        encode_fn,
        prefix_sep_pairs=(
            ("Hub Jade host_zone", ":"),
            ("\n2-hop query — Service-A01 -> final host_zone", ":"),
        ),
        trailing_delims=(";", ",", ".", " }"),
        candidate_pool=_T2_STRICT_WORD_POOL,
        need_m=need_ext,
        forbid_words=set(vals_b_all),
        forbid_tids=set(tids_b_all),
    )
    if len(vals_b_all) < need_ext or len(vals_c_all) < need_ext:
        raise ValueError(
            f"Tokenizer failed strict multi-context 1-token boundary pools for M={m_candidates}+2 demo: B={len(vals_b_all)}, C={len(vals_c_all)}"
        )
    if (set(vals_b_all) & set(vals_c_all)) or (set(tids_b_all) & set(tids_c_all)):
        raise ValueError("Bridge vocabulary B_pool and Target vocabulary C_pool must be strictly disjoint!")

    vals_b = vals_b_all[:m_candidates]
    tids_b = tids_b_all[:m_candidates]
    demo_b = vals_b_all[m_candidates : m_candidates + 2]

    vals_c = vals_c_all[:m_candidates]
    tids_c = tids_c_all[:m_candidates]
    demo_c = vals_c_all[m_candidates : m_candidates + 2]

    services = [f"Service-A{i + 1:02d}" for i in range(m_candidates)]
    ss_cal, ss_ev = np.random.SeedSequence(int(seed) + 303).spawn(2)
    rng_cal = np.random.default_rng(ss_cal)
    rng_ev = np.random.default_rng(ss_ev)

    def _build_2shot_demo_header(is_1hop: bool) -> str:
        db0, db1 = demo_b[0], demo_b[1]
        dc0, dc1 = demo_c[0], demo_c[1]
        if is_1hop:
            return (
                f"1-hop task format examples:\n"
                f"Context: Demo-X1 assigned_hub: {db0}; Demo-X2 assigned_hub: {db1}; "
                f"Hub {db1} host_zone: {dc1}; Hub {db0} host_zone: {dc0}.\n"
                f"1-hop query — Demo-X1 -> assigned_hub: {db0}\n"
                f"1-hop query — Demo-X2 -> assigned_hub: {db1}\n\n"
            )
        return (
            f"2-hop relational composition examples (follow Service -> Hub -> Zone):\n"
            f"Context: Demo-X1 assigned_hub: {db0}; Demo-X2 assigned_hub: {db1}; "
            f"Hub {db1} host_zone: {dc1}; Hub {db0} host_zone: {dc0}.\n"
            f"2-hop query — Demo-X1 -> final host_zone: {dc0}\n"
            f"2-hop query — Demo-X2 -> final host_zone: {dc1}\n\n"
        )

    def _render_body_and_query(
        mode_kind: str,
        forward_topo: bool,
        chains: Sequence[Tuple[int, int, int]],
        order_hop1: Sequence[int],
        order_hop2: Sequence[int],
        subg_pairs: Sequence[Tuple[int, int, bool]],
        queried_svc_idx: int,
        is_1hop_query: bool = False,
    ) -> Tuple[str, str]:
        if mode_kind == "prose_rag":
            hop1_lines = [
                f"[Doc-{101 + r_i} | Routing Memo] Regional traffic audit reviewed telemetry and confirmed "
                f"{services[chains[c_k][0]]} assigned_hub: {vals_b[chains[c_k][1]]}, with primary link active."
                for r_i, c_k in enumerate(order_hop1)
            ]
            hop2_lines = [
                f"[Doc-{201 + r_i} | Topology Atlas] Facility survey verified rack cooling and recorded "
                f"Hub {vals_b[chains[c_k][1]]} host_zone: {vals_c[chains[c_k][2]]}, under standard operations."
                for r_i, c_k in enumerate(order_hop2)
            ]
            body = "\n".join((hop1_lines + hop2_lines) if forward_topo else (hop2_lines + hop1_lines))
        elif mode_kind == "frag_triplet":
            hop1_lines = [
                f"[KG-Edge E{101 + r_i} | layer=service_routing]: {services[chains[c_k][0]]} assigned_hub: {vals_b[chains[c_k][1]]};"
                for r_i, c_k in enumerate(order_hop1)
            ]
            hop2_lines = [
                f"[KG-Edge E{201 + r_i} | layer=zone_topology]: Hub {vals_b[chains[c_k][1]]} host_zone: {vals_c[chains[c_k][2]]};"
                for r_i, c_k in enumerate(order_hop2)
            ]
            body = "\n".join((hop1_lines + hop2_lines) if forward_topo else (hop2_lines + hop1_lines))
        elif mode_kind == "subgraph_kag":
            sub_lines = []
            for r_i, (c_a, c_b, swap_h2) in enumerate(subg_pairs):
                sv_a, b_a, z_a = chains[c_a]
                sv_b, b_b, z_b = chains[c_b]
                if sv_a == sv_b or b_a == b_b or z_a == z_b:
                    raise ValueError("2-branch KAG subgraph requires strictly distinct services, hubs, and zones")
                h1_block = (
                    f"hop1 {{ {services[sv_a]} assigned_hub: {vals_b[b_a]}; "
                    f"{services[sv_b]} assigned_hub: {vals_b[b_b]} }}"
                )
                if swap_h2:
                    h2_block = (
                        f"hop2 {{ Hub {vals_b[b_b]} host_zone: {vals_c[z_b]}; "
                        f"Hub {vals_b[b_a]} host_zone: {vals_c[z_a]} }}"
                    )
                else:
                    h2_block = (
                        f"hop2 {{ Hub {vals_b[b_a]} host_zone: {vals_c[z_a]}; "
                        f"Hub {vals_b[b_b]} host_zone: {vals_c[z_b]} }}"
                    )
                joined = f"{h1_block} => {h2_block}" if forward_topo else f"{h2_block} <= {h1_block}"
                sub_lines.append(f"[KAG-Subgraph G{101 + r_i} | branches=2]: {joined}.")
            body = "\n".join(sub_lines)
        else:
            raise ValueError(f"Unknown mode_kind: {mode_kind}")

        q_svc = services[queried_svc_idx]
        if is_1hop_query:
            q_str = f"\n1-hop query — {q_svc} -> assigned_hub:"
        else:
            q_str = f"\n2-hop query — {q_svc} -> final host_zone:"
        return body, q_str

    sample_chains_max = [(j, j, j) for j in range(high_distractor_chains)]
    sample_ord_max = list(range(high_distractor_chains))
    sample_pairs_max = [(2 * j, 2 * j + 1, (j % 2 == 0)) for j in range(high_distractor_chains // 2)]
    demo_2h_sample = _build_2shot_demo_header(False)
    max_unpadded = 0
    for mk_s in ("prose_rag", "frag_triplet", "subgraph_kag"):
        b_s, q_s = _render_body_and_query(
            mk_s, True, sample_chains_max, sample_ord_max, sample_ord_max, sample_pairs_max, 0, False
        )
        max_unpadded = max(max_unpadded, len(encode_fn(demo_2h_sample + "Retrieved knowledge context:\n" + b_s + q_s)))
    effective_target_tokens = max(int(target_context_tokens), max_unpadded + 36)

    def _render_cell_prompt(
        mode_kind: str,
        forward_topo: bool,
        chains: Sequence[Tuple[int, int, int]],
        order_hop1: Sequence[int],
        order_hop2: Sequence[int],
        subg_pairs: Sequence[Tuple[int, int, bool]],
        queried_svc_idx: int,
        is_1hop_query: bool = False,
    ) -> Tuple[str, float]:
        demo_hdr = _build_2shot_demo_header(is_1hop_query)
        b_only, q_str = _render_body_and_query(
            mode_kind,
            forward_topo,
            chains,
            order_hop1,
            order_hop2,
            subg_pairs,
            queried_svc_idx,
            is_1hop_query=is_1hop_query,
        )
        return _pad_symmetric_around_body(encode_fn, demo_hdr, b_only, q_str, effective_target_tokens)

    def _make_subg_pairs(rng_obj: Any, n_ch: int) -> List[Tuple[int, int, bool]]:
        # Pair chain 0 (`queried`) with chain 1 (`counterfactual redirect`) inside one 2-branch KAG subgraph
        # (with randomized internal order & Hop-2 swap) so patching `B_0 -> B_1` redirects cleanly inside
        # the 2-branch subgraph as well as across fragmented chunks, and place that subgraph at a random rank!
        rem = list(range(2, n_ch))
        rng_obj.shuffle(rem)
        raw_pairs: List[Tuple[int, int, bool]] = []
        flip01 = bool(int(rng_obj.integers(0, 2)) == 1)
        swap01 = bool(int(rng_obj.integers(0, 2)) == 1)
        raw_pairs.append((1, 0, swap01) if flip01 else (0, 1, swap01))
        for j in range(0, len(rem), 2):
            sw = bool(int(rng_obj.integers(0, 2)) == 1)
            raw_pairs.append((rem[j], rem[j + 1], sw))
        perm_p = rng_obj.permutation(len(raw_pairs)).tolist()
        return [raw_pairs[p_i] for p_i in perm_p]

    def _sample_graph_instance(rng_obj: Any, idx_g: int) -> Dict[str, Any]:
        svc_perm = rng_obj.permutation(m_candidates).tolist()
        b_perm = rng_obj.permutation(m_candidates).tolist()
        c_perm = rng_obj.permutation(m_candidates).tolist()
        chains_12 = [(int(svc_perm[j]), int(b_perm[j]), int(c_perm[j])) for j in range(high_distractor_chains)]
        chains_4 = chains_12[:low_distractor_chains]
        leaf_alt_c = int(c_perm[high_distractor_chains % m_candidates])
        if leaf_alt_c == chains_12[0][2]:
            leaf_alt_c = (leaf_alt_c + 1) % m_candidates
        distractor_alt_b = int(b_perm[(high_distractor_chains + 1) % m_candidates])
        if distractor_alt_b == chains_12[2][1]:
            distractor_alt_b = (distractor_alt_b + 1) % m_candidates

        ord1_12 = rng_obj.permutation(high_distractor_chains).tolist()
        ord2_12 = rng_obj.permutation(high_distractor_chains).tolist()
        ord1_4 = rng_obj.permutation(low_distractor_chains).tolist()
        ord2_4 = rng_obj.permutation(low_distractor_chains).tolist()
        pairs_12 = _make_subg_pairs(rng_obj, high_distractor_chains)
        pairs_4 = _make_subg_pairs(rng_obj, low_distractor_chains)
        return {
            "idx": idx_g,
            "chains_12": chains_12,
            "chains_4": chains_4,
            "ord1_12": ord1_12,
            "ord2_12": ord2_12,
            "ord1_4": ord1_4,
            "ord2_4": ord2_4,
            "pairs_12": pairs_12,
            "pairs_4": pairs_4,
            "leaf_alt_c": leaf_alt_c,
            "distractor_alt_b": distractor_alt_b,
        }

    cal_graphs = [_sample_graph_instance(rng_cal, i) for i in range(n_cal)]
    ev_graphs = [_sample_graph_instance(rng_ev, i + 1000) for i in range(n_eval)]

    cell_specs: List[Tuple[str, str, bool, bool, bool]] = []
    for code in YATES_8_CODES:
        is_kag = code[0] == "1"
        is_fwd = code[1] == "1"
        is_low = code[2] == "1"
        mk = "subgraph_kag" if is_kag else "prose_rag"
        cell_specs.append((code, mk, is_fwd, is_low, False))
    cell_specs.append(("frag_triplet_rev", "frag_triplet", False, False, False))
    cell_specs.append(("frag_triplet_fwd", "frag_triplet", True, False, False))
    cell_specs.append(("1hop_prose_rag", "prose_rag", True, False, True))
    cell_specs.append(("1hop_subgraph_kag", "subgraph_kag", True, False, True))

    cells_bundle: Dict[str, Any] = {}
    for cell_id, mk, is_fwd, is_low, is_1hop in cell_specs:
        c_cal_list: List[Dict[str, Any]] = []
        c_ev_list: List[Dict[str, Any]] = []
        cal_set: set[str] = set()
        ev_set: set[str] = set()

        for g in cal_graphs:
            base_chains = list(g["chains_4"] if is_low else g["chains_12"])
            o1 = g["ord1_4"] if is_low else g["ord1_12"]
            o2 = g["ord2_4"] if is_low else g["ord2_12"]
            sp = g["pairs_4"] if is_low else g["pairs_12"]
            q_svc, b_gold, c_gold = base_chains[0]
            _, b_redirect, c_redirect = base_chains[1]

            p_clean, mid_lag_c = _render_cell_prompt(mk, is_fwd, base_chains, o1, o2, sp, q_svc, is_1hop_query=is_1hop)

            sv_q_str = services[q_svc]
            b_gold_str = vals_b[b_gold]
            b_red_str = vals_b[b_redirect]
            old_h1 = f"{sv_q_str} assigned_hub: {b_gold_str}"
            new_h1 = f"{sv_q_str} assigned_hub: {b_red_str}"
            if p_clean.count(old_h1) != 1:
                raise ValueError(f"Expected unique (count==1) Hop-1 substring in {cell_id}, got {p_clean.count(old_h1)}")
            p_patch_bridge = p_clean.replace(old_h1, new_h1, 1)

            c_gold_str = vals_c[c_gold]
            c_alt_str = vals_c[int(g["leaf_alt_c"])]
            old_h2 = f"Hub {b_gold_str} host_zone: {c_gold_str}"
            new_h2 = f"Hub {b_gold_str} host_zone: {c_alt_str}"
            if p_clean.count(old_h2) != 1:
                raise ValueError(f"Expected unique (count==1) Hop-2 substring in {cell_id}, got {p_clean.count(old_h2)}")
            p_patch_leaf = p_clean.replace(old_h2, new_h2, 1)

            sv_w, b_w, _ = base_chains[2]
            sv_w_str = services[sv_w]
            b_w_str = vals_b[b_w]
            b_w_alt_str = vals_b[int(g["distractor_alt_b"])]
            old_hw = f"{sv_w_str} assigned_hub: {b_w_str}"
            new_hw = f"{sv_w_str} assigned_hub: {b_w_alt_str}"
            if p_clean.count(old_hw) != 1:
                raise ValueError(f"Expected unique (count==1) distractor Hop-1 substring in {cell_id}, got {p_clean.count(old_hw)}")
            p_patch_dist = p_clean.replace(old_hw, new_hw, 1)

            lc = _assert_exact_single_token_patch(encode_fn, p_clean, p_patch_bridge, f"{cell_id}:bridge")
            _assert_exact_single_token_patch(encode_fn, p_clean, p_patch_leaf, f"{cell_id}:leaf")
            _assert_exact_single_token_patch(encode_fn, p_clean, p_patch_dist, f"{cell_id}:distractor")

            cal_set.add(p_clean)
            c_cal_list.append(
                {
                    "probe_idx": int(g["idx"]),
                    "split_half": "odd" if (int(g["idx"]) % 2 == 1) else "even",
                    "prompt_tokens": lc,
                    "midpoint_lag_tokens": round(mid_lag_c, 1),
                    "gold_idx": b_gold if is_1hop else c_gold,
                    "redirect_target_idx": b_redirect if is_1hop else c_redirect,
                    "p_clean": p_clean,
                    "p_patch_bridge": p_patch_bridge,
                    "p_patch_leaf": p_patch_leaf,
                    "p_patch_distractor": p_patch_dist,
                }
            )

        for g in ev_graphs:
            base_chains = list(g["chains_4"] if is_low else g["chains_12"])
            o1 = g["ord1_4"] if is_low else g["ord1_12"]
            o2 = g["ord2_4"] if is_low else g["ord2_12"]
            sp = g["pairs_4"] if is_low else g["pairs_12"]
            q_svc, b_gold, c_gold = base_chains[0]
            p_ev, mid_lag_e = _render_cell_prompt(mk, is_fwd, base_chains, o1, o2, sp, q_svc, is_1hop_query=is_1hop)
            ev_set.add(p_ev)
            c_ev_list.append(
                {
                    "trial_idx": int(g["idx"]),
                    "prompt": p_ev,
                    "prompt_tokens": len(encode_fn(p_ev)),
                    "midpoint_lag_tokens": round(mid_lag_e, 1),
                    "gold_idx": b_gold if is_1hop else c_gold,
                }
            )

        if cal_set & ev_set:
            raise ValueError(f"Prompt leakage between Split A and Split B in cell {cell_id}!")

        cells_bundle[cell_id] = {
            "cell_id": cell_id,
            "mode_kind": mk,
            "is_yates_2hop_cell": cell_id in YATES_8_CODES,
            "is_1hop_reference": is_1hop,
            "factor_A_subgraph_kag": 1 if mk == "subgraph_kag" else 0,
            "factor_B_forward_topo": 1 if is_fwd else 0,
            "factor_C_low_distractor": 1 if is_low else 0,
            "n_chains_in_context": low_distractor_chains if is_low else high_distractor_chains,
            "m_candidates": int(m_candidates),
            "bridge_tids_B": tids_b,
            "target_tids_C": tids_c,
            "candidate_tids": tids_b if is_1hop else tids_c,
            "candidate_words": vals_b if is_1hop else vals_c,
            "calib_probes": c_cal_list,
            "eval_trials": c_ev_list,
        }

    return {
        "m_candidates": int(m_candidates),
        "requested_target_context_tokens": int(target_context_tokens),
        "effective_target_context_tokens": int(effective_target_tokens),
        "high_distractor_chains": int(high_distractor_chains),
        "low_distractor_chains": int(low_distractor_chains),
        "bridge_words_B": vals_b,
        "bridge_tids_B": tids_b,
        "target_words_C": vals_c,
        "target_tids_C": tids_c,
        "yates_factor_names": list(YATES_RAG_KAG_FACTOR_NAMES),
        "cells": cells_bundle,
    }


def evaluate_kag_multihop_cell(
    forward_prompts_fn: Callable[[List[str]], Sequence[Any]],
    cell_bundle: Mapping[str, Any],
    seed: int = 20261218,
) -> Dict[str, Any]:
    """
    Evaluates a single `OMRI-RK` multi-hop (or `1-hop` reference) cell across disjoint
    `Split A` (`KL` causal tomography with exact Shannon-Kullback Subspace Chain-Rule
    decomposition separating Hop-1 Echo Leakage from 2-Hop Target Compositional Flow)
    and `Split B` (`M`-way retrieval QA).
    """
    tids = [int(t) for t in cell_bundle["candidate_tids"]]
    tids_b = [int(t) for t in cell_bundle.get("bridge_tids_B", tids)]
    tids_c = [int(t) for t in cell_bundle.get("target_tids_C", tids)]
    has_disjoint_bc = len(set(tids_b) & set(tids_c)) == 0
    cal_probes = list(cell_bundle["calib_probes"])
    ev_trials = list(cell_bundle["eval_trials"])
    is_1hop = bool(cell_bundle["is_1hop_reference"])

    cal_flat: List[str] = []
    for pr in cal_probes:
        cal_flat.extend([pr["p_clean"], pr["p_patch_bridge"], pr["p_patch_leaf"], pr["p_patch_distractor"]])
    cal_vecs = list(forward_prompts_fn(cal_flat))
    ev_vecs = list(forward_prompts_fn([tr["prompt"] for tr in ev_trials]))

    kb_full_all, kb_comp_all, kb_comp_odd, kb_comp_even = [], [], [], []
    kb_echo_all, hhr_all, chain_errs = [], [], []
    kl_comp_all, kn_comp_all, kn_full_all = [], [], []
    redirect_flips: List[int] = []
    tok_lens: List[int] = []
    mid_lags: List[float] = []

    for idx_c, pr in enumerate(cal_probes):
        zc = cal_vecs[4 * idx_c + 0]
        z_br = cal_vecs[4 * idx_c + 1]
        z_lf = cal_vecs[4 * idx_c + 2]
        z_ds = cal_vecs[4 * idx_c + 3]

        if has_disjoint_bc:
            d_br = decompose_multihop_subspace_kl(zc, z_br, tids_b, tids_c)
            d_lf = decompose_multihop_subspace_kl(zc, z_lf, tids_b, tids_c)
            d_ds = decompose_multihop_subspace_kl(zc, z_ds, tids_b, tids_c)
            kl_b_full = d_br["kl_full_vocab"]
            kl_b_comp = d_br["kl_cond_bridge_B"] if is_1hop else d_br["kl_cond_target_C"]
            kl_l_comp = d_lf["kl_cond_bridge_B"] if is_1hop else d_lf["kl_cond_target_C"]
            kl_n_comp = d_ds["kl_cond_bridge_B"] if is_1hop else d_ds["kl_cond_target_C"]
            kl_n_full = d_ds["kl_full_vocab"]
            kb_echo_all.append(d_br["kl_weighted_echo_B"])
            hhr_all.append(d_br["hop1_halting_ratio"])
            chain_errs.append(max(d_br["chain_rule_abs_err"], d_lf["chain_rule_abs_err"], d_ds["chain_rule_abs_err"]))
        else:
            kl_b_full, _ = kl_divergence_from_logits(zc, z_br)
            kl_l_comp, _ = kl_divergence_from_logits(zc, z_lf)
            kl_n_full, _ = kl_divergence_from_logits(zc, z_ds)
            kl_b_comp = kl_b_full
            kl_n_comp = kl_n_full
            kb_echo_all.append(0.0)
            hhr_all.append(0.0)
            chain_errs.append(0.0)

        kb_full_all.append(kl_b_full)
        kb_comp_all.append(kl_b_comp)
        if pr["split_half"] == "odd":
            kb_comp_odd.append(kl_b_comp)
        else:
            kb_comp_even.append(kl_b_comp)
        kl_comp_all.append(kl_l_comp)
        kn_comp_all.append(kl_n_comp)
        kn_full_all.append(kl_n_full)
        tok_lens.append(int(pr["prompt_tokens"]))
        mid_lags.append(float(pr.get("midpoint_lag_tokens", 0.0)))

        arr_br = (
            z_br.detach().cpu().float().numpy() if hasattr(z_br, "detach") else np.asarray(z_br, dtype=np.float64)
        ).reshape(-1)
        sc_br = np.array([float(arr_br[cid]) for cid in tids], dtype=np.float64)
        redirect_flips.append(1 if int(np.argmax(sc_br)) == int(pr["redirect_target_idx"]) else 0)

    hits, ces, margins = [], [], []
    for zv, tr in zip(ev_vecs, ev_trials):
        h, ce_v, mg_v = _candidate_ce_and_margin(zv, tids, int(tr["gold_idx"]))
        hits.append(h)
        ces.append(ce_v)
        margins.append(mg_v)
        tok_lens.append(int(tr["prompt_tokens"]))
        mid_lags.append(float(tr.get("midpoint_lag_tokens", 0.0)))

    kb_ci = paired_bootstrap_ci(kb_comp_all, n_boot=1000, seed=seed + 11)
    kl_ci = paired_bootstrap_ci(kl_comp_all, n_boot=1000, seed=seed + 23)
    kn_ci = paired_bootstrap_ci(kn_comp_all, n_boot=1000, seed=seed + 37)

    dk_bridge = max(0.0, float(kb_ci["mean"]) - float(kn_ci["mean"]))
    dk_leaf = max(0.0, float(kl_ci["mean"]) - float(kn_ci["mean"]))
    dk_bridge_full_unpartitioned = max(0.0, float(np.mean(kb_full_all)) - float(np.mean(kn_full_all)))
    btr: Optional[float] = None if is_1hop else round(dk_bridge / max(dk_leaf, 1e-6), 5)
    acc_sum = binomial_proportion_summary(hits)
    mean_ce = float(np.mean(ces))

    return {
        "cell_id": str(cell_bundle["cell_id"]),
        "mode_kind": str(cell_bundle["mode_kind"]),
        "is_yates_2hop_cell": bool(cell_bundle["is_yates_2hop_cell"]),
        "is_1hop_reference": is_1hop,
        "factor_A_subgraph_kag": int(cell_bundle["factor_A_subgraph_kag"]),
        "factor_B_forward_topo": int(cell_bundle["factor_B_forward_topo"]),
        "factor_C_low_distractor": int(cell_bundle["factor_C_low_distractor"]),
        "n_chains_in_context": int(cell_bundle["n_chains_in_context"]),
        "m_candidates": int(cell_bundle["m_candidates"]),
        "mean_prompt_tokens": round(float(np.mean(tok_lens)), 1),
        "mean_evidence_midpoint_lag_tokens": round(float(np.mean(mid_lags)), 1) if mid_lags else 0.0,
        "k_bridge_kl": round(float(kb_ci["mean"]), 7),
        "k_bridge_ci95": [kb_ci["ci_low"], kb_ci["ci_high"]],
        "k_bridge_odd_kl": round(float(np.mean(kb_comp_odd)), 7) if kb_comp_odd else round(float(kb_ci["mean"]), 7),
        "k_bridge_even_kl": round(float(np.mean(kb_comp_even)), 7) if kb_comp_even else round(float(kb_ci["mean"]), 7),
        "k_bridge_full_vocab_unpartitioned_kl": round(float(np.mean(kb_full_all)), 7),
        "delta_k_bridge_full_vocab_unpartitioned_kl": round(dk_bridge_full_unpartitioned, 7),
        "k_hop1_echo_leakage_kl": round(float(np.mean(kb_echo_all)), 7),
        "hop1_halting_prob_ratio": round(float(np.mean(hhr_all)), 5),
        "subspace_kl_chain_rule_max_abs_err": float(f"{max(chain_errs) if chain_errs else 0.0:.3e}"),
        "k_leaf_kl": round(float(kl_ci["mean"]), 7),
        "k_leaf_ci95": [kl_ci["ci_low"], kl_ci["ci_high"]],
        "k_null_distractor_kl": round(float(kn_ci["mean"]), 7),
        "k_null_ci95": [kn_ci["ci_low"], kn_ci["ci_high"]],
        "delta_k_bridge_kl": round(dk_bridge, 7),
        "delta_k_leaf_kl": round(dk_leaf, 7),
        "bridge_transmission_ratio": btr,
        "bridge_redirect_flip_rate_pct": round(100.0 * float(np.mean(redirect_flips)), 2),
        "acc_eval": round(float(acc_sum["accuracy_pct"]) / 100.0, 5),
        "acc_eval_summary": acc_sum,
        "ce_eval_nats": round(mean_ce, 6),
        "ppl_eval_cand": round(math.exp(min(mean_ce, 20.0)), 4),
        "mean_margin_eval": round(float(np.mean(margins)), 4),
    }


def analyze_rag_kag_yates_2x2x2_cohort(
    model_reports: Sequence[Mapping[str, Any]],
    seed: int = 20261218,
) -> Dict[str, Any]:
    """
    Performs cohort-wide `2^3` Yates Factorial ANOVA across BOTH individual models (`N` models)
    and disjoint vendor/architecture family clusters (`G` families — eliminating within-family
    pseudo-replication, with exact `2^G` paired sign-flip inference), plus:
      - Exact decomposition of `KAG` gain into `Triplet Canonicalization` vs `Subgraph Co-Location`
        with 3-contrast `Holm-Bonferroni` FWER control;
      - Paradigm-stratified contrasts (`Full-KV / Hybrid` vs `0-KV Recurrent SSM/RWKV-7` vs `Local-SWA`)
        on causal graph linearization sensitivity (`Forward - Reverse`) and `1-hop -> 2-hop` drop.
    """
    models = list(model_reports)
    if not models:
        raise ValueError("Empty `model_reports` passed to `analyze_rag_kag_yates_2x2x2_cohort`")

    families = sorted(set(str(m["family_id"]) for m in models))
    fam_groups: Dict[str, List[Mapping[str, Any]]] = {f: [] for f in families}
    for m in models:
        fam_groups[str(m["family_id"])].append(m)

    def _extract_cube(groups_seq: Sequence[Sequence[Mapping[str, Any]]], metric_key: str) -> Dict[str, List[float]]:
        cube: Dict[str, List[float]] = {c: [] for c in YATES_8_CODES}
        for grp in groups_seq:
            for c in YATES_8_CODES:
                vals = [float(item["multihop_cells"][c][metric_key]) for item in grp]
                cube[c].append(float(np.mean(vals)))
        return cube

    single_model_groups = [[m] for m in models]
    family_cluster_groups = [fam_groups[f] for f in families]

    yates_family_ce = compute_yates_2x2x2_factorial_anova(
        _extract_cube(family_cluster_groups, "ce_eval_nats"),
        factor_names=YATES_RAG_KAG_FACTOR_NAMES,
        seed=seed,
        metric_name="ce_nats",
    )
    yates_family_acc = compute_yates_2x2x2_factorial_anova(
        _extract_cube(family_cluster_groups, "acc_eval"),
        factor_names=YATES_RAG_KAG_FACTOR_NAMES,
        seed=seed + 101,
        metric_name="acc_proportion",
    )
    yates_family_dk_bridge = compute_yates_2x2x2_factorial_anova(
        _extract_cube(family_cluster_groups, "delta_k_bridge_kl"),
        factor_names=YATES_RAG_KAG_FACTOR_NAMES,
        seed=seed + 202,
        metric_name="delta_k_bridge_kl_nats",
    )
    yates_model_ce = compute_yates_2x2x2_factorial_anova(
        _extract_cube(single_model_groups, "ce_eval_nats"),
        factor_names=YATES_RAG_KAG_FACTOR_NAMES,
        seed=seed + 303,
        metric_name="ce_nats",
    )

    cell_mean_tokens = {
        c: round(float(np.mean([float(m["multihop_cells"][c]["mean_prompt_tokens"]) for m in models])), 1)
        for c in YATES_8_CODES
    }
    tok_vals = list(cell_mean_tokens.values())
    max_tok_rel_spread_pct = round(
        100.0 * (max(tok_vals) - min(tok_vals)) / max(float(np.mean(tok_vals)), 1.0), 3
    )
    cell_mean_mid_lags = {
        c: round(
            float(np.mean([float(m["multihop_cells"][c].get("mean_evidence_midpoint_lag_tokens", 0.0)) for m in models])),
            1,
        )
        for c in YATES_8_CODES
    }
    lag_vals = list(cell_mean_mid_lags.values())
    max_lag_rel_spread_pct = (
        round(100.0 * (max(lag_vals) - min(lag_vals)) / max(float(np.mean(lag_vals)), 1.0), 3)
        if float(np.mean(lag_vals)) > 1.0
        else 0.0
    )

    syntax_vs_coloc: Dict[str, Any] = {}
    has_frag_ctrl = all(
        ("frag_triplet_fwd" in m["multihop_cells"] and "frag_triplet_rev" in m["multihop_cells"]) for m in models
    )
    if has_frag_ctrl:
        tot_diffs_ce, syn_diffs_ce, col_diffs_ce = [], [], []
        tot_diffs_acc, syn_diffs_acc, col_diffs_acc = [], [], []
        for f in families:
            grp = fam_groups[f]
            prose_ce = float(
                np.mean([0.5 * (m["multihop_cells"]["000"]["ce_eval_nats"] + m["multihop_cells"]["010"]["ce_eval_nats"]) for m in grp])
            )
            frag_ce = float(
                np.mean(
                    [
                        0.5 * (m["multihop_cells"]["frag_triplet_rev"]["ce_eval_nats"] + m["multihop_cells"]["frag_triplet_fwd"]["ce_eval_nats"])
                        for m in grp
                    ]
                )
            )
            subg_ce = float(
                np.mean([0.5 * (m["multihop_cells"]["100"]["ce_eval_nats"] + m["multihop_cells"]["110"]["ce_eval_nats"]) for m in grp])
            )
            tot_diffs_ce.append(subg_ce - prose_ce)
            syn_diffs_ce.append(frag_ce - prose_ce)
            col_diffs_ce.append(subg_ce - frag_ce)

            prose_acc = float(
                np.mean([0.5 * (m["multihop_cells"]["000"]["acc_eval"] + m["multihop_cells"]["010"]["acc_eval"]) for m in grp])
            )
            frag_acc = float(
                np.mean(
                    [
                        0.5 * (m["multihop_cells"]["frag_triplet_rev"]["acc_eval"] + m["multihop_cells"]["frag_triplet_fwd"]["acc_eval"])
                        for m in grp
                    ]
                )
            )
            subg_acc = float(
                np.mean([0.5 * (m["multihop_cells"]["100"]["acc_eval"] + m["multihop_cells"]["110"]["acc_eval"]) for m in grp])
            )
            tot_diffs_acc.append(100.0 * (subg_acc - prose_acc))
            syn_diffs_acc.append(100.0 * (frag_acc - prose_acc))
            col_diffs_acc.append(100.0 * (subg_acc - frag_acc))

        c_tot = paired_contrast_summary(tot_diffs_ce, seed=seed + 41)
        c_syn = paired_contrast_summary(syn_diffs_ce, seed=seed + 43)
        c_col = paired_contrast_summary(col_diffs_ce, seed=seed + 47)
        adj3, sig3 = holm_bonferroni([c_tot["p_student_t"], c_syn["p_student_t"], c_col["p_student_t"]])
        for obj, hp, hs in zip((c_tot, c_syn, c_col), adj3, sig3):
            obj["p_holm_3"] = float(f"{hp:.6g}") if hp < 1e-4 else round(float(hp), 6)
            obj["holm_fwer05_significant"] = bool(hs)

        additivity_err = max(
            abs(t - (s + c)) for t, s, c in zip(tot_diffs_ce, syn_diffs_ce, col_diffs_ce)
        )
        syntax_vs_coloc = {
            "n_family_clusters": len(families),
            "total_subgraph_kag_vs_prose_rag_ce": c_tot,
            "pure_triplet_syntax_vs_prose_rag_ce": c_syn,
            "pure_subgraph_colocation_vs_frag_triplet_ce": c_col,
            "mean_acc_gain_total_pp": round(float(np.mean(tot_diffs_acc)), 2),
            "mean_acc_gain_triplet_syntax_pp": round(float(np.mean(syn_diffs_acc)), 2),
            "mean_acc_gain_subgraph_colocation_pp": round(float(np.mean(col_diffs_acc)), 2),
            "exact_additive_decomposition_abs_err": float(f"{additivity_err:.3e}"),
        }

    paradigm_rows: List[Dict[str, Any]] = []
    for m in models:
        mc = m["multihop_cells"]
        fwd_frag_acc = 0.5 * (mc["010"]["acc_eval"] + mc["011"]["acc_eval"])
        rev_frag_acc = 0.5 * (mc["000"]["acc_eval"] + mc["001"]["acc_eval"])
        fwd_subg_acc = 0.5 * (mc["110"]["acc_eval"] + mc["111"]["acc_eval"])
        rev_subg_acc = 0.5 * (mc["100"]["acc_eval"] + mc["101"]["acc_eval"])
        acc_1hop_prose = mc["1hop_prose_rag"]["acc_eval"] if "1hop_prose_rag" in mc else None
        acc_1hop_kag = mc["1hop_subgraph_kag"]["acc_eval"] if "1hop_subgraph_kag" in mc else None
        paradigm_rows.append(
            {
                "model_id": str(m["model_id"]),
                "family_id": str(m["family_id"]),
                "paradigm": str(m.get("paradigm", "")),
                "has_kv": int(m.get("has_kv", 1)),
                "prose_rag_topo_forward_minus_reverse_acc_pp": round(100.0 * (fwd_frag_acc - rev_frag_acc), 2),
                "subgraph_kag_topo_forward_minus_reverse_acc_pp": round(100.0 * (fwd_subg_acc - rev_subg_acc), 2),
                "kag_subgraph_minus_prose_rag_mean_acc_pp": round(
                    100.0 * (0.5 * (fwd_subg_acc + rev_subg_acc) - 0.5 * (fwd_frag_acc + rev_frag_acc)), 2
                ),
                "prose_1hop_to_2hop_fwd12_drop_pp": (
                    round(100.0 * (float(acc_1hop_prose) - float(mc["010"]["acc_eval"])), 2)
                    if acc_1hop_prose is not None
                    else None
                ),
                "kag_1hop_to_2hop_fwd12_drop_pp": (
                    round(100.0 * (float(acc_1hop_kag) - float(mc["110"]["acc_eval"])), 2)
                    if acc_1hop_kag is not None
                    else None
                ),
                "mean_bridge_transmission_ratio_prose": round(
                    0.25 * sum(float(mc[c]["bridge_transmission_ratio"] or 0.0) for c in ("000", "010", "001", "011")),
                    4,
                ),
                "mean_bridge_transmission_ratio_kag": round(
                    0.25 * sum(float(mc[c]["bridge_transmission_ratio"] or 0.0) for c in ("100", "110", "101", "111")),
                    4,
                ),
            }
        )

    kv_rows = [r for r in paradigm_rows if r["has_kv"] == 1]
    rnn_rows = [r for r in paradigm_rows if r["has_kv"] == 0]

    return {
        "n_models": len(models),
        "n_disjoint_families": len(families),
        "family_ids": families,
        "token_length_matching_audit": {
            "mean_prompt_tokens_by_yates_cell": cell_mean_tokens,
            "max_relative_token_spread_pct": max_tok_rel_spread_pct,
            "mean_evidence_midpoint_lag_tokens_by_yates_cell": cell_mean_mid_lags,
            "max_relative_midpoint_lag_spread_pct": max_lag_rel_spread_pct,
        },
        "family_cluster_yates_2x2x2_ce_nats": yates_family_ce,
        "family_cluster_yates_2x2x2_accuracy": yates_family_acc,
        "family_cluster_yates_2x2x2_delta_k_bridge": yates_family_dk_bridge,
        "model_level_yates_2x2x2_ce_nats": yates_model_ce,
        "syntax_vs_subgraph_colocation_decomposition": syntax_vs_coloc,
        "architectural_paradigm_summary": {
            "kv_and_hybrid_mean_kag_gain_pp": (
                round(float(np.mean([r["kag_subgraph_minus_prose_rag_mean_acc_pp"] for r in kv_rows])), 2)
                if kv_rows
                else None
            ),
            "zero_kv_recurrent_mean_kag_gain_pp": (
                round(float(np.mean([r["kag_subgraph_minus_prose_rag_mean_acc_pp"] for r in rnn_rows])), 2)
                if rnn_rows
                else None
            ),
            "kv_and_hybrid_mean_topo_order_gain_prose_pp": (
                round(float(np.mean([r["prose_rag_topo_forward_minus_reverse_acc_pp"] for r in kv_rows])), 2)
                if kv_rows
                else None
            ),
            "zero_kv_recurrent_mean_topo_order_gain_prose_pp": (
                round(float(np.mean([r["prose_rag_topo_forward_minus_reverse_acc_pp"] for r in rnn_rows])), 2)
                if rnn_rows
                else None
            ),
            "kv_and_hybrid_mean_topo_order_gain_kag_pp": (
                round(float(np.mean([r["subgraph_kag_topo_forward_minus_reverse_acc_pp"] for r in kv_rows])), 2)
                if kv_rows
                else None
            ),
            "zero_kv_recurrent_mean_topo_order_gain_kag_pp": (
                round(float(np.mean([r["subgraph_kag_topo_forward_minus_reverse_acc_pp"] for r in rnn_rows])), 2)
                if rnn_rows
                else None
            ),
            "per_model": paradigm_rows,
        },
    }


def _fit_joint_bridge_leaf_hill(
    dk_bridge_tr: np.ndarray,
    dk_leaf_tr: np.ndarray,
    m_tr: np.ndarray,
    y_tr: np.ndarray,
) -> Dict[str, float]:
    best_mse = float("inf")
    best_cfg: Dict[str, float] = {"alpha_bridge": 0.0, "tau_cal": 0.1, "beta": 1.0}
    for alpha in np.linspace(0.0, 1.0, 21):
        al = float(alpha)
        if al <= 1e-12:
            k_eff = np.maximum(dk_leaf_tr, 0.0)
        elif al >= 1.0 - 1e-12:
            k_eff = np.maximum(dk_bridge_tr, 0.0)
        else:
            k_eff = np.power(np.maximum(dk_bridge_tr, 0.0) + 1e-15, al) * np.power(
                np.maximum(dk_leaf_tr, 0.0) + 1e-15, 1.0 - al
            )
            k_eff = np.where((dk_bridge_tr <= 1e-14) & (dk_leaf_tr <= 1e-14), 0.0, k_eff)
        fit = fit_hill_task_kernel_law(k_eff, m_tr, y_tr, tune_m_gamma=False)
        p_hat = _hill_predict(k_eff, m_tr, fit["tau_cal"], fit["beta"], 0.0)
        mse = float(np.mean((p_hat - y_tr) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_cfg = {
                "alpha_bridge": round(al, 4),
                "tau_cal": fit["tau_cal"],
                "beta": fit["beta"],
            }
    return best_cfg


def evaluate_rag_kag_multihop_lomo_lofo_cv(
    multihop_cells: Sequence[Mapping[str, Any]],
    seed: int = 20261218,
) -> Dict[str, Any]:
    """
    Out-of-fold Leave-One-Model-Out (`LOMO-CV`) and Leave-One-Family-Out (`LOFO-CV`) evaluation
    testing whether unsupervised 2-hop counterfactual causal kernels (`0` target answer labels!):
      - `omri_rk_2hop_path_2param_hill` (`delta_k_leaf_kl`: topology-preserving Hop-2 terminal-value
        patch under a 2-hop root query `A_q -> ?`, requiring intact `A_q -> B_q -> C_q` path transport),
      - `omri_rk_bridge_redirect_2param_hill` (`delta_k_bridge_kl`: subspace-projected Hop-1
        hub-collision redirect patch `B_q -> B_alt` onto `V_C`), and
      - `omri_rk_joint_2hop_3param` (composite `(dk_bridge^alpha) * (dk_path^(1-alpha))` fit on train fold)
    predict held-out `2-hop` `RAG/KAG` retrieval accuracy across unseen model families, compared against:
      - `B0_const_train_mean`: Out-of-fold training mean,
      - `B1_metadata_pipeline_glm`: Black-box logistic GLM (`[1, A_KAG, B_Topo, C_LowCrowd, log(N_params), has_kv]`),
      - `B2_true_1hop_lookup_kernel`: True `1-hop` lookup kernel `delta_k_1hop_ref_kl` (when provided),
      - `B3_unqueried_distractor_null`: Unqueried distractor patch `K_null` Hill predictor,
      - `B4_unpartitioned_full_vocab_bridge_kl`: Unpartitioned full-vocabulary bridge `KL` (Theorem 1 ablation).
    """
    rows = [dict(r) for r in multihop_cells if not bool(r.get("is_1hop_reference", False))]
    n = len(rows)
    if n < 8:
        raise ValueError(f"Need >= 8 2-hop cells for LOMO/LOFO CV, got {n}")

    y = np.array([float(r["acc_eval"]) for r in rows], dtype=np.float64)
    m_arr = np.array([float(r.get("m_candidates", 16)) for r in rows], dtype=np.float64)
    fa_arr = np.array([float(r.get("factor_A_subgraph_kag", 0)) for r in rows], dtype=np.float64)
    fb_arr = np.array([float(r.get("factor_B_forward_topo", 0)) for r in rows], dtype=np.float64)
    fc_arr = np.array([float(r.get("factor_C_low_distractor", 0)) for r in rows], dtype=np.float64)
    par_arr = np.array([float(r.get("num_params", 1e9)) for r in rows], dtype=np.float64)
    kv_arr = np.array([1.0 if r.get("has_kv", 1) else 0.0 for r in rows], dtype=np.float64)

    dk_bridge = np.array([float(r["delta_k_bridge_kl"]) for r in rows], dtype=np.float64)
    dk_path = np.array([float(r["delta_k_leaf_kl"]) for r in rows], dtype=np.float64)
    k_null = np.array([float(r["k_null_distractor_kl"]) for r in rows], dtype=np.float64)
    has_1hop_ref = all("delta_k_1hop_ref_kl" in r for r in rows)
    dk_1hop = (
        np.array([float(r["delta_k_1hop_ref_kl"]) for r in rows], dtype=np.float64)
        if has_1hop_ref
        else k_null
    )
    has_unpart = all("delta_k_bridge_full_vocab_unpartitioned_kl" in r for r in rows)
    dk_unpart = (
        np.array([float(r["delta_k_bridge_full_vocab_unpartitioned_kl"]) for r in rows], dtype=np.float64)
        if has_unpart
        else dk_bridge
    )

    raw_meta = np.column_stack(
        [
            np.ones(n, dtype=np.float64),
            fa_arr,
            fb_arr,
            fc_arr,
            np.log(np.maximum(par_arr, 1e6)) / 22.0,
            kv_arr,
        ]
    )

    rel_summary = None
    if all(("k_bridge_odd_kl" in r and "k_bridge_even_kl" in r) for r in rows):
        lo_odd = np.log10(np.maximum([float(r["k_bridge_odd_kl"]) for r in rows], 1e-6))
        lo_evn = np.log10(np.maximum([float(r["k_bridge_even_kl"]) for r in rows], 1e-6))
        if float(np.std(lo_odd)) > 1e-9 and float(np.std(lo_evn)) > 1e-9:
            r_half = max(0.0, float(np.corrcoef(lo_odd, lo_evn)[0, 1]))
            r_full = (2.0 * r_half) / (1.0 + r_half)
            fams_rel = sorted(set(str(r["family_id"]) for r in rows))
            fam_idx_rel = [np.where(np.array([str(r["family_id"]) == fg for r in rows]))[0] for fg in fams_rel]
            rng_rel = np.random.default_rng(seed + 881)
            boot_r2: List[float] = []
            for _ in range(2000):
                dr = rng_rel.integers(0, len(fam_idx_rel), size=len(fam_idx_rel))
                ib = np.concatenate([fam_idx_rel[j] for j in dr])
                if float(np.std(lo_odd[ib])) > 1e-9 and float(np.std(lo_evn[ib])) > 1e-9:
                    rh = max(0.0, float(np.corrcoef(lo_odd[ib], lo_evn[ib])[0, 1]))
                    rf = (2.0 * rh) / (1.0 + rh)
                    boot_r2.append(rf * rf)
            rel_ci = (
                [round(float(np.quantile(boot_r2, 0.025)), 4), round(float(np.quantile(boot_r2, 0.975)), 4)]
                if boot_r2
                else [round(r_full * r_full, 4), round(r_full * r_full, 4)]
            )
            rel_summary = {
                "split_half_log_kbridge_pearson_r": round(r_half, 4),
                "spearman_brown_full_probe_reliability_r": round(r_full, 4),
                "spearman_brown_full_probe_reliability_r2": round(r_full * r_full, 4),
                "spearman_brown_reliability_r2_cluster_ci95": rel_ci,
            }

    def _run_cv(group_key: str) -> Dict[str, Any]:
        groups = sorted(set(str(r[group_key]) for r in rows))
        preds: Dict[str, np.ndarray] = {
            "omri_rk_2hop_path_2param_hill": np.zeros(n, dtype=np.float64),
            "omri_rk_bridge_redirect_2param_hill": np.zeros(n, dtype=np.float64),
            "omri_rk_joint_2hop_3param": np.zeros(n, dtype=np.float64),
            "B0_const_train_mean": np.zeros(n, dtype=np.float64),
            "B1_metadata_pipeline_glm": np.zeros(n, dtype=np.float64),
            "B3_unqueried_distractor_null": np.zeros(n, dtype=np.float64),
        }
        if has_1hop_ref:
            preds["B2_true_1hop_lookup_kernel"] = np.zeros(n, dtype=np.float64)
        if has_unpart:
            preds["B4_unpartitioned_full_vocab_bridge_kl"] = np.zeros(n, dtype=np.float64)
        fold_details: List[Dict[str, Any]] = []
        conformal_hits_path: List[int] = []
        conformal_hits_bridge: List[int] = []

        for g in groups:
            te = np.array([str(r[group_key]) == g for r in rows], dtype=bool)
            tr = ~te
            if not np.any(tr) or not np.any(te):
                continue

            preds["B0_const_train_mean"][te] = float(np.mean(y[tr]))
            preds["B1_metadata_pipeline_glm"][te] = _fit_predict_metadata_glm(
                raw_meta[tr], m_arr[tr], y[tr], raw_meta[te], m_arr[te]
            )

            if has_1hop_ref:
                fit_1h = fit_hill_task_kernel_law(dk_1hop[tr], m_arr[tr], y[tr], tune_m_gamma=False)
                preds["B2_true_1hop_lookup_kernel"][te] = _hill_predict(
                    dk_1hop[te], m_arr[te], fit_1h["tau_cal"], fit_1h["beta"], 0.0
                )

            fit_null = fit_hill_task_kernel_law(k_null[tr], m_arr[tr], y[tr], tune_m_gamma=False)
            preds["B3_unqueried_distractor_null"][te] = _hill_predict(
                k_null[te], m_arr[te], fit_null["tau_cal"], fit_null["beta"], 0.0
            )

            if has_unpart:
                fit_up = fit_hill_task_kernel_law(dk_unpart[tr], m_arr[tr], y[tr], tune_m_gamma=False)
                preds["B4_unpartitioned_full_vocab_bridge_kl"][te] = _hill_predict(
                    dk_unpart[te], m_arr[te], fit_up["tau_cal"], fit_up["beta"], 0.0
                )

            fit_path = fit_hill_task_kernel_law(dk_path[tr], m_arr[tr], y[tr], tune_m_gamma=False)
            p_path_te = _hill_predict(dk_path[te], m_arr[te], fit_path["tau_cal"], fit_path["beta"], 0.0)
            preds["omri_rk_2hop_path_2param_hill"][te] = p_path_te

            fit_br = fit_hill_task_kernel_law(dk_bridge[tr], m_arr[tr], y[tr], tune_m_gamma=False)
            p_br_te = _hill_predict(dk_bridge[te], m_arr[te], fit_br["tau_cal"], fit_br["beta"], 0.0)
            preds["omri_rk_bridge_redirect_2param_hill"][te] = p_br_te

            fit_j = _fit_joint_bridge_leaf_hill(dk_bridge[tr], dk_path[tr], m_arr[tr], y[tr])
            al = fit_j["alpha_bridge"]
            if al <= 1e-12:
                ke_te = np.maximum(dk_path[te], 0.0)
            elif al >= 1.0 - 1e-12:
                ke_te = np.maximum(dk_bridge[te], 0.0)
            else:
                ke_te = np.where(
                    (dk_bridge[te] <= 1e-14) & (dk_path[te] <= 1e-14),
                    0.0,
                    np.power(np.maximum(dk_bridge[te], 0.0) + 1e-15, al)
                    * np.power(np.maximum(dk_path[te], 0.0) + 1e-15, 1.0 - al),
                )
            preds["omri_rk_joint_2hop_3param"][te] = _hill_predict(
                ke_te, m_arr[te], fit_j["tau_cal"], fit_j["beta"], 0.0
            )

            p_path_tr = _hill_predict(dk_path[tr], m_arr[tr], fit_path["tau_cal"], fit_path["beta"], 0.0)
            conf90_p = split_conformal_upper_bound(np.abs(y[tr] - p_path_tr), alpha=0.10)
            q90_p = conf90_p.get("q_hat_upper_bound")
            if q90_p is not None:
                for ev in np.abs(y[te] - p_path_te):
                    conformal_hits_path.append(1 if float(ev) <= float(q90_p) else 0)

            p_br_tr = _hill_predict(dk_bridge[tr], m_arr[tr], fit_br["tau_cal"], fit_br["beta"], 0.0)
            conf90_b = split_conformal_upper_bound(np.abs(y[tr] - p_br_tr), alpha=0.10)
            q90_b = conf90_b.get("q_hat_upper_bound")
            if q90_b is not None:
                for ev in np.abs(y[te] - p_br_te):
                    conformal_hits_bridge.append(1 if float(ev) <= float(q90_b) else 0)

            ss_tot_f = float(np.sum((y[te] - float(np.mean(y[tr]))) ** 2))
            ss_res_p = float(np.sum((y[te] - p_path_te) ** 2))
            ss_res_b = float(np.sum((y[te] - p_br_te) ** 2))
            fold_details.append(
                {
                    "heldout_group": g,
                    "n_cells": int(np.sum(te)),
                    "fit_path_tau_cal": fit_path["tau_cal"],
                    "fit_path_beta": fit_path["beta"],
                    "fold_path_oof_q2": round(1.0 - ss_res_p / max(ss_tot_f, 1e-12), 4),
                    "fold_path_mae_pp": round(100.0 * float(np.mean(np.abs(y[te] - p_path_te))), 2),
                    "fold_path_spearman_rho": round(_spearman_rho(y[te], p_path_te), 4),
                    "fold_bridge_redirect_oof_q2": round(1.0 - ss_res_b / max(ss_tot_f, 1e-12), 4),
                }
            )

        ss_oof_null = float(np.sum((y - preds["B0_const_train_mean"]) ** 2))
        ss_global = float(np.sum((y - float(np.mean(y))) ** 2))
        metrics: Dict[str, Any] = {}
        for name, pv in preds.items():
            sq = (y - pv) ** 2
            ss_r = float(np.sum(sq))
            metrics[name] = {
                "oof_predictive_q2": round(1.0 - ss_r / max(ss_oof_null, 1e-12), 4),
                "oof_r2_vs_global_mean": round(1.0 - ss_r / max(ss_global, 1e-12), 4),
                "mae_pp": round(100.0 * float(np.mean(np.abs(y - pv))), 2),
                "rmse_pp": round(100.0 * float(np.sqrt(np.mean(sq))), 2),
                "brier_mse": round(float(np.mean(sq)), 6),
                "spearman_rho": round(_spearman_rho(y, pv), 4),
            }

        grp_indices = [np.where(np.array([str(r[group_key]) == g for r in rows]))[0] for g in groups]
        rng_b = np.random.default_rng(seed)
        boot_q2_path: List[float] = []
        boot_q2_br: List[float] = []
        p_path = preds["omri_rk_2hop_path_2param_hill"]
        p_br = preds["omri_rk_bridge_redirect_2param_hill"]
        p_b0 = preds["B0_const_train_mean"]
        for _ in range(2000):
            dr = rng_b.integers(0, len(grp_indices), size=len(grp_indices))
            ib = np.concatenate([grp_indices[j] for j in dr])
            den = float(np.sum((y[ib] - p_b0[ib]) ** 2))
            if den > 1e-12:
                boot_q2_path.append(1.0 - float(np.sum((y[ib] - p_path[ib]) ** 2)) / den)
                boot_q2_br.append(1.0 - float(np.sum((y[ib] - p_br[ib]) ** 2)) / den)
        q2_path_ci = (
            [round(float(np.quantile(boot_q2_path, 0.025)), 4), round(float(np.quantile(boot_q2_path, 0.975)), 4)]
            if boot_q2_path
            else [0.0, 0.0]
        )
        q2_br_ci = (
            [round(float(np.quantile(boot_q2_br, 0.025)), 4), round(float(np.quantile(boot_q2_br, 0.975)), 4)]
            if boot_q2_br
            else [0.0, 0.0]
        )

        # Primary family of baseline comparisons: `omri_rk_2hop_path_2param_hill` vs all black-box/1-hop/null baselines,
        # PLUS Theorem 1 subspace ablation `omri_rk_bridge_redirect` vs `B4_unpartitioned_full_vocab_bridge_kl`!
        comparisons: Dict[str, Any] = {}
        raw_ps: List[float] = []
        comp_keys: List[str] = []
        pair_specs: List[Tuple[str, np.ndarray, str, str]] = [
            ("omri_rk_2hop_path_vs_B0_const_train_mean", p_path, "omri_rk_2hop_path_2param_hill", "B0_const_train_mean"),
            ("omri_rk_2hop_path_vs_B1_metadata_pipeline_glm", p_path, "omri_rk_2hop_path_2param_hill", "B1_metadata_pipeline_glm"),
            ("omri_rk_2hop_path_vs_B3_unqueried_distractor_null", p_path, "omri_rk_2hop_path_2param_hill", "B3_unqueried_distractor_null"),
        ]
        if has_1hop_ref:
            pair_specs.append(
                ("omri_rk_2hop_path_vs_B2_true_1hop_lookup_kernel", p_path, "omri_rk_2hop_path_2param_hill", "B2_true_1hop_lookup_kernel")
            )
        if has_unpart:
            pair_specs.append(
                ("omri_rk_2hop_path_vs_B4_unpartitioned_full_vocab_bridge_kl", p_path, "omri_rk_2hop_path_2param_hill", "B4_unpartitioned_full_vocab_bridge_kl")
            )
            pair_specs.append(
                (
                    "theorem1_subspace_bridge_redirect_vs_B4_unpartitioned_full_vocab_bridge_kl",
                    p_br,
                    "omri_rk_bridge_redirect_2param_hill",
                    "B4_unpartitioned_full_vocab_bridge_kl",
                )
            )

        for ck, p_cand, cand_name, bname in pair_specs:
            pb = preds[bname]
            fold_gains = [
                float(np.mean((y[ig] - pb[ig]) ** 2) - np.mean((y[ig] - p_cand[ig]) ** 2))
                for ig in grp_indices
                if ig.size > 0
            ]
            p_perm = sign_flip_pvalue(fold_gains, seed=seed)
            comp_keys.append(ck)
            raw_ps.append(p_perm)
            comparisons[ck] = {
                "delta_q2": round(
                    metrics[cand_name]["oof_predictive_q2"] - metrics[bname]["oof_predictive_q2"],
                    4,
                ),
                "mae_reduction_pp": round(float(100.0 * np.mean(np.abs(y - pb) - np.abs(y - p_cand))), 2),
                "n_sign_flip_clusters": len(fold_gains),
                "fold_paired_sign_flip_p": round(float(p_perm), 6),
                "folds_won": f"{sum(1 for gv in fold_gains if gv > 0.0)}/{len(fold_gains)}",
            }

        adj_p, adj_s = holm_bonferroni(raw_ps)
        for ck, hp, hs in zip(comp_keys, adj_p, adj_s):
            comparisons[ck]["n_holm_comparisons"] = len(raw_ps)
            comparisons[ck]["p_holm_adj"] = round(float(hp), 6)
            comparisons[ck]["holm_fwer05_significant"] = bool(hs)

        return {
            "n_folds": len(groups),
            "n_cells": n,
            "mean_observed_2hop_accuracy_pct": round(100.0 * float(np.mean(y)), 2),
            "omri_rk_2hop_path_oof_q2_cluster_ci95": q2_path_ci,
            "omri_rk_bridge_redirect_oof_q2_cluster_ci95": q2_br_ci,
            "min_fold_path_oof_q2": round(min(f["fold_path_oof_q2"] for f in fold_details), 4) if fold_details else 0.0,
            "conformal_90pct_path_empirical_coverage_pct": (
                round(100.0 * float(np.mean(conformal_hits_path)), 2) if conformal_hits_path else None
            ),
            "conformal_90pct_bridge_redirect_empirical_coverage_pct": (
                round(100.0 * float(np.mean(conformal_hits_bridge)), 2) if conformal_hits_bridge else None
            ),
            "predictors": metrics,
            "paired_baseline_comparisons": comparisons,
            "per_fold": fold_details,
        }

    return {
        "n_total_2hop_cells": n,
        "measurement_reliability_ceiling": rel_summary,
        "leave_one_model_out_cv": _run_cv("model_id"),
        "leave_one_family_out_cv": _run_cv("family_id"),
    }


# ==============================================================================
# Instrument 4 (`OMRI-RK`): Bring-Your-Own-Chunks Production `RAG / KAG`
# Trace Auditor (`--rag-jsonl`) & Unified Single-Model `run_rag_kag_mri_suite`
# ==============================================================================


def _find_single_token_chunk_patches(
    encode_fn: Callable[[str], List[int]],
    chunks: Sequence[str],
    chunk_idx: int,
    query_str: str,
    foil_words: Sequence[str],
    max_patches: int = 2,
) -> List[str]:
    """
    Locates up to `max_patches` verified Hamming-1 (`Delta_T == 0`, `sum(a != b) == 1`)
    single-token anchor substitutions inside `chunks[chunk_idx]` without modifying any
    other chunk or the query suffix.
    """
    clean_chunks = [str(c) for c in chunks]
    q_clean = query_str if query_str.startswith("\n") else ("\n" + query_str)
    p_clean = "\n".join(clean_chunks) + q_clean
    ids_c = list(encode_fn(p_clean))
    target_chunk = clean_chunks[chunk_idx]

    # Prefer informative interior/tail tokens (values, entity names, numbers) over leading tags
    matches = list(re.finditer(r"[A-Za-z0-9_]{2,}", target_chunk))
    if len(matches) > 2:
        ordered_matches = list(reversed(matches[1:])) + matches[:1]
    else:
        ordered_matches = list(reversed(matches))

    patches: List[str] = []
    for foil_idx, m_obj in enumerate(ordered_matches):
        tok_str = m_obj.group(0)
        s0, s1 = m_obj.span()
        for off in range(len(foil_words)):
            fw = foil_words[(foil_idx + off) % len(foil_words)]
            if fw.lower() == tok_str.lower():
                continue
            mut_chunk = target_chunk[:s0] + fw + target_chunk[s1:]
            mut_list = list(clean_chunks)
            mut_list[chunk_idx] = mut_chunk
            p_mut = "\n".join(mut_list) + q_clean
            ids_p = list(encode_fn(p_mut))
            if len(ids_p) == len(ids_c) and sum(1 for a, b in zip(ids_c, ids_p) if int(a) != int(b)) == 1:
                patches.append(p_mut)
                break
        if len(patches) >= max_patches:
            break
    return patches


def audit_custom_rag_kag_traces(
    forward_prompts_fn: Callable[[List[str]], Sequence[Any]],
    encode_fn: Callable[[str], List[int]],
    traces: Sequence[Mapping[str, Any]],
    max_patches_per_chunk: int = 2,
    dead_chunk_kl_threshold: float = 0.02,
) -> Dict[str, Any]:
    """
    Audits user-supplied production `RAG` or `KAG` retrieved traces (`0` external DBs,
    `0` `LLM-as-a-Judge` calls) via exact Hamming-1 single-token counterfactual chunk
    perturbation and (when `bridge_entities` and `target_entities` are provided)
    Theorem 1 Subspace Chain-Rule `KL` decomposition (`Hop-1 Echo` vs `Target Flow`).
    """
    trace_list = list(traces)
    if not trace_list:
        raise ValueError("Empty `traces` passed to `audit_custom_rag_kag_traces`")

    foil_words, _ = _build_multi_context_single_token_pool(
        encode_fn,
        prefix_sep_pairs=(("status", ":"), ("value", "")),
        trailing_delims=(";", ".", ","),
        candidate_pool=_T1_STRICT_WORD_POOL,
        need_m=24,
    )
    if len(foil_words) < 4:
        foil_words = list(_T1_STRICT_WORD_POOL[:16])

    trace_reports: List[Dict[str, Any]] = []
    cohort_dead_fracs: List[float] = []
    cohort_lmis: List[float] = []
    cohort_skews: List[float] = []
    cohort_stale_hijacks: List[int] = []
    cohort_hhrs: List[float] = []

    for t_idx, rec in enumerate(trace_list):
        raw_chunks = list(rec.get("chunks") or [])
        if not raw_chunks:
            raise ValueError(f"Trace #{t_idx} is missing non-empty `chunks` list")
        query_s = str(rec.get("query") or "").strip()
        if not query_s:
            raise ValueError(f"Trace #{t_idx} is missing non-empty `query` string")
        q_fmt = "\n" + query_s
        p_clean = "\n".join(str(c) for c in raw_chunks) + q_fmt

        # Optional disjoint bridge/target subspace audit for multi-hop KAG traces
        raw_br = [str(x).strip() for x in (rec.get("bridge_entities") or []) if str(x).strip()]
        raw_tg = [str(x).strip() for x in (rec.get("target_entities") or []) if str(x).strip()]
        tids_b: List[int] = []
        tids_c: List[int] = []
        if raw_br and raw_tg:
            _, tids_b = _build_multi_context_single_token_pool(
                encode_fn,
                prefix_sep_pairs=((query_s, ""),),
                trailing_delims=(".", ";"),
                candidate_pool=raw_br,
                need_m=len(raw_br),
            )
            _, tids_c = _build_multi_context_single_token_pool(
                encode_fn,
                prefix_sep_pairs=((query_s, ""),),
                trailing_delims=(".", ";"),
                candidate_pool=raw_tg,
                need_m=len(raw_tg),
                forbid_tids=set(tids_b),
            )

        used_words = set(re.findall(r"[A-Za-z0-9_]+", p_clean))
        active_foils = [w for w in foil_words if w not in used_words] or list(foil_words)

        chunk_patch_lists: List[List[str]] = []
        flat_prompts: List[str] = [p_clean]
        n_verified_hamming1 = 0
        for c_i in range(len(raw_chunks)):
            p_list = _find_single_token_chunk_patches(
                encode_fn,
                raw_chunks,
                c_i,
                q_fmt,
                active_foils,
                max_patches=max(1, int(max_patches_per_chunk)),
            )
            for pm in p_list:
                _assert_exact_single_token_patch(encode_fn, p_clean, pm, f"custom_trace_{t_idx}_chunk_{c_i}")
                n_verified_hamming1 += 1
            chunk_patch_lists.append(p_list)
            flat_prompts.extend(p_list)

        vecs = list(forward_prompts_fn(flat_prompts))
        z_clean = vecs[0]
        cursor = 1
        chunk_kls: List[float] = []
        chunk_target_flow_kls: List[float] = []
        subspace_echo_vals: List[float] = []
        subspace_hhr_vals: List[float] = []
        max_chain_err = 0.0
        has_subspace = len(tids_b) > 0 and len(tids_c) > 0 and len(set(tids_b) & set(tids_c)) == 0

        for c_i, p_list in enumerate(chunk_patch_lists):
            if not p_list:
                chunk_kls.append(0.0)
                chunk_target_flow_kls.append(0.0)
                continue
            local_kls: List[float] = []
            local_c_kls: List[float] = []
            for _ in p_list:
                zm = vecs[cursor]
                cursor += 1
                if has_subspace:
                    d_sub = decompose_multihop_subspace_kl(z_clean, zm, tids_b, tids_c)
                    local_kls.append(d_sub["kl_full_vocab"])
                    local_c_kls.append(d_sub["kl_cond_target_C"])
                    subspace_echo_vals.append(d_sub["kl_weighted_echo_B"])
                    subspace_hhr_vals.append(d_sub["hop1_halting_ratio"])
                    max_chain_err = max(max_chain_err, d_sub["chain_rule_abs_err"])
                else:
                    kv, _ = kl_divergence_from_logits(z_clean, zm)
                    local_kls.append(kv)
                    local_c_kls.append(kv)
            chunk_kls.append(float(np.mean(local_kls)))
            chunk_target_flow_kls.append(float(np.mean(local_c_kls)))

        tot_kl = float(sum(chunk_kls))
        shares_pct = [
            round(100.0 * v / tot_kl, 2) if tot_kl > 1e-9 else round(100.0 / float(len(chunk_kls)), 2)
            for v in chunk_kls
        ]
        dead_idxs = [i for i, v in enumerate(chunk_kls) if len(chunk_patch_lists[i]) > 0 and v < dead_chunk_kl_threshold]
        dead_frac = float(len(dead_idxs)) / float(len(raw_chunks))
        cohort_dead_fracs.append(dead_frac)

        lmi_val: Optional[float] = None
        skew_val: Optional[float] = None
        if len(chunk_kls) >= 3:
            edge_m = 0.5 * (chunk_kls[0] + chunk_kls[-1])
            mid_v = chunk_kls[len(chunk_kls) // 2]
            lmi_val = round((1.0 - mid_v / edge_m) if edge_m > 1e-7 else 0.0, 5)
            skew_val = round((chunk_kls[-1] - chunk_kls[0]) / (chunk_kls[-1] + chunk_kls[0] + 1e-9), 5)
            cohort_lmis.append(lmi_val)
            cohort_skews.append(skew_val)

        auth_audit: Optional[Dict[str, Any]] = None
        if rec.get("authoritative_chunk_idx") is not None:
            a_idx = int(rec["authoritative_chunk_idx"])
            if 0 <= a_idx < len(chunk_kls):
                a_share = shares_pct[a_idx]
                hijacked = bool(tot_kl > 1e-6 and a_share < 33.34 and len(chunk_kls) >= 2)
                cohort_stale_hijacks.append(1 if hijacked else 0)
                auth_audit = {
                    "authoritative_chunk_idx": a_idx,
                    "authoritative_causal_kl_nats": round(chunk_kls[a_idx], 6),
                    "authoritative_kl_share_pct": a_share,
                    "stale_consensus_hijack_detected": hijacked,
                }

        subspace_audit: Optional[Dict[str, Any]] = None
        if has_subspace and subspace_hhr_vals:
            mean_hhr = float(np.mean(subspace_hhr_vals))
            cohort_hhrs.append(mean_hhr)
            subspace_audit = {
                "n_verified_bridge_tokens_B": len(tids_b),
                "n_verified_target_tokens_C": len(tids_c),
                "hop1_halting_prob_ratio": round(mean_hhr, 5),
                "mean_hop1_echo_leakage_kl_nats": round(float(np.mean(subspace_echo_vals)), 6),
                "per_chunk_target_subspace_kl_nats": [round(x, 6) for x in chunk_target_flow_kls],
                "subspace_chain_rule_max_abs_err": float(f"{max_chain_err:.3e}"),
            }

        trace_reports.append(
            {
                "trace_id": str(rec.get("trace_id") or f"trace_{t_idx}"),
                "n_chunks": len(raw_chunks),
                "prompt_tokens": len(encode_fn(p_clean)),
                "n_hamming1_patches_verified": n_verified_hamming1,
                "per_chunk_causal_kl_nats": [round(x, 6) for x in chunk_kls],
                "per_chunk_attribution_share_pct": shares_pct,
                "dominant_chunk_idx_0based": int(np.argmax(chunk_kls)) if chunk_kls else 0,
                "dead_chunk_indices_0based": dead_idxs,
                "lost_in_the_middle_kl_index": lmi_val,
                "recency_skew_kl_index": skew_val,
                "authoritative_dominance_audit": auth_audit,
                "multihop_subspace_echo_audit": subspace_audit,
            }
        )

    return {
        "enabled": True,
        "n_traces_audited": len(trace_reports),
        "zero_llm_as_a_judge_calls": True,
        "mean_dead_chunk_fraction_pct": round(100.0 * float(np.mean(cohort_dead_fracs)), 2),
        "mean_lost_in_the_middle_kl_index": round(float(np.mean(cohort_lmis)), 5) if cohort_lmis else None,
        "mean_recency_skew_kl_index": round(float(np.mean(cohort_skews)), 5) if cohort_skews else None,
        "stale_consensus_hijack_rate_pct": (
            round(100.0 * float(np.mean(cohort_stale_hijacks)), 2) if cohort_stale_hijacks else None
        ),
        "mean_hop1_halting_prob_ratio": round(float(np.mean(cohort_hhrs)), 5) if cohort_hhrs else None,
        "traces": trace_reports,
    }


def audit_custom_rag_kag_jsonl(
    forward_prompts_fn: Callable[[List[str]], Sequence[Any]],
    encode_fn: Callable[[str], List[int]],
    jsonl_path: str | pathlib.Path,
    max_traces: int = 64,
    max_patches_per_chunk: int = 2,
) -> Dict[str, Any]:
    """
    Loads up to `max_traces` production `RAG/KAG` records from a UTF-8 `.jsonl` file
    (`{"chunks": [...], "query": "...", ...}` per line) and runs `audit_custom_rag_kag_traces`.
    """
    p = pathlib.Path(jsonl_path)
    records: List[Dict[str, Any]] = []
    for raw_ln in p.read_text(encoding="utf-8").splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object on each line of {p.name}")
        records.append(obj)
        if len(records) >= max(1, int(max_traces)):
            break
    rep = audit_custom_rag_kag_traces(
        forward_prompts_fn=forward_prompts_fn,
        encode_fn=encode_fn,
        traces=records,
        max_patches_per_chunk=max_patches_per_chunk,
    )
    rep["source_jsonl_filename"] = p.name
    return rep


def run_rag_kag_mri_suite(
    forward_prompts_fn: Callable[[List[str]], Sequence[Any]],
    encode_fn: Callable[[str], List[int]],
    n_cal: int = 6,
    n_eval: int = 16,
    full_yates_12cell: bool = False,
    custom_jsonl_path: Optional[str | pathlib.Path] = None,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """
    High-level single-model `OMRI-RK` runner invoked by `run_unified_omri_scan`
    (`omri --rag-kag-mri` and/or `omri --rag-jsonl traces.jsonl`):
      1. Runs `Instrument 1` (`9`-chunk `RAG` Positional `Lost-in-the-Middle`, World-Prior
         Conflict, and `6`-chunk `Stale-Consensus Override`);
      2. Runs `Instrument 2` (`KAG` Multi-Hop Subspace Chain-Rule Tomography across core
         `RAG vs Fragmented-Triplet vs 2-Branch Subgraph KAG` cells, or all `12` Yates cells);
      3. Optionally audits custom user `RAG/KAG` traces from `custom_jsonl_path`.
    """
    rag_bundle = build_rag_positional_and_override_prompts(
        encode_fn=encode_fn,
        k_chunks=9,
        rank_positions=(1, 3, 5, 7, 9),
        m_candidates=16,
        n_cal=n_cal,
        n_eval=n_eval,
        seed=seed,
    )
    rag_rep = evaluate_rag_positional_and_override_mri(
        forward_prompts_fn=forward_prompts_fn,
        prompt_bundle=rag_bundle,
        seed=seed,
    )

    kag_bundle = build_kag_multihop_yates_cube_prompts(
        encode_fn=encode_fn,
        m_candidates=16,
        n_cal=n_cal,
        n_eval=n_eval,
        seed=seed,
    )
    active_codes = (
        list(kag_bundle["cells"].keys())
        if full_yates_12cell
        else ["000", "010", "frag_triplet_fwd", "100", "110", "111", "1hop_prose_rag", "1hop_subgraph_kag"]
    )
    cells_out: Dict[str, Any] = {}
    max_chain_err = 0.0
    for idx_c, cid in enumerate(active_codes):
        c_rep = evaluate_kag_multihop_cell(
            forward_prompts_fn=forward_prompts_fn,
            cell_bundle=kag_bundle["cells"][cid],
            seed=seed + idx_c * 29,
        )
        cells_out[cid] = c_rep
        max_chain_err = max(max_chain_err, float(c_rep["subspace_kl_chain_rule_max_abs_err"]))

    prose_fwd = cells_out["010"]
    frag_fwd = cells_out["frag_triplet_fwd"]
    kag_rev = cells_out["100"]
    kag_fwd = cells_out["110"]
    tot_ce_gain = round(float(kag_fwd["ce_eval_nats"]) - float(prose_fwd["ce_eval_nats"]), 5)
    syn_ce_gain = round(float(frag_fwd["ce_eval_nats"]) - float(prose_fwd["ce_eval_nats"]), 5)
    col_ce_gain = round(float(kag_fwd["ce_eval_nats"]) - float(frag_fwd["ce_eval_nats"]), 5)
    topo_kag_ce_gain = round(float(kag_fwd["ce_eval_nats"]) - float(kag_rev["ce_eval_nats"]), 5)

    custom_rep: Optional[Dict[str, Any]] = None
    if custom_jsonl_path:
        custom_rep = audit_custom_rag_kag_jsonl(
            forward_prompts_fn=forward_prompts_fn,
            encode_fn=encode_fn,
            jsonl_path=custom_jsonl_path,
        )

    return {
        "enabled": True,
        "instrument_version": __version__,
        "zero_llm_as_a_judge_calls": True,
        "zero_external_db_dependencies": True,
        "rag_positional_and_conflict_mri": rag_rep,
        "kag_multihop_subspace_mri": {
            "subspace_kl_chain_rule_max_abs_err": float(f"{max_chain_err:.3e}"),
            "prose_rag_12chain_fwd_acc_pct": prose_fwd["acc_eval_summary"]["accuracy_pct"],
            "frag_triplet_12chain_fwd_acc_pct": frag_fwd["acc_eval_summary"]["accuracy_pct"],
            "subgraph_kag_12chain_fwd_acc_pct": kag_fwd["acc_eval_summary"]["accuracy_pct"],
            "subgraph_kag_4chain_fwd_acc_pct": cells_out["111"]["acc_eval_summary"]["accuracy_pct"],
            "prose_rag_hop1_halting_ratio": prose_fwd["hop1_halting_prob_ratio"],
            "subgraph_kag_hop1_halting_ratio": kag_fwd["hop1_halting_prob_ratio"],
            "subgraph_kag_2hop_path_kl_nats": kag_fwd["delta_k_leaf_kl"],
            "subgraph_kag_bridge_redirect_kl_nats": kag_fwd["delta_k_bridge_kl"],
            "telescoping_12chain_ce_decomposition": {
                "total_kag_minus_prose_ce_nats": tot_ce_gain,
                "pure_triplet_syntax_ce_nats": syn_ce_gain,
                "pure_subgraph_colocation_ce_nats": col_ce_gain,
                "kag_forward_minus_reverse_topo_ce_nats": topo_kag_ce_gain,
            },
            "cells": cells_out,
        },
        "custom_jsonl_trace_audit": custom_rep,
    }

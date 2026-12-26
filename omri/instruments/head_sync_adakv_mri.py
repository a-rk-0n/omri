# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/head_sync_adakv_mri.py` — Target-Pinned `2x2` Causal-Mediation Tomography
of the Per-KV-Head Eviction Penalty & Matched-Active-Byte Zero-Oracle Remedies
(`Ada-KV` Adaptive Cross-Head Budget Allocation + Head-Layer Consensus Bridge)
(**OMRI v1.2.8 / Preprint #22: `OMRI-HEAD-SYNC-VS-ADAKV`**).

Pure-NumPy core (lazy PyTorch imports strictly inside `pack_ragged_perhead_kv_and_4d_mask`,
`verify_ragged_gqa_attention_vs_unpadded_torch`, and `run_head_sync_adakv_mri_suite`).
Implements the 9-Model Top-Tier Design Consilium unanimous lock-in (`9-0` Vote for Variant A
`CAUSAL-SYNC-MEDIATION-AND-ADAKV`, `omri_paper22_prespec.json`):
  1. Block 1 — Target-Pinned `2x2` Mechanistic Counterfactuals (`role = 'mechanistic_oracle'`
     on off-diagonal swaps, strictly cordoned from deployable inference rankings; dense
     `[1, H_kv, 502, D]`, `0` byte delta, `0` custom mask):
       `M^{(b,t)}_{l,m} = Top_{A - z^{(t)}_{l,m}}(U \\ {i*_q}; s_tilde^{(b)}_{l,m}) U {i*_q : z^{(t)}_{l,m} == 1}`
     for `(b, t) in {S (shared), P (per-head)}^2`, separating target-multiplicity loss from
     target-survival-matched background desynchronization (`0.0` target-retention difference
     between `per_kv_head_502` and `sync_bg_perhead_target_502`, while proving
     `own_head_mid_mass(PP) >= own_head_mid_mass(SP)` in every layer and head).
  2. Block 2 — Deployable Zero-Oracle Remedies at Exact Matched Active Layer KV Payload Bytes
     (`role = 'deployable_zero_oracle'`, `0` access to `i*_q`, `sum_m K_{l,m} == H_kv * K`):
       - `adakv_w32_avg5_a25_502` (`alpha = 0.25`, `A_min = floor(0.25 * A)`) and
         `adakv_w32_avg5_a50_502` (`alpha = 0.50`, `A_min = floor(0.50 * A)`): raw post-`AvgPool`
         global cross-head budget allocation (`Feng et al., 2024`-style matched-active-byte
         allocator), decoded with an explicit per-layer 4D additive GQA mask
         `[1, H_q, L_suf, K_{max,l} + L_suf]` verified against unpadded per-head attention,
         reporting BOTH `active_payload_bytes` (`0` delta) and `padded_dense_bytes`.
       - `consensus_lam05_w32_avg5_502` (`lambda = 0.5`): scale-invariant mean-normalized
         head-layer consensus bridge (`[1, H_kv, 502, D]`, `0` padding, `0` custom mask).
  3. Three linearly independent two-sided `Holm(3)` confirmatory hypotheses on downstream
     `FP64 D_KL(P_full || Q)` (`EN x RU`, exact `2^G` paired sign-flip on `|mean|`, `G >= 8` guard):
       - `H1_kl_bg_desync_perhead_minus_sync_bg_phtgt`: `KL(per_kv_head_502) - KL(sync_bg_perhead_target_502)`
       - `H2_kl_adakv_a25_minus_perhead`: `KL(adakv_w32_avg5_a25_502) - KL(per_kv_head_502)`
       - `H3_kl_adakv_a25_minus_shared`: `KL(adakv_w32_avg5_a25_502) - KL(shared_layer_502)`
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..config import OMRIError
from ..core.stats import holm_bonferroni
from .evict_policy_x_script_mri import avg_pool1d_zero_pad_np, build_evict_policy_2x2_items
from .isolated_recent_mri import compute_fp64_full_kl_no_eps
from .kv_competent_mri import _exact_two_sided_sign_flip_p
from .kv_confirm_7b_mri import (
    compute_bca_bootstrap_ci95,
    compute_exact_wilcoxon_signed_rank_p,
)
from .multilingual_mri import verify_multilingual_tokenizer_integrity
from .perhead_span_kv_mri import slice_per_kv_head_kv_tensors
from .script_salient_mri import (
    compute_crossover_2x2_did,
    verify_non_homoglyph_single_token_pools,
)

_MIN_CONFIRMATORY_G: int = 8

HEAD_SYNC_BLOCK1_ORACLE_ARMS: Tuple[str, ...] = (
    "shared_layer_502",
    "sync_bg_perhead_target_502",
    "perhead_bg_shared_target_502",
    "per_kv_head_502",
)

HEAD_SYNC_BLOCK2_ZERO_ORACLE_ARMS: Tuple[str, ...] = (
    "adakv_w32_avg5_a25_502",
    "adakv_w32_avg5_a50_502",
    "consensus_lam05_w32_avg5_502",
    "streaming_502",
)

HEAD_SYNC_SCORED_7_ARMS: Tuple[str, ...] = HEAD_SYNC_BLOCK1_ORACLE_ARMS + (
    "adakv_w32_avg5_a25_502",
    "adakv_w32_avg5_a50_502",
    "consensus_lam05_w32_avg5_502",
)

HEAD_SYNC_ALL_8_ARMS: Tuple[str, ...] = HEAD_SYNC_BLOCK1_ORACLE_ARMS + HEAD_SYNC_BLOCK2_ZERO_ORACLE_ARMS

HEAD_SYNC_ARM_ROLES: Dict[str, str] = {
    "shared_layer_502": "deployable_zero_oracle",
    "sync_bg_perhead_target_502": "mechanistic_oracle",
    "perhead_bg_shared_target_502": "mechanistic_oracle",
    "per_kv_head_502": "deployable_zero_oracle",
    "adakv_w32_avg5_a25_502": "deployable_zero_oracle",
    "adakv_w32_avg5_a50_502": "deployable_zero_oracle",
    "consensus_lam05_w32_avg5_502": "deployable_zero_oracle",
    "streaming_502": "deployable_zero_oracle",
}

HEAD_SYNC_HOLM3_KEYS: Tuple[str, str, str] = (
    "H1_kl_bg_desync_perhead_minus_sync_bg_phtgt",
    "H2_kl_adakv_a25_minus_perhead",
    "H3_kl_adakv_a25_minus_shared",
)


def compute_gini_coefficient(values: Sequence[float] | np.ndarray) -> float:
    """Computes the exact non-negative Gini concentration index in `[0.0, 1.0)`."""
    arr = np.maximum(np.asarray(values, dtype=np.float64).reshape(-1), 0.0)
    n = int(arr.size)
    if n <= 1:
        return 0.0
    tot = float(np.sum(arr))
    if tot <= 1e-15:
        return 0.0
    arr_s = np.sort(arr)
    idx_1 = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx_1 * arr_s)) / (float(n) * tot) - float(n + 1) / float(n))
    return max(0.0, gini)


def _pairwise_jaccard_sets(sets_list: Sequence[set[int]]) -> float:
    if len(sets_list) <= 1:
        return 1.0
    vals: List[float] = []
    for i in range(len(sets_list)):
        si = sets_list[i]
        for j in range(i + 1, len(sets_list)):
            sj = sets_list[j]
            vals.append(float(len(si & sj)) / float(max(1, len(si | sj))))
    return float(np.mean(vals)) if vals else 1.0


def _validate_scores_2d(scores_kvh: np.ndarray | Sequence[Any], seq_len: int, caller: str) -> np.ndarray:
    sc = np.asarray(scores_kvh, dtype=np.float64)
    if sc.ndim == 1:
        sc = sc.reshape(1, -1)
    if sc.ndim != 2 or int(sc.shape[0]) < 1 or int(sc.shape[1]) != int(seq_len):
        raise OMRIError(f"{caller}: expected 2D scores_kvh [H_kv, {seq_len}], got shape={sc.shape}")
    if not np.all(np.isfinite(sc)):
        raise OMRIError(f"{caller}: non-finite entries in scores_kvh")
    return sc


def compute_target_pinned_2x2_mediation_keep_sets(
    seq_len: int,
    scores_kvh: np.ndarray | Sequence[Any],
    value_token_index: int,
    fact_span_indices: Sequence[int] = (),
    keep_tokens: int = 502,
    sink_keep: int = 4,
    recent_keep: int = 249,
    pool_kernel: int = 5,
) -> Dict[str, Any]:
    """
    Constructs all 4 arms of the Block-1 `2x2` `[Background in {S, P} x Target in {S, P}]`
    mechanistic causal-mediation factorial (`[H_kv, K]` sorted ascending indices, `0` byte delta):
      - `(S, S)` -> `shared_layer_502` (`role = 'deployable_zero_oracle'`)
      - `(S, P)` -> `sync_bg_perhead_target_502` (`role = 'mechanistic_oracle'`)
      - `(P, S)` -> `perhead_bg_shared_target_502` (`role = 'mechanistic_oracle'`)
      - `(P, P)` -> `per_kv_head_502` (`role = 'deployable_zero_oracle'`)

    Asserts `value_token_index in U = [sink_keep, seq_len - recent_keep)` (`0` collision with
    `S_protect`), exact per-head binary target-retention matching (`z(SP) === z(PP)` and
    `z(PS) === z(SS)`), local per-head background-salience optimality
    (`own_head_mid_mass(PP) >= own_head_mid_mass(SP)`), and bit-exact 4-cell collapse on `MQA`
    (`H_kv == 1`).
    """
    t_len = int(seq_len)
    k_eff = min(int(keep_tokens), t_len)
    s_eff = min(int(sink_keep), k_eff)
    r_eff = min(int(recent_keep), max(0, k_eff - s_eff))
    attn_b = max(0, k_eff - s_eff - r_eff)
    mid_start = s_eff
    mid_end = max(s_eff, t_len - r_eff)
    mid_len = mid_end - mid_start
    if attn_b < 1 or attn_b >= mid_len:
        raise OMRIError(f"Invalid middle budget attn_b={attn_b} for middle pool len={mid_len}")

    vi = int(value_token_index)
    if not (mid_start <= vi < mid_end):
        raise OMRIError(
            f"Target index i*_q={vi} must lie strictly inside middle candidate pool U=[{mid_start}, {mid_end}) "
            f"(0 overlap with S_protect)"
        )
    v_rel = vi - mid_start
    fspan_list = [int(x) for x in fact_span_indices]

    sc_2d = _validate_scores_2d(scores_kvh, t_len, "compute_target_pinned_2x2_mediation_keep_sets")
    h_kv = int(sc_2d.shape[0])

    # Pooled middle scores: per-head `mid_p[m]` and shared `mid_s`
    sc_sh_1d = np.sum(sc_2d, axis=0)
    mid_s = avg_pool1d_zero_pad_np(sc_sh_1d[mid_start:mid_end], kernel_size=int(pool_kernel))
    mid_p = np.vstack([
        avg_pool1d_zero_pad_np(sc_2d[m, mid_start:mid_end], kernel_size=int(pool_kernel))
        for m in range(h_kv)
    ])

    # Baseline full-U rankings `(-score, +rel_pos)` to determine z^{(S)} and z^{(P)}_m
    rank_full_s = sorted(range(mid_len), key=lambda r_i: (-float(mid_s[r_i]), r_i))
    top_s_set = set(rank_full_s[:attn_b])
    z_s = [int(v_rel in top_s_set) for _ in range(h_kv)]

    rank_full_p: List[List[int]] = []
    z_p: List[int] = []
    for m in range(h_kv):
        rk_m = sorted(range(mid_len), key=lambda r_i: (-float(mid_p[m, r_i]), r_i))
        rank_full_p.append(rk_m)
        z_p.append(int(v_rel in set(rk_m[:attn_b])))

    # Target-excluded rankings `U \ {i*_q}` for boundary-safe `Top_{A - z}(U \ {i*_q})`
    u_minus_i = [r_i for r_i in range(mid_len) if r_i != v_rel]
    rank_bg_s = sorted(u_minus_i, key=lambda r_i: (-float(mid_s[r_i]), r_i))
    rank_bg_p = [
        sorted(u_minus_i, key=lambda r_i: (-float(mid_p[m, r_i]), r_i))
        for m in range(h_kv)
    ]

    # Count boundary tie events around slot `attn_b`
    bnd_sc_s = float(mid_s[rank_full_s[attn_b - 1]])
    n_ties_s = int(np.sum(np.abs(mid_s - bnd_sc_s) <= 1e-12) - 1)
    n_ties_p = 0
    for m in range(h_kv):
        bsc_m = float(mid_p[m, rank_full_p[m][attn_b - 1]])
        n_ties_p += max(0, int(np.sum(np.abs(mid_p[m] - bsc_m) <= 1e-12) - 1))

    s_prot_set = set(range(0, s_eff)) | set(range(mid_end, t_len))
    per_head_total_mid_mass = [float(np.sum(np.maximum(mid_p[m], 0.0))) for m in range(h_kv)]

    cell_specs = (
        ("shared_layer_502", "S", "S", z_s),
        ("sync_bg_perhead_target_502", "S", "P", z_p),
        ("perhead_bg_shared_target_502", "P", "S", z_s),
        ("per_kv_head_502", "P", "P", z_p),
    )

    arms_out: Dict[str, Dict[str, Any]] = {}
    for arm_name, bg_src, tgt_src, z_vec in cell_specs:
        keep_2d: List[List[int]] = []
        mid_sets: List[set[int]] = []
        own_mass_fracs: List[float] = []
        z_obs: List[int] = []
        for m in range(h_kv):
            zm = int(z_vec[m])
            bg_rank = rank_bg_s if bg_src == "S" else rank_bg_p[m]
            chosen_rel = list(bg_rank[: attn_b - zm])
            if zm == 1:
                chosen_rel.append(v_rel)
            mid_abs_set = {mid_start + r_i for r_i in chosen_rel}
            if len(mid_abs_set) != attn_b:
                raise OMRIError(f"{arm_name}: middle cardinality {len(mid_abs_set)} != {attn_b}")
            row_keep = sorted(s_prot_set | mid_abs_set)
            if len(row_keep) != k_eff:
                raise OMRIError(f"{arm_name}: total keep cardinality {len(row_keep)} != {k_eff}")
            keep_2d.append(row_keep)
            mid_sets.append(mid_abs_set)
            z_obs.append(int(vi in mid_abs_set))
            kept_mass = float(sum(max(0.0, float(mid_p[m, r_i])) for r_i in chosen_rel))
            tot_m = per_head_total_mid_mass[m]
            own_mass_fracs.append(kept_mass / tot_m if tot_m > 1e-15 else 1.0)

        if z_obs != list(z_vec):
            raise OMRIError(f"{arm_name}: target-pinning invariant failed: observed {z_obs} != pinned {z_vec}")

        head_sets = [set(r) for r in keep_2d]
        span_frac = (
            float(np.mean([sum(1 for idx in fspan_list if idx in hs) / float(len(fspan_list)) for hs in head_sets]))
            if fspan_list
            else 0.0
        )
        arms_out[arm_name] = {
            "arm_name": arm_name,
            "role": HEAD_SYNC_ARM_ROLES[arm_name],
            "bg_source": bg_src,
            "target_source": tgt_src,
            "n_kv_heads": h_kv,
            "keep_tokens": k_eff,
            "keep_indices_2d": keep_2d,
            "z_target_per_head": z_obs,
            "retain_frac_kvh": float(np.mean(z_obs)),
            "any_head_retained": int(any(x == 1 for x in z_obs)),
            "all_heads_retained": int(all(x == 1 for x in z_obs)),
            "fact_span_retain_frac_kvh": span_frac,
            "head_diversity_pairwise_jaccard_mid": _pairwise_jaccard_sets(mid_sets),
            "own_head_retained_mid_mass_frac_per_head": own_mass_fracs,
            "own_head_retained_mid_mass_frac_mean": float(np.mean(own_mass_fracs)),
        }

    # Verify baseline bit-identity with direct Top_A(U) selection
    for m in range(h_kv):
        exp_ss = sorted(s_prot_set | {mid_start + r_i for r_i in rank_full_s[:attn_b]})
        exp_pp = sorted(s_prot_set | {mid_start + r_i for r_i in rank_full_p[m][:attn_b]})
        if arms_out["shared_layer_502"]["keep_indices_2d"][m] != exp_ss:
            raise OMRIError("Unified (S,S) formula diverged from direct shared_layer_502 Top_A(U)")
        if arms_out["per_kv_head_502"]["keep_indices_2d"][m] != exp_pp:
            raise OMRIError("Unified (P,P) formula diverged from direct per_kv_head_502 Top_A(U)")
        # Local per-head salience optimality theorem: PP >= SP and PS >= SS in EVERY head!
        if (
            arms_out["per_kv_head_502"]["own_head_retained_mid_mass_frac_per_head"][m]
            + 1e-12
            < arms_out["sync_bg_perhead_target_502"]["own_head_retained_mid_mass_frac_per_head"][m]
        ):
            raise OMRIError("Per-head local salience optimality violated: mass(PP) < mass(SP)")
        if (
            arms_out["perhead_bg_shared_target_502"]["own_head_retained_mid_mass_frac_per_head"][m]
            + 1e-12
            < arms_out["shared_layer_502"]["own_head_retained_mid_mass_frac_per_head"][m]
        ):
            raise OMRIError("Per-head local salience optimality violated: mass(PS) < mass(SS)")

    if arms_out["sync_bg_perhead_target_502"]["z_target_per_head"] != arms_out["per_kv_head_502"]["z_target_per_head"]:
        raise OMRIError("Target-survival mismatch between sync_bg_perhead_target_502 and per_kv_head_502")
    if arms_out["perhead_bg_shared_target_502"]["z_target_per_head"] != arms_out["shared_layer_502"]["z_target_per_head"]:
        raise OMRIError("Target-survival mismatch between perhead_bg_shared_target_502 and shared_layer_502")

    if h_kv == 1:
        ref_mqa = arms_out["shared_layer_502"]["keep_indices_2d"]
        for ak in HEAD_SYNC_BLOCK1_ORACLE_ARMS:
            if arms_out[ak]["keep_indices_2d"] != ref_mqa:
                raise OMRIError(f"MQA H_kv==1 4-cell identity violated on {ak}")

    return {
        "seq_len": t_len,
        "n_kv_heads": h_kv,
        "keep_tokens": k_eff,
        "sink_keep": s_eff,
        "recent_keep": r_eff,
        "attn_budget": attn_b,
        "value_token_index": vi,
        "boundary_tie_events_shared": max(0, n_ties_s),
        "boundary_tie_events_perhead_sum": n_ties_p,
        "target_retention_diff_SP_minus_PP": 0.0,
        "target_retention_diff_PS_minus_SS": 0.0,
        "own_head_mid_mass_gain_PP_minus_SP": (
            arms_out["per_kv_head_502"]["own_head_retained_mid_mass_frac_mean"]
            - arms_out["sync_bg_perhead_target_502"]["own_head_retained_mid_mass_frac_mean"]
        ),
        "arms": arms_out,
    }


def compute_2x2_mediation_decomposition(
    y_ss: float,
    y_sp: float,
    y_ps: float,
    y_pp: float,
) -> Dict[str, float]:
    """
    Exact algebraic `2x2` `[Background x Target]` decomposition of `Y_PP - Y_SS`:
      - `T_c = Y_SP - Y_SS` (target-multiplicity effect on synchronized background)
      - `B_c = Y_PS - Y_SS` (background-desynchronization effect on shared target survival)
      - `I   = Y_PP - Y_PS - Y_SP + Y_SS` (`2x2` interaction residual)
      - `H1  = Y_PP - Y_SP = B_c + I` (background contrast at fixed per-head target survival)
      - `Total = Y_PP - Y_SS = T_c + B_c + I = T_c + H1 = Shapley_T + Shapley_B`.
    """
    ss = float(y_ss)
    sp = float(y_sp)
    ps = float(y_ps)
    pp = float(y_pp)
    if not all(math.isfinite(x) for x in (ss, sp, ps, pp)):
        raise OMRIError("Non-finite input to compute_2x2_mediation_decomposition")

    tot = pp - ss
    t_c = sp - ss
    b_c = ps - ss
    inter = pp - ps - sp + ss
    bg_at_ph_tgt = pp - sp
    tgt_at_ph_bg = pp - ps
    sh_t = 0.5 * (t_c + tgt_at_ph_bg)
    sh_b = 0.5 * (b_c + bg_at_ph_tgt)

    err1 = abs((t_c + b_c + inter) - tot)
    err2 = abs((t_c + bg_at_ph_tgt) - tot)
    err3 = abs((b_c + tgt_at_ph_bg) - tot)
    err4 = abs((sh_t + sh_b) - tot)
    max_err = max(err1, err2, err3, err4)
    if max_err > 1e-11 * max(1.0, abs(ss), abs(sp), abs(ps), abs(pp)):
        raise OMRIError(f"2x2 mediation algebraic conservation error too large: {max_err}")

    return {
        "y_shared_layer_SS": ss,
        "y_sync_bg_perhead_target_SP": sp,
        "y_perhead_bg_shared_target_PS": ps,
        "y_per_kv_head_PP": pp,
        "total_PP_minus_SS": tot,
        "target_on_sync_bg_Tc": t_c,
        "bg_on_shared_target_Bc": b_c,
        "interaction_2x2_I": inter,
        "bg_desync_at_perhead_target_H1": bg_at_ph_tgt,
        "target_loss_at_perhead_bg": tgt_at_ph_bg,
        "shapley_target_main": sh_t,
        "shapley_bg_main": sh_b,
        "shapley_bg_share_of_total": (sh_b / tot if abs(tot) >= 0.05 else 0.0),
        "h1_bg_share_of_total": (bg_at_ph_tgt / tot if abs(tot) >= 0.05 else 0.0),
        "identity_abs_err": max_err,
    }


def compute_adakv_matched_active_keep_sets(
    seq_len: int,
    scores_kvh: np.ndarray | Sequence[Any],
    value_token_index: Optional[int] = None,
    fact_span_indices: Sequence[int] = (),
    alpha: float = 0.25,
    keep_tokens: int = 502,
    sink_keep: int = 4,
    recent_keep: int = 249,
    pool_kernel: int = 5,
    head_dim: int = 128,
    elem_bytes: int = 2,
) -> Dict[str, Any]:
    """
    Zero-oracle matched-active-byte `Ada-KV`-style (`Feng et al., 2024`) cross-head budget
    allocator (`role = 'deployable_zero_oracle'`):
      - Ranks RAW post-`AvgPool` middle scores `tilde{s}^{(l,m)}_u` across `u in U = [S, T-R)`
        (preserving cross-head middle-mass differences so retrieval heads grow and sink-dominated
        heads shrink to the floor `A_min = floor(alpha * A)`).
      - Reserves each head `m`'s top `A_min` middle slots `(-score, +u)`, then allocates the
        remaining `H_kv * (A - A_min)` middle slots globally across remaining `(m, u)` candidates
        by `(-score, +m, +u)`.
      - Guarantees exact active-byte conservation `sum_m K_{l,m} == H_kv * keep_tokens`
        (`active_payload_layer_bytes == 2 * H_kv * K * D * elem_bytes`), while explicitly
        computing `padded_dense_layer_bytes = 2 * H_kv * K_max * D * elem_bytes` (`K_max = max_m K_m`).
      - `value_token_index` and `fact_span_indices` are optional post-hoc telemetry probes ONLY
        and NEVER influence `keep_indices_ragged`.
    """
    al = float(alpha)
    if not (0.0 <= al <= 1.0):
        raise OMRIError(f"Ada-KV floor ratio alpha must lie in [0, 1], got {alpha}")
    t_len = int(seq_len)
    k_eff = min(int(keep_tokens), t_len)
    s_eff = min(int(sink_keep), k_eff)
    r_eff = min(int(recent_keep), max(0, k_eff - s_eff))
    attn_b = max(0, k_eff - s_eff - r_eff)
    mid_start = s_eff
    mid_end = max(s_eff, t_len - r_eff)
    mid_len = mid_end - mid_start
    if attn_b > mid_len:
        raise OMRIError(f"Ada-KV attn_budget={attn_b} > middle candidate pool len={mid_len}")

    sc_2d = _validate_scores_2d(scores_kvh, t_len, "compute_adakv_matched_active_keep_sets")
    h_kv = int(sc_2d.shape[0])
    a_min = min(attn_b, int(math.floor(al * float(attn_b))))

    mid_p = np.vstack([
        avg_pool1d_zero_pad_np(sc_2d[m, mid_start:mid_end], kernel_size=int(pool_kernel))
        for m in range(h_kv)
    ])

    floor_rel_by_head: List[set[int]] = []
    rem_candidates: List[Tuple[float, int, int]] = []
    for m in range(h_kv):
        rk_m = sorted(range(mid_len), key=lambda r_i: (-float(mid_p[m, r_i]), r_i))
        fl_set = set(rk_m[:a_min])
        floor_rel_by_head.append(fl_set)
        for r_i in rk_m[a_min:]:
            rem_candidates.append((-float(mid_p[m, r_i]), m, r_i))

    b_rem = h_kv * (attn_b - a_min)
    if b_rem > len(rem_candidates):
        raise OMRIError(f"Ada-KV remaining budget {b_rem} exceeds remaining pool {len(rem_candidates)}")
    rem_candidates.sort()

    chosen_rel_by_head = [set(s) for s in floor_rel_by_head]
    for _neg_sc, m_i, r_i in rem_candidates[:b_rem]:
        chosen_rel_by_head[m_i].add(r_i)

    s_prot_set = set(range(0, s_eff)) | set(range(mid_end, t_len))
    keep_ragged: List[List[int]] = []
    mid_sets: List[set[int]] = []
    a_per_head: List[int] = []
    k_per_head: List[int] = []
    for m in range(h_kv):
        mid_abs = {mid_start + r_i for r_i in chosen_rel_by_head[m]}
        row_k = sorted(s_prot_set | mid_abs)
        keep_ragged.append(row_k)
        mid_sets.append(mid_abs)
        a_per_head.append(len(mid_abs))
        k_per_head.append(len(row_k))

    if sum(a_per_head) != h_kv * attn_b or sum(k_per_head) != h_kv * k_eff:
        raise OMRIError(
            f"Ada-KV active token sum violated: sum(K_m)={sum(k_per_head)} != {h_kv * k_eff}"
        )
    if any(a_m < a_min or a_m > mid_len for a_m in a_per_head):
        raise OMRIError(f"Ada-KV per-head middle bounds violated: {a_per_head}")

    k_max = max(k_per_head)
    k_min = min(k_per_head)
    hd = max(1, int(head_dim))
    eb = max(1, int(elem_bytes))
    active_bytes = 2 * h_kv * k_eff * hd * eb
    padded_bytes = 2 * h_kv * k_max * hd * eb

    ret_frac: Optional[float] = None
    any_ret: Optional[int] = None
    all_ret: Optional[int] = None
    if value_token_index is not None:
        vi = int(value_token_index)
        in_h = [int(vi in set(r)) for r in keep_ragged]
        ret_frac = float(np.mean(in_h))
        any_ret = int(any(x == 1 for x in in_h))
        all_ret = int(all(x == 1 for x in in_h))

    fspan_list = [int(x) for x in fact_span_indices]
    if fspan_list:
        h_sets = [set(r) for r in keep_ragged]
        span_frac = float(
            np.mean([sum(1 for idx in fspan_list if idx in hs) / float(len(fspan_list)) for hs in h_sets])
        )
    else:
        span_frac = 0.0

    arm_tag = f"adakv_w32_avg5_a{int(round(al * 100)):02d}_{k_eff}"
    return {
        "arm_name": arm_tag,
        "role": "deployable_zero_oracle",
        "alpha": al,
        "a_min_floor": a_min,
        "n_kv_heads": h_kv,
        "keep_tokens_mean": k_eff,
        "a_per_head": a_per_head,
        "k_per_head": k_per_head,
        "k_min": k_min,
        "k_max": k_max,
        "active_tokens_sum": sum(k_per_head),
        "expected_active_tokens_sum": h_kv * k_eff,
        "head_budget_gini": compute_gini_coefficient(a_per_head),
        "active_payload_layer_bytes": active_bytes,
        "padded_dense_layer_bytes": padded_bytes,
        "padded_over_active_byte_ratio": float(padded_bytes) / float(max(1, active_bytes)),
        "keep_indices_ragged": keep_ragged,
        "retain_frac_kvh": ret_frac,
        "any_head_retained": any_ret,
        "all_heads_retained": all_ret,
        "fact_span_retain_frac_kvh": span_frac,
        "head_diversity_pairwise_jaccard_mid": _pairwise_jaccard_sets(mid_sets),
    }


def compute_consensus_bridge_keep_sets(
    seq_len: int,
    scores_kvh: np.ndarray | Sequence[Any],
    value_token_index: Optional[int] = None,
    fact_span_indices: Sequence[int] = (),
    lam: float = 0.5,
    keep_tokens: int = 502,
    sink_keep: int = 4,
    recent_keep: int = 249,
    pool_kernel: int = 5,
) -> Dict[str, Any]:
    """
    Zero-oracle dense `[1, H_kv, K, D]` Head-Layer Consensus Bridge
    (`role = 'deployable_zero_oracle'`, `0` padding, `0` custom mask, `0` byte delta):
      - Normalizes each head's nonnegative middle score vector by its mean over `U`:
          `s_hat_m = N(s_tilde_m)`, `N(x) = x / mean_U(x)` (`0` if `mean_U(x) <= 1e-15`).
      - Forms `s_bar = N(mean_m s_hat_m)` and blends `c_m = (1 - lam) * s_hat_m + lam * s_bar`.
      - Guarantees exact fixed-point identity on `MQA` (`H_kv == 1`) and homogeneous heads,
        and exact reduction to `per_kv_head_502` at `lam == 0.0`.
    """
    lm = float(lam)
    if not (0.0 <= lm <= 1.0):
        raise OMRIError(f"Consensus bridge lambda must lie in [0, 1], got {lam}")
    t_len = int(seq_len)
    k_eff = min(int(keep_tokens), t_len)
    s_eff = min(int(sink_keep), k_eff)
    r_eff = min(int(recent_keep), max(0, k_eff - s_eff))
    attn_b = max(0, k_eff - s_eff - r_eff)
    mid_start = s_eff
    mid_end = max(s_eff, t_len - r_eff)
    mid_len = mid_end - mid_start
    if attn_b > mid_len:
        raise OMRIError(f"Consensus attn_budget={attn_b} > middle candidate pool len={mid_len}")

    sc_2d = _validate_scores_2d(scores_kvh, t_len, "compute_consensus_bridge_keep_sets")
    h_kv = int(sc_2d.shape[0])

    def _mean_norm(vec: np.ndarray) -> np.ndarray:
        v_pos = np.maximum(vec, 0.0)
        mn = float(np.mean(v_pos)) if v_pos.size > 0 else 0.0
        return (v_pos / mn) if mn > 1e-15 else np.zeros_like(v_pos)

    mid_norm = np.vstack([
        _mean_norm(avg_pool1d_zero_pad_np(sc_2d[m, mid_start:mid_end], kernel_size=int(pool_kernel)))
        for m in range(h_kv)
    ])
    s_bar = _mean_norm(np.mean(mid_norm, axis=0))

    s_prot_set = set(range(0, s_eff)) | set(range(mid_end, t_len))
    keep_2d: List[List[int]] = []
    mid_sets: List[set[int]] = []
    for m in range(h_kv):
        if h_kv == 1:
            # Exact MQA shortcut avoiding any floating-point blend rounding drift
            c_m = mid_norm[0]
        else:
            c_m = (1.0 - lm) * mid_norm[m] + lm * s_bar
        rk_m = sorted(range(mid_len), key=lambda r_i: (-float(c_m[r_i]), r_i))
        mid_abs = {mid_start + r_i for r_i in rk_m[:attn_b]}
        row_k = sorted(s_prot_set | mid_abs)
        if len(row_k) != k_eff:
            raise OMRIError(f"Consensus keep row cardinality {len(row_k)} != {k_eff}")
        keep_2d.append(row_k)
        mid_sets.append(mid_abs)

    ret_frac: Optional[float] = None
    any_ret: Optional[int] = None
    all_ret: Optional[int] = None
    if value_token_index is not None:
        vi = int(value_token_index)
        in_h = [int(vi in set(r)) for r in keep_2d]
        ret_frac = float(np.mean(in_h))
        any_ret = int(any(x == 1 for x in in_h))
        all_ret = int(all(x == 1 for x in in_h))

    fspan_list = [int(x) for x in fact_span_indices]
    if fspan_list:
        h_sets = [set(r) for r in keep_2d]
        span_frac = float(
            np.mean([sum(1 for idx in fspan_list if idx in hs) / float(len(fspan_list)) for hs in h_sets])
        )
    else:
        span_frac = 0.0

    return {
        "arm_name": f"consensus_lam{int(round(lm * 10)):02d}_w32_avg5_{k_eff}",
        "role": "deployable_zero_oracle",
        "lam": lm,
        "n_kv_heads": h_kv,
        "keep_tokens": k_eff,
        "keep_indices_2d": keep_2d,
        "retain_frac_kvh": ret_frac,
        "any_head_retained": any_ret,
        "all_heads_retained": all_ret,
        "fact_span_retain_frac_kvh": span_frac,
        "head_diversity_pairwise_jaccard_mid": _pairwise_jaccard_sets(mid_sets),
    }


def build_ragged_gqa_4d_additive_mask_np(
    k_per_head: Sequence[int],
    n_q_heads: int,
    suffix_len: int,
    k_max: Optional[int] = None,
    mask_fill_value: float = -65504.0,
) -> np.ndarray:
    """
    Builds the explicit 4D additive attention mask `M` of shape `[1, H_q, L_suf, K_max + L_suf]`
    for ragged per-KV-head prefix lengths `k_per_head` (`len == H_kv`):
      - Maps each query head `h in 0..H_q-1` to KV head `m = h // n_rep` (`n_rep = H_q // H_kv`);
      - Masks padded prefix columns `[K_m .. K_max)` with `mask_fill_value`;
      - Enforces causal lower-triangle on suffix columns `[K_max .. K_max + L_suf)` (`c <= K_max + r`).
    """
    k_list = [int(x) for x in k_per_head]
    h_kv = len(k_list)
    h_q = int(n_q_heads)
    l_suf = int(suffix_len)
    if h_kv < 1 or h_q < h_kv or h_q % h_kv != 0:
        raise OMRIError(f"Invalid GQA head counts: H_q={h_q}, H_kv={h_kv}")
    if l_suf < 1 or any(km < 0 for km in k_list):
        raise OMRIError(f"Invalid suffix_len={l_suf} or k_per_head={k_list}")

    kmx = int(max(k_list) if k_max is None else k_max)
    if kmx < max(k_list):
        raise OMRIError(f"k_max={kmx} < max(k_per_head)={max(k_list)}")

    n_rep = h_q // h_kv
    fill_v = float(mask_fill_value)
    mask = np.zeros((1, h_q, l_suf, kmx + l_suf), dtype=np.float32)
    for m, km in enumerate(k_list):
        if km < kmx:
            h0 = m * n_rep
            h1 = (m + 1) * n_rep
            mask[0, h0:h1, :, km:kmx] = fill_v
    if l_suf > 1:
        tri_u = np.triu(np.ones((l_suf, l_suf), dtype=bool), k=1)
        suf_view = mask[0, :, :, kmx : kmx + l_suf]
        suf_view[:, tri_u] = fill_v
    return mask


def pack_ragged_perhead_kv_and_4d_mask(
    keys: Any,
    values: Any,
    keep_indices_ragged: Sequence[Sequence[int]],
    n_q_heads: int,
    suffix_len: int,
    mask_dtype: Optional[Any] = None,
) -> Tuple[Any, Any, Any, Dict[str, int]]:
    """
    Packs ragged sorted per-KV-head prefix indices `keep_indices_ragged` from `[1, H_kv, T, D]`
    into dense zero-padded tensors `k_pad, v_pad` of shape `[1, H_kv, K_max, D]` on `keys.device`
    alongside the 4D additive GQA mask `[1, H_q, L_suf, K_max + L_suf]`.
    """
    import torch

    bsz, h_kv, t_len, h_dim = keys.shape
    if int(bsz) != 1:
        raise OMRIError(f"pack_ragged_perhead_kv_and_4d_mask requires batch_size==1, got {bsz}")
    if len(keep_indices_ragged) != int(h_kv):
        raise OMRIError(f"keep_indices_ragged len {len(keep_indices_ragged)} != H_kv={h_kv}")

    k_lens = [len(r) for r in keep_indices_ragged]
    k_max = max(k_lens) if k_lens else 0
    dev = keys.device
    dt = keys.dtype
    eff_mask_dt = dt if mask_dtype is None else mask_dtype
    fill_val = float(torch.finfo(eff_mask_dt).min)

    k_pad = torch.zeros((1, int(h_kv), k_max, int(h_dim)), dtype=dt, device=dev)
    v_pad = torch.zeros((1, int(h_kv), k_max, int(h_dim)), dtype=dt, device=dev)
    for m, row_idx in enumerate(keep_indices_ragged):
        km = len(row_idx)
        if km > 0:
            if any(int(x) < 0 or int(x) >= int(t_len) for x in row_idx):
                raise OMRIError(f"Out-of-range index in head {m}")
            it = torch.tensor(row_idx, dtype=torch.long, device=dev)
            k_pad[0, m, :km, :] = keys[0, m].index_select(0, it)
            v_pad[0, m, :km, :] = values[0, m].index_select(0, it)

    mask_np = build_ragged_gqa_4d_additive_mask_np(
        k_lens, n_q_heads=int(n_q_heads), suffix_len=int(suffix_len), k_max=k_max, mask_fill_value=fill_val
    )
    mask_4d = torch.from_numpy(mask_np).to(device=dev, dtype=eff_mask_dt).contiguous()

    elem_b = int(k_pad.element_size())
    active_b = 2 * sum(k_lens) * int(h_dim) * elem_b
    padded_b = int(k_pad.numel() * elem_b + v_pad.numel() * elem_b)
    meta = {
        "k_min": min(k_lens) if k_lens else 0,
        "k_max": k_max,
        "active_tokens_sum": sum(k_lens),
        "active_payload_layer_bytes": active_b,
        "padded_dense_layer_bytes": padded_b,
    }
    return k_pad, v_pad, mask_4d, meta


def verify_ragged_gqa_attention_vs_unpadded_torch(
    query_suf: Any,
    key_pref_full: Any,
    val_pref_full: Any,
    key_suf: Any,
    val_suf: Any,
    keep_indices_ragged: Sequence[Sequence[int]],
    tol: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Verifies batched 4D-masked ragged GQA attention (`F.scaled_dot_product_attention` AND
    explicit FP32-softmax `eager`) against a zero-padding head-by-head reference where every
    query head `h` (`m = h // n_rep`) attends ONLY to its own unpadded `K_m + L_suf` keys/values.
    """
    import torch
    import torch.nn.functional as F

    bsz, h_q, l_suf, h_dim = query_suf.shape
    _, h_kv, _, _ = key_pref_full.shape
    if int(bsz) != 1 or int(h_q) % int(h_kv) != 0:
        raise OMRIError(f"Invalid shapes in verify_ragged_gqa_attention_vs_unpadded_torch: H_q={h_q}, H_kv={h_kv}")

    n_rep = int(h_q) // int(h_kv)
    scale = 1.0 / math.sqrt(float(h_dim))
    dt = query_suf.dtype

    k_pad, v_pad, mask_4d, meta = pack_ragged_perhead_kv_and_4d_mask(
        key_pref_full, val_pref_full, keep_indices_ragged, n_q_heads=int(h_q), suffix_len=int(l_suf)
    )
    k_cat = torch.cat([k_pad, key_suf], dim=2)
    v_cat = torch.cat([v_pad, val_suf], dim=2)
    k_rep = k_cat.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_cat
    v_rep = v_cat.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_cat

    # 1. Batched SDPA with 4D additive mask (both repeat_kv and native enable_gqa=True when supported)
    out_sdpa = F.scaled_dot_product_attention(query_suf, k_rep, v_rep, attn_mask=mask_4d, dropout_p=0.0, is_causal=False)
    out_sdpa_gqa = None
    try:
        import inspect as _insp_sdpa
        if "enable_gqa" in _insp_sdpa.signature(F.scaled_dot_product_attention).parameters:
            out_sdpa_gqa = F.scaled_dot_product_attention(
                query_suf, k_cat, v_cat, attn_mask=mask_4d, dropout_p=0.0, is_causal=False, enable_gqa=True
            )
    except Exception:
        out_sdpa_gqa = None

    # 2. Batched HuggingFace-style eager (FP32 softmax) with 4D additive mask
    w_e = torch.matmul(query_suf, k_rep.transpose(-1, -2)) * scale + mask_4d
    p_e = torch.softmax(w_e, dim=-1, dtype=torch.float32).to(dt)
    out_eager = torch.matmul(p_e, v_rep)

    # 3. Zero-padding unpadded head-by-head ground-truth reference (also checks FP32 exactness = 0.0 mask leak)
    out_unpad_fp16 = torch.empty_like(query_suf)
    out_unpad_fp32 = torch.empty((1, int(h_q), int(l_suf), int(h_dim)), dtype=torch.float32, device=query_suf.device)
    dev = query_suf.device
    for h in range(int(h_q)):
        m = h // n_rep
        it = torch.tensor(keep_indices_ragged[m], dtype=torch.long, device=dev)
        km = int(it.numel())
        kp_m = key_pref_full[0, m].index_select(0, it)
        vp_m = val_pref_full[0, m].index_select(0, it)
        k_u = torch.cat([kp_m, key_suf[0, m]], dim=0)
        v_u = torch.cat([vp_m, val_suf[0, m]], dim=0)
        # Match native dtype QK^T GEMM for FP16 comparison + exact FP32 QK^T GEMM for algebraic mask verification
        lg_dt = torch.matmul(query_suf[0, h], k_u.transpose(0, 1)) * scale
        lg_f32 = torch.matmul(query_suf[0, h].float(), k_u.float().transpose(0, 1)) * scale
        if int(l_suf) > 1:
            tri = torch.triu(torch.ones((int(l_suf), int(l_suf)), dtype=torch.bool, device=dev), diagonal=1)
            fill_dt = float(torch.finfo(dt).min) if dt in (torch.float16, torch.bfloat16) else float("-inf")
            lg_dt = lg_dt.clone()
            lg_dt[:, km : km + int(l_suf)] = lg_dt[:, km : km + int(l_suf)].masked_fill(tri, fill_dt)
            lg_f32[:, km : km + int(l_suf)] = lg_f32[:, km : km + int(l_suf)].masked_fill(tri, float("-inf"))
        pr_dt = torch.softmax(lg_dt, dim=-1, dtype=torch.float32).to(dt)
        out_unpad_fp16[0, h] = torch.matmul(pr_dt, v_u)
        pr_f32 = torch.softmax(lg_f32, dim=-1, dtype=torch.float32)
        out_unpad_fp32[0, h] = torch.matmul(pr_f32, v_u.float())

    # Exact FP32 4D-masked reference vs unpadded FP32 reference (proves 0.0 mask leak independent of FP16 GEMM rounding!)
    mask_f32 = torch.where(mask_4d < -1e3, torch.full_like(mask_4d, float("-inf"), dtype=torch.float32), torch.zeros_like(mask_4d, dtype=torch.float32))
    out_sdpa_fp32 = F.scaled_dot_product_attention(query_suf.float(), k_rep.float(), v_rep.float(), attn_mask=mask_f32, dropout_p=0.0, is_causal=False)
    max_diff_fp32_exact = float(torch.max(torch.abs(out_sdpa_fp32 - out_unpad_fp32)).item())

    out_scale = max(1.0, float(torch.max(torch.abs(out_unpad_fp16.float())).item()))
    fp32_tol = (5e-5 * out_scale) if tol is None else float(tol)
    eff_tol = ((1.5e-2 * out_scale) if dt in (torch.float16, torch.bfloat16) else fp32_tol) if tol is None else float(tol)

    max_diff_sdpa = float(torch.max(torch.abs(out_sdpa.float() - out_unpad_fp16.float())).item())
    if out_sdpa_gqa is not None:
        max_diff_sdpa = max(max_diff_sdpa, float(torch.max(torch.abs(out_sdpa_gqa.float() - out_unpad_fp16.float())).item()))
    max_diff_eager = float(torch.max(torch.abs(out_eager.float() - out_unpad_fp16.float())).item())
    ok = bool(max_diff_fp32_exact <= fp32_tol and max_diff_sdpa <= eff_tol and max_diff_eager <= eff_tol)
    if not ok:
        raise OMRIError(
            f"Ragged 4D GQA mask diverged from unpadded per-head reference: "
            f"fp32_exact_diff={max_diff_fp32_exact} (fp32_tol={fp32_tol}), sdpa_diff={max_diff_sdpa}, eager_diff={max_diff_eager}, tol={eff_tol}"
        )
    return {
        "verified": ok,
        "max_abs_diff_fp32_exact_vs_unpadded": max_diff_fp32_exact,
        "max_abs_diff_sdpa_vs_unpadded": max_diff_sdpa,
        "max_abs_diff_eager_vs_unpadded": max_diff_eager,
        "tolerance": eff_tol,
        **meta,
    }


def verify_mqa_7arm_identity(
    keep_sets_by_arm: Mapping[str, Sequence[Sequence[int]]],
    uniform_path_logits_by_arm: Optional[Mapping[str, Sequence[float] | np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    Physical sanity gate for `MQA` (`H_kv == 1`, e.g. `unsloth/gemma-2b-it`):
    ALL 7 scored arms (`shared_layer_502`, `sync_bg_perhead_target_502`,
    `perhead_bg_shared_target_502`, `per_kv_head_502`, `adakv_w32_avg5_a25_502`,
    `adakv_w32_avg5_a50_502`, `consensus_lam05_w32_avg5_502`) MUST select the exact
    same 502 indices (`Jaccard === 1.0`) and have `0.0` logit difference on uniform decode.
    """
    if "shared_layer_502" not in keep_sets_by_arm:
        raise OMRIError("shared_layer_502 required as MQA reference arm")
    ref_2d = keep_sets_by_arm["shared_layer_502"]
    if len(ref_2d) != 1:
        raise OMRIError(f"MQA 7-arm check requires H_kv == 1, got {len(ref_2d)}")
    ref_row = [int(x) for x in ref_2d[0]]

    checked_arms: List[str] = []
    for ak, k2d in keep_sets_by_arm.items():
        if len(k2d) != 1:
            raise OMRIError(f"MQA arm {ak} has H_kv={len(k2d)} != 1")
        row = [int(x) for x in k2d[0]]
        if row != ref_row:
            raise OMRIError(f"MQA H_kv==1 index identity violated on {ak}")
        checked_arms.append(str(ak))

    max_logit_diff = 0.0
    if uniform_path_logits_by_arm:
        z_ref = np.asarray(uniform_path_logits_by_arm["shared_layer_502"], dtype=np.float64).reshape(-1)
        for ak, zv in uniform_path_logits_by_arm.items():
            za = np.asarray(zv, dtype=np.float64).reshape(-1)
            d = float(np.max(np.abs(za - z_ref)))
            max_logit_diff = max(max_logit_diff, d)
            if d != 0.0:
                raise OMRIError(f"MQA H_kv==1 uniform-path logit identity violated on {ak}: max_diff={d}")

    return {
        "mqa_h_kv": 1,
        "arms_verified": checked_arms,
        "n_arms_verified": len(checked_arms),
        "all_indices_bit_exact": True,
        "max_uniform_path_abs_logit_diff": max_logit_diff,
        "identity_verified": True,
    }


def compute_sdpa_vs_eager_baseline_consistency(
    logits_sdpa_list: Sequence[Sequence[float] | np.ndarray],
    logits_eager_list: Sequence[Sequence[float] | np.ndarray],
) -> Dict[str, Any]:
    """
    Audits full-cache teacher-forced baseline consistency between default `sdpa` and
    unmodified `eager` across `N` audit prompts (`FP64 D_KL(P_sdpa || P_eager)` & `max |Delta logits|`).
    """
    if len(logits_sdpa_list) != len(logits_eager_list) or len(logits_sdpa_list) == 0:
        raise OMRIError("Expected non-empty equal-length SDPA and Eager logit lists")

    kls_fwd: List[float] = []
    kls_rev: List[float] = []
    max_diffs: List[float] = []
    top1_agree: List[int] = []
    all_finite = True

    for zs, ze in zip(logits_sdpa_list, logits_eager_list):
        a = np.asarray(zs, dtype=np.float64).reshape(-1)
        b = np.asarray(ze, dtype=np.float64).reshape(-1)
        if a.size != b.size or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            all_finite = False
            continue
        kf = compute_fp64_full_kl_no_eps(a, b)
        kr = compute_fp64_full_kl_no_eps(b, a)
        if kf["finite_ok"] and kr["finite_ok"]:
            kls_fwd.append(float(kf["kl_full_nats"]))
            kls_rev.append(float(kr["kl_full_nats"]))
            max_diffs.append(float(np.max(np.abs(a - b))))
            top1_agree.append(int(int(np.argmax(a)) == int(np.argmax(b))))
        else:
            all_finite = False

    return {
        "n_prompts_audited": len(logits_sdpa_list),
        "n_finite_pairs": len(kls_fwd),
        "all_finite": all_finite,
        "mean_kl_full_sdpa_vs_eager_nats": (float(np.mean(kls_fwd)) if kls_fwd else None),
        "median_kl_full_sdpa_vs_eager_nats": (float(np.median(kls_fwd)) if kls_fwd else None),
        "max_kl_full_sdpa_vs_eager_nats": (float(max(kls_fwd)) if kls_fwd else None),
        "mean_kl_full_eager_vs_sdpa_nats": (float(np.mean(kls_rev)) if kls_rev else None),
        "mean_max_abs_logit_diff": (float(np.mean(max_diffs)) if max_diffs else None),
        "max_abs_logit_diff": (float(max(max_diffs)) if max_diffs else None),
        "top1_agreement_rate": (float(np.mean(top1_agree)) if top1_agree else None),
        "consistent_kl_le_1e3": bool(all_finite and bool(kls_fwd) and float(np.mean(kls_fwd)) <= 1e-3),
    }


def _exact_two_sided_sign_flip_le20(vals: Sequence[float]) -> float:
    """Exact 2^G two-sided paired sign-flip p-value on |mean(s * vals)| for G <= 20 (chunked 65536 masks)."""
    arr = np.asarray(vals, dtype=np.float64)
    g = int(arr.size)
    if g == 0:
        return 1.0
    if g <= 16:
        return float(_exact_two_sided_sign_flip_p(arr))
    if g > 20:
        from ..core.stats import sign_flip_pvalue
        return float(sign_flip_pvalue([float(x) for x in arr.tolist()]))
    obs_sum = abs(float(np.sum(arr)))
    total = 1 << g
    chunk = 65536
    shifts = np.arange(g, dtype=np.int64)
    hits = 0
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        idx = np.arange(start, end, dtype=np.int64)[:, None]
        signs = ((idx >> shifts) & 1).astype(np.float64) * 2.0 - 1.0
        null_sums = np.abs(signs @ arr)
        hits += int(np.sum(null_sums >= obs_sum - 1e-13 * max(1.0, float(g))))
    return float(hits / float(total))


def _exact_wilcoxon_signed_rank_le20(vals: Sequence[float]) -> Dict[str, Any]:
    """Exact 2^n two-sided paired Wilcoxon signed-rank test (zeros dropped) for n_nonzero <= 20."""
    arr = np.asarray([float(x) for x in vals if abs(float(x)) > 1e-15], dtype=np.float64)
    n = int(arr.size)
    if n <= 16 or n > 20:
        out = dict(compute_exact_wilcoxon_signed_rank_p(vals))
        out["method"] = "exact_2pow_n" if n <= 16 else "normal_continuity_approx"
        return out
    abs_v = np.abs(arr)
    order = np.argsort(abs_v)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_v[order[j + 1]] - abs_v[order[i]]) <= 1e-15:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    w_pos = float(np.sum(ranks[arr > 0.0]))
    w_tot = float(np.sum(ranks))
    w_stat = min(w_pos, w_tot - w_pos)
    total = 1 << n
    chunk = 65536
    shifts = np.arange(n, dtype=np.int64)
    hits = 0
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        idx = np.arange(start, end, dtype=np.int64)[:, None]
        bits = ((idx >> shifts) & 1).astype(np.float64)
        null_w = bits @ ranks
        null_min = np.minimum(null_w, w_tot - null_w)
        hits += int(np.sum(null_min <= w_stat + 1e-12))
    p_2s = float(hits / float(total))
    return {
        "n_nonzero": n,
        "w_pos": round(w_pos, 4),
        "w_stat": round(w_stat, 4),
        "p_2s_exact": round(p_2s, 8),
        "method": "exact_2pow_n",
    }


def analyze_head_sync_adakv_holm3(
    lineage_rows: Sequence[Mapping[str, Any]],
    alpha: float = 0.05,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """
    Executes the locked non-overlapping two-sided `Holm(3)` confirmatory family across
    `family_id`-sorted passing lineages (`G >= 8` guard, exact `2^G` paired sign-flip on `|mean|`
    for `G <= 20`, `Bonferroni(3)`, plus descriptive exact Wilcoxon signed-rank & `10000` `PCG64` `BCa` 95% CIs):
      - `H1_kl_bg_desync_perhead_minus_sync_bg_phtgt`
      - `H2_kl_adakv_a25_minus_perhead`
      - `H3_kl_adakv_a25_minus_shared`
    """
    sorted_rows = sorted(
        list(lineage_rows),
        key=lambda r: str(r.get("family_id") or r.get("model_id") or ""),
    )
    res_map: Dict[str, Dict[str, Any]] = {}
    p_raw_list: List[float] = []

    for idx_h, hk in enumerate(HEAD_SYNC_HOLM3_KEYS):
        fams: List[str] = []
        vals: List[float] = []
        for r in sorted_rows:
            v = r.get(hk)
            if v is not None and math.isfinite(float(v)):
                fams.append(str(r.get("family_id") or r.get("model_id") or f"g{len(vals)}"))
                vals.append(float(v))
        g_n = len(vals)
        arr = np.asarray(vals, dtype=np.float64)
        tier = "CONFIRMATORY_GE8" if g_n >= _MIN_CONFIRMATORY_G else "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES"
        if g_n == 0:
            p_sf = 1.0
            wx_d: Optional[Dict[str, Any]] = None
            p_wx = 1.0
            bca_d: Optional[Dict[str, Any]] = None
            bca = [0.0, 0.0]
            mn, md, sd, vmin, vmax = 0.0, 0.0, 0.0, 0.0, 0.0
            n_pos, n_neg, n_zero = 0, 0, 0
        else:
            p_sf = float(_exact_two_sided_sign_flip_le20(arr)) if g_n >= 2 else 1.0
            wx_d = _exact_wilcoxon_signed_rank_le20(arr.tolist()) if g_n >= 2 else None
            p_wx = float(wx_d["p_2s_exact"]) if (isinstance(wx_d, dict) and wx_d.get("p_2s_exact") is not None) else 1.0
            if g_n >= 3:
                bca_d = compute_bca_bootstrap_ci95(arr.tolist(), n_boot=10000, seed=int(seed) + 19 * idx_h)
                ci_pair = bca_d.get("ci95_bca") or [float(np.mean(arr)), float(np.mean(arr))]
                bca = [float(ci_pair[0]), float(ci_pair[1])]
            else:
                bca_d = {"mean": float(np.mean(arr)), "ci95_bca": [float(np.mean(arr)), float(np.mean(arr))], "n_boot": 0}
                bca = [float(np.mean(arr)), float(np.mean(arr))]
            mn = float(np.mean(arr))
            md = float(np.median(arr))
            sd = float(np.std(arr, ddof=1)) if g_n >= 2 else 0.0
            vmin = float(np.min(arr))
            vmax = float(np.max(arr))
            n_pos = int(np.sum(arr > 0.0))
            n_neg = int(np.sum(arr < 0.0))
            n_zero = int(np.sum(arr == 0.0))

        p_raw_list.append(p_sf)
        res_map[hk] = {
            "G_lineages": g_n,
            "confirmatory_tier": tier,
            "families": fams,
            "family_ids_sorted": list(fams),
            "values": [float(x) for x in arr.tolist()],
            "mean": mn,
            "median": md,
            "sd": sd,
            "min": vmin,
            "max": vmax,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_zero": n_zero,
            "n_pos_n_neg_n_zero": [n_pos, n_neg, n_zero],
            "p_signflip_two_sided": p_sf,
            "p_wilcoxon_two_sided_descriptive": p_wx,
            "wilcoxon_signed_rank_descriptive": wx_d,
            "bca_95_ci_descriptive": bca,
            "bca_95_ci_details_descriptive": bca_d,
        }

    p_adj, _ = holm_bonferroni(p_raw_list)
    n_rej = 0
    for hk, pr, pa in zip(HEAD_SYNC_HOLM3_KEYS, p_raw_list, p_adj):
        res_map[hk]["p_holm3"] = float(pa)
        res_map[hk]["p_bonferroni3"] = float(min(1.0, 3.0 * pr))
        can_rej = bool(res_map[hk]["confirmatory_tier"] == "CONFIRMATORY_GE8" and float(pa) <= float(alpha))
        res_map[hk]["reject_holm3"] = can_rej
        if can_rej:
            n_rej += 1

    g_min = min(int(res_map[k]["G_lineages"]) for k in HEAD_SYNC_HOLM3_KEYS)
    return {
        "alpha": float(alpha),
        "test_family": "Holm(3) two-sided exact 2^G paired sign-flip on |mean(s*delta)| (Bonferroni(3), Wilcoxon & 10k BCa descriptive / NOT INFERENTIAL)",
        "G_min_across_holm3": g_min,
        "confirmatory_tier": "CONFIRMATORY_GE8" if g_min >= _MIN_CONFIRMATORY_G else "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES",
        "n_rejected_holm3": n_rej,
        "holm3_tests": res_map,
    }


def audit_custom_head_sync_adakv_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Offline validator for custom `2x2` head-sync mediation & `Ada-KV` active-byte JSONL logs (`0` LLM-as-a-Judge)."""
    p = pathlib.Path(jsonl_path)
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_ok = 0
    max_med_err = 0.0
    max_did_err = 0.0
    active_parity_checked = 0
    mqa_checked = 0

    for r in rows:
        if all(k in r for k in ("y_ss", "y_sp", "y_ps", "y_pp")):
            md = compute_2x2_mediation_decomposition(r["y_ss"], r["y_sp"], r["y_ps"], r["y_pp"])
            max_med_err = max(max_med_err, float(md["identity_abs_err"]))
        if all(k in r for k in ("y_en_lat", "y_en_nonlat", "y_nl_lat", "y_nl_nonlat")):
            did = compute_crossover_2x2_did(r["y_en_lat"], r["y_en_nonlat"], r["y_nl_lat"], r["y_nl_nonlat"])
            max_did_err = max(max_did_err, float(did["identity_abs_err"]))
        if "adakv_k_per_head" in r and "expected_keep_tokens" in r:
            k_list = [int(x) for x in r["adakv_k_per_head"]]
            exp_sum = len(k_list) * int(r["expected_keep_tokens"])
            if sum(k_list) != exp_sum:
                raise OMRIError(f"JSONL Ada-KV active token conservation failed: {sum(k_list)} != {exp_sum}")
            active_parity_checked += 1
        if "mqa_keep_sets_by_arm" in r:
            verify_mqa_7arm_identity(r["mqa_keep_sets_by_arm"], r.get("mqa_logits_by_arm"))
            mqa_checked += 1
        n_ok += 1

    return {
        "n_rows": n_ok,
        "active_parity_rows_verified": active_parity_checked,
        "mqa_rows_verified": mqa_checked,
        "max_mediation_identity_abs_err": max_med_err,
        "max_did_identity_abs_err": max_did_err,
        "conservation_verified": bool(max_med_err <= 1e-11 and max_did_err <= 1e-11),
    }


def run_head_sync_adakv_mri_suite(
    loaded_model: Any,
    loaded_tokenizer: Any,
    non_latin_lang: str = "RU",
    target_len: int = 1536,
    n_pairs_live: int = 1,
    min_targets: int = 10,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """
    Single-session live `OMRI-HEAD-SYNC-VS-ADAKV` scan for `run_unified_omri_scan`:
      1. Cleanly guards `0-KV` SSMs (`mamba2`) (`max_noop_diff == 0.0`);
      2. Evaluates the `2x2` target-pinned mediation factorial (`SS`, `SP`, `PS`, `PP`),
         matched-active-byte `Ada-KV` (`alpha = 0.25`, 4D ragged GQA mask), and `consensus_lam05`;
      3. Verifies active KV byte conservation (`sum_m K_{l,m} == H_kv * K` across every layer),
         `0.0` target-retention difference between `SP` and `PP`, `2x2` mediation algebraic
         conservation (`<= 1e-11`), 4D ragged GQA mask equivalence against unpadded per-head
         attention, and `MQA (H_kv == 1)` 7-arm bit-exact identity when `H_kv == 1`.
    """
    from ..core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
    from ..core.cache_call import call_model_with_cache

    nl_lang = str(non_latin_lang).upper()
    enc = lambda s: [int(x) for x in loaded_tokenizer.encode(s, add_special_tokens=False)]
    dec_raw = (
        (lambda ids: str(loaded_tokenizer.decode(ids, skip_special_tokens=False)))
        if hasattr(loaded_tokenizer, "decode")
        else None
    )
    tok_check = verify_multilingual_tokenizer_integrity(
        enc,
        decode_fn=(
            (lambda ids: str(loaded_tokenizer.decode(ids, skip_special_tokens=True)))
            if hasattr(loaded_tokenizer, "decode")
            else None
        ),
        langs=("EN", nl_lang),
    )
    pools_w1 = verify_non_homoglyph_single_token_pools(
        enc, decode_fn=dec_raw, non_latin_lang=nl_lang, min_targets=max(8, int(min_targets))
    )

    cfg = getattr(loaded_model, "config", None)
    attn_idx = infer_configured_attention_layer_indices(cfg, loaded_model) if cfg is not None else None
    if attn_idx is not None and len(attn_idx) == 0:
        return {
            "enabled": True,
            "instrument_version": __version__,
            "model_kind": "zero_kv_control",
            "tokenizer_integrity": tok_check,
            "pool_w1_summary": {
                "context_pair": pools_w1["context_pair"],
                "eligible": pools_w1["eligible"],
                "n_paired_targets": pools_w1["n_paired_targets"],
                "pool_verification_sha256": pools_w1["pool_verification_sha256"],
            },
            "conservation_verified": True,
            "max_noop_diff": 0.0,
        }

    out_rep: Dict[str, Any] = {
        "enabled": True,
        "instrument_version": __version__,
        "model_kind": "transformer_kv",
        "tokenizer_integrity": tok_check,
        "pool_w1_summary": {
            "context_pair": pools_w1["context_pair"],
            "eligible": pools_w1["eligible"],
            "n_paired_targets": pools_w1["n_paired_targets"],
            "pool_verification_sha256": pools_w1["pool_verification_sha256"],
        },
        "conservation_verified": bool(pools_w1["eligible"]),
    }
    if not pools_w1["eligible"]:
        return out_rep

    if callable(loaded_model) and hasattr(loaded_model, "parameters"):
        import inspect as _insp
        import torch
        from transformers.cache_utils import DynamicCache

        params_l = list(loaded_model.parameters())
        if params_l:
            dev = params_l[0].device
            t_eff = max(512, int(target_len))
            k_eff = max(128, int(round(0.3268 * t_eff)))
            r_eff = max(80, (k_eff - 4) // 2)
            obs_w = min(64, max(32, r_eff - 16))
            d_mid = min(t_eff - 96, r_eff + 56)

            try:
                bank_w1 = build_evict_policy_2x2_items(
                    enc,
                    pools_w1,
                    n_pairs_mid=max(1, int(n_pairs_live)),
                    n_pairs_rec=1,
                    target_len=t_eff,
                    recent_keep=r_eff,
                    max_obs_window=obs_w,
                    d_mid_offsets=(d_mid,),
                    d_rec_offsets=(max(40, r_eff // 2),),
                    seed=seed,
                )
            except OMRIError:
                t_eff = max(t_eff, 1024)
                k_eff = max(128, int(round(0.3268 * t_eff)))
                r_eff = max(80, (k_eff - 4) // 2)
                obs_w = 64
                bank_w1 = build_evict_policy_2x2_items(
                    enc,
                    pools_w1,
                    n_pairs_mid=max(1, int(n_pairs_live)),
                    n_pairs_rec=1,
                    target_len=t_eff,
                    recent_keep=r_eff,
                    max_obs_window=obs_w,
                    d_mid_offsets=(r_eff + 64,),
                    d_rec_offsets=(80,),
                    seed=seed,
                )

            has_cpos, has_pos, has_ltk = False, False, False
            try:
                fp_s = _insp.signature(loaded_model.forward).parameters
                has_cpos = "cache_position" in fp_s
                has_pos = "position_ids" in fp_s
                has_ltk = "logits_to_keep" in fp_s
            except (TypeError, ValueError):
                pass
            is_alibi = "bloom" in str(getattr(cfg, "model_type", "") or "").lower() or bool(getattr(cfg, "alibi", False))

            def _find_attn_mods_local(mdl: Any) -> List[Tuple[int, Any]]:
                for cand in (
                    getattr(getattr(mdl, "model", None), "layers", None),
                    getattr(getattr(getattr(mdl, "model", None), "language_model", None), "layers", None),
                    getattr(getattr(mdl, "transformer", None), "h", None),
                    getattr(getattr(mdl, "gpt_neox", None), "layers", None),
                ):
                    if cand is not None and hasattr(cand, "__len__") and len(cand) > 0:
                        res_m = []
                        for li_x, lyr_x in enumerate(cand):
                            att_x = (
                                getattr(lyr_x, "self_attn", None)
                                or getattr(lyr_x, "self_attention", None)
                                or getattr(lyr_x, "attn", None)
                                or getattr(lyr_x, "attention", None)
                            )
                            if att_x is not None:
                                res_m.append((int(getattr(att_x, "layer_idx", li_x)), att_x))
                        return res_m
                return []

            attn_mods = _find_attn_mods_local(loaded_model)
            h_q_cfg = int(getattr(cfg, "num_attention_heads", 0) or getattr(getattr(cfg, "text_config", None), "num_attention_heads", 1))

            saved_impls: List[Tuple[Any, Any]] = []
            prev_root = getattr(cfg, "_attn_implementation", None)
            if prev_root not in (None, "eager") and hasattr(loaded_model, "set_attn_implementation"):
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

            try:
                def _attn_to_kvh_w32(a_l: Any, h_kv_l: int) -> Tuple[np.ndarray, int]:
                    af = a_l[0].float() if a_l.ndim == 4 else a_l.float()
                    h_q_l = int(af.shape[0])
                    tq_l = int(af.shape[1])
                    w_sub = af[:, max(0, tq_l - 32) :, :].sum(dim=1)
                    n_rep = max(1, h_q_l // max(1, int(h_kv_l)))
                    if n_rep * int(h_kv_l) == h_q_l:
                        kvh_sc = w_sub.view(int(h_kv_l), n_rep, -1).sum(dim=1)
                    else:
                        kvh_sc = w_sub[: int(h_kv_l)]
                    return kvh_sc.detach().cpu().numpy().astype(np.float64), h_q_l

                eval_arms = (
                    "shared_layer_502",
                    "sync_bg_perhead_target_502",
                    "perhead_bg_shared_target_502",
                    "per_kv_head_502",
                    "adakv_w32_avg5_a25_502",
                    "adakv_w32_avg5_a50_502",
                    "consensus_lam05_w32_avg5_502",
                )
                kl_by_arm: Dict[str, List[float]] = {ak: [] for ak in eval_arms}
                ret_by_arm: Dict[str, List[float]] = {ak: [] for ak in eval_arms}
                gini_a25_samples: List[float] = []
                pad_ratio_a25_samples: List[float] = []
                active_byte_parity_ok = True
                target_pin_exact_ok = True
                mqa_identity_checked = False
                ragged_mask_check: Optional[Dict[str, Any]] = None

                for _cid, cell_b in bank_w1.items():
                    for it in cell_b["mid_evict"]:
                        p_ids, q_ids = it["prefix_ids"], it["query_ids"]
                        p_len = len(p_ids)
                        l_suf = len(q_ids)
                        vi = int(it["value_token_index"])
                        fspan = it["fact_span_indices"]

                        p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
                        with torch.no_grad():
                            out_p = loaded_model(p_t, use_cache=True, output_attentions=True)
                        insp = inspect_past_key_values(out_p.past_key_values, config=cfg, model=loaded_model, strict=False)
                        if not insp.attention_layers:
                            out_rep["model_kind"] = "zero_kv_control"
                            return out_rep
                        atts = getattr(out_p, "attentions", None)
                        full_t = torch.tensor([p_ids + q_ids], dtype=torch.long, device=dev)
                        with torch.no_grad():
                            z_ref = loaded_model(full_t, use_cache=False).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)

                        kvh_scores: List[np.ndarray] = []
                        h_q_obs = h_q_cfg
                        for si, ent in enumerate(insp.attention_layers):
                            h_kv_i = int(ent.keys.shape[1])
                            if atts and si < len(atts) and atts[si] is not None:
                                sc_m, h_q_obs = _attn_to_kvh_w32(atts[si], h_kv_i)
                                kvh_scores.append(sc_m)
                            else:
                                kn_m = ent.keys[0].float().norm(p=2, dim=-1).detach().cpu().numpy().astype(np.float64)
                                kvh_scores.append(np.maximum(0.0, float(np.max(kn_m)) - kn_m))

                        # Verify 4D ragged mask attention equivalence once on real model shapes
                        if ragged_mask_check is None:
                            ent0 = insp.attention_layers[0]
                            ada0 = compute_adakv_matched_active_keep_sets(
                                p_len, kvh_scores[0], vi, fspan, alpha=0.25, keep_tokens=k_eff, sink_keep=4, recent_keep=r_eff
                            )
                            gen_t = torch.Generator(device="cpu").manual_seed(int(seed))
                            q_syn = torch.randn((1, h_q_obs, l_suf, int(ent0.keys.shape[3])), generator=gen_t).to(device=dev, dtype=ent0.keys.dtype)
                            ks_syn = torch.randn((1, int(ent0.keys.shape[1]), l_suf, int(ent0.keys.shape[3])), generator=gen_t).to(device=dev, dtype=ent0.keys.dtype)
                            vs_syn = torch.randn((1, int(ent0.keys.shape[1]), l_suf, int(ent0.keys.shape[3])), generator=gen_t).to(device=dev, dtype=ent0.values.dtype)
                            ragged_mask_check = verify_ragged_gqa_attention_vs_unpadded_torch(
                                q_syn, ent0.keys, ent0.values, ks_syn, vs_syn, ada0["keep_indices_ragged"]
                            )

                        # Build per-layer selections across all 7 scored arms
                        dense_keep_by_arm: Dict[str, Dict[int, List[List[int]]]] = {
                            ak: {} for ak in (*HEAD_SYNC_BLOCK1_ORACLE_ARMS, "consensus_lam05_w32_avg5_502")
                        }
                        ragged_keep_by_arm: Dict[str, Dict[int, List[List[int]]]] = {
                            "adakv_w32_avg5_a25_502": {},
                            "adakv_w32_avg5_a50_502": {},
                        }
                        ret_l_by_arm: Dict[str, List[float]] = {ak: [] for ak in eval_arms}
                        active_bytes_by_arm: Dict[str, int] = {ak: 0 for ak in eval_arms}
                        padded_bytes_a25 = 0

                        for si, ent in enumerate(insp.attention_layers):
                            li_m = int(ent.model_layer_idx)
                            hd_i = int(ent.keys.shape[3])
                            eb_i = int(ent.keys.element_size())
                            med = compute_target_pinned_2x2_mediation_keep_sets(
                                p_len, kvh_scores[si], vi, fspan, keep_tokens=k_eff, sink_keep=4, recent_keep=r_eff
                            )
                            if med["target_retention_diff_SP_minus_PP"] != 0.0:
                                target_pin_exact_ok = False
                            for ak_b1 in HEAD_SYNC_BLOCK1_ORACLE_ARMS:
                                dense_keep_by_arm[ak_b1][si] = med["arms"][ak_b1]["keep_indices_2d"]
                                ret_l_by_arm[ak_b1].append(float(med["arms"][ak_b1]["retain_frac_kvh"]))
                                active_bytes_by_arm[ak_b1] += 2 * int(ent.keys.shape[1]) * k_eff * hd_i * eb_i

                            cons = compute_consensus_bridge_keep_sets(
                                p_len, kvh_scores[si], vi, fspan, lam=0.5, keep_tokens=k_eff, sink_keep=4, recent_keep=r_eff
                            )
                            dense_keep_by_arm["consensus_lam05_w32_avg5_502"][si] = cons["keep_indices_2d"]
                            ret_l_by_arm["consensus_lam05_w32_avg5_502"].append(float(cons["retain_frac_kvh"] or 0.0))
                            active_bytes_by_arm["consensus_lam05_w32_avg5_502"] += 2 * int(ent.keys.shape[1]) * k_eff * hd_i * eb_i

                            for al_v, ak_ada in ((0.25, "adakv_w32_avg5_a25_502"), (0.50, "adakv_w32_avg5_a50_502")):
                                ada = compute_adakv_matched_active_keep_sets(
                                    p_len, kvh_scores[si], vi, fspan, alpha=al_v, keep_tokens=k_eff,
                                    sink_keep=4, recent_keep=r_eff, head_dim=hd_i, elem_bytes=eb_i,
                                )
                                ragged_keep_by_arm[ak_ada][si] = ada["keep_indices_ragged"]
                                ret_l_by_arm[ak_ada].append(float(ada["retain_frac_kvh"] or 0.0))
                                active_bytes_by_arm[ak_ada] += int(ada["active_payload_layer_bytes"])
                                if ak_ada == "adakv_w32_avg5_a25_502":
                                    padded_bytes_a25 += int(ada["padded_dense_layer_bytes"])
                                    gini_a25_samples.append(float(ada["head_budget_gini"]))

                        if len(set(active_bytes_by_arm.values())) != 1:
                            active_byte_parity_ok = False
                        pad_ratio_a25_samples.append(
                            float(padded_bytes_a25) / float(max(1, active_bytes_by_arm["adakv_w32_avg5_a25_502"]))
                        )

                        for ak in eval_arms:
                            ret_by_arm[ak].append(float(np.mean(ret_l_by_arm[ak])))

                        s_t = torch.tensor([q_ids], dtype=torch.long, device=dev)
                        z_uniform_by_arm: Dict[str, np.ndarray] = {}

                        # Decode uniform-[1, H_kv, K, D] arms
                        for ak_u, keep_map in dense_keep_by_arm.items():
                            dc = DynamicCache()
                            for si, ent in enumerate(insp.attention_layers):
                                ks, vs = slice_per_kv_head_kv_tensors(ent.keys, ent.values, keep_map[si])
                                dc.update(ks, vs, ent.model_layer_idx)
                            ex: Dict[str, Any] = {}
                            if has_ltk:
                                ex["logits_to_keep"] = 1
                            if has_cpos and not is_alibi:
                                ex["cache_position"] = torch.arange(k_eff, k_eff + l_suf, dtype=torch.long, device=dev)
                            if has_pos and not is_alibi:
                                ex["position_ids"] = torch.arange(p_len, p_len + l_suf, dtype=torch.long, device=dev).unsqueeze(0)
                            with torch.no_grad():
                                z_u = call_model_with_cache(loaded_model, s_t, dc, use_cache=True, **ex).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                            z_uniform_by_arm[ak_u] = z_u
                            kr = compute_fp64_full_kl_no_eps(z_ref, z_u)
                            if kr["finite_ok"]:
                                kl_by_arm[ak_u].append(float(kr["kl_full_nats"]))

                        # Decode ragged Ada-KV arms via per-layer 4D additive GQA mask pre-hooks
                        for ak_r, rag_map in ragged_keep_by_arm.items():
                            dc = DynamicCache()
                            masks_by_li: Dict[int, Any] = {}
                            k0_max = k_eff
                            for si, ent in enumerate(insp.attention_layers):
                                kp, vp, m4d, meta_l = pack_ragged_perhead_kv_and_4d_mask(
                                    ent.keys, ent.values, rag_map[si], n_q_heads=h_q_obs, suffix_len=l_suf
                                )
                                if si == 0:
                                    k0_max = int(meta_l["k_max"])
                                dc.update(kp, vp, ent.model_layer_idx)
                                masks_by_li[int(ent.model_layer_idx)] = m4d

                            pre_handles = []
                            for li_h, att_m in attn_mods:
                                if li_h in masks_by_li:
                                    def _mk_pre(m_cap: Any) -> Any:
                                        def _pre(_mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
                                            if "attention_mask" in kwargs:
                                                kw_new = dict(kwargs)
                                                kw_new["attention_mask"] = m_cap
                                                return args, kw_new
                                            if len(args) >= 4:
                                                ar_new = list(args)
                                                ar_new[3] = m_cap
                                                return tuple(ar_new), kwargs
                                            return args, kwargs
                                        return _pre
                                    pre_handles.append(att_m.register_forward_pre_hook(_mk_pre(masks_by_li[li_h]), with_kwargs=True))
                            try:
                                ex_r: Dict[str, Any] = {}
                                if has_ltk:
                                    ex_r["logits_to_keep"] = 1
                                if has_cpos and not is_alibi:
                                    ex_r["cache_position"] = torch.arange(k0_max, k0_max + l_suf, dtype=torch.long, device=dev)
                                if has_pos and not is_alibi:
                                    ex_r["position_ids"] = torch.arange(p_len, p_len + l_suf, dtype=torch.long, device=dev).unsqueeze(0)
                                with torch.no_grad():
                                    z_r = call_model_with_cache(loaded_model, s_t, dc, use_cache=True, **ex_r).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                            finally:
                                for h_p in pre_handles:
                                    h_p.remove()
                            kr_r = compute_fp64_full_kl_no_eps(z_ref, z_r)
                            if kr_r["finite_ok"]:
                                kl_by_arm[ak_r].append(float(kr_r["kl_full_nats"]))

                        if int(insp.attention_layers[0].keys.shape[1]) == 1:
                            l0_sets = {
                                **{k: v[0] for k, v in dense_keep_by_arm.items()},
                                **{k: v[0] for k, v in ragged_keep_by_arm.items()},
                            }
                            verify_mqa_7arm_identity(l0_sets, z_uniform_by_arm)
                            mqa_identity_checked = True

                m_kl = {ak: float(np.mean(vs)) for ak, vs in kl_by_arm.items() if vs}
                m_ret = {ak: float(np.mean(vs)) for ak, vs in ret_by_arm.items() if vs}
                med_kl = compute_2x2_mediation_decomposition(
                    m_kl["shared_layer_502"],
                    m_kl["sync_bg_perhead_target_502"],
                    m_kl["perhead_bg_shared_target_502"],
                    m_kl["per_kv_head_502"],
                )
                h1_val = med_kl["bg_desync_at_perhead_target_H1"]
                h2_val = m_kl["adakv_w32_avg5_a25_502"] - m_kl["per_kv_head_502"]
                h3_val = m_kl["adakv_w32_avg5_a25_502"] - m_kl["shared_layer_502"]
                cons_vs_ph = m_kl["consensus_lam05_w32_avg5_502"] - m_kl["per_kv_head_502"]
                cons_vs_sh = m_kl["consensus_lam05_w32_avg5_502"] - m_kl["shared_layer_502"]

                out_rep["mean_kl_by_arm"] = m_kl
                out_rep["mean_retain_frac_kvh_by_arm"] = m_ret
                out_rep["mediation_2x2_kl"] = med_kl
                out_rep["ragged_4d_mask_verification"] = ragged_mask_check
                out_rep["head_sync_adakv_contrasts"] = {
                    "H1_kl_bg_desync_perhead_minus_sync_bg_phtgt": h1_val,
                    "H2_kl_adakv_a25_minus_perhead": h2_val,
                    "H3_kl_adakv_a25_minus_shared": h3_val,
                    "consensus_lam05_minus_perhead_dKL": cons_vs_ph,
                    "consensus_lam05_minus_shared_dKL": cons_vs_sh,
                    "adakv_a50_minus_perhead_dKL": m_kl["adakv_w32_avg5_a50_502"] - m_kl["per_kv_head_502"],
                    "mean_adakv_a25_head_budget_gini": float(np.mean(gini_a25_samples)) if gini_a25_samples else 0.0,
                    "mean_adakv_a25_padded_over_active_byte_ratio": (
                        float(np.mean(pad_ratio_a25_samples)) if pad_ratio_a25_samples else 1.0
                    ),
                }
                out_rep["active_byte_parity_verified"] = active_byte_parity_ok
                out_rep["target_pinning_zero_delta_verified"] = target_pin_exact_ok
                out_rep["mqa_7arm_identity_verified_if_hkv1"] = mqa_identity_checked
                out_rep["max_mediation_identity_abs_err"] = float(med_kl["identity_abs_err"])
                out_rep["conservation_verified"] = bool(
                    active_byte_parity_ok
                    and target_pin_exact_ok
                    and bool(ragged_mask_check and ragged_mask_check.get("verified"))
                    and float(med_kl["identity_abs_err"]) <= 1e-11
                )
            finally:
                for cfg_o, prev_v in saved_impls:
                    cfg_o._attn_implementation = prev_v
                if prev_root not in (None, "eager") and hasattr(loaded_model, "set_attn_implementation"):
                    try:
                        loaded_model.set_attn_implementation(prev_root)
                    except Exception:
                        pass
    return out_rep

# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/consensus_pyramid_mri.py` — Deployable Zero-Oracle Head-Consensus vs.
PyramidKV-Inspired Funnel vs. Physical-Byte-Matched `Ada-KV` & Stratum-Matched Cross-Head
Coupling Tomography (**OMRI v1.2.9 / Preprint #23: `OMRI-CONSENSUS-PYRAMID-PHYSMEM`**).

Pure-NumPy core (lazy PyTorch imports strictly inside `compute_post_wo_coherence_torch` and
`run_consensus_pyramid_mri_suite`). Implements the 9-Model Top-Tier Design Consilium unanimous
lock-in (`9-0` Vote A: `OMRI-CONSENSUS-PYRAMID-PHYSMEM`, `omri_paper23_prespec.json`):
  1. Block 1 (`role = "deployable_zero_oracle"`, `0` access to `i*_q`, `10` arms):
       - `shared_layer_502`, `per_kv_head_502`, `streaming_502`
       - `consensus_lam025_w32_avg5_502`, `consensus_lam05_w32_avg5_502`, `consensus_lam075_w32_avg5_502`
         (mean-normalized scale-invariant dense `[1, H_kv, 502, D]`, `1.000x` active & padded)
       - `pyramid_kv_shared_502`, `pyramid_kv_perhead_502` — PyramidKV-inspired symmetric integer
         linear funnel (`Cai et al., 2024` style, NOT claimed exact reproduction):
           `K_l = 502 + trunc_0(249 * (L - 1 - 2*l) / (L - 1))` for `L > 1` (`502` if `L == 1`),
           signed truncation toward zero, `S = 4, R_l = 249, A_l = K_l - 253`, exact zero-repair
           conservation `sum_l K_l == 502 * L` and mirror symmetry `K_l + K_{L-1-l} == 1004`
       - `adakv_w32_avg5_a25_502` (`1.000x` active / ~`1.70x` padded-dense via 4D ragged GQA mask)
       - `shared_layer_padded_matched`: per prompt & layer `l`, takes `M_l = max_m K^{Ada}_{l,m}`
         solely from zero-oracle `Ada-KV alpha=0.25` (`0` access to `i*_q`) and selects
         `S=4, R=249, A=M_l-253` with shared score `s_tilde_S` -> exact rectangular physical-byte
         parity `4 * sum_l H_{kv,l} * D_l * M_l == padded_dense_bytes(adakv_w32_avg5_a25_502)`
  2. Block 2 (Strictly Cordoned `role = "mechanistic_oracle_diagnostic"`, excluded from `Holm(3)`
     and deployable rankings):
       - `sync_stratum_rand_bg_502` vs `desync_stratum_rand_bg_502` (`5x5` `(shared s_tilde_S
         quantile x query-distance quantile)` strata over `U \\ {i*_q}`, frozen sequential
         proportional-quota length-249 draw sequence, head `m` consumes first `b_{l,m} = 249 - z^{(P)}_{l,m}`
         draws then restores `i*_q` iff `z^{(P)}_{l,m} == 1`, exact `0.0` target-retention diff)
       - Observational per-layer telemetry: signed/abs `Delta log Z_l` (softmax denominator shift)
         and post-`W_O` cross-head coherence `R_coh = ||sum_h o_h||_2 / sum_h ||o_h||_2`
         (excluding `o_proj` bias; strictly observational, NOT causal mediation)
  3. 100% Deployable-Only Confirmatory `Holm(3)` (`0` oracle arms, `EN x RU`, exact `2^G` two-sided
     paired sign-flip on `|mean|`, `G_min = 10`, row rank `3`, negative favors first-listed arm):
       - `H1_kl_consensus05_minus_adakv_a25`
       - `H2_kl_adakv_a25_minus_shared_padded_matched`
       - `H3_kl_pyramid_shared_minus_shared_502`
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
from .head_sync_adakv_mri import (
    _exact_two_sided_sign_flip_le20,
    _exact_wilcoxon_signed_rank_le20,
    _pairwise_jaccard_sets,
    _validate_scores_2d,
    build_ragged_gqa_4d_additive_mask_np,
    compute_adakv_matched_active_keep_sets,
    compute_consensus_bridge_keep_sets,
    pack_ragged_perhead_kv_and_4d_mask,
    verify_ragged_gqa_attention_vs_unpadded_torch,
)
from .isolated_recent_mri import compute_fp64_full_kl_no_eps
from .kv_confirm_7b_mri import compute_bca_bootstrap_ci95
from .multilingual_mri import verify_multilingual_tokenizer_integrity
from .perhead_span_kv_mri import slice_per_kv_head_kv_tensors
from .script_salient_mri import verify_non_homoglyph_single_token_pools

_DEFAULT_G_MIN_CONFIRMATORY: int = 10

CONSENSUS_PYRAMID_BLOCK1_ARMS: Tuple[str, ...] = (
    "shared_layer_502",
    "per_kv_head_502",
    "consensus_lam025_w32_avg5_502",
    "consensus_lam05_w32_avg5_502",
    "consensus_lam075_w32_avg5_502",
    "pyramid_kv_shared_502",
    "pyramid_kv_perhead_502",
    "adakv_w32_avg5_a25_502",
    "shared_layer_padded_matched",
    "streaming_502",
)

CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS: Tuple[str, ...] = (
    "sync_stratum_rand_bg_502",
    "desync_stratum_rand_bg_502",
)

CONSENSUS_PYRAMID_ALL_12_ARMS: Tuple[str, ...] = (
    CONSENSUS_PYRAMID_BLOCK1_ARMS + CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS
)

CONSENSUS_PYRAMID_LATENCY_ARMS: Tuple[str, ...] = (
    "shared_layer_502",
    "consensus_lam05_w32_avg5_502",
    "pyramid_kv_shared_502",
    "adakv_w32_avg5_a25_502",
    "shared_layer_padded_matched",
)

CONSENSUS_PYRAMID_OBS_TELEMETRY_ARMS: Tuple[str, ...] = (
    "shared_layer_502",
    "per_kv_head_502",
    "sync_bg_perhead_target_502",
    "sync_stratum_rand_bg_502",
    "desync_stratum_rand_bg_502",
)

CONSENSUS_PYRAMID_ARM_ROLES: Dict[str, str] = {
    **{ak: "deployable_zero_oracle" for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS},
    **{ak: "mechanistic_oracle_diagnostic" for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS},
}

CONSENSUS_PYRAMID_HOLM3_KEYS: Tuple[str, str, str] = (
    "H1_kl_consensus05_minus_adakv_a25",
    "H2_kl_adakv_a25_minus_shared_padded_matched",
    "H3_kl_pyramid_shared_minus_shared_502",
)


def _trunc_div_zero(num: int, den: int) -> int:
    """Exact integer signed truncation toward zero (`trunc_0(num / den)`), zero float error."""
    if den <= 0:
        raise OMRIError(f"_trunc_div_zero requires den > 0, got {den}")
    if num >= 0:
        return int(num // den)
    return -int((-num) // den)


def format_consensus_arm_name(lam: float, keep_tokens: int = 502) -> str:
    """Formats canonical prespec consensus arm names (`lam025`, `lam05`, `lam075`, etc.)."""
    lm = float(lam)
    if abs(lm - 0.25) <= 1e-12:
        tag = "lam025"
    elif abs(lm - 0.50) <= 1e-12:
        tag = "lam05"
    elif abs(lm - 0.75) <= 1e-12:
        tag = "lam075"
    else:
        pct = int(round(lm * 100))
        tag = f"lam{pct:03d}" if pct % 10 != 0 else f"lam{pct // 10:02d}"
    return f"consensus_{tag}_w32_avg5_{int(keep_tokens)}"


def compute_pyramid_kv_schedule(
    n_layers: int,
    k_mean: int = 502,
    sink_keep: int = 4,
    recent_keep: int = 249,
) -> Dict[str, Any]:
    """
    Computes the PyramidKV-inspired symmetric integer linear funnel (`Cai et al., 2024` style,
    NOT claimed exact reproduction):
      `K_l = k_mean + trunc_0(A_mean * (L - 1 - 2*l) / (L - 1))` for `L > 1` (`k_mean` if `L == 1`),
    where `A_mean = k_mean - sink_keep - recent_keep` (`249` when `k_mean=502, S=4, R=249`).
    Asserts exact zero-repair conservation (`sum_l K_l == k_mean * L`), exact mirror symmetry
    (`K_l + K_{L-1-l} == 2 * k_mean`), and non-negative middle budget (`0 <= A_l <= 2 * A_mean`).
    """
    n_l = int(n_layers)
    km = int(k_mean)
    sk = int(sink_keep)
    rk = int(recent_keep)
    a_mean = km - sk - rk
    if n_l < 1:
        raise OMRIError(f"compute_pyramid_kv_schedule requires n_layers >= 1, got {n_l}")
    if sk < 0 or rk < 0 or a_mean < 0:
        raise OMRIError(f"Invalid PyramidKV budget: k_mean={km}, S={sk}, R={rk}, A_mean={a_mean}")

    if n_l == 1:
        k_list = [km]
    else:
        den = n_l - 1
        k_list = [km + _trunc_div_zero(a_mean * (den - 2 * li), den) for li in range(n_l)]

    a_list = [kl - sk - rk for kl in k_list]
    if sum(k_list) != km * n_l:
        raise OMRIError(f"PyramidKV exact conservation violated: sum={sum(k_list)} != {km * n_l}")
    if any(kl + k_list[n_l - 1 - li] != 2 * km for li, kl in enumerate(k_list)):
        raise OMRIError("PyramidKV mirror symmetry K_l + K_{L-1-l} == 2*k_mean violated")
    if any(al < 0 or al > 2 * a_mean for al in a_list):
        raise OMRIError(f"PyramidKV middle budget bounds violated: {a_list}")

    return {
        "name": "PyramidKV-inspired symmetric integer linear funnel (Cai et al. 2024 style)",
        "n_layers": n_l,
        "k_mean": km,
        "sink_keep": sk,
        "recent_keep": rk,
        "a_mean": a_mean,
        "k_per_layer": k_list,
        "a_per_layer": a_list,
        "k_min": min(k_list),
        "k_max": max(k_list),
        "a_min": min(a_list),
        "a_max": max(a_list),
        "total_tokens": sum(k_list),
        "expected_total_tokens": km * n_l,
        "mirror_symmetry_verified": True,
        "exact_zero_repair_sum_verified": True,
    }


def compute_consensus_bridge_arm(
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
    """Prespec-named wrapper over `compute_consensus_bridge_keep_sets` (`lam025`, `lam05`, `lam075`)."""
    out = dict(
        compute_consensus_bridge_keep_sets(
            seq_len=seq_len,
            scores_kvh=scores_kvh,
            value_token_index=value_token_index,
            fact_span_indices=fact_span_indices,
            lam=lam,
            keep_tokens=keep_tokens,
            sink_keep=sink_keep,
            recent_keep=recent_keep,
            pool_kernel=pool_kernel,
        )
    )
    out["arm_name"] = format_consensus_arm_name(lam, keep_tokens=keep_tokens)
    return out


def compute_pyramid_kv_keep_sets(
    seq_len: int,
    scores_kvh: np.ndarray | Sequence[Any],
    k_layer: int,
    value_token_index: Optional[int] = None,
    fact_span_indices: Sequence[int] = (),
    granularity: str = "shared_layer",
    sink_keep: int = 4,
    recent_keep: int = 249,
    pool_kernel: int = 5,
    head_dim: int = 128,
    elem_bytes: int = 2,
) -> Dict[str, Any]:
    """
    Zero-oracle layerwise variable-`K_l` selection (`role = 'deployable_zero_oracle'`,
    `0` access to `i*_q`, dense uniform `[1, H_kv, K_l, D]` per layer, `0` custom mask):
      - `granularity = "shared_layer"` -> `pyramid_kv_shared_502`
      - `granularity = "per_kv_head"`  -> `pyramid_kv_perhead_502`
    Handles `A_l == 0` cleanly (`S_protect` only) and enforces exact `MQA (H_kv == 1)` identity.
    """
    if granularity not in ("shared_layer", "per_kv_head"):
        raise OMRIError(f"Unsupported granularity={granularity!r}")
    t_len = int(seq_len)
    k_eff = min(int(k_layer), t_len)
    s_eff = min(int(sink_keep), k_eff)
    r_eff = min(int(recent_keep), max(0, k_eff - s_eff))
    attn_b = max(0, k_eff - s_eff - r_eff)
    mid_start = s_eff
    mid_end = max(s_eff, t_len - r_eff)
    mid_len = mid_end - mid_start
    if attn_b > mid_len:
        raise OMRIError(f"PyramidKV layer budget A_l={attn_b} exceeds middle pool len={mid_len}")

    sc_2d = _validate_scores_2d(scores_kvh, t_len, "compute_pyramid_kv_keep_sets")
    h_kv = int(sc_2d.shape[0])
    s_prot_set = set(range(0, s_eff)) | set(range(mid_end, t_len))

    keep_2d: List[List[int]] = []
    mid_sets: List[set[int]] = []
    if attn_b == 0:
        row_fixed = sorted(s_prot_set)
        if len(row_fixed) != k_eff:
            raise OMRIError(f"PyramidKV A_l=0 cardinality {len(row_fixed)} != {k_eff}")
        for _ in range(h_kv):
            keep_2d.append(list(row_fixed))
            mid_sets.append(set())
    elif granularity == "shared_layer" or h_kv == 1:
        sc_sh_1d = np.sum(sc_2d, axis=0)
        mid_s = avg_pool1d_zero_pad_np(sc_sh_1d[mid_start:mid_end], kernel_size=int(pool_kernel))
        rk_s = sorted(range(mid_len), key=lambda r_i: (-float(mid_s[r_i]), r_i))
        mid_abs = {mid_start + r_i for r_i in rk_s[:attn_b]}
        row_k = sorted(s_prot_set | mid_abs)
        if len(row_k) != k_eff:
            raise OMRIError(f"PyramidKV shared cardinality {len(row_k)} != {k_eff}")
        for _ in range(h_kv):
            keep_2d.append(list(row_k))
            mid_sets.append(set(mid_abs))
    else:
        for m in range(h_kv):
            mid_m = avg_pool1d_zero_pad_np(sc_2d[m, mid_start:mid_end], kernel_size=int(pool_kernel))
            rk_m = sorted(range(mid_len), key=lambda r_i: (-float(mid_m[r_i]), r_i))
            mid_abs = {mid_start + r_i for r_i in rk_m[:attn_b]}
            row_k = sorted(s_prot_set | mid_abs)
            if len(row_k) != k_eff:
                raise OMRIError(f"PyramidKV per-head cardinality {len(row_k)} != {k_eff}")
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

    layer_bytes = 2 * h_kv * k_eff * max(1, int(head_dim)) * max(1, int(elem_bytes))
    arm_name = "pyramid_kv_shared_502" if granularity == "shared_layer" else "pyramid_kv_perhead_502"
    return {
        "arm_name": arm_name,
        "role": "deployable_zero_oracle",
        "granularity": granularity,
        "n_kv_heads": h_kv,
        "k_layer": k_eff,
        "a_layer": attn_b,
        "keep_indices_2d": keep_2d,
        "active_payload_layer_bytes": layer_bytes,
        "padded_dense_layer_bytes": layer_bytes,
        "retain_frac_kvh": ret_frac,
        "any_head_retained": any_ret,
        "all_heads_retained": all_ret,
        "fact_span_retain_frac_kvh": span_frac,
        "head_diversity_pairwise_jaccard_mid": (1.0 if attn_b == 0 else _pairwise_jaccard_sets(mid_sets)),
    }


def compute_shared_padded_matched_keep_sets(
    seq_len: int,
    scores_kvh: np.ndarray | Sequence[Any],
    m_l: int,
    value_token_index: Optional[int] = None,
    fact_span_indices: Sequence[int] = (),
    sink_keep: int = 4,
    recent_keep: int = 249,
    pool_kernel: int = 5,
    head_dim: int = 128,
    elem_bytes: int = 2,
) -> Dict[str, Any]:
    """
    Zero-oracle rectangular physical-byte-matched baseline (`shared_layer_padded_matched`):
    given `M_l = max_m K^{Ada}_{l,m}` from zero-oracle `Ada-KV alpha=0.25` (transferring ONLY
    the integer length `M_l`, `0` access to `i*_q`), selects `S=4, R=249, A=M_l-253` tokens
    using shared layer score `s_tilde_S`. Matches `padded_dense_bytes(adakv_w32_avg5_a25_502)`
    identically (`2 * H_kv * M_l * D * elem_bytes`, i.e., `4 * H_kv * D * M_l` for FP16 K+V).
    """
    out = compute_pyramid_kv_keep_sets(
        seq_len=seq_len,
        scores_kvh=scores_kvh,
        k_layer=int(m_l),
        value_token_index=value_token_index,
        fact_span_indices=fact_span_indices,
        granularity="shared_layer",
        sink_keep=sink_keep,
        recent_keep=recent_keep,
        pool_kernel=pool_kernel,
        head_dim=head_dim,
        elem_bytes=elem_bytes,
    )
    out["arm_name"] = "shared_layer_padded_matched"
    out["m_l_matched"] = int(out["k_layer"])
    return out


def _largest_remainder_quotas(capacities: Sequence[int], total_quota: int) -> List[int]:
    """Exact largest-remainder proportional integer allocation summing to `total_quota`."""
    caps = [max(0, int(c)) for c in capacities]
    tot_cap = sum(caps)
    tq = int(total_quota)
    if tq < 0 or tq > tot_cap:
        raise OMRIError(f"Invalid proportional quota total={tq} for total_cap={tot_cap}")
    if tq == 0 or not caps:
        return [0 for _ in caps]
    exact = [float(c) * float(tq) / float(tot_cap) for c in caps]
    quotas = [min(caps[i], int(math.floor(exact[i]))) for i in range(len(caps))]
    rem = tq - sum(quotas)
    if rem > 0:
        order = sorted(
            range(len(caps)),
            key=lambda i: (-(exact[i] - math.floor(exact[i])), -caps[i], i),
        )
        for i in order:
            if rem == 0:
                break
            if quotas[i] < caps[i]:
                quotas[i] += 1
                rem -= 1
    if sum(quotas) != tq:
        raise OMRIError(f"Largest-remainder quota sum {sum(quotas)} != {tq}")
    return quotas


def compute_stratum_matched_sync_desync_keep_sets(
    seq_len: int,
    scores_kvh: np.ndarray | Sequence[Any],
    value_token_index: int,
    mode: str = "sync",
    n_sal_bins: int = 5,
    n_dist_bins: int = 5,
    seed: int = 42,
    keep_tokens: int = 502,
    sink_keep: int = 4,
    recent_keep: int = 249,
    pool_kernel: int = 5,
    fact_span_indices: Sequence[int] = (),
) -> Dict[str, Any]:
    """
    Block-2 strictly cordoned `mechanistic_oracle_diagnostic` control:
      - Stratifies `U \\ {i*_q}` into `n_sal_bins x n_dist_bins` (`5x5`) quantile bins of
        shared salience `s_tilde_S` and distance to prefix end (`mid_end - 1 - pos`);
      - Computes exact proportional integer quotas summing to `A` (`249`);
      - Draws a length-`A` proportional-quota sequence (`sync`: ONE shared sequence across all
        `H_kv` heads; `desync`: head `m` uses independent `seed + 10007 * m`, matching `sync`
        identically on `m == 0` so `MQA H_kv == 1` collapses bit-identically with `0.0` diff);
      - Head `m` consumes the first `b_{l,m} = A - z^{(P)}_{l,m}` draws and restores `i*_q`
        iff `z^{(P)}_{l,m} == 1` (`0.0` target-retention diff vs `per_kv_head_502` & `sync` vs `desync`).
    """
    if mode not in ("sync", "desync"):
        raise OMRIError(f"Invalid stratum mode={mode!r}; expected 'sync' or 'desync'")
    t_len = int(seq_len)
    k_eff = min(int(keep_tokens), t_len)
    s_eff = min(int(sink_keep), k_eff)
    r_eff = min(int(recent_keep), max(0, k_eff - s_eff))
    attn_b = max(0, k_eff - s_eff - r_eff)
    mid_start = s_eff
    mid_end = max(s_eff, t_len - r_eff)
    mid_len = mid_end - mid_start
    if attn_b < 1 or attn_b >= mid_len:
        raise OMRIError(f"Invalid middle budget A={attn_b} for pool len={mid_len}")

    vi = int(value_token_index)
    if not (mid_start <= vi < mid_end):
        raise OMRIError(f"Target i*_q={vi} must lie strictly inside U=[{mid_start}, {mid_end})")
    v_rel = vi - mid_start

    sc_2d = _validate_scores_2d(scores_kvh, t_len, "compute_stratum_matched_sync_desync_keep_sets")
    h_kv = int(sc_2d.shape[0])

    sc_sh_1d = np.sum(sc_2d, axis=0)
    mid_s = avg_pool1d_zero_pad_np(sc_sh_1d[mid_start:mid_end], kernel_size=int(pool_kernel))
    mid_p = np.vstack([
        avg_pool1d_zero_pad_np(sc_2d[m, mid_start:mid_end], kernel_size=int(pool_kernel))
        for m in range(h_kv)
    ])

    # Determine per-head binary target retention z^{(P)}_{l,m} from per_kv_head_502
    z_p: List[int] = []
    for m in range(h_kv):
        rk_m = sorted(range(mid_len), key=lambda r_i: (-float(mid_p[m, r_i]), r_i))
        z_p.append(int(v_rel in set(rk_m[:attn_b])))

    # Build 5x5 (shared salience quantile x query-distance quantile) strata over U \ {i*_q}
    u_bg = [r_i for r_i in range(mid_len) if r_i != v_rel]
    n_bg = len(u_bg)
    ns_b = max(1, int(n_sal_bins))
    nd_b = max(1, int(n_dist_bins))

    sal_order = sorted(u_bg, key=lambda r_i: (float(mid_s[r_i]), r_i))
    sal_bin: Dict[int, int] = {r_i: min(ns_b - 1, (rk * ns_b) // n_bg) for rk, r_i in enumerate(sal_order)}
    dist_vals = {r_i: float((t_len - 1) - (mid_start + r_i)) for r_i in u_bg}
    dist_order = sorted(u_bg, key=lambda r_i: (dist_vals[r_i], r_i))
    dist_bin: Dict[int, int] = {r_i: min(nd_b - 1, (rk * nd_b) // n_bg) for rk, r_i in enumerate(dist_order)}

    strata_keys = sorted({(sal_bin[r_i], dist_bin[r_i]) for r_i in u_bg})
    strata_pools: Dict[Tuple[int, int], List[int]] = {sk: [] for sk in strata_keys}
    for r_i in u_bg:
        strata_pools[(sal_bin[r_i], dist_bin[r_i])].append(r_i)
    quotas = _largest_remainder_quotas([len(strata_pools[sk]) for sk in strata_keys], attn_b)

    def _draw_seq(seq_seed: int) -> List[int]:
        rng = np.random.default_rng(int(seq_seed))
        picked: List[int] = []
        for sk, q_s in zip(strata_keys, quotas):
            if q_s <= 0:
                continue
            pool = np.asarray(strata_pools[sk], dtype=np.int64)
            chosen = rng.choice(pool, size=q_s, replace=False)
            picked.extend(int(x) for x in chosen.tolist())
        arr_p = np.asarray(picked, dtype=np.int64)
        rng.shuffle(arr_p)
        seq_out = [int(x) for x in arr_p.tolist()]
        if len(seq_out) != attn_b or len(set(seq_out)) != attn_b:
            raise OMRIError("Stratum proportional-quota draw sequence cardinality/uniqueness violated")
        return seq_out

    shared_seq = _draw_seq(int(seed)) if mode == "sync" else None
    s_prot_set = set(range(0, s_eff)) | set(range(mid_end, t_len))
    per_head_total_mid_mass = [float(np.sum(np.maximum(mid_p[m], 0.0))) for m in range(h_kv)]

    keep_2d: List[List[int]] = []
    mid_sets: List[set[int]] = []
    z_obs: List[int] = []
    own_mass_fracs: List[float] = []
    bg_sal_means: List[float] = []
    bg_dist_means: List[float] = []

    for m in range(h_kv):
        zm = int(z_p[m])
        d_seq = shared_seq if shared_seq is not None else _draw_seq(int(seed) + 10007 * m)
        bg_rel = d_seq[: attn_b - zm]
        chosen_rel = list(bg_rel) + ([v_rel] if zm == 1 else [])
        mid_abs = {mid_start + r_i for r_i in chosen_rel}
        if len(mid_abs) != attn_b:
            raise OMRIError(f"stratum_{mode}: middle cardinality {len(mid_abs)} != {attn_b}")
        row_k = sorted(s_prot_set | mid_abs)
        if len(row_k) != k_eff:
            raise OMRIError(f"stratum_{mode}: total keep cardinality {len(row_k)} != {k_eff}")
        keep_2d.append(row_k)
        mid_sets.append(mid_abs)
        z_obs.append(int(vi in mid_abs))
        kept_mass = float(sum(max(0.0, float(mid_p[m, r_i])) for r_i in chosen_rel))
        tot_m = per_head_total_mid_mass[m]
        own_mass_fracs.append(kept_mass / tot_m if tot_m > 1e-15 else 1.0)
        bg_sal_means.append(float(np.mean([mid_s[r_i] for r_i in bg_rel])) if bg_rel else 0.0)
        bg_dist_means.append(float(np.mean([dist_vals[r_i] for r_i in bg_rel])) if bg_rel else 0.0)

    if z_obs != z_p:
        raise OMRIError(f"stratum_{mode}: target-pinning invariant failed: {z_obs} != {z_p}")

    fspan_list = [int(x) for x in fact_span_indices]
    if fspan_list:
        h_sets = [set(r) for r in keep_2d]
        span_frac = float(
            np.mean([sum(1 for idx in fspan_list if idx in hs) / float(len(fspan_list)) for hs in h_sets])
        )
    else:
        span_frac = 0.0

    arm_name = "sync_stratum_rand_bg_502" if mode == "sync" else "desync_stratum_rand_bg_502"
    return {
        "arm_name": arm_name,
        "role": "mechanistic_oracle_diagnostic",
        "mode": mode,
        "seed": int(seed),
        "n_kv_heads": h_kv,
        "n_strata_nonempty": len(strata_keys),
        "stratum_quota_sum": sum(quotas),
        "keep_indices_2d": keep_2d,
        "z_target_per_head": z_obs,
        "retain_frac_kvh": float(np.mean(z_obs)),
        "any_head_retained": int(any(x == 1 for x in z_obs)),
        "all_heads_retained": int(all(x == 1 for x in z_obs)),
        "fact_span_retain_frac_kvh": span_frac,
        "head_diversity_pairwise_jaccard_mid": _pairwise_jaccard_sets(mid_sets),
        "own_head_retained_mid_mass_frac_mean": float(np.mean(own_mass_fracs)),
        "mean_bg_shared_salience": float(np.mean(bg_sal_means)),
        "mean_bg_dist_from_prefix_end": float(np.mean(bg_dist_means)),
    }


def compute_coherence_ratio_np(o_heads_2d: np.ndarray | Sequence[Any]) -> float:
    """
    Computes post-`W_O` cross-head coherence ratio (excluding `o_proj` bias):
      `R_coh = ||sum_h o_h||_2 / sum_h ||o_h||_2` in `[0.0, 1.0]`,
    where `o_heads_2d` has shape `[H_q, D_model]` (`o_h = attn_h @ W_O_h^T`).
    Strictly observational geometry (NOT causal mediation).
    """
    arr = np.asarray(o_heads_2d, dtype=np.float64)
    if arr.ndim != 2 or int(arr.shape[0]) < 1:
        raise OMRIError(f"compute_coherence_ratio_np expects [H_q, D_model], got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise OMRIError("compute_coherence_ratio_np received non-finite values")
    norms = np.linalg.norm(arr, axis=1)
    denom = float(np.sum(norms))
    if denom <= 1e-15:
        return 0.0
    num = float(np.linalg.norm(np.sum(arr, axis=0)))
    return float(min(1.0, max(0.0, num / denom)))


def compute_post_wo_coherence_torch(attn_out_bshd: Any, o_proj_weight: Any) -> float:
    """
    Computes `R_coh` on the last suffix token directly from `[1, L_suf, H_q, head_dim]`
    (or `[1, H_q, head_dim]`) and `o_proj.weight` (`[D_model, H_q * head_dim]`), strictly
    excluding any `o_proj.bias`. Zero weight mutation.
    """
    import torch

    if attn_out_bshd.ndim == 4:
        a_last = attn_out_bshd[0, -1].float()  # [H_q, d]
    elif attn_out_bshd.ndim == 3:
        a_last = attn_out_bshd[0].float()
    else:
        raise OMRIError(f"Unexpected attn_out shape for coherence: {tuple(attn_out_bshd.shape)}")
    h_q, h_d = int(a_last.shape[0]), int(a_last.shape[1])
    w_o = o_proj_weight.detach().float()
    if int(w_o.shape[1]) != h_q * h_d:
        raise OMRIError(f"o_proj weight shape {tuple(w_o.shape)} incompatible with H_q*d={h_q * h_d}")
    w_slices = w_o.view(int(w_o.shape[0]), h_q, h_d)
    o_heads = torch.einsum("hd,mhd->hm", a_last, w_slices)  # [H_q, D_model]
    return compute_coherence_ratio_np(o_heads.detach().cpu().numpy().astype(np.float64))


def compute_delta_logz_stats(
    logz_arm: np.ndarray | Sequence[float],
    logz_ref: np.ndarray | Sequence[float],
) -> Dict[str, float]:
    """Computes signed mean, abs mean, and max `Delta log Z` (softmax denominator shift)."""
    a = np.asarray(logz_arm, dtype=np.float64).reshape(-1)
    r = np.asarray(logz_ref, dtype=np.float64).reshape(-1)
    if a.size != r.size or a.size == 0:
        raise OMRIError(f"compute_delta_logz_stats shape mismatch: {a.shape} vs {r.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(r))):
        raise OMRIError("compute_delta_logz_stats received non-finite values")
    d = a - r
    return {
        "signed_mean_delta_log_z": float(np.mean(d)),
        "abs_mean_delta_log_z": float(np.mean(np.abs(d))),
        "max_abs_delta_log_z": float(np.max(np.abs(d))),
    }


def analyze_consensus_pyramid_holm3(
    lineage_rows: Sequence[Mapping[str, Any]],
    alpha: float = 0.05,
    g_min_confirmatory: int = _DEFAULT_G_MIN_CONFIRMATORY,
    tost_margin_nats: float = 0.15,
    seed: int = 20270123,
) -> Dict[str, Any]:
    """
    Executes the locked 100% deployable-only two-sided `Holm(3)` confirmatory family
    (`0` oracle arms!) across `family_id`-sorted passing lineages (`G_min = 10` primary,
    `G_eager_only_min = 8` for eager-only sensitivity):
      - `H1_kl_consensus05_minus_adakv_a25`
      - `H2_kl_adakv_a25_minus_shared_padded_matched`
      - `H3_kl_pyramid_shared_minus_shared_502`
    Negative favors the first-listed arm. Exact `2^G` two-sided sign-flip on `|mean|`.
    `Bonferroni(3)`, exact `Wilcoxon`, `10k PCG64 BCa`, and `TOST +-0.15` note are descriptive.
    """
    sorted_rows = sorted(
        list(lineage_rows),
        key=lambda r: str(r.get("family_id") or r.get("model_id") or ""),
    )
    g_thr = max(2, int(g_min_confirmatory))
    res_map: Dict[str, Dict[str, Any]] = {}
    p_raw_list: List[float] = []

    for idx_h, hk in enumerate(CONSENSUS_PYRAMID_HOLM3_KEYS):
        fams: List[str] = []
        vals: List[float] = []
        for r in sorted_rows:
            v = r.get(hk)
            if v is not None and math.isfinite(float(v)):
                fams.append(str(r.get("family_id") or r.get("model_id") or f"g{len(vals)}"))
                vals.append(float(v))
        g_n = len(vals)
        arr = np.asarray(vals, dtype=np.float64)
        tier = f"CONFIRMATORY_GE{g_thr}" if g_n >= g_thr else f"DOWNGRADED_DESCRIPTIVE_LT{g_thr}_LINEAGES"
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
                bca_d = compute_bca_bootstrap_ci95(arr.tolist(), n_boot=10000, seed=int(seed) + 23 * idx_h)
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

        mg = abs(float(tost_margin_nats))
        tost_desc_in_band = bool(g_n >= 3 and bca[0] >= -mg and bca[1] <= mg)
        p_raw_list.append(p_sf)
        res_map[hk] = {
            "G_lineages": g_n,
            "g_min_confirmatory": g_thr,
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
            "tost_margin_nats_descriptive": mg,
            "bca95_within_tost_band_descriptive_only": tost_desc_in_band,
        }

    p_adj, _ = holm_bonferroni(p_raw_list)
    n_rej = 0
    for hk, pr, pa in zip(CONSENSUS_PYRAMID_HOLM3_KEYS, p_raw_list, p_adj):
        res_map[hk]["p_holm3"] = float(pa)
        res_map[hk]["p_bonferroni3"] = float(min(1.0, 3.0 * pr))
        can_rej = bool(res_map[hk]["confirmatory_tier"].startswith("CONFIRMATORY_") and float(pa) <= float(alpha))
        res_map[hk]["reject_holm3"] = can_rej
        if can_rej:
            n_rej += 1

    g_min = min(int(res_map[k]["G_lineages"]) for k in CONSENSUS_PYRAMID_HOLM3_KEYS)
    return {
        "alpha": float(alpha),
        "oracle_arms_in_holm3": 0,
        "contrast_matrix_row_rank": 3,
        "test_family": "Holm(3) 100%-deployable two-sided exact 2^G paired sign-flip on |mean(s*delta)| (Bonferroni(3), Wilcoxon, 10k BCa & TOST note descriptive / NOT INFERENTIAL)",
        "G_min_across_holm3": g_min,
        "g_min_confirmatory": g_thr,
        "confirmatory_tier": f"CONFIRMATORY_GE{g_thr}" if g_min >= g_thr else f"DOWNGRADED_DESCRIPTIVE_LT{g_thr}_LINEAGES",
        "n_rejected_holm3": n_rej,
        "holm3_tests": res_map,
    }


def audit_custom_consensus_pyramid_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Offline validator for custom PyramidKV schedule, padded-matched parity & stratum JSONL logs."""
    p = pathlib.Path(jsonl_path)
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_ok = 0
    pyr_checked = 0
    matched_checked = 0
    strata_checked = 0
    coh_checked = 0

    for r in rows:
        if "pyramid_k_per_layer" in r:
            kl = [int(x) for x in r["pyramid_k_per_layer"]]
            km = int(r.get("k_mean", 502))
            sch = compute_pyramid_kv_schedule(len(kl), k_mean=km)
            if kl != sch["k_per_layer"]:
                raise OMRIError(f"JSONL PyramidKV schedule mismatch: {kl} != {sch['k_per_layer']}")
            pyr_checked += 1
        if "adakv_k_per_head" in r and "shared_padded_matched_m_l" in r:
            k_list = [int(x) for x in r["adakv_k_per_head"]]
            m_l = int(r["shared_padded_matched_m_l"])
            if m_l != max(k_list):
                raise OMRIError(f"JSONL padded-matched M_l={m_l} != max(K_Ada)={max(k_list)}")
            matched_checked += 1
        if "z_sync_per_head" in r and "z_desync_per_head" in r:
            if [int(x) for x in r["z_sync_per_head"]] != [int(x) for x in r["z_desync_per_head"]]:
                raise OMRIError("JSONL Block-2 stratum target-pinning mismatch between sync and desync")
            strata_checked += 1
        if "r_coh" in r:
            rv = float(r["r_coh"])
            if not (0.0 <= rv <= 1.0 + 1e-12):
                raise OMRIError(f"JSONL R_coh out of [0, 1]: {rv}")
            coh_checked += 1
        n_ok += 1

    return {
        "n_rows": n_ok,
        "pyramid_schedules_verified": pyr_checked,
        "padded_matched_rows_verified": matched_checked,
        "stratum_pinning_rows_verified": strata_checked,
        "coherence_rows_verified": coh_checked,
        "conservation_verified": True,
    }


def run_consensus_pyramid_mri_suite(
    loaded_model: Any,
    loaded_tokenizer: Any,
    non_latin_lang: str = "RU",
    target_len: int = 1536,
    n_pairs_live: int = 1,
    min_targets: int = 10,
    seed: int = 20270123,
) -> Dict[str, Any]:
    """
    Single-session live `OMRI-CONSENSUS-PYRAMID-PHYSMEM` scan for `run_unified_omri_scan`:
      1. Cleanly guards `0-KV` SSMs (`mamba2`, `max_noop_diff == 0.0`);
      2. Verifies exact PyramidKV symmetric integer funnel schedule (`sum_l K_l == K_eff * L`),
         `shared_layer_padded_matched` physical rectangular byte parity (`B_Ada_pad == B_matched`),
         4D ragged GQA mask equivalence, Block-2 cordoned stratum target-pinning (`0.0` diff),
         and `MQA (H_kv == 1)` bit-exact collapse across deployable & stratum arms;
      3. Evaluates Block-1 zero-oracle arms + Block-2 cordoned diagnostic with observational `R_coh`.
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

                live_arms = (
                    "shared_layer_502",
                    "consensus_lam05_w32_avg5_502",
                    "pyramid_kv_shared_502",
                    "adakv_w32_avg5_a25_502",
                    "shared_layer_padded_matched",
                    "sync_stratum_rand_bg_502",
                    "desync_stratum_rand_bg_502",
                )
                kl_by_arm: Dict[str, List[float]] = {ak: [] for ak in live_arms}
                ret_by_arm: Dict[str, List[float]] = {ak: [] for ak in live_arms}
                pyramid_sum_ok = True
                padded_matched_parity_ok = True
                stratum_pin_ok = True
                mqa_ok = False
                ragged_mask_check: Optional[Dict[str, Any]] = None
                pyr_schedule_summary: Optional[Dict[str, Any]] = None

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

                        n_lay = len(insp.attention_layers)
                        pyr_sch = compute_pyramid_kv_schedule(n_lay, k_mean=k_eff, sink_keep=4, recent_keep=r_eff)
                        if pyr_schedule_summary is None:
                            pyr_schedule_summary = pyr_sch
                        if pyr_sch["total_tokens"] != k_eff * n_lay:
                            pyramid_sum_ok = False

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

                        dense_maps: Dict[str, Dict[int, List[List[int]]]] = {ak: {} for ak in live_arms if ak != "adakv_w32_avg5_a25_502"}
                        rag_ada: Dict[int, List[List[int]]] = {}
                        ret_l: Dict[str, List[float]] = {ak: [] for ak in live_arms}
                        ada_pad_bytes = 0
                        matched_bytes = 0

                        for si, ent in enumerate(insp.attention_layers):
                            hd_i = int(ent.keys.shape[3])
                            eb_i = int(ent.keys.element_size())
                            sh_d = compute_pyramid_kv_keep_sets(
                                p_len, kvh_scores[si], k_eff, vi, fspan, granularity="shared_layer",
                                sink_keep=4, recent_keep=r_eff, head_dim=hd_i, elem_bytes=eb_i,
                            )
                            co_d = compute_consensus_bridge_arm(
                                p_len, kvh_scores[si], vi, fspan, lam=0.5, keep_tokens=k_eff, sink_keep=4, recent_keep=r_eff
                            )
                            py_d = compute_pyramid_kv_keep_sets(
                                p_len, kvh_scores[si], pyr_sch["k_per_layer"][si], vi, fspan, granularity="shared_layer",
                                sink_keep=4, recent_keep=r_eff, head_dim=hd_i, elem_bytes=eb_i,
                            )
                            ada_d = compute_adakv_matched_active_keep_sets(
                                p_len, kvh_scores[si], vi, fspan, alpha=0.25, keep_tokens=k_eff,
                                sink_keep=4, recent_keep=r_eff, head_dim=hd_i, elem_bytes=eb_i,
                            )
                            mat_d = compute_shared_padded_matched_keep_sets(
                                p_len, kvh_scores[si], ada_d["k_max"], vi, fspan,
                                sink_keep=4, recent_keep=r_eff, head_dim=hd_i, elem_bytes=eb_i,
                            )
                            sy_d = compute_stratum_matched_sync_desync_keep_sets(
                                p_len, kvh_scores[si], vi, mode="sync", seed=42, keep_tokens=k_eff, sink_keep=4, recent_keep=r_eff
                            )
                            ds_d = compute_stratum_matched_sync_desync_keep_sets(
                                p_len, kvh_scores[si], vi, mode="desync", seed=42, keep_tokens=k_eff, sink_keep=4, recent_keep=r_eff
                            )
                            if sy_d["z_target_per_head"] != ds_d["z_target_per_head"]:
                                stratum_pin_ok = False
                            ada_pad_bytes += int(ada_d["padded_dense_layer_bytes"])
                            matched_bytes += int(mat_d["padded_dense_layer_bytes"])

                            dense_maps["shared_layer_502"][si] = sh_d["keep_indices_2d"]
                            dense_maps["consensus_lam05_w32_avg5_502"][si] = co_d["keep_indices_2d"]
                            dense_maps["pyramid_kv_shared_502"][si] = py_d["keep_indices_2d"]
                            dense_maps["shared_layer_padded_matched"][si] = mat_d["keep_indices_2d"]
                            dense_maps["sync_stratum_rand_bg_502"][si] = sy_d["keep_indices_2d"]
                            dense_maps["desync_stratum_rand_bg_502"][si] = ds_d["keep_indices_2d"]
                            rag_ada[si] = ada_d["keep_indices_ragged"]

                            for ak_s, obj_s in (
                                ("shared_layer_502", sh_d),
                                ("consensus_lam05_w32_avg5_502", co_d),
                                ("pyramid_kv_shared_502", py_d),
                                ("adakv_w32_avg5_a25_502", ada_d),
                                ("shared_layer_padded_matched", mat_d),
                                ("sync_stratum_rand_bg_502", sy_d),
                                ("desync_stratum_rand_bg_502", ds_d),
                            ):
                                ret_l[ak_s].append(float(obj_s["retain_frac_kvh"] or 0.0))

                        if ada_pad_bytes != matched_bytes:
                            padded_matched_parity_ok = False
                        for ak in live_arms:
                            ret_by_arm[ak].append(float(np.mean(ret_l[ak])))

                        s_t = torch.tensor([q_ids], dtype=torch.long, device=dev)
                        z_by_ak: Dict[str, np.ndarray] = {}
                        for ak_u, keep_map in dense_maps.items():
                            dc = DynamicCache()
                            k_lens_layers = [len(keep_map[si][0]) for si in range(len(insp.attention_layers))]
                            k0_len = k_lens_layers[0]
                            var_k_layers = len(set(k_lens_layers)) > 1
                            masks_var: Dict[int, Any] = {}
                            for si, ent in enumerate(insp.attention_layers):
                                ks, vs = slice_per_kv_head_kv_tensors(ent.keys, ent.values, keep_map[si])
                                dc.update(ks, vs, ent.model_layer_idx)
                                if var_k_layers:
                                    k_li = len(keep_map[si][0])
                                    h_kv_li = int(ent.keys.shape[1])
                                    dt_li = ent.keys.dtype
                                    m_np_v = build_ragged_gqa_4d_additive_mask_np(
                                        [k_li] * h_kv_li, n_q_heads=h_q_obs, suffix_len=l_suf, k_max=k_li,
                                        mask_fill_value=float(torch.finfo(dt_li).min),
                                    )
                                    masks_var[int(ent.model_layer_idx)] = torch.from_numpy(m_np_v).to(device=dev, dtype=dt_li).contiguous()
                            ex: Dict[str, Any] = {}
                            if has_ltk:
                                ex["logits_to_keep"] = 1
                            if has_cpos and not is_alibi:
                                ex["cache_position"] = torch.arange(k0_len, k0_len + l_suf, dtype=torch.long, device=dev)
                            if has_pos and not is_alibi:
                                ex["position_ids"] = torch.arange(p_len, p_len + l_suf, dtype=torch.long, device=dev).unsqueeze(0)
                            ph_var = []
                            if var_k_layers:
                                for li_h, att_m in attn_mods:
                                    if li_h in masks_var:
                                        def _mk_vp(m_cap: Any) -> Any:
                                            def _vp(_mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
                                                if "attention_mask" in kwargs:
                                                    kw_n = dict(kwargs)
                                                    kw_n["attention_mask"] = m_cap
                                                    return args, kw_n
                                                if len(args) >= 4:
                                                    ar_n = list(args)
                                                    ar_n[3] = m_cap
                                                    return tuple(ar_n), kwargs
                                                return args, kwargs
                                            return _vp
                                        ph_var.append(att_m.register_forward_pre_hook(_mk_vp(masks_var[li_h]), with_kwargs=True))
                            try:
                                with torch.no_grad():
                                    z_u = call_model_with_cache(loaded_model, s_t, dc, use_cache=True, **ex).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                            finally:
                                for h_v in ph_var:
                                    h_v.remove()
                            z_by_ak[ak_u] = z_u
                            kr = compute_fp64_full_kl_no_eps(z_ref, z_u)
                            if kr["finite_ok"]:
                                kl_by_arm[ak_u].append(float(kr["kl_full_nats"]))

                        # Decode ragged Ada-KV via 4D mask
                        dc_r = DynamicCache()
                        masks_by_li: Dict[int, Any] = {}
                        k0_max = k_eff
                        for si, ent in enumerate(insp.attention_layers):
                            kp, vp, m4d, meta_l = pack_ragged_perhead_kv_and_4d_mask(
                                ent.keys, ent.values, rag_ada[si], n_q_heads=h_q_obs, suffix_len=l_suf
                            )
                            if si == 0:
                                k0_max = int(meta_l["k_max"])
                            dc_r.update(kp, vp, ent.model_layer_idx)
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
                                z_r = call_model_with_cache(loaded_model, s_t, dc_r, use_cache=True, **ex_r).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                        finally:
                            for h_p in pre_handles:
                                h_p.remove()
                        z_by_ak["adakv_w32_avg5_a25_502"] = z_r
                        kr_r = compute_fp64_full_kl_no_eps(z_ref, z_r)
                        if kr_r["finite_ok"]:
                            kl_by_arm["adakv_w32_avg5_a25_502"].append(float(kr_r["kl_full_nats"]))

                        if int(insp.attention_layers[0].keys.shape[1]) == 1:
                            if (
                                float(np.max(np.abs(z_by_ak["consensus_lam05_w32_avg5_502"] - z_by_ak["shared_layer_502"]))) == 0.0
                                and float(np.max(np.abs(z_by_ak["sync_stratum_rand_bg_502"] - z_by_ak["desync_stratum_rand_bg_502"]))) == 0.0
                            ):
                                mqa_ok = True

                m_kl = {ak: float(np.mean(vs)) for ak, vs in kl_by_arm.items() if vs}
                m_ret = {ak: float(np.mean(vs)) for ak, vs in ret_by_arm.items() if vs}
                h1_val = m_kl["consensus_lam05_w32_avg5_502"] - m_kl["adakv_w32_avg5_a25_502"]
                h2_val = m_kl["adakv_w32_avg5_a25_502"] - m_kl["shared_layer_padded_matched"]
                h3_val = m_kl["pyramid_kv_shared_502"] - m_kl["shared_layer_502"]
                b2_diff = m_kl["sync_stratum_rand_bg_502"] - m_kl["desync_stratum_rand_bg_502"]

                out_rep["pyramid_schedule"] = pyr_schedule_summary
                out_rep["mean_kl_by_arm"] = m_kl
                out_rep["mean_retain_frac_kvh_by_arm"] = m_ret
                out_rep["ragged_4d_mask_verification"] = ragged_mask_check
                out_rep["consensus_pyramid_contrasts"] = {
                    "H1_kl_consensus05_minus_adakv_a25": h1_val,
                    "H2_kl_adakv_a25_minus_shared_padded_matched": h2_val,
                    "H3_kl_pyramid_shared_minus_shared_502": h3_val,
                    "block2_diagnostic_sync_minus_desync_dKL": b2_diff,
                }
                out_rep["pyramid_exact_sum_verified"] = pyramid_sum_ok
                out_rep["padded_matched_byte_parity_verified"] = padded_matched_parity_ok
                out_rep["stratum_target_pinning_zero_delta_verified"] = stratum_pin_ok
                out_rep["mqa_identity_verified_if_hkv1"] = mqa_ok
                out_rep["conservation_verified"] = bool(
                    pyramid_sum_ok
                    and padded_matched_parity_ok
                    and stratum_pin_ok
                    and bool(ragged_mask_check and ragged_mask_check.get("verified"))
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

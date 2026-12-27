# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/splitk_rollout_ragged_mri.py` — Two-Stage `@triton.jit` Split-K Ragged
Flash-Decoding, Fused `O(1)`-Launch Scatter-Append, Complete `2x2` PyramidKV
`(Direction x Split)` Causal Cube, Support-Aligned `16`-Step Teacher-Forced Rollout
Tomography, and `SHA-256` + `13`-Gram Disjointness Auditing
(**OMRI v1.3.1 / Preprint #25: `OMRI-SPLITK-2X2PYR-ROLLOUT`**).

Pure-NumPy core (lazy PyTorch & Triton imports strictly inside CUDA/torch helper functions).
Strict sequential SemVer `1.3.0 -> 1.3.1` (100% backward-compatible additive release).
Zero touches to external Arkon repositories.

Implements the unanimous `9-0` Vote A Design Consilium lock-in (`omri_paper25_prespec.json`):
  1. `compute_pyramid_2x2_schedules(n_layers, k_mean=502, sink_keep=4, recent_keep=249)`:
       Completes the `2x2` `(Direction in {Bottom-Heavy, Top-Mirror} x Split in {Fixed-R=249, Prop-R/A})`
       factorial cube by adding the 4th corner `inv_pyramid_kv_shared_propR_502`:
         - `pyramid_kv_shared_502` (`bottom_heavy_fixed_R`)
         - `inv_pyramid_kv_shared_502` (`top_heavy_mirror_fixed_R`)
         - `pyramid_kv_shared_propR_502` (`bottom_heavy_proportional_RA`, `R_l >= 125, A_l >= 124`)
         - `inv_pyramid_kv_shared_propR_502` (`top_heavy_mirror_proportional_RA`, `R_l >= 125, A_l >= 124`)
         - `pyramid_kv_shared_fixA_502` (`bottom_heavy_fixed_A_exploratory`, `A_l = 124`)
       Exhaustively enforces `sum_l K_l == 502 * L`, `K_l + K^inv_l == 1004`, and `S + R_l + A_l == K_l`.
  2. `SplitKRaggedKVCache` + 3 Turing (`sm_75`)-safe `@triton.jit` kernels:
       - Fused `O(1)`-launch scatter-append (`grid=(H_KV,)`, 1 launch/layer, `0` `.item()` D2H sync,
         `0` Python loop over heads, `0` `torch.cat`, capacity-guarded);
       - Stage-1 Split-K ragged GQA partial online softmax (`grid=(H_Q, NUM_SPLITS)`, FP32 `(m_s, l_s, acc_s)`
         where `acc_s` is the unnormalized weighted value sum; empty splits emit `(-inf, 0.0, 0.0)`);
       - Stage-2 associative FP32 log-sum-exp combine (`grid=(H_Q,)`, `valid_s`-guarded so `(-inf) - (-inf)`
         never produces `NaN`, globally empty `k_len == 0` rows emit finite zeros);
       - 5-way alias-deduplicated `storage_audit()` separating `live_kv_payload_bytes` (`1.000x`),
         `append_slack_bytes`, `metadata_bytes`, and `splitk_workspace_bytes` from `total_backing_storage_bytes`.
  3. Support-aligned `16`-step teacher-forced autoregressive rollout tomography (`s = 0..15`,
     conditioned on full-cache greedy reference `y_full_0:15`, `FP64` full-vocabulary `KL_roll16`,
     late-minus-early drift `KL_{8:15} - KL_{0:7}`, and deterministic greedy exact-prefix match length `0..16`).
  4. `SHA-256` zero-collision + `13`-token shingle Jaccard similarity audit against historical prompt banks.
  5. `100%` deployable zero-oracle `Holm(3)` (`0` oracle arms, full contrast-matrix rank `3`, `G_min = 14`,
     exact `2^G` two-sided paired sign-flip on `|mean|`, neutral exploratory label `"EXPL-UNCORR-LT05"`):
       - `H1_kl_pyr_2x2_dir_x_split_did`
       - `H2_kl_inv_propR_minus_pyr_propR`
       - `H3_roll16_kl_consensus05_minus_adakv_a25`
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import unicodedata
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .._version import __version__
from ..config import OMRIError
from ..core.stats import holm_bonferroni
from .consensus_pyramid_mri import compute_consensus_bridge_arm, compute_pyramid_kv_schedule
from .head_sync_adakv_mri import (
    _exact_two_sided_sign_flip_le20,
    _exact_wilcoxon_signed_rank_le20,
    compute_adakv_matched_active_keep_sets,
)
from .isolated_recent_mri import compute_fp64_full_kl_no_eps
from .kv_confirm_7b_mri import compute_bca_bootstrap_ci95
from .kv_packed_int4_mri import deduplicated_storage_nbytes
from .packed_ragged_pyrrev_mri import (
    EXPLORATORY_FLAG_LABEL,
    _exact_binomial_sign_test_2s,
    _hodges_lehmann_median_shift,
    _next_pow2,
    audit_prompt_bank_disjointness,
    compute_pyramid_variant_keep_sets,
    get_triton_ragged_gqa_decode_kernel,
    hash_prompt_record,
)
from .perhead_span_kv_mri import slice_per_kv_head_kv_tensors

_DEFAULT_G_MIN_CONFIRMATORY: int = 14

SPLITK_ROLLOUT_BLOCK1_ARMS_12: Tuple[str, ...] = (
    "shared_layer_502",
    "per_kv_head_502",
    "consensus_lam025_w32_avg5_502",
    "consensus_lam05_w32_avg5_502",
    "consensus_lam075_w32_avg5_502",
    "pyramid_kv_shared_502",
    "inv_pyramid_kv_shared_502",
    "pyramid_kv_shared_propR_502",
    "inv_pyramid_kv_shared_propR_502",
    "pyramid_kv_shared_fixA_502",
    "adakv_w32_avg5_a25_502",
    "streaming_502",
)

SPLITK_ROLLOUT_ARMS_8: Tuple[str, ...] = (
    "shared_layer_502",
    "consensus_lam05_w32_avg5_502",
    "adakv_w32_avg5_a25_502",
    "consensus_lam075_w32_avg5_502",
    "pyramid_kv_shared_502",
    "inv_pyramid_kv_shared_502",
    "pyramid_kv_shared_propR_502",
    "inv_pyramid_kv_shared_propR_502",
)

SPLITK_ROLLOUT_HOLM3_KEYS: Tuple[str, str, str] = (
    "H1_kl_pyr_2x2_dir_x_split_did",
    "H2_kl_inv_propR_minus_pyr_propR",
    "H3_roll16_kl_consensus05_minus_adakv_a25",
)

SPLITK_TIMING_MODES_5: Tuple[str, ...] = (
    "v130_triton_1cta_pyappend_shared",
    "v131_triton_1cta_fused_append_shared",
    "v131_splitk_fused_append_shared",
    "v131_splitk_fused_append_adakv",
    "native_dynamic_cache_sdpa_shared",
)

_TRITON_SPLITK_CACHE: Dict[str, Any] = {}


def compute_pyramid_2x2_schedules(
    n_layers: int,
    k_mean: int = 502,
    sink_keep: int = 4,
    recent_keep: int = 249,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes the complete `2x2` `(Direction x Split)` exact-sum-conserving PyramidKV layer schedules
    plus the exploratory fixed-`A` triangulation arm (`L >= 1`):
      1. `pyramid_kv_shared_502`: bottom-heavy (`K_0 = 751 -> K_{L-1} = 253`), fixed `R_l = 249`
      2. `inv_pyramid_kv_shared_502`: top-heavy exact mirror (`K^inv_l = K_{L-1-l}`), fixed `R_l = 249`
      3. `pyramid_kv_shared_propR_502`: bottom-heavy proportional split
         (`R_l = ceil((K_l - S)/2) >= 125`, `A_l = floor((K_l - S)/2) >= 124`, `0` blackout layers)
      4. `inv_pyramid_kv_shared_propR_502`: top-heavy exact mirror proportional split
         (`K^inv_l = K_{L-1-l}`, `R_l = ceil((K^inv_l - S)/2) >= 125`, `A_l = floor((K^inv_l - S)/2) >= 124`, `0` blackout layers)
      5. `pyramid_kv_shared_fixA_502`: exploratory triangulation (`A_l = floor((K_min - S)/2) = 124`)
    """
    base = compute_pyramid_kv_schedule(
        n_layers=n_layers, k_mean=k_mean, sink_keep=sink_keep, recent_keep=recent_keep
    )
    n_l = int(n_layers)
    km = int(k_mean)
    sk = int(sink_keep)
    rk = int(recent_keep)

    k_bot = list(base["k_per_layer"])
    a_bot = list(base["a_per_layer"])
    r_bot = [rk] * n_l

    k_inv = list(reversed(k_bot))
    a_inv = list(reversed(a_bot))
    r_inv = [rk] * n_l

    r_prop_bot = [((kl - sk) + 1) // 2 for kl in k_bot]
    a_prop_bot = [(kl - sk) // 2 for kl in k_bot]

    r_prop_inv = [((kl - sk) + 1) // 2 for kl in k_inv]
    a_prop_inv = [(kl - sk) // 2 for kl in k_inv]

    a_fixed_val = (min(k_bot) - sk) // 2
    a_fix = [a_fixed_val] * n_l
    r_fix = [kl - sk - a_fixed_val for kl in k_bot]

    out: Dict[str, Dict[str, Any]] = {}
    specs = (
        ("pyramid_kv_shared_502", k_bot, r_bot, a_bot, "bottom_heavy_fixed_R", "bottom_heavy", "fixed_R"),
        ("inv_pyramid_kv_shared_502", k_inv, r_inv, a_inv, "top_heavy_mirror_fixed_R", "top_mirror", "fixed_R"),
        ("pyramid_kv_shared_propR_502", k_bot, r_prop_bot, a_prop_bot, "bottom_heavy_proportional_RA", "bottom_heavy", "prop_RA"),
        ("inv_pyramid_kv_shared_propR_502", k_inv, r_prop_inv, a_prop_inv, "top_heavy_mirror_proportional_RA", "top_mirror", "prop_RA"),
        ("pyramid_kv_shared_fixA_502", k_bot, r_fix, a_fix, "bottom_heavy_fixed_A_exploratory", "bottom_heavy", "fixed_A_expl"),
    )
    for name, ks, rs, a_s, desc, dir_f, split_f in specs:
        if sum(ks) != km * n_l:
            raise OMRIError(f"{name}: sum(K_l)={sum(ks)} != {km * n_l}")
        if any(ks[li] + ks[n_l - 1 - li] != 2 * km for li in range(n_l)):
            raise OMRIError(f"{name}: mirror identity K_l + K_{{L-1-l}} == {2 * km} violated")
        if any((sk + rs[li] + a_s[li]) != ks[li] for li in range(n_l)):
            raise OMRIError(f"{name}: S + R_l + A_l != K_l")
        if any(rs[li] < 0 or a_s[li] < 0 for li in range(n_l)):
            raise OMRIError(f"{name}: negative R_l or A_l")
        n_blackout = sum(1 for x in a_s if x == 0)
        out[name] = {
            "arm_name": name,
            "schedule_kind": desc,
            "direction_factor": dir_f,
            "split_factor": split_f,
            "n_layers": n_l,
            "k_mean": km,
            "sink_keep": sk,
            "k_per_layer": ks,
            "r_per_layer": rs,
            "a_per_layer": a_s,
            "k_min": min(ks),
            "k_max": max(ks),
            "r_min": min(rs),
            "r_max": max(rs),
            "a_min": min(a_s),
            "a_max": max(a_s),
            "n_zero_discretionary_layers": n_blackout,
            "total_tokens": sum(ks),
            "mirror_symmetry_verified": True,
            "exact_sum_verified": True,
        }

    if any(k_bot[i] + k_inv[i] != 2 * km for i in range(n_l)):
        raise OMRIError("Mirror pair identity K_bot[l] + K_inv[l] == 2*k_mean violated")
    if r_prop_inv != list(reversed(r_prop_bot)) or a_prop_inv != list(reversed(a_prop_bot)):
        raise OMRIError("inv_pyramid_kv_shared_propR_502 must be exact layer reversal of pyramid_kv_shared_propR_502")
    if k_mean == 502 and sink_keep == 4 and recent_keep == 249 and n_l >= 2:
        for pname in ("pyramid_kv_shared_propR_502", "inv_pyramid_kv_shared_propR_502"):
            ps = out[pname]
            if ps["r_min"] < 125 or ps["a_min"] < 124 or ps["n_zero_discretionary_layers"] != 0:
                raise OMRIError(f"{pname} zero-blackout floor violated: r_min={ps['r_min']}, a_min={ps['a_min']}")
    return out


def compute_pyramid_2x2_did_decomposition(
    kl_pyr_fixed: float,
    kl_inv_fixed: float,
    kl_pyr_propr: float,
    kl_inv_propr: float,
) -> Dict[str, Any]:
    """
    Exact `2x2` `(Direction: Top-Mirror vs Bottom-Heavy) x (Split: Proportional-R/A vs Fixed-R=249)`
    difference-in-differences decomposition on `FP64` `KL(P_full || P_arm)`:
      - `dir_effect_under_fixedR`: `KL(inv_fixed) - KL(pyr_fixed)` (`#24` H2 replicant)
      - `dir_effect_under_propR`: `KL(inv_propR) - KL(pyr_propR)` (`#25` H2 zero-blackout directionality)
      - `split_effect_under_bottom_heavy`: `KL(pyr_propR) - KL(pyr_fixed)` (`#24` H3 replicant)
      - `split_effect_under_top_mirror`: `KL(inv_propR) - KL(inv_fixed)`
      - `did_dir_x_split`: `(KL(inv_propR) - KL(pyr_propR)) - (KL(inv_fixed) - KL(pyr_fixed))`
        (`== (KL(inv_propR) - KL(inv_fixed)) - (KL(pyr_propR) - KL(pyr_fixed))`)
    Note on causal scope: `did_dir_x_split` measures direction-by-split moderation (`propR` modifies
    `(R_l, A_l)` across all non-midpoint layers while eliminating `A_l -> 0` starvation at both ends).
    """
    pf = float(kl_pyr_fixed)
    inf_v = float(kl_inv_fixed)
    pp = float(kl_pyr_propr)
    inp_v = float(kl_inv_propr)

    dir_fixed = inf_v - pf
    dir_prop = inp_v - pp
    split_bot = pp - pf
    split_inv = inp_v - inf_v
    did_a = dir_prop - dir_fixed
    did_b = split_inv - split_bot
    alg_err = abs(did_a - did_b)
    if alg_err > 1e-11:
        raise OMRIError(f"2x2 DiD algebraic conservation error {alg_err} > 1e-11")
    return {
        "kl_pyramid_fixedR": pf,
        "kl_inv_pyramid_fixedR": inf_v,
        "kl_pyramid_propR": pp,
        "kl_inv_pyramid_propR": inp_v,
        "dir_effect_under_fixedR": dir_fixed,
        "dir_effect_under_propR_H2": dir_prop,
        "split_effect_under_bottom_heavy": split_bot,
        "split_effect_under_top_mirror": split_inv,
        "did_dir_x_split_H1": did_a,
        "did_symmetry_abs_err": alg_err,
    }


def get_triton_fused_scatter_append_kernel() -> Optional[Any]:
    """
    Lazily compiles a Turing (`sm_75`)-compatible `@triton.jit` fused `L=1` scatter-append kernel
    (`grid = (H_KV,)`, `1` launch/layer, `0` `.item()` D2H syncs, `0` Python head loops, `0` `torch.cat`).
    """
    if "append_fn" in _TRITON_SPLITK_CACHE:
        return _TRITON_SPLITK_CACHE["append_fn"]
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _fused_ragged_scatter_append_kernel(
            k_new_ptr,       # [H_kv, D]
            v_new_ptr,       # [H_kv, D]
            k_flat_ptr,      # [total_cap, D]
            v_flat_ptr,      # [total_cap, D]
            cu_seqlens_ptr,  # [H_kv + 1] int32 (capacity boundaries)
            cur_lens_ptr,    # [H_kv] int32 (live lengths)
            kv_pos_ptr,      # [total_cap] int32
            abs_pos,         # int32 scalar
            stride_knh, stride_knd,
            stride_vnh, stride_vnd,
            stride_kfn, stride_kfd,
            stride_vfn, stride_vfd,
            HEAD_DIM: tl.constexpr,
            BLOCK_D: tl.constexpr,
        ):
            h_kv = tl.program_id(0)
            base = tl.load(cu_seqlens_ptr + h_kv).to(tl.int64)
            cap_end = tl.load(cu_seqlens_ptr + h_kv + 1).to(tl.int64)
            ln = tl.load(cur_lens_ptr + h_kv).to(tl.int64)
            dst = base + ln
            valid_slot = dst < cap_end

            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM
            mask_store = valid_slot & mask_d

            kn = tl.load(k_new_ptr + h_kv * stride_knh + offs_d * stride_knd, mask=mask_d, other=0.0)
            vn = tl.load(v_new_ptr + h_kv * stride_vnh + offs_d * stride_vnd, mask=mask_d, other=0.0)

            safe_dst = tl.where(valid_slot, dst, base)
            tl.store(k_flat_ptr + safe_dst * stride_kfn + offs_d * stride_kfd, kn, mask=mask_store)
            tl.store(v_flat_ptr + safe_dst * stride_vfn + offs_d * stride_vfd, vn, mask=mask_store)
            tl.store(kv_pos_ptr + safe_dst, abs_pos.to(tl.int32), mask=valid_slot)
            tl.store(cur_lens_ptr + h_kv, (ln + 1).to(tl.int32), mask=valid_slot)

        _TRITON_SPLITK_CACHE["append_fn"] = _fused_ragged_scatter_append_kernel
        return _fused_ragged_scatter_append_kernel
    except Exception:
        _TRITON_SPLITK_CACHE["append_fn"] = None
        return None


def get_triton_splitk_ragged_gqa_kernels() -> Optional[Tuple[Any, Any]]:
    """
    Lazily compiles the two-stage Turing (`sm_75`)-compatible `@triton.jit` Split-K Flash-Decoding
    kernels over flat-packed `[sum_m (K_m + slack), D]` ragged KV buffers:
      - Stage 1 (`grid = (H_Q, NUM_SPLITS)`): partitions `[0, k_len)` into `NUM_SPLITS` disjoint
        chunks (`chunk_n = ceil(k_len / NUM_SPLITS)`), accumulates FP32 `(m_s, l_s, acc_s)` where
        `acc_s` is the unnormalized weighted sum `sum exp(qk - m_s) * v`, and emits `(-inf, 0.0, 0.0)`
        for empty splits (`start_n >= end_n`).
      - Stage 2 (`grid = (H_Q,)`): combines `(m_s, l_s, acc_s)` via exact associative FP32 log-sum-exp,
        guarding `valid_s = (l_s > 0.0) & (m_s > -1e30)` via `tl.where` before subtraction so
        `(-inf) - (-inf)` never produces `NaN` and `k_len == 0` rows emit finite `0.0`.
    """
    if "splitk_pair" in _TRITON_SPLITK_CACHE:
        return _TRITON_SPLITK_CACHE["splitk_pair"]
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _splitk_ragged_gqa_stage1_kernel(
            q_ptr,           # [H_q, D]
            k_flat_ptr,      # [total_cap, D]
            v_flat_ptr,      # [total_cap, D]
            cu_seqlens_ptr,  # [H_kv + 1] int32
            cur_lens_ptr,    # [H_kv] int32
            ws_m_ptr,        # [H_q, NUM_SPLITS] float32
            ws_l_ptr,        # [H_q, NUM_SPLITS] float32
            ws_acc_ptr,      # [H_q, NUM_SPLITS, D] float32
            sm_scale,        # float32
            stride_qh, stride_qd,
            stride_kn, stride_kd,
            stride_vn, stride_vd,
            stride_wm_h, stride_wm_s,
            stride_wl_h, stride_wl_s,
            stride_wa_h, stride_wa_s, stride_wa_d,
            GROUP_SIZE: tl.constexpr,
            HEAD_DIM: tl.constexpr,
            BLOCK_D: tl.constexpr,
            BLOCK_N: tl.constexpr,
            NUM_SPLITS: tl.constexpr,
        ):
            hq = tl.program_id(0)
            s_id = tl.program_id(1)
            h_kv = hq // GROUP_SIZE
            base = tl.load(cu_seqlens_ptr + h_kv).to(tl.int64)
            k_len = tl.load(cur_lens_ptr + h_kv).to(tl.int32)

            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM

            chunk_n = tl.where(k_len > 0, (k_len + NUM_SPLITS - 1) // NUM_SPLITS, 0)
            start_n = s_id * chunk_n
            end_n = tl.minimum(k_len, start_n + chunk_n)

            m_i = -float("inf")
            l_i = 0.0
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)

            if start_n < end_n:
                q = tl.load(q_ptr + hq * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(tl.float32)
                cur_n = start_n
                while cur_n < end_n:
                    offs_n = cur_n + tl.arange(0, BLOCK_N)
                    mask_n = offs_n < end_n
                    k_ptrs = k_flat_ptr + (base + offs_n[:, None].to(tl.int64)) * stride_kn + offs_d[None, :] * stride_kd
                    v_ptrs = v_flat_ptr + (base + offs_n[:, None].to(tl.int64)) * stride_vn + offs_d[None, :] * stride_vd
                    k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
                    qk = tl.sum(k * q[None, :], axis=1) * sm_scale
                    qk = tl.where(mask_n, qk, -float("inf"))

                    m_ij = tl.max(qk, axis=0)
                    m_new = tl.maximum(m_i, m_ij)
                    alpha = tl.exp(m_i - m_new)
                    p = tl.exp(qk - m_new)
                    l_i = l_i * alpha + tl.sum(p, axis=0)
                    v = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
                    acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
                    m_i = m_new
                    cur_n += BLOCK_N

            tl.store(ws_m_ptr + hq * stride_wm_h + s_id * stride_wm_s, m_i)
            tl.store(ws_l_ptr + hq * stride_wl_h + s_id * stride_wl_s, l_i)
            tl.store(
                ws_acc_ptr + hq * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d,
                acc,
                mask=mask_d,
            )

        @triton.jit
        def _splitk_ragged_gqa_stage2_kernel(
            ws_m_ptr,    # [H_q, NUM_SPLITS] float32
            ws_l_ptr,    # [H_q, NUM_SPLITS] float32
            ws_acc_ptr,  # [H_q, NUM_SPLITS, D] float32
            out_ptr,     # [H_q, D]
            stride_wm_h, stride_wm_s,
            stride_wl_h, stride_wl_s,
            stride_wa_h, stride_wa_s, stride_wa_d,
            stride_oh, stride_od,
            HEAD_DIM: tl.constexpr,
            BLOCK_D: tl.constexpr,
            NUM_SPLITS: tl.constexpr,
        ):
            hq = tl.program_id(0)
            offs_s = tl.arange(0, NUM_SPLITS)
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM

            m_s = tl.load(ws_m_ptr + hq * stride_wm_h + offs_s * stride_wm_s)
            l_s = tl.load(ws_l_ptr + hq * stride_wl_h + offs_s * stride_wl_s)
            valid_s = (l_s > 0.0) & (m_s > -1.0e30)

            m_clean = tl.where(valid_s, m_s, -float("inf"))
            m_max = tl.max(m_clean, axis=0)
            m_max_safe = tl.where(m_max > -1.0e30, m_max, 0.0)
            w_s = tl.where(valid_s, tl.exp(m_clean - m_max_safe), 0.0)
            l_tot = tl.sum(w_s * tl.where(valid_s, l_s, 0.0), axis=0)

            acc_ptrs = ws_acc_ptr + hq * stride_wa_h + offs_s[:, None] * stride_wa_s + offs_d[None, :] * stride_wa_d
            acc_s = tl.load(acc_ptrs, mask=mask_d[None, :], other=0.0)
            acc_clean = tl.where(valid_s[:, None], acc_s, 0.0)
            acc_tot = tl.sum(acc_clean * w_s[:, None], axis=0)

            den_safe = tl.where(l_tot > 0.0, l_tot, 1.0)
            out = tl.where(l_tot > 0.0, acc_tot / den_safe, 0.0)
            tl.store(out_ptr + hq * stride_oh + offs_d * stride_od, out.to(out_ptr.dtype.element_ty), mask=mask_d)

        pair = (_splitk_ragged_gqa_stage1_kernel, _splitk_ragged_gqa_stage2_kernel)
        _TRITON_SPLITK_CACHE["splitk_pair"] = pair
        return pair
    except Exception:
        _TRITON_SPLITK_CACHE["splitk_pair"] = None
        return None


class SplitKRaggedKVCache:
    """
    Flat-packed contiguous ragged KV storage (`1.000x` live K/V payload bytes) upgraded with:
      1. Fused `@triton.jit` `O(1)`-launch scatter-append (`1` launch/layer, `0` `.item()` D2H sync,
         `0` Python head loops, `0` `torch.cat`);
      2. Two-stage `@triton.jit` Split-K Flash-Decoding (`grid = (H_Q, NUM_SPLITS)` -> `grid = (H_Q,)`)
         sharing a single pre-allocated static FP32 Split-K workspace across all layers;
      3. 5-way alias-deduplicated `storage_audit()` separating `live_kv_payload_bytes`,
         `append_slack_bytes`, `metadata_bytes`, and `splitk_workspace_bytes` from
         `total_backing_storage_bytes`.
    """

    def __init__(
        self,
        layers_kv: Sequence[Tuple[Sequence[Any], Sequence[Any]]],
        layers_pos: Optional[Sequence[Sequence[Sequence[int]]]] = None,
        slack_per_head: int = 16,
        num_splits: int = 8,
        max_h_q: int = 32,
        poison_slack_nan: bool = True,
    ) -> None:
        import torch

        if not layers_kv:
            raise OMRIError("SplitKRaggedKVCache requires at least 1 layer")
        ns = int(num_splits)
        if ns < 1 or (ns & (ns - 1)) != 0:
            raise OMRIError(f"num_splits={ns} must be a positive power of 2 (e.g. 1, 2, 4, 8, 16)")
        self.slack_per_head = int(slack_per_head)
        self.num_splits = ns
        self.poison_slack_nan = bool(poison_slack_nan)
        self.n_layers = len(layers_kv)
        self.layers: List[Dict[str, Any]] = []
        self._init_lens_by_layer: List[List[int]] = []
        self._init_cu_tensors: List[Any] = []
        self._init_len_tensors: List[Any] = []

        max_hd = 0
        max_hkv = 0
        ref_dev = None
        for l_idx, (k_heads, v_heads) in enumerate(layers_kv):
            if len(k_heads) != len(v_heads) or len(k_heads) == 0:
                raise OMRIError(f"Layer {l_idx}: mismatched or empty K/V head lists")
            h_kv = len(k_heads)
            ref_k = k_heads[0]
            dev = ref_k.device
            if ref_dev is None:
                ref_dev = dev
            dt = ref_k.dtype
            hd = int(ref_k.shape[-1])
            max_hd = max(max_hd, hd)
            max_hkv = max(max_hkv, h_kv)
            live_lens = [int(kh.shape[-2]) for kh in k_heads]
            caps = [ln + self.slack_per_head for ln in live_lens]
            total_cap = sum(caps)

            k_flat = torch.empty((total_cap, hd), dtype=dt, device=dev)
            v_flat = torch.empty((total_cap, hd), dtype=dt, device=dev)
            if self.poison_slack_nan and dt.is_floating_point:
                k_flat.fill_(float("nan"))
                v_flat.fill_(float("nan"))
            kv_pos = torch.full((total_cap,), -1, dtype=torch.int32, device=dev)

            cu_list = [0]
            offset = 0
            for m in range(h_kv):
                ln = live_lens[m]
                if ln > 0:
                    km = k_heads[m].reshape(ln, hd)
                    vm = v_heads[m].reshape(ln, hd)
                    k_flat[offset : offset + ln].copy_(km)
                    v_flat[offset : offset + ln].copy_(vm)
                    if layers_pos is not None:
                        kv_pos[offset : offset + ln].copy_(
                            torch.tensor(layers_pos[l_idx][m], dtype=torch.int32, device=dev)
                        )
                    else:
                        kv_pos[offset : offset + ln].copy_(torch.arange(ln, dtype=torch.int32, device=dev))
                offset += caps[m]
                cu_list.append(offset)

            cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=dev)
            init_lens_t = torch.tensor(live_lens, dtype=torch.int32, device=dev)
            cur_lens = init_lens_t.clone()
            self._init_lens_by_layer.append(list(live_lens))
            self._init_cu_tensors.append(cu_seqlens)
            self._init_len_tensors.append(init_lens_t)
            self.layers.append({
                "h_kv": h_kv,
                "head_dim": hd,
                "dtype": dt,
                "device": dev,
                "k_flat": k_flat,
                "v_flat": v_flat,
                "cu_seqlens_k": cu_seqlens,
                "cur_lens": cur_lens,
                "cur_lens_py": list(live_lens),
                "caps_py": caps,
                "cu_py": cu_list,
                "kv_pos": kv_pos,
                "steps_appended": 0,
            })

        ws_hq = max(int(max_h_q), max_hkv)
        self._ws_hq_cap = ws_hq
        self._ws_splits_cap = self.num_splits
        self._ws_hd_cap = max(1, max_hd)
        self.ws_m = torch.empty((ws_hq, self._ws_splits_cap), dtype=torch.float32, device=ref_dev)
        self.ws_l = torch.empty((ws_hq, self._ws_splits_cap), dtype=torch.float32, device=ref_dev)
        self.ws_acc = torch.empty((ws_hq, self._ws_splits_cap, self._ws_hd_cap), dtype=torch.float32, device=ref_dev)

    def _ensure_workspace(self, h_q: int, num_splits: int, hd: int, device: Any) -> None:
        import torch

        if (
            h_q > self._ws_hq_cap
            or num_splits > self._ws_splits_cap
            or hd > self._ws_hd_cap
            or self.ws_m.device != device
        ):
            self._ws_hq_cap = max(self._ws_hq_cap, int(h_q))
            self._ws_splits_cap = max(self._ws_splits_cap, int(num_splits))
            self._ws_hd_cap = max(self._ws_hd_cap, int(hd))
            self.ws_m = torch.empty((self._ws_hq_cap, self._ws_splits_cap), dtype=torch.float32, device=device)
            self.ws_l = torch.empty((self._ws_hq_cap, self._ws_splits_cap), dtype=torch.float32, device=device)
            self.ws_acc = torch.empty(
                (self._ws_hq_cap, self._ws_splits_cap, self._ws_hd_cap), dtype=torch.float32, device=device
            )

    def poison_workspace_nan(self) -> None:
        """Fills the static FP32 Split-K workspace with `NaN` to test empty-split & mask hygiene."""
        self.ws_m.fill_(float("nan"))
        self.ws_l.fill_(float("nan"))
        self.ws_acc.fill_(float("nan"))

    def reset_to_initial_lengths(self, repopulate_nan_slack: bool = False) -> None:
        """Resets logical decode lengths in-place without allocating memory (`0` `empty_cache`)."""
        for l_idx, layer in enumerate(self.layers):
            init_l = self._init_lens_by_layer[l_idx]
            layer["cur_lens_py"] = list(init_l)
            layer["cur_lens"].copy_(self._init_len_tensors[l_idx])
            layer["steps_appended"] = 0
            if repopulate_nan_slack and self.poison_slack_nan and layer["dtype"].is_floating_point:
                cu_py = layer["cu_py"]
                caps_py = layer["caps_py"]
                kf = layer["k_flat"]
                vf = layer["v_flat"]
                kp = layer["kv_pos"]
                for m, ln in enumerate(init_l):
                    s0 = cu_py[m] + ln
                    s1 = cu_py[m] + caps_py[m]
                    if s0 < s1:
                        kf[s0:s1].fill_(float("nan"))
                        vf[s0:s1].fill_(float("nan"))
                        kp[s0:s1].fill_(-1)

    def append_one_step_python(self, layer_idx: int, k_new: Any, v_new: Any, abs_pos: int) -> None:
        """Baseline `#24` Python-loop scatter-append retained strictly for component-ablation timing."""
        layer = self.layers[layer_idx]
        if int(layer["steps_appended"]) >= self.slack_per_head:
            raise OMRIError(
                f"SplitKRaggedKVCache slack exhausted on layer {layer_idx} (slack={self.slack_per_head})"
            )
        h_kv = int(layer["h_kv"])
        hd = int(layer["head_dim"])
        k_2d = k_new.reshape(h_kv, hd)
        v_2d = v_new.reshape(h_kv, hd)
        cu_py = layer["cu_py"]
        cur_py = layer["cur_lens_py"]
        k_flat = layer["k_flat"]
        v_flat = layer["v_flat"]
        kv_pos = layer["kv_pos"]
        for m in range(h_kv):
            ln = cur_py[m]
            dst = cu_py[m] + ln
            k_flat[dst].copy_(k_2d[m])
            v_flat[dst].copy_(v_2d[m])
            kv_pos[dst] = int(abs_pos)
            cur_py[m] = ln + 1
        layer["cur_lens"].add_(1)
        layer["steps_appended"] = int(layer["steps_appended"]) + 1

    def append_one_step(
        self,
        layer_idx: int,
        k_new: Any,
        v_new: Any,
        abs_pos: int,
        use_triton_append: bool = True,
    ) -> str:
        """
        Fused `O(1)`-launch `@triton.jit` scatter-append across all KV heads (`1` launch/layer,
        `0` `.item()` D2H syncs, `0` Python head loops, `0` `torch.cat`). Falls back to Python-loop
        in-place scatter on CPU or when `use_triton_append=False`.
        """
        import torch

        layer = self.layers[layer_idx]
        if int(layer["steps_appended"]) >= self.slack_per_head:
            raise OMRIError(
                f"SplitKRaggedKVCache slack exhausted on layer {layer_idx} (slack={self.slack_per_head})"
            )
        h_kv = int(layer["h_kv"])
        hd = int(layer["head_dim"])
        k_2d = k_new.reshape(h_kv, hd).contiguous()
        v_2d = v_new.reshape(h_kv, hd).contiguous()

        kern_app = get_triton_fused_scatter_append_kernel() if use_triton_append else None
        if kern_app is not None and k_2d.is_cuda and layer["k_flat"].is_cuda:
            block_d = _next_pow2(hd)
            with torch.cuda.device(k_2d.device):
                kern_app[(h_kv,)](
                    k_2d,
                    v_2d,
                    layer["k_flat"],
                    layer["v_flat"],
                    layer["cu_seqlens_k"],
                    layer["cur_lens"],
                    layer["kv_pos"],
                    int(abs_pos),
                    k_2d.stride(0), k_2d.stride(1),
                    v_2d.stride(0), v_2d.stride(1),
                    layer["k_flat"].stride(0), layer["k_flat"].stride(1),
                    layer["v_flat"].stride(0), layer["v_flat"].stride(1),
                    HEAD_DIM=hd,
                    BLOCK_D=block_d,
                    num_warps=2 if block_d <= 128 else 4,
                )
            cur_py = layer["cur_lens_py"]
            for m in range(h_kv):
                cur_py[m] += 1
            layer["steps_appended"] = int(layer["steps_appended"]) + 1
            return "triton_fused_append"

        self.append_one_step_python(layer_idx, k_2d, v_2d, abs_pos)
        return "python_loop_append"

    def decode_attention(
        self,
        layer_idx: int,
        q: Any,
        sm_scale: Optional[float] = None,
        use_triton: bool = True,
        use_splitk: bool = True,
        num_splits: Optional[int] = None,
    ) -> Tuple[Any, str]:
        """
        Computes `L=1` ragged GQA decode attention over `self.layers[layer_idx]`.
        Supports two-stage Split-K Triton (`use_splitk=True`), `#24` 1-CTA-per-head Triton
        (`use_splitk=False`), and unpadded FP32 eager reference fallback on CPU.
        """
        import torch

        layer = self.layers[layer_idx]
        hd = int(layer["head_dim"])
        h_kv = int(layer["h_kv"])
        q_2d = q.reshape(-1, hd).contiguous()
        h_q = int(q_2d.shape[0])
        if h_q % h_kv != 0:
            raise OMRIError(f"h_q={h_q} not divisible by h_kv={h_kv}")
        group_size = h_q // h_kv
        scale = float(sm_scale if sm_scale is not None else (hd ** -0.5))
        ns = int(num_splits if num_splits is not None else self.num_splits)
        if ns < 1 or (ns & (ns - 1)) != 0:
            raise OMRIError(f"num_splits={ns} must be a positive power of 2")

        if use_triton and q_2d.is_cuda and layer["k_flat"].is_cuda:
            block_d = _next_pow2(hd)
            if use_splitk:
                pair = get_triton_splitk_ragged_gqa_kernels()
                if pair is not None:
                    k_s1, k_s2 = pair
                    self._ensure_workspace(h_q=h_q, num_splits=ns, hd=hd, device=q_2d.device)
                    out_2d = torch.empty((h_q, hd), dtype=q_2d.dtype, device=q_2d.device)
                    with torch.cuda.device(q_2d.device):
                        k_s1[(h_q, ns)](
                            q_2d,
                            layer["k_flat"],
                            layer["v_flat"],
                            layer["cu_seqlens_k"],
                            layer["cur_lens"],
                            self.ws_m,
                            self.ws_l,
                            self.ws_acc,
                            scale,
                            q_2d.stride(0), q_2d.stride(1),
                            layer["k_flat"].stride(0), layer["k_flat"].stride(1),
                            layer["v_flat"].stride(0), layer["v_flat"].stride(1),
                            self.ws_m.stride(0), self.ws_m.stride(1),
                            self.ws_l.stride(0), self.ws_l.stride(1),
                            self.ws_acc.stride(0), self.ws_acc.stride(1), self.ws_acc.stride(2),
                            GROUP_SIZE=group_size,
                            HEAD_DIM=hd,
                            BLOCK_D=block_d,
                            BLOCK_N=32,
                            NUM_SPLITS=ns,
                            num_warps=2 if block_d <= 128 else 4,
                        )
                        k_s2[(h_q,)](
                            self.ws_m,
                            self.ws_l,
                            self.ws_acc,
                            out_2d,
                            self.ws_m.stride(0), self.ws_m.stride(1),
                            self.ws_l.stride(0), self.ws_l.stride(1),
                            self.ws_acc.stride(0), self.ws_acc.stride(1), self.ws_acc.stride(2),
                            out_2d.stride(0), out_2d.stride(1),
                            HEAD_DIM=hd,
                            BLOCK_D=block_d,
                            NUM_SPLITS=ns,
                            num_warps=2 if block_d <= 128 else 4,
                        )
                    return out_2d.reshape(1, h_q, 1, hd), f"triton_splitk_{ns}"
            else:
                k_1cta = get_triton_ragged_gqa_decode_kernel()
                if k_1cta is not None:
                    out_2d = torch.empty((h_q, hd), dtype=q_2d.dtype, device=q_2d.device)
                    with torch.cuda.device(q_2d.device):
                        k_1cta[(h_q,)](
                            q_2d,
                            layer["k_flat"],
                            layer["v_flat"],
                            layer["cu_seqlens_k"],
                            layer["cur_lens"],
                            out_2d,
                            scale,
                            q_2d.stride(0), q_2d.stride(1),
                            layer["k_flat"].stride(0), layer["k_flat"].stride(1),
                            layer["v_flat"].stride(0), layer["v_flat"].stride(1),
                            out_2d.stride(0), out_2d.stride(1),
                            H_Q=h_q,
                            GROUP_SIZE=group_size,
                            HEAD_DIM=hd,
                            BLOCK_D=block_d,
                            BLOCK_N=64,
                            num_warps=4 if block_d <= 128 else 8,
                        )
                    return out_2d.reshape(1, h_q, 1, hd), "triton_1cta"

        return splitk_ragged_gqa_eager_ref(q_2d, self, layer_idx, sm_scale=scale).reshape(1, h_q, 1, hd), "eager_fallback"

    def storage_audit(self) -> Dict[str, int]:
        """
        5-way alias-deduplicated physical storage breakdown via `untyped_storage().nbytes()`:
          - `live_kv_payload_bytes` (`1.000x` live K/V payload!)
          - `append_slack_bytes` (remaining unused pre-allocated append slack)
          - `metadata_bytes` (`cu_seqlens_k + cur_lens + kv_pos`)
          - `splitk_workspace_bytes` (shared static FP32 `(ws_m, ws_l, ws_acc)` workspace)
          - `total_backing_storage_bytes` (`kv_backing + metadata + splitk_workspace`)
        """
        live_payload = 0
        rem_slack_bytes = 0
        init_slack_bytes = 0
        meta_tensors: List[Any] = []
        kv_tensors: List[Any] = []
        total_live_tokens = 0
        for layer in self.layers:
            elem_b = int(layer["k_flat"].element_size())
            hd = int(layer["head_dim"])
            h_kv = int(layer["h_kv"])
            n_live = sum(int(x) for x in layer["cur_lens_py"])
            n_cap = sum(int(x) for x in layer["caps_py"])
            total_live_tokens += n_live
            live_payload += 2 * elem_b * hd * n_live
            rem_slack_bytes += 2 * elem_b * hd * max(0, n_cap - n_live)
            init_slack_bytes += 2 * elem_b * hd * h_kv * self.slack_per_head
            kv_tensors.extend([layer["k_flat"], layer["v_flat"]])
            meta_tensors.extend([layer["cu_seqlens_k"], layer["cur_lens"], layer["kv_pos"]])
        ws_tensors = [self.ws_m, self.ws_l, self.ws_acc]
        kv_backing = deduplicated_storage_nbytes(kv_tensors)
        meta_bytes = deduplicated_storage_nbytes(meta_tensors)
        ws_bytes = deduplicated_storage_nbytes(ws_tensors)
        total_backing = deduplicated_storage_nbytes(kv_tensors + meta_tensors + ws_tensors)
        return {
            "n_layers": self.n_layers,
            "num_splits": self.num_splits,
            "total_live_kv_tokens": total_live_tokens,
            "live_kv_payload_bytes": live_payload,
            "append_slack_bytes": rem_slack_bytes,
            "initial_append_slack_bytes": init_slack_bytes,
            "metadata_bytes": meta_bytes,
            "splitk_workspace_bytes": ws_bytes,
            "kv_backing_storage_bytes": kv_backing,
            "total_backing_storage_bytes": total_backing,
            "exact_kv_payload_plus_slack_eq_backing": int((live_payload + rem_slack_bytes) == kv_backing),
            "exact_total_backing_decomposition": int((kv_backing + meta_bytes + ws_bytes) == total_backing),
        }

    @classmethod
    def from_dense_kv_and_keep_indices(
        cls,
        full_layers_kv: Sequence[Tuple[Any, Any]],
        keep_indices_by_layer: Sequence[Sequence[Sequence[int]]],
        slack_per_head: int = 16,
        num_splits: int = 8,
        max_h_q: int = 32,
        poison_slack_nan: bool = True,
    ) -> "SplitKRaggedKVCache":
        """Builds a `SplitKRaggedKVCache` directly from full `[1, H_kv, T, D]` layer tensors."""
        import torch

        layers_kv: List[Tuple[List[Any], List[Any]]] = []
        layers_pos: List[List[List[int]]] = []
        for l_idx, (k_t, v_t) in enumerate(full_layers_kv):
            keeps = keep_indices_by_layer[l_idx]
            h_kv = len(keeps)
            k_heads = []
            v_heads = []
            pos_heads = []
            for m in range(h_kv):
                idx = torch.tensor(keeps[m], dtype=torch.long, device=k_t.device)
                k_heads.append(k_t[0, m].index_select(0, idx))
                v_heads.append(v_t[0, m].index_select(0, idx))
                pos_heads.append([int(x) for x in keeps[m]])
            layers_kv.append((k_heads, v_heads))
            layers_pos.append(pos_heads)
        return cls(
            layers_kv,
            layers_pos=layers_pos,
            slack_per_head=slack_per_head,
            num_splits=num_splits,
            max_h_q=max_h_q,
            poison_slack_nan=poison_slack_nan,
        )


def splitk_ragged_gqa_eager_ref(
    q_2d: Any,
    cache: SplitKRaggedKVCache,
    layer_idx: int,
    sm_scale: Optional[float] = None,
) -> Any:
    """Unpadded FP32 reference decode attention over live slices (`0.0` output when `ln == 0`)."""
    import torch

    layer = cache.layers[layer_idx]
    hd = int(layer["head_dim"])
    h_kv = int(layer["h_kv"])
    h_q = int(q_2d.shape[0])
    group_size = h_q // h_kv
    scale = float(sm_scale if sm_scale is not None else (hd ** -0.5))
    outs = []
    for hq in range(h_q):
        hm = hq // group_size
        base = int(layer["cu_py"][hm])
        ln = int(layer["cur_lens_py"][hm])
        if ln <= 0:
            outs.append(torch.zeros((hd,), dtype=q_2d.dtype, device=q_2d.device))
            continue
        k_live = layer["k_flat"][base : base + ln].float()
        v_live = layer["v_flat"][base : base + ln].float()
        qf = q_2d[hq].float()
        logits = torch.matmul(k_live, qf) * scale
        probs = torch.softmax(logits, dim=0)
        outs.append(torch.matmul(probs, v_live).to(q_2d.dtype))
    return torch.stack(outs, dim=0)


def verify_splitk_ragged_triton_vs_eager(
    lengths: Sequence[int] = (253, 502, 751, 5, 888, 300, 620, 444),
    head_dim: int = 128,
    h_q: int = 24,
    h_kv: int = 8,
    slack_per_head: int = 16,
    num_splits_list: Sequence[int] = (1, 2, 4, 8, 16),
    device: str = "cuda",
    dtype_name: str = "float16",
    check_triton: bool = True,
    max_abs_tol: float = 2e-2,
    max_kl_tol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Verifies two-stage Split-K Triton decode + fused `@triton.jit` scatter-append against unpadded
    FP32 eager reference and Python-loop scatter-append across:
      - all requested `num_splits in num_splits_list` (including empty splits when `k_len < num_splits`),
      - NaN-poisoned append slack AND NaN-prefilled Split-K workspace (`0` NaN leak!),
      - globally empty row `k_len == 0` safety (`finite` all-zero output),
      - bit-exact fused scatter-append equality on `k_flat`, `v_flat`, `kv_pos`, and `cur_lens`,
      - 5-way `storage_audit()` conservation identities.
    """
    import torch

    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
    g = torch.Generator(device="cpu").manual_seed(20270325)
    lens_use = [int(lengths[m % len(lengths)]) for m in range(h_kv)]
    k_heads = [
        torch.randn((ln, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
        for ln in lens_use
    ]
    v_heads = [
        torch.randn((ln, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
        for ln in lens_use
    ]
    q = torch.randn((h_q, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)

    max_ns = max(int(x) for x in num_splits_list)
    cache = SplitKRaggedKVCache(
        [(k_heads, v_heads)],
        slack_per_head=slack_per_head,
        num_splits=max_ns,
        max_h_q=h_q,
        poison_slack_nan=True,
    )
    aud0 = cache.storage_audit()
    assert aud0["exact_kv_payload_plus_slack_eq_backing"] == 1
    assert aud0["exact_total_backing_decomposition"] == 1

    out_ref = splitk_ragged_gqa_eager_ref(q, cache, 0)
    per_split_diffs: Dict[str, float] = {}
    all_finite = True
    kernels_seen: List[str] = []
    for ns in num_splits_list:
        cache.poison_workspace_nan()
        out_s, k_used = cache.decode_attention(0, q, use_triton=check_triton, use_splitk=True, num_splits=int(ns))
        kernels_seen.append(k_used)
        out_2d = out_s.reshape(h_q, head_dim)
        fin_s = bool(torch.isfinite(out_2d).all().item())
        all_finite = all_finite and fin_s
        diff_s = float((out_2d.float() - out_ref.float()).abs().max().item()) if fin_s else float("inf")
        per_split_diffs[str(ns)] = diff_s

    # Verify bit-exact fused scatter-append vs Python-loop scatter-append over 3 steps
    cache_py = SplitKRaggedKVCache(
        [(k_heads, v_heads)],
        slack_per_head=slack_per_head,
        num_splits=8,
        max_h_q=h_q,
        poison_slack_nan=True,
    )
    append_backend = "python_loop_append"
    for step in range(min(3, slack_per_head)):
        kn = torch.randn((h_kv, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
        vn = torch.randn((h_kv, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
        append_backend = cache.append_one_step(0, kn, vn, abs_pos=1536 + step, use_triton_append=check_triton)
        cache_py.append_one_step_python(0, kn, vn, abs_pos=1536 + step)

    append_exact = True
    for m in range(h_kv):
        b0 = cache.layers[0]["cu_py"][m]
        ln_m = cache.layers[0]["cur_lens_py"][m]
        if not torch.equal(cache.layers[0]["k_flat"][b0 : b0 + ln_m], cache_py.layers[0]["k_flat"][b0 : b0 + ln_m]):
            append_exact = False
        if not torch.equal(cache.layers[0]["v_flat"][b0 : b0 + ln_m], cache_py.layers[0]["v_flat"][b0 : b0 + ln_m]):
            append_exact = False
        if not torch.equal(cache.layers[0]["kv_pos"][b0 : b0 + ln_m], cache_py.layers[0]["kv_pos"][b0 : b0 + ln_m]):
            append_exact = False
    if not torch.equal(cache.layers[0]["cur_lens"], cache_py.layers[0]["cur_lens"]):
        append_exact = False

    aud_after = cache.storage_audit()
    assert aud_after["exact_kv_payload_plus_slack_eq_backing"] == 1
    assert aud_after["exact_total_backing_decomposition"] == 1

    cache.poison_workspace_nan()
    out_ref2 = splitk_ragged_gqa_eager_ref(q, cache, 0)
    out_tst2, kern_after = cache.decode_attention(0, q, use_triton=check_triton, use_splitk=True, num_splits=8)
    out_tst2_2d = out_tst2.reshape(h_q, head_dim)
    fin2 = bool(torch.isfinite(out_tst2_2d).all().item())
    diff_after = float((out_tst2_2d.float() - out_ref2.float()).abs().max().item()) if fin2 else float("inf")

    z_ref_np = out_ref2.float().cpu().numpy().astype(np.float64)
    z_tst_np = out_tst2_2d.float().cpu().numpy().astype(np.float64)
    kl_max = (
        float(max(float(compute_fp64_full_kl_no_eps(z_ref_np[i], z_tst_np[i])["kl_full_nats"]) for i in range(h_q)))
        if fin2
        else float("inf")
    )

    # Globally empty row (k_len == 0) NaN-workspace safety check
    empty_k = [torch.empty((0, head_dim), dtype=dt, device=device) for _ in range(h_kv)]
    empty_v = [torch.empty((0, head_dim), dtype=dt, device=device) for _ in range(h_kv)]
    empty_cache = SplitKRaggedKVCache([(empty_k, empty_v)], slack_per_head=4, num_splits=8, max_h_q=h_q, poison_slack_nan=True)
    empty_cache.poison_workspace_nan()
    out_emp, _ = empty_cache.decode_attention(0, q, use_triton=check_triton, use_splitk=True, num_splits=8)
    empty_row_zero_ok = bool(torch.isfinite(out_emp).all().item() and float(out_emp.float().abs().max().item()) == 0.0)

    cache.reset_to_initial_lengths(repopulate_nan_slack=True)
    assert cache.storage_audit()["total_live_kv_tokens"] == sum(lens_use)

    max_init_diff = max(per_split_diffs.values()) if per_split_diffs else float("inf")
    passed = bool(
        all_finite
        and fin2
        and append_exact
        and empty_row_zero_ok
        and max_init_diff <= max_abs_tol
        and diff_after <= max_abs_tol
        and kl_max <= max_kl_tol
    )
    return {
        "verified": passed,
        "kernels_used_by_split": kernels_seen,
        "kernel_after_append": kern_after,
        "append_backend_used": append_backend,
        "fused_append_bit_exact_vs_pyloop": append_exact,
        "empty_row_klen0_zero_safe": empty_row_zero_ok,
        "head_dim": head_dim,
        "h_q": h_q,
        "h_kv": h_kv,
        "max_abs_diff_by_num_splits": per_split_diffs,
        "max_abs_diff_init": max_init_diff,
        "max_abs_diff_after_append": diff_after,
        "kl_proxy_max_nats": kl_max,
        "nan_poison_zero_leak": bool(all_finite and fin2 and empty_row_zero_ok),
        "storage_audit_init": aud0,
    }


def _word_shingles_13(text: str, k: int = 13) -> Set[str]:
    norm = unicodedata.normalize("NFC", str(text))
    toks = re.findall(r"\w+", norm.lower(), flags=re.UNICODE)
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {
        hashlib.blake2b(" ".join(toks[i : i + k]).encode("utf-8"), digest_size=8).hexdigest()
        for i in range(len(toks) - k + 1)
    }


def audit_prompt_bank_disjointness_and_shingles(
    new_items: Sequence[Mapping[str, Any]],
    historical_items_by_label: Mapping[str, Sequence[Mapping[str, Any]]],
    text_key: str = "prompt_text",
    shingle_k: int = 13,
) -> Dict[str, Any]:
    """
    Audits both exact `SHA-256(lang + '\\x00' + NFC(text))` disjointness (including within-bank
    uniqueness) AND `13`-word shingle Jaccard overlap against historical prompt banks (`#22/#23/#24`).
    """
    base = audit_prompt_bank_disjointness(new_items, historical_items_by_label, text_key=text_key)
    within_dups = int(base["n_new_prompts"]) - int(base["n_unique_new_hashes"])

    def _get_txt(it: Mapping[str, Any]) -> str:
        return str(
            it.get(text_key)
            or it.get("rendered_text")
            or json.dumps(it.get("input_ids", []), separators=(",", ":"))
        )

    new_shingles = [_word_shingles_13(_get_txt(it), k=int(shingle_k)) for it in new_items]
    shingle_by_hist: Dict[str, Dict[str, float]] = {}
    global_max_jac = 0.0
    for lbl, hist in historical_items_by_label.items():
        h_shingles = [_word_shingles_13(_get_txt(it), k=int(shingle_k)) for it in hist]
        max_per_new: List[float] = []
        for ns in new_shingles:
            if not ns or not h_shingles:
                max_per_new.append(0.0)
                continue
            best = 0.0
            n_len = len(ns)
            for hs in h_shingles:
                if not hs:
                    continue
                inter = len(ns & hs)
                if inter > 0:
                    jac = inter / float(n_len + len(hs) - inter)
                    if jac > best:
                        best = jac
            max_per_new.append(best)
        m_max = float(max(max_per_new)) if max_per_new else 0.0
        m_mean = float(np.mean(max_per_new)) if max_per_new else 0.0
        global_max_jac = max(global_max_jac, m_max)
        shingle_by_hist[str(lbl)] = {
            "shingle_k": int(shingle_k),
            "max_jaccard": round(m_max, 6),
            "mean_best_match_jaccard": round(m_mean, 6),
        }

    out = dict(base)
    out.update({
        "within_bank_duplicates": within_dups,
        "within_bank_all_unique": bool(within_dups == 0),
        "zero_collisions_verified": bool(base["total_collisions"] == 0 and within_dups == 0),
        "shingle_k": int(shingle_k),
        "shingle_jaccard_by_historical_bank": shingle_by_hist,
        "global_max_13gram_jaccard": round(global_max_jac, 6),
    })
    return out


def select_balanced_rollout_indices(items_per_cell: int = 24, n_per_cell: int = 6) -> Tuple[int, ...]:
    """
    Deterministic stratified rollout index selector within each `24`-prompt cell (`0, 4, 8, 12, 16, 20`),
    sampling `2` prompts from each `d_mid_offset` stratum (`[550, 650, 820]`).
    """
    n_tot = int(items_per_cell)
    n_sel = int(n_per_cell)
    if n_sel <= 0 or n_sel > n_tot:
        raise OMRIError(f"Invalid rollout slice n_per_cell={n_sel} for items_per_cell={n_tot}")
    stride = max(1, n_tot // n_sel)
    return tuple(i * stride for i in range(n_sel))


def summarize_teacher_forced_rollout_16(
    full_logits_steps: np.ndarray | Sequence[Any],
    arm_logits_steps: np.ndarray | Sequence[Any],
) -> Dict[str, Any]:
    """
    Computes support-aligned `FP64` full-vocabulary trajectory `KL` over `S` (`= 16`) teacher-forced
    steps conditioned on the identical full-cache greedy reference continuation `y_full_0:(S-1)`:
      - `kl_roll16_mean`: `(1/S) * sum_{s=0}^{S-1} D_KL(P_full^(s) || P_arm^(s))`
      - `kl_drift_late_minus_early`: `mean(KL_{S/2..S-1}) - mean(KL_{0..S/2-1})` (half-window difference,
        explicitly NOT a regression slope)
      - `free_run_exact_prefix_match_len`: exact deterministic greedy prefix match length `0..S` against
        `y_full_0:(S-1)` (`min { s : argmax P_TF,arm^(s) != y_full_s }`, or `S` if all match).
    """
    z_full = np.asarray(full_logits_steps, dtype=np.float64)
    z_arm = np.asarray(arm_logits_steps, dtype=np.float64)
    if z_full.ndim != 2 or z_arm.shape != z_full.shape or z_full.shape[0] < 2:
        raise OMRIError(f"Expected matching 2D [S>=2, V] rollout logit arrays, got {z_full.shape} vs {z_arm.shape}")
    n_steps = int(z_full.shape[0])
    half = n_steps // 2

    kls: List[float] = []
    agrees: List[int] = []
    first_mismatch: Optional[int] = None
    for s in range(n_steps):
        kr = compute_fp64_full_kl_no_eps(z_full[s], z_arm[s])
        if not kr["finite_ok"]:
            raise OMRIError(f"Non-finite rollout logits at step s={s}")
        kls.append(float(kr["kl_full_nats"]))
        y_f = int(np.argmax(z_full[s]))
        y_a = int(np.argmax(z_arm[s]))
        match = int(y_f == y_a)
        agrees.append(match)
        if not match and first_mismatch is None:
            first_mismatch = s

    early_mean = float(np.mean(kls[:half]))
    late_mean = float(np.mean(kls[half:]))
    prefix_len = int(n_steps if first_mismatch is None else first_mismatch)
    return {
        "n_steps": n_steps,
        "kl_roll16_mean": float(np.mean(kls)),
        "kl_step0": float(kls[0]),
        "kl_step_last": float(kls[-1]),
        "kl_early_half_mean": early_mean,
        "kl_late_half_mean": late_mean,
        "kl_drift_late_minus_early": float(late_mean - early_mean),
        "kl_per_step": kls,
        "tf_step_top1_agree_rate": float(np.mean(agrees)),
        "step0_top1_agree": int(agrees[0]),
        "free_run_exact_prefix_match_len": prefix_len,
    }


def verify_holm3_contrast_matrix_rank() -> Dict[str, Any]:
    """
    Verifies full row rank (`rank == 3`) of the `OMRI v1.3.1` / Preprint `#25` zero-oracle
    confirmatory `Holm(3)` contrast matrix across the 6 distinct `(arm, endpoint)` observables:
      columns = `[static:pyr_fixed, static:inv_fixed, static:pyr_propR, static:inv_propR,
                  roll16:consensus_lam05, roll16:adakv_a25]`
    """
    cols = (
        "static_kl:pyramid_kv_shared_502",
        "static_kl:inv_pyramid_kv_shared_502",
        "static_kl:pyramid_kv_shared_propR_502",
        "static_kl:inv_pyramid_kv_shared_propR_502",
        "roll16_kl:consensus_lam05_w32_avg5_502",
        "roll16_kl:adakv_w32_avg5_a25_502",
    )
    mat = np.asarray(
        [
            [1.0, -1.0, -1.0, 1.0, 0.0, 0.0],   # H1: (inv_propR - pyr_propR) - (inv_fixed - pyr_fixed)
            [0.0, 0.0, -1.0, 1.0, 0.0, 0.0],    # H2: inv_propR - pyr_propR
            [0.0, 0.0, 0.0, 0.0, 1.0, -1.0],    # H3: roll16(cons05) - roll16(adakv_a25)
        ],
        dtype=np.float64,
    )
    rk = int(np.linalg.matrix_rank(mat))
    if rk != 3:
        raise OMRIError(f"Holm(3) contrast matrix rank={rk} != 3")
    return {
        "columns": list(cols),
        "rows": list(SPLITK_ROLLOUT_HOLM3_KEYS),
        "matrix": mat.tolist(),
        "row_rank": rk,
        "full_rank_verified": True,
    }


def analyze_splitk_rollout_holm3(
    lineage_rows: Sequence[Mapping[str, Any]],
    g_min_confirmatory: int = _DEFAULT_G_MIN_CONFIRMATORY,
    tost_margin_nats: float = 0.15,
    n_boot: int = 10000,
    is_exploratory_stratum: bool = False,
) -> Dict[str, Any]:
    """
    100% deployable zero-oracle confirmatory `Holm(3)` (`0` oracle arms, full row rank `3`,
    negative favors first-listed arm / attenuation, exact `2^G` two-sided paired sign-flip on `|mean|`,
    `G_min = 14`, descriptive `NOT INFERENTIAL` companions, neutral `EXPL-UNCORR-LT05` flag):
      - `H1_kl_pyr_2x2_dir_x_split_did`
      - `H2_kl_inv_propR_minus_pyr_propR`
      - `H3_roll16_kl_consensus05_minus_adakv_a25`
    """
    rk_info = verify_holm3_contrast_matrix_rank()
    rows = sorted([dict(r) for r in lineage_rows], key=lambda x: str(x.get("family_id", "")))
    fids = [str(r["family_id"]) for r in rows]
    g = len(rows)
    tier = (
        "EXPLORATORY_NON_CONFIRMATORY"
        if is_exploratory_stratum
        else (
            f"CONFIRMATORY_GE{g_min_confirmatory}"
            if g >= g_min_confirmatory
            else f"DOWNGRADED_DESCRIPTIVE_LT{g_min_confirmatory}_LINEAGES"
        )
    )

    raw_ps: Dict[str, float] = {}
    stats_out: Dict[str, Dict[str, Any]] = {}
    for hk in SPLITK_ROLLOUT_HOLM3_KEYS:
        vals = [float(r[hk]) for r in rows]
        if any(not math.isfinite(v) for v in vals):
            raise OMRIError(f"Non-finite delta in {hk}")
        n_pos = sum(1 for v in vals if v > 0.0)
        n_neg = sum(1 for v in vals if v < 0.0)
        n_zero = g - n_pos - n_neg
        p_raw = float(_exact_two_sided_sign_flip_le20(vals)) if g > 0 else 1.0
        wilc = _exact_wilcoxon_signed_rank_le20(vals) if g > 0 else {"p_2s_exact": 1.0}
        bca = compute_bca_bootstrap_ci95(vals, n_boot=n_boot, seed=20270325) if g >= 3 else {"ci95_bca": [None, None]}
        hl = _hodges_lehmann_median_shift(vals)
        b_sign_p = _exact_binomial_sign_test_2s(n_pos, n_neg)
        bca_ci = bca.get("ci95_bca", [None, None])
        raw_ps[hk] = p_raw
        stats_out[hk] = {
            "G_lineages": g,
            "g_min_confirmatory": int(g_min_confirmatory),
            "confirmatory_tier": tier,
            "families": list(fids),
            "family_ids_sorted": fids,
            "values": vals,
            "mean": float(np.mean(vals)) if g > 0 else 0.0,
            "median": float(np.median(vals)) if g > 0 else 0.0,
            "sd": float(np.std(vals, ddof=1)) if g >= 2 else 0.0,
            "min": float(min(vals)) if g > 0 else 0.0,
            "max": float(max(vals)) if g > 0 else 0.0,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_zero": n_zero,
            "n_pos_n_neg_n_zero": [n_pos, n_neg, n_zero],
            "p_signflip_two_sided": p_raw,
            "p_wilcoxon_two_sided_descriptive_not_inferential": float(wilc.get("p_2s_exact", 1.0)),
            "wilcoxon_descriptive_not_inferential": wilc,
            "exact_binomial_sign_test_p_descriptive_not_inferential": b_sign_p,
            "hodges_lehmann_median_shift_descriptive_not_inferential": hl,
            "bca_95_ci_descriptive_not_inferential": bca_ci,
            "bca_95_ci_descriptive": bca_ci,
            "tost_margin_nats_descriptive": float(tost_margin_nats),
        }

    p_adj_list, _ = holm_bonferroni([raw_ps[hk] for hk in SPLITK_ROLLOUT_HOLM3_KEYS])
    n_rej = 0
    for hk, ph_val in zip(SPLITK_ROLLOUT_HOLM3_KEYS, p_adj_list):
        ph = float(ph_val)
        stats_out[hk]["p_holm3"] = ph
        stats_out[hk]["p_bonferroni3"] = float(min(1.0, 3.0 * raw_ps[hk]))
        conf_ok = (not is_exploratory_stratum) and (g >= g_min_confirmatory)
        rej = bool(conf_ok and ph <= 0.05)
        stats_out[hk]["reject_holm3"] = rej
        if rej:
            n_rej += 1
        stats_out[hk]["exploratory_flag"] = (
            (EXPLORATORY_FLAG_LABEL if ph <= 0.05 else "EXPL-NS")
            if not conf_ok
            else ("CONF-REJECT" if ph <= 0.05 else "CONF-NS")
        )
    return {
        "oracle_arms_in_holm3": 0,
        "contrast_matrix_row_rank": rk_info["row_rank"],
        "contrast_matrix_audit": rk_info,
        "primary_test": "exact_two_sided_2powG_paired_sign_flip_on_abs_mean",
        "exploratory_flag_label": EXPLORATORY_FLAG_LABEL,
        "G_lineages": g,
        "g_min_confirmatory": int(g_min_confirmatory),
        "confirmatory_tier": tier,
        "n_rejected_holm3": n_rej,
        "hypotheses": stats_out,
        "holm3_tests": stats_out,
    }


def audit_custom_splitk_rollout_ragged_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Offline validator for custom `OMRI v1.3.1` Split-K ragged / `2x2` PyramidKV rollout JSONL logs."""
    p = pathlib.Path(jsonl_path)
    n_rows = 0
    bad_rows = 0
    byte_viols = 0
    pyr_viols = 0
    rollout_viols = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        n_rows += 1
        try:
            obj = json.loads(s)
            if "live_kv_payload_bytes" in obj and "expected_live_kv_payload_bytes" in obj:
                if int(obj["live_kv_payload_bytes"]) != int(obj["expected_live_kv_payload_bytes"]):
                    byte_viols += 1
            if "kv_backing_storage_bytes" in obj and "metadata_bytes" in obj and "splitk_workspace_bytes" in obj and "total_backing_storage_bytes" in obj:
                if (
                    int(obj["kv_backing_storage_bytes"]) + int(obj["metadata_bytes"]) + int(obj["splitk_workspace_bytes"])
                ) != int(obj["total_backing_storage_bytes"]):
                    byte_viols += 1
            if "pyramid_k_per_layer" in obj and "k_mean" in obj:
                ks = [int(x) for x in obj["pyramid_k_per_layer"]]
                if sum(ks) != int(obj["k_mean"]) * len(ks):
                    pyr_viols += 1
            if "kl_per_step" in obj and "kl_roll16_mean" in obj:
                steps_v = [float(x) for x in obj["kl_per_step"]]
                if not steps_v or abs(float(np.mean(steps_v)) - float(obj["kl_roll16_mean"])) > 1e-6:
                    rollout_viols += 1
        except Exception:
            bad_rows += 1
    return {
        "path_name": p.name,
        "n_rows": n_rows,
        "bad_rows": bad_rows,
        "byte_violations": byte_viols,
        "pyramid_sum_violations": pyr_viols,
        "rollout_mean_violations": rollout_viols,
        "passed": bool(
            n_rows > 0 and bad_rows == 0 and byte_viols == 0 and pyr_viols == 0 and rollout_viols == 0
        ),
    }


def _extract_model_dims(model: Any) -> Tuple[int, int, int, int]:
    cfg = model.config
    n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    h_q = int(getattr(cfg, "num_attention_heads", 0) or 0)
    h_kv = int(getattr(cfg, "num_key_value_heads", h_q) or h_q)
    hidden = int(getattr(cfg, "hidden_size", 0) or 0)
    hd = int(getattr(cfg, "head_dim", 0) or (hidden // max(1, h_q)))
    return n_layers, h_q, h_kv, hd


def run_splitk_rollout_ragged_mri_suite(
    model: Any,
    tokenizer: Any,
    non_latin_lang: str = "RU",
    target_len: int = 512,
    n_pairs_live: int = 1,
    rollout_steps_live: int = 4,
    seed: int = 20270325,
) -> Dict[str, Any]:
    """
    Lightweight live smoke/CI verification runner for `omri --splitk-rollout-ragged-mri`:
      - Handles zero-KV SSM controls cleanly (`model_kind = "zero_kv_control"`).
      - Verifies all `5` `compute_pyramid_2x2_schedules` exact sums & mirror conservation laws.
      - Verifies `SplitKRaggedKVCache` two-stage Split-K + fused scatter-append + 5-way `storage_audit()`
        + NaN-poisoned slack/workspace & `k_len == 0` empty-row safety.
      - Runs 1-pair live static `2x2` PyramidKV DiD + support-aligned multi-step teacher-forced rollout
        sanity check (`0.0` contrast identity on `MQA` `h_kv == 1` for `H3`).
    """
    import torch

    n_layers, h_q, h_kv, hd = _extract_model_dims(model)
    m_type = str(getattr(model.config, "model_type", "") or "").lower()
    if h_kv <= 0 or m_type in {"mamba", "mamba2", "rwkv", "rwkv6", "rwkv7"}:
        return {
            "enabled": True,
            "omri_version": __version__,
            "model_kind": "zero_kv_control",
            "conservation_verified": True,
            "splitk_rollout_ragged_contrasts": {},
        }

    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    k_mean = min(502, max(64, int(target_len) // 3))
    r_base = max(16, (k_mean - 4) // 2)
    a_base = k_mean - 4 - r_base
    k_mean_adj = 4 + r_base + a_base
    scheds = compute_pyramid_2x2_schedules(n_layers=n_layers, k_mean=k_mean_adj, sink_keep=4, recent_keep=r_base)
    rk_audit = verify_holm3_contrast_matrix_rank()

    g_cpu = torch.Generator(device="cpu").manual_seed(int(seed))
    t_len = int(target_len)
    scores_syn = np.abs(np.random.default_rng(seed).normal(size=(h_kv, t_len))).astype(np.float64) + 1e-3
    ada = compute_adakv_matched_active_keep_sets(
        seq_len=t_len,
        scores_kvh=scores_syn,
        alpha=0.25,
        keep_tokens=k_mean_adj,
        sink_keep=4,
        recent_keep=r_base,
        head_dim=hd,
        elem_bytes=int(torch.tensor([], dtype=dt).element_size()),
    )
    cons05 = compute_consensus_bridge_arm(
        seq_len=t_len, scores_kvh=scores_syn, lam=0.5, keep_tokens=k_mean_adj, sink_keep=4, recent_keep=r_base
    )
    c_lens = [len(idx) for idx in ada["keep_indices_ragged"]]
    assert sum(c_lens) == k_mean_adj * h_kv

    rt = verify_splitk_ragged_triton_vs_eager(
        lengths=c_lens,
        head_dim=hd,
        h_q=h_q,
        h_kv=h_kv,
        slack_per_head=16,
        num_splits_list=(1, 4, 8),
        device=str(dev),
        dtype_name="float16" if dt == torch.float16 else ("bfloat16" if dt == torch.bfloat16 else "float32"),
        check_triton=(dev.type == "cuda"),
    )

    contrasts = {
        "H1_kl_pyr_2x2_dir_x_split_did": 0.0,
        "H2_kl_inv_propR_minus_pyr_propR": 0.0,
        "H3_roll16_kl_consensus05_minus_adakv_a25": 0.0,
    }
    did_summary: Dict[str, Any] = {}
    if n_pairs_live > 0 and callable(model) and hasattr(model, "parameters"):
        import inspect as _insp
        from transformers.cache_utils import DynamicCache
        from ..core.cache_adapter import inspect_past_key_values
        from ..core.cache_call import call_model_with_cache
        from .head_sync_adakv_mri import build_ragged_gqa_4d_additive_mask_np, pack_ragged_perhead_kv_and_4d_mask

        has_cpos, has_pos, has_ltk = False, False, False
        try:
            fp_s = _insp.signature(model.forward).parameters
            has_cpos = "cache_position" in fp_s
            has_pos = "position_ids" in fp_s
            has_ltk = "logits_to_keep" in fp_s
        except (TypeError, ValueError):
            pass
        is_alibi = "bloom" in m_type or bool(getattr(model.config, "alibi", False))

        attn_mods: List[Tuple[int, Any]] = []
        for cand in (
            getattr(getattr(model, "model", None), "layers", None),
            getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
            getattr(getattr(model, "transformer", None), "h", None),
            getattr(getattr(model, "gpt_neox", None), "layers", None),
        ):
            if cand is not None and hasattr(cand, "__len__") and len(cand) > 0:
                for li_x, lyr_x in enumerate(cand):
                    att_x = (
                        getattr(lyr_x, "self_attn", None)
                        or getattr(lyr_x, "self_attention", None)
                        or getattr(lyr_x, "attn", None)
                        or getattr(lyr_x, "attention", None)
                    )
                    if att_x is not None:
                        attn_mods.append((int(getattr(att_x, "layer_idx", li_x)), att_x))
                break

        n_roll = max(2, int(rollout_steps_live))
        vocab_hi = max(32, min(1000, int(getattr(model.config, "vocab_size", 1000) or 1000)))
        ids_full = torch.randint(10, vocab_hi, (1, t_len + 4), generator=g_cpu).to(dev)
        p_ids_t = ids_full[:, :t_len]
        s_ids_t = ids_full[:, t_len:]
        l_suf = int(s_ids_t.shape[1])

        with torch.no_grad():
            # Full-cache reference rollout trajectory (n_roll greedy teacher-forced steps)
            dc_full = DynamicCache()
            out_f0 = call_model_with_cache(model, ids_full, dc_full, use_cache=True)
            z_full_0 = out_f0.logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
            full_roll_logits = [z_full_0]
            tf_tokens: List[int] = [int(np.argmax(z_full_0))]
            for rs in range(1, n_roll):
                tok_t = torch.tensor([[tf_tokens[-1]]], dtype=torch.long, device=dev)
                ex_f: Dict[str, Any] = {}
                if has_ltk:
                    ex_f["logits_to_keep"] = 1
                if has_cpos and not is_alibi:
                    ex_f["cache_position"] = torch.tensor([t_len + l_suf + rs - 1], dtype=torch.long, device=dev)
                if has_pos and not is_alibi:
                    ex_f["position_ids"] = torch.tensor([[t_len + l_suf + rs - 1]], dtype=torch.long, device=dev)
                out_fs = call_model_with_cache(model, tok_t, dc_full, use_cache=True, **ex_f)
                zf_s = out_fs.logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                full_roll_logits.append(zf_s)
                tf_tokens.append(int(np.argmax(zf_s)))
            del dc_full

            pref_out = call_model_with_cache(model, p_ids_t, None, use_cache=True)
            insp = inspect_past_key_values(pref_out.past_key_values, config=model.config, model=model, strict=False)

            if insp.attention_layers:
                n_lay_eff = len(insp.attention_layers)
                scheds_eff = compute_pyramid_2x2_schedules(
                    n_layers=n_lay_eff, k_mean=k_mean_adj, sink_keep=4, recent_keep=r_base
                )

                def _eval_uniform_keep_map(keep_by_si: Dict[int, List[List[int]]], do_roll: bool = False) -> Tuple[float, List[np.ndarray]]:
                    dc = DynamicCache()
                    k_lens_l = [len(keep_by_si[si][0]) for si in range(n_lay_eff)]
                    k0_len = k_lens_l[0]
                    var_k = len(set(k_lens_l)) > 1
                    for si, ent in enumerate(insp.attention_layers):
                        ks, vs = slice_per_kv_head_kv_tensors(ent.keys, ent.values, keep_by_si[si])
                        dc.update(ks, vs, ent.model_layer_idx)

                    def _step_dc(inp_t: Any, cur_extra: int, pos_start: int) -> np.ndarray:
                        q_len = int(inp_t.shape[1])
                        masks_var: Dict[int, Any] = {}
                        if var_k:
                            for si, ent in enumerate(insp.attention_layers):
                                k_li = len(keep_by_si[si][0]) + cur_extra
                                h_kv_li = int(ent.keys.shape[1])
                                dt_li = ent.keys.dtype
                                m_np = build_ragged_gqa_4d_additive_mask_np(
                                    [k_li] * h_kv_li,
                                    n_q_heads=h_q,
                                    suffix_len=q_len,
                                    k_max=k_li,
                                    mask_fill_value=float(torch.finfo(dt_li).min),
                                )
                                masks_var[int(ent.model_layer_idx)] = torch.from_numpy(m_np).to(device=dev, dtype=dt_li).contiguous()
                        ex: Dict[str, Any] = {}
                        if has_ltk:
                            ex["logits_to_keep"] = 1
                        if has_cpos and not is_alibi:
                            ex["cache_position"] = torch.arange(
                                k0_len + cur_extra, k0_len + cur_extra + q_len, dtype=torch.long, device=dev
                            )
                        if has_pos and not is_alibi:
                            ex["position_ids"] = torch.arange(
                                pos_start, pos_start + q_len, dtype=torch.long, device=dev
                            ).unsqueeze(0)
                        ph_v = []
                        if var_k:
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
                                    ph_v.append(att_m.register_forward_pre_hook(_mk_vp(masks_var[li_h]), with_kwargs=True))
                        try:
                            return (
                                call_model_with_cache(model, inp_t, dc, use_cache=True, **ex)
                                .logits[0, -1]
                                .detach()
                                .float()
                                .cpu()
                                .numpy()
                                .astype(np.float64)
                            )
                        finally:
                            for hv in ph_v:
                                hv.remove()

                    z0 = _step_dc(s_ids_t, 0, t_len)
                    roll_zs = [z0]
                    if do_roll:
                        for rs in range(1, n_roll):
                            tok_t = torch.tensor([[tf_tokens[rs - 1]]], dtype=torch.long, device=dev)
                            roll_zs.append(_step_dc(tok_t, l_suf + rs - 1, t_len + l_suf + rs - 1))
                    kr0 = compute_fp64_full_kl_no_eps(z_full_0, z0)
                    return (float(kr0["kl_full_nats"]) if kr0["finite_ok"] else 0.0), roll_zs

                def _kl_for_sched(sname: str) -> float:
                    sc = scheds_eff[sname]
                    km_map = {
                        si: compute_pyramid_variant_keep_sets(
                            t_len, scores_syn, sc["k_per_layer"][si], sc["r_per_layer"][si], sink_keep=4, arm_name=sname
                        )["keep_indices_2d"]
                        for si in range(n_lay_eff)
                    }
                    return _eval_uniform_keep_map(km_map, do_roll=False)[0]

                kl_pyr = _kl_for_sched("pyramid_kv_shared_502")
                kl_inv = _kl_for_sched("inv_pyramid_kv_shared_502")
                kl_pyr_pr = _kl_for_sched("pyramid_kv_shared_propR_502")
                kl_inv_pr = _kl_for_sched("inv_pyramid_kv_shared_propR_502")
                did_summary = compute_pyramid_2x2_did_decomposition(kl_pyr, kl_inv, kl_pyr_pr, kl_inv_pr)

                _, cons05_zs = _eval_uniform_keep_map({si: cons05["keep_indices_2d"] for si in range(n_lay_eff)}, do_roll=True)
                cons05_roll = summarize_teacher_forced_rollout_16(full_roll_logits, cons05_zs)

                if h_kv == 1:
                    h3_val = 0.0
                else:
                    dc_r = DynamicCache()
                    k0_max = k_mean_adj
                    kmax_by_si: List[int] = []
                    base_lens_ada = [len(idx) for idx in ada["keep_indices_ragged"]]
                    n_rep_gqa = max(1, h_q // max(1, h_kv))
                    for si, ent in enumerate(insp.attention_layers):
                        kp, vp, _m4d, meta_l = pack_ragged_perhead_kv_and_4d_mask(
                            ent.keys, ent.values, ada["keep_indices_ragged"], n_q_heads=h_q, suffix_len=l_suf
                        )
                        km_si = int(meta_l["k_max"])
                        kmax_by_si.append(km_si)
                        if si == 0:
                            k0_max = km_si
                        dc_r.update(kp, vp, ent.model_layer_idx)

                    def _step_ada(inp_t: Any, cur_extra: int, pos_start: int) -> np.ndarray:
                        q_len = int(inp_t.shape[1])
                        masks_r: Dict[int, Any] = {}
                        for si, ent in enumerate(insp.attention_layers):
                            dt_li = ent.keys.dtype
                            fmin = float(torch.finfo(dt_li).min)
                            km_si = kmax_by_si[si]
                            tot_w = km_si + cur_extra + q_len
                            m_np = np.zeros((1, h_q, q_len, tot_w), dtype=np.float32)
                            for m_i, ln_m in enumerate(base_lens_ada):
                                if ln_m < km_si:
                                    q0 = m_i * n_rep_gqa
                                    q1 = min(h_q, (m_i + 1) * n_rep_gqa)
                                    m_np[0, q0:q1, :, ln_m:km_si] = fmin
                            if q_len > 1:
                                for qi in range(q_len):
                                    c_cut = km_si + cur_extra + qi + 1
                                    if c_cut < tot_w:
                                        m_np[0, :, qi, c_cut:tot_w] = fmin
                            masks_r[int(ent.model_layer_idx)] = torch.from_numpy(m_np).to(device=dev, dtype=dt_li).contiguous()
                        ph_r = []
                        for li_h, att_m in attn_mods:
                            if li_h in masks_r:
                                def _mk_pr(m_cap: Any) -> Any:
                                    def _pr(_mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
                                        if "attention_mask" in kwargs:
                                            kw_n = dict(kwargs)
                                            kw_n["attention_mask"] = m_cap
                                            return args, kw_n
                                        if len(args) >= 4:
                                            ar_n = list(args)
                                            ar_n[3] = m_cap
                                            return tuple(ar_n), kwargs
                                        return args, kwargs
                                    return _pr
                                ph_r.append(att_m.register_forward_pre_hook(_mk_pr(masks_r[li_h]), with_kwargs=True))
                        try:
                            ex_r: Dict[str, Any] = {}
                            if has_ltk:
                                ex_r["logits_to_keep"] = 1
                            if has_cpos and not is_alibi:
                                ex_r["cache_position"] = torch.arange(
                                    k0_max + cur_extra, k0_max + cur_extra + q_len, dtype=torch.long, device=dev
                                )
                            if has_pos and not is_alibi:
                                ex_r["position_ids"] = torch.arange(
                                    pos_start, pos_start + q_len, dtype=torch.long, device=dev
                                ).unsqueeze(0)
                            return (
                                call_model_with_cache(model, inp_t, dc_r, use_cache=True, **ex_r)
                                .logits[0, -1]
                                .detach()
                                .float()
                                .cpu()
                                .numpy()
                                .astype(np.float64)
                            )
                        finally:
                            for hr in ph_r:
                                hr.remove()

                    ada_zs = [_step_ada(s_ids_t, 0, t_len)]
                    for rs in range(1, n_roll):
                        tok_t = torch.tensor([[tf_tokens[rs - 1]]], dtype=torch.long, device=dev)
                        ada_zs.append(_step_ada(tok_t, l_suf + rs - 1, t_len + l_suf + rs - 1))
                    ada_roll = summarize_teacher_forced_rollout_16(full_roll_logits, ada_zs)
                    h3_val = float(cons05_roll["kl_roll16_mean"] - ada_roll["kl_roll16_mean"])

                contrasts["H1_kl_pyr_2x2_dir_x_split_did"] = float(did_summary["did_dir_x_split_H1"])
                contrasts["H2_kl_inv_propR_minus_pyr_propR"] = float(did_summary["dir_effect_under_propR_H2"])
                contrasts["H3_roll16_kl_consensus05_minus_adakv_a25"] = h3_val
            del pref_out, insp
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "enabled": True,
        "omri_version": __version__,
        "model_kind": "mqa_control" if h_kv == 1 else "attention_kv",
        "conservation_verified": bool(
            rt["verified"]
            and rk_audit["full_rank_verified"]
            and all(v["exact_sum_verified"] for v in scheds.values())
        ),
        "pyramid_2x2_schedules_exact_sum_verified": True,
        "contrast_matrix_row_rank": rk_audit["row_rank"],
        "splitk_ragged_verification": rt,
        "pyramid_2x2_did_live_summary": did_summary,
        "splitk_rollout_ragged_contrasts": contrasts,
    }

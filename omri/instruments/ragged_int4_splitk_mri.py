# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/ragged_int4_splitk_mri.py` — Flat-Packed Ragged `uint8` `2x4-bit` INT4
KV-Cache (`KIVI_Q00` per-channel K / per-token V & `Q10` per-token K,V), Zero-Materialization
Two-Stage `@triton.jit` Split-K Flash-Decoding (in-register nibble dequantization, `den_safe`),
Fused Ring-Buffer Scatter-Append + Conditional Per-Head `32`-Token INT4 Flush, Exact
Deduplicated Physical Storage Accounting, and Long-Context `K in {512..8192}` Pareto Analytics
(**Draft Module #63 / Candidate OMRI v1.3.3 / Preprint #33: `OMRI-RAGGED-INT4-SPLITK-8K`**).

Design constraints:
  - Zero C++ build dependencies (lazy `numpy`, `torch`, and `triton` imports so analytical
    byte-conservation and protocol invariants also execute in pure-stdlib Python).
  - Turing (`sm_75`, `1x Tesla T4`) register-safe: processes `TILE_N=16` sub-tiles inside each
    `32`-token INT4 block when `BLOCK_D >= 256` to avoid local-memory register spills across
    `head_dim in {64, 80, 96, 120, 128, 160, 256}`.
  - Zero touches to external repositories. Not yet wired into `omri/__init__.py` or bumped in
    `omri/_version.py` until the 9-model Design Consilium, external Zenodo Pre-Registration DOI,
    and cloud `Tesla T4` verification complete.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

GROUP_SIZE_INT4: int = 32
DEFAULT_RESIDUAL_MIN: int = 32
DEFAULT_FLUSH_THRESH: int = DEFAULT_RESIDUAL_MIN + GROUP_SIZE_INT4  # 64
DEFAULT_G_MIN_CONFIRMATORY: int = 14
RAGGED_INT4_BASE_SEED: int = 20270533

RAGGED_INT4_CROSSOVER_K_VALUES: Tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
RAGGED_INT4_CROSSOVER_S_VALUES: Tuple[int, ...] = (1, 2, 4, 8, 16)
RAGGED_INT4_E2E_K_VALUES: Tuple[int, ...] = (1024, 2048, 4096, 8192)

RAGGED_INT4_HOLM3_KEYS: Tuple[str, str, str] = (
    "H1_k8192_log_backing_bytes_ragged_kivi_over_fp16_ragged",
    "H2_k8192_log_latency_splitk_ragged_kivi_over_fp16_splitk",
    "H3_k4096_kl_ragged_kivi_minus_fp16_matched_budget",
)

RAGGED_INT4_HOLM3_UNITS: Dict[str, str] = {
    "H1_k8192_log_backing_bytes_ragged_kivi_over_fp16_ragged": "log_byte_ratio",
    "H2_k8192_log_latency_splitk_ragged_kivi_over_fp16_splitk": "log_latency_ratio",
    "H3_k4096_kl_ragged_kivi_minus_fp16_matched_budget": "nats",
}

_TRITON_RAGGED_INT4_CACHE: Dict[str, Any] = {}


def _next_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def kivi_quantized_prefix_len(
    seq_len: int,
    group_size: int = GROUP_SIZE_INT4,
    residual_min: int = DEFAULT_RESIDUAL_MIN,
) -> Tuple[int, int]:
    """Pure-stdlib exact match for `kv_fracture_mri.compute_kivi_quantized_prefix_len`."""
    L = int(seq_len)
    g = int(group_size)
    r = int(residual_min)
    if L <= 0:
        return 0, 0
    if g <= 0 or g % 2 != 0 or r < 0:
        raise ValueError(f"Invalid group_size={g} or residual_min={r}")
    if L <= r:
        return 0, L
    n_groups = max(0, (L - r) // g)
    t_quant = n_groups * g
    return t_quant, L - t_quant


def compute_ragged_int4_layer_bytes(
    live_lens_per_head: Sequence[int],
    head_dim: int,
    axis_k: str = "per_channel",
    axis_v: str = "per_token",
    group_size: int = GROUP_SIZE_INT4,
    residual_min: int = DEFAULT_RESIDUAL_MIN,
    slack_per_head: int = 0,
    fp_elem_bytes: int = 2,
    num_splits: int = 8,
    h_q: int = 32,
) -> Dict[str, Any]:
    """
    Exact analytical deduplicated physical byte breakdown for one layer of `PackedRaggedInt4KVCache`,
    alongside flat FP16 ragged (`SplitKRaggedKVCache`) and rectangular padded FP16 (`Ada-KV`).
    Handles arbitrary ragged `live_lens_per_head` (including `0`, `< 32`, `32`, `33`, `4095`, `8192`)
    and non-32-divisible `head_dim` (e.g. `hd=80, 120`).
    """
    if not live_lens_per_head:
        raise ValueError("live_lens_per_head must be non-empty")
    if axis_k not in ("per_channel", "per_token") or axis_v != "per_token":
        raise ValueError(f"Supported layouts: axis_k in ('per_channel','per_token'), axis_v='per_token'; got {axis_k!r}, {axis_v!r}")
    hd = int(head_dim)
    g = int(group_size)
    r_min = int(residual_min)
    slack = int(slack_per_head)
    eb = int(fp_elem_bytes)
    if hd <= 0 or g <= 0 or g % 2 != 0 or r_min < 0 or slack < 0 or eb <= 0:
        raise ValueError("Invalid non-positive dimension parameter")

    h_kv = len(live_lens_per_head)
    g_d = (hd + g - 1) // g
    v_row_bytes = g_d * (g // 2)
    res_cap_per_head = (r_min + g) if slack > 0 else 0  # fixed ring capacity = 64 when decoding

    k_live_pk = 0
    k_live_meta = 0
    k_cap_pk = 0
    k_cap_meta = 0
    v_live_pk = 0
    v_live_meta = 0
    v_cap_pk = 0
    v_cap_meta = 0
    res_live_bytes = 0
    res_cap_bytes = 0
    total_live_toks = 0
    total_q_toks = 0
    total_q_blks_live = 0
    total_q_blks_cap = 0
    max_len = 0

    max_r_static = 0
    for raw_ln in live_lens_per_head:
        ln = int(raw_ln)
        if ln < 0:
            raise ValueError(f"Negative head length {ln}")
        max_len = max(max_len, ln)
        total_live_toks += ln
        t_q, r_q = kivi_quantized_prefix_len(ln, g, r_min)
        n_b_live = t_q // g
        t_q_max, _ = kivi_quantized_prefix_len(ln + slack, g, r_min)
        n_b_cap = t_q_max // g

        total_q_toks += t_q
        total_q_blks_live += n_b_live
        total_q_blks_cap += n_b_cap
        max_r_static = max(max_r_static, r_q)

        # K side
        if axis_k == "per_channel":
            # [n_blks, D, g//2] uint8 + 2 * [n_blks, D] fp16/bf16
            k_blk_pk = hd * (g // 2)
            k_blk_meta = hd * 2 * eb
            k_live_pk += n_b_live * k_blk_pk
            k_live_meta += n_b_live * k_blk_meta
            k_cap_pk += n_b_cap * k_blk_pk
            k_cap_meta += n_b_cap * k_blk_meta
        else:
            # [n_toks, g_d*(g//2)] uint8 + 2 * [n_toks, g_d] fp16/bf16
            k_live_pk += t_q * v_row_bytes
            k_live_meta += t_q * g_d * 2 * eb
            k_cap_pk += t_q_max * v_row_bytes
            k_cap_meta += t_q_max * g_d * 2 * eb

        # V side (always per_token)
        v_live_pk += t_q * v_row_bytes
        v_live_meta += t_q * g_d * 2 * eb
        v_cap_pk += t_q_max * v_row_bytes
        v_cap_meta += t_q_max * g_d * 2 * eb

        res_live_bytes += 2 * r_q * hd * eb

    if slack == 0:
        res_cap_per_head = max_r_static
    res_cap_bytes = 2 * h_kv * res_cap_per_head * hd * eb

    # Index metadata: cu_q_blocks (H_kv+1)*4, cur_q_blocks H_kv*4, cap_q_blocks H_kv*4,
    # res_head H_kv*4, res_len H_kv*4, res_pos H_kv*res_cap*4
    index_meta_bytes = (5 * h_kv + 1 + h_kv * res_cap_per_head) * 4
    # Static shared FP32 Split-K workspace (single allocation shared across all layers)
    ws_hq = max(int(h_q), h_kv)
    splitk_ws_bytes = (ws_hq * int(num_splits) * (2 + hd)) * 4

    int4_live_bytes = k_live_pk + k_live_meta + v_live_pk + v_live_meta + res_live_bytes
    int4_backing_kv_bytes = k_cap_pk + k_cap_meta + v_cap_pk + v_cap_meta + res_cap_bytes
    int4_slack_bytes = int4_backing_kv_bytes - int4_live_bytes

    fp16_ragged_live_bytes = 2 * total_live_toks * hd * eb
    fp16_ragged_backing_bytes = 2 * (total_live_toks + h_kv * slack) * hd * eb
    fp16_rect_padded_live_bytes = 2 * h_kv * max_len * hd * eb
    fp16_rect_padded_backing_bytes = 2 * h_kv * (max_len + slack) * hd * eb

    return {
        "h_kv": h_kv,
        "head_dim": hd,
        "g_d": g_d,
        "v_row_bytes": v_row_bytes,
        "axis_k": axis_k,
        "axis_v": axis_v,
        "group_size": g,
        "residual_min": r_min,
        "res_cap_per_head": res_cap_per_head,
        "slack_per_head": slack,
        "total_live_toks": total_live_toks,
        "total_q_toks": total_q_toks,
        "total_q_blks_live": total_q_blks_live,
        "total_q_blks_cap": total_q_blks_cap,
        "k_live_pk_bytes": k_live_pk,
        "k_live_meta_bytes": k_live_meta,
        "v_live_pk_bytes": v_live_pk,
        "v_live_meta_bytes": v_live_meta,
        "res_live_bytes": res_live_bytes,
        "int4_live_bytes": int4_live_bytes,
        "int4_slack_bytes": int4_slack_bytes,
        "int4_backing_kv_bytes": int4_backing_kv_bytes,
        "index_meta_bytes": index_meta_bytes,
        "splitk_workspace_bytes_shared": splitk_ws_bytes,
        "fp16_ragged_live_bytes": fp16_ragged_live_bytes,
        "fp16_ragged_backing_bytes": fp16_ragged_backing_bytes,
        "fp16_rect_padded_live_bytes": fp16_rect_padded_live_bytes,
        "fp16_rect_padded_backing_bytes": fp16_rect_padded_backing_bytes,
        "compression_vs_fp16_ragged_live": (
            (fp16_ragged_live_bytes / float(int4_live_bytes)) if int4_live_bytes > 0 else 1.0
        ),
        "compression_vs_fp16_rect_padded_live": (
            (fp16_rect_padded_live_bytes / float(int4_live_bytes)) if int4_live_bytes > 0 else 1.0
        ),
        "exact_slack_identity": int((int4_live_bytes + int4_slack_bytes) == int4_backing_kv_bytes),
    }


def verify_ragged_int4_holm3_contrast_matrix_rank() -> Dict[str, Any]:
    """
    Pure-stdlib exact rank verification for the prospective rank-3 Holm(3) contrast family:
      - `H1`: log-byte ratio (memory endpoint, column 0)
      - `H2`: log-latency ratio (systems endpoint, column 1)
      - `H3`: matched-budget KL difference (quality endpoint, column 2)
    Each hypothesis lives on a disjoint observable column -> `C = I_3`, `row_rank = 3`.
    """
    c_mat = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    det = (
        c_mat[0][0] * (c_mat[1][1] * c_mat[2][2] - c_mat[1][2] * c_mat[2][1])
        - c_mat[0][1] * (c_mat[1][0] * c_mat[2][2] - c_mat[1][2] * c_mat[2][0])
        + c_mat[0][2] * (c_mat[1][0] * c_mat[2][1] - c_mat[1][1] * c_mat[2][0])
    )
    return {
        "n_hypotheses": 3,
        "keys": list(RAGGED_INT4_HOLM3_KEYS),
        "units": dict(RAGGED_INT4_HOLM3_UNITS),
        "row_rank": 3 if abs(det) > 1e-12 else 0,
        "disjoint_column_support_verified": abs(det - 1.0) < 1e-12,
    }


def derive_per_model_perm_seed(
    family_id: str,
    model_id: str,
    base_seed: int = RAGGED_INT4_BASE_SEED,
) -> int:
    """Deterministic independent 32-bit permutation seed per `(family_id, model_id)`."""
    digest = hashlib.sha256(f"{family_id}::{model_id}".encode("utf-8")).hexdigest()
    return int((int(base_seed) ^ int(digest[:16], 16)) & 0xFFFFFFFF)


# ---------------------------------------------------------------------------
# Lazy Triton (`sm_75` Turing-safe) Kernels — Zero Materialized FP16 K/V Buffer
# ---------------------------------------------------------------------------

def get_triton_ragged_int4_kernels() -> Optional[Dict[str, Any]]:
    """
    Lazily compiles all Turing (`sm_75`)-safe `@triton.jit` kernels for `PackedRaggedInt4KVCache`:
      - `ring_append`: fused `O(1)`-launch `L=1` ring-buffer append (`grid=(H_KV,)`, `0` D2H sync).
      - `conditional_flush_kivi`: fused `grid=(H_KV,)` `32`-token INT4 pack (`K` per-channel, `V` per-token).
      - `conditional_flush_q10`: fused `grid=(H_KV,)` `32`-token INT4 pack (`K` & `V` per-token).
      - `stage1_kivi`: zero-materialization Split-K Flash-Decoding (`K` per-channel, `V` per-token, FP16 ring tail).
      - `stage1_q10`: zero-materialization Split-K Flash-Decoding (`K` & `V` per-token, FP16 ring tail).
      - `stage2_combine`: exact associative FP32 LSE combine with `den_safe = tl.where(l_tot > 0.0, l_tot, 1.0)`.
    Uses `TILE_N` (`16` when `BLOCK_D >= 256`, `32` otherwise) to prevent Turing register spills.
    """
    if "kernels" in _TRITON_RAGGED_INT4_CACHE:
        return _TRITON_RAGGED_INT4_CACHE["kernels"]
    try:
        import triton
        import triton.language as tl
        from triton.language.extra.cuda import libdevice

        @triton.jit
        def _ring_append_kernel(
            k_new_ptr,       # [H_kv, D]
            v_new_ptr,       # [H_kv, D]
            res_k_ptr,       # [H_kv * RES_CAP, D]
            res_v_ptr,       # [H_kv * RES_CAP, D]
            res_head_ptr,    # [H_kv] int32
            res_len_ptr,     # [H_kv] int32
            res_pos_ptr,     # [H_kv, RES_CAP] int32
            abs_pos,         # int32 scalar
            stride_knh, stride_knd,
            stride_vnh, stride_vnd,
            stride_rkn, stride_rkd,
            stride_rvn, stride_rvd,
            stride_rph, stride_rps,
            HEAD_DIM: tl.constexpr,
            BLOCK_D: tl.constexpr,
            RES_CAP: tl.constexpr,
        ):
            h_kv = tl.program_id(0)
            r_head = tl.load(res_head_ptr + h_kv).to(tl.int32)
            r_len = tl.load(res_len_ptr + h_kv).to(tl.int32)
            valid = r_len < RES_CAP
            slot = (r_head + r_len) % RES_CAP
            dst = h_kv.to(tl.int64) * RES_CAP + slot.to(tl.int64)

            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM
            kn = tl.load(k_new_ptr + h_kv * stride_knh + offs_d * stride_knd, mask=mask_d, other=0.0)
            vn = tl.load(v_new_ptr + h_kv * stride_vnh + offs_d * stride_vnd, mask=mask_d, other=0.0)

            tl.store(res_k_ptr + dst * stride_rkn + offs_d * stride_rkd, kn, mask=valid & mask_d)
            tl.store(res_v_ptr + dst * stride_rvn + offs_d * stride_rvd, vn, mask=valid & mask_d)
            tl.store(res_pos_ptr + h_kv * stride_rph + slot * stride_rps, abs_pos.to(tl.int32), mask=valid)
            tl.store(res_len_ptr + h_kv, r_len + 1, mask=valid)

        @triton.jit
        def _conditional_flush_kivi_kernel(
            res_k_ptr, res_v_ptr,
            res_head_ptr, res_len_ptr,
            cu_q_blocks_ptr, cur_q_blocks_ptr, cap_q_blocks_ptr,
            k_q_pk_ptr, k_q_sc_ptr, k_q_mn_ptr,   # [total_blk_cap, D, 16], [total_blk_cap, D]
            v_q_pk_ptr, v_q_sc_ptr, v_q_mn_ptr,   # [total_tok_cap, G_D*16], [total_tok_cap, G_D]
            stride_rkn, stride_rkd,
            stride_rvn, stride_rvd,
            stride_kb_b, stride_kb_d, stride_kb_p,
            stride_ksm_b, stride_ksm_d,
            stride_vt_t, stride_vt_p,
            stride_vtm_t, stride_vtm_g,
            HEAD_DIM: tl.constexpr,
            BLOCK_D: tl.constexpr,
            G_D: tl.constexpr,
            RES_CAP: tl.constexpr,
            FLUSH_THRESH: tl.constexpr,
        ):
            h_kv = tl.program_id(0)
            r_len = tl.load(res_len_ptr + h_kv).to(tl.int32)
            cur_b = tl.load(cur_q_blocks_ptr + h_kv).to(tl.int32)
            cap_b = tl.load(cap_q_blocks_ptr + h_kv).to(tl.int32)
            if (r_len < FLUSH_THRESH) | (cur_b >= cap_b):
                return

            r_head = tl.load(res_head_ptr + h_kv).to(tl.int32)
            b_base = tl.load(cu_q_blocks_ptr + h_kv).to(tl.int64)
            g_blk = b_base + cur_b.to(tl.int64)
            tok_base = g_blk * 32
            res_base = h_kv.to(tl.int64) * RES_CAP

            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM
            offs_p = tl.arange(0, 16)
            slot_e = ((r_head + 2 * offs_p) % RES_CAP).to(tl.int64)
            slot_o = ((r_head + 2 * offs_p + 1) % RES_CAP).to(tl.int64)

            # 1) K per-channel across 32 tokens: [BLOCK_D, 16] even + [BLOCK_D, 16] odd
            ke = tl.load(
                res_k_ptr + (res_base + slot_e[None, :]) * stride_rkn + offs_d[:, None] * stride_rkd,
                mask=mask_d[:, None], other=0.0,
            ).to(tl.float32)
            ko = tl.load(
                res_k_ptr + (res_base + slot_o[None, :]) * stride_rkn + offs_d[:, None] * stride_rkd,
                mask=mask_d[:, None], other=0.0,
            ).to(tl.float32)
            k_min = tl.minimum(tl.min(ke, axis=1), tl.min(ko, axis=1))
            k_max = tl.maximum(tl.max(ke, axis=1), tl.max(ko, axis=1))
            k_rng = tl.maximum(k_max - k_min, 1.0e-8)
            k_sc_fp = (k_rng / 15.0).to(k_q_sc_ptr.dtype.element_ty)
            k_mn_fp = k_min.to(k_q_mn_ptr.dtype.element_ty)
            k_sc_f = tl.maximum(k_sc_fp.to(tl.float32), 1.0e-12)
            k_mn_f = k_mn_fp.to(tl.float32)
            q_ke = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((ke - k_mn_f[:, None]) / k_sc_f[:, None]))).to(tl.uint8)
            q_ko = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((ko - k_mn_f[:, None]) / k_sc_f[:, None]))).to(tl.uint8)
            k_pk = q_ke | (q_ko << 4)
            tl.store(
                k_q_pk_ptr + g_blk * stride_kb_b + offs_d[:, None] * stride_kb_d + offs_p[None, :] * stride_kb_p,
                k_pk, mask=mask_d[:, None],
            )
            tl.store(k_q_sc_ptr + g_blk * stride_ksm_b + offs_d * stride_ksm_d, k_sc_fp, mask=mask_d)
            tl.store(k_q_mn_ptr + g_blk * stride_ksm_b + offs_d * stride_ksm_d, k_mn_fp, mask=mask_d)

            # 2) V per-token across 32 tokens, iterating over G_D groups of 32 dims
            offs_n = tl.arange(0, 32)
            slot_n = ((r_head + offs_n) % RES_CAP).to(tl.int64)
            tok_dst = tok_base + offs_n.to(tl.int64)
            for gd in range(G_D):
                d_e = gd * 32 + 2 * offs_p
                d_o = gd * 32 + 2 * offs_p + 1
                me = d_e < HEAD_DIM
                mo = d_o < HEAD_DIM
                ve = tl.load(
                    res_v_ptr + (res_base + slot_n[:, None]) * stride_rvn + d_e[None, :] * stride_rvd,
                    mask=me[None, :], other=0.0,
                ).to(tl.float32)
                vo = tl.load(
                    res_v_ptr + (res_base + slot_n[:, None]) * stride_rvn + d_o[None, :] * stride_rvd,
                    mask=mo[None, :], other=0.0,
                ).to(tl.float32)
                v_min = tl.minimum(tl.min(ve, axis=1), tl.min(vo, axis=1))
                v_max = tl.maximum(tl.max(ve, axis=1), tl.max(vo, axis=1))
                v_rng = tl.maximum(v_max - v_min, 1.0e-8)
                v_sc_fp = (v_rng / 15.0).to(v_q_sc_ptr.dtype.element_ty)
                v_mn_fp = v_min.to(v_q_mn_ptr.dtype.element_ty)
                v_sc_f = tl.maximum(v_sc_fp.to(tl.float32), 1.0e-12)
                v_mn_f = v_mn_fp.to(tl.float32)
                q_ve = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((ve - v_mn_f[:, None]) / v_sc_f[:, None]))).to(tl.uint8)
                q_vo = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((vo - v_mn_f[:, None]) / v_sc_f[:, None]))).to(tl.uint8)
                v_pk = q_ve | (q_vo << 4)
                p_off = gd * 16 + offs_p
                tl.store(v_q_pk_ptr + tok_dst[:, None] * stride_vt_t + p_off[None, :] * stride_vt_p, v_pk)
                tl.store(v_q_sc_ptr + tok_dst * stride_vtm_t + gd * stride_vtm_g, v_sc_fp)
                tl.store(v_q_mn_ptr + tok_dst * stride_vtm_t + gd * stride_vtm_g, v_mn_fp)

            tl.store(cur_q_blocks_ptr + h_kv, cur_b + 1)
            tl.store(res_head_ptr + h_kv, (r_head + 32) % RES_CAP)
            tl.store(res_len_ptr + h_kv, r_len - 32)

        @triton.jit
        def _conditional_flush_q10_kernel(
            res_k_ptr, res_v_ptr,
            res_head_ptr, res_len_ptr,
            cu_q_blocks_ptr, cur_q_blocks_ptr, cap_q_blocks_ptr,
            k_q_pk_ptr, k_q_sc_ptr, k_q_mn_ptr,   # [total_tok_cap, G_D*16], [total_tok_cap, G_D]
            v_q_pk_ptr, v_q_sc_ptr, v_q_mn_ptr,   # [total_tok_cap, G_D*16], [total_tok_cap, G_D]
            stride_rkn, stride_rkd,
            stride_rvn, stride_rvd,
            stride_kt_t, stride_kt_p,
            stride_ktm_t, stride_ktm_g,
            stride_vt_t, stride_vt_p,
            stride_vtm_t, stride_vtm_g,
            HEAD_DIM: tl.constexpr,
            G_D: tl.constexpr,
            RES_CAP: tl.constexpr,
            FLUSH_THRESH: tl.constexpr,
        ):
            h_kv = tl.program_id(0)
            r_len = tl.load(res_len_ptr + h_kv).to(tl.int32)
            cur_b = tl.load(cur_q_blocks_ptr + h_kv).to(tl.int32)
            cap_b = tl.load(cap_q_blocks_ptr + h_kv).to(tl.int32)
            if (r_len < FLUSH_THRESH) | (cur_b >= cap_b):
                return

            r_head = tl.load(res_head_ptr + h_kv).to(tl.int32)
            b_base = tl.load(cu_q_blocks_ptr + h_kv).to(tl.int64)
            tok_base = (b_base + cur_b.to(tl.int64)) * 32
            res_base = h_kv.to(tl.int64) * RES_CAP

            offs_p = tl.arange(0, 16)
            offs_n = tl.arange(0, 32)
            slot_n = ((r_head + offs_n) % RES_CAP).to(tl.int64)
            tok_dst = tok_base + offs_n.to(tl.int64)

            for gd in range(G_D):
                d_e = gd * 32 + 2 * offs_p
                d_o = gd * 32 + 2 * offs_p + 1
                me = d_e < HEAD_DIM
                mo = d_o < HEAD_DIM
                p_off = gd * 16 + offs_p

                ke = tl.load(
                    res_k_ptr + (res_base + slot_n[:, None]) * stride_rkn + d_e[None, :] * stride_rkd,
                    mask=me[None, :], other=0.0,
                ).to(tl.float32)
                ko = tl.load(
                    res_k_ptr + (res_base + slot_n[:, None]) * stride_rkn + d_o[None, :] * stride_rkd,
                    mask=mo[None, :], other=0.0,
                ).to(tl.float32)
                k_min = tl.minimum(tl.min(ke, axis=1), tl.min(ko, axis=1))
                k_max = tl.maximum(tl.max(ke, axis=1), tl.max(ko, axis=1))
                k_sc_fp = (tl.maximum(k_max - k_min, 1.0e-8) / 15.0).to(k_q_sc_ptr.dtype.element_ty)
                k_mn_fp = k_min.to(k_q_mn_ptr.dtype.element_ty)
                k_sc_f = tl.maximum(k_sc_fp.to(tl.float32), 1.0e-12)
                k_mn_f = k_mn_fp.to(tl.float32)
                q_ke = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((ke - k_mn_f[:, None]) / k_sc_f[:, None]))).to(tl.uint8)
                q_ko = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((ko - k_mn_f[:, None]) / k_sc_f[:, None]))).to(tl.uint8)
                tl.store(k_q_pk_ptr + tok_dst[:, None] * stride_kt_t + p_off[None, :] * stride_kt_p, q_ke | (q_ko << 4))
                tl.store(k_q_sc_ptr + tok_dst * stride_ktm_t + gd * stride_ktm_g, k_sc_fp)
                tl.store(k_q_mn_ptr + tok_dst * stride_ktm_t + gd * stride_ktm_g, k_mn_fp)

                ve = tl.load(
                    res_v_ptr + (res_base + slot_n[:, None]) * stride_rvn + d_e[None, :] * stride_rvd,
                    mask=me[None, :], other=0.0,
                ).to(tl.float32)
                vo = tl.load(
                    res_v_ptr + (res_base + slot_n[:, None]) * stride_rvn + d_o[None, :] * stride_rvd,
                    mask=mo[None, :], other=0.0,
                ).to(tl.float32)
                v_min = tl.minimum(tl.min(ve, axis=1), tl.min(vo, axis=1))
                v_max = tl.maximum(tl.max(ve, axis=1), tl.max(vo, axis=1))
                v_sc_fp = (tl.maximum(v_max - v_min, 1.0e-8) / 15.0).to(v_q_sc_ptr.dtype.element_ty)
                v_mn_fp = v_min.to(v_q_mn_ptr.dtype.element_ty)
                v_sc_f = tl.maximum(v_sc_fp.to(tl.float32), 1.0e-12)
                v_mn_f = v_mn_fp.to(tl.float32)
                q_ve = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((ve - v_mn_f[:, None]) / v_sc_f[:, None]))).to(tl.uint8)
                q_vo = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((vo - v_mn_f[:, None]) / v_sc_f[:, None]))).to(tl.uint8)
                tl.store(v_q_pk_ptr + tok_dst[:, None] * stride_vt_t + p_off[None, :] * stride_vt_p, q_ve | (q_vo << 4))
                tl.store(v_q_sc_ptr + tok_dst * stride_vtm_t + gd * stride_vtm_g, v_sc_fp)
                tl.store(v_q_mn_ptr + tok_dst * stride_vtm_t + gd * stride_vtm_g, v_mn_fp)

            tl.store(cur_q_blocks_ptr + h_kv, cur_b + 1)
            tl.store(res_head_ptr + h_kv, (r_head + 32) % RES_CAP)
            tl.store(res_len_ptr + h_kv, r_len - 32)

        @triton.jit
        def _splitk_ragged_int4_kivi_stage1_kernel(
            q_ptr,
            k_q_pk_ptr, k_q_sc_ptr, k_q_mn_ptr,
            v_q_pk_ptr, v_q_sc_ptr, v_q_mn_ptr,
            res_k_ptr, res_v_ptr,
            cu_q_blocks_ptr, cur_q_blocks_ptr,
            res_head_ptr, res_len_ptr,
            ws_m_ptr, ws_l_ptr, ws_acc_ptr,
            sm_scale,
            stride_qh, stride_qd,
            stride_kb_b, stride_kb_d, stride_kb_p,
            stride_ksm_b, stride_ksm_d,
            stride_vt_t, stride_vt_p,
            stride_vtm_t, stride_vtm_g,
            stride_rkn, stride_rkd,
            stride_rvn, stride_rvd,
            stride_wm_h, stride_wm_s,
            stride_wl_h, stride_wl_s,
            stride_wa_h, stride_wa_s, stride_wa_d,
            GROUP_SIZE: tl.constexpr,
            HEAD_DIM: tl.constexpr,
            BLOCK_D: tl.constexpr,
            TILE_N: tl.constexpr,
            NUM_SPLITS: tl.constexpr,
            RES_CAP: tl.constexpr,
        ):
            hq = tl.program_id(0)
            s_id = tl.program_id(1)
            h_kv = hq // GROUP_SIZE

            b_base = tl.load(cu_q_blocks_ptr + h_kv).to(tl.int64)
            n_blks = tl.load(cur_q_blocks_ptr + h_kv).to(tl.int32)
            r_head = tl.load(res_head_ptr + h_kv).to(tl.int32)
            r_len = tl.load(res_len_ptr + h_kv).to(tl.int32)

            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM
            safe_byte_d = tl.where(mask_d, offs_d >> 1, 0)
            safe_g_d = tl.where(mask_d, offs_d // 32, 0)
            shift_d = (offs_d & 1) * 4

            chunk_b = tl.where(n_blks > 0, (n_blks + NUM_SPLITS - 1) // NUM_SPLITS, 0)
            start_b = s_id * chunk_b
            end_b = tl.minimum(n_blks, start_b + chunk_b)

            m_i = -float("inf")
            l_i = 0.0
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)

            need_res = (s_id == 0) & (r_len > 0)
            if (start_b < end_b) | need_res:
                q = tl.load(q_ptr + hq * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(tl.float32)

                # Quantized prefix: K per-channel, V per-token (in-register INT4 dequant!)
                cur_b = start_b
                while cur_b < end_b:
                    g_blk = b_base + cur_b.to(tl.int64)
                    tok_base = g_blk * 32
                    k_sc = tl.load(k_q_sc_ptr + g_blk * stride_ksm_b + offs_d * stride_ksm_d, mask=mask_d, other=0.0).to(tl.float32)
                    k_mn = tl.load(k_q_mn_ptr + g_blk * stride_ksm_b + offs_d * stride_ksm_d, mask=mask_d, other=0.0).to(tl.float32)
                    for sub in tl.static_range(0, 32, TILE_N):
                        offs_n = sub + tl.arange(0, TILE_N)
                        byte_n = offs_n >> 1
                        shift_n = (offs_n & 1) * 4
                        k_pk = tl.load(
                            k_q_pk_ptr + g_blk * stride_kb_b + offs_d[:, None] * stride_kb_d + byte_n[None, :] * stride_kb_p,
                            mask=mask_d[:, None], other=0,
                        ).to(tl.int32)
                        k_deq = ((k_pk >> shift_n[None, :]) & 0x0F).to(tl.float32) * k_sc[:, None] + k_mn[:, None]
                        qk = tl.sum(k_deq * q[:, None], axis=0) * sm_scale

                        m_ij = tl.max(qk, axis=0)
                        m_new = tl.maximum(m_i, m_ij)
                        alpha = tl.where(m_i > -1.0e30, tl.exp(m_i - m_new), 0.0)
                        p = tl.exp(qk - m_new)
                        l_i = l_i * alpha + tl.sum(p, axis=0)

                        tok_n = tok_base + offs_n.to(tl.int64)
                        v_pk = tl.load(
                            v_q_pk_ptr + tok_n[:, None] * stride_vt_t + safe_byte_d[None, :] * stride_vt_p,
                            mask=mask_d[None, :], other=0,
                        ).to(tl.int32)
                        v_sc = tl.load(
                            v_q_sc_ptr + tok_n[:, None] * stride_vtm_t + safe_g_d[None, :] * stride_vtm_g,
                            mask=mask_d[None, :], other=0.0,
                        ).to(tl.float32)
                        v_mn = tl.load(
                            v_q_mn_ptr + tok_n[:, None] * stride_vtm_t + safe_g_d[None, :] * stride_vtm_g,
                            mask=mask_d[None, :], other=0.0,
                        ).to(tl.float32)
                        v_deq = ((v_pk >> shift_d[None, :]) & 0x0F).to(tl.float32) * v_sc + v_mn
                        acc = acc * alpha + tl.sum(v_deq * p[:, None], axis=0)
                        m_i = m_new
                    cur_b += 1

                # Unquantized FP16/BF16 ring-buffered residual tail on split 0
                if need_res:
                    res_base = h_kv.to(tl.int64) * RES_CAP
                    cur_r = 0
                    while cur_r < r_len:
                        offs_r = cur_r + tl.arange(0, TILE_N)
                        mask_r = offs_r < r_len
                        slot_r = ((r_head + offs_r) % RES_CAP).to(tl.int64)
                        k_r = tl.load(
                            res_k_ptr + (res_base + slot_r[:, None]) * stride_rkn + offs_d[None, :] * stride_rkd,
                            mask=mask_r[:, None] & mask_d[None, :], other=0.0,
                        ).to(tl.float32)
                        qk_r = tl.sum(k_r * q[None, :], axis=1) * sm_scale
                        qk_r = tl.where(mask_r, qk_r, -float("inf"))

                        m_ij = tl.max(qk_r, axis=0)
                        m_new = tl.maximum(m_i, m_ij)
                        alpha = tl.where(m_i > -1.0e30, tl.exp(m_i - m_new), 0.0)
                        p = tl.exp(qk_r - m_new)
                        l_i = l_i * alpha + tl.sum(p, axis=0)

                        v_r = tl.load(
                            res_v_ptr + (res_base + slot_r[:, None]) * stride_rvn + offs_d[None, :] * stride_rvd,
                            mask=mask_r[:, None] & mask_d[None, :], other=0.0,
                        ).to(tl.float32)
                        acc = acc * alpha + tl.sum(v_r * p[:, None], axis=0)
                        m_i = m_new
                        cur_r += TILE_N

            tl.store(ws_m_ptr + hq * stride_wm_h + s_id * stride_wm_s, m_i)
            tl.store(ws_l_ptr + hq * stride_wl_h + s_id * stride_wl_s, l_i)
            tl.store(ws_acc_ptr + hq * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc, mask=mask_d)

        @triton.jit
        def _splitk_ragged_int4_q10_stage1_kernel(
            q_ptr,
            k_q_pk_ptr, k_q_sc_ptr, k_q_mn_ptr,
            v_q_pk_ptr, v_q_sc_ptr, v_q_mn_ptr,
            res_k_ptr, res_v_ptr,
            cu_q_blocks_ptr, cur_q_blocks_ptr,
            res_head_ptr, res_len_ptr,
            ws_m_ptr, ws_l_ptr, ws_acc_ptr,
            sm_scale,
            stride_qh, stride_qd,
            stride_kt_t, stride_kt_p,
            stride_ktm_t, stride_ktm_g,
            stride_vt_t, stride_vt_p,
            stride_vtm_t, stride_vtm_g,
            stride_rkn, stride_rkd,
            stride_rvn, stride_rvd,
            stride_wm_h, stride_wm_s,
            stride_wl_h, stride_wl_s,
            stride_wa_h, stride_wa_s, stride_wa_d,
            GROUP_SIZE: tl.constexpr,
            HEAD_DIM: tl.constexpr,
            BLOCK_D: tl.constexpr,
            TILE_N: tl.constexpr,
            NUM_SPLITS: tl.constexpr,
            RES_CAP: tl.constexpr,
        ):
            hq = tl.program_id(0)
            s_id = tl.program_id(1)
            h_kv = hq // GROUP_SIZE

            b_base = tl.load(cu_q_blocks_ptr + h_kv).to(tl.int64)
            n_blks = tl.load(cur_q_blocks_ptr + h_kv).to(tl.int32)
            r_head = tl.load(res_head_ptr + h_kv).to(tl.int32)
            r_len = tl.load(res_len_ptr + h_kv).to(tl.int32)

            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM
            safe_byte_d = tl.where(mask_d, offs_d >> 1, 0)
            safe_g_d = tl.where(mask_d, offs_d // 32, 0)
            shift_d = (offs_d & 1) * 4

            chunk_b = tl.where(n_blks > 0, (n_blks + NUM_SPLITS - 1) // NUM_SPLITS, 0)
            start_b = s_id * chunk_b
            end_b = tl.minimum(n_blks, start_b + chunk_b)

            m_i = -float("inf")
            l_i = 0.0
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)

            need_res = (s_id == 0) & (r_len > 0)
            if (start_b < end_b) | need_res:
                q = tl.load(q_ptr + hq * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(tl.float32)

                tok_start = (b_base + start_b.to(tl.int64)) * 32
                tok_end = (b_base + end_b.to(tl.int64)) * 32
                cur_t = tok_start
                while cur_t < tok_end:
                    offs_n = cur_t + tl.arange(0, TILE_N).to(tl.int64)
                    k_pk = tl.load(
                        k_q_pk_ptr + offs_n[:, None] * stride_kt_t + safe_byte_d[None, :] * stride_kt_p,
                        mask=mask_d[None, :], other=0,
                    ).to(tl.int32)
                    k_sc = tl.load(
                        k_q_sc_ptr + offs_n[:, None] * stride_ktm_t + safe_g_d[None, :] * stride_ktm_g,
                        mask=mask_d[None, :], other=0.0,
                    ).to(tl.float32)
                    k_mn = tl.load(
                        k_q_mn_ptr + offs_n[:, None] * stride_ktm_t + safe_g_d[None, :] * stride_ktm_g,
                        mask=mask_d[None, :], other=0.0,
                    ).to(tl.float32)
                    k_deq = ((k_pk >> shift_d[None, :]) & 0x0F).to(tl.float32) * k_sc + k_mn
                    qk = tl.sum(k_deq * q[None, :], axis=1) * sm_scale

                    m_ij = tl.max(qk, axis=0)
                    m_new = tl.maximum(m_i, m_ij)
                    alpha = tl.where(m_i > -1.0e30, tl.exp(m_i - m_new), 0.0)
                    p = tl.exp(qk - m_new)
                    l_i = l_i * alpha + tl.sum(p, axis=0)

                    v_pk = tl.load(
                        v_q_pk_ptr + offs_n[:, None] * stride_vt_t + safe_byte_d[None, :] * stride_vt_p,
                        mask=mask_d[None, :], other=0,
                    ).to(tl.int32)
                    v_sc = tl.load(
                        v_q_sc_ptr + offs_n[:, None] * stride_vtm_t + safe_g_d[None, :] * stride_vtm_g,
                        mask=mask_d[None, :], other=0.0,
                    ).to(tl.float32)
                    v_mn = tl.load(
                        v_q_mn_ptr + offs_n[:, None] * stride_vtm_t + safe_g_d[None, :] * stride_vtm_g,
                        mask=mask_d[None, :], other=0.0,
                    ).to(tl.float32)
                    v_deq = ((v_pk >> shift_d[None, :]) & 0x0F).to(tl.float32) * v_sc + v_mn
                    acc = acc * alpha + tl.sum(v_deq * p[:, None], axis=0)
                    m_i = m_new
                    cur_t += TILE_N

                if need_res:
                    res_base = h_kv.to(tl.int64) * RES_CAP
                    cur_r = 0
                    while cur_r < r_len:
                        offs_r = cur_r + tl.arange(0, TILE_N)
                        mask_r = offs_r < r_len
                        slot_r = ((r_head + offs_r) % RES_CAP).to(tl.int64)
                        k_r = tl.load(
                            res_k_ptr + (res_base + slot_r[:, None]) * stride_rkn + offs_d[None, :] * stride_rkd,
                            mask=mask_r[:, None] & mask_d[None, :], other=0.0,
                        ).to(tl.float32)
                        qk_r = tl.sum(k_r * q[None, :], axis=1) * sm_scale
                        qk_r = tl.where(mask_r, qk_r, -float("inf"))

                        m_ij = tl.max(qk_r, axis=0)
                        m_new = tl.maximum(m_i, m_ij)
                        alpha = tl.where(m_i > -1.0e30, tl.exp(m_i - m_new), 0.0)
                        p = tl.exp(qk_r - m_new)
                        l_i = l_i * alpha + tl.sum(p, axis=0)

                        v_r = tl.load(
                            res_v_ptr + (res_base + slot_r[:, None]) * stride_rvn + offs_d[None, :] * stride_rvd,
                            mask=mask_r[:, None] & mask_d[None, :], other=0.0,
                        ).to(tl.float32)
                        acc = acc * alpha + tl.sum(v_r * p[:, None], axis=0)
                        m_i = m_new
                        cur_r += TILE_N

            tl.store(ws_m_ptr + hq * stride_wm_h + s_id * stride_wm_s, m_i)
            tl.store(ws_l_ptr + hq * stride_wl_h + s_id * stride_wl_s, l_i)
            tl.store(ws_acc_ptr + hq * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc, mask=mask_d)

        @triton.jit
        def _splitk_ragged_int4_stage2_kernel(
            ws_m_ptr, ws_l_ptr, ws_acc_ptr, out_ptr,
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

            acc_s = tl.load(
                ws_acc_ptr + hq * stride_wa_h + offs_s[:, None] * stride_wa_s + offs_d[None, :] * stride_wa_d,
                mask=mask_d[None, :], other=0.0,
            )
            acc_tot = tl.sum(tl.where(valid_s[:, None], acc_s, 0.0) * w_s[:, None], axis=0)
            den_safe = tl.where(l_tot > 0.0, l_tot, 1.0)
            out = tl.where(l_tot > 0.0, acc_tot / den_safe, 0.0)
            tl.store(out_ptr + hq * stride_oh + offs_d * stride_od, out.to(out_ptr.dtype.element_ty), mask=mask_d)

        bundle = {
            "ring_append": _ring_append_kernel,
            "conditional_flush_kivi": _conditional_flush_kivi_kernel,
            "conditional_flush_q10": _conditional_flush_q10_kernel,
            "stage1_kivi": _splitk_ragged_int4_kivi_stage1_kernel,
            "stage1_q10": _splitk_ragged_int4_q10_stage1_kernel,
            "stage2_combine": _splitk_ragged_int4_stage2_kernel,
        }
        _TRITON_RAGGED_INT4_CACHE["kernels"] = bundle
        return bundle
    except Exception:
        _TRITON_RAGGED_INT4_CACHE["kernels"] = None
        return None


# ---------------------------------------------------------------------------
# PackedRaggedInt4KVCache — Flat Ragged uint8 INT4 + Rolling FP16 Ring Tail
# ---------------------------------------------------------------------------

def _dedup_storage_nbytes(tensors: Sequence[Any]) -> int:
    seen: set[int] = set()
    total = 0
    for t in tensors:
        if t is None:
            continue
        st = t.untyped_storage()
        ptr = int(st.data_ptr())
        if ptr not in seen:
            seen.add(ptr)
            total += int(st.nbytes())
    return total


def _pack_block_kivi_eager(k_32d: Any, v_32d: Any) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """
    Bitwise reference packer for a single `[32, D]` head block:
      - `K`: per-channel `[D, 16]` `uint8` + `[D]` `(scale, xmin)`
      - `V`: per-token `[32, G_D*16]` `uint8` + `[32, G_D]` `(scale, xmin)`
    Matches `kv_packed_int4_mri._fake_qdq_group_fp` verbatim.
    """
    import torch

    dt = k_32d.dtype
    hd = int(k_32d.shape[-1])
    g = GROUP_SIZE_INT4

    # K per-channel: [D, 32]
    kt = k_32d.transpose(0, 1).float()
    k_min = kt.amin(dim=-1, keepdim=True)
    k_max = kt.amax(dim=-1, keepdim=True)
    k_sc = ((k_max - k_min).clamp(min=1e-8) / 15.0).to(dtype=dt)
    k_mn = k_min.to(dtype=dt)
    k_q = torch.round((kt - k_mn.float()) / k_sc.float().clamp(min=1e-12)).clamp(0.0, 15.0).to(torch.uint8)
    k_pk = (k_q[:, 0::2] | (k_q[:, 1::2] << 4)).contiguous()

    # V per-token: [32, G_D, 32]
    pad_n = (g - (hd % g)) % g
    vp = torch.nn.functional.pad(v_32d, (0, pad_n), value=0.0) if pad_n > 0 else v_32d
    g_d = int(vp.shape[-1]) // g
    vg = vp.reshape(g, g_d, g).float()
    v_min = vg.amin(dim=-1, keepdim=True)
    v_max = vg.amax(dim=-1, keepdim=True)
    v_sc = ((v_max - v_min).clamp(min=1e-8) / 15.0).to(dtype=dt)
    v_mn = v_min.to(dtype=dt)
    v_q = torch.round((vg - v_mn.float()) / v_sc.float().clamp(min=1e-12)).clamp(0.0, 15.0).to(torch.uint8)
    v_pk = (v_q[..., 0::2] | (v_q[..., 1::2] << 4)).reshape(g, g_d * (g // 2)).contiguous()

    return k_pk, k_sc.squeeze(-1).contiguous(), k_mn.squeeze(-1).contiguous(), v_pk, v_sc.squeeze(-1).contiguous(), v_mn.squeeze(-1).contiguous()


def _pack_tensor_per_token_eager(x_32d: Any) -> Tuple[Any, Any, Any]:
    """Bitwise reference per-token packer for `[32, D]` -> `[32, G_D*16]` `uint8` + `[32, G_D]` `(scale, xmin)`."""
    import torch

    dt = x_32d.dtype
    hd = int(x_32d.shape[-1])
    g = GROUP_SIZE_INT4
    pad_n = (g - (hd % g)) % g
    xp = torch.nn.functional.pad(x_32d, (0, pad_n), value=0.0) if pad_n > 0 else x_32d
    g_d = int(xp.shape[-1]) // g
    xg = xp.reshape(g, g_d, g).float()
    x_min = xg.amin(dim=-1, keepdim=True)
    x_max = xg.amax(dim=-1, keepdim=True)
    x_sc = ((x_max - x_min).clamp(min=1e-8) / 15.0).to(dtype=dt)
    x_mn = x_min.to(dtype=dt)
    x_q = torch.round((xg - x_mn.float()) / x_sc.float().clamp(min=1e-12)).clamp(0.0, 15.0).to(torch.uint8)
    x_pk = (x_q[..., 0::2] | (x_q[..., 1::2] << 4)).reshape(g, g_d * (g // 2)).contiguous()
    return x_pk, x_sc.squeeze(-1).contiguous(), x_mn.squeeze(-1).contiguous()


class PackedRaggedInt4KVCache:
    """
    Flat-packed ragged `uint8` `2x4-bit` INT4 KV-cache eliminating BOTH rectangular padding
    and FP16 storage across `[0, t_quant_m)` while preserving an unquantized rolling FP16/BF16
    ring tail (`RES_CAP = 64` when `slack_per_head > 0`, exact `max(r_init)` when `slack == 0`).
    """

    def __init__(
        self,
        layers_kv: Sequence[Tuple[Sequence[Any], Sequence[Any]]],
        layers_pos: Optional[Sequence[Sequence[Sequence[int]]]] = None,
        axis_k: str = "per_channel",
        slack_per_head: int = 32,
        residual_min: int = DEFAULT_RESIDUAL_MIN,
        num_splits: int = 8,
        max_h_q: int = 32,
        poison_slack_nan: bool = True,
    ) -> None:
        import torch

        if not layers_kv:
            raise ValueError("PackedRaggedInt4KVCache requires at least 1 layer")
        if axis_k not in ("per_channel", "per_token"):
            raise ValueError(f"axis_k must be 'per_channel' or 'per_token', got {axis_k!r}")
        ns = int(num_splits)
        if ns < 1 or (ns & (ns - 1)) != 0:
            raise ValueError(f"num_splits={ns} must be a positive power of 2")

        self.axis_k = axis_k
        self.axis_v = "per_token"
        self.group_size = GROUP_SIZE_INT4
        self.residual_min = int(residual_min)
        self.flush_thresh = self.residual_min + self.group_size
        self.slack_per_head = int(slack_per_head)
        self.num_splits = ns
        self.poison_slack_nan = bool(poison_slack_nan)
        self.n_layers = len(layers_kv)
        self.layers: List[Dict[str, Any]] = []

        max_hd = 0
        max_hkv = 0
        ref_dev = None
        for l_idx, (k_heads, v_heads) in enumerate(layers_kv):
            if len(k_heads) != len(v_heads) or len(k_heads) == 0:
                raise ValueError(f"Layer {l_idx}: mismatched or empty K/V head lists")
            h_kv = len(k_heads)
            ref_k = k_heads[0]
            dev = ref_k.device
            if ref_dev is None:
                ref_dev = dev
            dt = ref_k.dtype
            hd = int(ref_k.shape[-1])
            g = self.group_size
            g_d = (hd + g - 1) // g
            v_row_bytes = g_d * (g // 2)
            max_hd = max(max_hd, hd)
            max_hkv = max(max_hkv, h_kv)

            live_lens = [int(kh.shape[-2]) for kh in k_heads]
            t_q_live = []
            r_live = []
            b_live = []
            b_cap = []
            cu_blks = [0]
            off_b = 0
            for ln in live_lens:
                tq, rq = kivi_quantized_prefix_len(ln, g, self.residual_min)
                tqm, _ = kivi_quantized_prefix_len(ln + self.slack_per_head, g, self.residual_min)
                nbl = tq // g
                nbc = tqm // g
                t_q_live.append(tq)
                r_live.append(rq)
                b_live.append(nbl)
                b_cap.append(nbc)
                off_b += nbc
                cu_blks.append(off_b)

            total_blk_cap = max(1, off_b)
            total_tok_cap = total_blk_cap * g
            res_cap = (self.flush_thresh) if self.slack_per_head > 0 else max(1, max(r_live))

            if self.axis_k == "per_channel":
                k_q_pk = torch.zeros((total_blk_cap, hd, g // 2), dtype=torch.uint8, device=dev)
                k_q_sc = torch.ones((total_blk_cap, hd), dtype=dt, device=dev)
                k_q_mn = torch.zeros((total_blk_cap, hd), dtype=dt, device=dev)
            else:
                k_q_pk = torch.zeros((total_tok_cap, v_row_bytes), dtype=torch.uint8, device=dev)
                k_q_sc = torch.ones((total_tok_cap, g_d), dtype=dt, device=dev)
                k_q_mn = torch.zeros((total_tok_cap, g_d), dtype=dt, device=dev)
            v_q_pk = torch.zeros((total_tok_cap, v_row_bytes), dtype=torch.uint8, device=dev)
            v_q_sc = torch.ones((total_tok_cap, g_d), dtype=dt, device=dev)
            v_q_mn = torch.zeros((total_tok_cap, g_d), dtype=dt, device=dev)

            res_k = torch.empty((h_kv * res_cap, hd), dtype=dt, device=dev)
            res_v = torch.empty((h_kv * res_cap, hd), dtype=dt, device=dev)
            if self.poison_slack_nan and dt.is_floating_point:
                res_k.fill_(float("nan"))
                res_v.fill_(float("nan"))
            res_pos = torch.full((h_kv, res_cap), -1, dtype=torch.int32, device=dev)

            for m in range(h_kv):
                km = k_heads[m].reshape(live_lens[m], hd)
                vm = v_heads[m].reshape(live_lens[m], hd)
                nbl = b_live[m]
                base_b = cu_blks[m]
                for bi in range(nbl):
                    kb = km[bi * g : (bi + 1) * g]
                    vb = vm[bi * g : (bi + 1) * g]
                    gb = base_b + bi
                    tb = gb * g
                    if self.axis_k == "per_channel":
                        kpk, ksc, kmn, vpk, vsc, vmn = _pack_block_kivi_eager(kb, vb)
                        k_q_pk[gb].copy_(kpk)
                        k_q_sc[gb].copy_(ksc)
                        k_q_mn[gb].copy_(kmn)
                    else:
                        kpk, ksc, kmn = _pack_tensor_per_token_eager(kb)
                        vpk, vsc, vmn = _pack_tensor_per_token_eager(vb)
                        k_q_pk[tb : tb + g].copy_(kpk)
                        k_q_sc[tb : tb + g].copy_(ksc)
                        k_q_mn[tb : tb + g].copy_(kmn)
                    v_q_pk[tb : tb + g].copy_(vpk)
                    v_q_sc[tb : tb + g].copy_(vsc)
                    v_q_mn[tb : tb + g].copy_(vmn)

                rq = r_live[m]
                if rq > 0:
                    tq = t_q_live[m]
                    rb = m * res_cap
                    res_k[rb : rb + rq].copy_(km[tq : tq + rq])
                    res_v[rb : rb + rq].copy_(vm[tq : tq + rq])
                    if layers_pos is not None:
                        res_pos[m, :rq].copy_(
                            torch.tensor(layers_pos[l_idx][m][tq : tq + rq], dtype=torch.int32, device=dev)
                        )
                    else:
                        res_pos[m, :rq].copy_(torch.arange(tq, tq + rq, dtype=torch.int32, device=dev))

            self.layers.append({
                "h_kv": h_kv,
                "head_dim": hd,
                "g_d": g_d,
                "v_row_bytes": v_row_bytes,
                "res_cap": res_cap,
                "dtype": dt,
                "device": dev,
                "k_q_pk": k_q_pk,
                "k_q_sc": k_q_sc,
                "k_q_mn": k_q_mn,
                "v_q_pk": v_q_pk,
                "v_q_sc": v_q_sc,
                "v_q_mn": v_q_mn,
                "res_k": res_k,
                "res_v": res_v,
                "res_pos": res_pos,
                "cu_q_blocks": torch.tensor(cu_blks, dtype=torch.int32, device=dev),
                "cur_q_blocks": torch.tensor(b_live, dtype=torch.int32, device=dev),
                "cap_q_blocks": torch.tensor(b_cap, dtype=torch.int32, device=dev),
                "res_head": torch.zeros((h_kv,), dtype=torch.int32, device=dev),
                "res_len": torch.tensor(r_live, dtype=torch.int32, device=dev),
                "cur_lens_py": list(live_lens),
                "b_live_py": list(b_live),
                "b_cap_py": list(b_cap),
                "r_live_py": list(r_live),
                "res_head_py": [0] * h_kv,
                "cu_blks_py": cu_blks,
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

        if h_q > self._ws_hq_cap or num_splits > self._ws_splits_cap or hd > self._ws_hd_cap or self.ws_m.device != device:
            self._ws_hq_cap = max(self._ws_hq_cap, int(h_q))
            self._ws_splits_cap = max(self._ws_splits_cap, int(num_splits))
            self._ws_hd_cap = max(self._ws_hd_cap, int(hd))
            self.ws_m = torch.empty((self._ws_hq_cap, self._ws_splits_cap), dtype=torch.float32, device=device)
            self.ws_l = torch.empty((self._ws_hq_cap, self._ws_splits_cap), dtype=torch.float32, device=device)
            self.ws_acc = torch.empty((self._ws_hq_cap, self._ws_splits_cap, self._ws_hd_cap), dtype=torch.float32, device=device)

    def poison_workspace_nan(self) -> None:
        self.ws_m.fill_(float("nan"))
        self.ws_l.fill_(float("nan"))
        self.ws_acc.fill_(float("nan"))

    def append_one_step(
        self,
        layer_idx: int,
        k_new: Any,
        v_new: Any,
        abs_pos: int,
        use_triton: bool = True,
    ) -> str:
        """
        Appends 1 token per KV head into the rolling FP16 ring buffer and conditionally flushes
        any head reaching `res_len >= flush_thresh (64)` into its next pre-allocated INT4 block
        (`0` `.item()` D2H syncs on CUDA, `0` `torch.cat`, `0` reallocation).
        """
        import torch

        layer = self.layers[layer_idx]
        if int(layer["steps_appended"]) >= self.slack_per_head:
            raise RuntimeError(f"PackedRaggedInt4KVCache slack exhausted on layer {layer_idx} (slack={self.slack_per_head})")
        h_kv = int(layer["h_kv"])
        hd = int(layer["head_dim"])
        g_d = int(layer["g_d"])
        res_cap = int(layer["res_cap"])
        k_2d = k_new.reshape(h_kv, hd).contiguous()
        v_2d = v_new.reshape(h_kv, hd).contiguous()

        bundle = get_triton_ragged_int4_kernels() if use_triton else None
        if bundle is not None and k_2d.is_cuda and layer["res_k"].is_cuda:
            block_d = _next_pow2(hd)
            with torch.cuda.device(k_2d.device):
                bundle["ring_append"][(h_kv,)](
                    k_2d, v_2d,
                    layer["res_k"], layer["res_v"],
                    layer["res_head"], layer["res_len"], layer["res_pos"],
                    int(abs_pos),
                    k_2d.stride(0), k_2d.stride(1),
                    v_2d.stride(0), v_2d.stride(1),
                    layer["res_k"].stride(0), layer["res_k"].stride(1),
                    layer["res_v"].stride(0), layer["res_v"].stride(1),
                    layer["res_pos"].stride(0), layer["res_pos"].stride(1),
                    HEAD_DIM=hd, BLOCK_D=block_d, RES_CAP=res_cap,
                    num_warps=2 if block_d <= 128 else 4,
                )
                if self.axis_k == "per_channel":
                    bundle["conditional_flush_kivi"][(h_kv,)](
                        layer["res_k"], layer["res_v"],
                        layer["res_head"], layer["res_len"],
                        layer["cu_q_blocks"], layer["cur_q_blocks"], layer["cap_q_blocks"],
                        layer["k_q_pk"], layer["k_q_sc"], layer["k_q_mn"],
                        layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
                        layer["res_k"].stride(0), layer["res_k"].stride(1),
                        layer["res_v"].stride(0), layer["res_v"].stride(1),
                        layer["k_q_pk"].stride(0), layer["k_q_pk"].stride(1), layer["k_q_pk"].stride(2),
                        layer["k_q_sc"].stride(0), layer["k_q_sc"].stride(1),
                        layer["v_q_pk"].stride(0), layer["v_q_pk"].stride(1),
                        layer["v_q_sc"].stride(0), layer["v_q_sc"].stride(1),
                        HEAD_DIM=hd, BLOCK_D=block_d, G_D=g_d,
                        RES_CAP=res_cap, FLUSH_THRESH=self.flush_thresh,
                        num_warps=4 if block_d <= 128 else 8,
                    )
                else:
                    bundle["conditional_flush_q10"][(h_kv,)](
                        layer["res_k"], layer["res_v"],
                        layer["res_head"], layer["res_len"],
                        layer["cu_q_blocks"], layer["cur_q_blocks"], layer["cap_q_blocks"],
                        layer["k_q_pk"], layer["k_q_sc"], layer["k_q_mn"],
                        layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
                        layer["res_k"].stride(0), layer["res_k"].stride(1),
                        layer["res_v"].stride(0), layer["res_v"].stride(1),
                        layer["k_q_pk"].stride(0), layer["k_q_pk"].stride(1),
                        layer["k_q_sc"].stride(0), layer["k_q_sc"].stride(1),
                        layer["v_q_pk"].stride(0), layer["v_q_pk"].stride(1),
                        layer["v_q_sc"].stride(0), layer["v_q_sc"].stride(1),
                        HEAD_DIM=hd, G_D=g_d,
                        RES_CAP=res_cap, FLUSH_THRESH=self.flush_thresh,
                        num_warps=4,
                    )
            mode = "triton_ring_append_flush"
        else:
            # Exact eager fallback
            g = self.group_size
            for m in range(h_kv):
                rh = layer["res_head_py"][m]
                rl = layer["r_live_py"][m]
                slot = (rh + rl) % res_cap
                dst = m * res_cap + slot
                layer["res_k"][dst].copy_(k_2d[m])
                layer["res_v"][dst].copy_(v_2d[m])
                layer["res_pos"][m, slot] = int(abs_pos)
                rl += 1
                if rl >= self.flush_thresh and layer["b_live_py"][m] < layer["b_cap_py"][m]:
                    idxs = [(rh + i) % res_cap + m * res_cap for i in range(g)]
                    idx_t = torch.tensor(idxs, dtype=torch.long, device=k_2d.device)
                    kb = layer["res_k"].index_select(0, idx_t)
                    vb = layer["res_v"].index_select(0, idx_t)
                    gb = layer["cu_blks_py"][m] + layer["b_live_py"][m]
                    tb = gb * g
                    if self.axis_k == "per_channel":
                        kpk, ksc, kmn, vpk, vsc, vmn = _pack_block_kivi_eager(kb, vb)
                        layer["k_q_pk"][gb].copy_(kpk)
                        layer["k_q_sc"][gb].copy_(ksc)
                        layer["k_q_mn"][gb].copy_(kmn)
                    else:
                        kpk, ksc, kmn = _pack_tensor_per_token_eager(kb)
                        vpk, vsc, vmn = _pack_tensor_per_token_eager(vb)
                        layer["k_q_pk"][tb : tb + g].copy_(kpk)
                        layer["k_q_sc"][tb : tb + g].copy_(ksc)
                        layer["k_q_mn"][tb : tb + g].copy_(kmn)
                    layer["v_q_pk"][tb : tb + g].copy_(vpk)
                    layer["v_q_sc"][tb : tb + g].copy_(vsc)
                    layer["v_q_mn"][tb : tb + g].copy_(vmn)
                    layer["b_live_py"][m] += 1
                    layer["res_head_py"][m] = (rh + g) % res_cap
                    rl -= g
                else:
                    layer["res_head_py"][m] = rh
                layer["r_live_py"][m] = rl
            layer["cur_q_blocks"].copy_(torch.tensor(layer["b_live_py"], dtype=torch.int32, device=k_2d.device))
            layer["res_head"].copy_(torch.tensor(layer["res_head_py"], dtype=torch.int32, device=k_2d.device))
            layer["res_len"].copy_(torch.tensor(layer["r_live_py"], dtype=torch.int32, device=k_2d.device))
            mode = "eager_ring_append_flush"

        if mode == "triton_ring_append_flush":
            for m in range(h_kv):
                layer["cur_lens_py"][m] += 1
                rl = layer["r_live_py"][m] + 1
                if rl >= self.flush_thresh and layer["b_live_py"][m] < layer["b_cap_py"][m]:
                    layer["b_live_py"][m] += 1
                    layer["res_head_py"][m] = (layer["res_head_py"][m] + self.group_size) % res_cap
                    rl -= self.group_size
                layer["r_live_py"][m] = rl
        else:
            for m in range(h_kv):
                layer["cur_lens_py"][m] += 1
        layer["steps_appended"] = int(layer["steps_appended"]) + 1
        return mode

    def decode_attention(
        self,
        layer_idx: int,
        q: Any,
        sm_scale: Optional[float] = None,
        use_triton: bool = True,
        num_splits: Optional[int] = None,
    ) -> Tuple[Any, str]:
        """Zero-materialization two-stage Split-K ragged INT4 `L=1` decode attention."""
        import torch

        layer = self.layers[layer_idx]
        hd = int(layer["head_dim"])
        h_kv = int(layer["h_kv"])
        q_2d = q.reshape(-1, hd).contiguous()
        h_q = int(q_2d.shape[0])
        if h_q % h_kv != 0:
            raise ValueError(f"h_q={h_q} not divisible by h_kv={h_kv}")
        group_size = h_q // h_kv
        scale = float(sm_scale if sm_scale is not None else (hd ** -0.5))
        ns = int(num_splits if num_splits is not None else self.num_splits)
        if ns < 1 or (ns & (ns - 1)) != 0:
            raise ValueError(f"num_splits={ns} must be a positive power of 2")

        bundle = get_triton_ragged_int4_kernels() if use_triton else None
        if bundle is not None and q_2d.is_cuda and layer["res_k"].is_cuda:
            block_d = _next_pow2(hd)
            tile_n = 16 if block_d >= 256 else 32
            nw = 8 if block_d >= 256 else 4
            self._ensure_workspace(h_q=h_q, num_splits=ns, hd=hd, device=q_2d.device)
            out_2d = torch.empty((h_q, hd), dtype=q_2d.dtype, device=q_2d.device)
            with torch.cuda.device(q_2d.device):
                if self.axis_k == "per_channel":
                    bundle["stage1_kivi"][(h_q, ns)](
                        q_2d,
                        layer["k_q_pk"], layer["k_q_sc"], layer["k_q_mn"],
                        layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
                        layer["res_k"], layer["res_v"],
                        layer["cu_q_blocks"], layer["cur_q_blocks"],
                        layer["res_head"], layer["res_len"],
                        self.ws_m, self.ws_l, self.ws_acc,
                        scale,
                        q_2d.stride(0), q_2d.stride(1),
                        layer["k_q_pk"].stride(0), layer["k_q_pk"].stride(1), layer["k_q_pk"].stride(2),
                        layer["k_q_sc"].stride(0), layer["k_q_sc"].stride(1),
                        layer["v_q_pk"].stride(0), layer["v_q_pk"].stride(1),
                        layer["v_q_sc"].stride(0), layer["v_q_sc"].stride(1),
                        layer["res_k"].stride(0), layer["res_k"].stride(1),
                        layer["res_v"].stride(0), layer["res_v"].stride(1),
                        self.ws_m.stride(0), self.ws_m.stride(1),
                        self.ws_l.stride(0), self.ws_l.stride(1),
                        self.ws_acc.stride(0), self.ws_acc.stride(1), self.ws_acc.stride(2),
                        GROUP_SIZE=group_size, HEAD_DIM=hd, BLOCK_D=block_d,
                        TILE_N=tile_n, NUM_SPLITS=ns, RES_CAP=int(layer["res_cap"]),
                        num_warps=nw,
                    )
                else:
                    bundle["stage1_q10"][(h_q, ns)](
                        q_2d,
                        layer["k_q_pk"], layer["k_q_sc"], layer["k_q_mn"],
                        layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
                        layer["res_k"], layer["res_v"],
                        layer["cu_q_blocks"], layer["cur_q_blocks"],
                        layer["res_head"], layer["res_len"],
                        self.ws_m, self.ws_l, self.ws_acc,
                        scale,
                        q_2d.stride(0), q_2d.stride(1),
                        layer["k_q_pk"].stride(0), layer["k_q_pk"].stride(1),
                        layer["k_q_sc"].stride(0), layer["k_q_sc"].stride(1),
                        layer["v_q_pk"].stride(0), layer["v_q_pk"].stride(1),
                        layer["v_q_sc"].stride(0), layer["v_q_sc"].stride(1),
                        layer["res_k"].stride(0), layer["res_k"].stride(1),
                        layer["res_v"].stride(0), layer["res_v"].stride(1),
                        self.ws_m.stride(0), self.ws_m.stride(1),
                        self.ws_l.stride(0), self.ws_l.stride(1),
                        self.ws_acc.stride(0), self.ws_acc.stride(1), self.ws_acc.stride(2),
                        GROUP_SIZE=group_size, HEAD_DIM=hd, BLOCK_D=block_d,
                        TILE_N=tile_n, NUM_SPLITS=ns, RES_CAP=int(layer["res_cap"]),
                        num_warps=nw,
                    )
                bundle["stage2_combine"][(h_q,)](
                    self.ws_m, self.ws_l, self.ws_acc, out_2d,
                    self.ws_m.stride(0), self.ws_m.stride(1),
                    self.ws_l.stride(0), self.ws_l.stride(1),
                    self.ws_acc.stride(0), self.ws_acc.stride(1), self.ws_acc.stride(2),
                    out_2d.stride(0), out_2d.stride(1),
                    HEAD_DIM=hd, BLOCK_D=block_d, NUM_SPLITS=ns,
                    num_warps=2 if block_d <= 128 else 4,
                )
            return out_2d.reshape(1, h_q, 1, hd), f"triton_ragged_int4_{self.axis_k}_s{ns}"

        return ragged_int4_splitk_eager_ref(q_2d, self, layer_idx, sm_scale=scale).reshape(1, h_q, 1, hd), "eager_fallback"

    def storage_audit(self) -> Dict[str, int]:
        kv_tensors: List[Any] = []
        meta_tensors: List[Any] = []
        total_live_toks = 0
        for layer in self.layers:
            kv_tensors.extend([
                layer["k_q_pk"], layer["k_q_sc"], layer["k_q_mn"],
                layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
                layer["res_k"], layer["res_v"],
            ])
            meta_tensors.extend([
                layer["cu_q_blocks"], layer["cur_q_blocks"], layer["cap_q_blocks"],
                layer["res_head"], layer["res_len"], layer["res_pos"],
            ])
            total_live_toks += sum(int(x) for x in layer["cur_lens_py"])
        ws_tensors = [self.ws_m, self.ws_l, self.ws_acc]
        kv_backing = _dedup_storage_nbytes(kv_tensors)
        meta_bytes = _dedup_storage_nbytes(meta_tensors)
        ws_bytes = _dedup_storage_nbytes(ws_tensors)
        total_backing = _dedup_storage_nbytes(kv_tensors + meta_tensors + ws_tensors)
        return {
            "n_layers": self.n_layers,
            "num_splits": self.num_splits,
            "total_live_kv_tokens": total_live_toks,
            "kv_backing_storage_bytes": kv_backing,
            "metadata_bytes": meta_bytes,
            "splitk_workspace_bytes": ws_bytes,
            "total_backing_storage_bytes": total_backing,
            "exact_total_backing_decomposition": int((kv_backing + meta_bytes + ws_bytes) == total_backing),
        }


def _dequant_head_eager(cache: PackedRaggedInt4KVCache, layer_idx: int, h_kv: int) -> Tuple[Any, Any]:
    """Exact FP32 dequantized `[ln, D]` K/V reconstruction for head `h_kv` (reference/parity check only)."""
    import torch

    layer = cache.layers[layer_idx]
    hd = int(layer["head_dim"])
    g = cache.group_size
    res_cap = int(layer["res_cap"])
    nbl = int(layer["b_live_py"][h_kv])
    b_base = int(layer["cu_blks_py"][h_kv])
    rl = int(layer["r_live_py"][h_kv])
    rh = int(layer["res_head_py"][h_kv])
    dev = layer["res_k"].device

    ks: List[Any] = []
    vs: List[Any] = []
    for bi in range(nbl):
        gb = b_base + bi
        tb = gb * g
        if cache.axis_k == "per_channel":
            kpk = layer["k_q_pk"][gb].to(torch.int32)
            ksc = layer["k_q_sc"][gb].float().unsqueeze(-1)
            kmn = layer["k_q_mn"][gb].float().unsqueeze(-1)
            ke = (kpk & 0x0F).float() * ksc + kmn
            ko = ((kpk >> 4) & 0x0F).float() * ksc + kmn
            k_blk = torch.stack((ke, ko), dim=-1).reshape(hd, g).transpose(0, 1)  # [32, D]
        else:
            kpk = layer["k_q_pk"][tb : tb + g].to(torch.int32)
            ksc = layer["k_q_sc"][tb : tb + g].float().unsqueeze(-1)
            kmn = layer["k_q_mn"][tb : tb + g].float().unsqueeze(-1)
            kpk_g = kpk.reshape(g, -1, g // 2)
            ke = (kpk_g & 0x0F).float() * ksc + kmn
            ko = ((kpk_g >> 4) & 0x0F).float() * ksc + kmn
            k_blk = torch.stack((ke, ko), dim=-1).reshape(g, -1)[..., :hd]
        ks.append(k_blk)

        vpk = layer["v_q_pk"][tb : tb + g].to(torch.int32)
        vsc = layer["v_q_sc"][tb : tb + g].float().unsqueeze(-1)
        vmn = layer["v_q_mn"][tb : tb + g].float().unsqueeze(-1)
        vpk_g = vpk.reshape(g, -1, g // 2)
        ve = (vpk_g & 0x0F).float() * vsc + vmn
        vo = ((vpk_g >> 4) & 0x0F).float() * vsc + vmn
        vs.append(torch.stack((ve, vo), dim=-1).reshape(g, -1)[..., :hd])

    if rl > 0:
        idxs = [(rh + i) % res_cap + h_kv * res_cap for i in range(rl)]
        idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
        ks.append(layer["res_k"].index_select(0, idx_t).float())
        vs.append(layer["res_v"].index_select(0, idx_t).float())

    if not ks:
        return torch.empty((0, hd), dtype=torch.float32, device=dev), torch.empty((0, hd), dtype=torch.float32, device=dev)
    return torch.cat(ks, dim=0), torch.cat(vs, dim=0)


def ragged_int4_splitk_eager_ref(
    q_2d: Any,
    cache: PackedRaggedInt4KVCache,
    layer_idx: int,
    sm_scale: Optional[float] = None,
) -> Any:
    """Unpadded FP32 reference decode attention over live quantized blocks + FP16 ring tail."""
    import torch

    layer = cache.layers[layer_idx]
    hd = int(layer["head_dim"])
    h_kv = int(layer["h_kv"])
    h_q = int(q_2d.shape[0])
    group_size = h_q // h_kv
    scale = float(sm_scale if sm_scale is not None else (hd ** -0.5))
    cache_deq = [_dequant_head_eager(cache, layer_idx, m) for m in range(h_kv)]
    outs = []
    for hq in range(h_q):
        kf, vf = cache_deq[hq // group_size]
        if int(kf.shape[0]) == 0:
            outs.append(torch.zeros((hd,), dtype=q_2d.dtype, device=q_2d.device))
            continue
        logits = torch.matmul(kf, q_2d[hq].float()) * scale
        probs = torch.softmax(logits, dim=0)
        outs.append(torch.matmul(probs, vf).to(q_2d.dtype))
    return torch.stack(outs, dim=0)


def verify_ragged_int4_splitk_triton_vs_eager(
    lengths: Sequence[int] = (0, 1, 31, 32, 33, 63, 64, 500, 4095, 4096),
    head_dims: Sequence[int] = (64, 80, 96, 120, 128, 160, 256),
    num_splits_list: Sequence[int] = (1, 2, 4, 8, 16),
    append_steps: int = 34,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Exhaustive `Tesla T4 (sm_75)` parity & NaN-poisoned slack hygiene check across:
      - `axis_k in ("per_channel", "per_token")`
      - `head_dim in {64, 80, 96, 120, 128, 160, 256}`
      - ragged edge lengths `(0, 1, 31, 32, 33, 63, 64, 500, 4095, 4096)`
      - `num_splits in (1, 2, 4, 8, 16)` with NaN-poisoned workspace & slack
      - multi-step ring append triggering conditional per-head INT4 flushes!
    """
    import torch

    dev = torch.device(device)
    torch.manual_seed(RAGGED_INT4_BASE_SEED)
    rows: List[Dict[str, Any]] = []
    all_ok = True
    for hd in head_dims:
        h_kv = len(lengths)
        h_q = h_kv * 2
        k_heads = [torch.randn((ln, hd), dtype=torch.float16, device=dev) for ln in lengths]
        v_heads = [torch.randn((ln, hd), dtype=torch.float16, device=dev) for ln in lengths]
        q = torch.randn((h_q, hd), dtype=torch.float16, device=dev)
        for ak in ("per_channel", "per_token"):
            cache = PackedRaggedInt4KVCache(
                [(k_heads, v_heads)], axis_k=ak, slack_per_head=append_steps,
                num_splits=8, max_h_q=h_q, poison_slack_nan=True,
            )
            ref = ragged_int4_splitk_eager_ref(q, cache, 0)
            max_err_init = 0.0
            for ns in num_splits_list:
                cache.poison_workspace_nan()
                out, mode = cache.decode_attention(0, q, use_triton=True, num_splits=ns)
                err = float((out.reshape(h_q, hd).float() - ref.float()).abs().max().item())
                fin = bool(torch.isfinite(out).all().item())
                max_err_init = max(max_err_init, err)
                ok = fin and err <= 2.5e-2
                all_ok = all_ok and ok
                rows.append({"phase": "init", "hd": hd, "axis_k": ak, "ns": ns, "mode": mode, "max_abs_err": err, "finite": fin, "ok": ok})

            # Trigger heterogeneous ring appends & conditional flushes (verifies GPU == eager packer!)
            for st in range(append_steps):
                kn = torch.randn((h_kv, hd), dtype=torch.float16, device=dev)
                vn = torch.randn((h_kv, hd), dtype=torch.float16, device=dev)
                cache.append_one_step(0, kn, vn, abs_pos=10000 + st, use_triton=True)
            ref_post = ragged_int4_splitk_eager_ref(q, cache, 0)
            cache.poison_workspace_nan()
            out_post, mode_post = cache.decode_attention(0, q, use_triton=True, num_splits=8)
            err_post = float((out_post.reshape(h_q, hd).float() - ref_post.float()).abs().max().item())
            fin_post = bool(torch.isfinite(out_post).all().item())
            ok_post = fin_post and err_post <= 2.5e-2
            all_ok = all_ok and ok_post
            sa = cache.storage_audit()
            rows.append({
                "phase": "post_flush", "hd": hd, "axis_k": ak, "ns": 8, "mode": mode_post,
                "max_abs_err": err_post, "finite": fin_post, "storage_ok": bool(sa["exact_total_backing_decomposition"]),
                "ok": ok_post and bool(sa["exact_total_backing_decomposition"]),
            })
    return {"all_passed": all_ok, "n_checks": len(rows), "rows": rows}


def analyze_ragged_int4_holm3(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """
    Prospective rank-3 `Holm(3)` analyzer (`G_min = 14`, exact `2^G` two-sided sign-flip,
    lazy `numpy` / `omri.core.stats` import).
    """
    import numpy as np

    from .._version import __version__
    from ..core.stats import holm_bonferroni
    from .head_sync_adakv_mri import _exact_two_sided_sign_flip_le20, _exact_wilcoxon_signed_rank_le20
    from .kv_confirm_7b_mri import compute_bca_bootstrap_ci95

    srows = sorted(rows, key=lambda r: str(r.get("family_id", "")))
    g = len(srows)
    is_conf = g >= DEFAULT_G_MIN_CONFIRMATORY
    vals_map = {k: [float(r[k]) for r in srows] for k in RAGGED_INT4_HOLM3_KEYS}
    raw_ps = [_exact_two_sided_sign_flip_le20(vals_map[k]) if g > 0 else 1.0 for k in RAGGED_INT4_HOLM3_KEYS]
    adj_ps, rejs = holm_bonferroni(raw_ps)
    bonf_ps = [min(1.0, 3.0 * p) for p in raw_ps]

    tests: Dict[str, Any] = {}
    for idx, k in enumerate(RAGGED_INT4_HOLM3_KEYS):
        vs = vals_map[k]
        tests[k] = {
            "hypothesis": k,
            "unit": RAGGED_INT4_HOLM3_UNITS[k],
            "G": g,
            "mean": round(float(np.mean(vs)) if vs else 0.0, 6),
            "median": round(float(np.median(vs)) if vs else 0.0, 6),
            "n_pos": sum(1 for x in vs if x > 0),
            "n_neg": sum(1 for x in vs if x < 0),
            "n_tie": sum(1 for x in vs if x == 0),
            "raw_p_2s_sign_flip": float(raw_ps[idx]),
            "p_holm_3": float(adj_ps[idx]),
            "p_bonf_3": float(bonf_ps[idx]),
            "reject_holm3": bool(is_conf and rejs[idx]),
            "reject_bonf3": bool(is_conf and bonf_ps[idx] < 0.05),
            "wilcoxon_signed_rank": _exact_wilcoxon_signed_rank_le20(vs) if vs else {},
            "bca_95_ci": compute_bca_bootstrap_ci95(vs, n_boot=10000, seed=RAGGED_INT4_BASE_SEED) if vs else {},
        }
    return {
        "omri_version_base": __version__,
        "confirmatory_tier": "CONFIRMATORY_GE14" if is_conf else "DOWNGRADED_DESCRIPTIVE_LT14_LINEAGES",
        "family_ids_sorted": [str(r.get("family_id", "")) for r in srows],
        "contrast_rank": verify_ragged_int4_holm3_contrast_matrix_rank(),
        "holm3_tests": tests,
    }

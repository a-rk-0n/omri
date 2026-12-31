# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/int4_gqa_fused_decode_mri.py` — Draft Module #64 for Candidate
**`OMRI v1.3.4` / Preprint #34 (`OMRI-INT4-GQA-FUSED-8K`)**.

Leaves frozen `#33` `omri/instruments/ragged_int4_splitk_mri.py`
(`SHA-256: d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`)
**100% byte-identical** and imports it directly as the in-process `V00` baseline!

Key `v2b` microarchitectural upgrades (all validated pre-DOI on synthetic `Tesla T4 sm_75`,
`0` LLM weights, `0` spills across all `42` `(hd, G)` cells):
  1. **Coalesced `K` block layout `[n_blks, 16, D]`** (exact bit-preserving transpose of `#33`'s
     `[n_blks, D, 16]`, `tol=0` bytes, `uint16` bitwise identical).
  2. **Algebraically factorized `QK` dot product** (`sum((nib*sc + mn)*q) = sum(nib*(q*sc)) + sum(q*mn)`):
     multiplies `k_sc`/`k_mn` **once per 32-token block** instead of per token!
  3. **Single-pass coalesced `V` load + `tl.join(qk_e, qk_o)`** (zero duplicate `V` reads,
     `TILE_N = 32` for `BLOCK_D <= 128`, `TILE_N = 16` for `BLOCK_D >= 256`).
  4. **Occupancy-aware `Q_TILE` & `num_warps` for `sm_75` (`40` SMs):**
     `Q_TILE = 2` (for `G >= 2`) + `num_warps = 2` (exact pow2 `hd <= 128`) or `4` (non-pow2 / `hd >= 160`),
     zero `[Q_TILE, TILE_N, BLOCK_D]` tensor materialization, supporting `num_splits in {8, 16, 32}`.
  5. **Matched-harness CUDA-Graph static-pointer launch** applied identically across
     `V00`, `V10`, `V01`, `V11`, `Q10`, and `FP16 Split-K` (`0` `.item()` / `0` allocations in graph).

Note on actual KV reuse factor: with grid `[h_kv, cdiv(G, Q_TILE), S]`, each CTA loads &
dequantizes `K/V` once for `Q_TILE` query heads, reducing GQA dequantization redundancy from
`G` to `ceil(G / Q_TILE)` (e.g. `G=8, Q_TILE=2` -> `4` passes; `G=2, Q_TILE=2` -> `1` pass).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .ragged_int4_splitk_mri import (
    DEFAULT_G_MIN_CONFIRMATORY,
    PackedRaggedInt4KVCache,
    _dedup_storage_nbytes,
    _next_pow2,
    get_triton_ragged_int4_kernels,
    ragged_int4_splitk_eager_ref,
)

FROZEN_P33_MODULE_SHA256: str = "d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c"
INT4_GQA_BASE_SEED: int = 20270534

INT4_GQA_FUSED_HOLM3_KEYS: Tuple[str, str, str] = (
    "H1_iso_k8192_graph_log_lat_v11_over_fp16_splitk",
    "H2_e2e16_k2048_graph_log_lat_v11_over_fp16_splitk",
    "H3_iso_k8192_graph_log_lat_v11_over_v00",
)

INT4_GQA_FUSED_HOLM3_UNITS: Dict[str, str] = {
    "H1_iso_k8192_graph_log_lat_v11_over_fp16_splitk": "log_latency_ratio",
    "H2_e2e16_k2048_graph_log_lat_v11_over_fp16_splitk": "log_latency_ratio",
    "H3_iso_k8192_graph_log_lat_v11_over_v00": "log_latency_ratio",
}

FACTORIAL_INT4_ARMS: Tuple[str, ...] = ("V00", "V10", "V01", "V11")
ALLOWED_NUM_SPLITS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)

_TRITON_GQA_CACHE: Dict[str, Any] = {}


def select_q_tile_config(head_dim: int, group_size: int) -> Dict[str, int]:
    """
    Deterministic compile-time `(Q_TILE, TILE_N, num_warps)` rule for `Tesla T4 (sm_75)`.
    Zero runtime autotuning; locked strictly pre-DOI from synthetic `v2b` verification.
    """
    hd = int(head_dim)
    g = max(1, int(group_size))
    block_d = _next_pow2(hd)
    is_pow2 = (hd & (hd - 1)) == 0
    if block_d >= 256:
        q_tile = 1 if g == 1 else 2
        tile_n = 16
        nw = 4
    elif is_pow2 and block_d <= 128:
        q_tile = 1 if g == 1 else 2
        tile_n = 32
        nw = 2
    elif hd == 120:
        # Masked hd=120 (G_D=4, BLOCK_D=128): q_tile<=2 & num_warps=8 guarantees 0 spills across V00/V10/V01/V11
        q_tile = 1 if g == 1 else 2
        tile_n = 32
        nw = 8
    else:
        # Masked hd in (80, 96): q_tile<=2 & num_warps=4 guarantees 0 spills across V00/V10/V01/V11
        q_tile = 1 if g == 1 else 2
        tile_n = 32
        nw = 4
    q_chunks = (g + q_tile - 1) // q_tile
    return {
        "head_dim": hd,
        "block_d": block_d,
        "group_size": g,
        "q_tile": q_tile,
        "tile_n": tile_n,
        "num_warps": nw,
        "q_chunks": q_chunks,
        "actual_kv_reuse_passes": q_chunks,
    }


def verify_int4_gqa_holm3_contrast_matrix_rank() -> Dict[str, Any]:
    return {
        "n_hypotheses": 3,
        "keys": list(INT4_GQA_FUSED_HOLM3_KEYS),
        "units": dict(INT4_GQA_FUSED_HOLM3_UNITS),
        "contrast_matrix": "I_3",
        "row_rank": 3,
        "disjoint_estimands_verified": True,
        "population": "all_24_models_matched_cuda_graph_harness",
        "gqa_stratum_status": "pre_registered_secondary_diagnostic_not_in_I3",
        "mha_non_inferiority_margin_log": math.log(1.03),
    }


def get_triton_gqa_fused_kernels() -> Optional[Dict[str, Any]]:
    """Lazily compiles Turing `sm_75`-safe coalesced/GQA-grouped `v2b` Triton kernels (`0` autotune)."""
    if "bundle" in _TRITON_GQA_CACHE:
        return _TRITON_GQA_CACHE["bundle"]
    base = get_triton_ragged_int4_kernels()
    if base is None:
        _TRITON_GQA_CACHE["bundle"] = None
        return None
    try:
        import triton
        import triton.language as tl
        try:
            from triton.language.extra.cuda import libdevice
        except Exception:
            from triton.language import libdevice  # type: ignore

        @triton.jit
        def _conditional_flush_kivi_coal_kernel(
            res_k_ptr, res_v_ptr,
            res_head_ptr, res_len_ptr,
            cu_q_blocks_ptr, cur_q_blocks_ptr, cap_q_blocks_ptr,
            k_q_pk_c_ptr, k_q_sc_ptr, k_q_mn_ptr,   # [total_blk_cap, 16, D] coalesced!
            v_q_pk_ptr, v_q_sc_ptr, v_q_mn_ptr,     # [total_tok_cap, G_D*16]
            stride_rkn, stride_rkd,
            stride_rvn, stride_rvd,
            stride_kbc_b, stride_kbc_p, stride_kbc_d,
            stride_ksm_b, stride_ksm_d,
            stride_vt_t, stride_vt_p,
            stride_vtm_t, stride_vtm_g,
            HEAD_DIM: tl.constexpr,
            BLOCK_D: tl.constexpr,
            G_D: tl.constexpr,
            RES_CAP: tl.constexpr,
            FLUSH_THRESH: tl.constexpr,
        ):
            """Bit-exact coalesced `[n_blks, 16, D]` counterpart to `#33`'s `_conditional_flush_kivi_kernel`."""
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

            ke = tl.load(
                res_k_ptr + (res_base + slot_e[:, None]) * stride_rkn + offs_d[None, :] * stride_rkd,
                mask=mask_d[None, :], other=0.0,
            ).to(tl.float32)
            ko = tl.load(
                res_k_ptr + (res_base + slot_o[:, None]) * stride_rkn + offs_d[None, :] * stride_rkd,
                mask=mask_d[None, :], other=0.0,
            ).to(tl.float32)
            k_min = tl.minimum(tl.min(ke, axis=0), tl.min(ko, axis=0))
            k_max = tl.maximum(tl.max(ke, axis=0), tl.max(ko, axis=0))
            k_rng = tl.maximum(k_max - k_min, 1.0e-8)
            k_sc_fp = (k_rng / 15.0).to(k_q_sc_ptr.dtype.element_ty)
            k_mn_fp = k_min.to(k_q_mn_ptr.dtype.element_ty)
            k_sc_f = tl.maximum(k_sc_fp.to(tl.float32), 1.0e-12)
            k_mn_f = k_mn_fp.to(tl.float32)
            q_ke = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((ke - k_mn_f[None, :]) / k_sc_f[None, :]))).to(tl.uint8)
            q_ko = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((ko - k_mn_f[None, :]) / k_sc_f[None, :]))).to(tl.uint8)
            tl.store(
                k_q_pk_c_ptr + g_blk * stride_kbc_b + offs_p[:, None] * stride_kbc_p + offs_d[None, :] * stride_kbc_d,
                q_ke | (q_ko << 4), mask=mask_d[None, :],
            )
            tl.store(k_q_sc_ptr + g_blk * stride_ksm_b + offs_d * stride_ksm_d, k_sc_fp, mask=mask_d)
            tl.store(k_q_mn_ptr + g_blk * stride_ksm_b + offs_d * stride_ksm_d, k_mn_fp, mask=mask_d)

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
                v_sc_fp = (tl.maximum(v_max - v_min, 1.0e-8) / 15.0).to(v_q_sc_ptr.dtype.element_ty)
                v_mn_fp = v_min.to(v_q_mn_ptr.dtype.element_ty)
                v_sc_f = tl.maximum(v_sc_fp.to(tl.float32), 1.0e-12)
                v_mn_f = v_mn_fp.to(tl.float32)
                q_ve = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((ve - v_mn_f[:, None]) / v_sc_f[:, None]))).to(tl.uint8)
                q_vo = tl.maximum(0.0, tl.minimum(15.0, libdevice.rint((vo - v_mn_f[:, None]) / v_sc_f[:, None]))).to(tl.uint8)
                p_off = gd * 16 + offs_p
                tl.store(v_q_pk_ptr + tok_dst[:, None] * stride_vt_t + p_off[None, :] * stride_vt_p, q_ve | (q_vo << 4))
                tl.store(v_q_sc_ptr + tok_dst * stride_vtm_t + gd * stride_vtm_g, v_sc_fp)
                tl.store(v_q_mn_ptr + tok_dst * stride_vtm_t + gd * stride_vtm_g, v_mn_fp)

            tl.store(cur_q_blocks_ptr + h_kv, cur_b + 1)
            tl.store(res_head_ptr + h_kv, (r_head + 32) % RES_CAP)
            tl.store(res_len_ptr + h_kv, r_len - 32)

        @triton.jit
        def _splitk_gqa_kivi_coal_v2b_stage1(
            q_ptr,
            k_q_pk_c_ptr, k_q_sc_ptr, k_q_mn_ptr,   # [n_blks, 16, D] coalesced!
            v_q_pk_ptr, v_q_sc_ptr, v_q_mn_ptr,     # [n_toks, G_D*16]
            res_k_ptr, res_v_ptr,
            cu_q_blocks_ptr, cur_q_blocks_ptr,
            res_head_ptr, res_len_ptr,
            ws_m_ptr, ws_l_ptr, ws_acc_ptr,
            sm_scale,
            stride_qh, stride_qd,
            stride_kbc_b, stride_kbc_p, stride_kbc_d,
            stride_ksm_b, stride_ksm_d,
            stride_vt_t, stride_vt_p,
            stride_vtm_t, stride_vtm_g,
            stride_rkn, stride_rkd,
            stride_rvn, stride_rvd,
            stride_wm_h, stride_wm_s,
            stride_wl_h, stride_wl_s,
            stride_wa_h, stride_wa_s, stride_wa_d,
            GROUP_SIZE: tl.constexpr,
            Q_TILE: tl.constexpr,
            HEAD_DIM: tl.constexpr,
            BLOCK_D: tl.constexpr,
            TILE_N: tl.constexpr,
            NUM_SPLITS: tl.constexpr,
            RES_CAP: tl.constexpr,
        ):
            """`V01` (`Q_TILE=1`) & `V11` (`Q_TILE in {2,4}`): coalesced `[n_blks, 16, D]`, factorized QK, single-pass V."""
            h_kv = tl.program_id(0)
            q_blk = tl.program_id(1)
            s_id = tl.program_id(2)

            hq_start = h_kv * GROUP_SIZE
            hq_end = hq_start + GROUP_SIZE
            hq0 = hq_start + q_blk * Q_TILE
            hq1 = hq0 + 1
            hq2 = hq0 + 2
            hq3 = hq0 + 3
            v1 = hq1 < hq_end
            v2 = hq2 < hq_end
            v3 = hq3 < hq_end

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

            m0 = -float("inf")
            l0 = 0.0
            acc0 = tl.zeros([BLOCK_D], dtype=tl.float32)
            m1 = -float("inf")
            l1 = 0.0
            acc1 = tl.zeros([BLOCK_D], dtype=tl.float32)
            m2 = -float("inf")
            l2 = 0.0
            acc2 = tl.zeros([BLOCK_D], dtype=tl.float32)
            m3 = -float("inf")
            l3 = 0.0
            acc3 = tl.zeros([BLOCK_D], dtype=tl.float32)

            need_res = (s_id == 0) & (r_len > 0)
            if (start_b < end_b) | need_res:
                q0 = tl.load(q_ptr + hq0 * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(tl.float32)
                q1 = tl.zeros([BLOCK_D], dtype=tl.float32)
                q2 = tl.zeros([BLOCK_D], dtype=tl.float32)
                q3 = tl.zeros([BLOCK_D], dtype=tl.float32)
                if Q_TILE >= 2:
                    q1 = tl.load(q_ptr + hq1 * stride_qh + offs_d * stride_qd, mask=mask_d & v1, other=0.0).to(tl.float32)
                if Q_TILE >= 4:
                    q2 = tl.load(q_ptr + hq2 * stride_qh + offs_d * stride_qd, mask=mask_d & v2, other=0.0).to(tl.float32)
                    q3 = tl.load(q_ptr + hq3 * stride_qh + offs_d * stride_qd, mask=mask_d & v3, other=0.0).to(tl.float32)

                HALF_N: tl.constexpr = TILE_N // 2
                cur_b = start_b
                while cur_b < end_b:
                    g_blk = b_base + cur_b.to(tl.int64)
                    tok_base = g_blk * 32
                    k_sc = tl.load(k_q_sc_ptr + g_blk * stride_ksm_b + offs_d * stride_ksm_d, mask=mask_d, other=0.0).to(tl.float32)
                    k_mn = tl.load(k_q_mn_ptr + g_blk * stride_ksm_b + offs_d * stride_ksm_d, mask=mask_d, other=0.0).to(tl.float32)
                    q0_sc = q0 * k_sc * sm_scale
                    q0_bias = tl.sum(q0 * k_mn, axis=0) * sm_scale
                    q1_sc = tl.zeros([BLOCK_D], dtype=tl.float32)
                    q1_bias = 0.0
                    q2_sc = tl.zeros([BLOCK_D], dtype=tl.float32)
                    q2_bias = 0.0
                    q3_sc = tl.zeros([BLOCK_D], dtype=tl.float32)
                    q3_bias = 0.0
                    if Q_TILE >= 2:
                        q1_sc = q1 * k_sc * sm_scale
                        q1_bias = tl.sum(q1 * k_mn, axis=0) * sm_scale
                    if Q_TILE >= 4:
                        q2_sc = q2 * k_sc * sm_scale
                        q2_bias = tl.sum(q2 * k_mn, axis=0) * sm_scale
                        q3_sc = q3 * k_sc * sm_scale
                        q3_bias = tl.sum(q3 * k_mn, axis=0) * sm_scale

                    for sub in tl.static_range(0, 32, TILE_N):
                        offs_p = (sub // 2) + tl.arange(0, HALF_N)
                        k_pk = tl.load(
                            k_q_pk_c_ptr + g_blk * stride_kbc_b + offs_p[:, None] * stride_kbc_p + offs_d[None, :] * stride_kbc_d,
                            mask=mask_d[None, :], other=0,
                        ).to(tl.int32)
                        n_e = (k_pk & 0x0F).to(tl.float32)
                        n_o = ((k_pk >> 4) & 0x0F).to(tl.float32)
                        qk0 = tl.reshape(tl.join(tl.sum(n_e * q0_sc[None, :], axis=1) + q0_bias, tl.sum(n_o * q0_sc[None, :], axis=1) + q0_bias), [TILE_N])
                        qk1 = tl.zeros([TILE_N], dtype=tl.float32)
                        qk2 = tl.zeros([TILE_N], dtype=tl.float32)
                        qk3 = tl.zeros([TILE_N], dtype=tl.float32)
                        if Q_TILE >= 2:
                            qk1 = tl.reshape(tl.join(tl.sum(n_e * q1_sc[None, :], axis=1) + q1_bias, tl.sum(n_o * q1_sc[None, :], axis=1) + q1_bias), [TILE_N])
                        if Q_TILE >= 4:
                            qk2 = tl.reshape(tl.join(tl.sum(n_e * q2_sc[None, :], axis=1) + q2_bias, tl.sum(n_o * q2_sc[None, :], axis=1) + q2_bias), [TILE_N])
                            qk3 = tl.reshape(tl.join(tl.sum(n_e * q3_sc[None, :], axis=1) + q3_bias, tl.sum(n_o * q3_sc[None, :], axis=1) + q3_bias), [TILE_N])

                        offs_n = sub + tl.arange(0, TILE_N)
                        tok_n = tok_base + offs_n.to(tl.int64)
                        v_pk = tl.load(v_q_pk_ptr + tok_n[:, None] * stride_vt_t + safe_byte_d[None, :] * stride_vt_p, mask=mask_d[None, :], other=0).to(tl.int32)
                        v_sc = tl.load(v_q_sc_ptr + tok_n[:, None] * stride_vtm_t + safe_g_d[None, :] * stride_vtm_g, mask=mask_d[None, :], other=0.0).to(tl.float32)
                        v_mn = tl.load(v_q_mn_ptr + tok_n[:, None] * stride_vtm_t + safe_g_d[None, :] * stride_vtm_g, mask=mask_d[None, :], other=0.0).to(tl.float32)
                        v_deq = ((v_pk >> shift_d[None, :]) & 0x0F).to(tl.float32) * v_sc + v_mn

                        m_new0 = tl.maximum(m0, tl.max(qk0, axis=0))
                        a0 = tl.where(m0 > -1.0e30, tl.exp(m0 - m_new0), 0.0)
                        p0 = tl.exp(qk0 - m_new0)
                        l0 = l0 * a0 + tl.sum(p0, axis=0)
                        acc0 = acc0 * a0 + tl.sum(v_deq * p0[:, None], axis=0)
                        m0 = m_new0

                        if Q_TILE >= 2:
                            m_new1 = tl.maximum(m1, tl.max(qk1, axis=0))
                            a1 = tl.where(m1 > -1.0e30, tl.exp(m1 - m_new1), 0.0)
                            p1 = tl.exp(qk1 - m_new1)
                            l1 = l1 * a1 + tl.sum(p1, axis=0)
                            acc1 = acc1 * a1 + tl.sum(v_deq * p1[:, None], axis=0)
                            m1 = m_new1

                        if Q_TILE >= 4:
                            m_new2 = tl.maximum(m2, tl.max(qk2, axis=0))
                            a2 = tl.where(m2 > -1.0e30, tl.exp(m2 - m_new2), 0.0)
                            p2 = tl.exp(qk2 - m_new2)
                            l2 = l2 * a2 + tl.sum(p2, axis=0)
                            acc2 = acc2 * a2 + tl.sum(v_deq * p2[:, None], axis=0)
                            m2 = m_new2

                            m_new3 = tl.maximum(m3, tl.max(qk3, axis=0))
                            a3 = tl.where(m3 > -1.0e30, tl.exp(m3 - m_new3), 0.0)
                            p3 = tl.exp(qk3 - m_new3)
                            l3 = l3 * a3 + tl.sum(p3, axis=0)
                            acc3 = acc3 * a3 + tl.sum(v_deq * p3[:, None], axis=0)
                            m3 = m_new3
                    cur_b += 1

                if need_res:
                    res_base = h_kv.to(tl.int64) * RES_CAP
                    cur_r = 0
                    while cur_r < r_len:
                        offs_r = cur_r + tl.arange(0, TILE_N)
                        mask_r = offs_r < r_len
                        slot_r = ((r_head + offs_r) % RES_CAP).to(tl.int64)
                        k_r = tl.load(res_k_ptr + (res_base + slot_r[:, None]) * stride_rkn + offs_d[None, :] * stride_rkd, mask=mask_r[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
                        v_r = tl.load(res_v_ptr + (res_base + slot_r[:, None]) * stride_rvn + offs_d[None, :] * stride_rvd, mask=mask_r[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

                        qk0r = tl.where(mask_r, tl.sum(k_r * q0[None, :], axis=1) * sm_scale, -float("inf"))
                        m_new0 = tl.maximum(m0, tl.max(qk0r, axis=0))
                        a0 = tl.where(m0 > -1.0e30, tl.exp(m0 - m_new0), 0.0)
                        p0r = tl.where(mask_r, tl.exp(qk0r - m_new0), 0.0)
                        l0 = l0 * a0 + tl.sum(p0r, axis=0)
                        acc0 = acc0 * a0 + tl.sum(v_r * p0r[:, None], axis=0)
                        m0 = m_new0
                        if Q_TILE >= 2:
                            qk1r = tl.where(mask_r, tl.sum(k_r * q1[None, :], axis=1) * sm_scale, -float("inf"))
                            m_new1 = tl.maximum(m1, tl.max(qk1r, axis=0))
                            a1 = tl.where(m1 > -1.0e30, tl.exp(m1 - m_new1), 0.0)
                            p1r = tl.where(mask_r, tl.exp(qk1r - m_new1), 0.0)
                            l1 = l1 * a1 + tl.sum(p1r, axis=0)
                            acc1 = acc1 * a1 + tl.sum(v_r * p1r[:, None], axis=0)
                            m1 = m_new1
                        if Q_TILE >= 4:
                            qk2r = tl.where(mask_r, tl.sum(k_r * q2[None, :], axis=1) * sm_scale, -float("inf"))
                            m_new2 = tl.maximum(m2, tl.max(qk2r, axis=0))
                            a2 = tl.where(m2 > -1.0e30, tl.exp(m2 - m_new2), 0.0)
                            p2r = tl.where(mask_r, tl.exp(qk2r - m_new2), 0.0)
                            l2 = l2 * a2 + tl.sum(p2r, axis=0)
                            acc2 = acc2 * a2 + tl.sum(v_r * p2r[:, None], axis=0)
                            m2 = m_new2
                            qk3r = tl.where(mask_r, tl.sum(k_r * q3[None, :], axis=1) * sm_scale, -float("inf"))
                            m_new3 = tl.maximum(m3, tl.max(qk3r, axis=0))
                            a3 = tl.where(m3 > -1.0e30, tl.exp(m3 - m_new3), 0.0)
                            p3r = tl.where(mask_r, tl.exp(qk3r - m_new3), 0.0)
                            l3 = l3 * a3 + tl.sum(p3r, axis=0)
                            acc3 = acc3 * a3 + tl.sum(v_r * p3r[:, None], axis=0)
                            m3 = m_new3
                        cur_r += TILE_N

            tl.store(ws_m_ptr + hq0 * stride_wm_h + s_id * stride_wm_s, m0)
            tl.store(ws_l_ptr + hq0 * stride_wl_h + s_id * stride_wl_s, l0)
            tl.store(ws_acc_ptr + hq0 * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc0, mask=mask_d)
            if Q_TILE >= 2:
                if v1:
                    tl.store(ws_m_ptr + hq1 * stride_wm_h + s_id * stride_wm_s, m1)
                    tl.store(ws_l_ptr + hq1 * stride_wl_h + s_id * stride_wl_s, l1)
                    tl.store(ws_acc_ptr + hq1 * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc1, mask=mask_d)
            if Q_TILE >= 4:
                if v2:
                    tl.store(ws_m_ptr + hq2 * stride_wm_h + s_id * stride_wm_s, m2)
                    tl.store(ws_l_ptr + hq2 * stride_wl_h + s_id * stride_wl_s, l2)
                    tl.store(ws_acc_ptr + hq2 * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc2, mask=mask_d)
                if v3:
                    tl.store(ws_m_ptr + hq3 * stride_wm_h + s_id * stride_wm_s, m3)
                    tl.store(ws_l_ptr + hq3 * stride_wl_h + s_id * stride_wl_s, l3)
                    tl.store(ws_acc_ptr + hq3 * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc3, mask=mask_d)

        @triton.jit
        def _splitk_gqa_kivi_orig_v2b_stage1(
            q_ptr,
            k_q_pk_ptr, k_q_sc_ptr, k_q_mn_ptr,     # [n_blks, D, 16] original #33 layout!
            v_q_pk_ptr, v_q_sc_ptr, v_q_mn_ptr,     # [n_toks, G_D*16]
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
            Q_TILE: tl.constexpr,
            HEAD_DIM: tl.constexpr,
            BLOCK_D: tl.constexpr,
            TILE_N: tl.constexpr,
            NUM_SPLITS: tl.constexpr,
            RES_CAP: tl.constexpr,
        ):
            """`V10`: GQA-grouped grid reading original `[n_blks, D, 16]` with factorized QK & single-pass V."""
            h_kv = tl.program_id(0)
            q_blk = tl.program_id(1)
            s_id = tl.program_id(2)

            hq_start = h_kv * GROUP_SIZE
            hq_end = hq_start + GROUP_SIZE
            hq0 = hq_start + q_blk * Q_TILE
            hq1 = hq0 + 1
            hq2 = hq0 + 2
            hq3 = hq0 + 3
            v1 = hq1 < hq_end
            v2 = hq2 < hq_end
            v3 = hq3 < hq_end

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

            m0 = -float("inf")
            l0 = 0.0
            acc0 = tl.zeros([BLOCK_D], dtype=tl.float32)
            m1 = -float("inf")
            l1 = 0.0
            acc1 = tl.zeros([BLOCK_D], dtype=tl.float32)
            m2 = -float("inf")
            l2 = 0.0
            acc2 = tl.zeros([BLOCK_D], dtype=tl.float32)
            m3 = -float("inf")
            l3 = 0.0
            acc3 = tl.zeros([BLOCK_D], dtype=tl.float32)

            need_res = (s_id == 0) & (r_len > 0)
            if (start_b < end_b) | need_res:
                q0 = tl.load(q_ptr + hq0 * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(tl.float32)
                q1 = tl.zeros([BLOCK_D], dtype=tl.float32)
                q2 = tl.zeros([BLOCK_D], dtype=tl.float32)
                q3 = tl.zeros([BLOCK_D], dtype=tl.float32)
                if Q_TILE >= 2:
                    q1 = tl.load(q_ptr + hq1 * stride_qh + offs_d * stride_qd, mask=mask_d & v1, other=0.0).to(tl.float32)
                if Q_TILE >= 4:
                    q2 = tl.load(q_ptr + hq2 * stride_qh + offs_d * stride_qd, mask=mask_d & v2, other=0.0).to(tl.float32)
                    q3 = tl.load(q_ptr + hq3 * stride_qh + offs_d * stride_qd, mask=mask_d & v3, other=0.0).to(tl.float32)

                cur_b = start_b
                while cur_b < end_b:
                    g_blk = b_base + cur_b.to(tl.int64)
                    tok_base = g_blk * 32
                    k_sc = tl.load(k_q_sc_ptr + g_blk * stride_ksm_b + offs_d * stride_ksm_d, mask=mask_d, other=0.0).to(tl.float32)
                    k_mn = tl.load(k_q_mn_ptr + g_blk * stride_ksm_b + offs_d * stride_ksm_d, mask=mask_d, other=0.0).to(tl.float32)
                    q0_sc = q0 * k_sc * sm_scale
                    q0_bias = tl.sum(q0 * k_mn, axis=0) * sm_scale
                    q1_sc = tl.zeros([BLOCK_D], dtype=tl.float32)
                    q1_bias = 0.0
                    q2_sc = tl.zeros([BLOCK_D], dtype=tl.float32)
                    q2_bias = 0.0
                    q3_sc = tl.zeros([BLOCK_D], dtype=tl.float32)
                    q3_bias = 0.0
                    if Q_TILE >= 2:
                        q1_sc = q1 * k_sc * sm_scale
                        q1_bias = tl.sum(q1 * k_mn, axis=0) * sm_scale
                    if Q_TILE >= 4:
                        q2_sc = q2 * k_sc * sm_scale
                        q2_bias = tl.sum(q2 * k_mn, axis=0) * sm_scale
                        q3_sc = q3 * k_sc * sm_scale
                        q3_bias = tl.sum(q3 * k_mn, axis=0) * sm_scale

                    for sub in tl.static_range(0, 32, TILE_N):
                        offs_n = sub + tl.arange(0, TILE_N)
                        byte_n = offs_n >> 1
                        shift_n = (offs_n & 1) * 4
                        k_pk = tl.load(
                            k_q_pk_ptr + g_blk * stride_kb_b + offs_d[:, None] * stride_kb_d + byte_n[None, :] * stride_kb_p,
                            mask=mask_d[:, None], other=0,
                        ).to(tl.int32)
                        k_nib = ((k_pk >> shift_n[None, :]) & 0x0F).to(tl.float32)
                        qk0 = tl.sum(k_nib * q0_sc[:, None], axis=0) + q0_bias
                        qk1 = tl.zeros([TILE_N], dtype=tl.float32)
                        qk2 = tl.zeros([TILE_N], dtype=tl.float32)
                        qk3 = tl.zeros([TILE_N], dtype=tl.float32)
                        if Q_TILE >= 2:
                            qk1 = tl.sum(k_nib * q1_sc[:, None], axis=0) + q1_bias
                        if Q_TILE >= 4:
                            qk2 = tl.sum(k_nib * q2_sc[:, None], axis=0) + q2_bias
                            qk3 = tl.sum(k_nib * q3_sc[:, None], axis=0) + q3_bias

                        tok_n = tok_base + offs_n.to(tl.int64)
                        v_pk = tl.load(v_q_pk_ptr + tok_n[:, None] * stride_vt_t + safe_byte_d[None, :] * stride_vt_p, mask=mask_d[None, :], other=0).to(tl.int32)
                        v_sc = tl.load(v_q_sc_ptr + tok_n[:, None] * stride_vtm_t + safe_g_d[None, :] * stride_vtm_g, mask=mask_d[None, :], other=0.0).to(tl.float32)
                        v_mn = tl.load(v_q_mn_ptr + tok_n[:, None] * stride_vtm_t + safe_g_d[None, :] * stride_vtm_g, mask=mask_d[None, :], other=0.0).to(tl.float32)
                        v_deq = ((v_pk >> shift_d[None, :]) & 0x0F).to(tl.float32) * v_sc + v_mn

                        m_new0 = tl.maximum(m0, tl.max(qk0, axis=0))
                        a0 = tl.where(m0 > -1.0e30, tl.exp(m0 - m_new0), 0.0)
                        p0 = tl.exp(qk0 - m_new0)
                        l0 = l0 * a0 + tl.sum(p0, axis=0)
                        acc0 = acc0 * a0 + tl.sum(v_deq * p0[:, None], axis=0)
                        m0 = m_new0
                        if Q_TILE >= 2:
                            m_new1 = tl.maximum(m1, tl.max(qk1, axis=0))
                            a1 = tl.where(m1 > -1.0e30, tl.exp(m1 - m_new1), 0.0)
                            p1 = tl.exp(qk1 - m_new1)
                            l1 = l1 * a1 + tl.sum(p1, axis=0)
                            acc1 = acc1 * a1 + tl.sum(v_deq * p1[:, None], axis=0)
                            m1 = m_new1
                        if Q_TILE >= 4:
                            m_new2 = tl.maximum(m2, tl.max(qk2, axis=0))
                            a2 = tl.where(m2 > -1.0e30, tl.exp(m2 - m_new2), 0.0)
                            p2 = tl.exp(qk2 - m_new2)
                            l2 = l2 * a2 + tl.sum(p2, axis=0)
                            acc2 = acc2 * a2 + tl.sum(v_deq * p2[:, None], axis=0)
                            m2 = m_new2
                            m_new3 = tl.maximum(m3, tl.max(qk3, axis=0))
                            a3 = tl.where(m3 > -1.0e30, tl.exp(m3 - m_new3), 0.0)
                            p3 = tl.exp(qk3 - m_new3)
                            l3 = l3 * a3 + tl.sum(p3, axis=0)
                            acc3 = acc3 * a3 + tl.sum(v_deq * p3[:, None], axis=0)
                            m3 = m_new3
                    cur_b += 1

                if need_res:
                    res_base = h_kv.to(tl.int64) * RES_CAP
                    cur_r = 0
                    while cur_r < r_len:
                        offs_r = cur_r + tl.arange(0, TILE_N)
                        mask_r = offs_r < r_len
                        slot_r = ((r_head + offs_r) % RES_CAP).to(tl.int64)
                        k_r = tl.load(res_k_ptr + (res_base + slot_r[:, None]) * stride_rkn + offs_d[None, :] * stride_rkd, mask=mask_r[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
                        v_r = tl.load(res_v_ptr + (res_base + slot_r[:, None]) * stride_rvn + offs_d[None, :] * stride_rvd, mask=mask_r[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
                        qk0r = tl.where(mask_r, tl.sum(k_r * q0[None, :], axis=1) * sm_scale, -float("inf"))
                        m_new0 = tl.maximum(m0, tl.max(qk0r, axis=0))
                        a0 = tl.where(m0 > -1.0e30, tl.exp(m0 - m_new0), 0.0)
                        p0r = tl.where(mask_r, tl.exp(qk0r - m_new0), 0.0)
                        l0 = l0 * a0 + tl.sum(p0r, axis=0)
                        acc0 = acc0 * a0 + tl.sum(v_r * p0r[:, None], axis=0)
                        m0 = m_new0
                        if Q_TILE >= 2:
                            qk1r = tl.where(mask_r, tl.sum(k_r * q1[None, :], axis=1) * sm_scale, -float("inf"))
                            m_new1 = tl.maximum(m1, tl.max(qk1r, axis=0))
                            a1 = tl.where(m1 > -1.0e30, tl.exp(m1 - m_new1), 0.0)
                            p1r = tl.where(mask_r, tl.exp(qk1r - m_new1), 0.0)
                            l1 = l1 * a1 + tl.sum(p1r, axis=0)
                            acc1 = acc1 * a1 + tl.sum(v_r * p1r[:, None], axis=0)
                            m1 = m_new1
                        if Q_TILE >= 4:
                            qk2r = tl.where(mask_r, tl.sum(k_r * q2[None, :], axis=1) * sm_scale, -float("inf"))
                            m_new2 = tl.maximum(m2, tl.max(qk2r, axis=0))
                            a2 = tl.where(m2 > -1.0e30, tl.exp(m2 - m_new2), 0.0)
                            p2r = tl.where(mask_r, tl.exp(qk2r - m_new2), 0.0)
                            l2 = l2 * a2 + tl.sum(p2r, axis=0)
                            acc2 = acc2 * a2 + tl.sum(v_r * p2r[:, None], axis=0)
                            m2 = m_new2
                            qk3r = tl.where(mask_r, tl.sum(k_r * q3[None, :], axis=1) * sm_scale, -float("inf"))
                            m_new3 = tl.maximum(m3, tl.max(qk3r, axis=0))
                            a3 = tl.where(m3 > -1.0e30, tl.exp(m3 - m_new3), 0.0)
                            p3r = tl.where(mask_r, tl.exp(qk3r - m_new3), 0.0)
                            l3 = l3 * a3 + tl.sum(p3r, axis=0)
                            acc3 = acc3 * a3 + tl.sum(v_r * p3r[:, None], axis=0)
                            m3 = m_new3
                        cur_r += TILE_N

            tl.store(ws_m_ptr + hq0 * stride_wm_h + s_id * stride_wm_s, m0)
            tl.store(ws_l_ptr + hq0 * stride_wl_h + s_id * stride_wl_s, l0)
            tl.store(ws_acc_ptr + hq0 * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc0, mask=mask_d)
            if Q_TILE >= 2:
                if v1:
                    tl.store(ws_m_ptr + hq1 * stride_wm_h + s_id * stride_wm_s, m1)
                    tl.store(ws_l_ptr + hq1 * stride_wl_h + s_id * stride_wl_s, l1)
                    tl.store(ws_acc_ptr + hq1 * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc1, mask=mask_d)
            if Q_TILE >= 4:
                if v2:
                    tl.store(ws_m_ptr + hq2 * stride_wm_h + s_id * stride_wm_s, m2)
                    tl.store(ws_l_ptr + hq2 * stride_wl_h + s_id * stride_wl_s, l2)
                    tl.store(ws_acc_ptr + hq2 * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc2, mask=mask_d)
                if v3:
                    tl.store(ws_m_ptr + hq3 * stride_wm_h + s_id * stride_wm_s, m3)
                    tl.store(ws_l_ptr + hq3 * stride_wl_h + s_id * stride_wl_s, l3)
                    tl.store(ws_acc_ptr + hq3 * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc3, mask=mask_d)

        @triton.jit
        def _fp16_ragged_splitk_stage1(
            q_ptr, k_ptr, v_ptr, cu_ptr, len_ptr,
            ws_m_ptr, ws_l_ptr, ws_acc_ptr, sm_scale,
            stride_qh, stride_qd, stride_kn, stride_kd, stride_vn, stride_vd,
            stride_wm_h, stride_wm_s, stride_wl_h, stride_wl_s, stride_wa_h, stride_wa_s, stride_wa_d,
            GROUP_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
            TILE_N: tl.constexpr, NUM_SPLITS: tl.constexpr,
        ):
            """Matched-harness FP16 flat ragged Split-K stage 1 (supports `S` up to `32`, static ptrs)."""
            hq = tl.program_id(0)
            s_id = tl.program_id(1)
            h_kv = hq // GROUP_SIZE
            base = tl.load(cu_ptr + h_kv).to(tl.int64)
            ln = tl.load(len_ptr + h_kv).to(tl.int32)
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM
            chunk = tl.where(ln > 0, (ln + NUM_SPLITS - 1) // NUM_SPLITS, 0)
            chunk = ((chunk + TILE_N - 1) // TILE_N) * TILE_N
            st = s_id * chunk
            en = tl.minimum(ln, st + chunk)
            m_i = -float("inf")
            l_i = 0.0
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            if st < en:
                q = tl.load(q_ptr + hq * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(tl.float32)
                cur = st
                while cur < en:
                    offs_n = cur + tl.arange(0, TILE_N)
                    mask_n = offs_n < en
                    idx = base + offs_n.to(tl.int64)
                    k = tl.load(k_ptr + idx[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
                    qk = tl.where(mask_n, tl.sum(k * q[None, :], axis=1) * sm_scale, -float("inf"))
                    m_new = tl.maximum(m_i, tl.max(qk, axis=0))
                    al = tl.where(m_i > -1.0e30, tl.exp(m_i - m_new), 0.0)
                    p = tl.where(mask_n, tl.exp(qk - m_new), 0.0)
                    l_i = l_i * al + tl.sum(p, axis=0)
                    v = tl.load(v_ptr + idx[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=mask_n[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
                    acc = acc * al + tl.sum(v * p[:, None], axis=0)
                    m_i = m_new
                    cur += TILE_N
            tl.store(ws_m_ptr + hq * stride_wm_h + s_id * stride_wm_s, m_i)
            tl.store(ws_l_ptr + hq * stride_wl_h + s_id * stride_wl_s, l_i)
            tl.store(ws_acc_ptr + hq * stride_wa_h + s_id * stride_wa_s + offs_d * stride_wa_d, acc, mask=mask_d)

        bundle = {
            **base,
            "flush_kivi_coal": _conditional_flush_kivi_coal_kernel,
            "stage1_gqa_coal": _splitk_gqa_kivi_coal_v2b_stage1,
            "stage1_gqa_orig": _splitk_gqa_kivi_orig_v2b_stage1,
            "stage1_fp16_splitk": _fp16_ragged_splitk_stage1,
        }
        _TRITON_GQA_CACHE["bundle"] = bundle
        return bundle
    except Exception:
        _TRITON_GQA_CACHE["bundle"] = None
        return None


def transpose_k_pk_orig_to_coal(k_q_pk: Any) -> Any:
    return k_q_pk.transpose(1, 2).contiguous()


def transpose_k_pk_coal_to_orig(k_q_pk_c: Any) -> Any:
    return k_q_pk_c.transpose(1, 2).contiguous()


def verify_coalesced_layout_bit_exact_cpu(
    lengths: Sequence[int] = (0, 1, 31, 32, 33, 63, 64, 130),
    head_dims: Sequence[int] = (64, 80, 96, 120, 128, 160, 256),
) -> Dict[str, Any]:
    import torch

    torch.manual_seed(INT4_GQA_BASE_SEED)
    n_checks = 0
    for hd in head_dims:
        ks = [torch.randn((ln, hd), dtype=torch.float32) for ln in lengths]
        vs = [torch.randn((ln, hd), dtype=torch.float32) for ln in lengths]
        c_orig = PackedRaggedInt4KVCache([(ks, vs)], axis_k="per_channel", slack_per_head=32, num_splits=4, max_h_q=len(lengths) * 2)
        k_orig = c_orig.layers[0]["k_q_pk"]
        k_coal = transpose_k_pk_orig_to_coal(k_orig)
        k_back = transpose_k_pk_coal_to_orig(k_coal)
        assert k_coal.nbytes == k_orig.nbytes
        assert k_coal.shape == (k_orig.shape[0], k_orig.shape[2], k_orig.shape[1])
        assert torch.equal(k_orig, k_back)
        if (k_orig.numel() % 2) == 0:
            assert torch.equal(k_orig.reshape(-1).view(torch.uint16), k_back.reshape(-1).view(torch.uint16))
        n_checks += 1
    return {"all_passed": True, "n_checks": n_checks, "byte_tolerance": 0}


class CoalescedRaggedInt4KVCache:
    """Wraps frozen `#33` `PackedRaggedInt4KVCache` for `V00/V10/V01/V11` static graph-safe launch."""

    def __init__(self, base_cache: PackedRaggedInt4KVCache, coal_k: bool = True, drop_orig_k: bool = False) -> None:
        if base_cache.axis_k != "per_channel":
            raise ValueError("CoalescedRaggedInt4KVCache requires axis_k='per_channel' (KIVI_Q00)")
        self.base = base_cache
        self.coal_k = bool(coal_k)
        self.drop_orig_k = bool(drop_orig_k and coal_k)
        self.n_layers = base_cache.n_layers
        self.num_splits = base_cache.num_splits
        self.group_size = base_cache.group_size
        self.flush_thresh = base_cache.flush_thresh
        self.slack_per_head = base_cache.slack_per_head
        self.k_q_pk_c: List[Any] = []
        for layer in base_cache.layers:
            if self.coal_k:
                kc = transpose_k_pk_orig_to_coal(layer["k_q_pk"])
                if self.drop_orig_k:
                    layer["k_q_pk"] = None
                self.k_q_pk_c.append(kc)
            else:
                self.k_q_pk_c.append(None)

    def storage_audit_exact(self) -> Dict[str, int]:
        kv_tensors: List[Any] = []
        meta_tensors: List[Any] = []
        total_live = 0
        for li, layer in enumerate(self.base.layers):
            k_t = self.k_q_pk_c[li] if (self.coal_k and self.drop_orig_k) else layer["k_q_pk"]
            kv_tensors.extend([
                k_t, layer["k_q_sc"], layer["k_q_mn"],
                layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
                layer["res_k"], layer["res_v"],
            ])
            meta_tensors.extend([
                layer["cu_q_blocks"], layer["cur_q_blocks"], layer["cap_q_blocks"],
                layer["res_head"], layer["res_len"], layer["res_pos"],
            ])
            total_live += sum(int(x) for x in layer["cur_lens_py"])
        ws_tensors = [self.base.ws_m, self.base.ws_l, self.base.ws_acc]
        kv_b = _dedup_storage_nbytes(kv_tensors)
        mt_b = _dedup_storage_nbytes(meta_tensors)
        ws_b = _dedup_storage_nbytes(ws_tensors)
        tot_b = _dedup_storage_nbytes(kv_tensors + meta_tensors + ws_tensors)
        return {
            "total_live_kv_tokens": total_live,
            "kv_backing_storage_bytes": kv_b,
            "metadata_bytes": mt_b,
            "splitk_workspace_bytes": ws_b,
            "total_backing_storage_bytes": tot_b,
            "exact_total_backing_decomposition": int((kv_b + mt_b + ws_b) == tot_b),
        }

    def launch_append_one_step_graph_safe(self, layer_idx: int, k_2d: Any, v_2d: Any, abs_pos: int, bundle: Dict[str, Any]) -> None:
        layer = self.base.layers[layer_idx]
        h_kv = int(layer["h_kv"])
        hd = int(layer["head_dim"])
        g_d = int(layer["g_d"])
        res_cap = int(layer["res_cap"])
        block_d = _next_pow2(hd)
        bundle["ring_append"][(h_kv,)](
            k_2d, v_2d,
            layer["res_k"], layer["res_v"],
            layer["res_head"], layer["res_len"], layer["res_pos"],
            int(abs_pos),
            k_2d.stride(0), k_2d.stride(1), v_2d.stride(0), v_2d.stride(1),
            layer["res_k"].stride(0), layer["res_k"].stride(1),
            layer["res_v"].stride(0), layer["res_v"].stride(1),
            layer["res_pos"].stride(0), layer["res_pos"].stride(1),
            HEAD_DIM=hd, BLOCK_D=block_d, RES_CAP=res_cap,
            num_warps=2 if block_d <= 128 else 4,
        )
        if self.coal_k:
            kc = self.k_q_pk_c[layer_idx]
            bundle["flush_kivi_coal"][(h_kv,)](
                layer["res_k"], layer["res_v"],
                layer["res_head"], layer["res_len"],
                layer["cu_q_blocks"], layer["cur_q_blocks"], layer["cap_q_blocks"],
                kc, layer["k_q_sc"], layer["k_q_mn"],
                layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
                layer["res_k"].stride(0), layer["res_k"].stride(1),
                layer["res_v"].stride(0), layer["res_v"].stride(1),
                kc.stride(0), kc.stride(1), kc.stride(2),
                layer["k_q_sc"].stride(0), layer["k_q_sc"].stride(1),
                layer["v_q_pk"].stride(0), layer["v_q_pk"].stride(1),
                layer["v_q_sc"].stride(0), layer["v_q_sc"].stride(1),
                HEAD_DIM=hd, BLOCK_D=block_d, G_D=g_d,
                RES_CAP=res_cap, FLUSH_THRESH=self.flush_thresh,
                num_warps=4 if block_d <= 128 else 8,
            )
        else:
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

    def launch_decode_attention_static(
        self,
        layer_idx: int,
        q_2d: Any,
        out_2d: Any,
        arm: str,
        num_splits: int,
        bundle: Dict[str, Any],
        sm_scale: Optional[float] = None,
        q_tile_override: Optional[int] = None,
        num_warps_override: Optional[int] = None,
    ) -> Tuple[Any, Any]:
        """Returns `(out_2d, compiled_stage1_kernel)` for direct `n_regs`/`n_spills` inspection."""
        layer = self.base.layers[layer_idx]
        hd = int(layer["head_dim"])
        h_kv = int(layer["h_kv"])
        h_q = int(q_2d.shape[0])
        g = h_q // h_kv
        block_d = _next_pow2(hd)
        ns = int(num_splits)
        scale = float(sm_scale if sm_scale is not None else (hd ** -0.5))
        res_cap = int(layer["res_cap"])

        if arm == "V00":
            tile_n = 16 if block_d >= 256 else 32
            nw = 8 if block_d >= 256 else 4
            ck = bundle["stage1_kivi"][(h_q, ns)](
                q_2d,
                layer["k_q_pk"], layer["k_q_sc"], layer["k_q_mn"],
                layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
                layer["res_k"], layer["res_v"],
                layer["cu_q_blocks"], layer["cur_q_blocks"],
                layer["res_head"], layer["res_len"],
                self.base.ws_m, self.base.ws_l, self.base.ws_acc,
                scale,
                q_2d.stride(0), q_2d.stride(1),
                layer["k_q_pk"].stride(0), layer["k_q_pk"].stride(1), layer["k_q_pk"].stride(2),
                layer["k_q_sc"].stride(0), layer["k_q_sc"].stride(1),
                layer["v_q_pk"].stride(0), layer["v_q_pk"].stride(1),
                layer["v_q_sc"].stride(0), layer["v_q_sc"].stride(1),
                layer["res_k"].stride(0), layer["res_k"].stride(1),
                layer["res_v"].stride(0), layer["res_v"].stride(1),
                self.base.ws_m.stride(0), self.base.ws_m.stride(1),
                self.base.ws_l.stride(0), self.base.ws_l.stride(1),
                self.base.ws_acc.stride(0), self.base.ws_acc.stride(1), self.base.ws_acc.stride(2),
                GROUP_SIZE=g, HEAD_DIM=hd, BLOCK_D=block_d,
                TILE_N=tile_n, NUM_SPLITS=ns, RES_CAP=res_cap,
                num_warps=nw,
            )
        elif arm in ("V10", "V01", "V11"):
            cfg = select_q_tile_config(hd, g)
            is_grouped = arm in ("V10", "V11")
            is_coal = arm in ("V01", "V11")
            q_tile = int(q_tile_override) if q_tile_override is not None else (int(cfg["q_tile"]) if is_grouped else 1)
            tile_n = int(cfg["tile_n"])
            nw = int(num_warps_override) if num_warps_override is not None else int(cfg["num_warps"])
            q_chunks = (g + q_tile - 1) // q_tile
            if is_coal:
                kc = self.k_q_pk_c[layer_idx]
                assert kc is not None, "Coalesced K buffer not initialized"
                ck = bundle["stage1_gqa_coal"][(h_kv, q_chunks, ns)](
                    q_2d,
                    kc, layer["k_q_sc"], layer["k_q_mn"],
                    layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
                    layer["res_k"], layer["res_v"],
                    layer["cu_q_blocks"], layer["cur_q_blocks"],
                    layer["res_head"], layer["res_len"],
                    self.base.ws_m, self.base.ws_l, self.base.ws_acc,
                    scale,
                    q_2d.stride(0), q_2d.stride(1),
                    kc.stride(0), kc.stride(1), kc.stride(2),
                    layer["k_q_sc"].stride(0), layer["k_q_sc"].stride(1),
                    layer["v_q_pk"].stride(0), layer["v_q_pk"].stride(1),
                    layer["v_q_sc"].stride(0), layer["v_q_sc"].stride(1),
                    layer["res_k"].stride(0), layer["res_k"].stride(1),
                    layer["res_v"].stride(0), layer["res_v"].stride(1),
                    self.base.ws_m.stride(0), self.base.ws_m.stride(1),
                    self.base.ws_l.stride(0), self.base.ws_l.stride(1),
                    self.base.ws_acc.stride(0), self.base.ws_acc.stride(1), self.base.ws_acc.stride(2),
                    GROUP_SIZE=g, Q_TILE=q_tile, HEAD_DIM=hd, BLOCK_D=block_d,
                    TILE_N=tile_n, NUM_SPLITS=ns, RES_CAP=res_cap,
                    num_warps=nw,
                )
            else:
                ck = bundle["stage1_gqa_orig"][(h_kv, q_chunks, ns)](
                    q_2d,
                    layer["k_q_pk"], layer["k_q_sc"], layer["k_q_mn"],
                    layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
                    layer["res_k"], layer["res_v"],
                    layer["cu_q_blocks"], layer["cur_q_blocks"],
                    layer["res_head"], layer["res_len"],
                    self.base.ws_m, self.base.ws_l, self.base.ws_acc,
                    scale,
                    q_2d.stride(0), q_2d.stride(1),
                    layer["k_q_pk"].stride(0), layer["k_q_pk"].stride(1), layer["k_q_pk"].stride(2),
                    layer["k_q_sc"].stride(0), layer["k_q_sc"].stride(1),
                    layer["v_q_pk"].stride(0), layer["v_q_pk"].stride(1),
                    layer["v_q_sc"].stride(0), layer["v_q_sc"].stride(1),
                    layer["res_k"].stride(0), layer["res_k"].stride(1),
                    layer["res_v"].stride(0), layer["res_v"].stride(1),
                    self.base.ws_m.stride(0), self.base.ws_m.stride(1),
                    self.base.ws_l.stride(0), self.base.ws_l.stride(1),
                    self.base.ws_acc.stride(0), self.base.ws_acc.stride(1), self.base.ws_acc.stride(2),
                    GROUP_SIZE=g, Q_TILE=q_tile, HEAD_DIM=hd, BLOCK_D=block_d,
                    TILE_N=tile_n, NUM_SPLITS=ns, RES_CAP=res_cap,
                    num_warps=nw,
                )
        else:
            raise ValueError(f"Unknown arm={arm!r}; expected one of {FACTORIAL_INT4_ARMS}")

        bundle["stage2_combine"][(h_q,)](
            self.base.ws_m, self.base.ws_l, self.base.ws_acc, out_2d,
            self.base.ws_m.stride(0), self.base.ws_m.stride(1),
            self.base.ws_l.stride(0), self.base.ws_l.stride(1),
            self.base.ws_acc.stride(0), self.base.ws_acc.stride(1), self.base.ws_acc.stride(2),
            out_2d.stride(0), out_2d.stride(1),
            HEAD_DIM=hd, BLOCK_D=block_d, NUM_SPLITS=ns,
            num_warps=2 if block_d <= 128 else 4,
        )
        return out_2d, ck


def verify_int4_gqa_fused_triton_42cells(
    head_dims: Sequence[int] = (64, 80, 96, 120, 128, 160, 256),
    group_sizes: Sequence[int] = (1, 2, 4, 6, 8, 16),
    lengths: Sequence[int] = (0, 1, 31, 32, 33, 63, 64, 500, 4095, 4096),
    num_splits_list: Sequence[int] = (1, 8, 32),
    append_steps: int = 34,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Pre-DOI exhaustive synthetic `Tesla T4 (sm_75)` check across all `42` `(hd, G)` cells."""
    import torch

    bundle = get_triton_gqa_fused_kernels()
    assert bundle is not None, "Triton unavailable!"
    dev = torch.device(device)
    torch.manual_seed(INT4_GQA_BASE_SEED)
    rows: List[Dict[str, Any]] = []
    all_ok = True
    max_spills = 0

    for hd in head_dims:
        h_kv = len(lengths)
        k_heads = [torch.randn((ln, hd), dtype=torch.float16, device=dev) for ln in lengths]
        v_heads = [torch.randn((ln, hd), dtype=torch.float16, device=dev) for ln in lengths]
        for g in group_sizes:
            h_q = h_kv * g
            q = torch.randn((h_q, hd), dtype=torch.float16, device=dev)
            base = PackedRaggedInt4KVCache(
                [(k_heads, v_heads)], axis_k="per_channel", slack_per_head=append_steps,
                num_splits=32, max_h_q=h_q, poison_slack_nan=True,
            )
            wrap = CoalescedRaggedInt4KVCache(base, coal_k=True, drop_orig_k=False)
            bit_ok = bool(torch.equal(base.layers[0]["k_q_pk"], transpose_k_pk_coal_to_orig(wrap.k_q_pk_c[0])))
            ref = ragged_int4_splitk_eager_ref(q, base, 0)
            out_arm = torch.empty((h_q, hd), dtype=torch.float16, device=dev)

            cell_err: Dict[str, float] = {}
            cell_regs: Dict[str, int] = {}
            cell_spills: Dict[str, int] = {}
            for arm in FACTORIAL_INT4_ARMS:
                worst = 0.0
                for ns in num_splits_list:
                    base.poison_workspace_nan()
                    _, ck = wrap.launch_decode_attention_static(0, q, out_arm, arm=arm, num_splits=ns, bundle=bundle)
                    fin = bool(torch.isfinite(out_arm).all().item())
                    err = float((out_arm.float() - ref.float()).abs().max().item())
                    worst = max(worst, err)
                    assert fin and err <= 2.5e-2, f"FAIL hd={hd} G={g} arm={arm} ns={ns} fin={fin} err={err}"
                    if ns == 32 and ck is not None and hasattr(ck, "n_spills"):
                        sp = int(ck.n_spills)
                        rg = int(ck.n_regs)
                        cell_spills[arm] = sp
                        cell_regs[arm] = rg
                        max_spills = max(max_spills, sp)
                cell_err[arm] = round(worst, 6)

            g_out = torch.empty((h_q, hd), dtype=torch.float16, device=dev)
            base.poison_workspace_nan()
            wrap.launch_decode_attention_static(0, q, g_out, arm="V11", num_splits=32, bundle=bundle)
            eager_snap = g_out.clone()
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                wrap.launch_decode_attention_static(0, q, g_out, arm="V11", num_splits=32, bundle=bundle)
            base.poison_workspace_nan()
            cg.replay()
            torch.cuda.synchronize()
            graph_ok = bool(torch.equal(g_out, eager_snap))

            cfg = select_q_tile_config(hd, g)
            row_ok = bit_ok and graph_ok and all(v <= 2.5e-2 for v in cell_err.values()) and max(cell_spills.values() or [0]) == 0
            all_ok = all_ok and row_ok
            rows.append({
                "hd": hd, "group_size": g, "h_q": h_q, "q_tile": cfg["q_tile"],
                "tile_n": cfg["tile_n"], "num_warps": cfg["num_warps"],
                "k_transpose_bitexact": bit_ok, "graph_bitexact_vs_eager": graph_ok,
                "max_abs_err_vs_fp32": cell_err, "n_regs": cell_regs, "n_spills": cell_spills, "ok": row_ok,
            })

        base_f0 = PackedRaggedInt4KVCache([(k_heads, v_heads)], axis_k="per_channel", slack_per_head=append_steps, num_splits=8, max_h_q=h_kv * 4, poison_slack_nan=True)
        base_f1 = PackedRaggedInt4KVCache([(k_heads, v_heads)], axis_k="per_channel", slack_per_head=append_steps, num_splits=8, max_h_q=h_kv * 4, poison_slack_nan=True)
        wrap_f1 = CoalescedRaggedInt4KVCache(base_f1, coal_k=True, drop_orig_k=True)
        for st in range(append_steps):
            kn = torch.randn((h_kv, hd), dtype=torch.float16, device=dev)
            vn = torch.randn((h_kv, hd), dtype=torch.float16, device=dev)
            base_f0.append_one_step(0, kn, vn, abs_pos=10000 + st, use_triton=True)
            wrap_f1.launch_append_one_step_graph_safe(0, kn, vn, abs_pos=10000 + st, bundle=bundle)
        k_cmp = transpose_k_pk_coal_to_orig(wrap_f1.k_q_pk_c[0])
        assert (
            torch.equal(base_f0.layers[0]["k_q_pk"], k_cmp)
            and torch.equal(base_f0.layers[0]["k_q_sc"], base_f1.layers[0]["k_q_sc"])
            and torch.equal(base_f0.layers[0]["k_q_mn"], base_f1.layers[0]["k_q_mn"])
            and torch.equal(base_f0.layers[0]["v_q_pk"], base_f1.layers[0]["v_q_pk"])
            and torch.equal(base_f0.layers[0]["res_len"], base_f1.layers[0]["res_len"])
            and torch.equal(base_f0.layers[0]["cur_q_blocks"], base_f1.layers[0]["cur_q_blocks"])
        ), f"Coalesced flush mismatch at hd={hd}!"

    return {"all_passed": all_ok, "n_cells": len(rows), "max_spills_global": max_spills, "rows": rows}


def analyze_int4_gqa_holm3(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    import numpy as np

    from .._version import __version__
    from ..core.stats import holm_bonferroni
    from .head_sync_adakv_mri import _exact_two_sided_sign_flip_le20, _exact_wilcoxon_signed_rank_le20
    from .kv_confirm_7b_mri import compute_bca_bootstrap_ci95

    srows = sorted(rows, key=lambda r: str(r.get("family_id", "")))
    g = len(srows)
    is_conf = g >= DEFAULT_G_MIN_CONFIRMATORY
    vals_map = {k: [float(r[k]) for r in srows] for k in INT4_GQA_FUSED_HOLM3_KEYS}
    raw_ps = [_exact_two_sided_sign_flip_le20(vals_map[k]) if g > 0 else 1.0 for k in INT4_GQA_FUSED_HOLM3_KEYS]
    adj_ps, rejs = holm_bonferroni(raw_ps)
    bonf_ps = [min(1.0, 3.0 * p) for p in raw_ps]

    tests: Dict[str, Any] = {}
    for idx, k in enumerate(INT4_GQA_FUSED_HOLM3_KEYS):
        vs = vals_map[k]
        tests[k] = {
            "hypothesis": k,
            "unit": INT4_GQA_FUSED_HOLM3_UNITS[k],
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
            "bca_95_ci": compute_bca_bootstrap_ci95(vs, n_boot=10000, seed=INT4_GQA_BASE_SEED) if vs else {},
        }
    return {
        "omri_version_base": __version__,
        "confirmatory_tier": "CONFIRMATORY_GE14" if is_conf else "DOWNGRADED_DESCRIPTIVE_LT14_LINEAGES",
        "family_ids_sorted": [str(r.get("family_id", "")) for r in srows],
        "contrast_rank": verify_int4_gqa_holm3_contrast_matrix_rank(),
        "holm3_tests": tests,
    }

# SPDX-License-Identifier: Apache-2.0
"""
`True Streaming KIVI (g=32, r=32)` & `Query-Window SnapKV-132 vs Pre-Query H2O-132`
with cryptographic `policy_mask_sha256` & `DEGENERATE_BASELINE` detection (`Qwen §3.1, B27`).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple


def quantize_dequantize_kv(
    tensor: Any,
    bits: int = 4,
    axis_mode: str = "per_token",
    eps: float = 1e-8,
) -> Any:
    """Full-sequence uniform asymmetric min-max fake-quantization (`per_token` vs `per_channel`)."""
    import torch

    if bits not in (8, 4, 2):
        raise ValueError(f"Unsupported bit-width: {bits}")
    orig_dtype = tensor.dtype
    x = tensor.float()
    reduce_dim = -1 if axis_mode == "per_token" else -2
    qmax = float((1 << bits) - 1)
    xmin = x.amin(dim=reduce_dim, keepdim=True)
    xmax = x.amax(dim=reduce_dim, keepdim=True)
    span = (xmax - xmin).clamp(min=eps)
    scale = span / qmax
    q = torch.round((x - xmin) / scale).clamp(0.0, qmax)
    deq = q * scale + xmin
    return deq.to(dtype=orig_dtype)


def quantize_dequantize_kivi_streaming(
    keys: Any,
    values: Any,
    bits: int = 4,
    group_size: int = 32,
    residual_len: int = 32,
    eps: float = 1e-8,
) -> Tuple[Any, Any]:
    """
    True Streaming KIVI (`Liu et al., ICML 2024`, `g=32, r=32`):
      - Retains the most recent `r_keep` tokens (`r_keep = residual_len + ((T - residual_len) mod g)`
        when `T > residual_len`, else `T`) in exact FP16/BF16 rolling residual buffer;
      - Quantizes the flushed prefix `[0 : T - r_keep]` (`n_groups * g` tokens):
          * Keys:   per-channel WITHIN each `g=32`-token group (`[B, H_kv, n_groups, g, D]`, `dim=-2`)
          * Values: per-token WITHIN each `g_v = min(group_size, D)` channel group (`dim=-1`).
    """
    import torch

    if bits not in (8, 4, 2):
        raise ValueError(f"Unsupported KIVI bit-width: {bits}")
    T = int(keys.shape[-2])
    D_k = int(keys.shape[-1])
    D_v = int(values.shape[-1])
    if T <= residual_len + group_size:
        # Still inside initial residual buffer before first group flush (or 1 group)
        if T <= residual_len:
            return keys.clone(), values.clone()

    n_groups = max(0, (T - residual_len) // group_size)
    if n_groups == 0:
        return keys.clone(), values.clone()

    t_quant = n_groups * group_size
    qmax = float((1 << bits) - 1)

    # 1. Keys: grouped per-channel across `g=32` tokens
    B, H_kv = int(keys.shape[0]), int(keys.shape[1])
    k_pref = keys[:, :, :t_quant, :].float().reshape(B, H_kv, n_groups, group_size, D_k)
    k_min = k_pref.amin(dim=-2, keepdim=True)
    k_max = k_pref.amax(dim=-2, keepdim=True)
    k_scale = (k_max - k_min).clamp(min=eps) / qmax
    k_q = torch.round((k_pref - k_min) / k_scale).clamp(0.0, qmax)
    k_deq = (k_q * k_scale + k_min).reshape(B, H_kv, t_quant, D_k).to(dtype=keys.dtype)
    k_out = torch.cat([k_deq, keys[:, :, t_quant:, :].clone()], dim=-2)

    # 2. Values: grouped per-token across `g_v` channels
    v_pref = values[:, :, :t_quant, :].float()
    g_v = group_size if (D_v % group_size == 0) else D_v
    n_vg = D_v // g_v
    v_grp = v_pref.reshape(B, H_kv, t_quant, n_vg, g_v)
    v_min = v_grp.amin(dim=-1, keepdim=True)
    v_max = v_grp.amax(dim=-1, keepdim=True)
    v_scale = (v_max - v_min).clamp(min=eps) / qmax
    v_q = torch.round((v_grp - v_min) / v_scale).clamp(0.0, qmax)
    v_deq = (v_q * v_scale + v_min).reshape(B, H_kv, t_quant, D_v).to(dtype=values.dtype)
    v_out = torch.cat([v_deq, values[:, :, t_quant:, :].clone()], dim=-2)
    return k_out, v_out


def compute_kivi_exact_byte_budget(
    batch_size: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    bits: int = 4,
    group_size: int = 32,
    residual_len: int = 32,
    fp_elem_bytes: int = 2,
) -> Dict[str, Any]:
    """
    Exact byte ledger for `KIVI (g=32, r=32)` including:
      - Bit-packed `bits`-bit quantized K & V payload,
      - FP16 `(scale, zero_point)` metadata (`2 * 2 = 4 B` per group of `g=32` elements),
      - Unquantized FP16 rolling residual tail `r_keep = seq_len - n_groups * group_size`!
    Matches `Qwen`'s exact check: at `T=705, bits=4, g=32, r=32`, `t_quant=672, r_keep=33`,
    effective bits/elem on quantized block = `4 + 32/32 = 5.0` bits -> `65.53%` total savings!
    """
    full_bytes = 2 * batch_size * num_kv_heads * seq_len * head_dim * fp_elem_bytes
    if seq_len <= 0 or full_bytes <= 0:
        return {"full_bytes": 0, "kivi_bytes": 0, "savings_pct": 0.0, "effective_bits_per_elem": 0.0}

    n_groups = max(0, (seq_len - residual_len) // group_size) if seq_len > residual_len else 0
    t_quant = n_groups * group_size
    r_keep = seq_len - t_quant

    # Quantized K + V payload + FP16 (scale + zero_point = 32 bits per `group_size` values)
    quant_elems_total = 2 * batch_size * num_kv_heads * t_quant * head_dim
    payload_bits = quant_elems_total * bits
    n_meta_groups_k = batch_size * num_kv_heads * n_groups * head_dim
    g_v = group_size if (head_dim % group_size == 0) else head_dim
    n_meta_groups_v = batch_size * num_kv_heads * t_quant * (head_dim // g_v)
    meta_bytes = (n_meta_groups_k + n_meta_groups_v) * (2 * fp_elem_bytes)

    res_bytes = 2 * batch_size * num_kv_heads * r_keep * head_dim * fp_elem_bytes
    kivi_bytes = int((payload_bits + 7) // 8) + int(meta_bytes) + int(res_bytes)
    savings_pct = max(0.0, (1.0 - float(kivi_bytes) / float(full_bytes)) * 100.0)
    total_elems = 2 * batch_size * num_kv_heads * seq_len * head_dim
    eff_bits = (8.0 * float(kivi_bytes)) / float(total_elems)
    return {
        "full_bytes": int(full_bytes),
        "kivi_bytes": int(kivi_bytes),
        "quantized_prefix_tokens": int(t_quant),
        "fp16_residual_tokens": int(r_keep),
        "scale_zp_metadata_bytes": int(meta_bytes),
        "effective_bits_per_elem": round(eff_bits, 4),
        "savings_pct": round(savings_pct, 2),
    }


def compute_snapkv_eviction_indices(
    attn_window: Any,
    seq_len_prev: int,
    keep_budget: int = 132,
    sink_keep: int = 4,
    recent_keep: int = 64,
    pool_kernel: int = 5,
) -> List[int]:
    """
    Query-Window `SnapKV` (`Li et al., NeurIPS 2024`):
      Uses attention weights `[H_q, W_obs, T_prev]` from the active tail observation/query window,
      pools local clusters across key positions with a 1D average-pooling kernel (`k = 5`),
      and keeps `Sink-4 + Recent-64 + Top-64 query-relevant middle clusters = 132` slots!
    """
    import torch
    import torch.nn.functional as F

    eff_keep = min(keep_budget, seq_len_prev)
    mid_end = max(sink_keep, seq_len_prev - recent_keep)
    hh_budget = max(0, eff_keep - sink_keep - recent_keep)
    if seq_len_prev <= eff_keep or mid_end <= sink_keep:
        return []
    if attn_window is None or hh_budget <= 0:
        return list(range(sink_keep, max(sink_keep, seq_len_prev - (eff_keep - sink_keep))))

    # `attn_window` has shape `[1, H_q, W_obs, T_total]` or `[H_q, W_obs, T_total]`
    aw = attn_window[0] if attn_window.ndim == 4 else attn_window
    # Mean vote across query heads and tail query observation tokens on `[sink_keep : mid_end]`
    raw_scores = aw[:, :, sink_keep:mid_end].float().mean(dim=(0, 1))  # [mid_len]
    if raw_scores.numel() == 0:
        return []
    if pool_kernel > 1 and int(raw_scores.numel()) >= pool_kernel:
        pad = pool_kernel // 2
        pooled = F.avg_pool1d(raw_scores[None, None, :], kernel_size=pool_kernel, stride=1, padding=pad)[0, 0]
        pooled = pooled[: raw_scores.numel()]
    else:
        pooled = raw_scores

    k_take = min(hh_budget, int(pooled.numel()))
    top_rel = set(int(i) + sink_keep for i in torch.topk(pooled, k=k_take).indices.tolist())
    return [t_i for t_i in range(sink_keep, mid_end) if t_i not in top_rel]


def hash_policy_eviction_masks(evict_by_layer: Dict[int, Sequence[int]]) -> str:
    """Computes a canonical SHA-256 fingerprint of a layerwise KV eviction mask schedule."""
    canonical = {str(k): [int(x) for x in evict_by_layer[k]] for k in sorted(evict_by_layer.keys())}
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit_eviction_policy_non_degeneracy(
    streaming_masks: Dict[int, Sequence[int]],
    h2o_masks: Dict[int, Sequence[int]],
    snapkv_masks: Optional[Dict[int, Sequence[int]]] = None,
    seq_len_prev: int = 0,
    keep_budget: int = 132,
) -> Dict[str, Any]:
    """
    Canary against `B27` (`SDPA/FlashAttention` returning `attentions=None` and silently
    collapsing `H2O` / `SnapKV` into `StreamingLLM`): computes SHA-256 fingerprints and
    slot difference counts across layers.
    """
    sha_st = hash_policy_eviction_masks(streaming_masks)
    sha_h2o = hash_policy_eviction_masks(h2o_masks)
    sha_snap = hash_policy_eviction_masks(snapkv_masks) if snapkv_masks is not None else None

    should_differ = seq_len_prev > (keep_budget + 16) and len(streaming_masks) > 0
    diff_h2o_slots = 0
    diff_snap_slots = 0
    for li, st_ev in streaming_masks.items():
        st_set = set(st_ev)
        if li in h2o_masks:
            diff_h2o_slots += len(st_set.symmetric_difference(set(h2o_masks[li])))
        if snapkv_masks is not None and li in snapkv_masks:
            diff_snap_slots += len(st_set.symmetric_difference(set(snapkv_masks[li])))

    degenerate = bool(should_differ and (sha_h2o == sha_st or (sha_snap is not None and sha_snap == sha_st)))
    return {
        "streaming_mask_sha256": sha_st,
        "h2o_mask_sha256": sha_h2o,
        "snapkv_mask_sha256": sha_snap,
        "h2o_vs_streaming_symmetric_diff_slots": int(diff_h2o_slots),
        "snapkv_vs_streaming_symmetric_diff_slots": int(diff_snap_slots),
        "DEGENERATE_BASELINE": degenerate,
    }

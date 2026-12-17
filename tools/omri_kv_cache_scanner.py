#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
OMRI Level-6: Live KV-Cache MRI Tomograph (`tools/omri_kv_cache_scanner.py`)
============================================================================
Vendor-neutral mechanistic tomography & causal surgery scanner for live
`past_key_values` (KV-cache) across Dense MHA, GQA, QK-Norm, Sliding-Window,
and Hybrid SSM+Attention (`NoPE` / `Mamba-2` + `GQA`) language models, with
direct byte-for-byte & rank-per-MiB comparison against fixed-size matrix
recurrent states (`RWKV-7` / `Arkon` `.arkdb = 16.50 MiB`).

Four-Level KV-Cache Measurement Protocol:
  - Level KV-0 (Cache Integrity & Byte Scaling Trajectory):
      Exact deduplicated tensor byte accounting across `T in [128, 512, 1024, 2048]`
      (separating `O(T)` attention KV-cache from `O(1)` recurrent SSM/Conv states),
      cache-vs-unrolled causal logit equivalence verification, snapshot-restore
      determinism check (`0.0` repeatability drift), and KV-exceeds-weights crossover `T*`.
  - Level KV-1 (Spectral Geometry & Key-vs-Value Anisotropy):
      Per-layer / per-head `Stable Rank`, `Entropic Rank`, and `Participation Ratio`
      on BOTH raw and mean-centered `K` and `V` matrices; DC carrier / mean-bias
      energy fraction `T ||mu||^2 / ||M||_F^2`; top-r (`r = 4, 8, 16, 32`) centered
      SVD energy capture; channel-outlier vs token-outlier asymmetry ratio (`KIVI`
      geometry); temporal adjacent-token cosine autocorrelation; and Information
      Density (`Entropic Rank Sum / MiB`).
  - Level KV-2 (Attention Sinks, "No-Op Parking Brake" & Persistent Zombie Slots):
      Exact multi-step causal readout over `W = 32` consecutive query positions
      (`q_len = 32` over `T`-token cache -> `64x` lower VRAM than full `T x T` maps):
      Sink probability mass (`pos 0` & `pos 0..3`), Sink Value-Norm Drain
      `||v_0||_2 / mean_{t>=4} ||v_t||_2`, vector contribution dampening factor,
      effective attended tokens `N_eff = exp(H(alpha))`, instantaneous per-head &
      all-head-union dead KV `%`, and 32-step persistent zombie KV `%` (`< 1e-3`
      relative vector contribution across ALL heads and ALL 32 consecutive steps).
  - Level KV-3 (Causal Counterfactual KV-Cache Surgery & Out-of-Sample Pillar Validation):
      1,000-resample paired bootstrap 95% CIs + Benjamini-Hochberg FDR (`q < 0.01`):
        A. Sink-4 Knockout vs Random-4 Middle Knockout;
        B. StreamingLLM (`Sink-4 + Recent-128`) vs Budget-Matched Heavy-Hitter (`H2O-132`)
           on BOTH general continuation `KL` AND `8-Key Long-Range Passkey` (`Delta = 640`);
        C. Asymmetric `K-only` vs `V-only` Compression Matrix (`INT8`, `INT4 per-token` vs
           `INT4 per-channel`, `INT2`, and centered `SVD rank-8 / rank-16`);
        D. Layer-by-Layer Long-Horizon KV Knockout Map -> automatic discovery of the model's
           sparse `Retrieval Pillar Layers`, validated out-of-sample on `8-Key Passkey`
           against a matched-budget Bottom-K non-pillar negative control.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from universal_layer_mri import (  # noqa: E402
    benjamini_hochberg_fdr,
    build_standardized_320_probe_bank,
    compute_three_spectral_ranks,
    paired_bootstrap_ci,
    set_deterministic_environment,
    sign_flip_pvalue,
)


# ---------------------------------------------------------------------------
# 1. Universal HuggingFace `past_key_values` Inspector & Zero-Drift Snapshot
# ---------------------------------------------------------------------------

@dataclass
class LayerKVEntry:
    model_layer_idx: int
    cache_slot_idx: int
    access_mode: str  # "layers_attr" | "kv_list" | "tuple"
    keys: Any         # torch.Tensor [B, H_kv, T, d_k]
    values: Any       # torch.Tensor [B, H_kv, T, d_v]


@dataclass
class CacheInspection:
    cache_class: str
    attention_layers: List[LayerKVEntry]
    recurrent_tensors: List[Dict[str, Any]]
    kv_key_bytes: int
    kv_value_bytes: int
    kv_total_bytes: int
    recurrent_total_bytes: int
    total_state_bytes: int
    seq_len_cached: int


def _tensor_storage_sig(t: Any) -> Tuple[int, int, Tuple[int, ...]]:
    try:
        ptr = int(t.untyped_storage().data_ptr())
    except Exception:
        ptr = int(t.data_ptr())
    return (ptr, int(t.storage_offset()), tuple(int(s) for s in t.shape))


def inspect_past_key_values(cache: Any) -> CacheInspection:
    """
    Universally extracts live `(K_l, V_l)` attention cache tensors and any `O(1)`
    recurrent/SSM state tensors (`conv_states`, `ssm_states`, `recurrent_states`)
    without double-counting aliased views or properties.
    """
    import torch

    if cache is None:
        return CacheInspection(
            cache_class="None",
            attention_layers=[],
            recurrent_tensors=[],
            kv_key_bytes=0,
            kv_value_bytes=0,
            kv_total_bytes=0,
            recurrent_total_bytes=0,
            total_state_bytes=0,
            seq_len_cached=0,
        )

    seen_sigs: set[Tuple[int, int, Tuple[int, ...]]] = set()
    attn_entries: List[LayerKVEntry] = []
    rec_entries: List[Dict[str, Any]] = []
    key_bytes = 0
    val_bytes = 0
    rec_bytes = 0

    # Priority 1: `transformers >= 4.50` `cache.layers` list of CacheLayerMixin objects
    used_layers_attr = False
    layers_obj = getattr(cache, "layers", None)
    if isinstance(layers_obj, list) and len(layers_obj) > 0:
        for li, lyr in enumerate(layers_obj):
            k_t = getattr(lyr, "keys", None)
            v_t = getattr(lyr, "values", None)
            if isinstance(k_t, torch.Tensor) and isinstance(v_t, torch.Tensor) and k_t.numel() > 0 and v_t.numel() > 0:
                used_layers_attr = True
                ksig = _tensor_storage_sig(k_t)
                vsig = _tensor_storage_sig(v_t)
                if ksig not in seen_sigs:
                    seen_sigs.add(ksig)
                    key_bytes += int(k_t.numel() * k_t.element_size())
                if vsig not in seen_sigs:
                    seen_sigs.add(vsig)
                    val_bytes += int(v_t.numel() * v_t.element_size())
                attn_entries.append(
                    LayerKVEntry(
                        model_layer_idx=int(li),
                        cache_slot_idx=int(li),
                        access_mode="layers_attr",
                        keys=k_t,
                        values=v_t,
                    )
                )
            else:
                # Check if a hybrid layer object inside `cache.layers` holds conv/ssm states
                for r_attr in ("conv_states", "ssm_states", "recurrent_state", "conv_state", "ssm_state"):
                    rt = getattr(lyr, r_attr, None)
                    if isinstance(rt, torch.Tensor) and rt.numel() > 0:
                        rsig = _tensor_storage_sig(rt)
                        if rsig not in seen_sigs:
                            seen_sigs.add(rsig)
                            nb = int(rt.numel() * rt.element_size())
                            rec_bytes += nb
                            rec_entries.append({
                                "layer_idx": int(li),
                                "kind": r_attr,
                                "shape": [int(x) for x in rt.shape],
                                "dtype": str(rt.dtype).replace("torch.", ""),
                                "nbytes": nb,
                            })

    # Priority 2: `DynamicCache` / `HybridMambaAttentionDynamicCache` `.key_cache` & `.value_cache` lists
    if not used_layers_attr and hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        kc_list = getattr(cache, "key_cache")
        vc_list = getattr(cache, "value_cache")
        if isinstance(kc_list, list) and isinstance(vc_list, list):
            for li in range(min(len(kc_list), len(vc_list))):
                k_t = kc_list[li]
                v_t = vc_list[li]
                if isinstance(k_t, torch.Tensor) and isinstance(v_t, torch.Tensor) and k_t.numel() > 0 and v_t.numel() > 0:
                    ksig = _tensor_storage_sig(k_t)
                    vsig = _tensor_storage_sig(v_t)
                    if ksig not in seen_sigs:
                        seen_sigs.add(ksig)
                        key_bytes += int(k_t.numel() * k_t.element_size())
                    if vsig not in seen_sigs:
                        seen_sigs.add(vsig)
                        val_bytes += int(v_t.numel() * v_t.element_size())
                    attn_entries.append(
                        LayerKVEntry(
                            model_layer_idx=int(li),
                            cache_slot_idx=int(li),
                            access_mode="kv_list",
                            keys=k_t,
                            values=v_t,
                        )
                    )

    # Priority 3: Legacy tuple/list of `(K_l, V_l)` pairs
    if not attn_entries and isinstance(cache, (tuple, list)):
        for li, item in enumerate(cache):
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                k_t, v_t = item[0], item[1]
                if isinstance(k_t, torch.Tensor) and isinstance(v_t, torch.Tensor) and k_t.numel() > 0 and v_t.numel() > 0:
                    ksig = _tensor_storage_sig(k_t)
                    vsig = _tensor_storage_sig(v_t)
                    if ksig not in seen_sigs:
                        seen_sigs.add(ksig)
                        key_bytes += int(k_t.numel() * k_t.element_size())
                    if vsig not in seen_sigs:
                        seen_sigs.add(vsig)
                        val_bytes += int(v_t.numel() * v_t.element_size())
                    attn_entries.append(
                        LayerKVEntry(
                            model_layer_idx=int(li),
                            cache_slot_idx=int(li),
                            access_mode="tuple",
                            keys=k_t,
                            values=v_t,
                        )
                    )

    # Top-level recurrent/SSM state lists on Hybrid caches (e.g., `HybridMambaAttentionDynamicCache`)
    for r_attr in ("conv_states", "ssm_states", "recurrent_states"):
        r_container = getattr(cache, r_attr, None)
        if isinstance(r_container, (list, tuple)):
            for li, rt in enumerate(r_container):
                if isinstance(rt, torch.Tensor) and rt.numel() > 0:
                    rsig = _tensor_storage_sig(rt)
                    if rsig not in seen_sigs:
                        seen_sigs.add(rsig)
                        nb = int(rt.numel() * rt.element_size())
                        rec_bytes += nb
                        rec_entries.append({
                            "layer_idx": int(li),
                            "kind": r_attr,
                            "shape": [int(x) for x in rt.shape],
                            "dtype": str(rt.dtype).replace("torch.", ""),
                            "nbytes": nb,
                        })
        elif isinstance(r_container, dict):
            for li, rt in r_container.items():
                if isinstance(rt, torch.Tensor) and rt.numel() > 0:
                    rsig = _tensor_storage_sig(rt)
                    if rsig not in seen_sigs:
                        seen_sigs.add(rsig)
                        nb = int(rt.numel() * rt.element_size())
                        rec_bytes += nb
                        rec_entries.append({
                            "layer_idx": int(li) if isinstance(li, int) else -1,
                            "kind": r_attr,
                            "shape": [int(x) for x in rt.shape],
                            "dtype": str(rt.dtype).replace("torch.", ""),
                            "nbytes": nb,
                        })

    seq_len = int(attn_entries[0].keys.shape[-2]) if attn_entries else 0
    kv_tot = key_bytes + val_bytes
    return CacheInspection(
        cache_class=type(cache).__name__,
        attention_layers=attn_entries,
        recurrent_tensors=rec_entries,
        kv_key_bytes=key_bytes,
        kv_value_bytes=val_bytes,
        kv_total_bytes=kv_tot,
        recurrent_total_bytes=rec_bytes,
        total_state_bytes=kv_tot + rec_bytes,
        seq_len_cached=seq_len,
    )


class LiveCacheSnapshot:
    """
    Captures an exact D2D clone of `past_key_values` after prefilling `T - 1` tokens,
    allowing dozens of in-place counterfactual KV-cache surgeries (`quantization`,
    `SVD low-rank truncation`, `token eviction`) on the `T`-th decode step with
    zero sequence-length creep and zero SSM state contamination.
    """

    def __init__(self, cache: Any) -> None:
        import torch

        self.is_tuple = isinstance(cache, tuple)
        self.insp = inspect_past_key_values(cache)
        self.kv_clones: List[Tuple[LayerKVEntry, Any, Any]] = [
            (ent, ent.keys.detach().clone(), ent.values.detach().clone())
            for ent in self.insp.attention_layers
        ]
        self.scalar_attrs: Dict[str, Any] = {}
        for attr in ("_seen_tokens", "seen_tokens", "has_previous_state"):
            if hasattr(cache, attr):
                val = getattr(cache, attr)
                if isinstance(val, (bool, int, float)):
                    self.scalar_attrs[attr] = val

        self.layer_scalar_attrs: List[Tuple[Any, str, Any]] = []
        layers_obj = getattr(cache, "layers", None)
        if isinstance(layers_obj, list):
            for lyr in layers_obj:
                for attr in ("_seen_tokens", "seen_tokens", "cumulative_length"):
                    if hasattr(lyr, attr):
                        val = getattr(lyr, attr)
                        if isinstance(val, (int, float)):
                            self.layer_scalar_attrs.append((lyr, attr, val))
                for r_attr in ("conv_states", "ssm_states", "recurrent_state", "conv_state", "ssm_state"):
                    rt = getattr(lyr, r_attr, None)
                    if isinstance(rt, torch.Tensor) and rt.numel() > 0:
                        self.layer_scalar_attrs.append((lyr, r_attr, rt.detach().clone()))

        self.recurrent_clones: List[Tuple[Any, Any, Any]] = []
        for r_attr in ("conv_states", "ssm_states", "recurrent_states"):
            r_container = getattr(cache, r_attr, None)
            if isinstance(r_container, list):
                for li, rt in enumerate(r_container):
                    if isinstance(rt, torch.Tensor) and rt.numel() > 0:
                        self.recurrent_clones.append((r_container, li, rt.detach().clone()))
            elif isinstance(r_container, dict):
                for li, rt in r_container.items():
                    if isinstance(rt, torch.Tensor) and rt.numel() > 0:
                        self.recurrent_clones.append((r_container, li, rt.detach().clone()))

    def restore(
        self,
        cache: Any,
        kv_mutator: Optional[Callable[[int, Any, Any], Tuple[Any, Any]]] = None,
    ) -> Any:
        import torch

        if self.is_tuple:
            out_list = list(cache)
            for ent, k_orig, v_orig in self.kv_clones:
                k_new = k_orig.clone()
                v_new = v_orig.clone()
                if kv_mutator is not None:
                    k_new, v_new = kv_mutator(ent.model_layer_idx, k_new, v_new)
                old_tuple = out_list[ent.cache_slot_idx]
                if isinstance(old_tuple, tuple) and len(old_tuple) > 2:
                    out_list[ent.cache_slot_idx] = (k_new, v_new) + old_tuple[2:]
                else:
                    out_list[ent.cache_slot_idx] = (k_new, v_new)
            return tuple(out_list)

        for attr, val in self.scalar_attrs.items():
            try:
                setattr(cache, attr, val)
            except Exception:
                pass

        for obj, attr, val in self.layer_scalar_attrs:
            try:
                if isinstance(val, torch.Tensor):
                    cur = getattr(obj, attr)
                    if isinstance(cur, torch.Tensor) and cur.shape == val.shape:
                        cur.copy_(val)
                    else:
                        setattr(obj, attr, val.clone())
                else:
                    setattr(obj, attr, val)
            except Exception:
                pass

        for container, key, saved_t in self.recurrent_clones:
            cur = container[key]
            if isinstance(cur, torch.Tensor) and cur.shape == saved_t.shape:
                cur.copy_(saved_t)
            else:
                container[key] = saved_t.clone()

        layers_list = getattr(cache, "layers", None)
        kc_list = getattr(cache, "key_cache", None)
        vc_list = getattr(cache, "value_cache", None)
        for ent, k_orig, v_orig in self.kv_clones:
            k_new = k_orig.clone()
            v_new = v_orig.clone()
            if kv_mutator is not None:
                k_new, v_new = kv_mutator(ent.model_layer_idx, k_new, v_new)
            slot = ent.cache_slot_idx
            if isinstance(layers_list, list) and slot < len(layers_list):
                lyr = layers_list[slot]
                if hasattr(lyr, "keys"):
                    lyr.keys = k_new
                if hasattr(lyr, "values"):
                    lyr.values = v_new
            if isinstance(kc_list, list) and slot < len(kc_list):
                kc_list[slot] = k_new
            if isinstance(vc_list, list) and slot < len(vc_list):
                vc_list[slot] = v_new
        return cache


# ---------------------------------------------------------------------------
# 2. KV-Cache Perturbation Operators (Quantization & Low-Rank SVD)
# ---------------------------------------------------------------------------

def quantize_dequantize_kv(
    tensor: Any,
    bits: int = 4,
    axis_mode: str = "per_token",
    eps: float = 1e-8,
) -> Any:
    """
    Uniform asymmetric min-max fake-quantization on a KV-cache tensor `[B, H_kv, T, d_h]`:
      - `axis_mode == "per_token"`:   scale/zero-point per `[B, H_kv, t, :]` (along channel dim `-1`)
      - `axis_mode == "per_channel"`: scale/zero-point per `[B, H_kv, :, c]` (along sequence dim `-2`, `KIVI` Key style)
    """
    import torch

    assert bits in (8, 4, 2), f"Unsupported bit-width: {bits}"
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


def svd_truncate_kv(
    tensor: Any,
    rank: int = 8,
    center: bool = True,
) -> Any:
    """
    Truncates each `[T, d_h]` head matrix inside `[B, H_kv, T, d_h]` to its top-`rank`
    singular components (optionally after subtracting the per-channel DC mean `mu`).
    """
    import torch

    orig_dtype = tensor.dtype
    x = tensor.float()
    B, H_kv, T, D = x.shape
    eff_r = min(int(rank), T, D)
    if eff_r >= min(T, D):
        return tensor.clone()
    flat = x.reshape(B * H_kv, T, D)
    if center:
        mu = flat.mean(dim=1, keepdim=True)
        work = flat - mu
    else:
        mu = None
        work = flat
    U, S, Vh = torch.linalg.svd(work, full_matrices=False)
    recon = (U[:, :, :eff_r] * S[:, None, :eff_r]) @ Vh[:, :eff_r, :]
    if mu is not None:
        recon = recon + mu
    return recon.reshape(B, H_kv, T, D).to(dtype=orig_dtype)


# ---------------------------------------------------------------------------
# 3. Level KV-1: Spectral Geometry, DC Mean Carrier Bias & Outlier Asymmetry
# ---------------------------------------------------------------------------

def analyze_kv_layer_geometry(keys: Any, values: Any, eps: float = 1e-12) -> Dict[str, Any]:
    """
    Analyzes a single layer's live `K` (`[1, H_kv, T, d_k]`) and `V` (`[1, H_kv, T, d_v]`)
    matrices across all `H_kv` heads in `FP64`/`FP32`:
      - Raw vs Mean-Centered `Stable Rank`, `Entropic Rank`, `Participation Ratio`
      - `DC Mean-Bias Energy %` (`100 * T * ||mu||_2^2 / ||M||_F^2`)
      - Centered SVD variance capture at `r = 4, 8, 16, 32`
      - Channel-outlier vs Token-outlier ratio (`max_rms / median_rms`)
      - Temporal adjacent-token cosine autocorrelation `cos(m_t, m_{t-1})`
    """
    import torch

    k_mat = keys[0].detach().float().cpu().numpy().astype(np.float64)    # [H_kv, T, d_k]
    v_mat = values[0].detach().float().cpu().numpy().astype(np.float64)  # [H_kv, T, d_v]
    H_kv, T, d_k = k_mat.shape
    d_v = v_mat.shape[-1]

    def _summarize_heads(arr: np.ndarray) -> Dict[str, Any]:
        raw_sr, raw_er, raw_pr = [], [], []
        cen_sr, cen_er, cen_pr = [], [], []
        std_sr, std_er, std_pr = [], [], []
        dc_pct_list = []
        cap_r = {4: [], 8: [], 16: [], 32: []}
        ch_outlier_list = []
        tok_outlier_list = []
        adj_cos_list = []

        for h in range(arr.shape[0]):
            M = arr[h]  # [T, D]
            tot_e = float(np.sum(np.square(M)))
            mu = M.mean(axis=0, keepdims=True)  # [1, D]
            dc_e = float(T * np.sum(np.square(mu)))
            dc_pct_list.append(100.0 * dc_e / max(tot_e, eps))

            # Stage 1: Raw spectrum (sensitive to DC mean carrier offset)
            s_raw = np.linalg.svd(M, compute_uv=False)
            rk_raw = compute_three_spectral_ranks(s_raw, eps=eps)
            raw_sr.append(rk_raw["stable_rank"])
            raw_er.append(rk_raw["entropic_rank"])
            raw_pr.append(rk_raw["participation_ratio"])

            # Stage 2: Mean-centered covariance spectrum (removes DC carrier, sensitive to AC channel outliers)
            Mc = M - mu
            s_cen = np.linalg.svd(Mc, compute_uv=False)
            rk_cen = compute_three_spectral_ranks(s_cen, eps=eps)
            cen_sr.append(rk_cen["stable_rank"])
            cen_er.append(rk_cen["entropic_rank"])
            cen_pr.append(rk_cen["participation_ratio"])

            # Stage 3: Channel-standardized correlation spectrum `(M - mu) / sigma_c`
            # (reveals true multi-channel degrees of freedom once `d_h` per-channel gain scales are factored out!)
            ch_std = np.sqrt(np.mean(np.square(Mc), axis=0, keepdims=True) + eps)
            Mz = Mc / ch_std
            s_std = np.linalg.svd(Mz, compute_uv=False)
            rk_std = compute_three_spectral_ranks(s_std, eps=eps)
            std_sr.append(rk_std["stable_rank"])
            std_er.append(rk_std["entropic_rank"])
            std_pr.append(rk_std["participation_ratio"])

            s2_c = np.square(s_cen)
            s2_tot = max(float(np.sum(s2_c)), eps)
            for rv in (4, 8, 16, 32):
                cap_r[rv].append(100.0 * float(np.sum(s2_c[: min(rv, s2_c.size)])) / s2_tot)

            ch_rms = np.sqrt(np.mean(np.square(M), axis=0) + eps)
            tok_rms = np.sqrt(np.mean(np.square(M), axis=1) + eps)
            ch_outlier_list.append(float(np.max(ch_rms) / max(float(np.median(ch_rms)), eps)))
            tok_outlier_list.append(float(np.max(tok_rms) / max(float(np.median(tok_rms)), eps)))

            if T >= 2:
                n0 = np.linalg.norm(M[:-1], axis=1)
                n1 = np.linalg.norm(M[1:], axis=1)
                denom = np.maximum(n0 * n1, eps)
                adj_cos = float(np.mean(np.sum(M[:-1] * M[1:], axis=1) / denom))
            else:
                adj_cos = 0.0
            adj_cos_list.append(adj_cos)

        return {
            "raw_stable_rank": round(float(np.mean(raw_sr)), 4),
            "raw_entropic_rank": round(float(np.mean(raw_er)), 4),
            "raw_participation_ratio": round(float(np.mean(raw_pr)), 4),
            "centered_stable_rank": round(float(np.mean(cen_sr)), 4),
            "centered_entropic_rank": round(float(np.mean(cen_er)), 4),
            "centered_participation_ratio": round(float(np.mean(cen_pr)), 4),
            "standardized_stable_rank": round(float(np.mean(std_sr)), 4),
            "standardized_entropic_rank": round(float(np.mean(std_er)), 4),
            "standardized_participation_ratio": round(float(np.mean(std_pr)), 4),
            "centered_entropic_rank_sum_heads": round(float(np.sum(cen_er)), 4),
            "standardized_entropic_rank_sum_heads": round(float(np.sum(std_er)), 4),
            "dc_mean_carrier_energy_pct": round(float(np.mean(dc_pct_list)), 3),
            "centered_svd_energy_capture_pct": {
                f"rank_{rv}": round(float(np.mean(cap_r[rv])), 2) for rv in (4, 8, 16, 32)
            },
            "channel_outlier_max_over_median_rms": round(float(np.mean(ch_outlier_list)), 4),
            "token_outlier_max_over_median_rms": round(float(np.mean(tok_outlier_list)), 4),
            "adjacent_token_cosine": round(float(np.mean(adj_cos_list)), 4),
        }

    k_stats = _summarize_heads(k_mat)
    v_stats = _summarize_heads(v_mat)
    return {
        "n_kv_heads": int(H_kv),
        "seq_len": int(T),
        "head_dim_k": int(d_k),
        "head_dim_v": int(d_v),
        "key_geometry": k_stats,
        "value_geometry": v_stats,
        "k_over_v_dc_bias_ratio": round(
            k_stats["dc_mean_carrier_energy_pct"] / max(v_stats["dc_mean_carrier_energy_pct"], 1e-4), 3
        ),
        "k_over_v_channel_outlier_ratio": round(
            k_stats["channel_outlier_max_over_median_rms"] / max(v_stats["channel_outlier_max_over_median_rms"], 1e-4), 3
        ),
    }


# ---------------------------------------------------------------------------
# 4. Level KV-2: Attention Sinks, Value-Norm Drain ("Parking Brake") & Zombies
# ---------------------------------------------------------------------------

def analyze_layer_sinks_and_zombies(
    attn_probs_window: Any,
    values_full: Any,
    zombie_rel_threshold: float = 1e-3,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """
    Analyzes exact causal attention probabilities `attn_probs_window` (`[H_q, W, T]`)
    from `W` consecutive query tokens (`q in [T - W .. T - 1]`) attending over `values_full`
    (`[H_kv, T, d_v]`, GQA-expanded to `[H_q, T, d_v]`):
      1. Sink mass at `pos 0` and `pos 0..3`;
      2. Value-Norm Drain at `pos 0`: `||v_0||_2 / mean_{t >= 4} ||v_t||_2`;
      3. Actual vector contribution at `pos 0`: `||alpha_0 v_0||_2 / sum_t ||alpha_t v_t||_2`
         and the `parking_brake_dampening_factor = prob_pos0 / contrib_pos0`;
      4. Effective attended tokens `N_eff = exp(H(alpha))` out of `T`;
      5. Instantaneous per-head dead KV `%`, all-head-union dead KV `%` at `t = T - 1`,
         and `W`-step persistent zombie KV `%` (historical slots `t < T - W` never reaching
         `zombie_rel_threshold` relative contribution in ANY head across ANY of the `W` steps).
    """
    import torch

    alpha = attn_probs_window.detach().float()  # [H_q, W, T]
    v = values_full.detach().float()            # [H_kv, T, d_v]
    H_q, W, T = alpha.shape
    H_kv = v.shape[0]
    if H_q != H_kv:
        assert H_q % H_kv == 0, f"H_q ({H_q}) must be divisible by H_kv ({H_kv})"
        rep = H_q // H_kv
        v_exp = v.repeat_interleave(rep, dim=0)  # [H_q, T, d_v]
    else:
        v_exp = v

    v_norms = torch.linalg.vector_norm(v_exp, ord=2, dim=-1)  # [H_q, T]
    v0_norm = v_norms[:, 0]                                   # [H_q]
    if T > 4:
        v_body_mean = v_norms[:, 4:].mean(dim=-1).clamp(min=eps)
    else:
        v_body_mean = v_norms.mean(dim=-1).clamp(min=eps)
    v0_drain_ratio = float((v0_norm / v_body_mean).mean().item())

    # Step `T - 1` (the final query row `q = W - 1`, seeing all `0 .. T - 1`)
    alpha_last = alpha[:, -1, :]  # [H_q, T]
    sink0_prob = float(alpha_last[:, 0].mean().item()) * 100.0
    sink0_max_head_prob = float(alpha_last[:, 0].max().item()) * 100.0
    sink4_prob = float(alpha_last[:, : min(4, T)].sum(dim=-1).mean().item()) * 100.0

    # Entropy -> Effective number of attended tokens `N_eff`
    p_safe = alpha_last.clamp(min=1e-30)
    ent = -(alpha_last * torch.log(p_safe)).sum(dim=-1)  # [H_q]
    neff = float(torch.exp(ent).mean().item())

    # Vector-weighted contributions at step `T - 1`: `c_{h, t} = alpha_{h, -1, t} * ||v_{h, t}||_2`
    contrib_norms_last = alpha_last * v_norms  # [H_q, T]
    sum_contrib_last = contrib_norms_last.sum(dim=-1, keepdim=True).clamp(min=eps)
    sink0_contrib_pct = float((contrib_norms_last[:, 0] / sum_contrib_last[:, 0]).mean().item()) * 100.0
    dampening = sink0_prob / max(sink0_contrib_pct, 1e-4)

    # Actual head output norm `||o_{h, -1}||_2 = ||sum_t alpha_{h,-1,t} v_{h,t}||_2`
    out_vec_last = torch.einsum("ht,htd->hd", alpha_last, v_exp)  # [H_q, d_v]
    out_norm_last = torch.linalg.vector_norm(out_vec_last, ord=2, dim=-1).clamp(min=eps)  # [H_q]
    rel_contrib_last = contrib_norms_last / out_norm_last[:, None]  # [H_q, T]

    per_head_dead_pct = float((rel_contrib_last < zombie_rel_threshold).float().mean().item()) * 100.0
    all_head_union_dead_pct = float((rel_contrib_last.max(dim=0).values < zombie_rel_threshold).float().mean().item()) * 100.0

    # Persistent zombie slots across all `W` consecutive decode queries (`t in [0, T - W)`)
    hist_len = max(0, T - W)
    if hist_len > 0:
        out_vec_win = torch.einsum("hwt,htd->hwd", alpha, v_exp)  # [H_q, W, d_v]
        out_norm_win = torch.linalg.vector_norm(out_vec_win, ord=2, dim=-1).clamp(min=eps)  # [H_q, W]
        contrib_win = alpha[:, :, :hist_len] * v_norms[:, None, :hist_len]  # [H_q, W, hist_len]
        rel_win = contrib_win / out_norm_win[:, :, None]  # [H_q, W, hist_len]
        max_rel_over_heads_and_steps = rel_win.amax(dim=(0, 1))  # [hist_len]
        persistent_zombie_pct = float((max_rel_over_heads_and_steps < zombie_rel_threshold).float().mean().item()) * 100.0
        per_head_persistent_zombie_pct = float((rel_win.amax(dim=1) < zombie_rel_threshold).float().mean().item()) * 100.0
    else:
        persistent_zombie_pct = all_head_union_dead_pct
        per_head_persistent_zombie_pct = per_head_dead_pct

    # Heavy-hitter concentration: fraction of tokens needed to cover 90% of attention mass
    sorted_alpha, _ = torch.sort(alpha_last, dim=-1, descending=True)
    csum = torch.cumsum(sorted_alpha, dim=-1)
    k90_per_head = (csum < 0.90).sum(dim=-1) + 1
    k90_mean = float(k90_per_head.float().mean().item())

    return {
        "n_query_heads": int(H_q),
        "window_queries_evaluated": int(W),
        "seq_len": int(T),
        "sink_pos0_prob_pct": round(sink0_prob, 3),
        "sink_pos0_max_head_prob_pct": round(sink0_max_head_prob, 3),
        "sink_first4_prob_pct": round(sink4_prob, 3),
        "sink_pos0_value_norm_ratio": round(v0_drain_ratio, 4),
        "sink_pos0_vector_contrib_pct": round(sink0_contrib_pct, 3),
        "parking_brake_dampening_factor": round(dampening, 3),
        "effective_attended_tokens_neff": round(neff, 2),
        "neff_pct_of_cache": round(100.0 * neff / max(T, 1), 3),
        "tokens_for_90pct_mass_mean": round(k90_mean, 2),
        "tokens_for_90pct_mass_pct_of_cache": round(100.0 * k90_mean / max(T, 1), 3),
        "instantaneous_per_head_dead_kv_pct": round(per_head_dead_pct, 3),
        "instantaneous_all_head_union_dead_kv_pct": round(all_head_union_dead_pct, 3),
        "persistent_window_per_head_zombie_kv_pct": round(per_head_persistent_zombie_pct, 3),
        "persistent_window_all_head_zombie_kv_pct": round(persistent_zombie_pct, 3),
    }


# ---------------------------------------------------------------------------
# 5. Long-Context Probe Builders for Causal KV-Cache Surgery
# ---------------------------------------------------------------------------

def build_long_context_kv_surgery_probes(
    encode_fn: Callable[[str], List[int]],
    n_probes: int = 32,
    target_tokens: int = 768,
    seed: int = 20261216,
) -> List[Dict[str, Any]]:
    """
    Constructs `n_probes` long-context (`~target_tokens` tokens) probes mixing early-context
    multi-key facts/definitions (`t in [16 .. 140]`), middle domain telemetry distractors, and
    a final query that depends on BOTH early-context facts and local syntax.
    """
    base_bank = build_standardized_320_probe_bank(seed=seed)
    telemetry_blocks = [
        " [System Telemetry Frame #{k}: cpu_temp=54.{r}C, mem_bw=241.{r}GB/s, pcie_lane_err=0, status=nominal]",
        " [Archive Log #{k}: checksum_crc32=0x9A4F{r:02d}, shard_replica=green, sync_drift_us=1.{r}]",
        " [Sensor Sweep #{k}: pressure=1013.{r}hPa, humidity=47%, wind_vec=(3.{r}, -1.2)m/s, flag=ok]",
    ]
    sample_len = max(12, len(encode_fn(telemetry_blocks[0].format(k=1, r=1))))

    selected: List[Dict[str, Any]] = []
    # Draw balanced across all 4 strata, prioritizing factual_kv + code_alg + math + multilingual
    strata_indices: List[int] = []
    per_stratum = max(1, n_probes // 4)
    for st_base in (160, 0, 80, 240):  # factual_kv first!
        for j in range(per_stratum):
            strata_indices.append(st_base + j)
    while len(strata_indices) < n_probes:
        strata_indices.append(160 + len(strata_indices))

    for idx_i, b_idx in enumerate(strata_indices[:n_probes]):
        item = base_bank[b_idx % len(base_bank)]
        raw_p = item["prompt"]
        lines = raw_p.split("\n")
        if len(lines) >= 2:
            early_header = "\n".join(lines[:-1])
            final_query = lines[-1]
        else:
            split_pt = max(16, len(raw_p) // 2)
            early_header = raw_p[:split_pt]
            final_query = raw_p[split_pt:]

        cur_len = len(encode_fn(early_header + "\n" + final_query))
        need_toks = max(64, target_tokens - cur_len)
        n_fill = max(2, int(round(float(need_toks) / float(sample_len))))
        mid_chunks = [
            telemetry_blocks[(idx_i + k) % len(telemetry_blocks)].format(k=k + 1, r=(idx_i * 7 + k) % 9 + 1)
            for k in range(n_fill)
        ]
        full_prompt = early_header + "\n" + "".join(mid_chunks) + "\n" + final_query
        selected.append({
            "id": f"kv_surg_{idx_i:03d}_{item['id']}",
            "domain": item["domain"],
            "prompt": full_prompt,
            "good": item["good"],
            "trap": item["trap"],
        })
    return selected


# ---------------------------------------------------------------------------
# 6. Attention Layer Eviction Pre-Hook Helper (Universal Across HF Families)
# ---------------------------------------------------------------------------

def _resolve_model_decoder_layers(model: Any) -> List[Any]:
    for path in (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("backbone", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for p in path:
            cur = getattr(cur, p, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    raise RuntimeError(f"Could not locate decoder layer list on {type(model).__name__}")


def _resolve_self_attn_submodule(decoder_layer: Any) -> Optional[Any]:
    for attr in ("self_attn", "attn", "attention"):
        sub = getattr(decoder_layer, attr, None)
        if sub is not None:
            return sub
    return None


class LayerwiseKVEvictionContext:
    """
    Applies exact additive pre-softmax eviction masks (`0.0` for kept KV slots,
    `mask_neg` for evicted KV slots) directly on targeted `layer.self_attn` modules
    during a cached decode step (`q_len = 1`).
    Supports both uniform `[1, 1, 1, T_total]` masks and per-head `[1, H_q, 1, T_total]`
    Heavy-Hitter (`H2O`) masks!
    """

    def __init__(self, model: Any, layer_masks: Dict[int, Any]) -> None:
        self.model = model
        self.layer_masks = layer_masks
        self.handles: List[Any] = []

    def __enter__(self) -> "LayerwiseKVEvictionContext":
        dec_layers = _resolve_model_decoder_layers(self.model)
        for li, mask_t in self.layer_masks.items():
            if li < 0 or li >= len(dec_layers):
                continue
            attn_mod = _resolve_self_attn_submodule(dec_layers[li])
            if attn_mod is None:
                continue

            def _make_hook(m_tensor: Any):
                def _pre_hook(_mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
                    hs = kwargs.get("hidden_states", args[0] if args else None)
                    dt = hs.dtype if hs is not None else m_tensor.dtype
                    dev = hs.device if hs is not None else m_tensor.device
                    m_cast = m_tensor.to(device=dev, dtype=dt)
                    existing = kwargs.get("attention_mask", None)
                    if existing is not None:
                        ex = existing.to(device=dev, dtype=dt)
                        if ex.shape[-1] == m_cast.shape[-1]:
                            comb = ex + m_cast
                        elif ex.shape[-1] > m_cast.shape[-1]:
                            comb = ex.clone()
                            comb[..., : m_cast.shape[-1]] = comb[..., : m_cast.shape[-1]] + m_cast
                        else:
                            comb = ex + m_cast[..., : ex.shape[-1]]
                        kwargs = dict(kwargs)
                        kwargs["attention_mask"] = comb
                    else:
                        kwargs = dict(kwargs)
                        kwargs["attention_mask"] = m_cast
                    return args, kwargs
                return _pre_hook

            self.handles.append(attn_mod.register_forward_pre_hook(_make_hook(mask_t), with_kwargs=True))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles.clear()


def build_additive_eviction_mask(
    total_kv_len_with_query: int,
    evicted_indices: Sequence[int],
    dtype: Any,
    device: Any,
) -> Any:
    """Builds `[1, 1, 1, T_total]` additive mask (`0.0` kept, `-32000 / finfo.min/2` evicted)."""
    import torch

    neg_val = max(float(torch.finfo(dtype).min) * 0.5, -32000.0) if dtype in (torch.float16, torch.bfloat16) else -1e9
    m = torch.zeros((1, 1, 1, int(total_kv_len_with_query)), dtype=dtype, device=device)
    if len(evicted_indices) > 0:
        idx_t = torch.as_tensor(list(evicted_indices), dtype=torch.long, device=device)
        idx_t = idx_t[(idx_t >= 0) & (idx_t < total_kv_len_with_query - 1)]
        if idx_t.numel() > 0:
            m[0, 0, 0, idx_t] = neg_val
    return m


# ---------------------------------------------------------------------------
# 7. Full Live HuggingFace Model KV-Cache MRI Scan (`Level KV-0 .. KV-3`)
# ---------------------------------------------------------------------------

def _make_initial_hybrid_cache_if_needed(model: Any, batch_size: int, dtype: Any, device: Any) -> Any:
    """
    Hybrid Mamba+Attention models (e.g., `GraniteMoeHybridForCausalLM`, `BambaForCausalLM`)
    require an explicitly initialized `HybridMambaAttentionDynamicCache` when `past_key_values`
    is `None`; otherwise `model(..., use_cache=True)` logs a warning and returns `past_key_values=None`.
    """
    import inspect

    mod = sys.modules.get(type(model).__module__)
    hyb_cls = getattr(mod, "HybridMambaAttentionDynamicCache", None) if mod is not None else None
    if hyb_cls is None:
        return None
    sig = inspect.signature(hyb_cls)
    kw: Dict[str, Any] = {}
    for pname in sig.parameters:
        if pname == "config":
            kw["config"] = model.config
        elif pname in ("batch_size", "max_batch_size"):
            kw[pname] = int(batch_size)
        elif pname == "dtype":
            kw["dtype"] = dtype
        elif pname == "device":
            kw["device"] = device
    return hyb_cls(**kw)


def scan_hf_kv_cache_mri(
    model_id: str,
    revision: Optional[str] = None,
    dtype_str: str = "float16",
    n_surgery_probes: int = 32,
    surgery_seq_len: int = 768,
    max_scale_tokens: int = 2048,
    passkey_lag: int = 640,
    passkey_trials: int = 24,
    seed: int = 20261216,
    loaded_model: Optional[Any] = None,
    loaded_tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Executes the complete 4-Level OMRI KV-Cache Tomography & Causal Surgery protocol
    on a live HuggingFace causal LM (or pre-loaded `(model, tokenizer)` pair in unit tests).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    set_deterministic_environment(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dt = dt_map.get(dtype_str, torch.float16)
    if dev.type == "cpu" and dt == torch.float16:
        dt = torch.float32

    if loaded_model is not None and loaded_tokenizer is not None:
        tok = loaded_tokenizer
        model = loaded_model
        dt = next(model.parameters()).dtype
        dev = next(model.parameters()).device
    else:
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        # Load with `attn_implementation="eager"` and `device_map={"": dev}` on CUDA so 7B FP16 checkpoints
        # (~13.9 GiB) stream directly into 15 GiB GPU VRAM without spiking 12.7 GiB host CPU RAM.
        dev_map_arg = {"": dev} if dev.type == "cuda" else None
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=revision,
                torch_dtype=dt,
                attn_implementation="eager",
                low_cpu_mem_usage=True,
                device_map=dev_map_arg,
            )
            if dev_map_arg is None:
                model = model.to(dev)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=revision,
                torch_dtype=dt,
                low_cpu_mem_usage=True,
                device_map=dev_map_arg,
            )
            if dev_map_arg is None:
                model = model.to(dev)
    model.eval()
    mod_ref = sys.modules.get(type(model).__module__)
    has_hybrid_mamba_cache = getattr(mod_ref, "HybridMambaAttentionDynamicCache", None) is not None
    if has_hybrid_mamba_cache and max_scale_tokens > 1024:
        # Pure-PyTorch fallback `Mamba2.torch_forward` allocates a 6D `(b, c, l, h, p, n)` FP32 tensor
        # (~2.0 GiB/1024 tokens); `max_scale_tokens = 1024` keeps peak VRAM comfortably within 15 GiB T4.
        max_scale_tokens = 1024
    if hasattr(model.config, "mamba_chunk_size") and int(getattr(model.config, "mamba_chunk_size", 0) or 0) > 64:
        model.config.mamba_chunk_size = 64
    try:
        for _blk in _resolve_model_decoder_layers(model):
            _mamba = getattr(_blk, "mamba", None)
            if _mamba is not None and hasattr(_mamba, "chunk_size") and int(_mamba.chunk_size) > 64:
                _mamba.chunk_size = 64
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _fwd(
        input_ids: Any,
        past_key_values: Any = None,
        use_cache: bool = True,
        output_attentions: bool = False,
        position_ids: Any = None,
    ) -> Any:
        if use_cache and past_key_values is None:
            past_key_values = _make_initial_hybrid_cache_if_needed(model, int(input_ids.shape[0]), dt, dev)
        kw: Dict[str, Any] = {
            "input_ids": input_ids,
            "use_cache": use_cache,
            "output_attentions": output_attentions,
        }
        if past_key_values is not None:
            kw["past_key_values"] = past_key_values
        if position_ids is not None:
            kw["position_ids"] = position_ids
        try:
            return model(**kw, logits_to_keep=1)
        except TypeError:
            return model(**kw)

    def _run_window_with_attentions(
        prefix_pkv: Any,
        tail_ids: Any,
        is_hybrid_recurrent: bool,
        total_layers: int,
    ) -> Tuple[Any, List[Optional[Any]]]:
        """
        Runs `tail_ids` (`[1, W]`) on top of `prefix_pkv` (`T - W` tokens) and returns
        `(updated_pkv, attentions_by_attn_slot)` where each attention tensor has shape `[1, H_q, W, T]`.
        For hybrid Mamba+Attention caches (which require `seq_len == 1` when `cache_position[0] > 0`),
        steps 1 token at a time and zero-pads causal upper-triangular columns to width `T`.
        """
        W_len = int(tail_ids.shape[1])
        if not is_hybrid_recurrent or W_len <= 1:
            out_w = _fwd(tail_ids, past_key_values=prefix_pkv, use_cache=True, output_attentions=True)
            insp_w = inspect_past_key_values(out_w.past_key_values)
            raw_a = out_w.attentions or ()
            non_none = [a for a in raw_a if a is not None]
            aligned: List[Optional[Any]] = []
            for idx_e, ent in enumerate(insp_w.attention_layers):
                if len(raw_a) == total_layers and ent.model_layer_idx < len(raw_a) and raw_a[ent.model_layer_idx] is not None:
                    aligned.append(raw_a[ent.model_layer_idx])
                elif idx_e < len(non_none):
                    aligned.append(non_none[idx_e])
                else:
                    aligned.append(None)
            return out_w.past_key_values, aligned

        pkv_cur = prefix_pkv
        step_rows_per_slot: List[List[Any]] = []
        for w_i in range(W_len):
            out_1 = _fwd(tail_ids[:, w_i : w_i + 1], past_key_values=pkv_cur, use_cache=True, output_attentions=True)
            pkv_cur = out_1.past_key_values
            insp_1 = inspect_past_key_values(pkv_cur)
            if not step_rows_per_slot:
                step_rows_per_slot = [[] for _ in range(len(insp_1.attention_layers))]
            raw_a = out_1.attentions or ()
            non_none = [a for a in raw_a if a is not None]
            for idx_e, ent in enumerate(insp_1.attention_layers):
                a_1 = None
                if len(raw_a) == total_layers and ent.model_layer_idx < len(raw_a) and raw_a[ent.model_layer_idx] is not None:
                    a_1 = raw_a[ent.model_layer_idx]
                elif idx_e < len(non_none):
                    a_1 = non_none[idx_e]
                if a_1 is not None:
                    step_rows_per_slot[idx_e].append(a_1.detach())

        insp_fin = inspect_past_key_values(pkv_cur)
        T_fin = insp_fin.seq_len_cached
        merged: List[Optional[Any]] = []
        for rows in step_rows_per_slot:
            if not rows:
                merged.append(None)
                continue
            H_q = int(rows[0].shape[1])
            buf = torch.zeros((1, H_q, len(rows), T_fin), dtype=rows[0].dtype, device=rows[0].device)
            for r_i, r_t in enumerate(rows):
                w_cur = min(T_fin, int(r_t.shape[-1]))
                buf[:, :, r_i : r_i + 1, :w_cur] = r_t[:, :, :1, :w_cur]
            merged.append(buf)
        return pkv_cur, merged

    cfg = model.config
    total_params = int(sum(p.numel() for p in model.parameters()))
    weight_bytes_dt = int(sum(p.numel() * p.element_size() for p in model.parameters()))
    n_total_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0)))

    def _encode_str(s: str) -> List[int]:
        return list(tok.encode(s, add_special_tokens=False))

    # Build a rich multi-domain carrier stream up to `max_scale_tokens`
    probe_bank = build_standardized_320_probe_bank(seed=seed)
    carrier_text = "\n\n".join(p["prompt"] + p["good"] for p in probe_bank)
    carrier_ids_list = list(tok.encode(carrier_text, add_special_tokens=True))
    while len(carrier_ids_list) < max_scale_tokens + 64:
        carrier_ids_list.extend(_encode_str("\n" + carrier_text))

    # -----------------------------------------------------------------------
    # Level KV-0: Cache Integrity, Snapshot Repeatability & Byte Trajectory
    # -----------------------------------------------------------------------
    chk_len = min(128, max_scale_tokens)
    chk_ids = torch.tensor([carrier_ids_list[:chk_len]], dtype=torch.long, device=dev)
    with torch.no_grad():
        z_unrolled = _fwd(chk_ids, use_cache=False).logits[0, -1].float()
        pref_out = _fwd(chk_ids[:, :-1], use_cache=True)
        pkv_chk = pref_out.past_key_values
        snap_chk = LiveCacheSnapshot(pkv_chk)

        pkv_r1 = snap_chk.restore(pkv_chk)
        z_step1 = model(input_ids=chk_ids[:, -1:], past_key_values=pkv_r1, use_cache=True).logits[0, -1].float()

        pkv_r2 = snap_chk.restore(pkv_chk)
        z_step2 = model(input_ids=chk_ids[:, -1:], past_key_values=pkv_r2, use_cache=True).logits[0, -1].float()

        attn_layer_indices = [ent.model_layer_idx for ent in snap_chk.insp.attention_layers]
        zero_masks = {
            li: build_additive_eviction_mask(chk_len, [], dt, dev)
            for li in attn_layer_indices
        }
        pkv_r3 = snap_chk.restore(pkv_chk)
        with LayerwiseKVEvictionContext(model, zero_masks):
            z_zero_mask = model(input_ids=chk_ids[:, -1:], past_key_values=pkv_r3, use_cache=True).logits[0, -1].float()

        # Verify hook causal responsiveness: evicting `80%` of history MUST move logits > 0!
        ev_test_idx = list(range(0, max(1, chk_len - 8)))
        active_masks = {
            li: build_additive_eviction_mask(chk_len, ev_test_idx, dt, dev)
            for li in attn_layer_indices
        }
        pkv_r4 = snap_chk.restore(pkv_chk)
        with LayerwiseKVEvictionContext(model, active_masks):
            z_ev_test = model(input_ids=chk_ids[:, -1:], past_key_values=pkv_r4, use_cache=True).logits[0, -1].float()

        # Physical slice equivalence check on pure `DynamicCache` / tuple caches (where Mamba layers don't share seq_len)
        phys_slice_max_diff: Optional[float] = None
        phys_sliced_bytes: Optional[int] = None
        if len(snap_chk.insp.recurrent_tensors) == 0 and len(attn_layer_indices) > 0:
            try:
                keep_idx_t = torch.tensor(
                    [i for i in range(chk_len - 1) if i not in set(ev_test_idx)],
                    dtype=torch.long,
                    device=dev,
                )
                pkv_phys = snap_chk.restore(
                    pkv_chk,
                    kv_mutator=lambda _li, k_t, v_t: (
                        k_t.index_select(-2, keep_idx_t),
                        v_t.index_select(-2, keep_idx_t),
                    ),
                )
                phys_sliced_bytes = inspect_past_key_values(pkv_phys).kv_total_bytes
                pos_explicit = torch.tensor([[chk_len - 1]], dtype=torch.long, device=dev)
                z_phys = model(
                    input_ids=chk_ids[:, -1:],
                    past_key_values=pkv_phys,
                    position_ids=pos_explicit,
                    use_cache=True,
                ).logits[0, -1].float()
                phys_slice_max_diff = round(float((z_phys - z_ev_test).abs().max().item()), 6)
            except Exception:
                phys_slice_max_diff = None

    cache_vs_unrolled_diff = float((z_unrolled - z_step1).abs().max().item())
    snapshot_repeat_diff = float((z_step1 - z_step2).abs().max().item())
    zero_mask_diff = float((z_step1 - z_zero_mask).abs().max().item())
    hook_effect_diff = float((z_step1 - z_ev_test).abs().max().item())
    del pkv_chk, snap_chk

    scale_points = sorted({t for t in (128, 512, 1024, max_scale_tokens) if t <= max_scale_tokens})
    byte_trajectory: List[Dict[str, Any]] = []
    last_full_pkv = None
    for T_pt in scale_points:
        ids_pt = torch.tensor([carrier_ids_list[:T_pt]], dtype=torch.long, device=dev)
        with torch.no_grad():
            out_pt = _fwd(ids_pt, use_cache=True)
        insp_pt = inspect_past_key_values(out_pt.past_key_values)
        byte_trajectory.append({
            "seq_len": int(T_pt),
            "kv_attention_bytes": insp_pt.kv_total_bytes,
            "kv_attention_mib": round(insp_pt.kv_total_bytes / (1024.0 ** 2), 4),
            "recurrent_ssm_bytes": insp_pt.recurrent_total_bytes,
            "recurrent_ssm_mib": round(insp_pt.recurrent_total_bytes / (1024.0 ** 2), 4),
            "total_cache_mib": round(insp_pt.total_state_bytes / (1024.0 ** 2), 4),
            "rwkv7_7b2_reference_state_mib": 16.50,
            "ratio_vs_rwkv7_16p5mib": round((insp_pt.total_state_bytes / (1024.0 ** 2)) / 16.50, 4),
        })
        if T_pt == scale_points[-1]:
            last_full_pkv = out_pt.past_key_values
        else:
            del out_pt
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Compute exact marginal `kv_bytes_per_token`
    if len(byte_trajectory) >= 2:
        d_b = byte_trajectory[-1]["kv_attention_bytes"] - byte_trajectory[0]["kv_attention_bytes"]
        d_t = max(1, byte_trajectory[-1]["seq_len"] - byte_trajectory[0]["seq_len"])
        kv_bytes_per_tok = float(d_b) / float(d_t)
    elif byte_trajectory:
        kv_bytes_per_tok = float(byte_trajectory[0]["kv_attention_bytes"]) / max(1.0, float(byte_trajectory[0]["seq_len"]))
    else:
        kv_bytes_per_tok = 0.0

    # Extrapolate to long-context horizons (`4K, 32K, 64K, 128K`)
    rec_const_bytes = byte_trajectory[-1]["recurrent_ssm_bytes"] if byte_trajectory else 0
    projected_horizons = {}
    for h_tok in (4096, 32768, 65536, 131072):
        tot_b = kv_bytes_per_tok * h_tok + rec_const_bytes
        projected_horizons[str(h_tok)] = {
            "batch1_total_cache_mib": round(tot_b / (1024.0 ** 2), 2),
            "batch16_server_cache_gib": round((16.0 * tot_b) / (1024.0 ** 3), 3),
            "ratio_vs_rwkv7_16p5mib": round((tot_b / (1024.0 ** 2)) / 16.50, 2),
        }

    crossover_b1_tokens = int(round(weight_bytes_dt / kv_bytes_per_tok)) if kv_bytes_per_tok > 0 else None
    crossover_b16_tokens = int(round(weight_bytes_dt / (16.0 * kv_bytes_per_tok))) if kv_bytes_per_tok > 0 else None

    # -----------------------------------------------------------------------
    # Level KV-1: Spectral Geometry & K-vs-V Anisotropy at `T = max_scale_tokens`
    # -----------------------------------------------------------------------
    insp_max = inspect_past_key_values(last_full_pkv)
    per_layer_geometry: List[Dict[str, Any]] = []
    for ent in insp_max.attention_layers:
        g_l = analyze_kv_layer_geometry(ent.keys, ent.values)
        g_l["layer_idx"] = ent.model_layer_idx
        per_layer_geometry.append(g_l)

    del last_full_pkv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if per_layer_geometry:
        mean_k_raw_sr = float(np.mean([g["key_geometry"]["raw_stable_rank"] for g in per_layer_geometry]))
        mean_k_cen_sr = float(np.mean([g["key_geometry"]["centered_stable_rank"] for g in per_layer_geometry]))
        mean_k_std_sr = float(np.mean([g["key_geometry"]["standardized_stable_rank"] for g in per_layer_geometry]))
        mean_v_raw_sr = float(np.mean([g["value_geometry"]["raw_stable_rank"] for g in per_layer_geometry]))
        mean_v_cen_sr = float(np.mean([g["value_geometry"]["centered_stable_rank"] for g in per_layer_geometry]))
        mean_v_std_sr = float(np.mean([g["value_geometry"]["standardized_stable_rank"] for g in per_layer_geometry]))
        mean_k_cen_er = float(np.mean([g["key_geometry"]["centered_entropic_rank"] for g in per_layer_geometry]))
        mean_k_std_er = float(np.mean([g["key_geometry"]["standardized_entropic_rank"] for g in per_layer_geometry]))
        mean_v_cen_er = float(np.mean([g["value_geometry"]["centered_entropic_rank"] for g in per_layer_geometry]))
        mean_v_std_er = float(np.mean([g["value_geometry"]["standardized_entropic_rank"] for g in per_layer_geometry]))
        mean_k_dc_pct = float(np.mean([g["key_geometry"]["dc_mean_carrier_energy_pct"] for g in per_layer_geometry]))
        mean_v_dc_pct = float(np.mean([g["value_geometry"]["dc_mean_carrier_energy_pct"] for g in per_layer_geometry]))
        mean_k_ch_out = float(np.mean([g["key_geometry"]["channel_outlier_max_over_median_rms"] for g in per_layer_geometry]))
        mean_v_ch_out = float(np.mean([g["value_geometry"]["channel_outlier_max_over_median_rms"] for g in per_layer_geometry]))
        mean_k_tok_out = float(np.mean([g["key_geometry"]["token_outlier_max_over_median_rms"] for g in per_layer_geometry]))
        mean_v_tok_out = float(np.mean([g["value_geometry"]["token_outlier_max_over_median_rms"] for g in per_layer_geometry]))
        total_kv_entropic_rank = float(
            sum(
                g["key_geometry"]["centered_entropic_rank_sum_heads"]
                + g["value_geometry"]["centered_entropic_rank_sum_heads"]
                for g in per_layer_geometry
            )
        )
        total_kv_std_entropic_rank = float(
            sum(
                g["key_geometry"]["standardized_entropic_rank_sum_heads"]
                + g["value_geometry"]["standardized_entropic_rank_sum_heads"]
                for g in per_layer_geometry
            )
        )
        kv_mib_at_max = max(insp_max.kv_total_bytes / (1024.0 ** 2), 1e-6)
        entropic_rank_per_mib = total_kv_entropic_rank / kv_mib_at_max
        std_entropic_rank_per_mib = total_kv_std_entropic_rank / kv_mib_at_max
    else:
        mean_k_raw_sr = mean_k_cen_sr = mean_k_std_sr = 0.0
        mean_v_raw_sr = mean_v_cen_sr = mean_v_std_sr = 0.0
        mean_k_cen_er = mean_k_std_er = mean_v_cen_er = mean_v_std_er = 0.0
        mean_k_dc_pct = mean_v_dc_pct = 0.0
        mean_k_ch_out = mean_v_ch_out = mean_k_tok_out = mean_v_tok_out = 0.0
        total_kv_entropic_rank = total_kv_std_entropic_rank = 0.0
        entropic_rank_per_mib = std_entropic_rank_per_mib = 0.0

    # -----------------------------------------------------------------------
    # Level KV-2: Attention Sinks, "Parking Brake" & 32-Step Zombie KV Map
    #   (`prefill T - 32` + `q_len = 32` with `output_attentions=True` -> 64x less VRAM!)
    # -----------------------------------------------------------------------
    is_hybrid_recurrent = len(insp_max.recurrent_tensors) > 0
    T_sink = scale_points[-1]
    W_win = min(32, max(4, T_sink // 8))
    ids_sink = torch.tensor([carrier_ids_list[:T_sink]], dtype=torch.long, device=dev)
    with torch.no_grad():
        pref_sink = _fwd(ids_sink[:, :-W_win], use_cache=True)
        pkv_win, aligned_attns = _run_window_with_attentions(
            pref_sink.past_key_values,
            ids_sink[:, -W_win:],
            is_hybrid_recurrent=is_hybrid_recurrent,
            total_layers=n_total_layers,
        )
    insp_win = inspect_past_key_values(pkv_win)
    per_layer_sinks: List[Dict[str, Any]] = []
    for idx_e, ent in enumerate(insp_win.attention_layers):
        a_tensor = aligned_attns[idx_e] if idx_e < len(aligned_attns) else None
        if a_tensor is not None:
            s_l = analyze_layer_sinks_and_zombies(a_tensor[0], ent.values[0])
            s_l["layer_idx"] = ent.model_layer_idx
            per_layer_sinks.append(s_l)

    del pref_sink, pkv_win, aligned_attns
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if per_layer_sinks:
        sink_summary = {
            "seq_len_evaluated": int(T_sink),
            "consecutive_decode_steps_W": int(W_win),
            "mean_sink_pos0_prob_pct": round(float(np.mean([s["sink_pos0_prob_pct"] for s in per_layer_sinks])), 3),
            "max_layer_sink_pos0_prob_pct": round(float(np.max([s["sink_pos0_prob_pct"] for s in per_layer_sinks])), 3),
            "mean_sink_first4_prob_pct": round(float(np.mean([s["sink_first4_prob_pct"] for s in per_layer_sinks])), 3),
            "mean_sink_pos0_value_norm_ratio": round(float(np.mean([s["sink_pos0_value_norm_ratio"] for s in per_layer_sinks])), 4),
            "mean_sink_pos0_vector_contrib_pct": round(float(np.mean([s["sink_pos0_vector_contrib_pct"] for s in per_layer_sinks])), 3),
            "mean_parking_brake_dampening_factor": round(float(np.mean([s["parking_brake_dampening_factor"] for s in per_layer_sinks])), 3),
            "mean_effective_attended_tokens_neff": round(float(np.mean([s["effective_attended_tokens_neff"] for s in per_layer_sinks])), 2),
            "mean_neff_pct_of_cache": round(float(np.mean([s["neff_pct_of_cache"] for s in per_layer_sinks])), 3),
            "mean_tokens_for_90pct_mass_pct": round(float(np.mean([s["tokens_for_90pct_mass_pct_of_cache"] for s in per_layer_sinks])), 3),
            "mean_instantaneous_per_head_dead_kv_pct": round(float(np.mean([s["instantaneous_per_head_dead_kv_pct"] for s in per_layer_sinks])), 3),
            "mean_instantaneous_all_head_union_dead_kv_pct": round(float(np.mean([s["instantaneous_all_head_union_dead_kv_pct"] for s in per_layer_sinks])), 3),
            "mean_persistent_32step_per_head_zombie_kv_pct": round(float(np.mean([s["persistent_window_per_head_zombie_kv_pct"] for s in per_layer_sinks])), 3),
            "mean_persistent_32step_all_head_zombie_kv_pct": round(float(np.mean([s["persistent_window_all_head_zombie_kv_pct"] for s in per_layer_sinks])), 3),
            "per_layer": per_layer_sinks,
        }
    else:
        sink_summary = {"per_layer": []}

    # -----------------------------------------------------------------------
    # Level KV-3: Causal Counterfactual KV-Cache Surgery (`N` Long Probes)
    # -----------------------------------------------------------------------
    surg_probes = build_long_context_kv_surgery_probes(
        encode_fn=_encode_str,
        n_probes=n_surgery_probes,
        target_tokens=surgery_seq_len,
        seed=seed,
    )

    surgery_names = [
        "evict_sink_first4",
        "evict_random_mid4",
        "evict_streaming_sink4_recent128",
        "evict_h2o_heavy_hitter_132",
        "quant_K_int8_tok",
        "quant_V_int8_tok",
        "quant_K_int4_tok",
        "quant_K_int4_chan",
        "quant_V_int4_tok",
        "quant_V_int4_chan",
        "quant_K_int2_chan",
        "quant_V_int2_tok",
        "svd_K_rank16_centered",
        "svd_V_rank16_centered",
        "svd_K_rank8_centered",
        "svd_V_rank8_centered",
    ]
    kl_records: Dict[str, List[float]] = {nm: [] for nm in surgery_names}
    flip_records: Dict[str, List[float]] = {nm: [] for nm in surgery_names}
    layer_long_kv_kls: Dict[int, List[float]] = {li: [] for li in attn_layer_indices}
    probe_lengths_actual: List[int] = []

    def _kl_and_flip(p_base: Any, lp_base: Any, top1_base: int, z_mut: Any) -> Tuple[float, float]:
        zm = z_mut.float()
        lpm = zm - torch.logsumexp(zm, dim=-1)
        kl_v = float(torch.sum(p_base * (lp_base - lpm)).clamp(min=0.0).item())
        fl_v = 0.0 if int(torch.argmax(zm).item()) == top1_base else 1.0
        return kl_v, fl_v

    n_svd_probes = min(len(surg_probes), 16)

    for p_idx, pr in enumerate(surg_probes):
        p_ids_list = list(tok.encode(pr["prompt"], add_special_tokens=True))
        if len(p_ids_list) < 160:
            continue
        probe_lengths_actual.append(len(p_ids_list))
        t_ids = torch.tensor([p_ids_list], dtype=torch.long, device=dev)
        T_cur = int(t_ids.shape[1])
        T_prev = T_cur - 1

        with torch.no_grad():
            # Prefill `0 .. T_cur - 17`, then run `16` pre-final tokens with `output_attentions=True`
            # so `H2O` accumulates real historical heavy-hitter attention scores strictly BEFORE `T_cur - 1` (zero leakage!).
            h2o_cal_w = min(16, max(4, T_prev // 16))
            pref_a = _fwd(t_ids[:, : T_prev - h2o_cal_w], use_cache=True)
            pkv_live, aligned_ab = _run_window_with_attentions(
                pref_a.past_key_values,
                t_ids[:, T_prev - h2o_cal_w : T_prev],
                is_hybrid_recurrent=is_hybrid_recurrent,
                total_layers=n_total_layers,
            )
            snap = LiveCacheSnapshot(pkv_live)

            # Extract causal heavy-hitter scores on `0 .. T_prev - 1` per attention layer
            h2o_evict_by_layer: Dict[int, List[int]] = {}
            keep_budget = min(132, T_prev)
            sink_keep = 4
            recent_h2o = 64
            hh_budget = max(0, keep_budget - sink_keep - recent_h2o)

            for idx_e, ent in enumerate(snap.insp.attention_layers):
                li = ent.model_layer_idx
                a_cal = aligned_ab[idx_e] if idx_e < len(aligned_ab) else None
                mid_end = max(sink_keep, T_prev - recent_h2o)
                if T_prev <= keep_budget or mid_end <= sink_keep:
                    h2o_evict_by_layer[li] = []
                elif a_cal is not None and hh_budget > 0:
                    # Mean attention received by middle slots `[sink_keep : mid_end]` across query heads & calibration window
                    scores_mid = a_cal[0, :, :, sink_keep:mid_end].float().mean(dim=(0, 1))  # [mid_len]
                    k_take = min(hh_budget, int(scores_mid.numel()))
                    top_rel = set(int(i) + sink_keep for i in torch.topk(scores_mid, k=k_take).indices.tolist())
                    h2o_evict_by_layer[li] = [t_i for t_i in range(sink_keep, mid_end) if t_i not in top_rel]
                else:
                    h2o_evict_by_layer[li] = list(range(sink_keep, max(sink_keep, T_prev - (keep_budget - sink_keep))))

            del pref_a, aligned_ab

            # Baseline full-cache step at `T_cur - 1`
            last_tok = t_ids[:, -1:]
            pkv_0 = snap.restore(pkv_live)
            z_base = model(input_ids=last_tok, past_key_values=pkv_0, use_cache=True).logits[0, -1].float()
            lp_base = z_base - torch.logsumexp(z_base, dim=-1)
            p_base = torch.exp(lp_base)
            top1_base = int(torch.argmax(z_base).item())

            # A1. Sink-4 Eviction (`pos 0..3`)
            m_sink4 = {li: build_additive_eviction_mask(T_cur, [0, 1, 2, 3], dt, dev) for li in attn_layer_indices}
            pkv_m = snap.restore(pkv_live)
            with LayerwiseKVEvictionContext(model, m_sink4):
                zm = model(input_ids=last_tok, past_key_values=pkv_m, use_cache=True).logits[0, -1]
            kl_v, fl_v = _kl_and_flip(p_base, lp_base, top1_base, zm)
            kl_records["evict_sink_first4"].append(kl_v)
            flip_records["evict_sink_first4"].append(fl_v)

            # A2. Random-4 Middle Eviction (`4` random middle slots)
            rng_p = np.random.default_rng(seed + 7919 * p_idx)
            mid_pool = np.arange(8, max(16, T_prev - 64))
            rnd4 = rng_p.choice(mid_pool, size=min(4, mid_pool.size), replace=False).tolist()
            m_rnd4 = {li: build_additive_eviction_mask(T_cur, rnd4, dt, dev) for li in attn_layer_indices}
            pkv_m = snap.restore(pkv_live)
            with LayerwiseKVEvictionContext(model, m_rnd4):
                zm = model(input_ids=last_tok, past_key_values=pkv_m, use_cache=True).logits[0, -1]
            kl_v, fl_v = _kl_and_flip(p_base, lp_base, top1_base, zm)
            kl_records["evict_random_mid4"].append(kl_v)
            flip_records["evict_random_mid4"].append(fl_v)

            # B1. StreamingLLM (`keep Sink-4 + Recent-128 = 132 tokens`, evict middle)
            ev_stream = list(range(4, max(4, T_prev - 128)))
            m_stream = {li: build_additive_eviction_mask(T_cur, ev_stream, dt, dev) for li in attn_layer_indices}
            pkv_m = snap.restore(pkv_live)
            with LayerwiseKVEvictionContext(model, m_stream):
                zm = model(input_ids=last_tok, past_key_values=pkv_m, use_cache=True).logits[0, -1]
            kl_v, fl_v = _kl_and_flip(p_base, lp_base, top1_base, zm)
            kl_records["evict_streaming_sink4_recent128"].append(kl_v)
            flip_records["evict_streaming_sink4_recent128"].append(fl_v)

            # B2. Heavy-Hitter `H2O-132` (`keep Sink-4 + Recent-64 + Top-64 causal Heavy-Hitters = exact same 132 tokens!`)
            m_h2o = {li: build_additive_eviction_mask(T_cur, h2o_evict_by_layer[li], dt, dev) for li in attn_layer_indices}
            pkv_m = snap.restore(pkv_live)
            with LayerwiseKVEvictionContext(model, m_h2o):
                zm = model(input_ids=last_tok, past_key_values=pkv_m, use_cache=True).logits[0, -1]
            kl_v, fl_v = _kl_and_flip(p_base, lp_base, top1_base, zm)
            kl_records["evict_h2o_heavy_hitter_132"].append(kl_v)
            flip_records["evict_h2o_heavy_hitter_132"].append(fl_v)

            # C. Asymmetric `K-only` vs `V-only` Quantization Matrix
            q_specs = [
                ("quant_K_int8_tok", lambda _l, k, v: (quantize_dequantize_kv(k, 8, "per_token"), v)),
                ("quant_V_int8_tok", lambda _l, k, v: (k, quantize_dequantize_kv(v, 8, "per_token"))),
                ("quant_K_int4_tok", lambda _l, k, v: (quantize_dequantize_kv(k, 4, "per_token"), v)),
                ("quant_K_int4_chan", lambda _l, k, v: (quantize_dequantize_kv(k, 4, "per_channel"), v)),
                ("quant_V_int4_tok", lambda _l, k, v: (k, quantize_dequantize_kv(v, 4, "per_token"))),
                ("quant_V_int4_chan", lambda _l, k, v: (k, quantize_dequantize_kv(v, 4, "per_channel"))),
                ("quant_K_int2_chan", lambda _l, k, v: (quantize_dequantize_kv(k, 2, "per_channel"), v)),
                ("quant_V_int2_tok", lambda _l, k, v: (k, quantize_dequantize_kv(v, 2, "per_token"))),
            ]
            if p_idx < n_svd_probes:
                q_specs.extend([
                    ("svd_K_rank16_centered", lambda _l, k, v: (svd_truncate_kv(k, 16, center=True), v)),
                    ("svd_V_rank16_centered", lambda _l, k, v: (k, svd_truncate_kv(v, 16, center=True))),
                    ("svd_K_rank8_centered", lambda _l, k, v: (svd_truncate_kv(k, 8, center=True), v)),
                    ("svd_V_rank8_centered", lambda _l, k, v: (k, svd_truncate_kv(v, 8, center=True))),
                ])

            for q_name, mut_fn in q_specs:
                pkv_q = snap.restore(pkv_live, kv_mutator=mut_fn)
                zm = model(input_ids=last_tok, past_key_values=pkv_q, use_cache=True).logits[0, -1]
                kl_v, fl_v = _kl_and_flip(p_base, lp_base, top1_base, zm)
                kl_records[q_name].append(kl_v)
                flip_records[q_name].append(fl_v)

            # D. Single-Layer Long-Horizon KV Knockout (`evict [4 .. T_prev - 64)` at layer `li` ONLY)
            ev_local64 = list(range(4, max(4, T_prev - 64)))
            mask_1l = build_additive_eviction_mask(T_cur, ev_local64, dt, dev)
            for li in attn_layer_indices:
                pkv_l = snap.restore(pkv_live)
                with LayerwiseKVEvictionContext(model, {li: mask_1l}):
                    zm = model(input_ids=last_tok, past_key_values=pkv_l, use_cache=True).logits[0, -1]
                kl_v, _ = _kl_and_flip(p_base, lp_base, top1_base, zm)
                layer_long_kv_kls[li].append(kl_v)

            del pkv_live, snap

    # Summarize Surgery A–C with 1,000-bootstrap 95% CIs
    surgery_summary: Dict[str, Any] = {}
    for s_idx, nm in enumerate(surgery_names):
        vals = kl_records[nm]
        flips = flip_records[nm]
        surgery_summary[nm] = {
            "n_probes": len(vals),
            "kl_nats_ci95": paired_bootstrap_ci(vals, n_boot=1000, seed=seed + s_idx),
            "top1_flip_rate_pct": round(float(np.mean(flips)) * 100.0, 2) if flips else 0.0,
        }

    # Hypothesis test: `Sink-4 Eviction KL > Random-4 Middle Eviction KL`
    if kl_records["evict_sink_first4"] and len(kl_records["evict_sink_first4"]) == len(kl_records["evict_random_mid4"]):
        sink_deltas = np.asarray(kl_records["evict_sink_first4"]) - np.asarray(kl_records["evict_random_mid4"])
        sink_vs_rnd_pval = sign_flip_pvalue(sink_deltas.tolist(), seed=seed + 501)
    else:
        sink_vs_rnd_pval = 1.0

    # Summarize Surgery D (`Layer-by-Layer Long-Horizon Retrieval Pillar Map`) with BH-FDR
    layer_pvals = [sign_flip_pvalue(layer_long_kv_kls[li], seed=seed + 900 + li) for li in attn_layer_indices]
    layer_qvals, layer_sig = benjamini_hochberg_fdr(layer_pvals, q=0.01)
    per_layer_long_kv: List[Dict[str, Any]] = []
    for idx_l, li in enumerate(attn_layer_indices):
        ci_l = paired_bootstrap_ci(layer_long_kv_kls[li], n_boot=1000, seed=seed + 1200 + li)
        per_layer_long_kv.append({
            "layer_idx": int(li),
            "long_kv_eviction_kl_ci95": ci_l,
            "bh_fdr_q": layer_qvals[idx_l],
            "bh_significant_q001": layer_sig[idx_l],
        })

    # Rank attention layers by Long-KV necessity (`KL` when stripped to `Sink-4 + Local-64`)
    ranked_layers = sorted(per_layer_long_kv, key=lambda d: d["long_kv_eviction_kl_ci95"]["mean"], reverse=True)
    total_layer_kl = sum(max(0.0, d["long_kv_eviction_kl_ci95"]["mean"]) for d in ranked_layers)
    n_pillars = min(max(1, int(math.ceil(len(attn_layer_indices) * 0.15))), len(attn_layer_indices))
    if len(attn_layer_indices) >= 8:
        n_pillars = max(4, n_pillars)  # e.g., top-4/24 (`16.7%`) or top-6/36 (`16.7%`)
    top_pillar_layers = [d["layer_idx"] for d in ranked_layers[:n_pillars]]
    bottom_control_layers = [d["layer_idx"] for d in ranked_layers[-n_pillars:]]
    top_pillar_kl_share_pct = (
        100.0 * sum(max(0.0, d["long_kv_eviction_kl_ci95"]["mean"]) for d in ranked_layers[:n_pillars]) / max(total_layer_kl, 1e-12)
        if ranked_layers else 0.0
    )
    layers_kl_lt_0p02_pct = (
        100.0 * sum(1 for d in per_layer_long_kv if d["long_kv_eviction_kl_ci95"]["mean"] < 0.02) / max(len(per_layer_long_kv), 1)
        if per_layer_long_kv else 0.0
    )

    # -----------------------------------------------------------------------
    # Out-of-Sample `8-Key Long-Range Passkey` Validation (`Delta = passkey_lag`)
    #   Compares: Full KV vs Sink-4 Knockout vs StreamingLLM-132 vs H2O-132 vs
    #   K-INT4c/V-INT4t vs OMRI Top-K Pillar Hybrid vs Matched Bottom-K Negative Control!
    # -----------------------------------------------------------------------
    passkey_validation = _evaluate_kv_passkey_policies(
        model=model,
        encode_fn=_encode_str,
        attn_layer_indices=attn_layer_indices,
        n_total_layers=n_total_layers,
        top_pillar_layers=top_pillar_layers,
        bottom_control_layers=bottom_control_layers,
        dtype=dt,
        device=dev,
        lag_tokens=passkey_lag,
        n_trials=passkey_trials,
        seed=seed + 7777,
    )

    return {
        "scanner_module": "omri_kv_cache_scanner",
        "scanner_version": "0.2.0",
        "model_id": model_id,
        "revision": revision or "main",
        "model_class": type(model).__name__,
        "config_model_type": str(getattr(cfg, "model_type", "unknown")),
        "dtype": str(dt).replace("torch.", ""),
        "device": str(dev),
        "total_parameters": total_params,
        "model_weight_mib": round(weight_bytes_dt / (1024.0 ** 2), 2),
        "n_total_layers": n_total_layers,
        "n_attention_kv_layers": len(attn_layer_indices),
        "n_non_kv_recurrent_layers": max(0, n_total_layers - len(attn_layer_indices)),
        "attention_layer_indices": attn_layer_indices,
        "elapsed_sec": round(time.time() - t0, 2),
        "level_kv0_integrity_and_scaling": {
            "cache_class": insp_max.cache_class,
            "cache_vs_unrolled_max_logit_diff": round(cache_vs_unrolled_diff, 6),
            "snapshot_restore_repeatability_max_diff": round(snapshot_repeat_diff, 8),
            "zero_eviction_mask_max_logit_diff": round(zero_mask_diff, 6),
            "eviction_hook_responsiveness_max_logit_diff": round(hook_effect_diff, 4),
            "physical_slice_vs_mask_max_logit_diff": phys_slice_max_diff,
            "physical_sliced_kv_bytes_sample": phys_sliced_bytes,
            "kv_bytes_per_token": round(kv_bytes_per_tok, 2),
            "kv_kib_per_token": round(kv_bytes_per_tok / 1024.0, 4),
            "kv_exceeds_weights_batch1_tokens": crossover_b1_tokens,
            "kv_exceeds_weights_batch16_tokens": crossover_b16_tokens,
            "measured_trajectory": byte_trajectory,
            "projected_long_context_horizons": projected_horizons,
        },
        "level_kv1_spectral_geometry_and_anisotropy": {
            "evaluated_at_seq_len": int(scale_points[-1]),
            "mean_key_raw_stable_rank": round(mean_k_raw_sr, 4),
            "mean_key_centered_stable_rank": round(mean_k_cen_sr, 4),
            "mean_key_standardized_stable_rank": round(mean_k_std_sr, 4),
            "mean_value_raw_stable_rank": round(mean_v_raw_sr, 4),
            "mean_value_centered_stable_rank": round(mean_v_cen_sr, 4),
            "mean_value_standardized_stable_rank": round(mean_v_std_sr, 4),
            "mean_key_centered_entropic_rank": round(mean_k_cen_er, 4),
            "mean_key_standardized_entropic_rank": round(mean_k_std_er, 4),
            "mean_value_centered_entropic_rank": round(mean_v_cen_er, 4),
            "mean_value_standardized_entropic_rank": round(mean_v_std_er, 4),
            "mean_key_dc_carrier_energy_pct": round(mean_k_dc_pct, 3),
            "mean_value_dc_carrier_energy_pct": round(mean_v_dc_pct, 3),
            "key_over_value_dc_bias_ratio": round(mean_k_dc_pct / max(mean_v_dc_pct, 1e-4), 2),
            "mean_key_channel_outlier_ratio": round(mean_k_ch_out, 4),
            "mean_value_channel_outlier_ratio": round(mean_v_ch_out, 4),
            "mean_key_token_outlier_ratio": round(mean_k_tok_out, 4),
            "mean_value_token_outlier_ratio": round(mean_v_tok_out, 4),
            "total_centered_kv_entropic_rank_sum": round(total_kv_entropic_rank, 2),
            "total_standardized_kv_entropic_rank_sum": round(total_kv_std_entropic_rank, 2),
            "information_density_entropic_rank_per_mib_at_2k": round(entropic_rank_per_mib, 3),
            "standardized_information_density_rank_per_mib_at_2k": round(std_entropic_rank_per_mib, 3),
            "per_layer": per_layer_geometry,
        },
        "level_kv2_sinks_parking_brake_and_zombies": sink_summary,
        "level_kv3_causal_kv_surgery": {
            "n_probes_evaluated": len(probe_lengths_actual),
            "mean_probe_tokens": round(float(np.mean(probe_lengths_actual)), 1) if probe_lengths_actual else 0.0,
            "sink4_vs_random4_sign_flip_pvalue": round(sink_vs_rnd_pval, 6),
            "surgeries": surgery_summary,
            "layerwise_long_kv_retrieval_pillars": {
                "n_pillar_layers_selected": int(n_pillars),
                "top_retrieval_pillar_layers": top_pillar_layers,
                "bottom_non_pillar_control_layers": bottom_control_layers,
                "top_pillars_share_of_total_long_kv_kl_pct": round(top_pillar_kl_share_pct, 2),
                "layers_with_long_kv_kl_lt_0p02_pct": round(layers_kl_lt_0p02_pct, 2),
                "per_layer": per_layer_long_kv,
            },
            "out_of_sample_8key_passkey_validation": passkey_validation,
        },
    }


def _evaluate_kv_passkey_policies(
    model: Any,
    encode_fn: Callable[[str], List[int]],
    attn_layer_indices: List[int],
    n_total_layers: int,
    top_pillar_layers: List[int],
    bottom_control_layers: List[int],
    dtype: Any,
    device: Any,
    lag_tokens: int = 640,
    n_trials: int = 24,
    n_keys: int = 8,
    seed: int = 20269999,
) -> Dict[str, Any]:
    """
    Out-of-sample `8-Key Passkey` test comparing `7` live KV-cache policies at distance `lag_tokens`:
      1. `full_kv`:               100% KV-cache kept
      2. `no_sink4`:              Evict only `pos 0..3` (`99.5%` cache kept!)
      3. `streaming_132`:         Keep `Sink-4 + Recent-128` (`132` slots per layer)
      4. `h2o_heavy_hitter_132`:  Keep `Sink-4 + Recent-64 + Top-64 causal Heavy-Hitters` (`132` slots per layer)
      5. `k_int4_chan_v_int4_tok`: 4-bit asymmetric KIVI-style KV quantization (`~4x` memory reduction)
      6. `omri_top_pillars_full_rest_local64`:
            Keep full KV ONLY on `top_pillar_layers` (`~15%` of layers), truncate all other `~85%` of layers
            to `Sink-4 + Local-64` (`68` slots)!
      7. `negative_ctrl_bottom_layers_full_rest_local64`:
            Exact same VRAM budget as Policy #6, keeping full KV on `bottom_control_layers` instead of `top_pillar_layers`!
    """
    import torch

    if not attn_layer_indices or n_trials <= 0:
        return {"enabled": False}

    key_names = ["ALPHA", "BERYL", "COBALT", "DELTA", "ETHER", "FLUOR", "GAMMA", "HELIOS"][:n_keys]
    val_words = ["Red", "Blue", "Green", "Gold", "Black", "White", "Brown", "Silver"][:n_keys]
    anchor_pfx = encode_fn("Key ALPHA =")
    cand_tok_ids: List[int] = []
    for w in val_words:
        full_ids = encode_fn(f"Key ALPHA = {w}")
        idx_pos = min(len(anchor_pfx), len(full_ids) - 1)
        cand_tok_ids.append(int(full_ids[idx_pos]))
    if len(set(cand_tok_ids)) != n_keys:
        anchor_ns = encode_fn("Key ALPHA=")
        cand_tok_ids = [
            int(encode_fn(f"Key ALPHA={w}")[min(len(anchor_ns), len(encode_fn(f"Key ALPHA={w}")) - 1)])
            for w in val_words
        ]
        sep_eq = "="
    else:
        sep_eq = " = "

    filler_unit = (
        " Atmospheric telemetry frame: wind=14.2m/s, humidity=48%, barometer=1013hPa, "
        "solar_flux=312W/m2, status=nominal."
    )
    filler_tok_len = max(12, len(encode_fn(filler_unit)))
    n_rep = max(1, int(round(float(lag_tokens) / float(filler_tok_len))))
    distractor = filler_unit * n_rep
    query_suffix_eq = "=" if sep_eq == "=" else " ="

    policies = [
        "full_kv",
        "no_sink4",
        "streaming_132",
        "h2o_heavy_hitter_132",
        "k_int4_chan_v_int4_tok",
        "omri_top_pillars_full_rest_local64",
        "negative_ctrl_bottom_layers_full_rest_local64",
    ]
    hits: Dict[str, List[float]] = {p: [] for p in policies}
    margins: Dict[str, List[float]] = {p: [] for p in policies}
    seq_lens: List[int] = []

    top_set = set(top_pillar_layers)
    bot_set = set(bottom_control_layers)

    for tr in range(n_trials):
        rng_tr = np.random.default_rng(seed + tr * 131)
        perm = rng_tr.permutation(n_keys).tolist()
        header = "; ".join(f"Key {key_names[j]}{sep_eq}{val_words[perm[j]]}" for j in range(n_keys))
        q_idx = tr % n_keys
        gold_s = int(perm[q_idx])
        prompt = (
            f" Confidential registry: {header};{distractor}\n"
            f" Exact value recorded in the registry: Key {key_names[q_idx]}{query_suffix_eq}"
        )
        ids_list = encode_fn(prompt)
        t_ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        T_cur = int(t_ids.shape[1])
        T_prev = T_cur - 1
        seq_lens.append(T_cur)

        with torch.no_grad():
            cal_w = min(16, max(4, T_prev // 16))
            init_pkv = _make_initial_hybrid_cache_if_needed(model, 1, dtype, device)
            pa_kw: Dict[str, Any] = {"input_ids": t_ids[:, : T_prev - cal_w], "use_cache": True}
            if init_pkv is not None:
                pa_kw["past_key_values"] = init_pkv
            try:
                pa = model(**pa_kw, logits_to_keep=1)
            except TypeError:
                pa = model(**pa_kw)
            is_hyb = len(inspect_past_key_values(pa.past_key_values).recurrent_tensors) > 0
            if not is_hyb:
                pb = model(
                    input_ids=t_ids[:, T_prev - cal_w : T_prev],
                    past_key_values=pa.past_key_values,
                    use_cache=True,
                    output_attentions=True,
                )
                pkv_live = pb.past_key_values
                raw_ab = pb.attentions or ()
                del pb
            else:
                pkv_live = pa.past_key_values
                step_rows: List[List[Any]] = []
                for wi in range(cal_w):
                    s1 = model(
                        input_ids=t_ids[:, T_prev - cal_w + wi : T_prev - cal_w + wi + 1],
                        past_key_values=pkv_live,
                        use_cache=True,
                        output_attentions=True,
                    )
                    pkv_live = s1.past_key_values
                    i1 = inspect_past_key_values(pkv_live)
                    if not step_rows:
                        step_rows = [[] for _ in range(len(i1.attention_layers))]
                    ra = s1.attentions or ()
                    nna = [a for a in ra if a is not None]
                    for idx_e, ent in enumerate(i1.attention_layers):
                        a1 = ra[ent.model_layer_idx] if (len(ra) == n_total_layers and ent.model_layer_idx < len(ra) and ra[ent.model_layer_idx] is not None) else (nna[idx_e] if idx_e < len(nna) else None)
                        if a1 is not None:
                            step_rows[idx_e].append(a1.detach())
                raw_ab_list: List[Any] = []
                for rows in step_rows:
                    if not rows:
                        raw_ab_list.append(None)
                    else:
                        hq = int(rows[0].shape[1])
                        bf = torch.zeros((1, hq, len(rows), T_prev), dtype=rows[0].dtype, device=rows[0].device)
                        for ri, rt in enumerate(rows):
                            wc = min(T_prev, int(rt.shape[-1]))
                            bf[:, :, ri : ri + 1, :wc] = rt[:, :, :1, :wc]
                        raw_ab_list.append(bf)
                raw_ab = tuple(raw_ab_list)
            snap = LiveCacheSnapshot(pkv_live)

            non_none_ab = [a for a in raw_ab if a is not None]
            h2o_ev: Dict[int, List[int]] = {}
            keep_b = min(132, T_prev)
            hh_b = max(0, keep_b - 4 - 64)
            for idx_e, ent in enumerate(snap.insp.attention_layers):
                li = ent.model_layer_idx
                a_cal = None
                if len(raw_ab) == n_total_layers and li < len(raw_ab) and raw_ab[li] is not None:
                    a_cal = raw_ab[li]
                elif idx_e < len(non_none_ab):
                    a_cal = non_none_ab[idx_e]
                mid_end = max(4, T_prev - 64)
                if T_prev <= keep_b or mid_end <= 4:
                    h2o_ev[li] = []
                elif a_cal is not None and hh_b > 0:
                    sc = a_cal[0, :, :, 4:mid_end].float().mean(dim=(0, 1))
                    kt = min(hh_b, int(sc.numel()))
                    top_r = set(int(i) + 4 for i in torch.topk(sc, k=kt).indices.tolist())
                    h2o_ev[li] = [ti for ti in range(4, mid_end) if ti not in top_r]
                else:
                    h2o_ev[li] = list(range(4, max(4, T_prev - (keep_b - 4))))
            del pa, raw_ab, non_none_ab

            last_tok = t_ids[:, -1:]

            def _score_logits(z_vec: Any, pol: str) -> None:
                zv = z_vec.float().cpu().numpy()
                cs = np.array([float(zv[cid]) for cid in cand_tok_ids], dtype=np.float64)
                pred = int(np.argmax(cs))
                hits[pol].append(1.0 if pred == gold_s else 0.0)
                other = float(np.max(np.delete(cs, gold_s)))
                margins[pol].append(float(cs[gold_s] - other))

            # 1. Full KV
            z = model(input_ids=last_tok, past_key_values=snap.restore(pkv_live), use_cache=True).logits[0, -1]
            _score_logits(z, "full_kv")

            # 2. Sink-4 evicted
            m_ns = {li: build_additive_eviction_mask(T_cur, [0, 1, 2, 3], dtype, device) for li in attn_layer_indices}
            with LayerwiseKVEvictionContext(model, m_ns):
                z = model(input_ids=last_tok, past_key_values=snap.restore(pkv_live), use_cache=True).logits[0, -1]
            _score_logits(z, "no_sink4")

            # 3. StreamingLLM-132 (`Sink-4 + Recent-128`)
            ev_st = list(range(4, max(4, T_prev - 128)))
            m_st = {li: build_additive_eviction_mask(T_cur, ev_st, dtype, device) for li in attn_layer_indices}
            with LayerwiseKVEvictionContext(model, m_st):
                z = model(input_ids=last_tok, past_key_values=snap.restore(pkv_live), use_cache=True).logits[0, -1]
            _score_logits(z, "streaming_132")

            # 4. H2O-132 (`Sink-4 + Recent-64 + Top-64 causal Heavy-Hitters`)
            m_h2 = {li: build_additive_eviction_mask(T_cur, h2o_ev[li], dtype, device) for li in attn_layer_indices}
            with LayerwiseKVEvictionContext(model, m_h2):
                z = model(input_ids=last_tok, past_key_values=snap.restore(pkv_live), use_cache=True).logits[0, -1]
            _score_logits(z, "h2o_heavy_hitter_132")

            # 5. K-INT4 (per-channel) + V-INT4 (per-token)
            pkv_q4 = snap.restore(
                pkv_live,
                kv_mutator=lambda _l, k, v: (
                    quantize_dequantize_kv(k, 4, "per_channel"),
                    quantize_dequantize_kv(v, 4, "per_token"),
                ),
            )
            z = model(input_ids=last_tok, past_key_values=pkv_q4, use_cache=True).logits[0, -1]
            _score_logits(z, "k_int4_chan_v_int4_tok")

            # 6. OMRI Top-K Pillars Full + Remaining Layers `Sink-4 + Local-64`
            ev_loc64 = list(range(4, max(4, T_prev - 64)))
            mask_loc64 = build_additive_eviction_mask(T_cur, ev_loc64, dtype, device)
            m_top = {li: mask_loc64 for li in attn_layer_indices if li not in top_set}
            with LayerwiseKVEvictionContext(model, m_top):
                z = model(input_ids=last_tok, past_key_values=snap.restore(pkv_live), use_cache=True).logits[0, -1]
            _score_logits(z, "omri_top_pillars_full_rest_local64")

            # 7. Matched-Budget Negative Control (`Bottom-K` Non-Pillar Layers Full + Rest `Local-64`)
            m_bot = {li: mask_loc64 for li in attn_layer_indices if li not in bot_set}
            with LayerwiseKVEvictionContext(model, m_bot):
                z = model(input_ids=last_tok, past_key_values=snap.restore(pkv_live), use_cache=True).logits[0, -1]
            _score_logits(z, "negative_ctrl_bottom_layers_full_rest_local64")

            del pkv_live, snap

    mean_T = float(np.mean(seq_lens)) if seq_lens else float(lag_tokens)
    n_attn = max(1, len(attn_layer_indices))
    n_pil = len(top_pillar_layers)
    pillar_kv_retention_pct = round(
        100.0 * (n_pil * mean_T + (n_attn - n_pil) * min(68.0, mean_T)) / max(1.0, n_attn * mean_T), 2
    )

    out_pol: Dict[str, Any] = {}
    for p_i, pol in enumerate(policies):
        ci_p = paired_bootstrap_ci(hits[pol], n_boot=1000, seed=seed + 300 + p_i)
        out_pol[pol] = {
            "accuracy_pct": round(ci_p["mean"] * 100.0, 2),
            "ci95_low_pct": round(ci_p["ci_low"] * 100.0, 2),
            "ci95_high_pct": round(ci_p["ci_high"] * 100.0, 2),
            "mean_candidate_margin": round(float(np.mean(margins[pol])), 4) if margins[pol] else 0.0,
        }

    return {
        "enabled": True,
        "n_keys": n_keys,
        "random_chance_pct": round(100.0 / n_keys, 2),
        "n_trials": n_trials,
        "distractor_lag_tokens": lag_tokens,
        "mean_total_seq_len": round(mean_T, 1),
        "omri_pillar_hybrid_kv_budget_pct_of_full": pillar_kv_retention_pct,
        "omri_pillar_hybrid_kv_savings_pct": round(100.0 - pillar_kv_retention_pct, 2),
        "policies": out_pol,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="OMRI v0.2.0 — Level-6 Live KV-Cache MRI Tomograph")
    ap.add_argument("--model", required=True, help="HuggingFace model ID")
    ap.add_argument("--revision", default=None, help="Optional git revision / commit SHA")
    ap.add_argument("--dtype", default="float16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--n-surgery-probes", type=int, default=32)
    ap.add_argument("--surgery-seq-len", type=int, default=768)
    ap.add_argument("--max-scale-tokens", type=int, default=2048)
    ap.add_argument("--passkey-lag", type=int, default=640)
    ap.add_argument("--passkey-trials", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out-json", required=True, help="Output JSON report path")
    args = ap.parse_args()

    rep = scan_hf_kv_cache_mri(
        model_id=args.model,
        revision=args.revision,
        dtype_str=args.dtype,
        n_surgery_probes=args.n_surgery_probes,
        surgery_seq_len=args.surgery_seq_len,
        max_scale_tokens=args.max_scale_tokens,
        passkey_lag=args.passkey_lag,
        passkey_trials=args.passkey_trials,
        seed=args.seed,
    )
    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OMRI KV-Cache MRI v0.2.0] Saved report -> {out_p} ({rep['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

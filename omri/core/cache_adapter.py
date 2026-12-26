# SPDX-License-Identifier: Apache-2.0
"""
Universal HuggingFace `past_key_values` Cache Adapter for OMRI v1.2.4 (`B13–B20`).

Supports all 7 modern cache topologies across `transformers 4.45 .. 5.x+`:
  1. `cache.layers` as `list`, `tuple`, OR `torch.nn.ModuleList` (`CacheLayerMixin`),
  2. `DynamicCache` (`.key_cache` / `.value_cache`),
  3. `StaticCache` (separates `logical_seq_len` via `get_seq_length()` from pre-allocated capacity!),
  4. `SlidingWindowCache` (tracks window cap vs seen tokens),
  5. `HybridMambaAttentionDynamicCache` (`conv_states` / `ssm_states` as `list`, `dict`,
     OR `transformers >= 5.0` stacked `torch.Tensor [L_ssm, B, ...]`),
  6. Legacy `tuple` of `(K_l, V_l)` pairs,
  7. `DeepSeek MLA` compressed latent caches (`compressed_kv` + `k_pe` or `kv_cache` + `pe_cache`).

Resolves exact `cache_slot_idx -> model_layer_idx` for hybrid architectures and raises
`CacheInspectionUnsupported` instead of silently fabricating a fake `"16.50 MiB Zero-KV"` report!
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..config import CacheInspectionUnsupported


@dataclass
class LayerKVEntry:
    model_layer_idx: int
    cache_slot_idx: int
    access_mode: str  # "layers_attr" | "kv_list" | "tuple" | "mla_latent"
    keys: Any         # active logical view [B, H_kv, T_logical, d_k] (or MLA compressed_kv)
    values: Any       # active logical view [B, H_kv, T_logical, d_v] (or MLA k_pe)
    raw_keys_ref: Any = None
    raw_values_ref: Any = None
    logical_seq_len: int = 0
    allocated_seq_len: int = 0
    is_mla_latent: bool = False


@dataclass
class CacheInspection:
    cache_class: str
    attention_layers: List[LayerKVEntry]
    recurrent_tensors: List[Dict[str, Any]]
    kv_key_bytes: int               # logical active bytes
    kv_value_bytes: int             # logical active bytes
    kv_total_bytes: int             # logical active bytes
    kv_allocated_capacity_bytes: int
    recurrent_total_bytes: int
    total_state_bytes: int
    seq_len_cached: int
    mla_latent_layers: int = 0
    sliding_window_cap: Optional[int] = None
    notes: List[str] = field(default_factory=list)


def _tensor_storage_sig(t: Any) -> Tuple[int, int, Tuple[int, ...]]:
    try:
        ptr = int(t.untyped_storage().data_ptr())
    except Exception:
        ptr = int(t.data_ptr())
    return (ptr, int(t.storage_offset()), tuple(int(s) for s in t.shape))


def infer_configured_attention_layer_indices(config: Any = None, model: Any = None) -> Optional[List[int]]:
    """
    Infers exact 0-based decoder layer indices that carry KV/MLA attention (as opposed to
    pure Mamba / SSM / recurrent layers) from `config` or `model` submodules.
    """
    cfg = config if config is not None else getattr(model, "config", None)
    if cfg is not None:
        for attr in ("layer_types", "layers_block_type", " hybrid_layer_types".strip()):
            lt = getattr(cfg, attr, None)
            if isinstance(lt, (list, tuple)) and len(lt) > 0:
                attn_idx = [
                    i
                    for i, kind in enumerate(lt)
                    if any(tok in str(kind).lower() for tok in ("attention", "attn", "swa", "sliding", "global", "mla"))
                    and not any(bad in str(kind).lower() for bad in ("mamba", "ssm", "rwkv", "recurrent", "conv", "linear"))
                ]
                return attn_idx
        attn_explicit = getattr(cfg, "attn_layer_indices", None)
        if isinstance(attn_explicit, (list, tuple)):
            return [int(i) for i in attn_explicit]
        m_type = str(getattr(cfg, "model_type", "")).lower()
        if m_type in ("mamba", "mamba2", "falcon_mamba", "rwkv", "rwkv6", "rwkv7"):
            return []

    if model is not None:
        layers = None
        for root_cand in (
            model,
            getattr(model, "model", None),
            getattr(getattr(model, "model", None), "language_model", None),
            getattr(model, "language_model", None),
            getattr(model, "backbone", None),
            getattr(model, "transformer", None),
            getattr(model, "gpt_neox", None),
        ):
            if root_cand is None:
                continue
            for l_attr in ("layers", "h", "blocks"):
                cand = getattr(root_cand, l_attr, None)
                if cand is not None and hasattr(cand, "__len__") and len(cand) > 0:
                    layers = cand
                    break
            if layers is not None:
                break
        if layers is not None:
            found: List[int] = []
            for idx, blk in enumerate(layers):
                if any(hasattr(blk, a) for a in ("self_attn", "self_attention", "attn", "attention")):
                    found.append(idx)
            return found
    return None


def _is_layer_sequence(obj: Any) -> bool:
    """True for list, tuple, AND `torch.nn.ModuleList` (`B15`), excluding Tensor/dict/str/bytes."""
    import torch

    if obj is None or isinstance(obj, (torch.Tensor, dict, str, bytes)):
        return False
    return isinstance(obj, Iterable) and hasattr(obj, "__len__")


def _resolve_logical_seq_len(cache: Any, layer_obj: Any, raw_t: Any, slot_idx: int) -> int:
    """Separates logical filled tokens from `StaticCache` pre-allocated capacity (`B17`)."""
    alloc_len = int(raw_t.shape[-2]) if raw_t.ndim >= 2 else 0
    if alloc_len <= 0:
        return 0
    cname = type(cache).__name__.lower()
    lname = type(layer_obj).__name__.lower() if layer_obj is not None else ""
    is_static = ("static" in cname) or ("static" in lname) or bool(getattr(layer_obj, "is_compileable", False) and "dynamic" not in lname and "sliding" not in lname and ("static" in cname or "static" in lname))
    if not is_static:
        return alloc_len

    for obj, args in ((layer_obj, ()), (cache, (slot_idx,)), (cache, ())):
        if obj is None:
            continue
        fn = getattr(obj, "get_seq_length", None)
        if callable(fn):
            try:
                val = int(fn(*args))
                if 0 < val <= alloc_len:
                    return val
            except TypeError:
                continue
            except Exception:
                break
    return alloc_len


def _map_slot_to_model_layer(
    slot_idx: int,
    total_slots: int,
    layer_obj: Any,
    cache: Any,
    configured_attn_layers: Optional[Sequence[int]],
    n_total_layers: Optional[int],
) -> int:
    """Maps a cache container slot index to the true 0-based model decoder layer index (`B16`)."""
    if layer_obj is not None:
        explicit_li = getattr(layer_obj, "layer_idx", None)
        if isinstance(explicit_li, int) and explicit_li >= 0:
            return int(explicit_li)

    tr_layers = getattr(cache, "transformer_layers", None)
    if isinstance(tr_layers, (list, tuple)) and len(tr_layers) == total_slots and slot_idx < len(tr_layers):
        return int(tr_layers[slot_idx])

    if (
        configured_attn_layers is not None
        and (n_total_layers is None or total_slots < n_total_layers)
        and len(configured_attn_layers) == total_slots
    ):
        return int(configured_attn_layers[slot_idx])

    return int(slot_idx)


def inspect_past_key_values(
    cache: Any,
    config: Any = None,
    model: Any = None,
    strict: bool = False,
) -> CacheInspection:
    """
    Universally extracts live `(K_l, V_l)` (or MLA `(c_KV, k_pe)`) attention cache tensors and
    `O(1)` recurrent/SSM state tensors (`conv_states`, `ssm_states`, `recurrent_states`) across
    `transformers 4.45 .. 5.x` without double-counting aliased views.
    """
    import torch

    cfg = config if config is not None else getattr(model, "config", None)
    n_total_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0)) or 0) if cfg is not None else None
    swa_cap = getattr(cfg, "sliding_window", None) if cfg is not None else None
    if isinstance(swa_cap, int) and swa_cap <= 0:
        swa_cap = None
    configured_attn = infer_configured_attention_layer_indices(cfg, model)

    if cache is None:
        return CacheInspection(
            cache_class="None",
            attention_layers=[],
            recurrent_tensors=[],
            kv_key_bytes=0,
            kv_value_bytes=0,
            kv_total_bytes=0,
            kv_allocated_capacity_bytes=0,
            recurrent_total_bytes=0,
            total_state_bytes=0,
            seq_len_cached=0,
            sliding_window_cap=swa_cap,
        )

    seen_sigs: set[Tuple[int, int, Tuple[int, ...]]] = set()
    attn_entries: List[LayerKVEntry] = []
    rec_entries: List[Dict[str, Any]] = []
    key_bytes = 0
    val_bytes = 0
    alloc_kv_bytes = 0
    rec_bytes = 0
    mla_count = 0

    # Priority 1: `cache.layers` (list, tuple, OR `nn.ModuleList` in `transformers >= 5.0`)
    used_layers_attr = False
    layers_obj = getattr(cache, "layers", None)
    if _is_layer_sequence(layers_obj) and len(layers_obj) > 0:
        layers_seq = list(layers_obj)
        total_slots = len(layers_seq)
        for slot_i, lyr in enumerate(layers_seq):
            model_li = _map_slot_to_model_layer(slot_i, total_slots, lyr, cache, configured_attn, n_total_layers)
            k_t = getattr(lyr, "keys", None)
            v_t = getattr(lyr, "values", None)
            is_mla = False
            if not (isinstance(k_t, torch.Tensor) and isinstance(v_t, torch.Tensor)):
                c_kv = getattr(lyr, "compressed_kv", getattr(lyr, "kv_cache", None))
                k_pe = getattr(lyr, "k_pe", getattr(lyr, "pe_cache", None))
                if isinstance(c_kv, torch.Tensor) and isinstance(k_pe, torch.Tensor):
                    k_t, v_t = c_kv, k_pe
                    is_mla = True

            if isinstance(k_t, torch.Tensor) and isinstance(v_t, torch.Tensor) and k_t.numel() > 0 and v_t.numel() > 0:
                used_layers_attr = True
                log_len = _resolve_logical_seq_len(cache, lyr, k_t, slot_i)
                alloc_len = int(k_t.shape[-2]) if k_t.ndim >= 2 else log_len
                k_act = k_t[..., :log_len, :] if (k_t.ndim >= 2 and log_len < alloc_len) else k_t
                v_act = v_t[..., :log_len, :] if (v_t.ndim >= 2 and log_len < int(v_t.shape[-2])) else v_t

                ksig = _tensor_storage_sig(k_t)
                vsig = _tensor_storage_sig(v_t)
                if ksig not in seen_sigs:
                    seen_sigs.add(ksig)
                    key_bytes += int(k_act.numel() * k_act.element_size())
                    alloc_kv_bytes += int(k_t.numel() * k_t.element_size())
                if vsig not in seen_sigs:
                    seen_sigs.add(vsig)
                    val_bytes += int(v_act.numel() * v_act.element_size())
                    alloc_kv_bytes += int(v_t.numel() * v_t.element_size())
                if is_mla:
                    mla_count += 1
                attn_entries.append(
                    LayerKVEntry(
                        model_layer_idx=model_li,
                        cache_slot_idx=int(slot_i),
                        access_mode="mla_latent" if is_mla else "layers_attr",
                        keys=k_act,
                        values=v_act,
                        raw_keys_ref=k_t,
                        raw_values_ref=v_t,
                        logical_seq_len=log_len,
                        allocated_seq_len=alloc_len,
                        is_mla_latent=is_mla,
                    )
                )
            else:
                # Inspect ALL tensor attributes & `nn.Module._buffers` on non-KV hybrid/recurrent layer objects (`transformers 4.50..5.x+`)
                cand_items: List[Tuple[str, Any]] = []
                lyr_bufs = getattr(lyr, "_buffers", None)
                if isinstance(lyr_bufs, dict):
                    cand_items.extend((str(bk), bv) for bk, bv in lyr_bufs.items() if bv is not None)
                lyr_vars = vars(lyr) if hasattr(lyr, "__dict__") else {}
                cand_items.extend((str(vk), vv) for vk, vv in lyr_vars.items())
                for extra_a in ("conv_states", "ssm_states", "recurrent_state", "conv_state", "ssm_state"):
                    if hasattr(lyr, extra_a):
                        cand_items.append((extra_a, getattr(lyr, extra_a)))
                for r_attr, rt in cand_items:
                    if r_attr in ("_modules", "_parameters", "_buffers", "keys", "values", "compressed_kv", "k_pe", "kv_cache", "pe_cache"):
                        continue
                    if isinstance(rt, torch.Tensor) and rt.numel() > 0:
                        used_layers_attr = True
                        rsig = _tensor_storage_sig(rt)
                        if rsig not in seen_sigs:
                            seen_sigs.add(rsig)
                            nb = int(rt.numel() * rt.element_size())
                            rec_bytes += nb
                            rec_entries.append(
                                {
                                    "layer_idx": model_li,
                                    "kind": str(r_attr),
                                    "shape": [int(x) for x in rt.shape],
                                    "dtype": str(rt.dtype).replace("torch.", ""),
                                    "nbytes": nb,
                                }
                            )
                    elif isinstance(rt, (list, tuple)):
                        for sub_t in rt:
                            if isinstance(sub_t, torch.Tensor) and sub_t.numel() > 0:
                                used_layers_attr = True
                                rsig = _tensor_storage_sig(sub_t)
                                if rsig not in seen_sigs:
                                    seen_sigs.add(rsig)
                                    nb = int(sub_t.numel() * sub_t.element_size())
                                    rec_bytes += nb
                                    rec_entries.append(
                                        {
                                            "layer_idx": model_li,
                                            "kind": str(r_attr),
                                            "shape": [int(x) for x in sub_t.shape],
                                            "dtype": str(sub_t.dtype).replace("torch.", ""),
                                            "nbytes": nb,
                                        }
                                    )

    # Priority 2: `.key_cache` & `.value_cache` (DynamicCache / HybridMambaAttentionDynamicCache / StaticCache)
    if not attn_entries and hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        kc_obj = getattr(cache, "key_cache")
        vc_obj = getattr(cache, "value_cache")
        if _is_layer_sequence(kc_obj) and _is_layer_sequence(vc_obj):
            kc_list = list(kc_obj)
            vc_list = list(vc_obj)
            total_slots = min(len(kc_list), len(vc_list))
            non_empty_slots = [
                si
                for si in range(total_slots)
                if isinstance(kc_list[si], torch.Tensor)
                and isinstance(vc_list[si], torch.Tensor)
                and kc_list[si].numel() > 0
                and vc_list[si].numel() > 0
            ]
            for compact_rank, slot_i in enumerate(non_empty_slots):
                k_t = kc_list[slot_i]
                v_t = vc_list[slot_i]
                if total_slots == (n_total_layers or total_slots):
                    model_li = _map_slot_to_model_layer(slot_i, total_slots, None, cache, configured_attn, n_total_layers)
                elif configured_attn is not None and len(configured_attn) == len(non_empty_slots):
                    model_li = int(configured_attn[compact_rank])
                else:
                    model_li = int(slot_i)

                log_len = _resolve_logical_seq_len(cache, None, k_t, slot_i)
                alloc_len = int(k_t.shape[-2]) if k_t.ndim >= 2 else log_len
                k_act = k_t[..., :log_len, :] if (k_t.ndim >= 2 and log_len < alloc_len) else k_t
                v_act = v_t[..., :log_len, :] if (v_t.ndim >= 2 and log_len < int(v_t.shape[-2])) else v_t

                ksig = _tensor_storage_sig(k_t)
                vsig = _tensor_storage_sig(v_t)
                if ksig not in seen_sigs:
                    seen_sigs.add(ksig)
                    key_bytes += int(k_act.numel() * k_act.element_size())
                    alloc_kv_bytes += int(k_t.numel() * k_t.element_size())
                if vsig not in seen_sigs:
                    seen_sigs.add(vsig)
                    val_bytes += int(v_act.numel() * v_act.element_size())
                    alloc_kv_bytes += int(v_t.numel() * v_t.element_size())
                attn_entries.append(
                    LayerKVEntry(
                        model_layer_idx=model_li,
                        cache_slot_idx=int(slot_i),
                        access_mode="kv_list",
                        keys=k_act,
                        values=v_act,
                        raw_keys_ref=k_t,
                        raw_values_ref=v_t,
                        logical_seq_len=log_len,
                        allocated_seq_len=alloc_len,
                    )
                )

    # Priority 3: Top-level MLA caches (`compressed_kv_cache` / `kv_cache` + `k_pe_cache` / `pe_cache`)
    if not attn_entries:
        for ck_name, pe_name in (("compressed_kv_cache", "k_pe_cache"), ("kv_cache", "pe_cache")):
            ck_obj = getattr(cache, ck_name, None)
            pe_obj = getattr(cache, pe_name, None)
            if _is_layer_sequence(ck_obj) and _is_layer_sequence(pe_obj):
                ck_list, pe_list = list(ck_obj), list(pe_obj)
                for slot_i in range(min(len(ck_list), len(pe_list))):
                    k_t, v_t = ck_list[slot_i], pe_list[slot_i]
                    if isinstance(k_t, torch.Tensor) and isinstance(v_t, torch.Tensor) and k_t.numel() > 0:
                        log_len = _resolve_logical_seq_len(cache, None, k_t, slot_i)
                        ksig, vsig = _tensor_storage_sig(k_t), _tensor_storage_sig(v_t)
                        if ksig not in seen_sigs:
                            seen_sigs.add(ksig)
                            key_bytes += int(k_t[..., :log_len, :].numel() * k_t.element_size())
                            alloc_kv_bytes += int(k_t.numel() * k_t.element_size())
                        if vsig not in seen_sigs:
                            seen_sigs.add(vsig)
                            val_bytes += int(v_t[..., :log_len, :].numel() * v_t.element_size())
                            alloc_kv_bytes += int(v_t.numel() * v_t.element_size())
                        mla_count += 1
                        attn_entries.append(
                            LayerKVEntry(
                                model_layer_idx=int(slot_i),
                                cache_slot_idx=int(slot_i),
                                access_mode="mla_latent",
                                keys=k_t[..., :log_len, :],
                                values=v_t[..., :log_len, :],
                                raw_keys_ref=k_t,
                                raw_values_ref=v_t,
                                logical_seq_len=log_len,
                                allocated_seq_len=int(k_t.shape[-2]),
                                is_mla_latent=True,
                            )
                        )

    # Priority 4: Legacy tuple/list of `(K_l, V_l)` pairs (including DeepSeek 1-channel or compressed tuple)
    if not attn_entries and isinstance(cache, (tuple, list)):
        for slot_i, item in enumerate(cache):
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                k_t, v_t = item[0], item[1]
                if isinstance(k_t, torch.Tensor) and isinstance(v_t, torch.Tensor) and k_t.numel() > 0 and v_t.numel() > 0:
                    ksig = _tensor_storage_sig(k_t)
                    vsig = _tensor_storage_sig(v_t)
                    if ksig not in seen_sigs:
                        seen_sigs.add(ksig)
                        key_bytes += int(k_t.numel() * k_t.element_size())
                        alloc_kv_bytes += int(k_t.numel() * k_t.element_size())
                    if vsig not in seen_sigs:
                        seen_sigs.add(vsig)
                        val_bytes += int(v_t.numel() * v_t.element_size())
                        alloc_kv_bytes += int(v_t.numel() * v_t.element_size())
                    log_len = int(k_t.shape[-2]) if k_t.ndim >= 2 else 0
                    attn_entries.append(
                        LayerKVEntry(
                            model_layer_idx=int(slot_i),
                            cache_slot_idx=int(slot_i),
                            access_mode="tuple",
                            keys=k_t,
                            values=v_t,
                            raw_keys_ref=k_t,
                            raw_values_ref=v_t,
                            logical_seq_len=log_len,
                            allocated_seq_len=log_len,
                        )
                    )

    # Top-level recurrent/SSM states: inspect known names PLUS any additional Tensor containers in `vars(cache)` (`transformers 5.x`)!
    cache_vars = vars(cache) if hasattr(cache, "__dict__") else {}
    skip_top = {"key_cache", "value_cache", "compressed_kv_cache", "k_pe_cache", "kv_cache", "pe_cache", "layers"}
    top_names = list(dict.fromkeys(["conv_states", "ssm_states", "recurrent_states", "linear_conv_states", "linear_ssm_states"] + [k for k in cache_vars.keys() if k not in skip_top]))
    for r_attr in top_names:
        r_container = getattr(cache, r_attr, None)
        if isinstance(r_container, torch.Tensor) and r_container.numel() > 0:
            rsig = _tensor_storage_sig(r_container)
            if rsig not in seen_sigs:
                seen_sigs.add(rsig)
                nb = int(r_container.numel() * r_container.element_size())
                rec_bytes += nb
                rec_entries.append(
                    {
                        "layer_idx": -1,
                        "stacked_layers": int(r_container.shape[0]),
                        "kind": f"{r_attr}_stacked_tensor",
                        "shape": [int(x) for x in r_container.shape],
                        "dtype": str(r_container.dtype).replace("torch.", ""),
                        "nbytes": nb,
                    }
                )
        elif _is_layer_sequence(r_container):
            for li, rt in enumerate(r_container):
                if isinstance(rt, torch.Tensor) and rt.numel() > 0:
                    rsig = _tensor_storage_sig(rt)
                    if rsig not in seen_sigs:
                        seen_sigs.add(rsig)
                        nb = int(rt.numel() * rt.element_size())
                        rec_bytes += nb
                        rec_entries.append(
                            {
                                "layer_idx": int(li),
                                "kind": r_attr,
                                "shape": [int(x) for x in rt.shape],
                                "dtype": str(rt.dtype).replace("torch.", ""),
                                "nbytes": nb,
                            }
                        )
        elif isinstance(r_container, dict):
            for li, rt in r_container.items():
                if isinstance(rt, torch.Tensor) and rt.numel() > 0:
                    rsig = _tensor_storage_sig(rt)
                    if rsig not in seen_sigs:
                        seen_sigs.add(rsig)
                        nb = int(rt.numel() * rt.element_size())
                        rec_bytes += nb
                        rec_entries.append(
                            {
                                "layer_idx": int(li) if isinstance(li, int) else -1,
                                "kind": r_attr,
                                "shape": [int(x) for x in rt.shape],
                                "dtype": str(rt.dtype).replace("torch.", ""),
                                "nbytes": nb,
                            }
                        )

    # Strict guard (`B21/B22`): if model is configured with attention layers and `cache` is non-None,
    # an empty parse MUST raise `CacheInspectionUnsupported` rather than pretending it is a Zero-KV RNN!
    if strict and not attn_entries and not rec_entries and (configured_attn is None or len(configured_attn) > 0):
        raise CacheInspectionUnsupported(
            f"Unsupported non-empty cache container {type(cache).__name__!r}: 0 attention or recurrent tensors extracted "
            f"(attrs={[a for a in dir(cache) if not a.startswith('__')][:20]})"
        )

    seq_len = int(max((e.logical_seq_len for e in attn_entries), default=0))
    kv_tot = key_bytes + val_bytes
    return CacheInspection(
        cache_class=type(cache).__name__,
        attention_layers=attn_entries,
        recurrent_tensors=rec_entries,
        kv_key_bytes=key_bytes,
        kv_value_bytes=val_bytes,
        kv_total_bytes=kv_tot,
        kv_allocated_capacity_bytes=max(alloc_kv_bytes, kv_tot),
        recurrent_total_bytes=rec_bytes,
        total_state_bytes=kv_tot + rec_bytes,
        seq_len_cached=seq_len,
        mla_latent_layers=mla_count,
        sliding_window_cap=swa_cap,
    )

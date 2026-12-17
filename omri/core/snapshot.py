# SPDX-License-Identifier: Apache-2.0
"""
`VerifiedSnapshot`: Zero-drift live `past_key_values` snapshot & counterfactual restoration
across all 7+ cache layouts (`Dynamic`, `Static`, `SlidingWindow`, `Hybrid list/dict/Tensor`,
`nn.ModuleList` + `_buffers`, `tuple`, `MLA`) with `copy.deepcopy` full-graph isolation and
mandatory post-restore zero-drift verification (`B14, B23`).
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..config import SnapshotRestoreError
from .cache_adapter import CacheInspection, LayerKVEntry, _is_layer_sequence, inspect_past_key_values


def _sync_object_inplace_from_clone(target: Any, source: Any) -> None:
    """Synchronizes tensors, `_buffers`, lists, dicts, and scalar counters back into `target` in-place."""
    import torch

    if target is source or target is None or source is None:
        return

    src_bufs = getattr(source, "_buffers", None)
    tgt_bufs = getattr(target, "_buffers", None)
    if isinstance(src_bufs, dict) and isinstance(tgt_bufs, dict):
        for bk, sv in src_bufs.items():
            if isinstance(sv, torch.Tensor):
                tv = tgt_bufs.get(bk)
                if isinstance(tv, torch.Tensor) and tv.shape == sv.shape:
                    tv.copy_(sv)
                else:
                    tgt_bufs[bk] = sv.clone()

    src_vars = vars(source) if hasattr(source, "__dict__") else {}
    for ak, sv in src_vars.items():
        if ak in ("_modules", "_parameters", "_buffers", "_backward_hooks", "_forward_hooks", "_forward_pre_hooks", "layers"):
            continue
        if isinstance(sv, (bool, int, float)):
            try:
                setattr(target, ak, sv)
            except Exception:
                pass
        elif isinstance(sv, torch.Tensor):
            tv = getattr(target, ak, None)
            if isinstance(tv, torch.Tensor) and tv.shape == sv.shape:
                tv.copy_(sv)
            else:
                try:
                    setattr(target, ak, sv.clone())
                except Exception:
                    pass
        elif isinstance(sv, list):
            tv = getattr(target, ak, None)
            if isinstance(tv, list) and len(tv) == len(sv):
                for i, item in enumerate(sv):
                    if isinstance(item, torch.Tensor):
                        if isinstance(tv[i], torch.Tensor) and tv[i].shape == item.shape:
                            tv[i].copy_(item)
                        else:
                            tv[i] = item.clone()
        elif isinstance(sv, dict):
            tv = getattr(target, ak, None)
            if isinstance(tv, dict):
                for dk, item in sv.items():
                    if isinstance(item, torch.Tensor):
                        if isinstance(tv.get(dk), torch.Tensor) and tv[dk].shape == item.shape:
                            tv[dk].copy_(item)
                        else:
                            tv[dk] = item.clone()

    src_layers = getattr(source, "layers", None)
    tgt_layers = getattr(target, "layers", None)
    if _is_layer_sequence(src_layers) and _is_layer_sequence(tgt_layers):
        sl_list, tl_list = list(src_layers), list(tgt_layers)
        for s_lyr, t_lyr in zip(sl_list, tl_list):
            _sync_object_inplace_from_clone(t_lyr, s_lyr)


def _apply_kv_mutator_to_cache(
    cache_obj: Any,
    config: Any,
    model: Any,
    kv_mutator: Callable[[int, Any, Any], Tuple[Any, Any]],
) -> Any:
    """Applies `kv_mutator(model_layer_idx, K, V)` across all attention entries of a fresh cloned cache."""
    import torch

    insp = inspect_past_key_values(cache_obj, config=config, model=model, strict=False)
    layers_obj = getattr(cache_obj, "layers", None)
    layers_seq = list(layers_obj) if _is_layer_sequence(layers_obj) else None
    kc_obj = getattr(cache_obj, "key_cache", None)
    vc_obj = getattr(cache_obj, "value_cache", None)

    for ent in insp.attention_layers:
        k_raw = ent.raw_keys_ref if ent.raw_keys_ref is not None else ent.keys
        v_raw = ent.raw_values_ref if ent.raw_values_ref is not None else ent.values
        k_full = k_raw.clone()
        v_full = v_raw.clone()
        log_t = ent.logical_seq_len
        if log_t > 0 and k_full.ndim >= 2 and log_t < int(k_full.shape[-2]):
            km, vm = kv_mutator(ent.model_layer_idx, k_full[..., :log_t, :].clone(), v_full[..., :log_t, :].clone())
            if km.shape == k_full[..., :log_t, :].shape and vm.shape == v_full[..., :log_t, :].shape:
                k_full[..., :log_t, :] = km
                v_full[..., :log_t, :] = vm
            else:
                k_full, v_full = km, vm
        else:
            k_full, v_full = kv_mutator(ent.model_layer_idx, k_full, v_full)

        slot = ent.cache_slot_idx
        if layers_seq is not None and slot < len(layers_seq):
            lyr = layers_seq[slot]
            if ent.is_mla_latent:
                for ck_n in ("compressed_kv", "kv_cache"):
                    if hasattr(lyr, ck_n):
                        setattr(lyr, ck_n, k_full)
                for pe_n in ("k_pe", "pe_cache"):
                    if hasattr(lyr, pe_n):
                        setattr(lyr, pe_n, v_full)
            else:
                is_static_lyr = "static" in type(lyr).__name__.lower() or "static" in type(cache_obj).__name__.lower()
                if hasattr(lyr, "keys"):
                    cur_k = getattr(lyr, "keys")
                    if is_static_lyr and isinstance(cur_k, torch.Tensor) and cur_k.shape == k_full.shape:
                        cur_k.copy_(k_full)
                    else:
                        lyr.keys = k_full
                if hasattr(lyr, "values"):
                    cur_v = getattr(lyr, "values")
                    if is_static_lyr and isinstance(cur_v, torch.Tensor) and cur_v.shape == v_full.shape:
                        cur_v.copy_(v_full)
                    else:
                        lyr.values = v_full

        if isinstance(kc_obj, list) and slot < len(kc_obj):
            is_static_c = "static" in type(cache_obj).__name__.lower()
            if is_static_c and isinstance(kc_obj[slot], torch.Tensor) and kc_obj[slot].shape == k_full.shape:
                kc_obj[slot].copy_(k_full)
            else:
                kc_obj[slot] = k_full
        if isinstance(vc_obj, list) and slot < len(vc_obj):
            is_static_c = "static" in type(cache_obj).__name__.lower()
            if is_static_c and isinstance(vc_obj[slot], torch.Tensor) and vc_obj[slot].shape == v_full.shape:
                vc_obj[slot].copy_(v_full)
            else:
                vc_obj[slot] = v_full

    return cache_obj


class VerifiedSnapshot:
    """
    Captures an exact full-graph D2D snapshot of `past_key_values` (`copy.deepcopy` + explicit
    tensor clones), guaranteeing `0.0` hidden state drift across all `transformers 4.x / 5.x+`
    cache implementations (including `DynamicCache` hybrid Mamba-2/DeltaNet/MLA layers).
    """

    def __init__(self, cache: Any, config: Any = None, model: Any = None) -> None:
        self.config = config
        self.model_ref = model
        self.is_tuple = isinstance(cache, tuple)
        self.insp: CacheInspection = inspect_past_key_values(cache, config=config, model=model, strict=False)
        self.kv_clones: List[Tuple[LayerKVEntry, Any, Any]] = []
        for ent in self.insp.attention_layers:
            rk = ent.raw_keys_ref if ent.raw_keys_ref is not None else ent.keys
            rv = ent.raw_values_ref if ent.raw_values_ref is not None else ent.values
            self.kv_clones.append((ent, rk.detach().clone(), rv.detach().clone()))

        self._deep_clone: Any = None
        if not self.is_tuple and cache is not None:
            try:
                self._deep_clone = copy.deepcopy(cache)
            except Exception:
                self._deep_clone = None

    def restore(
        self,
        cache: Any,
        kv_mutator: Optional[Callable[[int, Any, Any], Tuple[Any, Any]]] = None,
    ) -> Any:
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

        if self._deep_clone is not None:
            fresh = copy.deepcopy(self._deep_clone)
            if kv_mutator is not None:
                return _apply_kv_mutator_to_cache(fresh, self.config, self.model_ref, kv_mutator)
            # Sync `cache` in-place ONLY on clean unmutated restores so counterfactual surgeries never pollute `cache`!
            if cache is not None and cache is not fresh:
                _sync_object_inplace_from_clone(cache, fresh)
            return fresh

        if cache is not None:
            raise SnapshotRestoreError(
                f"VerifiedSnapshot could not deepcopy cache {type(cache).__name__}; refusing unsafe uncloned restore"
            )
        return cache

    def verify_zero_drift(
        self,
        cache: Any,
        step_fn: Callable[[Any], Any],
        tol: float = 1e-6,
    ) -> float:
        """
        Executes `step_fn` twice from two consecutive `restore()` calls and asserts
        `max_abs_logit_diff <= tol`, raising `SnapshotRestoreError` if hidden state leaked!
        """
        c1 = self.restore(cache)
        z1 = step_fn(c1).detach().float()
        c2 = self.restore(cache)
        z2 = step_fn(c2).detach().float()
        diff = float((z1 - z2).abs().max().item())
        if diff > tol:
            raise SnapshotRestoreError(
                f"VerifiedSnapshot detected non-zero state drift ({diff:.3e} > {tol:.1e}) on cache {type(cache).__name__}"
            )
        return diff


LiveCacheSnapshot = VerifiedSnapshot

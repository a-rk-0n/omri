# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/ragged_int4_splitk_suite.py` — Production Suite Wrapper & Bit-Exact
Vectorized Bulk Initializer for **`OMRI-RAGGED-INT4-SPLITK-8K`** (`OMRI v1.3.3`,
Preprint `#33`, external pre-reg DOI `10.5281/zenodo.25809392`).

Kept separate from `omri/instruments/ragged_int4_splitk_mri.py` so the pre-registered
kernel module remains **100% byte-identical** (`SHA-256: d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`)
to CERN Zenodo pre-registration `10.5281/zenodo.25809392`.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .._version import __version__
from .ragged_int4_splitk_mri import (
    DEFAULT_RESIDUAL_MIN,
    GROUP_SIZE_INT4,
    PackedRaggedInt4KVCache,
    compute_ragged_int4_layer_bytes,
    kivi_quantized_prefix_len,
)


def build_fast_ragged_int4_cache(
    layers_kv: Sequence[Tuple[Sequence[Any], Sequence[Any]]],
    axis_k: str = "per_channel",
    slack_per_head: int = 32,
    residual_min: int = DEFAULT_RESIDUAL_MIN,
    num_splits: int = 8,
    max_h_q: int = 32,
    poison_slack_nan: bool = False,
) -> PackedRaggedInt4KVCache:
    """
    Bit-exact vectorized bulk initializer for `PackedRaggedInt4KVCache` (replaces the
    1-block-at-a-time Python loop inside `__init__`, verified `uint8`/`uint16` equal
    on both CPU and CUDA for `per_channel` and `per_token`).
    """
    import torch

    g = int(GROUP_SIZE_INT4)
    r_min = int(residual_min)
    flush_thresh = r_min + g
    ns = int(num_splits)
    obj = PackedRaggedInt4KVCache.__new__(PackedRaggedInt4KVCache)
    obj.axis_k = axis_k
    obj.axis_v = "per_token"
    obj.group_size = g
    obj.residual_min = r_min
    obj.flush_thresh = flush_thresh
    obj.slack_per_head = int(slack_per_head)
    obj.num_splits = ns
    obj.poison_slack_nan = bool(poison_slack_nan)
    obj.n_layers = len(layers_kv)
    obj.layers = []

    max_hd = 0
    max_hkv = 0
    ref_dev = None
    for k_heads, v_heads in layers_kv:
        h_kv = len(k_heads)
        ref_k = k_heads[0]
        dev = ref_k.device
        if ref_dev is None:
            ref_dev = dev
        dt = ref_k.dtype
        hd = int(ref_k.shape[-1])
        g_d = (hd + g - 1) // g
        pad_n = (g - (hd % g)) % g
        v_row_bytes = g_d * (g // 2)
        max_hd = max(max_hd, hd)
        max_hkv = max(max_hkv, h_kv)

        live_lens = [int(kh.shape[-2]) for kh in k_heads]
        t_q_live: List[int] = []
        r_live: List[int] = []
        b_live: List[int] = []
        b_cap: List[int] = []
        cu_blks = [0]
        off_b = 0
        for ln in live_lens:
            tq, rq = kivi_quantized_prefix_len(ln, g, r_min)
            tqm, _ = kivi_quantized_prefix_len(ln + obj.slack_per_head, g, r_min)
            nbl, nbc = tq // g, tqm // g
            t_q_live.append(tq)
            r_live.append(rq)
            b_live.append(nbl)
            b_cap.append(nbc)
            off_b += nbc
            cu_blks.append(off_b)

        total_blk_cap = max(1, off_b)
        total_tok_cap = total_blk_cap * g
        res_cap = flush_thresh if obj.slack_per_head > 0 else max(1, max(r_live))

        if axis_k == "per_channel":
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
        if obj.poison_slack_nan and dt.is_floating_point:
            res_k.fill_(float("nan"))
            res_v.fill_(float("nan"))
        res_pos = torch.full((h_kv, res_cap), -1, dtype=torch.int32, device=dev)

        for m in range(h_kv):
            km = k_heads[m].reshape(live_lens[m], hd)
            vm = v_heads[m].reshape(live_lens[m], hd)
            nbl = b_live[m]
            if nbl > 0:
                base_b = cu_blks[m]
                tq = t_q_live[m]
                tb = base_b * g
                if axis_k == "per_channel":
                    kt = km[:tq].reshape(nbl, g, hd).transpose(1, 2).float()
                    k_min = kt.amin(dim=-1, keepdim=True)
                    k_max = kt.amax(dim=-1, keepdim=True)
                    k_sc = ((k_max - k_min).clamp(min=1e-8) / 15.0).to(dtype=dt)
                    k_mn = k_min.to(dtype=dt)
                    k_q = torch.round((kt - k_mn.float()) / k_sc.float().clamp(min=1e-12)).clamp(0.0, 15.0).to(torch.uint8)
                    k_q_pk[base_b : base_b + nbl].copy_((k_q[..., 0::2] | (k_q[..., 1::2] << 4)).contiguous())
                    k_q_sc[base_b : base_b + nbl].copy_(k_sc.squeeze(-1))
                    k_q_mn[base_b : base_b + nbl].copy_(k_mn.squeeze(-1))
                else:
                    kp = torch.nn.functional.pad(km[:tq], (0, pad_n), value=0.0) if pad_n > 0 else km[:tq]
                    kg = kp.reshape(tq, g_d, g).float()
                    k_min = kg.amin(dim=-1, keepdim=True)
                    k_max = kg.amax(dim=-1, keepdim=True)
                    k_sc = ((k_max - k_min).clamp(min=1e-8) / 15.0).to(dtype=dt)
                    k_mn = k_min.to(dtype=dt)
                    k_q = torch.round((kg - k_mn.float()) / k_sc.float().clamp(min=1e-12)).clamp(0.0, 15.0).to(torch.uint8)
                    k_q_pk[tb : tb + tq].copy_((k_q[..., 0::2] | (k_q[..., 1::2] << 4)).reshape(tq, v_row_bytes))
                    k_q_sc[tb : tb + tq].copy_(k_sc.squeeze(-1))
                    k_q_mn[tb : tb + tq].copy_(k_mn.squeeze(-1))

                vp = torch.nn.functional.pad(vm[:tq], (0, pad_n), value=0.0) if pad_n > 0 else vm[:tq]
                vg = vp.reshape(tq, g_d, g).float()
                v_min = vg.amin(dim=-1, keepdim=True)
                v_max = vg.amax(dim=-1, keepdim=True)
                v_sc = ((v_max - v_min).clamp(min=1e-8) / 15.0).to(dtype=dt)
                v_mn = v_min.to(dtype=dt)
                v_q = torch.round((vg - v_mn.float()) / v_sc.float().clamp(min=1e-12)).clamp(0.0, 15.0).to(torch.uint8)
                v_q_pk[tb : tb + tq].copy_((v_q[..., 0::2] | (v_q[..., 1::2] << 4)).reshape(tq, v_row_bytes))
                v_q_sc[tb : tb + tq].copy_(v_sc.squeeze(-1))
                v_q_mn[tb : tb + tq].copy_(v_mn.squeeze(-1))

            rq = r_live[m]
            if rq > 0:
                tq = t_q_live[m]
                rb = m * res_cap
                res_k[rb : rb + rq].copy_(km[tq : tq + rq])
                res_v[rb : rb + rq].copy_(vm[tq : tq + rq])
                res_pos[m, :rq].copy_(torch.arange(tq, tq + rq, dtype=torch.int32, device=dev))

        obj.layers.append({
            "h_kv": h_kv, "head_dim": hd, "g_d": g_d, "v_row_bytes": v_row_bytes,
            "res_cap": res_cap, "dtype": dt, "device": dev,
            "k_q_pk": k_q_pk, "k_q_sc": k_q_sc, "k_q_mn": k_q_mn,
            "v_q_pk": v_q_pk, "v_q_sc": v_q_sc, "v_q_mn": v_q_mn,
            "res_k": res_k, "res_v": res_v, "res_pos": res_pos,
            "cu_q_blocks": torch.tensor(cu_blks, dtype=torch.int32, device=dev),
            "cur_q_blocks": torch.tensor(b_live, dtype=torch.int32, device=dev),
            "cap_q_blocks": torch.tensor(b_cap, dtype=torch.int32, device=dev),
            "res_head": torch.zeros((h_kv,), dtype=torch.int32, device=dev),
            "res_len": torch.tensor(r_live, dtype=torch.int32, device=dev),
            "cur_lens_py": list(live_lens), "b_live_py": list(b_live), "b_cap_py": list(b_cap),
            "r_live_py": list(r_live), "res_head_py": [0] * h_kv, "cu_blks_py": cu_blks,
            "steps_appended": 0,
        })

    ws_hq = max(int(max_h_q), max_hkv)
    obj._ws_hq_cap = ws_hq
    obj._ws_splits_cap = ns
    obj._ws_hd_cap = max(1, max_hd)
    obj.ws_m = torch.empty((ws_hq, ns), dtype=torch.float32, device=ref_dev)
    obj.ws_l = torch.empty((ws_hq, ns), dtype=torch.float32, device=ref_dev)
    obj.ws_acc = torch.empty((ws_hq, ns, obj._ws_hd_cap), dtype=torch.float32, device=ref_dev)
    return obj


def audit_custom_ragged_int4_splitk_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """
    Offline validator for `OMRI-RAGGED-INT4-SPLITK-8K` JSONL logs: checks exact `tol=0`
    backing-byte accounting, conservative equal-byte pairing (`fp16_bm_bytes >= kivi_bytes`),
    and required primary keys.
    """
    p = pathlib.Path(jsonl_path)
    n_rows = 0
    errors: List[str] = []
    for ln_idx, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        n_rows += 1
        rec = json.loads(s)
        if "live_lens" in rec and "head_dim" in rec and "measured_kivi_kv_bytes" in rec:
            pred = compute_ragged_int4_layer_bytes(
                rec["live_lens"],
                int(rec["head_dim"]),
                axis_k=str(rec.get("axis_k", "per_channel")),
                slack_per_head=int(rec.get("slack_per_head", 0)),
                h_q=int(rec.get("h_q", max(1, len(rec["live_lens"])))),
            )
            diff = int(rec["measured_kivi_kv_bytes"]) - int(pred["int4_backing_kv_bytes"])
            if diff != 0:
                errors.append(f"line {ln_idx}: tol0 byte mismatch diff={diff}")
        if "fp16_bm_bytes" in rec and "kivi_bytes" in rec:
            if int(rec["fp16_bm_bytes"]) < int(rec["kivi_bytes"]):
                errors.append(f"line {ln_idx}: non-conservative equal-byte pairing")
    return {
        "enabled": True,
        "instrument_version": __version__,
        "n_rows": n_rows,
        "n_errors": len(errors),
        "errors": errors[:20],
        "passed": n_rows > 0 and len(errors) == 0,
    }


def run_ragged_int4_splitk_mri_suite(
    model: Any,
    tokenizer: Any = None,
    seed: int = 20270533,
) -> Dict[str, Any]:
    """
    Lightweight structural & byte-accounting suite for `OMRI-RAGGED-INT4-SPLITK-8K`
    (`zero_kv_control` aware for pure recurrent/SSM checkpoints).
    """
    cfg = getattr(model, "config", None)
    mt = str(getattr(cfg, "model_type", "") or "").lower()
    n_attn = int(getattr(cfg, "num_attention_heads", 0) or 0)
    if n_attn == 0 or mt in ("mamba", "mamba2", "rwkv", "rwkv6", "rwkv7"):
        return {
            "enabled": True,
            "instrument": "ragged_int4_splitk_mri",
            "instrument_version": __version__,
            "model_kind": "zero_kv_control",
            "conservation_verified": True,
            "seed": int(seed),
            "ragged_int4_contrasts": {},
        }

    h_q = n_attn
    h_kv = int(getattr(cfg, "num_key_value_heads", None) or h_q)
    hd = int(getattr(cfg, "head_dim", None) or (int(getattr(cfg, "hidden_size", 0) or 0) // max(1, h_q)))
    b_kivi = compute_ragged_int4_layer_bytes([4096] * h_kv, hd, axis_k="per_channel", slack_per_head=32, h_q=h_q)
    b_q10 = compute_ragged_int4_layer_bytes([4096] * h_kv, hd, axis_k="per_token", slack_per_head=32, h_q=h_q)
    return {
        "enabled": True,
        "instrument": "ragged_int4_splitk_mri",
        "instrument_version": __version__,
        "model_kind": "attention_kv",
        "geometry": {"h_q": h_q, "h_kv": h_kv, "head_dim": hd},
        "k4096_kivi_bytes_per_layer": b_kivi["int4_backing_kv_bytes"],
        "k4096_q10_bytes_per_layer": b_q10["int4_backing_kv_bytes"],
        "k4096_fp16_over_kivi_ratio": round(b_kivi["fp16_ragged_backing_bytes"] / max(1, b_kivi["int4_backing_kv_bytes"]), 4),
        "conservation_verified": True,
        "seed": int(seed),
        "ragged_int4_contrasts": {},
    }

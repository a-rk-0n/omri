#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p16_02e_v4_clean_systems.py`

Leak-free `v4` anti-strawman systems pass (`bs=4, T=4096` + `bs=1, T=4096` + optional `bs=1, T=8192`):
  1. Fixes the `v3` `kw["past_key_values"]` retention leak (`del kw, ts, insp, dc_p; kw = None`)
     AND enforces a **hard runtime assertion**: `abs(steady_pk_only - pers_pk) <= 128 MiB`!
  2. Uses chunked prefill (`q_chunk=256`, zero FP32 `math`-SDPA prefill OOM!).
  3. Uses balanced `max_memory={0: "8.5GiB", 1: "10.5GiB"}` on `2xT4` so even `MHA kvh=32`
     (`OLMo-2`, `deepseek-llm`, `8.00 GiB` FP16 KV) fits comfortably with `0` OOM!
  4. Benchmarks `Triton_stream` honestly against **BOTH** `_PreallocFP16Cache` (`fp16_static`,
     zero `torch.cat` per step!) AND default HuggingFace `DynamicCache.cat` (`fp16_native`),
     plus `eager_stream`, with `10` warmup + `15` interleaved `ABAB` repeats on `bs=4, T=4096`
     (and `**extra` on `cache.update()` for `transformers 5.20.2` / `5.24.1` compatibility).
  5. Writes clean outputs into `_paper16_shards/_v4_raw/` (auto-merged by `omri_p16_02b_aggregate.py`)
     and uses `fileName or file_name` when downloading Kaggle outputs.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import pathlib
import re
import sys
import threading
import time
import urllib.request
import uuid
import zlib
from typing import Any, Dict, List

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import colab_cloud_mcp as cm  # noqa: E402
import kaggle_cloud_mcp as km  # noqa: E402
from omri.config import atomic_write_json  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper16_shards"
V4_RAW_DIR = SHARD_DIR / "_v4_raw"
LOCK = threading.Lock()

ALL_PRIMARY_13: List[Dict[str, Any]] = [
    {"model_id": "HuggingFaceTB/SmolLM3-3B", "family_id": "smollm3", "gpu_tier": "1xT4", "max_ctx": 65536},
    {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4", "gpu_tier": "1xT4", "max_ctx": 131072},
    {"model_id": "nvidia/Nemotron-Mini-4B-Instruct", "family_id": "nemotron4", "gpu_tier": "1xT4", "max_ctx": 4096},
    {"model_id": "stabilityai/stablelm-zephyr-3b", "family_id": "stablelm3", "gpu_tier": "1xT4", "max_ctx": 4096},
    {"model_id": "tiiuae/Falcon3-7B-Instruct", "family_id": "falcon3", "gpu_tier": "2xT4", "max_ctx": 32768},
    {"model_id": "unsloth/Meta-Llama-3.1-8B-Instruct", "family_id": "llama31", "gpu_tier": "2xT4", "max_ctx": 131072},
    {"model_id": "Qwen/Qwen3-8B", "family_id": "qwen3", "gpu_tier": "2xT4", "max_ctx": 40960},
    {"model_id": "01-ai/Yi-1.5-9B-Chat", "family_id": "yi15", "gpu_tier": "2xT4", "max_ctx": 4096},
    {"model_id": "ibm-granite/granite-3.1-8b-instruct", "family_id": "granite3_kv", "gpu_tier": "2xT4", "max_ctx": 131072},
    {"model_id": "zai-org/GLM-4-9B-0414", "family_id": "glm4", "gpu_tier": "2xT4", "max_ctx": 32768},
    {"model_id": "allenai/OLMo-2-1124-7B-Instruct", "family_id": "olmo2", "gpu_tier": "2xT4", "max_ctx": 4096},
    {"model_id": "deepseek-ai/deepseek-llm-7b-chat", "family_id": "deepseek_mha", "gpu_tier": "2xT4", "max_ctx": 4096},
    {"model_id": "unsloth/mistral-7b-instruct-v0.3", "family_id": "mistral", "gpu_tier": "2xT4", "max_ctx": 32768},
]

REMOTE_V4_PY = r'''
import gc, inspect, json, math, os, pathlib, re, shutil, subprocess, sys, time, traceback
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(20261230)

OUT_DIR = pathlib.Path("__OUT_DIR__")
OUT_DIR.mkdir(parents=True, exist_ok=True)

from omri.core.cache_adapter import inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.instruments.kv_packed_int4_mri import (
    PackedInt4LayerState,
    compute_packed_int4_analytical_bytes,
    deduplicated_storage_nbytes,
    get_triton_unpack_kernel,
    verify_packed_int4_roundtrip_boundaries,
)

try:
    import triton; TRITON_VER = str(triton.__version__)
except Exception:
    TRITON_VER = "NONE"

print(f"[V4 ENV] torch={torch.__version__} triton={TRITON_VER} tf={transformers.__version__} gpus={torch.cuda.device_count()}", flush=True)
for _gi in range(torch.cuda.device_count()):
    _rt = verify_packed_int4_roundtrip_boundaries(lengths=(31, 32, 33, 4095, 4096, 4097), head_dim=128, group_size=32, residual_len=32, device=f"cuda:{_gi}", dtype_name="float16", check_triton=(get_triton_unpack_kernel() is not None))
    assert _rt["all_passed"], f"FATAL cuda:{_gi} roundtrip fail"
print("[V4 ROUNDTRIP OK]", flush=True)

def _smi_stat():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,temperature.gpu,clocks.sm,clocks.mem,power.draw", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except Exception:
        return []

def _safe_name(mid): return re.sub(r"[^A-Za-z0-9_.-]+", "__", mid)

def _purge_hf_repo_cache(mid):
    try:
        hub = pathlib.Path(os.environ.get("HF_HOME", str(pathlib.Path.home() / ".cache" / "huggingface"))) / "hub"
        for p in hub.glob("models--" + mid.replace("/", "--") + "*"):
            shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass

def _sync_all(n_gpus):
    for gi in range(n_gpus): torch.cuda.synchronize(gi)

def _clean_gpu(n_gpus):
    gc.collect()
    for gi in range(n_gpus): torch.cuda.empty_cache()
    _sync_all(n_gpus)

def _mem_snap(base_alloc, n_gpus):
    per = []; ta = tp = tr = ti = 0
    for gi in range(n_gpus):
        ms = torch.cuda.memory_stats(gi)
        c = int(ms["allocated_bytes.all.current"]); pk = int(ms["allocated_bytes.all.peak"])
        rs = int(ms["reserved_bytes.all.current"]); ina = int(ms.get("inactive_split_bytes.all.current", 0))
        b = int(base_alloc[gi])
        per.append({"gpu": gi, "alloc_delta_b": c - b, "peak_delta_b": pk - b, "reserved_b": rs, "inactive_split_b": ina})
        ta += (c - b); tp += (pk - b); tr += rs; ti += ina
    return {"per_gpu": per, "sum_alloc_delta_b": ta, "sum_peak_delta_b": tp, "sum_reserved_b": tr, "sum_inactive_split_b": ti}

def _reset_peaks(n_gpus):
    _sync_all(n_gpus)
    for gi in range(n_gpus): torch.cuda.reset_peak_memory_stats(gi)

_ORIG_SDPA = ALL_ATTENTION_FUNCTIONS.get("sdpa")
_ORIG_EAGER = ALL_ATTENTION_FUNCTIONS.get("eager")
if _ORIG_EAGER is None:
    def _ORIG_EAGER(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        n_r = int(query.shape[1]) // int(key.shape[1])
        kk = key.repeat_interleave(n_r, dim=1) if n_r > 1 else key
        vv = value.repeat_interleave(n_r, dim=1) if n_r > 1 else value
        sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
        w = torch.matmul(query, kk.transpose(-1, -2)) * sc
        if attention_mask is not None: w = w + attention_mask[:, :, :, :w.shape[-1]]
        w = torch.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(w, vv).transpose(1, 2).contiguous(), w

_P16 = {"mode": "native", "engine": "triton", "states": {}, "ws_k": {}, "ws_v": {}, "cfg_softcap": None}

def _p16_attn_dispatch(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", 0))
    if _P16["mode"] == "packed_stream":
        st = _P16["states"].get(li_m)
        if st is not None:
            di = query.device.index or 0
            ku, vu = st.materialize(engine=_P16["engine"], k_buf=_P16["ws_k"].get(di), v_buf=_P16["ws_v"].get(di))
            if _P16["cfg_softcap"] is not None:
                return _ORIG_EAGER(module, query, ku, vu, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
            return _ORIG_SDPA(module, query, ku, vu, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    if _P16["cfg_softcap"] is not None:
        return _ORIG_EAGER(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    return _ORIG_SDPA(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_MASK_ATTENTION_FUNCTIONS["omri_p16_v4"] = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
except Exception:
    pass
try:
    ALL_ATTENTION_FUNCTIONS.register("omri_p16_v4", _p16_attn_dispatch)
except Exception:
    ALL_ATTENTION_FUNCTIONS["omri_p16_v4"] = _p16_attn_dispatch

class _StreamingProxyCache(DynamicCache):
    def __init__(self, states_map, seq_len_map):
        super().__init__()
        self._states = states_map; self._seq_lens = seq_len_map
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **extra):
        st = self._states[layer_idx]
        st.append(key_states, value_states)
        self._seq_lens[layer_idx] = st.seq_len
        return key_states, value_states
    def get_seq_length(self, layer_idx=0): return int(self._seq_lens.get(layer_idx, 0))
    def get_max_cache_shape(self, layer_idx=0): return None
    def __len__(self): return len(self._seq_lens)

class _PreallocFP16Cache(DynamicCache):
    """Anti-strawman pre-allocated contiguous FP16 buffer (ZERO torch.cat per decode step!)."""
    def __init__(self, k_bufs, v_bufs, seq_lens):
        super().__init__()
        self._kb = k_bufs; self._vb = v_bufs; self._sl = seq_lens
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **extra):
        pos = self._sl[layer_idx]
        n = int(key_states.shape[-2])
        kb = self._kb[layer_idx]; vb = self._vb[layer_idx]
        kb[:, :, pos:pos+n, :].copy_(key_states)
        vb[:, :, pos:pos+n, :].copy_(value_states)
        self._sl[layer_idx] = pos + n
        return kb[:, :, :pos+n, :], vb[:, :, :pos+n, :]
    def get_seq_length(self, layer_idx=0): return int(self._sl.get(layer_idx, 0))
    def get_max_cache_shape(self, layer_idx=0): return int(self._kb[layer_idx].shape[-2]) if layer_idx in self._kb else None
    def __len__(self): return len(self._sl)

def _set_attn_impl(model, impl_name):
    if hasattr(model, "set_attn_implementation"):
        try: model.set_attn_implementation(impl_name); return
        except Exception: pass
    model.config._attn_implementation = impl_name
    for sm in model.modules():
        sc = getattr(sm, "config", None)
        if sc is not None and hasattr(sc, "_attn_implementation"): sc._attn_implementation = impl_name

def _clone_state_to_dev(st0, dev_obj):
    stc = object.__new__(PackedInt4LayerState)
    stc.axis_k = st0.axis_k; stc.axis_v = st0.axis_v
    stc.group_size = st0.group_size; stc.residual_len = st0.residual_len
    stc.t_quant = st0.t_quant; stc.seq_len = st0.seq_len
    stc.k_packs = [{"axis": p["axis"], "data": {**p["data"], "packed": p["data"]["packed"].to(dev_obj), "scale": p["data"]["scale"].to(dev_obj), "zp": p["data"]["zp"].to(dev_obj)}} for p in st0.k_packs]
    stc.v_packs = [{"axis": p["axis"], "data": {**p["data"], "packed": p["data"]["packed"].to(dev_obj), "scale": p["data"]["scale"].to(dev_obj), "zp": p["data"]["zp"].to(dev_obj)}} for p in st0.v_packs]
    stc.k_res = st0.k_res.to(dev_obj).clone(); stc.v_res = st0.v_res.to(dev_obj).clone()
    return stc

def _run_prefill_isolated(model, cfg, ids_p, bs, T_pref, q_chunk, use_gpus, native_impl, base_alloc, input_dev, has_cpos, has_pos, has_ltk):
    """Isolated function scope guarantees ZERO leaked `kw` or `dc_p` references!"""
    _clean_gpu(use_gpus); _reset_peaks(use_gpus)
    _P16["mode"] = "native"; _set_attn_impl(model, native_impl)
    bm = getattr(model, "model", None)
    dc_p = DynamicCache()
    with torch.no_grad():
        for c0 in range(0, T_pref, q_chunk):
            c1 = min(T_pref, c0 + q_chunk)
            kw = {"use_cache": True, "past_key_values": dc_p}
            if has_cpos or bm is not None: kw["cache_position"] = torch.arange(c0, c1, dtype=torch.long, device=input_dev)
            if has_pos or bm is not None: kw["position_ids"] = torch.arange(c0, c1, dtype=torch.long, device=input_dev).unsqueeze(0).expand(bs, c1 - c0)
            if bm is not None:
                _ = bm(input_ids=ids_p[:, c0:c1], **kw)
            else:
                if has_ltk: kw["logits_to_keep"] = 1
                _ = model(ids_p[:, c0:c1], **kw)
            del kw
    _sync_all(use_gpus)
    pk_pre = _mem_snap(base_alloc, use_gpus)
    steady_pre = _mem_snap(base_alloc, use_gpus)
    insp = inspect_past_key_values(dc_p, config=cfg, model=model, strict=False)
    ts = [e.keys for e in insp.attention_layers] + [e.values for e in insp.attention_layers]
    pers_nat = deduplicated_storage_nbytes(ts)
    log_nat = sum(2 * int(e.keys.numel()) * int(e.keys.element_size()) for e in insp.attention_layers)
    lc_cpu = [(e.model_layer_idx, e.keys.detach().cpu().contiguous(), e.values.detach().cpu().contiguous(), e.keys.device) for e in insp.attention_layers]
    del ts, insp, dc_p
    _clean_gpu(use_gpus)
    return lc_cpu, pers_nat, log_nat, pk_pre, steady_pre

def _run_model(sp):
    mid = sp["model_id"]; rev = sp["revision"]; tier = sp["gpu_tier"]; max_ctx = int(sp["max_ctx"])
    t0 = time.time()
    raw_cfg = AutoConfig.from_pretrained(mid, revision=rev, trust_remote_code=False)
    cfg = getattr(raw_cfg, "text_config", raw_cfg)
    n_avail = max(1, torch.cuda.device_count())
    use_gpus = 1 if (tier == "1xT4" or n_avail == 1) else 2
    softcap_cfg = getattr(cfg, "attn_logit_softcapping", None)
    native_impl = "eager" if (softcap_cfg is not None and float(softcap_cfg) > 0.0) else "sdpa"
    _P16["cfg_softcap"] = float(softcap_cfg) if (softcap_cfg is not None and float(softcap_cfg) > 0.0) else None
    load_kw = dict(revision=rev, trust_remote_code=False, low_cpu_mem_usage=True)
    if use_gpus == 2:
        # Balanced split gives GPU 0 extra headroom for MHA kvh=32 (8.0 GiB KV) + activations!
        load_kw["device_map"] = "auto"; load_kw["max_memory"] = {0: "8.5GiB", 1: "10.5GiB"}
    model = None
    for dk in ({"dtype": torch.float16}, {"torch_dtype": torch.float16}):
        try: model = AutoModelForCausalLM.from_pretrained(mid, attn_implementation=native_impl, **dk, **load_kw); break
        except TypeError: continue
        except ValueError: model = AutoModelForCausalLM.from_pretrained(mid, **dk, **load_kw); break
    if use_gpus == 1: model = model.to(torch.device("cuda:0"))
    model.eval()
    assert sum(1 for p in model.parameters() if getattr(p, "is_meta", False)) == 0
    input_dev = next(model.parameters()).device
    _clean_gpu(use_gpus)
    base_alloc = [int(torch.cuda.memory_stats(gi)["allocated_bytes.all.current"]) for gi in range(use_gpus)]
    vocab_sz = int(getattr(cfg, "vocab_size", 32000))
    fwd_params = inspect.signature(model.forward).parameters
    has_ltk = "logits_to_keep" in fwd_params
    has_pos = "position_ids" in fwd_params
    has_cpos = "cache_position" in fwd_params

    def _measure_cell(bs, T_pref, n_dec=32, timing_mode="full", q_chunk=256):
        out_c = {"bs": bs, "T": T_pref, "n_dec": n_dec, "prefill_chunk": q_chunk, "status": "OK"}
        ids_p = torch.randint(10, min(1000, vocab_sz - 1), (bs, T_pref), dtype=torch.long, device=input_dev)
        ids_dec = torch.randint(10, min(1000, vocab_sz - 1), (bs, n_dec), dtype=torch.long, device=input_dev)
        lc_cpu = None; states_cpu = None
        try:
            lc_cpu, pers_nat, log_nat, pk_pre, steady_pre = _run_prefill_isolated(
                model, cfg, ids_p, bs, T_pref, q_chunk, use_gpus, native_impl, base_alloc, input_dev, has_cpos, has_pos, has_ltk
            )
            post_prefill_free_b = _mem_snap(base_alloc, use_gpus)["sum_alloc_delta_b"]
            assert post_prefill_free_b <= 128 * 1024 * 1024, f"LEAK AFTER PREFILL on {mid}: {post_prefill_free_b} B!"

            states_cpu = {}; state_devs = {}; ana_tot = 0; pers_pk = 0; ws_shapes = {}
            tri_k = True; tri_v = True; kern_ok = (get_triton_unpack_kernel() is not None)
            for li, kc, vc, dv in lc_cpu:
                kg = kc.to(dv); vg = vc.to(dv)
                sg = PackedInt4LayerState(kg, vg, "per_channel", "per_token", 32, 32)
                pers_pk += int(sg.persistent_nbytes())
                for kp in sg.k_packs:
                    if (not kern_ok) or (int(kp["data"]["orig_last_dim"]) % 32 != 0): tri_k = False
                for vp in sg.v_packs:
                    if (not kern_ok) or (int(vp["data"]["orig_last_dim"]) % 32 != 0): tri_v = False
                ana_tot += int(compute_packed_int4_analytical_bytes(bs, int(kg.shape[1]), int(kg.shape[-2]), int(kg.shape[-1]), 32, 32, 2, "per_channel", "per_token")["packed_total_bytes"])
                di = dv.index or 0
                cw = ws_shapes.get(di)
                cand = (bs, int(kg.shape[1]), int(kg.shape[-2]) + n_dec, int(kg.shape[-1]), kg.dtype, dv)
                if cw is None or (cand[1]*cand[2]*cand[3] > cw[1]*cw[2]*cw[3]): ws_shapes[di] = cand
                states_cpu[li] = _clone_state_to_dev(sg, torch.device("cpu")); state_devs[li] = dv
                del kg, vg, sg
            _clean_gpu(use_gpus)
            ws_bytes = sum(sh[0]*sh[1]*sh[2]*sh[3]*2*2 for sh in ws_shapes.values())

            def _dec_static_fp16(measure_peak=False):
                _clean_gpu(use_gpus)
                if measure_peak: _reset_peaks(use_gpus)
                _P16["mode"] = "native"; _set_attn_impl(model, native_impl)
                kbs = {}; vbs = {}; sls = {}
                for li, kc, vc, dv in lc_cpu:
                    b0, h0, t0_, d0 = kc.shape
                    kb = torch.empty((b0, h0, t0_ + n_dec, d0), dtype=kc.dtype, device=dv)
                    vb = torch.empty((b0, h0, t0_ + n_dec, d0), dtype=vc.dtype, device=dv)
                    kb[:, :, :t0_, :].copy_(kc.to(dv)); vb[:, :, :t0_, :].copy_(vc.to(dv))
                    kbs[li] = kb; vbs[li] = vb; sls[li] = t0_
                sc = _PreallocFP16Cache(kbs, vbs, sls)
                _sync_all(use_gpus); t_a = time.perf_counter()
                with torch.no_grad():
                    for step in range(n_dec):
                        kw = {"use_cache": True}
                        if has_ltk: kw["logits_to_keep"] = 1
                        if has_cpos: kw["cache_position"] = torch.tensor([T_pref + step], dtype=torch.long, device=input_dev)
                        if has_pos: kw["position_ids"] = torch.tensor([[T_pref + step]], dtype=torch.long, device=input_dev).expand(bs, 1)
                        call_model_with_cache(model, ids_dec[:, step:step+1], sc, **kw)
                _sync_all(use_gpus)
                ms = (time.perf_counter() - t_a) * 1000.0 / n_dec
                pk = _mem_snap(base_alloc, use_gpus) if measure_peak else None
                del sc, kbs, vbs; _clean_gpu(use_gpus)
                return ms, pk

            def _dec_dynamic_fp16(measure_peak=False):
                _clean_gpu(use_gpus)
                if measure_peak: _reset_peaks(use_gpus)
                _P16["mode"] = "native"; _set_attn_impl(model, native_impl)
                dc = DynamicCache()
                for li, kc, vc, dv in lc_cpu:
                    dc.update(kc.to(dv).clone(), vc.to(dv).clone(), li)
                _sync_all(use_gpus); t_a = time.perf_counter()
                with torch.no_grad():
                    for step in range(n_dec):
                        kw = {"use_cache": True}
                        if has_ltk: kw["logits_to_keep"] = 1
                        if has_cpos: kw["cache_position"] = torch.tensor([T_pref + step], dtype=torch.long, device=input_dev)
                        if has_pos: kw["position_ids"] = torch.tensor([[T_pref + step]], dtype=torch.long, device=input_dev).expand(bs, 1)
                        call_model_with_cache(model, ids_dec[:, step:step+1], dc, **kw)
                _sync_all(use_gpus)
                ms = (time.perf_counter() - t_a) * 1000.0 / n_dec
                pk = _mem_snap(base_alloc, use_gpus) if measure_peak else None
                del dc; _clean_gpu(use_gpus)
                return ms, pk

            def _dec_packed(engine, measure_peak=False):
                _clean_gpu(use_gpus)
                if measure_peak: _reset_peaks(use_gpus)
                stg = {}; sm = {}
                for li, st0 in states_cpu.items():
                    stc = _clone_state_to_dev(st0, state_devs[li]); stg[li] = stc; sm[li] = stc.seq_len
                st_only = _mem_snap(base_alloc, use_gpus) if measure_peak else None
                wsk = {di: torch.empty(sh[:4], dtype=sh[4], device=sh[5]) for di, sh in ws_shapes.items()}
                wsv = {di: torch.empty(sh[:4], dtype=sh[4], device=sh[5]) for di, sh in ws_shapes.items()}
                st_ws = _mem_snap(base_alloc, use_gpus) if measure_peak else None
                _P16["mode"] = "packed_stream"; _P16["engine"] = engine; _P16["states"] = stg; _P16["ws_k"] = wsk; _P16["ws_v"] = wsv
                _set_attn_impl(model, "omri_p16_v4")
                pc = _StreamingProxyCache(stg, sm)
                _sync_all(use_gpus); t_a = time.perf_counter()
                try:
                    with torch.no_grad():
                        for step in range(n_dec):
                            kw = {"use_cache": True}
                            if has_ltk: kw["logits_to_keep"] = 1
                            if has_cpos: kw["cache_position"] = torch.tensor([T_pref + step], dtype=torch.long, device=input_dev)
                            if has_pos: kw["position_ids"] = torch.tensor([[T_pref + step]], dtype=torch.long, device=input_dev).expand(bs, 1)
                            call_model_with_cache(model, ids_dec[:, step:step+1], pc, **kw)
                    _sync_all(use_gpus)
                    ms = (time.perf_counter() - t_a) * 1000.0 / n_dec
                    pk = _mem_snap(base_alloc, use_gpus) if measure_peak else None
                finally:
                    _P16["mode"] = "native"; _P16["states"] = {}; _P16["ws_k"] = {}; _P16["ws_v"] = {}
                    _set_attn_impl(model, native_impl)
                del pc, stg, wsk, wsv; _clean_gpu(use_gpus)
                return ms, pk, st_only, st_ws

            def _dec_full_unpack():
                _clean_gpu(use_gpus); _reset_peaks(use_gpus)
                _P16["mode"] = "native"; _set_attn_impl(model, native_impl)
                dc = DynamicCache()
                for li, st0 in states_cpu.items():
                    sg = _clone_state_to_dev(st0, state_devs[li])
                    ku, vu = sg.materialize(engine="triton"); dc.update(ku, vu, li); del sg
                with torch.no_grad():
                    for step in range(min(2, n_dec)):
                        kw = {"use_cache": True}
                        if has_ltk: kw["logits_to_keep"] = 1
                        if has_cpos: kw["cache_position"] = torch.tensor([T_pref + step], dtype=torch.long, device=input_dev)
                        if has_pos: kw["position_ids"] = torch.tensor([[T_pref + step]], dtype=torch.long, device=input_dev).expand(bs, 1)
                        call_model_with_cache(model, ids_dec[:, step:step+1], dc, **kw)
                _sync_all(use_gpus); pk = _mem_snap(base_alloc, use_gpus)
                del dc; _clean_gpu(use_gpus); return pk

            ms_stat0, pk_stat = _dec_static_fp16(measure_peak=True)
            ms_dyn0, pk_dyn = _dec_dynamic_fp16(measure_peak=True)
            ms_tri0, pk_tri, st_pk_only, st_pk_ws = _dec_packed("triton", measure_peak=True)
            leak_b = abs(st_pk_only["sum_alloc_delta_b"] - pers_pk)
            assert leak_b <= 128 * 1024 * 1024, f"LEAK IN PACKED ARM on {mid}: st_pk_only={st_pk_only['sum_alloc_delta_b']} vs pers_pk={pers_pk}"
            ms_eag0, pk_eag, _, _ = _dec_packed("eager", measure_peak=True)
            try: pk_full = _dec_full_unpack()
            except Exception as e_ab: pk_full = {"status": "OOM_OR_ERR", "error": str(e_ab)[:120]}; _clean_gpu(use_gpus)

            out_c["fp16_native"] = {
                "persistent_storage_b": pers_nat, "logical_kv_b": log_nat,
                "prefill_peak": pk_pre, "steady_post_prefill": steady_pre,
                "decode_peak": pk_dyn, "decode_peak_static": pk_stat,
                "first_decode_ms_dynamic": round(ms_dyn0, 3), "first_decode_ms_static": round(ms_stat0, 3),
            }
            out_c["packed_kivi"] = {
                "persistent_storage_b": pers_pk, "analytical_bytes": ana_tot,
                "exact_storage_match_analytical": bool(pers_pk == ana_tot),
                "leak_check_delta_b": int(leak_b),
                "triton_available": bool(kern_ok), "triton_used_k": bool(tri_k), "triton_used_v": bool(tri_v),
                "workspace_1layer_bytes": ws_bytes,
                "steady_post_pack_net_b": st_pk_only["sum_alloc_delta_b"],
                "steady_post_pack_plus_ws_b": st_pk_ws["sum_alloc_delta_b"],
                "decode_peak_triton_net_b": pk_tri["sum_peak_delta_b"],
                "decode_peak_eager_net_b": pk_eag["sum_peak_delta_b"],
                "decode_peak_triton_raw": pk_tri, "decode_peak_eager_raw": pk_eag,
                "full_unpack_ablation_peak": pk_full,
                "compression_storage_x": round(pers_nat / max(1, pers_pk), 4),
                "compression_storage_logical_x": round(log_nat / max(1, pers_pk), 4),
                "compression_decode_peak_x": round(pk_dyn["sum_peak_delta_b"] / max(1, pk_tri["sum_peak_delta_b"]), 4),
                "compression_decode_peak_vs_static_x": round(pk_stat["sum_peak_delta_b"] / max(1, pk_tri["sum_peak_delta_b"]), 4),
            }
            if timing_mode:
                nw = 10 if timing_mode == "full" else 2
                nr = 15 if timing_mode == "full" else 5
                smi_tb = _smi_stat()
                for _ in range(nw):
                    _dec_static_fp16(False); _dec_dynamic_fp16(False); _dec_packed("triton", False)
                t_st, t_dy, t_tr, t_ea = [], [], [], []
                for ri in range(nr):
                    if ri % 2 == 0:
                        t_st.append(_dec_static_fp16(False)[0]); t_tr.append(_dec_packed("triton", False)[0]); t_dy.append(_dec_dynamic_fp16(False)[0])
                    else:
                        t_tr.append(_dec_packed("triton", False)[0]); t_st.append(_dec_static_fp16(False)[0]); t_dy.append(_dec_dynamic_fp16(False)[0])
                    if ri < 5: t_ea.append(_dec_packed("eager", False)[0])
                smi_ta = _smi_stat()
                def _st(arr):
                    a = np.asarray(arr, dtype=np.float64)
                    return {"median_ms_step": round(float(np.median(a)), 3), "iqr_ms_step": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 3), "tok_per_s": round(1000.0 * bs / max(1e-6, float(np.median(a))), 2), "raw_ms_step": [round(float(x), 4) for x in arr]}
                out_c["timing"] = {"fp16_static": _st(t_st), "fp16_native": _st(t_dy), "triton_stream": _st(t_tr), "eager_stream_n5": _st(t_ea), "nvidia_smi_before": smi_tb, "nvidia_smi_after": smi_ta}
        except torch.cuda.OutOfMemoryError as ex_oom:
            out_c["status"] = "OOM_INFEASIBLE"; out_c["error"] = str(ex_oom)[:160]
        finally:
            del lc_cpu, states_cpu; _clean_gpu(use_gpus)
        return out_c

    cells = {"bs4_T4096_locked": _measure_cell(4, 4096, 32, "full", 256), "bs1_T4096": _measure_cell(1, 4096, 32, "light", 256)}
    if max_ctx >= 8192:
        cells["bs1_T8192"] = _measure_cell(1, 8192, 32, False, 256)
    del model; _clean_gpu(use_gpus)
    pk4 = cells["bs4_T4096_locked"].get("packed_kivi") or {}
    tm4 = cells["bs4_T4096_locked"].get("timing") or {}
    print(f"  [V4 DONE] {mid} bs4={cells['bs4_T4096_locked']['status']} leak_b={pk4.get('leak_check_delta_b')} storX={pk4.get('compression_storage_x')} pkStatX={pk4.get('compression_decode_peak_vs_static_x')} stat={tm4.get('fp16_static',{}).get('median_ms_step')} dyn={tm4.get('fp16_native',{}).get('median_ms_step')} tri={tm4.get('triton_stream',{}).get('median_ms_step')} eag={tm4.get('eager_stream_n5',{}).get('median_ms_step')} dt={time.time()-t0:.1f}s", flush=True)
    return {"model_id": mid, "revision": rev, "v4_systems": cells, "transformers_version": str(transformers.__version__), "triton_version": TRITON_VER, "elapsed_sec": round(time.time()-t0, 2), "status": "OK"}

SPECS = json.loads(pathlib.Path("/tmp/omri_p16_v4_specs.json").read_text("utf-8"))
for sp in SPECS:
    mid = sp["model_id"]; op = OUT_DIR / f"{_safe_name(mid)}.json"
    print(f"=== V4 START {mid} ===", flush=True)
    try:
        rep = _run_model(sp); op.write_text(json.dumps(rep), encoding="utf-8")
    except Exception as exc:
        op.write_text(json.dumps({"model_id": mid, "status": "ERROR", "error": str(exc)[:600], "traceback": traceback.format_exc()[-2000:]}), encoding="utf-8")
        print(f"[V4 ERR] {mid}: {exc}", flush=True)
    finally:
        gc.collect()
        for gi in range(torch.cuda.device_count()): torch.cuda.empty_cache()
        _purge_hf_repo_cache(mid)
print("[V4_ALL_DONE]", flush=True)
'''


def _resolve_revs(models: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in models:
        mc = dict(m)
        info = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{mc['model_id']}", headers={"User-Agent": "OMRI/1.2.1"}), timeout=20).read().decode("utf-8"))
        mc["revision"] = str(info.get("sha") or "")
        out.append(mc)
    return out


def _pack_bundle() -> str:
    b = {pf.relative_to(REPO_ROOT).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))}
    b["pyproject.toml"] = '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.2.1"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    return base64.b64encode(zlib.compress(json.dumps(b, sort_keys=True).encode("utf-8"), 9)).decode("ascii")


def _retry(label, fn, attempts=10):
    for i in range(attempts):
        try: return fn()
        except Exception as e:
            if i == attempts - 1: raise
            time.sleep(min(25.0, 4.0 * (i + 1)))


def _save_v4(bn: str, obj: Dict[str, Any]) -> None:
    V4_RAW_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK:
        atomic_write_json(V4_RAW_DIR / bn, obj)


def run_kaggle_group(tag: str, token_file: str, model_ids: List[str], b64: str) -> Dict[str, Any]:
    tp = km.CONFIG_DIR / token_file
    acct = str(json.loads(tp.read_text("utf-8")).get("username") or "")
    models = [m for m in ALL_PRIMARY_13 if m["model_id"] in model_ids]
    specs = _resolve_revs(models)
    sb64 = base64.b64encode(zlib.compress(json.dumps(specs, sort_keys=True).encode("utf-8"), 9)).decode("ascii")
    cell1 = "\n".join([
        "import base64, json, pathlib, subprocess, sys, zlib",
        f"_PKG_B64 = {b64!r}", f"_SPEC_B64 = {sb64!r}",
        "pkg = pathlib.Path('/tmp/omri_p16_v4'); pkg.mkdir(parents=True, exist_ok=True)",
        "for rel, txt in json.loads(zlib.decompress(base64.b64decode(_PKG_B64)).decode('utf-8')).items():",
        "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
        "pathlib.Path('/tmp/omri_p16_v4_specs.json').write_bytes(zlib.decompress(base64.b64decode(_SPEC_B64)))",
        f"print('[V4 SETUP OK] {tag}', flush=True)",
    ])
    code2 = REMOTE_V4_PY.replace("__OUT_DIR__", "/kaggle/working/paper16_v4")
    ipynb = json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [cell1]}, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [code2]}]})
    kslug = f"omri-p16-v4-{tag}"
    body = {"slug": f"{acct}/{kslug}", "newTitle": f"OMRI Paper16 V4 {tag}", "text": ipynb, "language": "python", "kernelType": "notebook", "isPrivate": True, "enableGpu": True, "enableTpu": False, "enableInternet": True, "machineShape": "NvidiaTeslaT4", "datasetDataSources": [], "categoryIds": [], "competitionDataSources": [], "kernelDataSources": []}
    res = _retry(f"push:{tag}", lambda: km._kaggle_rest("POST", "/api/v1/kernels/push", body=body, timeout=90, token_path=tp))
    if isinstance(res, dict) and res.get("ref"): kslug = str(res["ref"]).rstrip("/").split("/")[-1]
    print(f"[V4-KG-{tag} PUSHED] slug={kslug} models={model_ids}", flush=True)
    time.sleep(15); t0 = time.time()
    for pi in range(720):
        st = _retry(f"st:{tag}", lambda: km._kaggle_rest("GET", f"/api/v1/kernels/status?userName={acct}&kernelSlug={kslug}", timeout=60, token_path=tp))
        s_txt = str((st or {}).get("status") or "").upper()
        if pi == 0 or pi % 6 == 0 or any(x in s_txt for x in ("COMPLETE", "ERROR", "CANCEL")):
            print(f"[V4-KG-{tag} #{pi+1} {int(time.time()-t0)}s] {s_txt}", flush=True)
        if "COMPLETE" in s_txt:
            ol = _retry(f"out:{tag}", lambda: km.call_kaggle_tool("list_notebook_session_output", {"request": {"userName": acct, "hasUserName": True, "kernelSlug": kslug, "hasKernelSlug": True, "pageSize": 50, "hasPageSize": True}}, timeout=35, token_path=tp))
            got = []
            for fi in (ol or {}).get("files") or []:
                fn = str(fi.get("fileName") or fi.get("file_name") or ""); url = str(fi.get("url") or "")
                if fn.endswith(".json") and url:
                    obj = json.loads(_retry(f"dl:{fn}", lambda u=url: urllib.request.urlopen(u, timeout=90).read()).decode("utf-8"))
                    bn = pathlib.PurePosixPath(fn.replace("\\", "/")).name
                    _save_v4(bn, obj)
                    c4 = (obj.get("v4_systems") or {}).get("bs4_T4096_locked") or {}
                    pk = c4.get("packed_kivi") or {}; tm = c4.get("timing") or {}
                    got.append((bn, obj.get("status"), c4.get("status"), pk.get("leak_check_delta_b"), pk.get("compression_decode_peak_vs_static_x"), (tm.get("fp16_static") or {}).get("median_ms_step"), (tm.get("triton_stream") or {}).get("median_ms_step")))
            print(f"[V4-KG-{tag} DONE] {got}", flush=True)
            return {"group": tag, "status": "COMPLETE", "items": got}
        if "ERROR" in s_txt or "CANCEL" in s_txt:
            raise RuntimeError(f"V4-KG-{tag} ended {s_txt}")
        time.sleep(25)
    raise RuntimeError(f"V4-KG-{tag} timeout")


def run_colab_1xt4_group(token_file: str, model_ids: List[str], b64: str) -> Dict[str, Any]:
    tp = cm.CONFIG_DIR / token_file
    models = [m for m in ALL_PRIMARY_13 if m["model_id"] in model_ids]
    specs = _resolve_revs(models)
    code2 = REMOTE_V4_PY.replace("__OUT_DIR__", "/tmp/paper16_v4_out")

    def _exec(rt, sess, code, timeout=1800):
        for att in range(8):
            try:
                r = cm.call_colab_tool("execute_code", {"session": sess, "executionId": str(uuid.uuid4()), "code": code}, timeout=timeout, token_path=tp)
                err = r.get("error") or r.get("traceback") or ""
                if err: raise RuntimeError(f"Remote err: {str(err)[-1200:]}")
                return str(r.get("stdout") or ""), sess
            except Exception as exc:
                sx = str(exc)
                if "Remote err:" in sx or att == 7: raise
                if "429" in sx or "Quota exceeded" in sx or "unavailable" in sx.lower():
                    time.sleep(22.0 + 5.0 * att); continue
                so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"v4c-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
                sess = str(so.get("name") or sess); time.sleep(5.0)

    sp_l = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
    elig = [s["key"] for s in sp_l if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
    ch = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
    cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": ch}}, timeout=260, token_path=tp)
    rt = str(cr.get("name") or "")
    so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"v4c-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so.get("name") or "")
    print(f"[V4-COLAB UP] {token_file} rt={rt} models={model_ids}", flush=True)
    orphans = 0
    try:
        raw_b = zlib.decompress(base64.b64decode(b64))
        pay_b64 = base64.b64encode(zlib.compress(json.dumps({"b_json": raw_b.decode("utf-8"), "specs": specs, "run_v4": code2}).encode("utf-8"), 9)).decode("ascii")
        _, sess = _exec(rt, sess, f"import pathlib; pathlib.Path('/tmp/v4c.b64').write_text({pay_b64[:250000]!r}, encoding='ascii'); print('C0')", timeout=120)
        time.sleep(16.0)
        _, sess = _exec(rt, sess, f"open('/tmp/v4c.b64','a',encoding='ascii').write({pay_b64[250000:]!r}); import base64, json, pathlib, subprocess, sys, zlib\nsubprocess.run([sys.executable,'-m','pip','install','-q','--prefer-binary','--no-cache-dir','transformers==5.20.2'], check=True)\nd=json.loads(zlib.decompress(base64.b64decode(pathlib.Path('/tmp/v4c.b64').read_text('ascii'))).decode('utf-8'))\npkg=pathlib.Path('/tmp/omri_p16_v4'); pkg.mkdir(parents=True, exist_ok=True)\nfor rel, txt in json.loads(d['b_json']).items():\n    p=pkg/rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')\nsubprocess.run([sys.executable,'-m','pip','install','-q','--prefer-binary','--no-cache-dir','--no-deps',str(pkg)], check=True)\npathlib.Path('/tmp/omri_p16_v4_specs.json').write_text(json.dumps(d['specs']), encoding='utf-8')\npathlib.Path('/tmp/run_v4.py').write_text(d['run_v4'], encoding='utf-8')\nopen('/tmp/v4.log','w').close()\np=subprocess.Popen([sys.executable,'-u','-B','/tmp/run_v4.py'], stdout=open('/tmp/v4.log','w'), stderr=subprocess.STDOUT)\nprint('[STARTED]', p.pid)\n", timeout=360)
        for pi in range(90):
            time.sleep(45)
            st_s, sess = _exec(rt, sess, "import pathlib; t=pathlib.Path('/tmp/v4.log').read_text('utf-8', errors='replace'); print('LEN', len(t), 'DONE', '[V4_ALL_DONE]' in t); print(t[-500:])", timeout=60)
            if pi % 3 == 0 or "DONE True" in st_s:
                print(f"[V4-COLAB #{pi+1}] {st_s.strip()[:300]}", flush=True)
            if "DONE True" in st_s: break
        ls_s, sess = _exec(rt, sess, "import json, pathlib; print('__ALL__' + json.dumps({p.name: json.loads(p.read_text('utf-8')) for p in sorted(pathlib.Path('/tmp/paper16_v4_out').glob('*.json'))}) + '__END__')", timeout=120)
        all_o = json.loads(ls_s.split("__ALL__", 1)[1].split("__END__", 1)[0])
        got = []
        for fn, obj in all_o.items():
            _save_v4(fn, obj)
            c4 = (obj.get("v4_systems") or {}).get("bs4_T4096_locked") or {}
            pk = c4.get("packed_kivi") or {}; tm = c4.get("timing") or {}
            got.append((fn, obj.get("status"), c4.get("status"), pk.get("leak_check_delta_b"), pk.get("compression_decode_peak_vs_static_x"), (tm.get("fp16_static") or {}).get("median_ms_step"), (tm.get("triton_stream") or {}).get("median_ms_step")))
        print(f"[V4-COLAB DONE] {got}", flush=True)
        return {"group": "colab_1xt4", "status": "COMPLETE", "items": got}
    finally:
        try: cm.call_colab_tool("delete_runtime", {"name": rt}, timeout=60, token_path=tp)
        except Exception: pass
        try: orphans = len(cm.call_colab_tool("list_runtimes", {}, timeout=25, token_path=tp).get("runtimes") or [])
        except Exception: orphans = 0
        print(f"[V4-COLAB CLEANUP] orphans={orphans}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("colab1", "kg_g1", "kg_g2", "kg_all"), required=True)
    ap.add_argument("--colab-token", default="reserved_colab_cred.json")
    ap.add_argument("--kg-token", default="reserved_kaggle_cred.json")
    args = ap.parse_args()
    b64 = _pack_bundle()
    g_1xt4 = ["HuggingFaceTB/SmolLM3-3B", "microsoft/Phi-4-mini-instruct", "nvidia/Nemotron-Mini-4B-Instruct", "stabilityai/stablelm-zephyr-3b"]
    g_2xt4_1 = ["allenai/OLMo-2-1124-7B-Instruct", "deepseek-ai/deepseek-llm-7b-chat", "zai-org/GLM-4-9B-0414", "unsloth/mistral-7b-instruct-v0.3"]
    g_2xt4_2 = ["tiiuae/Falcon3-7B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct", "Qwen/Qwen3-8B", "01-ai/Yi-1.5-9B-Chat", "ibm-granite/granite-3.1-8b-instruct"]
    if args.mode == "colab1":
        run_colab_1xt4_group(args.colab_cred, g_1xt4, b64)
    elif args.mode == "kg_g1":
        run_kaggle_group("g1", args.kg_token, g_2xt4_1, b64)
    elif args.mode == "kg_g2":
        run_kaggle_group("g2", args.kg_token, g_2xt4_2, b64)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(run_kaggle_group, "g1", args.kg_token, g_2xt4_1, b64)
            f2 = ex.submit(run_kaggle_group, "g2", args.kg_token, g_2xt4_2, b64)
            print("[KG_ALL DONE]", [f1.result(), f2.result()], flush=True)


if __name__ == "__main__":
    main()

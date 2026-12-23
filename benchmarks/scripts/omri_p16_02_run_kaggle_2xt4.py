#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p16_02_run_kaggle_2xt4.py`

Confirmatory `2x Tesla T4 (sm_75, native FP16 Tensor Cores)` Kaggle Fleet Runner for
**OMRI v1.2.1 / Preprint #16 (`OMRI-KVCACHE-PACKED-INT4`)** — 18 models across 4 shards:
  - 14 primary `G_kv` full-KV GQA/MHA models (4 single-GPU `1xT4` + 10 dual-GPU `2xT4`)
  - 3 SWA controls (`gemma-2-9b-it`, `starcoder2-7b`, `gemma-3-4b-it`)
  - 1 zero-KV engineering no-op control (`mamba2-2.7b-hf`)
Implements the Design-Consilium-approved protocol verbatim:
  - Native `FP16 + SDPA` deployment baseline on `sm_75` (NO emulated BF16 strawman!)
  - Real `uint8` (`2 x 4-bit` nibbles/byte) `PackedInt4LayerState` + `@triton.jit` fused unpack
    layer-streaming engine (reusing 1 single FP16 workspace tensor per GPU, bitwise-verified!)
  - Full 4-way memory decomposition (persistent deduplicated storage, steady allocated delta,
    transient decode peak delta, reserved + inactive_split_bytes) + full-unpack & eager ablations
  - Synchronized host wall-clock 32-token decode timing (`10` warmup, `15` interleaved `ABAB`
    repeats, `nvidia-smi` temp/clocks/power logged!)
  - `H2` quality-at-matched-physical-bytes (`PackedInt4_KIVI` vs byte-matched `H2O` FP16
    charging payload + metadata + residual + index bytes honestly; `KL(P_fp16 || Q_arm)` in FP64!)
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
import zlib
from typing import Any, Dict, List, Optional

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kaggle_cloud_mcp as km  # noqa: E402
from omri.config import atomic_write_json  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper16_shards"
LOCK = threading.Lock()

SHARDS: List[Dict[str, Any]] = [
    {
        "shard_id": "s1",
        "token_file": "reserved_kaggle_cred.json",
        "models": [
            {"model_id": "AntonV/mamba2-2.7b-hf", "family_id": "mamba2_0kv", "group": "zero_kv_control", "gpu_tier": "1xT4", "max_ctx": 4096},
            {"model_id": "nvidia/Nemotron-Mini-4B-Instruct", "family_id": "nemotron4", "group": "primary_G_kv", "gpu_tier": "1xT4", "max_ctx": 4096},
            {"model_id": "stabilityai/stablelm-zephyr-3b", "family_id": "stablelm3", "group": "primary_G_kv", "gpu_tier": "1xT4", "max_ctx": 4096},
        ],
    },
    {
        "shard_id": "s2",
        "token_file": "reserved_kaggle_cred.json",
        "models": [
            {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4", "group": "primary_G_kv", "gpu_tier": "1xT4", "max_ctx": 131072},
            {"model_id": "HuggingFaceTB/SmolLM3-3B", "family_id": "smollm3", "group": "primary_G_kv", "gpu_tier": "1xT4", "max_ctx": 65536},
            {"model_id": "unsloth/Meta-Llama-3.1-8B-Instruct", "family_id": "llama31", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 131072},
            {"model_id": "tiiuae/Falcon3-7B-Instruct", "family_id": "falcon3", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 32768},
            {"model_id": "unsloth/gemma-3-4b-it", "family_id": "gemma3_swa", "group": "swa_control", "gpu_tier": "1xT4", "max_ctx": 131072, "swa": 1024},
        ],
    },
    {
        "shard_id": "s3",
        "token_file": "reserved_kaggle_cred.json",
        "models": [
            {"model_id": "Qwen/Qwen3-8B", "family_id": "qwen3", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 40960},
            {"model_id": "01-ai/Yi-1.5-9B-Chat", "family_id": "yi15", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 4096},
            {"model_id": "ibm-granite/granite-3.1-8b-instruct", "family_id": "granite3_kv", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 131072},
            {"model_id": "zai-org/GLM-4-9B-0414", "family_id": "glm4", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 32768},
            {"model_id": "bigcode/starcoder2-7b", "family_id": "starcoder2_swa", "group": "swa_control", "gpu_tier": "2xT4", "max_ctx": 16384, "swa": 4096},
        ],
    },
    {
        "shard_id": "s4",
        "token_file": "reserved_kaggle_cred.json",
        "models": [
            {"model_id": "allenai/OLMo-2-1124-7B-Instruct", "family_id": "olmo2", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 4096},
            {"model_id": "deepseek-ai/deepseek-llm-7b-chat", "family_id": "deepseek_mha", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 4096},
            {"model_id": "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct", "family_id": "exaone35", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 32768},
            {"model_id": "unsloth/mistral-7b-instruct-v0.3", "family_id": "mistral", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 32768},
            {"model_id": "unsloth/gemma-2-9b-it", "family_id": "gemma2_swa", "group": "swa_control", "gpu_tier": "2xT4", "max_ctx": 8192, "swa": 4096},
        ],
    },
]

REMOTE_RUNNER_PY = r'''
import copy, gc, inspect, json, math, os, pathlib, re, shutil, subprocess, sys, time, traceback
from types import SimpleNamespace
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(20261230)

OUT_DIR = pathlib.Path("/kaggle/working/paper16_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)

from omri.core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.instruments.evict_retention_mri import compute_eviction_keep_with_provenance
from omri.instruments.kv_competent_mri import build_kv_competent_items
from omri.instruments.kv_fracture_mri import decompose_kv_fracture_subspace_kl
from omri.instruments.kv_packed_int4_mri import (
    PackedInt4LayerState,
    compute_packed_int4_analytical_bytes,
    deduplicated_storage_nbytes,
    fake_qdq_from_pack_params,
    get_triton_unpack_kernel,
    verify_packed_int4_roundtrip_boundaries,
)

try:
    import triton
    TRITON_VER = str(triton.__version__)
except Exception:
    TRITON_VER = "NONE"

print(f"[ENV] torch={torch.__version__} cuda={torch.version.cuda} triton={TRITON_VER} transformers={transformers.__version__} gpus={torch.cuda.device_count()}", flush=True)

# 0. Pre-flight CUDA + Triton bit-exact boundary verification on ALL GPUs (including cuda:1!)
for _gi in range(torch.cuda.device_count()):
    _RT_CHECK = verify_packed_int4_roundtrip_boundaries(
        lengths=(31, 32, 33, 4095, 4096, 4097), head_dim=128, group_size=32, residual_len=32,
        device=f"cuda:{_gi}", dtype_name="float16", check_triton=(get_triton_unpack_kernel() is not None),
    )
    assert _RT_CHECK["all_passed"], f"FATAL CUDA:{_gi}/Triton roundtrip failed: {_RT_CHECK}"
print(f"[ROUNDTRIP-CUDA-OK] {torch.cuda.device_count()} GPU(s) x 12 boundary cells (31..4097, KIVI+Q10, unclamped x_min) bit_exact=True", flush=True)

def _smi_stat():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,temperature.gpu,clocks.sm,clocks.mem,power.draw", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip().splitlines()
    except Exception:
        return []

def _safe_name(mid):
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", mid)

def _purge_hf_repo_cache(mid):
    try:
        hub = pathlib.Path(os.environ.get("HF_HOME", str(pathlib.Path.home() / ".cache" / "huggingface"))) / "hub"
        tag = "models--" + mid.replace("/", "--")
        for p in hub.glob(tag + "*"):
            shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass

def _sync_all(n_gpus):
    for gi in range(n_gpus):
        torch.cuda.synchronize(gi)

def _mem_snap(base_alloc, n_gpus):
    per = []
    tot_alloc = tot_peak = tot_res = tot_inact = 0
    for gi in range(n_gpus):
        ms = torch.cuda.memory_stats(gi)
        cur = int(ms["allocated_bytes.all.current"])
        pk = int(ms["allocated_bytes.all.peak"])
        res = int(ms["reserved_bytes.all.current"])
        inact = int(ms.get("inactive_split_bytes.all.current", 0))
        b = int(base_alloc[gi])
        per.append({"gpu": gi, "alloc_delta_b": cur - b, "peak_delta_b": pk - b, "reserved_b": res, "inactive_split_b": inact})
        tot_alloc += (cur - b); tot_peak += (pk - b); tot_res += res; tot_inact += inact
    return {"per_gpu": per, "sum_alloc_delta_b": tot_alloc, "sum_peak_delta_b": tot_peak, "sum_reserved_b": tot_res, "sum_inactive_split_b": tot_inact}

def _reset_peaks(n_gpus):
    _sync_all(n_gpus)
    for gi in range(n_gpus):
        torch.cuda.reset_peak_memory_stats(gi)

# Custom attention hooks: (1) Q-blocked H2O scorer, (2) PackedInt4 layer-streaming unpack!
_ORIG_SDPA = ALL_ATTENTION_FUNCTIONS.get("sdpa")
_ORIG_EAGER = ALL_ATTENTION_FUNCTIONS.get("eager")
if _ORIG_EAGER is None:
    def _ORIG_EAGER(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        n_r = int(query.shape[1]) // int(key.shape[1])
        kk = key.repeat_interleave(n_r, dim=1) if n_r > 1 else key
        vv = value.repeat_interleave(n_r, dim=1) if n_r > 1 else value
        sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
        w = torch.matmul(query, kk.transpose(-1, -2)) * sc
        sc_c = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P16["cfg_softcap"]
        if sc_c is not None and float(sc_c) > 0.0:
            w = float(sc_c) * torch.tanh(w / float(sc_c))
        if attention_mask is not None:
            w = w + attention_mask[:, :, :, :w.shape[-1]]
        w = torch.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(w, vv).transpose(1, 2).contiguous(), w

_P16 = {
    "mode": "native",  # "native" | "score_h2o" | "packed_stream"
    "engine": "triton",
    "states": {},
    "ws_k": {},
    "ws_v": {},
    "h2o_scores": {},
    "cfg_softcap": None,
    "cfg_swa": None,
    "layer_types": None,
    "n_seen": 0,
    "q_block": 128,
}

def _p16_attn_dispatch(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", _P16["n_seen"]))
    mode = _P16["mode"]
    if mode == "packed_stream":
        st = _P16["states"].get(li_m)
        if st is not None:
            dev_idx = query.device.index or 0
            ku, vu = st.materialize(engine=_P16["engine"], k_buf=_P16["ws_k"].get(dev_idx), v_buf=_P16["ws_v"].get(dev_idx))
            t_q_p, t_k_p = int(query.shape[-2]), int(ku.shape[-2])
            if (attention_mask is None and t_q_p < t_k_p) or (attention_mask is not None and int(attention_mask.shape[-1]) != t_k_p):
                dt_p, dev_p = query.dtype, query.device
                neg_p = torch.finfo(dt_p).min
                qp_p = torch.arange(t_k_p - t_q_p, t_k_p, device=dev_p).unsqueeze(1)
                ki_p = torch.arange(t_k_p, device=dev_p).unsqueeze(0)
                bad_p = ki_p > qp_p
                swa_p = getattr(module, "sliding_window", None)
                if swa_p is None and _P16["cfg_swa"] is not None:
                    if bool(getattr(module, "is_sliding", False)) or (_P16["layer_types"] and li_m < len(_P16["layer_types"]) and _P16["layer_types"][li_m] == "sliding_attention"):
                        swa_p = int(_P16["cfg_swa"])
                if swa_p is not None and int(swa_p) > 0:
                    bad_p = bad_p | ((qp_p - ki_p) >= int(swa_p))
                attention_mask = torch.zeros((1, 1, t_q_p, t_k_p), dtype=dt_p, device=dev_p).masked_fill(bad_p.unsqueeze(0).unsqueeze(0), neg_p)
            # Use native SDPA (or eager if softcap) with unpacked 1-layer workspace!
            if _P16["cfg_softcap"] is not None:
                return _ORIG_EAGER(module, query, ku, vu, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
            return _ORIG_SDPA(module, query, ku, vu, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    if mode == "score_h2o":
        t_k = int(key.shape[-2]); t_q = int(query.shape[-2]); d = int(query.shape[-1])
        h_q = int(query.shape[1]); h_kv = int(key.shape[1])
        eff_scale = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(d))))
        sc_val = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P16["cfg_softcap"]
        swa_l = getattr(module, "sliding_window", None)
        if swa_l is None and _P16["cfg_swa"] is not None:
            if bool(getattr(module, "is_sliding", False)):
                swa_l = int(_P16["cfg_swa"])
            elif _P16["layer_types"] and li_m < len(_P16["layer_types"]) and _P16["layer_types"][li_m] == "sliding_attention":
                swa_l = int(_P16["cfg_swa"])
        dev = query.device; orig_dt = query.dtype; n_rep = h_q // h_kv
        k_fp = key[0].float(); v_fp = value[0].float()
        if n_rep > 1:
            k_fp = k_fp.repeat_interleave(n_rep, dim=0); v_fp = v_fp.repeat_interleave(n_rep, dim=0)
        k_t = k_fp.transpose(-1, -2).contiguous()
        h2o_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
        k_idx = torch.arange(t_k, device=dev).unsqueeze(0)
        off_qk = t_k - t_q
        blk = max(1, int(_P16["q_block"]))
        out_chunks = []
        for q0 in range(0, t_q, blk):
            q1 = min(t_q, q0 + blk)
            logits = torch.matmul(query[0, :, q0:q1, :].float(), k_t) * eff_scale
            if sc_val is not None and float(sc_val) > 0.0:
                sf = float(sc_val); logits = sf * torch.tanh(logits / sf)
            q_pos = torch.arange(q0 + off_qk, q1 + off_qk, device=dev).unsqueeze(1)
            mask = k_idx > q_pos
            if swa_l is not None and int(swa_l) > 0:
                mask = mask | ((q_pos - k_idx) >= int(swa_l))
            logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))
            probs = torch.nan_to_num(torch.softmax(logits, dim=-1), nan=0.0, posinf=0.0, neginf=0.0)
            h2o_acc = h2o_acc + probs.sum(dim=(0, 1))
            out_chunks.append(torch.matmul(probs, v_fp).to(dtype=orig_dt))
        sc_np = h2o_acc.detach().cpu().numpy().astype(np.float64)
        _P16["h2o_scores"][li_m] = sc_np
        _P16.setdefault("h2o_seq_list", []).append((li_m, sc_np))
        _P16["n_seen"] += 1
        return torch.cat(out_chunks, dim=1).transpose(0, 1).unsqueeze(0).contiguous(), None
    t_k_n = int(key.shape[-2]); t_q_n = int(query.shape[-2])
    if (attention_mask is not None and int(attention_mask.shape[-1]) != t_k_n) or (attention_mask is None and t_q_n < t_k_n):
        dt_n, dev_n = query.dtype, query.device
        neg_n = torch.finfo(dt_n).min
        qp_n = torch.arange(t_k_n - t_q_n, t_k_n, device=dev_n).unsqueeze(1)
        ki_n = torch.arange(t_k_n, device=dev_n).unsqueeze(0)
        bad_n = ki_n > qp_n
        swa_n = getattr(module, "sliding_window", None)
        if swa_n is None and _P16["cfg_swa"] is not None:
            if bool(getattr(module, "is_sliding", False)) or (_P16["layer_types"] and li_m < len(_P16["layer_types"]) and _P16["layer_types"][li_m] == "sliding_attention"):
                swa_n = int(_P16["cfg_swa"])
        if swa_n is not None and int(swa_n) > 0:
            bad_n = bad_n | ((qp_n - ki_n) >= int(swa_n))
        attention_mask = torch.zeros((1, 1, t_q_n, t_k_n), dtype=dt_n, device=dev_n).masked_fill(bad_n.unsqueeze(0).unsqueeze(0), neg_n)
    if _P16["cfg_softcap"] is not None:
        return _ORIG_EAGER(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    return _ORIG_SDPA(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

_MASK_FNS_REF = None
try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as _MASK_FNS_REF
    _MASK_FNS_REF["omri_p16_stream"] = _MASK_FNS_REF["sdpa"]
except Exception:
    pass
try:
    ALL_ATTENTION_FUNCTIONS.register("omri_p16_stream", _p16_attn_dispatch)
except Exception:
    ALL_ATTENTION_FUNCTIONS["omri_p16_stream"] = _p16_attn_dispatch

class _StreamingProxyCache(DynamicCache):
    """Minimal DynamicCache adapter that routes appended 1-token K/V directly into PackedInt4LayerState (0 dense shadow!)."""
    def __init__(self, states_map, max_seq_len_map):
        super().__init__()
        self._states = states_map
        self._seq_lens = max_seq_len_map
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        st = self._states[layer_idx]
        st.append(key_states, value_states)
        self._seq_lens[layer_idx] = st.seq_len
        return key_states, value_states
    def get_seq_length(self, layer_idx=0):
        return int(self._seq_lens.get(layer_idx, 0))
    def get_max_cache_shape(self, layer_idx=0):
        return None
    def __len__(self):
        return len(self._seq_lens)

def _set_attn_impl(model, impl_name):
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(impl_name); return
        except Exception: pass
    model.config._attn_implementation = impl_name
    if hasattr(model.config, "text_config"):
        model.config.text_config._attn_implementation = impl_name
    for sm in model.modules():
        sc = getattr(sm, "config", None)
        if sc is not None and hasattr(sc, "_attn_implementation"):
            sc._attn_implementation = impl_name

def _run_model(spec):
    mid = spec["model_id"]; fid = spec["family_id"]; grp = spec["group"]
    rev = str(spec["revision"]); max_ctx = int(spec["max_ctx"]); tier = spec["gpu_tier"]
    t0 = time.time()
    raw_cfg = AutoConfig.from_pretrained(mid, revision=rev, trust_remote_code=False)
    arch0 = (getattr(raw_cfg, "architectures", None) or [""])[0]
    cfg = getattr(raw_cfg, "text_config", raw_cfg)
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False)
    n_avail = max(1, torch.cuda.device_count())
    use_gpus = 1 if (tier == "1xT4" or n_avail == 1) else 2
    is_mamba = (str(getattr(cfg, "model_type", "")).lower() == "mamba2")
    softcap_cfg = getattr(cfg, "attn_logit_softcapping", None)
    swa_cfg = getattr(cfg, "sliding_window", None)
    native_impl = "eager" if (softcap_cfg is not None and float(softcap_cfg) > 0.0) else "sdpa"
    load_kw = dict(revision=rev, trust_remote_code=False, low_cpu_mem_usage=True)
    if use_gpus == 2:
        load_kw["device_map"] = "auto"; load_kw["max_memory"] = {0: "11.5GiB", 1: "11.5GiB"}
    def _load(cls_o, dt):
        for dk in ({"dtype": dt}, {"torch_dtype": dt}):
            try:
                return cls_o.from_pretrained(mid, attn_implementation=native_impl, **dk, **load_kw)
            except ValueError:
                return cls_o.from_pretrained(mid, **dk, **load_kw)
            except TypeError:
                continue
        raise RuntimeError(f"Failed loading {mid}")
    if arch0 == "Gemma3ForConditionalGeneration":
        from transformers import Gemma3ForConditionalGeneration
        model = _load(Gemma3ForConditionalGeneration, torch.float16)
    elif is_mamba:
        try: model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float16, **load_kw)
        except TypeError: model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16, **load_kw)
    else:
        model = _load(AutoModelForCausalLM, torch.float16)
    if use_gpus == 1:
        model = model.to(torch.device("cuda:0"))
    model.eval()
    n_meta = sum(1 for p in model.parameters() if getattr(p, "is_meta", False))
    assert n_meta == 0, f"Meta device offload detected on {mid}: n_meta={n_meta}"
    input_dev = next(model.parameters()).device
    tot_params = int(sum(p.numel() for p in model.parameters()))
    n_lay = int(getattr(cfg, "num_hidden_layers", 0))
    ltypes = getattr(cfg, "layer_types", None)
    _P16["cfg_softcap"] = float(softcap_cfg) if (softcap_cfg is not None and float(softcap_cfg) > 0.0) else None
    _P16["cfg_swa"] = int(swa_cfg) if (swa_cfg is not None and int(swa_cfg) > 0) else None
    _P16["layer_types"] = list(ltypes) if isinstance(ltypes, (list, tuple)) else None
    if _MASK_FNS_REF is not None:
        _mk_key = "eager" if native_impl == "eager" else "sdpa"
        if _mk_key in _MASK_FNS_REF:
            _MASK_FNS_REF["omri_p16_stream"] = _MASK_FNS_REF[_mk_key]
    print(f"  [LOAD] {mid} ({tier}, use_gpus={use_gpus}, dtype=fp16, native_impl={native_impl}, params={tot_params:,})", flush=True)

    # Zero-KV control (mamba2-2.7b-hf)
    if is_mamba:
        inferred = infer_configured_attention_layer_indices(raw_cfg, model)
        assert inferred == [], f"mamba2 linear fix failed: {inferred}"
        gc.collect(); torch.cuda.empty_cache(); _sync_all(use_gpus)
        ids = torch.randint(10, min(500, int(getattr(cfg, "vocab_size", 5000))), (1, 512), device=input_dev)
        with torch.no_grad():
            z1 = model(ids, use_cache=True).logits[0, -1].float().cpu().numpy()
            z2 = model(ids, use_cache=True).logits[0, -1].float().cpu().numpy()
        noop_diff = float(np.max(np.abs(z1 - z2))) if (np.all(np.isfinite(z1)) and np.all(np.isfinite(z2))) else float("nan")
        del model; gc.collect(); torch.cuda.empty_cache()
        return {"model_id": mid, "family_id": fid, "group": grp, "gpu_tier": tier, "revision": rev, "transformers_version": str(transformers.__version__), "triton_version": TRITON_VER, "triton_available": bool(get_triton_unpack_kernel() is not None), "inferred_attn_layer_count": 0, "linear_exclusion_ok": True, "max_noop_diff": noop_diff, "fp16_finite_ok": bool(np.all(np.isfinite(z1))), "elapsed_sec": round(time.time() - t0, 2), "status": "OK"}

    # Capture steady weights-only baseline across used GPUs
    gc.collect()
    for gi in range(use_gpus):
        torch.cuda.empty_cache()
    _sync_all(use_gpus)
    base_alloc = [int(torch.cuda.memory_stats(gi)["allocated_bytes.all.current"]) for gi in range(use_gpus)]
    smi_before = _smi_stat()

    vocab_sz = int(getattr(cfg, "vocab_size", 32000))
    fwd_params = inspect.signature(model.forward).parameters
    has_ltk = "logits_to_keep" in fwd_params
    has_pos = "position_ids" in fwd_params
    has_cpos = "cache_position" in fwd_params

    # Helper: measure systems cell (ZERO dual-residency! CPU snapshots separate native vs packed strictly!)
    def _clone_state_to_dev(st0, dev_obj):
        stc = object.__new__(PackedInt4LayerState)
        stc.axis_k = st0.axis_k; stc.axis_v = st0.axis_v
        stc.group_size = st0.group_size; stc.residual_len = st0.residual_len
        stc.t_quant = st0.t_quant; stc.seq_len = st0.seq_len
        stc.k_packs = [{"axis": p["axis"], "data": {**p["data"], "packed": p["data"]["packed"].to(dev_obj), "scale": p["data"]["scale"].to(dev_obj), "zp": p["data"]["zp"].to(dev_obj)}} for p in st0.k_packs]
        stc.v_packs = [{"axis": p["axis"], "data": {**p["data"], "packed": p["data"]["packed"].to(dev_obj), "scale": p["data"]["scale"].to(dev_obj), "zp": p["data"]["zp"].to(dev_obj)}} for p in st0.v_packs]
        stc.k_res = st0.k_res.to(dev_obj).clone()
        stc.v_res = st0.v_res.to(dev_obj).clone()
        return stc

    def _measure_systems_cell(bs, T_pref, n_dec=32, do_timing=True):
        out_c = {"bs": bs, "T": T_pref, "n_dec": n_dec, "status": "OK"}
        ids_p = torch.randint(10, min(1000, vocab_sz - 1), (bs, T_pref), dtype=torch.long, device=input_dev)
        ids_dec = torch.randint(10, min(1000, vocab_sz - 1), (bs, n_dec), dtype=torch.long, device=input_dev)

        def _clean_gpu():
            gc.collect()
            for gi in range(use_gpus):
                torch.cuda.empty_cache()
            _sync_all(use_gpus)

        def _prefill_fp16_to_cpu():
            _clean_gpu(); _reset_peaks(use_gpus)
            _P16["mode"] = "native"; _set_attn_impl(model, native_impl)
            base_m = getattr(model, "model", None)
            if base_m is None and hasattr(model, "language_model"):
                base_m = model.language_model
            with torch.no_grad():
                if base_m is not None:
                    o = base_m(input_ids=ids_p, use_cache=True)
                else:
                    kw = {"use_cache": True}
                    if has_ltk: kw["logits_to_keep"] = 1
                    o = model(ids_p, **kw)
            _sync_all(use_gpus)
            pk_pre = _mem_snap(base_alloc, use_gpus)
            steady_pre = _mem_snap(base_alloc, use_gpus)
            pkv = o.past_key_values; del o
            insp = inspect_past_key_values(pkv, config=cfg, model=model, strict=False)
            ts = [e.keys for e in insp.attention_layers] + [e.values for e in insp.attention_layers]
            pers_b = deduplicated_storage_nbytes(ts)
            lc_cpu = [(e.model_layer_idx, e.keys.detach().cpu().contiguous(), e.values.detach().cpu().contiguous(), e.keys.device) for e in insp.attention_layers]
            del ts, insp, pkv
            _clean_gpu()
            return lc_cpu, pers_b, pk_pre, steady_pre

        def _build_packed_cpu(lc_cpu, ak="per_channel", av="per_token"):
            states_cpu = {}
            state_devs = {}
            ana_tot = 0
            pers_gpu_exact = 0
            ws_shapes = {}
            tri_used_k = True; tri_used_v = True
            kern_ok = (get_triton_unpack_kernel() is not None)
            for li, kc, vc, dv in lc_cpu:
                k_g = kc.to(dv); v_g = vc.to(dv)
                st_g = PackedInt4LayerState(k_g, v_g, axis_k=ak, axis_v=av, group_size=32, residual_len=32)
                pers_gpu_exact += int(st_g.persistent_nbytes())
                for kp in st_g.k_packs:
                    if (not kern_ok) or (int(kp["data"]["orig_last_dim"]) % 32 != 0):
                        tri_used_k = False
                for vp in st_g.v_packs:
                    if (not kern_ok) or (int(vp["data"]["orig_last_dim"]) % 32 != 0):
                        tri_used_v = False
                bud = compute_packed_int4_analytical_bytes(bs, int(k_g.shape[1]), int(k_g.shape[-2]), int(k_g.shape[-1]), 32, 32, 2, ak, av)
                ana_tot += int(bud["packed_total_bytes"])
                d_i = dv.index or 0
                cur_w = ws_shapes.get(d_i)
                cand_w = (bs, int(k_g.shape[1]), int(k_g.shape[-2]) + n_dec, int(k_g.shape[-1]), k_g.dtype, dv)
                if cur_w is None or (cand_w[1] * cand_w[2] * cand_w[3] > cur_w[1] * cur_w[2] * cur_w[3]):
                    ws_shapes[d_i] = cand_w
                states_cpu[li] = _clone_state_to_dev(st_g, torch.device("cpu"))
                state_devs[li] = dv
                del k_g, v_g, st_g
            _clean_gpu()
            return states_cpu, state_devs, pers_gpu_exact, ana_tot, ws_shapes, tri_used_k, tri_used_v

        def _decode_fp16_once(lc_cpu, measure_peak=False):
            _clean_gpu()
            if measure_peak:
                _reset_peaks(use_gpus)
            _P16["mode"] = "native"; _set_attn_impl(model, "omri_p16_stream" if swa_cfg is not None else native_impl)
            dc = DynamicCache()
            for li, kc, vc, dv in lc_cpu:
                dc.update(kc.to(dv, non_blocking=False).clone(), vc.to(dv, non_blocking=False).clone(), li)
            _sync_all(use_gpus)
            t_a = time.perf_counter()
            try:
                with torch.no_grad():
                    for step in range(n_dec):
                        kw = {"use_cache": True}
                        if has_ltk: kw["logits_to_keep"] = 1
                        if has_cpos: kw["cache_position"] = torch.tensor([T_pref + step], dtype=torch.long, device=input_dev)
                        if has_pos: kw["position_ids"] = torch.tensor([[T_pref + step]], dtype=torch.long, device=input_dev).expand(bs, 1)
                        call_model_with_cache(model, ids_dec[:, step:step+1], dc, **kw)
                _sync_all(use_gpus)
                ms_per_step = (time.perf_counter() - t_a) * 1000.0 / n_dec
                pk = _mem_snap(base_alloc, use_gpus) if measure_peak else None
            finally:
                if swa_cfg is not None:
                    _set_attn_impl(model, native_impl)
            del dc
            _clean_gpu()
            return ms_per_step, pk

        def _decode_packed_once(states_cpu, state_devs, ws_shapes, engine, measure_peak=False):
            _clean_gpu()
            if measure_peak:
                _reset_peaks(use_gpus)
            st_g = {}
            seq_m = {}
            for li, st0 in states_cpu.items():
                stc = _clone_state_to_dev(st0, state_devs[li])
                st_g[li] = stc; seq_m[li] = stc.seq_len
            steady_pk_only = _mem_snap(base_alloc, use_gpus) if measure_peak else None
            ws_k = {di: torch.empty(sh[:4], dtype=sh[4], device=sh[5]) for di, sh in ws_shapes.items()}
            ws_v = {di: torch.empty(sh[:4], dtype=sh[4], device=sh[5]) for di, sh in ws_shapes.items()}
            steady_pk_ws = _mem_snap(base_alloc, use_gpus) if measure_peak else None
            _P16["mode"] = "packed_stream"; _P16["engine"] = engine
            _P16["states"] = st_g; _P16["ws_k"] = ws_k; _P16["ws_v"] = ws_v; _P16["n_seen"] = 0
            _set_attn_impl(model, "omri_p16_stream")
            pc = _StreamingProxyCache(st_g, seq_m)
            _sync_all(use_gpus)
            t_a = time.perf_counter()
            try:
                with torch.no_grad():
                    for step in range(n_dec):
                        kw = {"use_cache": True}
                        if has_ltk: kw["logits_to_keep"] = 1
                        if has_cpos: kw["cache_position"] = torch.tensor([T_pref + step], dtype=torch.long, device=input_dev)
                        if has_pos: kw["position_ids"] = torch.tensor([[T_pref + step]], dtype=torch.long, device=input_dev).expand(bs, 1)
                        call_model_with_cache(model, ids_dec[:, step:step+1], pc, **kw)
                _sync_all(use_gpus)
                ms_per_step = (time.perf_counter() - t_a) * 1000.0 / n_dec
                pk = _mem_snap(base_alloc, use_gpus) if measure_peak else None
            finally:
                _P16["mode"] = "native"; _P16["states"] = {}; _P16["ws_k"] = {}; _P16["ws_v"] = {}
                _set_attn_impl(model, native_impl)
            del pc, st_g, ws_k, ws_v
            _clean_gpu()
            return ms_per_step, pk, steady_pk_only, steady_pk_ws

        def _decode_full_unpack_ablation(states_cpu, state_devs):
            _clean_gpu(); _reset_peaks(use_gpus)
            _P16["mode"] = "native"; _set_attn_impl(model, native_impl)
            dc = DynamicCache()
            for li, st0 in states_cpu.items():
                sg = _clone_state_to_dev(st0, state_devs[li])
                ku, vu = sg.materialize(engine="triton")
                dc.update(ku, vu, li)
                del sg
            with torch.no_grad():
                for step in range(min(2, n_dec)):
                    kw = {"use_cache": True}
                    if has_ltk: kw["logits_to_keep"] = 1
                    if has_cpos: kw["cache_position"] = torch.tensor([T_pref + step], dtype=torch.long, device=input_dev)
                    if has_pos: kw["position_ids"] = torch.tensor([[T_pref + step]], dtype=torch.long, device=input_dev).expand(bs, 1)
                    call_model_with_cache(model, ids_dec[:, step:step+1], dc, **kw)
            _sync_all(use_gpus)
            pk = _mem_snap(base_alloc, use_gpus)
            del dc; _clean_gpu()
            return pk

        lc_cpu = None; states_cpu = None
        try:
            # 1. Native FP16 prefill + single-arm decode peak (0 dual residency!)
            lc_cpu, pers_nat, pre_pk_nat, steady_nat = _prefill_fp16_to_cpu()
            ms_nat_pk, dec_pk_nat = _decode_fp16_once(lc_cpu, measure_peak=True)
            out_c["fp16_native"] = {
                "persistent_storage_b": pers_nat,
                "prefill_peak": pre_pk_nat,
                "steady_post_prefill": steady_nat,
                "decode_peak": dec_pk_nat,
                "first_decode_ms_per_step": round(ms_nat_pk, 3),
            }

            # 2. Build REAL PackedInt4 layer-by-layer (0 dual residency!), then single-arm decode peaks!
            states_cpu, state_devs, pers_pk, ana_pk, ws_shapes, tri_k, tri_v = _build_packed_cpu(lc_cpu)
            ws_bytes = sum(sh[0]*sh[1]*sh[2]*sh[3]*2*2 for sh in ws_shapes.values())
            ms_tri_pk, dec_pk_tri, steady_pk_only, steady_pk_ws = _decode_packed_once(states_cpu, state_devs, ws_shapes, "triton", measure_peak=True)
            ms_eag_pk, dec_pk_eag, _, _ = _decode_packed_once(states_cpu, state_devs, ws_shapes, "eager", measure_peak=True)
            try:
                pk_full_ab = _decode_full_unpack_ablation(states_cpu, state_devs)
            except Exception as e_ab:
                pk_full_ab = {"status": "OOM_OR_ERR", "error": str(e_ab)[:120]}
                _clean_gpu()

            out_c["packed_kivi"] = {
                "persistent_storage_b": pers_pk,
                "analytical_bytes": ana_pk,
                "exact_storage_match_analytical": bool(pers_pk == ana_pk),
                "triton_available": bool(get_triton_unpack_kernel() is not None),
                "triton_used_k": bool(tri_k),
                "triton_used_v": bool(tri_v),
                "workspace_1layer_bytes": ws_bytes,
                "steady_post_pack_net_b": steady_pk_only["sum_alloc_delta_b"],
                "steady_post_pack_plus_ws_b": steady_pk_ws["sum_alloc_delta_b"],
                "decode_peak_triton_net_b": dec_pk_tri["sum_peak_delta_b"],
                "decode_peak_eager_net_b": dec_pk_eag["sum_peak_delta_b"],
                "decode_peak_triton_raw": dec_pk_tri,
                "decode_peak_eager_raw": dec_pk_eag,
                "full_unpack_ablation_peak": pk_full_ab,
                "compression_storage_x": round(pers_nat / max(1, pers_pk), 4),
                "compression_decode_peak_x": round(dec_pk_nat["sum_peak_delta_b"] / max(1, dec_pk_tri["sum_peak_delta_b"]), 4),
            }

            if do_timing:
                n_w = 10 if do_timing == "full" else 2
                n_r = 15 if do_timing == "full" else 5
                smi_tb = _smi_stat()
                for _ in range(n_w):
                    _decode_fp16_once(lc_cpu, measure_peak=False)
                    _decode_packed_once(states_cpu, state_devs, ws_shapes, "triton", measure_peak=False)
                t_nat_list, t_tri_list, t_eag_list = [], [], []
                for ri in range(n_r):
                    if ri % 2 == 0:
                        t_nat_list.append(_decode_fp16_once(lc_cpu, measure_peak=False)[0])
                        t_tri_list.append(_decode_packed_once(states_cpu, state_devs, ws_shapes, "triton", measure_peak=False)[0])
                    else:
                        t_tri_list.append(_decode_packed_once(states_cpu, state_devs, ws_shapes, "triton", measure_peak=False)[0])
                        t_nat_list.append(_decode_fp16_once(lc_cpu, measure_peak=False)[0])
                    if ri < 5:
                        t_eag_list.append(_decode_packed_once(states_cpu, state_devs, ws_shapes, "eager", measure_peak=False)[0])
                smi_ta = _smi_stat()
                def _st(arr):
                    a = np.asarray(arr, dtype=np.float64)
                    return {"median_ms_step": round(float(np.median(a)), 3), "iqr_ms_step": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 3), "tok_per_s": round(1000.0 * bs / max(1e-6, float(np.median(a))), 2), "raw_ms_step": [round(float(x), 4) for x in arr]}
                out_c["timing"] = {"fp16_native": _st(t_nat_list), "triton_stream": _st(t_tri_list), "eager_stream_n5": _st(t_eag_list), "nvidia_smi_before": smi_tb, "nvidia_smi_after": smi_ta}
        except torch.cuda.OutOfMemoryError as ex_oom:
            out_c["status"] = "OOM_INFEASIBLE"
            out_c["error"] = str(ex_oom)[:160]
        finally:
            del lc_cpu, states_cpu
            _clean_gpu()
        return out_c

    # Run systems sweep!
    sys_results = {}
    if grp == "primary_G_kv":
        sys_results["bs4_T4096_locked"] = _measure_systems_cell(4, 4096, n_dec=32, do_timing="full")
        sys_results["bs1_T4096"] = _measure_systems_cell(1, 4096, n_dec=32, do_timing="light")
        for tl in (512, 1536):
            sys_results[f"bs4_T{tl}"] = _measure_systems_cell(4, tl, n_dec=32, do_timing=False)
        if max_ctx >= 8192:
            sys_results["bs1_T8192"] = _measure_systems_cell(1, 8192, n_dec=32, do_timing=False)
    else:
        sys_results["bs1_T4096"] = _measure_systems_cell(1, 4096, n_dec=32, do_timing=False)
        if max_ctx >= 8192:
            sys_results["bs1_T8192"] = _measure_systems_cell(1, 8192, n_dec=32, do_timing=False)

    # Check H2 quality-at-matched-physical-bytes (T=4096, bs=1, Template A, Hamming==1, dL==0, 16 pairs = 32 queries!)
    enc = lambda s: list(tok.encode(s, add_special_tokens=False))
    def _run_suf(pkv_obj, p_len, s_ids, attn_mask=None, cache_pos_start=None, omit_cpos=False, use_safe_mask_hook=False):
        _P16["mode"] = "native"
        _set_attn_impl(model, "omri_p16_stream" if use_safe_mask_hook else native_impl)
        st = torch.tensor([list(s_ids)], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk: ex["logits_to_keep"] = 1
        if attn_mask is not None: ex["attention_mask"] = attn_mask
        if has_cpos and not omit_cpos:
            cs = int(p_len if cache_pos_start is None else cache_pos_start)
            ex["cache_position"] = torch.arange(cs, cs + len(s_ids), dtype=torch.long, device=input_dev)
        if has_pos:
            ex["position_ids"] = torch.arange(int(p_len), int(p_len) + len(s_ids), dtype=torch.long, device=input_dev).unsqueeze(0)
        try:
            with torch.no_grad():
                o = call_model_with_cache(model, st, pkv_obj, use_cache=True, **ex)
            return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        finally:
            if use_safe_mask_hook:
                _set_attn_impl(model, native_impl)

    # Gate (24 pairs = 48 queries at T=4096) + H2 eval (16 pairs = 32 queries at T=4096)
    bl_all = build_kv_competent_items(enc, n_gate_pairs=24, n_eval_pairs=16, t_short=4096, t_long=4096, late_buffer_tokens=128, group_size=32, residual_len=32, seed=20261230)
    fp16_finite_ok = True
    def _prefill_kv_only(ids_1d):
        _P16["mode"] = "native"; _set_attn_impl(model, native_impl)
        bm = getattr(model, "model", None)
        if bm is None and hasattr(model, "language_model"):
            bm = model.language_model
        t_in = torch.tensor([ids_1d], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            if bm is not None:
                return bm(input_ids=t_in, use_cache=True)
            return model(t_in, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
    # Gate
    gk = gn = 0
    for blk in bl_all["gate_short"]:
        op = _prefill_kv_only(blk["prefix_ids"])
        insp_g = inspect_past_key_values(op.past_key_values, config=cfg, model=model, strict=False)
        lc = [(e.model_layer_idx, e.keys.detach().cpu(), e.values.detach().cpu(), e.keys.device) for e in insp_g.attention_layers]
        del op, insp_g
        for suf_k, tid_k in (("suffix_a_ids", "a_updated_tid"), ("suffix_b_ids", "b_updated_tid")):
            dc = DynamicCache()
            for li, kc, vc, dv in lc: dc.update(kc.to(dv), vc.to(dv), li)
            z = _run_suf(dc, 4096, blk[suf_k], use_safe_mask_hook=(swa_cfg is not None))
            if not np.all(np.isfinite(z)): fp16_finite_ok = False
            gk += int(int(np.argmax(z)) == int(blk[tid_k])); gn += 1
            del dc
        del lc; gc.collect()

    def _build_layer_type_4d_masks(lc_list, imap_obj, suf_len):
        dt_m = next(model.parameters()).dtype
        neg = torch.finfo(dt_m).min
        def _mk(klen):
            m = torch.zeros((1, 1, suf_len, klen + suf_len), dtype=dt_m, device=input_dev)
            tri = torch.triu(torch.ones((suf_len, suf_len), dtype=torch.bool, device=input_dev), diagonal=1)
            m[:, :, :, klen:][0, 0, tri] = neg
            return m
        by_lt = {}
        for li_c, _, _, _ in lc_list:
            lt_c = _P16["layer_types"][li_c] if (_P16["layer_types"] and li_c < len(_P16["layer_types"])) else "full_attention"
            by_lt[lt_c] = len(imap_obj[li_c])
        return {lt_k: _mk(kl_v) for lt_k, kl_v in by_lt.items()}

    # H2 eval: fp16_native vs packed_kivi_q00 vs packed_q10 vs fake_qdq_parity vs matched_byte_h2o_fp16 vs streaming_fp16!
    h2_arms = ["native", "packed_kivi", "packed_q10", "fake_qdq_kivi", "h2o_matched_bytes", "streaming_matched_bytes"]
    h2_kls = {a: [] for a in h2_arms}; h2_acc = {a: 0 for a in h2_arms}; h2_cus = {a: [] for a in h2_arms}; h2_n = 0
    max_chain = 0.0; max_pk_vs_fake_logit = 0.0; pk_vs_fake_top1_ok = True
    for bi, blk in enumerate(bl_all["eval_short"]):
        _P16["mode"] = "score_h2o"; _P16["h2o_scores"] = {}; _P16["h2o_seq_list"] = []; _P16["n_seen"] = 0; _P16["q_block"] = 128
        _set_attn_impl(model, "omri_p16_stream")
        try:
            bm_h = getattr(model, "model", None)
            if bm_h is None and hasattr(model, "language_model"):
                bm_h = model.language_model
            t_in_h = torch.tensor([blk["prefix_ids"]], dtype=torch.long, device=input_dev)
            with torch.no_grad():
                if bm_h is not None:
                    op = bm_h(input_ids=t_in_h, use_cache=True)
                else:
                    op = model(t_in_h, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        finally:
            _P16["mode"] = "native"; _set_attn_impl(model, native_impl)
        insp_h = inspect_past_key_values(op.past_key_values, config=cfg, model=model, strict=False)
        lc = [(e.model_layer_idx, e.keys.detach().cpu(), e.values.detach().cpu(), e.keys.device) for e in insp_h.attention_layers]
        h2o_sc = dict(_P16["h2o_scores"])
        insp_keys = sorted(li for li, _, _, _ in lc)
        if set(insp_keys) != set(h2o_sc.keys()):
            sq = list(_P16.get("h2o_seq_list") or [])
            assert len(sq) == len(insp_keys), f"H2O layer count mismatch on {mid}: captured={len(sq)} vs insp={len(insp_keys)}"
            h2o_sc = {dst_li: sc_i for dst_li, (_, sc_i) in zip(insp_keys, sq)}
        del op, insp_h
        def _eval_arm_dc(arm_name):
            dc = DynamicCache()
            kept_lens = set()
            imap = {}
            for li, kc, vc, dv in lc:
                k_d, v_d = kc.to(dv), vc.to(dv)
                kl = int(k_d.shape[-2]); kvh = int(k_d.shape[1]); hd = int(k_d.shape[-1])
                if arm_name == "native":
                    dc.update(k_d, v_d, li)
                elif arm_name == "packed_kivi":
                    st = PackedInt4LayerState(k_d, v_d, "per_channel", "per_token", 32, 32)
                    ku, vu = st.materialize(engine="triton"); dc.update(ku, vu, li); del st
                elif arm_name == "packed_q10":
                    st = PackedInt4LayerState(k_d, v_d, "per_token", "per_token", 32, 32)
                    ku, vu = st.materialize(engine="triton"); dc.update(ku, vu, li); del st
                elif arm_name == "fake_qdq_kivi":
                    tq = 32 * max(0, (kl - 32) // 32)
                    if tq > 0:
                        kq = fake_qdq_from_pack_params(k_d[:, :, :tq, :].transpose(-1, -2).contiguous(), 32).transpose(-1, -2).contiguous()
                        vq = fake_qdq_from_pack_params(v_d[:, :, :tq, :].contiguous(), 32)
                        dc.update(torch.cat((kq, k_d[:, :, tq:, :]), dim=-2), torch.cat((vq, v_d[:, :, tq:, :]), dim=-2), li)
                    else:
                        dc.update(k_d, v_d, li)
                elif arm_name in ("h2o_matched_bytes", "streaming_matched_bytes"):
                    bud = compute_packed_int4_analytical_bytes(1, kvh, kl, hd, 32, 32, 2, "per_channel", "per_token")
                    bpt = 2 * kvh * hd * 2
                    oh_b = (4 * kl) if arm_name == "h2o_matched_bytes" else 0
                    avail = max(bpt * 8, bud["packed_total_bytes"] - oh_b)
                    kk = min(kl, avail // bpt)
                    if arm_name == "h2o_matched_bytes":
                        while kk > 8 and (kk * bpt + oh_b + kk * 4) > bud["packed_total_bytes"]:
                            kk -= 1
                    sc_l = h2o_sc.get(li)
                    if arm_name == "h2o_matched_bytes":
                        assert sc_l is not None, f"Missing H2O scores for layer {li} on {mid}"
                        if len(sc_l) != kl:
                            sc_l = sc_l[-kl:]
                    pol_k = "h2o_50" if arm_name == "h2o_matched_bytes" else "streaming"
                    ki, _ = compute_eviction_keep_with_provenance(pol_k, kl, kk, h2o_scores=sc_l, sink_keep=4, obs_window=32)
                    imap[li] = ki
                    it = torch.tensor(ki, dtype=torch.long, device=dv)
                    dc.update(k_d.index_select(-2, it).clone(), v_d.index_select(-2, it).clone(), li)
                    kept_lens.add(len(ki))
            return dc, sorted(kept_lens), imap

        z_by_a = {a: [] for a in h2_arms}
        for a in h2_arms:
            for suf_k in ("suffix_a_ids", "suffix_b_ids"):
                dc, kl_u, imap = _eval_arm_dc(a)
                if len(kl_u) == 1:
                    try:
                        z = _run_suf(dc, 4096, blk[suf_k], attn_mask=torch.ones((1, kl_u[0] + len(blk[suf_k])), dtype=torch.long, device=input_dev), cache_pos_start=kl_u[0])
                    except Exception:
                        dc2, _, _ = _eval_arm_dc(a)
                        z = _run_suf(dc2, 4096, blk[suf_k], omit_cpos=True)
                        del dc2
                elif len(kl_u) > 1:
                    try:
                        md = _build_layer_type_4d_masks(lc, imap, len(blk[suf_k]))
                        z = _run_suf(dc, 4096, blk[suf_k], attn_mask=md, omit_cpos=True, use_safe_mask_hook=True)
                    except Exception:
                        dc2, _, _ = _eval_arm_dc(a)
                        z = _run_suf(dc2, 4096, blk[suf_k], omit_cpos=True, use_safe_mask_hook=True)
                        del dc2
                else:
                    z = _run_suf(dc, 4096, blk[suf_k], use_safe_mask_hook=(swa_cfg is not None))
                if not np.all(np.isfinite(z)): fp16_finite_ok = False
                z_by_a[a].append(z); del dc
        for qi, (ut, st_id) in enumerate(((int(blk["a_updated_tid"]), int(blk["a_stale_tid"])), (int(blk["b_updated_tid"]), int(blk["b_stale_tid"])))):
            rn = z_by_a["native"][qi]
            zp = z_by_a["packed_kivi"][qi]; zf = z_by_a["fake_qdq_kivi"][qi]
            if np.all(np.isfinite(zp)) and np.all(np.isfinite(zf)):
                max_pk_vs_fake_logit = max(max_pk_vs_fake_logit, float(np.max(np.abs(zp - zf))))
                if int(np.argmax(zp)) != int(np.argmax(zf)): pk_vs_fake_top1_ok = False
            for a in h2_arms:
                za = z_by_a[a][qi]
                if np.all(np.isfinite(rn)) and np.all(np.isfinite(za)):
                    dec = decompose_kv_fracture_subspace_kl(rn, za, [ut], [st_id])
                    h2_kls[a].append(float(dec["kl_full_nats"]))
                    max_chain = max(max_chain, float(dec["chain_rule_abs_err"]))
                    cu_i = int(int(np.argmax(za)) == ut)
                else:
                    cu_i = 0
                h2_acc[a] += cu_i
                h2_cus[a].append(cu_i)
            h2_n += 1
        del lc; gc.collect()
        if (bi + 1) % 4 == 0: torch.cuda.empty_cache()

    smi_after = _smi_stat()
    del model; gc.collect(); torch.cuda.empty_cache()
    q_sum = {a: {"mean_KL": float(np.mean(h2_kls[a])) if h2_kls[a] else None, "acc_pct": round(100.0 * h2_acc[a] / max(1, h2_n), 4), "k_updated": h2_acc[a], "n_queries": h2_n, "per_query_kl": [round(float(x), 7) for x in h2_kls[a]], "per_query_cu": h2_cus[a]} for a in h2_arms}
    print(f"  [DONE] {mid} finite={fp16_finite_ok} gate={gk}/{gn} packed_KL={q_sum['packed_kivi']['mean_KL']} h2o_KL={q_sum['h2o_matched_bytes']['mean_KL']} pk_vs_fake_max_z={max_pk_vs_fake_logit:.2e} dt={time.time()-t0:.1f}s", flush=True)
    return {
        "model_id": mid, "family_id": fid, "group": grp, "gpu_tier": tier, "use_gpus": use_gpus,
        "revision": rev, "arch": arch0, "transformers_version": str(transformers.__version__), "triton_version": TRITON_VER,
        "triton_available": bool(get_triton_unpack_kernel() is not None),
        "n_layers": n_lay, "total_parameters": tot_params, "sliding_window": swa_cfg, "max_ctx": max_ctx,
        "kvh": int(getattr(cfg, "num_key_value_heads", 0) or getattr(cfg, "num_attention_heads", 0)),
        "head_dim": int(getattr(cfg, "head_dim", 0) or (int(getattr(cfg, "hidden_size", 0)) // max(1, int(getattr(cfg, "num_attention_heads", 1))))),
        "weights_baseline_alloc_b": base_alloc,
        "fp16_finite_ok": fp16_finite_ok,
        "gate_T4096": {"k_updated": gk, "n_queries": gn, "acc_pct": round(100.0 * gk / max(1, gn), 4)},
        "systems": sys_results,
        "quality_T4096": q_sum,
        "parity_packed_vs_fake_qdq": {"max_abs_logit_diff": round(max_pk_vs_fake_logit, 6), "top1_match_all": pk_vs_fake_top1_ok},
        "max_chain_rule_abs_err": float(max_chain),
        "nvidia_smi_before": smi_before,
        "nvidia_smi_after": smi_after,
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "OK",
    }

SPECS = json.loads(pathlib.Path("/tmp/omri_p16_specs.json").read_text("utf-8"))
summary = []
for sp in SPECS:
    mid = sp["model_id"]
    out_p = OUT_DIR / f"{_safe_name(mid)}.json"
    print(f"=== START {mid} (rev={sp['revision'][:12]}) ===", flush=True)
    try:
        rep = _run_model(sp)
        out_p.write_text(json.dumps(rep), encoding="utf-8")
        summary.append({"model_id": mid, "status": "OK", "dt": rep["elapsed_sec"], "fp16_ok": rep["fp16_finite_ok"]})
    except Exception as exc:
        err_rep = {"model_id": mid, "family_id": sp["family_id"], "group": sp["group"], "status": "ERROR", "error": str(exc)[:1000], "traceback": traceback.format_exc()[-3000:]}
        out_p.write_text(json.dumps(err_rep), encoding="utf-8")
        summary.append({"model_id": mid, "status": "ERROR", "error": str(exc)[:200]})
        print(f"[MODEL_ERR] {mid}: {exc}\n{traceback.format_exc()[-1500:]}", flush=True)
    finally:
        gc.collect()
        for gi in range(torch.cuda.device_count()):
            torch.cuda.empty_cache()
        _purge_hf_repo_cache(mid)
print("[SHARD_FINISHED]", json.dumps(summary), flush=True)
'''


def _resolve_hf_revisions(models: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in models:
        mc = dict(m)
        info = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{mc['model_id']}", headers={"User-Agent": "OMRI/1.2.1"}), timeout=20).read().decode("utf-8"))
        mc["revision"] = str(info.get("sha") or "")
        assert mc["revision"], f"Empty SHA for {mc['model_id']}"
        out.append(mc)
    return out


def _pack_omri_bundle_b64() -> str:
    bundle = {pf.relative_to(REPO_ROOT).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))}
    bundle["pyproject.toml"] = '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.2.1"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    return base64.b64encode(zlib.compress(json.dumps(bundle, sort_keys=True).encode("utf-8"), 9)).decode("ascii")


def _build_ipynb(bundle_b64: str, specs: List[Dict[str, Any]], shard_id: str) -> str:
    specs_b64 = base64.b64encode(zlib.compress(json.dumps(specs, sort_keys=True).encode("utf-8"), 9)).decode("ascii")
    cell1 = "\n".join([
        "import base64, json, pathlib, subprocess, sys, zlib",
        f"_PKG_B64 = {bundle_b64!r}",
        f"_SPEC_B64 = {specs_b64!r}",
        "pkg = pathlib.Path('/tmp/omri_p16_pkg')",
        "pkg.mkdir(parents=True, exist_ok=True)",
        "for rel, txt in json.loads(zlib.decompress(base64.b64decode(_PKG_B64)).decode('utf-8')).items():",
        "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
        "pathlib.Path('/tmp/omri_p16_specs.json').write_bytes(zlib.decompress(base64.b64decode(_SPEC_B64)))",
        f"print('[SETUP_OK] shard={shard_id} omri_v1.2.1 installed', flush=True)",
    ])
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "cells": [
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [cell1]},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [REMOTE_RUNNER_PY]},
        ],
    }
    return json.dumps(nb)


def _retry(label: str, fn, attempts: int = 12):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            if i == attempts - 1:
                raise
            print(f"  [RETRY {label} {i+1}/{attempts}] {str(e)[:120]}", flush=True)
            time.sleep(min(30.0, 5.0 * (i + 1)))


def _run_shard(shard: Dict[str, Any], bundle_b64: str, slug_ver: str = "v1", only_models: Optional[List[str]] = None) -> Dict[str, Any]:
    sid = shard["shard_id"]
    tp = km.CONFIG_DIR / shard["token_file"]
    acct = str(json.loads(tp.read_text("utf-8")).get("username") or "")
    models = [m for m in shard["models"] if (not only_models or m["model_id"] in only_models)]
    if not models:
        return {"shard_id": sid, "skipped": True}
    kslug = f"omri-p16-{slug_ver}-{sid}"
    if only_models and len(only_models) == 1:
        tag_m = re.sub(r"[^a-z0-9]+", "", only_models[0].split("/")[-1].lower())[:10]
        kslug = f"omri-p16-{slug_ver}-{sid}-{tag_m}"
    specs = _resolve_hf_revisions(models)
    ipynb = _build_ipynb(bundle_b64, specs, sid)
    body: Dict[str, Any] = {
        "slug": f"{acct}/{kslug}", "newTitle": f"OMRI Paper16 {kslug}", "text": ipynb,
        "language": "python", "kernelType": "notebook", "isPrivate": True,
        "enableGpu": True, "enableTpu": False, "enableInternet": True,
        "machineShape": "NvidiaTeslaT4",
        "datasetDataSources": [], "categoryIds": [], "competitionDataSources": [], "kernelDataSources": [],
    }
    res = _retry(f"push:{sid}", lambda: km._kaggle_rest("POST", "/api/v1/kernels/push", body=body, timeout=90, token_path=tp))
    if isinstance(res, dict) and (res.get("error") or res.get("hasError")):
        raise RuntimeError(f"Push failed {sid}: {res}")
    if isinstance(res, dict) and res.get("ref"):
        kslug = str(res["ref"]).rstrip("/").split("/")[-1]
    print(f"[{sid} PUSHED 2xT4 FP16] slug={kslug} models={[m['model_id'] for m in models]}", flush=True)
    time.sleep(15)
    t_start = time.time()
    for poll_i in range(1440):
        st = _retry(f"status:{sid}", lambda: km._kaggle_rest("GET", f"/api/v1/kernels/status?userName={acct}&kernelSlug={kslug}", timeout=60, token_path=tp))
        s_txt = str((st or {}).get("status") or "").upper()
        f_msg = str((st or {}).get("failureMessage") or "")
        if poll_i % 4 == 0 or any(x in s_txt for x in ("COMPLETE", "ERROR", "CANCEL")):
            print(f"[{sid} poll #{poll_i+1} {int(time.time()-t_start)}s] status={s_txt} fail={f_msg[:120]!r}", flush=True)
        if "COMPLETE" in s_txt:
            out_list = _retry(f"out:{sid}", lambda: km.call_kaggle_tool("list_notebook_session_output", {"request": {"userName": acct, "hasUserName": True, "kernelSlug": kslug, "hasKernelSlug": True, "pageSize": 50, "hasPageSize": True}}, timeout=35, token_path=tp))
            SHARD_DIR.mkdir(parents=True, exist_ok=True)
            dl_files = []
            for f_it in (out_list or {}).get("files") or []:
                fn = str(f_it.get("fileName") or f_it.get("file_name") or "")
                url = str(f_it.get("url") or "")
                if fn.endswith(".json") and url and "_shard_summary" not in fn:
                    raw_b = _retry(f"dl:{fn}", lambda u=url: urllib.request.urlopen(u, timeout=90).read())
                    obj = json.loads(raw_b.decode("utf-8"))
                    base_fn = pathlib.PurePosixPath(fn.replace("\\", "/")).name
                    with LOCK:
                        atomic_write_json(SHARD_DIR / base_fn, obj)
                    dl_files.append((base_fn, obj.get("status"), obj.get("fp16_finite_ok"), str(obj.get("error", ""))[:80]))
            print(f"[{sid} COMPLETE] downloaded={dl_files}", flush=True)
            return {"shard_id": sid, "status": "COMPLETE", "files": dl_files}
        if "ERROR" in s_txt or "CANCEL" in s_txt:
            try:
                rout = km._kaggle_rest("GET", f"/api/v1/kernels/output?userName={acct}&kernelSlug={kslug}", timeout=45, token_path=tp)
                arr = json.loads(str((rout or {}).get("log") or "[]"))
                for item in arr[-30:]:
                    print(f"  [{item.get('time',0):.1f}s {item.get('stream_name','')}] {str(item.get('data',''))[:240]}", end="", flush=True)
            except Exception:
                pass
            raise RuntimeError(f"Shard {sid} ended status={s_txt} fail={f_msg}")
        time.sleep(25)
    raise RuntimeError(f"Shard {sid} timed out")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="s1,s2,s3,s4")
    ap.add_argument("--only-models", default="")
    ap.add_argument("--token-file", default="")
    ap.add_argument("--slug-ver", default="v1")
    args = ap.parse_args()
    want_s = {s.strip() for s in args.shards.split(",") if s.strip()}
    only_m = [m.strip() for m in args.only_models.split(",") if m.strip()] or None
    sel = []
    for s in SHARDS:
        if s["shard_id"] in want_s:
            sc = dict(s)
            if args.token_file:
                sc["token_file"] = args.token_file
            sel.append(sc)
    b64 = _pack_omri_bundle_b64()
    print(f"[P16 START] omri_v1.2.1 bundle_b64={len(b64)} B shards={[s['shard_id'] for s in sel]}", flush=True)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sel)) as ex:
        futs = {ex.submit(_run_shard, s, b64, args.slug_ver, only_m): s["shard_id"] for s in sel}
        for f in concurrent.futures.as_completed(futs):
            sid = futs[f]
            try:
                results[sid] = f.result()
            except Exception as exc:
                results[sid] = {"shard_id": sid, "status": "FAILED", "error": str(exc)}
                print(f"[{sid} FAILED] {exc}", flush=True)
    print("[P16 ALL DONE]", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

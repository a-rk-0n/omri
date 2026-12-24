#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p17_02_run_kaggle_2xt4.py`

Kaggle `2x Tesla T4 (sm_75, native FP16)` Fleet Runner for
**OMRI v1.2.2 / Preprint #17 (`OMRI-ISOLATED-RECENT-SWEEP`)** — 17 models across 4 shards:
  - 13 primary `G_kv` full-KV GQA/MHA lineages (matching #16 exactly)
  - 3 SWA controls (`gemma-2-9b-it`, `starcoder2-7b`, `gemma-3-4b-it`)
  - 1 zero-KV no-op control (`mamba2-2.7b-hf`)

Closes ALL #16 provenance gaps + implements EVERY 9-Model Design Consilium lock-in:
  - Unforced in-situ `torch.profiler` CUDA kernel traces (prefill & decode) + full `pip freeze`
    + `torch` / `cuda` / `triton` / `transformers` / `nvidia-smi` / `hf_device_map` per shard!
  - Exact pairwise-disjoint common-support `2x2` (`A00=502, A10=626, A01=378, A11=502`)
  - Bridge (`h2o_50_std`, `h2o_75_std`) + `streaming_502` + `placebo_add_rand` (626)
    + `placebo_drop_rand` (378) + `snapkv_50` (502)
  - Raw paired `FP64 ΔKL_full` (no `eps`!), `Template A` (primary, 3 multi-offset bands)
    + `delta_r in {64, 186}` common-support sweep + `Template B` + `T=3840` (`< 4096` safe!)
  - Immutable `32`-pair (`64`-query) `full_fp16` competence gate strictly BEFORE any eviction arm!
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

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper17_shards"
LOCK = threading.Lock()

SHARDS: List[Dict[str, Any]] = [
    {
        "shard_id": "s1",
        "token_file": "reserved_kaggle_cred.json",
        "models": [
            {"model_id": "AntonV/mamba2-2.7b-hf", "family_id": "mamba2_0kv", "group": "zero_kv_control", "gpu_tier": "1xT4", "max_ctx": 4096},
            {"model_id": "nvidia/Nemotron-Mini-4B-Instruct", "family_id": "nemotron4", "group": "primary_G_kv", "gpu_tier": "1xT4", "max_ctx": 4096},
            {"model_id": "stabilityai/stablelm-zephyr-3b", "family_id": "stablelm3", "group": "primary_G_kv", "gpu_tier": "1xT4", "max_ctx": 4096},
            {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4", "group": "primary_G_kv", "gpu_tier": "1xT4", "max_ctx": 131072},
        ],
    },
    {
        "shard_id": "s2",
        "token_file": "reserved_kaggle_cred.json",
        "models": [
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
            {"model_id": "unsloth/mistral-7b-instruct-v0.3", "family_id": "mistral", "group": "primary_G_kv", "gpu_tier": "2xT4", "max_ctx": 32768},
            {"model_id": "unsloth/gemma-2-9b-it", "family_id": "gemma2_swa", "group": "swa_control", "gpu_tier": "2xT4", "max_ctx": 8192, "swa": 4096},
        ],
    },
]

REMOTE_RUNNER_PY = r'''
import gc, inspect, json, math, os, pathlib, re, shutil, subprocess, sys, time, traceback
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
try:
    import transformers.modeling_utils as _tmu
    if hasattr(_tmu, "caching_allocator_warmup"):
        _tmu.caching_allocator_warmup = lambda *a, **k: None
except Exception:
    pass

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(20261231)

OUT_DIR = pathlib.Path("/kaggle/working/paper17_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)

from omri.core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.instruments.evict_retention_mri import _avg_pool_1d_np, compute_eviction_keep_with_provenance
from omri.instruments.isolated_recent_mri import (
    build_band_fact_items,
    build_disjoint_recent_2x2_sets,
    classify_span_block_membership,
    compute_fp64_full_kl_no_eps,
)

try:
    import triton
    TRITON_VER = str(triton.__version__)
except Exception:
    TRITON_VER = "NONE"

def _collect_env_provenance():
    pf = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version,temperature.gpu,power.draw,clocks.sm", "--format=csv"],
        capture_output=True, text=True,
    )
    caps = []
    for gi in range(torch.cuda.device_count()):
        cm, cn = torch.cuda.get_device_capability(gi)
        caps.append(f"sm_{cm}{cn}")
    return {
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(torch.version.cuda),
        "triton_version": TRITON_VER,
        "transformers_version": str(transformers.__version__),
        "python_version": sys.version,
        "gpu_count": torch.cuda.device_count(),
        "gpu_capabilities": caps,
        "sdpa_flags": {
            "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
            "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
            "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
            "cudnn_sdp_enabled": bool(getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: None)()),
        },
        "nvidia_smi_csv": smi.stdout.strip(),
        "pip_freeze": pf.stdout.splitlines(),
    }

ENV_PROV = _collect_env_provenance()
print(f"[ENV] torch={ENV_PROV['torch_version']} cuda={ENV_PROV['torch_cuda_version']} triton={TRITON_VER} transformers={ENV_PROV['transformers_version']} gpus={ENV_PROV['gpu_count']} sdpa={ENV_PROV['sdpa_flags']}", flush=True)

_ORIG_SDPA = ALL_ATTENTION_FUNCTIONS.get("sdpa")
_ORIG_EAGER = ALL_ATTENTION_FUNCTIONS.get("eager")
_P17 = {"mode": "native", "h2o": {}, "snap": {}, "seq_h2o": [], "seq_snap": [], "cfg_softcap": None, "cfg_swa": None, "layer_types": None, "q_block": 128, "obs_window": 32, "pool_kernel": 5}
if _ORIG_EAGER is None:
    def _ORIG_EAGER(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        n_r = int(query.shape[1]) // int(key.shape[1])
        kk = key.repeat_interleave(n_r, dim=1) if n_r > 1 else key
        vv = value.repeat_interleave(n_r, dim=1) if n_r > 1 else value
        sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
        w = torch.matmul(query, kk.transpose(-1, -2)) * sc
        sc_c = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P17["cfg_softcap"]
        if sc_c is not None and float(sc_c) > 0.0:
            w = float(sc_c) * torch.tanh(w / float(sc_c))
        if attention_mask is not None:
            w = w + attention_mask[:, :, :, :w.shape[-1]]
        w = torch.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(w, vv).transpose(1, 2).contiguous(), w

def _p17_attn_dispatch(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    mode = _P17["mode"]
    if mode == "score_h2o_snap":
        t_k = int(key.shape[-2]); t_q = int(query.shape[-2]); d = int(query.shape[-1])
        h_q = int(query.shape[1]); h_kv = int(key.shape[1])
        eff_scale = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(d))))
        sc_val = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P17["cfg_softcap"]
        swa_l = getattr(module, "sliding_window", None)
        if swa_l is None and _P17["cfg_swa"] is not None:
            if bool(getattr(module, "is_sliding", False)):
                swa_l = int(_P17["cfg_swa"])
            elif _P17["layer_types"] and li_m < len(_P17["layer_types"]) and _P17["layer_types"][li_m] == "sliding_attention":
                swa_l = int(_P17["cfg_swa"])
        dev = query.device; orig_dt = query.dtype; n_rep = h_q // h_kv
        k_fp = key[0].float(); v_fp = value[0].float()
        if n_rep > 1:
            k_fp = k_fp.repeat_interleave(n_rep, dim=0); v_fp = v_fp.repeat_interleave(n_rep, dim=0)
        k_t = k_fp.transpose(-1, -2).contiguous()
        h2o_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
        snap_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
        obs_start = max(0, t_q - int(_P17["obs_window"]))
        k_idx = torch.arange(t_k, device=dev).unsqueeze(0)
        off_qk = t_k - t_q
        blk = max(1, int(_P17["q_block"]))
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
            if q1 > obs_start:
                lo = max(0, obs_start - q0)
                snap_acc = snap_acc + probs[:, lo:, :].sum(dim=(0, 1))
            out_chunks.append(torch.matmul(probs, v_fp).to(dtype=orig_dt))
        sh = h2o_acc.detach().cpu().numpy().astype(np.float64)
        ss = _avg_pool_1d_np(snap_acc.detach().cpu().numpy().astype(np.float64), int(_P17["pool_kernel"]))
        _P17["h2o"][li_m] = sh; _P17["snap"][li_m] = ss
        _P17["seq_h2o"].append((li_m, sh)); _P17["seq_snap"].append((li_m, ss))
        return torch.cat(out_chunks, dim=1).transpose(0, 1).unsqueeze(0).contiguous(), None
    t_k_n = int(key.shape[-2]); t_q_n = int(query.shape[-2])
    if (attention_mask is not None and int(attention_mask.shape[-1]) != t_k_n) or (attention_mask is None and t_q_n < t_k_n):
        dt_n, dev_n = query.dtype, query.device
        neg_n = torch.finfo(dt_n).min
        qp_n = torch.arange(t_k_n - t_q_n, t_k_n, device=dev_n).unsqueeze(1)
        ki_n = torch.arange(t_k_n, device=dev_n).unsqueeze(0)
        bad_n = ki_n > qp_n
        swa_n = getattr(module, "sliding_window", None)
        if swa_n is None and _P17["cfg_swa"] is not None:
            if bool(getattr(module, "is_sliding", False)) or (_P17["layer_types"] and li_m < len(_P17["layer_types"]) and _P17["layer_types"][li_m] == "sliding_attention"):
                swa_n = int(_P17["cfg_swa"])
        if swa_n is not None and int(swa_n) > 0:
            bad_n = bad_n | ((qp_n - ki_n) >= int(swa_n))
        attention_mask = torch.zeros((1, 1, t_q_n, t_k_n), dtype=dt_n, device=dev_n).masked_fill(bad_n.unsqueeze(0).unsqueeze(0), neg_n)
    if _P17["cfg_softcap"] is not None:
        return _ORIG_EAGER(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    return _ORIG_SDPA(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as _MFS
    _MFS["omri_p17_hook"] = _MFS["sdpa"]
except Exception:
    pass
try:
    ALL_ATTENTION_FUNCTIONS.register("omri_p17_hook", _p17_attn_dispatch)
except Exception:
    ALL_ATTENTION_FUNCTIONS["omri_p17_hook"] = _p17_attn_dispatch

def _set_attn_impl(model, impl_name):
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(impl_name); return
        except Exception:
            pass
    model.config._attn_implementation = impl_name
    if hasattr(model.config, "text_config"):
        model.config.text_config._attn_implementation = impl_name
    for sm in model.modules():
        sc = getattr(sm, "config", None)
        if sc is not None and hasattr(sc, "_attn_implementation"):
            sc._attn_implementation = impl_name

def _safe_name(mid):
    return re.sub(r"[^A-Za-z0-9._-]+", "__", mid)

def _purge_hf_repo_cache(mid):
    hf_hub = pathlib.Path(os.environ.get("HF_HOME", str(pathlib.Path.home() / ".cache" / "huggingface"))) / "hub"
    tgt = hf_hub / f"models--{mid.replace('/', '--')}"
    if tgt.exists():
        shutil.rmtree(tgt, ignore_errors=True)

def _profile_sdpa_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, q_prefill_ids, suf_ids):
    """Unforced in-situ torch.profiler CUDA kernel trace on actual model shapes (prefill & gathered decode!)."""
    out = {"native_impl": native_impl, "prefill_top_kernels": [], "decode_top_kernels": [], "error": None}
    try:
        _P17["mode"] = "native"; _set_attn_impl(model, native_impl)
        t_p = torch.tensor([q_prefill_ids], dtype=torch.long, device=input_dev)
        # Warmup once
        with torch.no_grad():
            o0 = call_model_with_cache(model, t_p, None, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        del o0; torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof_p:
            with torch.no_grad():
                op = call_model_with_cache(model, t_p, None, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        avgs_p = sorted(prof_p.key_averages(), key=lambda e: -float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))))
        out["prefill_top_kernels"] = [
            {"name": str(e.key)[:140], "cuda_us": round(float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))), 1), "count": int(e.count)}
            for e in avgs_p[:18]
            if any(k in str(e.key).lower() for k in ("fmha", "efficient", "flash", "attention", "softmax", "bmm", "gemm", "matmul", "sdpa"))
        ][:12]
        # Gather 502 tokens for realistic decode trace
        insp = inspect_past_key_values(op.past_key_values, config=model.config, model=model, strict=False)
        dc = DynamicCache()
        for e in insp.attention_layers:
            kl = int(e.keys.shape[-2])
            it = torch.arange(max(0, kl - 502), kl, dtype=torch.long, device=e.keys.device)
            dc.update(e.keys.index_select(-2, it).clone(), e.values.index_select(-2, it).clone(), e.model_layer_idx)
        del op, insp; torch.cuda.synchronize()
        t_s = torch.tensor([suf_ids], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk: ex["logits_to_keep"] = 1
        if has_cpos: ex["cache_position"] = torch.arange(502, 502 + len(suf_ids), dtype=torch.long, device=input_dev)
        if has_pos: ex["position_ids"] = torch.arange(len(q_prefill_ids), len(q_prefill_ids) + len(suf_ids), dtype=torch.long, device=input_dev).unsqueeze(0)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof_d:
            with torch.no_grad():
                _ = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
        avgs_d = sorted(prof_d.key_averages(), key=lambda e: -float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))))
        out["decode_top_kernels"] = [
            {"name": str(e.key)[:140], "cuda_us": round(float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))), 1), "count": int(e.count)}
            for e in avgs_d[:18]
            if any(k in str(e.key).lower() for k in ("fmha", "efficient", "flash", "attention", "softmax", "bmm", "gemm", "matmul", "sdpa"))
        ][:12]
        del dc; torch.cuda.synchronize()
    except Exception as exc:
        out["error"] = str(exc)[:300]
    return out

def _run_model(sp):
    t0 = time.time()
    mid, fid, grp, tier, rev = sp["model_id"], sp["family_id"], sp["group"], sp["gpu_tier"], sp["revision"]
    max_ctx = int(sp.get("max_ctx", 4096))
    swa_cfg = sp.get("swa")
    n_gpus = torch.cuda.device_count()
    use_gpus = 1 if (tier == "1xT4" or n_gpus < 2) else 2
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(mid, revision=rev, trust_remote_code=False)
    sc_val = getattr(cfg, "attn_logit_softcapping", None) or getattr(cfg, "attn_logit_softcap", None)
    if sc_val is None and hasattr(cfg, "text_config"):
        sc_val = getattr(cfg.text_config, "attn_logit_softcapping", None)
    _P17["cfg_softcap"] = float(sc_val) if (sc_val is not None and float(sc_val) > 0.0) else None
    _P17["cfg_swa"] = int(swa_cfg) if swa_cfg is not None else None
    _P17["layer_types"] = list(getattr(cfg, "layer_types", None) or (getattr(getattr(cfg, "text_config", None), "layer_types", None) or [])) or None
    native_impl = "eager" if _P17["cfg_softcap"] is not None else "sdpa"

    load_kw = {"revision": rev, "dtype": torch.float16, "trust_remote_code": False, "low_cpu_mem_usage": True}
    if native_impl == "eager" or grp == "zero_kv_control":
        load_kw["attn_implementation"] = "eager"
    else:
        load_kw["attn_implementation"] = "sdpa"
    for _gi in range(torch.cuda.device_count()):
        try:
            _t0_g = torch.zeros(1, device=f"cuda:{_gi}")
            del _t0_g
        except Exception:
            pass
    torch.cuda.set_device(0)
    if use_gpus == 2:
        load_kw["device_map"] = "auto"
        load_kw["max_memory"] = {0: "9.0GiB", 1: "11.0GiB"}
    else:
        load_kw["device_map"] = {"": 0}
    try:
        try:
            model = AutoModelForCausalLM.from_pretrained(mid, **load_kw)
        except TypeError:
            load_kw["torch_dtype"] = load_kw.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(mid, **load_kw)
    except RuntimeError as _exc_cuda:
        if "CUDA" not in str(_exc_cuda):
            raise
        print(f"  [LOAD FALLBACK] {mid}: {_exc_cuda} -> CPU load + main-thread dispatch", flush=True)
        _cpu_kw = {k: v for k, v in load_kw.items() if k not in ("device_map", "max_memory")}
        model = AutoModelForCausalLM.from_pretrained(mid, **_cpu_kw)
        if use_gpus == 2:
            from accelerate import dispatch_model, infer_auto_device_map
            _dm = infer_auto_device_map(model, max_memory={0: "9.0GiB", 1: "11.0GiB"}, no_split_module_classes=list(getattr(model, "_no_split_modules", []) or []), dtype=torch.float16)
            model = dispatch_model(model, device_map=_dm)
        else:
            model = model.to("cuda:0")
    model.eval()
    dev_map_raw = getattr(model, "hf_device_map", None) or {}
    dev_map_str = {str(k): str(v) for k, v in dev_map_raw.items()}
    offload_keys = [k for k, v in dev_map_str.items() if v in ("cpu", "disk", "meta")]
    input_dev = torch.device("cuda:0")
    try:
        if hasattr(model, "get_input_embeddings") and model.get_input_embeddings() is not None:
            input_dev = model.get_input_embeddings().weight.device
    except Exception:
        pass
    arch0 = str((getattr(cfg, "architectures", None) or ["unknown"])[0])
    attn_idx_cfg = infer_configured_attention_layer_indices(cfg)
    enc = lambda s: list(tok.encode(s, add_special_tokens=False))
    fwd_sig = inspect.signature(model.forward).parameters
    has_ltk = "logits_to_keep" in fwd_sig
    has_cpos = "cache_position" in fwd_sig
    has_pos = "position_ids" in fwd_sig

    # Zero-KV Mamba2 no-op control
    if grp == "zero_kv_control" or (attn_idx_cfg is not None and len(attn_idx_cfg) == 0):
        t_in = torch.tensor([enc("Vault Record: Entry ALPHA-7 holds code cobalt.")], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            z1 = model(t_in, use_cache=True).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
            z2 = model(t_in, use_cache=True).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        kl_z = compute_fp64_full_kl_no_eps(z1, z2)
        del model; gc.collect(); torch.cuda.empty_cache()
        return {
            "model_id": mid, "family_id": fid, "group": grp, "revision": rev, "arch": arch0,
            "env_provenance": ENV_PROV, "hf_device_map_unique": sorted(set(dev_map_str.values())),
            "offload_layer_count": len(offload_keys), "inferred_attn_layer_count": (0 if attn_idx_cfg is None else len(attn_idx_cfg)),
            "fp16_finite_ok": bool(kl_z["finite_ok"]), "max_noop_diff": float(np.max(np.abs(z1 - z2))),
            "noop_kl_nats": kl_z["kl_full_nats"], "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    # Unforced in-situ SDPA profiler trace on real model shapes
    gate_bank = build_band_fact_items(enc, template="A", n_pairs_per_stratum=32, target_len=1536, band_specs=(("gate", (400, 650, 900), 250, 1450),), seed=20261231 + 77777)
    sdpa_prof = _profile_sdpa_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, gate_bank["strata"]["gate"][0]["prefix_ids"], gate_bank["strata"]["gate"][0]["query_ids"])
    print(f"  [SDPA_PROF {mid}] prefill_k={[k['name'][:36] for k in sdpa_prof['prefill_top_kernels'][:4]]} decode_k={[k['name'][:36] for k in sdpa_prof['decode_top_kernels'][:4]]}", flush=True)

    def _run_suf(pkv_obj, p_len, s_ids, attn_mask=None, cache_pos_start=None, omit_cpos=False, use_hook=False):
        _P17["mode"] = "native"
        _set_attn_impl(model, "omri_p17_hook" if use_hook else native_impl)
        t_s = torch.tensor([list(s_ids)], dtype=torch.long, device=input_dev)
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
                o = call_model_with_cache(model, t_s, pkv_obj, use_cache=True, **ex)
            return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        finally:
            if use_hook:
                _set_attn_impl(model, native_impl)

    def _prefill_kv_and_scores(ids_1d, need_scores=True):
        _P17["mode"] = "score_h2o_snap" if need_scores else "native"
        _P17["h2o"] = {}; _P17["snap"] = {}; _P17["seq_h2o"] = []; _P17["seq_snap"] = []
        _P17["q_block"] = 256 if len(ids_1d) > 2048 else 128
        _set_attn_impl(model, "omri_p17_hook" if need_scores else native_impl)
        bm = getattr(model, "model", None)
        if bm is None and hasattr(model, "language_model"):
            bm = model.language_model
        t_in = torch.tensor([ids_1d], dtype=torch.long, device=input_dev)
        try:
            with torch.no_grad():
                if bm is not None:
                    op = bm(input_ids=t_in, use_cache=True)
                else:
                    op = model(t_in, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        finally:
            _P17["mode"] = "native"; _set_attn_impl(model, native_impl)
        insp = inspect_past_key_values(op.past_key_values, config=cfg, model=model, strict=False)
        lc = [(e.model_layer_idx, e.keys.detach().cpu(), e.values.detach().cpu(), e.keys.device) for e in insp.attention_layers]
        h_sc = dict(_P17["h2o"]); s_sc = dict(_P17["snap"])
        insp_keys = sorted(li for li, _, _, _ in lc)
        if need_scores and set(insp_keys) != set(h_sc.keys()):
            sq_h = list(_P17["seq_h2o"]); sq_s = list(_P17["seq_snap"])
            assert len(sq_h) == len(insp_keys), f"Score layer mismatch on {mid}: {len(sq_h)} vs {len(insp_keys)}"
            h_sc = {dst_li: sc_i for dst_li, (_, sc_i) in zip(insp_keys, sq_h)}
            s_sc = {dst_li: sc_i for dst_li, (_, sc_i) in zip(insp_keys, sq_s)}
        del op, insp
        return lc, h_sc, s_sc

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
            lt_c = _P17["layer_types"][li_c] if (_P17["layer_types"] and li_c < len(_P17["layer_types"])) else "full_attention"
            by_lt[lt_c] = len(imap_obj[li_c])
        return {lt_k: _mk(kl_v) for lt_k, kl_v in by_lt.items()}

    def _eval_gathered_arm(lc, p_len, q_ids, idx_map, use_hook_base=False):
        dc = DynamicCache()
        kept_lens = set()
        for li, kc, vc, dv in lc:
            ki = idx_map[li]
            it = torch.tensor(ki, dtype=torch.long, device=dv)
            dc.update(kc.to(dv).index_select(-2, it).clone(), vc.to(dv).index_select(-2, it).clone(), li)
            kept_lens.add(len(ki))
        try:
            if len(kept_lens) == 1:
                kl_u = next(iter(kept_lens))
                if kl_u == int(p_len):
                    return _run_suf(dc, p_len, q_ids, use_hook=use_hook_base)
                am = torch.ones((1, kl_u + len(q_ids)), dtype=torch.long, device=input_dev)
                try:
                    return _run_suf(dc, p_len, q_ids, attn_mask=am, cache_pos_start=kl_u, use_hook=use_hook_base)
                except Exception:
                    return _run_suf(dc, p_len, q_ids, omit_cpos=True, use_hook=True)
            else:
                try:
                    md = _build_layer_type_4d_masks(lc, idx_map, len(q_ids))
                    return _run_suf(dc, p_len, q_ids, attn_mask=md, omit_cpos=True, use_hook=True)
                except Exception:
                    return _run_suf(dc, p_len, q_ids, omit_cpos=True, use_hook=True)
        finally:
            del dc

    # 1. Immutable 32-pair (64-query) full_fp16 competence gate STRICTLY BEFORE any eviction arm!
    fp16_finite_ok = True
    gk = gn = 0
    for it in gate_bank["strata"]["gate"]:
        lc, _, _ = _prefill_kv_and_scores(it["prefix_ids"], need_scores=False)
        imap_full = {li: list(range(int(kc.shape[-2]))) for li, kc, _, _ in lc}
        z = _eval_gathered_arm(lc, 1536, it["query_ids"], imap_full, use_hook_base=(swa_cfg is not None))
        if not np.all(np.isfinite(z)): fp16_finite_ok = False
        gk += int(int(np.argmax(z)) == int(it["gold_tid"])); gn += 1
        del lc
    gate_pass = bool(fp16_finite_ok and gk >= 48 and gn == 64)
    print(f"  [GATE {mid}] {gk}/{gn} ({100.0*gk/max(1,gn):.2f}%) finite={fp16_finite_ok} pass={gate_pass}", flush=True)

    # 2. Primary Template A (T=1536, delta_r=124, 3 multi-offset bands, 16 pairs = 32 queries/band)
    #    + secondary delta_r in {64, 186} sweep reusing EXACT same prefill!
    ARMS_MAIN = ["A00", "A10", "A01", "A11", "h2o_50_std", "streaming_base", "placebo_add_rand", "placebo_drop_rand", "snapkv_50"]
    bank_a = build_band_fact_items(enc, template="A", n_pairs_per_stratum=16, target_len=1536, seed=20261231)
    res_a = {}
    res_sweep = {"64": {}, "186": {}}
    overlap_cap_b_all = []
    a11_eq_h2o75_all = []
    block_counts_acc = {}

    for s_name in ("inside_50", "between_50_75", "outside_75"):
        items = bank_a["strata"][s_name]
        kls_m = {a: [] for a in ARMS_MAIN}
        acc_m = {a: 0 for a in ARMS_MAIN}
        acc_full = 0
        ans_kls_m = {a: [] for a in ARMS_MAIN}
        block_counts_acc[s_name] = {"S": 0, "R50": 0, "B": 0, "A_hi": 0, "A_lo": 0, "evicted": 0, "n_tok_layers": 0}
        sw_kls = {dr: {a: [] for a in ("A00", "A10", "A01", "A11")} for dr in ("64", "186")}

        for qi, it in enumerate(items):
            lc, h_sc, s_sc = _prefill_kv_and_scores(it["prefix_ids"], need_scores=True)
            imap_full = {li: list(range(int(kc.shape[-2]))) for li, kc, _, _ in lc}
            z_ref = _eval_gathered_arm(lc, 1536, it["query_ids"], imap_full, use_hook_base=(swa_cfg is not None))
            if not np.all(np.isfinite(z_ref)): fp16_finite_ok = False
            acc_full += int(np.all(np.isfinite(z_ref)) and int(np.argmax(z_ref)) == int(it["gold_tid"]))

            # Build per-layer disjoint 2x2 maps (respecting SWA l_live if l_live < 1536)
            maps_main = {a: {} for a in ARMS_MAIN}
            for li, kc, _, _ in lc:
                ll = int(kc.shape[-2])
                if ll < 4 + 249 + 124 + 249:
                    full_i = list(range(ll))
                    for a in ARMS_MAIN: maps_main[a][li] = full_i
                    continue
                sc_l = h_sc[li][-ll:] if len(h_sc[li]) >= ll else h_sc[li]
                sp_l = s_sc[li][-ll:] if len(s_sc[li]) >= ll else s_sc[li]
                pt = build_disjoint_recent_2x2_sets(ll, sc_l, sink_keep=4, r50=249, delta_r=124, a_total=249, seed=20261231 + qi * 131 + li)
                for a in ("A00", "A10", "A01", "A11", "h2o_50_std", "streaming_base", "placebo_add_rand", "placebo_drop_rand"):
                    maps_main[a][li] = pt["sets"][a]
                sn_i, _ = compute_eviction_keep_with_provenance("snapkv_50", ll, 502, snapkv_scores=sp_l, sink_keep=4, obs_window=32)
                maps_main["snapkv_50"][li] = sn_i
                if ll == 1536:
                    overlap_cap_b_all.append(int(pt["overlap_h2o50_std_cap_B"]))
                    a11_eq_h2o75_all.append(bool(pt["a11_equals_h2o75_std"]))
                    mem = classify_span_block_membership(it["fact_span_indices"], pt)
                    for bk, bv in mem["counts"].items(): block_counts_acc[s_name][bk] += bv
                    block_counts_acc[s_name]["n_tok_layers"] += mem["n_tokens"]

            for a in ARMS_MAIN:
                za = _eval_gathered_arm(lc, 1536, it["query_ids"], maps_main[a])
                if not np.all(np.isfinite(za)): fp16_finite_ok = False
                kr = compute_fp64_full_kl_no_eps(z_ref, za, it["cand_tids"])
                if kr["finite_ok"]:
                    kls_m[a].append(float(kr["kl_full_nats"]))
                    ans_kls_m[a].append(float(kr["kl_ans_nats"]))
                    acc_m[a] += int(int(np.argmax(za)) == int(it["gold_tid"]))

            # Secondary common-support sweep delta_r in {64, 186} (max_band_len=186) on between + outside
            if s_name in ("between_50_75", "outside_75"):
                for dr_v in (64, 186):
                    dr_k = str(dr_v)
                    sw_maps = {a: {} for a in ("A00", "A10", "A01", "A11")}
                    for li, kc, _, _ in lc:
                        ll = int(kc.shape[-2])
                        if ll < 4 + 249 + 186 + 249:
                            full_i = list(range(ll))
                            for a in ("A00", "A10", "A01", "A11"): sw_maps[a][li] = full_i
                            continue
                        sc_l = h_sc[li][-ll:] if len(h_sc[li]) >= ll else h_sc[li]
                        pt_s = build_disjoint_recent_2x2_sets(ll, sc_l, sink_keep=4, r50=249, delta_r=dr_v, a_total=249, max_band_len=186, seed=20261231 + qi * 131 + li)
                        for a in ("A00", "A10", "A01", "A11"): sw_maps[a][li] = pt_s["sets"][a]
                    for a in ("A00", "A10", "A01", "A11"):
                        zs = _eval_gathered_arm(lc, 1536, it["query_ids"], sw_maps[a])
                        kr_s = compute_fp64_full_kl_no_eps(z_ref, zs)
                        if kr_s["finite_ok"]: sw_kls[dr_k][a].append(float(kr_s["kl_full_nats"]))
            del lc
            if (qi + 1) % 8 == 0:
                gc.collect(); torch.cuda.empty_cache()

        res_a[s_name] = {
            "n_queries": len(items),
            "full_fp16_acc": float(acc_full / max(1, len(items))),
            "arms": {
                a: {
                    "mean_kl_full_nats": float(np.mean(kls_m[a])) if kls_m[a] else None,
                    "mean_kl_ans_nats": float(np.mean(ans_kls_m[a])) if ans_kls_m[a] else None,
                    "acc": float(acc_m[a] / max(1, len(items))),
                    "per_query_kl_full": [round(float(x), 8) for x in kls_m[a]],
                }
                for a in ARMS_MAIN
            },
        }
        if s_name in ("between_50_75", "outside_75"):
            for dr_k in ("64", "186"):
                res_sweep[dr_k][s_name] = {a: (float(np.mean(sw_kls[dr_k][a])) if sw_kls[dr_k][a] else None) for a in ("A00", "A10", "A01", "A11")}

    # 3. Secondary Template B generalization (T=1536, delta_r=124, between + outside)
    bank_b = build_band_fact_items(enc, template="B", n_pairs_per_stratum=16, target_len=1536, band_specs=(("between_50_75", (275, 310, 345), 250, 373), ("outside_75", (480, 620, 780), 436, 1480)), seed=20261231)
    res_b = {}
    for s_name in ("between_50_75", "outside_75"):
        items = bank_b["strata"][s_name]
        bk = {a: [] for a in ("A00", "A10", "A01", "A11")}
        for qi, it in enumerate(items):
            lc, h_sc, _ = _prefill_kv_and_scores(it["prefix_ids"], need_scores=True)
            imap_full = {li: list(range(int(kc.shape[-2]))) for li, kc, _, _ in lc}
            z_ref = _eval_gathered_arm(lc, 1536, it["query_ids"], imap_full, use_hook_base=(swa_cfg is not None))
            b_maps = {a: {} for a in ("A00", "A10", "A01", "A11")}
            for li, kc, _, _ in lc:
                ll = int(kc.shape[-2])
                if ll < 4 + 249 + 124 + 249:
                    full_i = list(range(ll))
                    for a in ("A00", "A10", "A01", "A11"): b_maps[a][li] = full_i
                    continue
                sc_l = h_sc[li][-ll:] if len(h_sc[li]) >= ll else h_sc[li]
                pt = build_disjoint_recent_2x2_sets(ll, sc_l, sink_keep=4, r50=249, delta_r=124, a_total=249, seed=20261231 + qi * 131 + li)
                for a in ("A00", "A10", "A01", "A11"): b_maps[a][li] = pt["sets"][a]
            for a in ("A00", "A10", "A01", "A11"):
                za = _eval_gathered_arm(lc, 1536, it["query_ids"], b_maps[a])
                kr = compute_fp64_full_kl_no_eps(z_ref, za)
                if kr["finite_ok"]: bk[a].append(float(kr["kl_full_nats"]))
            del lc
            if (qi + 1) % 8 == 0:
                gc.collect(); torch.cuda.empty_cache()
        res_b[s_name] = {a: (float(np.mean(bk[a])) if bk[a] else None) for a in ("A00", "A10", "A01", "A11")}

    # 4. Secondary T=3840 scaling cell (< 4096 safe for all max_ctx=4096 models!), 8 pairs = 16 queries/stratum
    bank_3840 = build_band_fact_items(
        enc, template="A", n_pairs_per_stratum=8, target_len=3840,
        band_specs=(("between_50_75", (560, 638, 710), 511, 766), ("outside_75", (1100, 1500, 2000), 800, 3700)),
        seed=20261231 + 3840,
    )
    res_3840 = {}
    for s_name in ("between_50_75", "outside_75"):
        items = bank_3840["strata"][s_name]
        tk = {a: [] for a in ("A00", "A10", "A01", "A11")}
        for qi, it in enumerate(items):
            lc, h_sc, _ = _prefill_kv_and_scores(it["prefix_ids"], need_scores=True)
            imap_full = {li: list(range(int(kc.shape[-2]))) for li, kc, _, _ in lc}
            z_ref = _eval_gathered_arm(lc, 3840, it["query_ids"], imap_full, use_hook_base=(swa_cfg is not None))
            t_maps = {a: {} for a in ("A00", "A10", "A01", "A11")}
            for li, kc, _, _ in lc:
                ll = int(kc.shape[-2])
                if ll < 4 + 510 + 256 + 510:
                    full_i = list(range(ll))
                    for a in ("A00", "A10", "A01", "A11"): t_maps[a][li] = full_i
                    continue
                sc_l = h_sc[li][-ll:] if len(h_sc[li]) >= ll else h_sc[li]
                pt = build_disjoint_recent_2x2_sets(ll, sc_l, sink_keep=4, r50=510, delta_r=256, a_total=510, seed=20261231 + qi * 131 + li)
                for a in ("A00", "A10", "A01", "A11"): t_maps[a][li] = pt["sets"][a]
            for a in ("A00", "A10", "A01", "A11"):
                za = _eval_gathered_arm(lc, 3840, it["query_ids"], t_maps[a])
                kr = compute_fp64_full_kl_no_eps(z_ref, za)
                if kr["finite_ok"]: tk[a].append(float(kr["kl_full_nats"]))
            del lc
            if (qi + 1) % 4 == 0:
                gc.collect(); torch.cuda.empty_cache()
        res_3840[s_name] = {a: (float(np.mean(tk[a])) if tk[a] else None) for a in ("A00", "A10", "A01", "A11")}

    # Compute exact lineage-level primary contrasts
    bw = res_a["between_50_75"]["arms"]
    ou = res_a["outside_75"]["arms"]
    h1_v = (bw["A00"]["mean_kl_full_nats"] - bw["A10"]["mean_kl_full_nats"]) if (bw["A00"]["mean_kl_full_nats"] is not None and bw["A10"]["mean_kl_full_nats"] is not None) else None
    h2_v = (ou["A01"]["mean_kl_full_nats"] - ou["A00"]["mean_kl_full_nats"]) if (ou["A01"]["mean_kl_full_nats"] is not None and ou["A00"]["mean_kl_full_nats"] is not None) else None
    h3_v = ((ou["A11"]["mean_kl_full_nats"] - ou["A10"]["mean_kl_full_nats"]) - (ou["A01"]["mean_kl_full_nats"] - ou["A00"]["mean_kl_full_nats"])) if all(ou[k]["mean_kl_full_nats"] is not None for k in ("A00", "A10", "A01", "A11")) else None

    del model; gc.collect(); torch.cuda.empty_cache()
    print(f"  [DONE {mid}] gate={gk}/{gn} H1={h1_v} H2={h2_v} H3={h3_v} ov_med={np.median(overlap_cap_b_all) if overlap_cap_b_all else None} dt={time.time()-t0:.1f}s", flush=True)
    return {
        "model_id": mid, "family_id": fid, "group": grp, "gpu_tier": tier, "use_gpus": use_gpus,
        "revision": rev, "arch": arch0, "max_ctx": max_ctx, "sliding_window": swa_cfg,
        "kvh": int(getattr(cfg, "num_key_value_heads", 0) or getattr(cfg, "num_attention_heads", 0)),
        "head_dim": int(getattr(cfg, "head_dim", 0) or (int(getattr(cfg, "hidden_size", 0)) // max(1, int(getattr(cfg, "num_attention_heads", 1))))),
        "n_layers": int(getattr(cfg, "num_hidden_layers", 0)),
        "env_provenance": ENV_PROV,
        "hf_device_map_unique": sorted(set(dev_map_str.values())),
        "offload_layer_count": len(offload_keys),
        "sdpa_profiler": sdpa_prof,
        "fp16_finite_ok": fp16_finite_ok,
        "gate_T1536": {"k_hits": gk, "n_queries": gn, "acc": float(gk / max(1, gn)), "pass_ge_0p75_finite": gate_pass},
        "primary_contrasts": {
            "H1_plus_B_on_between_dKL": h1_v,
            "H2_minus_Alo_on_outside_dKL": h2_v,
            "H3_interaction_2x2_outside_dKL": h3_v,
        },
        "overlap_h2o50_std_cap_B_stats": {
            "n_layer_queries": len(overlap_cap_b_all),
            "mean": float(np.mean(overlap_cap_b_all)) if overlap_cap_b_all else None,
            "median": float(np.median(overlap_cap_b_all)) if overlap_cap_b_all else None,
            "max": int(np.max(overlap_cap_b_all)) if overlap_cap_b_all else None,
        },
        "a11_equals_h2o75_std_all_layers": bool(a11_eq_h2o75_all and all(a11_eq_h2o75_all)),
        "fact_span_block_counts": block_counts_acc,
        "template_A_T1536_d124": res_a,
        "secondary_sweep_T1536": res_sweep,
        "secondary_template_B_T1536": res_b,
        "secondary_scaling_T3840": res_3840,
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "OK",
    }

SPECS = json.loads(pathlib.Path("/tmp/omri_p17_specs.json").read_text("utf-8"))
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
        info = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(f"https://huggingface.co/api/models/{mc['model_id']}", headers={"User-Agent": "OMRI/1.2.2"}),
                timeout=25,
            ).read().decode("utf-8")
        )
        mc["revision"] = str(info.get("sha") or "")
        assert mc["revision"], f"Empty SHA for {mc['model_id']}"
        out.append(mc)
    return out


def _pack_omri_bundle_b64() -> str:
    bundle = {pf.relative_to(REPO_ROOT).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))}
    bundle["pyproject.toml"] = '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.2.2"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    return base64.b64encode(zlib.compress(json.dumps(bundle, sort_keys=True).encode("utf-8"), 9)).decode("ascii")


def _build_ipynb(bundle_b64: str, specs: List[Dict[str, Any]], shard_id: str) -> str:
    specs_b64 = base64.b64encode(zlib.compress(json.dumps(specs, sort_keys=True).encode("utf-8"), 9)).decode("ascii")
    cell1 = "\n".join([
        "import base64, json, pathlib, subprocess, sys, zlib",
        f"_PKG_B64 = {bundle_b64!r}",
        f"_SPEC_B64 = {specs_b64!r}",
        "pkg = pathlib.Path('/tmp/omri_p17_pkg')",
        "pkg.mkdir(parents=True, exist_ok=True)",
        "for rel, txt in json.loads(zlib.decompress(base64.b64decode(_PKG_B64)).decode('utf-8')).items():",
        "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
        "pathlib.Path('/tmp/omri_p17_specs.json').write_bytes(zlib.decompress(base64.b64decode(_SPEC_B64)))",
        f"print('[SETUP_OK] shard={shard_id} omri_v1.2.2 installed', flush=True)",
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
    kslug = f"omri-p17-{slug_ver}-{sid}"
    specs = _resolve_hf_revisions(models)
    ipynb = _build_ipynb(bundle_b64, specs, sid)
    body: Dict[str, Any] = {
        "slug": f"{acct}/{kslug}", "newTitle": f"OMRI Paper17 {kslug}", "text": ipynb,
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
                if fn.endswith(".json") and url:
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
    print(f"[P17 START] omri_v1.2.2 bundle_b64={len(b64)} B shards={[s['shard_id'] for s in sel]}", flush=True)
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
    print("[P17 ALL DONE]", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

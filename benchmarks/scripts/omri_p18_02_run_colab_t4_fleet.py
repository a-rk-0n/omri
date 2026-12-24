#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p18_02_run_colab_t4_fleet.py`

100% Homogeneous Single-Provider Headless Google Colab `Tesla T4 (sm_75)`
Parallel Fleet Runner for **OMRI v1.2.3 / Preprint #18 (`OMRI-MULTILINGUAL`)**.
  - Runs 15 DISTINCT primary full-KV lineages + 4 controls = 19 models simultaneously
    across 19 idle Colab T4 accounts (pinned `transformers==5.20.2`, ZERO Kaggle queues,
    ZERO cross-build profiler proxies!).
  - Uses detached `subprocess.Popen(..., start_new_session=True)` + lightweight 20s polling.
  - Always deletes EVERY Colab VM in `finally:` (`orphans=0`).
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
from typing import Any, Dict, List, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import colab_cloud_mcp as cm  # noqa: E402
from omri.config import atomic_write_json  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper18_shards"
LOCK = threading.Lock()
SKIP_TOKENS = {"reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json"}
PIN_TRANSFORMERS = "5.20.2"

COHORT: List[Dict[str, Any]] = [
    # 15 DISTINCT primary full-KV lineages (13/15 <= 11.3 GiB fit 100% full-GPU!)
    {"model_id": "Qwen/Qwen3-4B", "family_id": "qwen3_4b", "group": "primary_G_kv", "kvh": 8, "hd": 128, "L": 36, "max_ctx": 40960, "allow_cpu_emb": False},
    {"model_id": "unsloth/Llama-3.2-3B-Instruct", "family_id": "llama32_3b", "group": "primary_G_kv", "kvh": 8, "hd": 128, "L": 28, "max_ctx": 131072, "allow_cpu_emb": False},
    {"model_id": "HuggingFaceTB/SmolLM3-3B", "family_id": "smollm3_3b", "group": "primary_G_kv", "kvh": 4, "hd": 128, "L": 36, "max_ctx": 65536, "allow_cpu_emb": False},
    {"model_id": "nvidia/Nemotron-Mini-4B-Instruct", "family_id": "nemotron4_4b", "group": "primary_G_kv", "kvh": 8, "hd": 128, "L": 32, "max_ctx": 4096, "allow_cpu_emb": False},
    {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4_mini", "group": "primary_G_kv", "kvh": 8, "hd": 128, "L": 32, "max_ctx": 131072, "allow_cpu_emb": False},
    {"model_id": "ibm-granite/granite-3.1-2b-instruct", "family_id": "granite31_2b", "group": "primary_G_kv", "kvh": 8, "hd": 64, "L": 40, "max_ctx": 131072, "allow_cpu_emb": False},
    {"model_id": "stabilityai/stablelm-zephyr-3b", "family_id": "stablelm3_3b", "group": "primary_G_kv", "kvh": 32, "hd": 80, "L": 32, "max_ctx": 4096, "allow_cpu_emb": False},
    {"model_id": "tiiuae/Falcon3-3B-Instruct", "family_id": "falcon3_3b", "group": "primary_G_kv", "kvh": 4, "hd": 256, "L": 22, "max_ctx": 32768, "allow_cpu_emb": False},
    {"model_id": "01-ai/Yi-1.5-6B-Chat", "family_id": "yi15_6b", "group": "primary_G_kv", "kvh": 4, "hd": 128, "L": 32, "max_ctx": 4096, "allow_cpu_emb": False},
    {"model_id": "allenai/OLMo-2-0425-1B-Instruct", "family_id": "olmo2_1b", "group": "primary_G_kv", "kvh": 16, "hd": 128, "L": 16, "max_ctx": 4096, "allow_cpu_emb": False},
    {"model_id": "sbintuitions/sarashina2.2-3b-instruct-v0.1", "family_id": "sarashina22_3b", "group": "primary_G_kv", "kvh": 8, "hd": 160, "L": 32, "max_ctx": 8192, "allow_cpu_emb": False},
    {"model_id": "h2oai/h2o-danube3-4b-chat", "family_id": "danube3_4b", "group": "primary_G_kv", "kvh": 8, "hd": 120, "L": 24, "max_ctx": 8192, "allow_cpu_emb": False},
    {"model_id": "bigscience/bloomz-3b", "family_id": "bloomz_3b", "group": "primary_G_kv", "kvh": 32, "hd": 80, "L": 30, "max_ctx": 4096, "allow_cpu_emb": False, "is_alibi": True},
    {"model_id": "deepseek-ai/deepseek-llm-7b-chat", "family_id": "deepseek_7b", "group": "primary_G_kv", "kvh": 32, "hd": 128, "L": 30, "max_ctx": 4096, "allow_cpu_emb": True},
    {"model_id": "unsloth/mistral-7b-instruct-v0.3", "family_id": "mistral_7b", "group": "primary_G_kv", "kvh": 8, "hd": 128, "L": 32, "max_ctx": 32768, "allow_cpu_emb": True},
    # 4 Controls (excluded from primary Holm(3))
    {"model_id": "unsloth/gemma-2-2b-it", "family_id": "gemma2_2b_swa", "group": "swa_control", "swa": 4096, "kvh": 4, "hd": 256, "L": 26, "max_ctx": 8192, "allow_cpu_emb": False},
    {"model_id": "bigcode/starcoder2-3b", "family_id": "starcoder2_3b_swa", "group": "swa_control", "swa": 4096, "kvh": 2, "hd": 128, "L": 30, "max_ctx": 16384, "allow_cpu_emb": False},
    {"model_id": "unsloth/gemma-3-4b-it", "family_id": "gemma3_4b_swa", "group": "nonfinite_fp16_control", "swa": 1024, "kvh": 4, "hd": 256, "L": 34, "max_ctx": 131072, "allow_cpu_emb": False},
    {"model_id": "AntonV/mamba2-2.7b-hf", "family_id": "mamba2_0kv", "group": "zero_kv_control", "kvh": 0, "hd": 64, "L": 64, "max_ctx": 4096, "allow_cpu_emb": False},
]


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", mid)


REMOTE_RUNNER_PY = r'''
import gc, hashlib, inspect, json, math, os, pathlib, re, shutil, subprocess, sys, time, traceback
import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from omri.core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.instruments.isolated_recent_mri import compute_fp64_full_kl_no_eps
from omri.instruments.kv_fracture_mri import apply_kivi_or_wrong_axis_to_tensors, verify_kivi_fact_flush_invariant
from omri.instruments.multilingual_mri import (
    LANGUAGES,
    build_in_situ_cross_lingual_code_pool,
    build_multilingual_gate_items,
    build_multilingual_regime_a_items,
    build_native_script_control_items,
    build_regime_b_and_en_len_matched_items,
    compute_fp64_gold_nll_and_entropy,
    compute_h2o_502_keep_and_fact_overlap,
    decompose_fertility_vs_length,
    measure_parallel_corpus_fertility,
    verify_multilingual_tokenizer_integrity,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUT_DIR = pathlib.Path("/tmp/paper18_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPEC = json.loads(pathlib.Path("/tmp/omri_p18_spec.json").read_text("utf-8"))

try:
    import triton
    TRITON_VER = str(triton.__version__)
except Exception:
    TRITON_VER = "NONE"

def _collect_env_provenance():
    pf = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    pf_lines = pf.stdout.splitlines()
    pf_sha = hashlib.sha256("\n".join(pf_lines).encode("utf-8")).hexdigest()
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    caps = [f"sm_{torch.cuda.get_device_capability(i)[0]}{torch.cuda.get_device_capability(i)[1]}" for i in range(torch.cuda.device_count())]
    return {
        "provider": "colab_1xt4",
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(torch.version.cuda),
        "triton_version": TRITON_VER,
        "transformers_version": str(transformers.__version__),
        "python_version": sys.version.splitlines()[0],
        "gpu_count": torch.cuda.device_count(),
        "gpu_capabilities": caps,
        "gpu_uuid": (smi.stdout.strip().split(",")[0].strip() if smi.stdout.strip() else "unknown"),
        "nvidia_smi_csv": smi.stdout.strip(),
        "sdpa_flags": {
            "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
            "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
            "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
            "cudnn_sdp_enabled": bool(getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: None)()),
        },
        "pip_freeze": pf_lines,
        "pip_freeze_count": len(pf_lines),
        "pip_freeze_sha256": pf_sha,
    }

ENV_PROV = _collect_env_provenance()
print(f"[ENV] torch={ENV_PROV['torch_version']} triton={TRITON_VER} tf={ENV_PROV['transformers_version']} pf_sha={ENV_PROV['pip_freeze_sha256'][:12]}", flush=True)

_ORIG_SDPA = ALL_ATTENTION_FUNCTIONS.get("sdpa")
_ORIG_EAGER = ALL_ATTENTION_FUNCTIONS.get("eager")
_P18 = {"mode": "native", "h2o": {}, "seq_h2o": [], "cfg_softcap": None, "cfg_swa": None, "layer_types": None, "q_block": 128}
if _ORIG_EAGER is None:
    def _ORIG_EAGER(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        n_r = int(query.shape[1]) // int(key.shape[1])
        kk = key.repeat_interleave(n_r, dim=1) if n_r > 1 else key
        vv = value.repeat_interleave(n_r, dim=1) if n_r > 1 else value
        sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
        w = torch.matmul(query, kk.transpose(-1, -2)) * sc
        sc_c = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P18["cfg_softcap"]
        if sc_c is not None and float(sc_c) > 0.0:
            w = float(sc_c) * torch.tanh(w / float(sc_c))
        if attention_mask is not None:
            w = w + attention_mask[:, :, :, :w.shape[-1]]
        w = torch.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(w, vv).transpose(1, 2).contiguous(), w

def _p18_attn_dispatch(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    if _P18["mode"] == "score_h2o":
        t_k = int(key.shape[-2]); t_q = int(query.shape[-2]); d = int(query.shape[-1])
        h_q = int(query.shape[1]); h_kv = int(key.shape[1])
        eff_scale = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(d))))
        sc_val = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P18["cfg_softcap"]
        swa_l = getattr(module, "sliding_window", None)
        if swa_l is None and _P18["cfg_swa"] is not None:
            if bool(getattr(module, "is_sliding", False)):
                swa_l = int(_P18["cfg_swa"])
            elif _P18["layer_types"] and 0 <= li_m < len(_P18["layer_types"]) and _P18["layer_types"][li_m] == "sliding_attention":
                swa_l = int(_P18["cfg_swa"])
        dev = query.device; orig_dt = query.dtype; n_rep = h_q // h_kv
        k_fp = key[0].float(); v_fp = value[0].float()
        if n_rep > 1:
            k_fp = k_fp.repeat_interleave(n_rep, dim=0); v_fp = v_fp.repeat_interleave(n_rep, dim=0)
        k_t = k_fp.transpose(-1, -2).contiguous()
        h2o_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
        k_idx = torch.arange(t_k, device=dev).unsqueeze(0)
        off_qk = t_k - t_q
        blk = max(1, int(_P18["q_block"]))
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
        sh = h2o_acc.detach().cpu().numpy().astype(np.float64)
        _P18["h2o"][li_m] = sh
        _P18["seq_h2o"].append((li_m, sh))
        return torch.cat(out_chunks, dim=1).transpose(0, 1).unsqueeze(0).contiguous(), None
    t_k_n = int(key.shape[-2]); t_q_n = int(query.shape[-2])
    if (attention_mask is not None and int(attention_mask.shape[-1]) != t_k_n) or (attention_mask is None and t_q_n < t_k_n):
        dt_n, dev_n = query.dtype, query.device
        neg_n = torch.finfo(dt_n).min
        qp_n = torch.arange(t_k_n - t_q_n, t_k_n, device=dev_n).unsqueeze(1)
        ki_n = torch.arange(t_k_n, device=dev_n).unsqueeze(0)
        bad_n = ki_n > qp_n
        swa_n = getattr(module, "sliding_window", None)
        if swa_n is None and _P18["cfg_swa"] is not None:
            if bool(getattr(module, "is_sliding", False)) or (_P18["layer_types"] and 0 <= li_m < len(_P18["layer_types"]) and _P18["layer_types"][li_m] == "sliding_attention"):
                swa_n = int(_P18["cfg_swa"])
        if swa_n is not None and int(swa_n) > 0:
            bad_n = bad_n | ((qp_n - ki_n) >= int(swa_n))
        attention_mask = torch.zeros((1, 1, t_q_n, t_k_n), dtype=dt_n, device=dev_n).masked_fill(bad_n.unsqueeze(0).unsqueeze(0), neg_n)
    if _P18["cfg_softcap"] is not None:
        return _ORIG_EAGER(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    return _ORIG_SDPA(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as _MFS
    _MFS["omri_p18_hook"] = _MFS["sdpa"]
except Exception:
    pass
try:
    ALL_ATTENTION_FUNCTIONS.register("omri_p18_hook", _p18_attn_dispatch)
except Exception:
    ALL_ATTENTION_FUNCTIONS["omri_p18_hook"] = _p18_attn_dispatch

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

def _build_cache(lc, keep_idx_by_layer=None, kivi_fn=None):
    dc = DynamicCache()
    for li, k_cpu, v_cpu, orig_dev in lc:
        k = k_cpu.to(orig_dev, non_blocking=False)
        v = v_cpu.to(orig_dev, non_blocking=False)
        if keep_idx_by_layer is not None:
            it = torch.tensor(keep_idx_by_layer[li], dtype=torch.long, device=orig_dev)
            k = k.index_select(-2, it).contiguous()
            v = v.index_select(-2, it).contiguous()
        if kivi_fn is not None:
            k, v = kivi_fn(li, k, v)
        dc.update(k, v, li)
    return dc

def _profile_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, pref_ids, suf_ids, is_alibi=False):
    out = {"native_impl": native_impl, "prefill_top_kernels": [], "decode_top_kernels": [], "error": None}
    try:
        _P18["mode"] = "native"; _set_attn_impl(model, native_impl)
        t_p = torch.tensor([pref_ids], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            o0 = call_model_with_cache(model, t_p, None, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        del o0; torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof_p:
            with torch.no_grad():
                op = call_model_with_cache(model, t_p, None, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        avgs_p = sorted(prof_p.key_averages(), key=lambda e: -float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))))
        out["prefill_top_kernels"] = [
            {"name": str(e.key)[:160], "cuda_us": round(float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))), 1), "count": int(e.count)}
            for e in avgs_p[:24]
            if any(k in str(e.key).lower() for k in ("fmha", "efficient", "flash", "attention", "softmax", "bmm", "gemm", "matmul", "sdpa"))
        ][:12]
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
        if has_cpos and not is_alibi: ex["cache_position"] = torch.arange(502, 502 + len(suf_ids), dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi: ex["position_ids"] = torch.arange(len(pref_ids), len(pref_ids) + len(suf_ids), dtype=torch.long, device=input_dev).unsqueeze(0)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof_d:
            with torch.no_grad():
                _ = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
        avgs_d = sorted(prof_d.key_averages(), key=lambda e: -float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))))
        out["decode_top_kernels"] = [
            {"name": str(e.key)[:160], "cuda_us": round(float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))), 1), "count": int(e.count)}
            for e in avgs_d[:24]
            if any(k in str(e.key).lower() for k in ("fmha", "efficient", "flash", "attention", "softmax", "bmm", "gemm", "matmul", "sdpa"))
        ][:12]
        del dc; torch.cuda.synchronize()
    except Exception as exc:
        out["error"] = str(exc)[:300]
    return out

def _mean_or_none(vals):
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    return (float(np.mean(v)) if v else None)

def _run():
    t0 = time.time()
    mid, fid, grp, rev = SPEC["model_id"], SPEC["family_id"], SPEC["group"], SPEC["revision"]
    swa_cfg = SPEC.get("swa")
    is_alibi = bool(SPEC.get("is_alibi"))
    allow_cpu_emb = bool(SPEC.get("allow_cpu_emb"))
    tok = None
    _tok_errs = []

    def _verify_cand_tok(cand_obj, tag_name):
        if cand_obj is None:
            raise RuntimeError("None tokenizer")
        if type(cand_obj).__module__.startswith("tokenizers"):
            class _RawRustTokAdapter:
                def __init__(self, rtk): self._rtk = rtk
                def encode(self, text, add_special_tokens=False): return list(self._rtk.encode(str(text), add_special_tokens=False).ids)
                def decode(self, ids, skip_special_tokens=True): return str(self._rtk.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens))
            w_tok = _RawRustTokAdapter(cand_obj)
        else:
            w_tok = cand_obj
        if grp != "zero_kv_control":
            ef = lambda s: [int(x) for x in w_tok.encode(s, add_special_tokens=False)]
            df = (lambda ids: str(w_tok.decode(ids, skip_special_tokens=True))) if hasattr(w_tok, "decode") else None
            chk = verify_multilingual_tokenizer_integrity(ef, decode_fn=df)
            print(f"  [TOK INTEGRITY OK] {mid} ({tag_name}): {chk['sample_two_word_tokens_by_lang']}", flush=True)
        return w_tok

    def _load_raw_rust_tokenizer():
        import tokenizers as _rust_tok_mod
        from huggingface_hub import hf_hub_download as _hf_dl_tj
        _tj_p = _hf_dl_tj(repo_id=mid, filename="tokenizer.json", revision=rev)
        return _rust_tok_mod.Tokenizer.from_file(_tj_p)

    def _load_pretrained_fast_from_json():
        from huggingface_hub import hf_hub_download as _hf_dl_tj
        from transformers import PreTrainedTokenizerFast as _PTFast
        _tj_p = _hf_dl_tj(repo_id=mid, filename="tokenizer.json", revision=rev)
        return _PTFast(tokenizer_file=_tj_p)

    for _tag_n, _tok_fn in (
        ("AutoTokenizer(fast)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False)),
        ("tokenizers.Tokenizer(tokenizer.json)", _load_raw_rust_tokenizer),
        ("PreTrainedTokenizerFast(tokenizer.json)", _load_pretrained_fast_from_json),
        ("AutoTokenizer(slow)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False, use_fast=False)),
        ("LlamaTokenizer(legacy=False)", lambda: __import__("transformers", fromlist=["LlamaTokenizer"]).LlamaTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False, legacy=False)),
        ("LlamaTokenizer(legacy=True)", lambda: __import__("transformers", fromlist=["LlamaTokenizer"]).LlamaTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False, legacy=True)),
    ):
        try:
            tok = _verify_cand_tok(_tok_fn(), _tag_n)
            break
        except Exception as _te:
            _tok_errs.append(f"{_tag_n}:{repr(_te)[:160]}")
    if tok is None:
        # transformers 5.20.2 routes binary SentencePiece tokenizer.model files through TikTokenConverter on sarashina2.2.
        # Use pre-installed sentencepiece directly (0 pip installs, identical pip_freeze_sha256) and assert vocab + 5-lang parity!
        import sentencepiece as _sp_mod
        from huggingface_hub import hf_hub_download as _hf_dl
        try:
            _spm_path = _hf_dl(repo_id=mid, filename="tokenizer.model", revision=rev)
        except Exception as _sp_err:
            raise RuntimeError(f"All tokenizer loaders failed on {mid}: {_tok_errs}; sp_err={_sp_err}") from _sp_err
        _sp = _sp_mod.SentencePieceProcessor(model_file=_spm_path)
        _cfg_tmp = AutoConfig.from_pretrained(mid, revision=rev, trust_remote_code=False)
        _cfg_vs = int(getattr(_cfg_tmp, "vocab_size", 0) or 0)
        assert _sp.get_piece_size() == _cfg_vs, f"SP vocab mismatch on {mid}: {_sp.get_piece_size()} vs {_cfg_vs}"
        class _SPTokAdapter:
            def __init__(self, sp): self._sp = sp
            def encode(self, text, add_special_tokens=False): return list(self._sp.encode(str(text), out_type=int))
            def decode(self, ids, skip_special_tokens=True): return str(self._sp.decode([int(i) for i in ids]))
        tok = _verify_cand_tok(_SPTokAdapter(_sp), "SentencePieceProcessor(tokenizer.model)")
        print(f"  [TOK FALLBACK] {mid}: loaded via pre-installed sentencepiece ({_sp.get_piece_size()} pieces, exact cfg parity)", flush=True)
    cfg = AutoConfig.from_pretrained(mid, revision=rev, trust_remote_code=False)
    sc_val = getattr(cfg, "attn_logit_softcapping", None) or getattr(cfg, "attn_logit_softcap", None)
    if sc_val is None and hasattr(cfg, "text_config"):
        sc_val = getattr(cfg.text_config, "attn_logit_softcapping", None)
    _P18["cfg_softcap"] = float(sc_val) if (sc_val is not None and float(sc_val) > 0.0) else None
    _P18["cfg_swa"] = int(swa_cfg) if swa_cfg is not None else None
    _P18["layer_types"] = list(getattr(cfg, "layer_types", None) or (getattr(getattr(cfg, "text_config", None), "layer_types", None) or [])) or None
    native_impl = "eager" if (_P18["cfg_softcap"] is not None or is_alibi) else "sdpa"

    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    base_kw = {"revision": rev, "dtype": torch.float16, "trust_remote_code": False, "low_cpu_mem_usage": True}
    if grp == "zero_kv_control" or native_impl == "eager":
        base_kw["attn_implementation"] = "eager"
    else:
        base_kw["attn_implementation"] = "sdpa"

    embed_head_on_cpu = False
    try:
        try:
            model = AutoModelForCausalLM.from_pretrained(mid, device_map={"": 0}, **base_kw)
        except TypeError:
            base_kw["torch_dtype"] = base_kw.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(mid, device_map={"": 0}, **base_kw)
    except Exception as exc_load:
        if not allow_cpu_emb:
            raise
        print(f"  [CPU EMB BOUNDARY FALLBACK] {mid}: {str(exc_load)[:140]}", flush=True)
        gc.collect(); torch.cuda.empty_cache()
        cpu_kw = dict(base_kw)
        model = AutoModelForCausalLM.from_pretrained(mid, **cpu_kw)
        # Keep EVERY transformer block on cuda:0; place ONLY embed_tokens & lm_head on CPU!
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            model.model.embed_tokens.to("cpu")
            for lyr in model.model.layers:
                lyr.to("cuda:0")
            if hasattr(model.model, "norm") and model.model.norm is not None:
                model.model.norm.to("cuda:0")
            if hasattr(model.model, "rotary_emb") and model.model.rotary_emb is not None:
                model.model.rotary_emb.to("cuda:0")
            if hasattr(model, "lm_head") and model.lm_head is not None:
                model.lm_head.to("cpu", dtype=torch.float32)
            # Wire clean forward hooks transferring boundary activations seamlessly
            _dev_orig_emb = model.model.embed_tokens.forward
            def _emb_fwd(*a, **kw):
                return _dev_orig_emb(*[x.to("cpu") if torch.is_tensor(x) else x for x in a], **{k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in kw.items()}).to("cuda:0")
            model.model.embed_tokens.forward = _emb_fwd
            _dev_orig_lm = model.lm_head.forward
            def _lm_fwd(*a, **kw):
                return _dev_orig_lm(*[x.to("cpu", dtype=torch.float32) if torch.is_tensor(x) else x for x in a], **{k: (v.to("cpu", dtype=torch.float32) if torch.is_tensor(v) else v) for k, v in kw.items()}).to("cuda:0")
            model.lm_head.forward = _lm_fwd
            embed_head_on_cpu = True
        else:
            raise
    model.eval()
    # Assert strictly 0 transformer decoder layers offloaded!
    n_tf_off = 0
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        for lyr in model.model.layers:
            for p in lyr.parameters():
                if p.device.type != "cuda":
                    n_tf_off += 1
                    break
    assert n_tf_off == 0, f"FORBIDDEN transformer layer offload on {mid}: n_tf_off={n_tf_off}"

    # Verify input embedding device & actual parameter placements
    dev_map_raw = getattr(model, "hf_device_map", None) or {}
    if dev_map_raw:
        dm_unique = sorted(set(str(v) for v in dev_map_raw.values()))
    else:
        dm_unique = ["0,cpu" if embed_head_on_cpu else "0"]
    input_dev = torch.device("cpu" if embed_head_on_cpu else "cuda:0")
    arch0 = str((getattr(cfg, "architectures", None) or ["unknown"])[0])
    attn_idx_cfg = infer_configured_attention_layer_indices(cfg)
    enc = lambda s: list(tok.encode(s, add_special_tokens=False))
    fwd_sig = inspect.signature(model.forward).parameters
    has_ltk = "logits_to_keep" in fwd_sig
    has_cpos = "cache_position" in fwd_sig
    has_pos = "position_ids" in fwd_sig

    # Zero-KV Mamba2 control
    if grp == "zero_kv_control" or (attn_idx_cfg is not None and len(attn_idx_cfg) == 0):
        t_in = torch.tensor([enc("Ledger Records: Entry ALPHA-7 holds code: B.")], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            z1 = model(t_in, use_cache=True).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
            z2 = model(t_in, use_cache=True).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        kl_z = compute_fp64_full_kl_no_eps(z1, z2)
        return {
            "model_id": mid, "family_id": fid, "group": grp, "revision": rev, "arch": arch0,
            "env_provenance": ENV_PROV, "hf_device_map_unique": dm_unique,
            "n_transformer_layers_offloaded": 0, "embed_head_on_cpu": embed_head_on_cpu,
            "attn_implementation_used": "eager_ssm", "inferred_attn_layer_count": 0,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
            "fp16_finite_ok": bool(kl_z["finite_ok"]), "max_noop_diff": float(np.max(np.abs(z1 - z2))),
            "noop_kl_nats": kl_z["kl_full_nats"], "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    # Build code pool & fertility BEFORE GPU evals
    pool_info = build_in_situ_cross_lingual_code_pool(enc, langs=LANGUAGES, min_needed=8)
    fertility = measure_parallel_corpus_fertility(enc, n_records=36, seed_off=11)
    print(f"  [POOL] {mid}: kind={pool_info['pool_kind']} n={pool_info['n_codes']} | F={ {k: round(v,3) for k,v in fertility['expansion_ratio_F_vs_EN'].items()} }", flush=True)

    # Disjoint Immutable Competence Gate (32 pairs = 64 queries per language, full_fp16 ONLY!)
    gate_bank = build_multilingual_gate_items(enc, pool_info, n_pairs=32, target_len=1536, seed=20270107)
    # Capture actual in-situ profiler trace on EN gate item #0
    sdpa_prof = _profile_kernels(
        model, input_dev, has_ltk, has_cpos, has_pos, native_impl,
        gate_bank["EN"][0]["prefix_ids"], gate_bank["EN"][0]["query_ids"], is_alibi=is_alibi,
    )
    print(f"  [PROF] {mid} ({native_impl}): P={[k['name'][:32] for k in sdpa_prof['prefill_top_kernels'][:3]]} | err={sdpa_prof['error']}", flush=True)

    # Monkeypatch ALiBi BloomAttention if needed so we still get exact Q-blocked H2O scores!
    bloom_patched = False
    if is_alibi:
        _bloom_orig_fwds = []
        for l_i, blk_m in enumerate(model.transformer.h):
            att_m = blk_m.self_attention
            orig_f = att_m.forward
            _bloom_orig_fwds.append((att_m, orig_f))
            def _make_bf(li_cap, att_cap, orig_cap):
                def _bf(hidden_states, residual, alibi, attention_mask, layer_past=None, head_mask=None, use_cache=False, output_attentions=False, cache_position=None, **kw):
                    if _P18["mode"] == "score_h2o":
                        res_t = orig_cap(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=True, cache_position=cache_position, **kw)
                        # res_t = (output_tensor, present_or_attn, attn_probs)
                        aw = res_t[-1]
                        if torch.is_tensor(aw) and aw.ndim >= 2:
                            sc_np = torch.nan_to_num(aw.float(), nan=0.0).sum(dim=tuple(range(aw.ndim - 1))).detach().cpu().numpy().astype(np.float64)
                            _P18["h2o"][li_cap] = sc_np
                            _P18["seq_h2o"].append((li_cap, sc_np))
                        return res_t if output_attentions else (res_t[:-1] + (None,) if isinstance(res_t, tuple) and len(res_t) >= 2 else res_t)
                    return orig_cap(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions, cache_position=cache_position, **kw)
                return _bf
            att_m.forward = _make_bf(l_i, att_m, orig_f)
        bloom_patched = True

    def _run_full_logits(pref_ids, q_ids):
        _P18["mode"] = "native"; _set_attn_impl(model, native_impl)
        t_all = torch.tensor([list(pref_ids) + list(q_ids)], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            o = call_model_with_cache(model, t_all, None, use_cache=False, **({"logits_to_keep": 1} if has_ltk else {}))
        return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)

    def _prefill_kv_and_scores(pref_ids, need_scores=True):
        _P18["mode"] = "score_h2o" if need_scores else "native"
        _P18["h2o"] = {}; _P18["seq_h2o"] = []
        _P18["q_block"] = 256 if len(pref_ids) > 2048 else 128
        if not is_alibi:
            _set_attn_impl(model, "omri_p18_hook" if need_scores else native_impl)
        t_in = torch.tensor([list(pref_ids)], dtype=torch.long, device=input_dev)
        try:
            with torch.no_grad():
                bm = getattr(model, "model", None) or getattr(model, "transformer", None)
                if bm is not None:
                    op = bm(input_ids=t_in, use_cache=True)
                else:
                    op = model(t_in, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        finally:
            _P18["mode"] = "native"
            if not is_alibi:
                _set_attn_impl(model, native_impl)
        insp = inspect_past_key_values(op.past_key_values, config=cfg, model=model, strict=False)
        lc = [(e.model_layer_idx, e.keys.detach().cpu(), e.values.detach().cpu(), e.keys.device) for e in insp.attention_layers]
        h_sc = dict(_P18["h2o"])
        insp_keys = sorted(li for li, _, _, _ in lc)
        if need_scores and set(insp_keys) != set(h_sc.keys()):
            sq_h = list(_P18["seq_h2o"])
            assert len(sq_h) == len(insp_keys), f"H2O score layer mismatch {mid}: {len(sq_h)} vs {len(insp_keys)}"
            h_sc = {dst_li: sc_i for dst_li, (_, sc_i) in zip(insp_keys, sq_h)}
        del op, insp
        return lc, h_sc

    def _run_suf(lc, p_len, q_ids, keep_idx_by_layer=None, kivi_fn=None, cache_pos_start=None):
        _P18["mode"] = "native"
        if not is_alibi:
            _set_attn_impl(model, native_impl)
        dc = _build_cache(lc, keep_idx_by_layer=keep_idx_by_layer, kivi_fn=kivi_fn)
        t_s = torch.tensor([list(q_ids)], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk: ex["logits_to_keep"] = 1
        if has_cpos and not is_alibi:
            cs = int(p_len if cache_pos_start is None else cache_pos_start)
            ex["cache_position"] = torch.arange(cs, cs + len(q_ids), dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi:
            ex["position_ids"] = torch.arange(int(p_len), int(p_len) + len(q_ids), dtype=torch.long, device=input_dev).unsqueeze(0)
        try:
            with torch.no_grad():
                o = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
            return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        finally:
            del dc

    def _score_native_teacher_forced_nll(lc, p_len, q_ids, tgt_ids, keep_idx_by_layer=None, kivi_fn=None, cache_pos_start=None):
        _P18["mode"] = "native"
        if not is_alibi:
            _set_attn_impl(model, native_impl)
        dc = _build_cache(lc, keep_idx_by_layer=keep_idx_by_layer, kivi_fn=kivi_fn)
        seq = list(q_ids) + list(tgt_ids[:-1])
        t_s = torch.tensor([seq], dtype=torch.long, device=input_dev)
        ex = {}
        if has_cpos and not is_alibi:
            cs = int(p_len if cache_pos_start is None else cache_pos_start)
            ex["cache_position"] = torch.arange(cs, cs + len(seq), dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi:
            ex["position_ids"] = torch.arange(int(p_len), int(p_len) + len(seq), dtype=torch.long, device=input_dev).unsqueeze(0)
        try:
            with torch.no_grad():
                o = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
            n_t = len(tgt_ids)
            l_np = o.logits[0, -n_t:, :].detach().float().cpu().numpy().astype(np.float64)
            if not np.all(np.isfinite(l_np)):
                return None
            nll_sum = 0.0
            for j, tid_j in enumerate(tgt_ids):
                rj = l_np[j]
                mj = float(np.max(rj))
                sj = rj - mj
                lp = sj - math.log(float(np.sum(np.exp(sj))))
                nll_sum += float(-lp[int(tid_j)])
            return nll_sum
        finally:
            del dc

    # 1. Immutable Per-Language Competence Gate (strictly BEFORE any eviction/quant!)
    gate_res = {}
    all_finite_ok = True
    for lg in LANGUAGES:
        hits = 0; fin = 0
        for it in gate_bank[lg]:
            zl = _run_full_logits(it["prefix_ids"], it["query_ids"])
            if np.all(np.isfinite(zl)):
                fin += 1
                if int(np.argmax(zl)) == int(it["gold_tid"]):
                    hits += 1
            else:
                all_finite_ok = False
        n_q = len(gate_bank[lg])
        gate_res[lg] = {"k_hits": hits, "n_queries": n_q, "n_finite": fin, "acc": hits / max(1, n_q), "pass_48_of_64": bool(hits >= 48 and fin == n_q)}
    print(f"  [GATE] {mid}: { {lg: str(v['k_hits']) + '/' + str(v['n_queries']) for lg, v in gate_res.items()} } finite={all_finite_ok}", flush=True)

    # Known non-finite FP16 control (gemma-3-4b-it on sm_75): abort heavy evals cleanly after recording gate!
    if grp == "nonfinite_fp16_control" and not all_finite_ok:
        return {
            "model_id": mid, "family_id": fid, "group": grp, "revision": rev, "arch": arch0,
            "env_provenance": ENV_PROV, "hf_device_map_unique": dm_unique,
            "n_transformer_layers_offloaded": 0, "embed_head_on_cpu": embed_head_on_cpu,
            "attn_implementation_used": native_impl, "sdpa_profiler": sdpa_prof,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
            "pool_info": {"pool_kind": pool_info["pool_kind"], "n_codes": pool_info["n_codes"]},
            "fertility": fertility, "gate_per_lang": gate_res, "fp16_finite_ok": False,
            "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    # Verify model KV geometry from 1 prefill
    sample_lc, _ = _prefill_kv_and_scores(gate_bank["EN"][0]["prefix_ids"], need_scores=False)
    k0 = sample_lc[0][1]
    kvh_obs, hd_obs, n_lay_obs = int(k0.shape[1]), int(k0.shape[3]), len(sample_lc)
    del sample_lc

    # 2. Regime A: Token-Matched (T=1536, K=502 [S=4, R=249, A=249], d_mid in {550,650,820} + inside_rec d=100)
    reg_a_bank = build_multilingual_regime_a_items(enc, pool_info, n_pairs_mid=16, n_pairs_rec=4, target_len=1536, seed=20261231)
    kivi_fn = lambda _li, k, v: apply_kivi_or_wrong_axis_to_tensors(k, v, bits=4, group_size=32, residual_len=32, wrong_axis=False)[:2]

    regime_a_out = {}
    for lg in LANGUAGES:
        regime_a_out[lg] = {}
        for st_name in ("mid_evict", "inside_rec"):
            items = reg_a_bank[lg][st_name]
            arms_data = {a: {"kl": [], "dnll": [], "acc": [], "base_ent": [], "fin": 0} for a in ("h2o_502", "streaming_502", "kivi_int4")}
            full_acc = []
            ov_fkept, ov_vin, ov_vrnk, ov_vrnkn = [], [], [], []
            kivi_flush_ok = True
            for it in items:
                p_ids = it["prefix_ids"]; q_ids = it["query_ids"]; gtid = int(it["gold_tid"])
                lc, h_sc = _prefill_kv_and_scores(p_ids, need_scores=True)
                z_ref = _run_suf(lc, len(p_ids), q_ids, keep_idx_by_layer=None, kivi_fn=None)
                if np.all(np.isfinite(z_ref)):
                    full_acc.append(int(int(np.argmax(z_ref)) == gtid))
                else:
                    all_finite_ok = False
                # Verify KIVI flush invariant (facts outside trailing 64-tok residual)
                if st_name == "mid_evict":
                    inv = verify_kivi_fact_flush_invariant(len(p_ids), it["fact_span_indices"], sliding_window=swa_cfg)
                    if not inv["all_facts_flushed_into_kivi_quantized_block"]:
                        kivi_flush_ok = False
                # h2o_502 keep indices + exact per-layer fact/value overlap & H2O rank telemetry!
                keep_h2o = {}
                for li, _, _, _ in lc:
                    ov = compute_h2o_502_keep_and_fact_overlap(len(p_ids), h_sc[li], it["fact_span_indices"], it["value_token_index"], keep_tokens=502, sink_keep=4, recent_keep=249)
                    keep_h2o[li] = ov["keep_indices"]
                    ov_fkept.append(ov["fact_span_kept_frac"])
                    ov_vin.append(ov["value_tok_in_arm"])
                    if ov["value_tok_attn_rank"] is not None:
                        ov_vrnk.append(ov["value_tok_attn_rank"])
                        ov_vrnkn.append(ov["value_tok_attn_rank_norm"])
                keep_stream = {li: ([0, 1, 2, 3] + list(range(len(p_ids) - 498, len(p_ids)))) for li, _, _, _ in lc}
                for a_name, kmap, kfn, cstart in (
                    ("h2o_502", keep_h2o, None, 502),
                    ("streaming_502", keep_stream, None, 502),
                    ("kivi_int4", None, kivi_fn, len(p_ids)),
                ):
                    z_arm = _run_suf(lc, len(p_ids), q_ids, keep_idx_by_layer=kmap, kivi_fn=kfn, cache_pos_start=cstart)
                    kl_r = compute_fp64_full_kl_no_eps(z_ref, z_arm)
                    gn_r = compute_fp64_gold_nll_and_entropy(z_ref, z_arm, gtid)
                    if kl_r["finite_ok"] and gn_r["finite_ok"]:
                        arms_data[a_name]["fin"] += 1
                        arms_data[a_name]["kl"].append(kl_r["kl_full_nats"])
                        arms_data[a_name]["dnll"].append(gn_r["dnll_gold_nats"])
                        arms_data[a_name]["acc"].append(int(gn_r["arm_top1_is_gold"]))
                        arms_data[a_name]["base_ent"].append(gn_r["base_entropy_nats"])
                    else:
                        all_finite_ok = False
                del lc
            regime_a_out[lg][st_name] = {
                "n_queries": len(items),
                "full_acc": _mean_or_none(full_acc),
                "kivi_flush_ok": kivi_flush_ok,
                "h2o_502_overlap": {
                    "fact_span_kept_frac_mean": _mean_or_none(ov_fkept),
                    "value_tok_in_arm_frac": _mean_or_none(ov_vin),
                    "value_tok_attn_rank_mean": _mean_or_none(ov_vrnk),
                    "value_tok_attn_rank_norm_mean": _mean_or_none(ov_vrnkn),
                },
                "arms": {
                    a: {
                        "n_finite": d["fin"],
                        "mean_kl_full_nats": _mean_or_none(d["kl"]),
                        "mean_dnll_gold_nats": _mean_or_none(d["dnll"]),
                        "acc": _mean_or_none(d["acc"]),
                        "mean_base_entropy_nats": _mean_or_none(d["base_ent"]),
                    }
                    for a, d in arms_data.items()
                },
            }
    print(f"  [REG_A OK] {mid} H2O_502 mid KL={ {lg: round(regime_a_out[lg]['mid_evict']['arms']['h2o_502']['mean_kl_full_nats'] or -1, 3) for lg in LANGUAGES} }", flush=True)

    # 3. Regime B (Parallel Semantic Corpus N=36) + Mandatory EN_len_matched Control (E_L*)
    reg_b_bank = build_regime_b_and_en_len_matched_items(enc, pool_info, fertility, n_pairs=8, max_seq_cap=3840, seed=20270209)
    k_b1 = int(reg_b_bank["K_B1_fixed"])
    k_b2_map = reg_b_bank["K_B2_prop"]
    def _eval_h2o_set(items_list, k_fixed, k_prop=None):
        kl_b1, kl_b2, acc_b1, acc_b2 = [], [], [], []
        for it in items_list:
            p_ids = it["prefix_ids"]; q_ids = it["query_ids"]; gtid = int(it["gold_tid"])
            lc, h_sc = _prefill_kv_and_scores(p_ids, need_scores=True)
            z_ref = _run_suf(lc, len(p_ids), q_ids, None, None)
            km1 = {li: compute_h2o_502_keep_and_fact_overlap(len(p_ids), h_sc[li], it["fact_span_indices"], it["value_token_index"], keep_tokens=k_fixed, sink_keep=4)["keep_indices"] for li, _, _, _ in lc}
            z1 = _run_suf(lc, len(p_ids), q_ids, keep_idx_by_layer=km1, cache_pos_start=min(len(p_ids), k_fixed))
            r1 = compute_fp64_full_kl_no_eps(z_ref, z1)
            if r1["finite_ok"]:
                kl_b1.append(r1["kl_full_nats"]); acc_b1.append(int(int(np.argmax(z1)) == gtid))
            if k_prop is not None:
                km2 = {li: compute_h2o_502_keep_and_fact_overlap(len(p_ids), h_sc[li], it["fact_span_indices"], it["value_token_index"], keep_tokens=k_prop, sink_keep=4)["keep_indices"] for li, _, _, _ in lc}
                z2 = _run_suf(lc, len(p_ids), q_ids, keep_idx_by_layer=km2, cache_pos_start=min(len(p_ids), k_prop))
                r2 = compute_fp64_full_kl_no_eps(z_ref, z2)
                if r2["finite_ok"]:
                    kl_b2.append(r2["kl_full_nats"]); acc_b2.append(int(int(np.argmax(z2)) == gtid))
            del lc
        return {"kl_b1": _mean_or_none(kl_b1), "acc_b1": _mean_or_none(acc_b1), "kl_b2": (_mean_or_none(kl_b2) if k_prop is not None else None), "acc_b2": (_mean_or_none(acc_b2) if k_prop is not None else None)}

    reg_b_langs = {}
    for lg in LANGUAGES:
        reg_b_langs[lg] = _eval_h2o_set(reg_b_bank["lang_items"][lg], k_b1, k_b2_map[lg])
    en_len_out = {}
    decomp_out = {}
    for lg in ("RU", "ZH", "DE", "FR"):
        en_len_out[lg] = _eval_h2o_set(reg_b_bank["en_len_matched_items"][lg], k_b1, None)
        if all(x is not None for x in (reg_b_langs[lg]["kl_b1"], reg_b_langs["EN"]["kl_b1"], en_len_out[lg]["kl_b1"])):
            decomp_out[lg] = decompose_fertility_vs_length(
                reg_b_langs[lg]["kl_b1"], reg_b_langs["EN"]["kl_b1"], en_len_out[lg]["kl_b1"],
                reg_b_langs[lg]["kl_b2"], reg_b_langs["EN"]["kl_b2"],
            )
    print(f"  [REG_B OK] {mid} K_B1={k_b1} T_L={reg_b_bank['T_L_used']}", flush=True)

    # 4. Native-Script Multi-Token Teacher-Forced ΔNLL Secondary Control (outside Holm(3)!)
    nat_bank = build_native_script_control_items(enc, n_pairs=8, target_len=1536, seed=20270313)
    nat_out = {}
    for lg in LANGUAGES:
        dn_h2o, dn_h2o_pt, dn_kivi, dn_kivi_pt, n_toks = [], [], [], [], []
        for it in nat_bank[lg]:
            p_ids = it["prefix_ids"]; q_ids = it["query_ids"]; t_ids = it["target_ids"]
            nt = max(1, len(t_ids))
            lc, h_sc = _prefill_kv_and_scores(p_ids, need_scores=True)
            nll_ref = _score_native_teacher_forced_nll(lc, len(p_ids), q_ids, t_ids)
            if nll_ref is not None:
                km = {li: compute_h2o_502_keep_and_fact_overlap(len(p_ids), h_sc[li], it["fact_span_indices"], it["fact_span_indices"][-1], keep_tokens=502, sink_keep=4, recent_keep=249)["keep_indices"] for li, _, _, _ in lc}
                nll_h = _score_native_teacher_forced_nll(lc, len(p_ids), q_ids, t_ids, keep_idx_by_layer=km, cache_pos_start=502)
                nll_k = _score_native_teacher_forced_nll(lc, len(p_ids), q_ids, t_ids, kivi_fn=kivi_fn, cache_pos_start=len(p_ids))
                if nll_h is not None:
                    dn_h2o.append(nll_h - nll_ref); dn_h2o_pt.append((nll_h - nll_ref) / nt)
                if nll_k is not None:
                    dn_kivi.append(nll_k - nll_ref); dn_kivi_pt.append((nll_k - nll_ref) / nt)
                n_toks.append(nt)
            del lc
        nat_out[lg] = {
            "n_items": len(nat_bank[lg]),
            "mean_n_target_tokens": _mean_or_none(n_toks),
            "h2o_502_dnll_sum": _mean_or_none(dn_h2o),
            "h2o_502_dnll_per_tok": _mean_or_none(dn_h2o_pt),
            "kivi_int4_dnll_sum": _mean_or_none(dn_kivi),
            "kivi_int4_dnll_per_tok": _mean_or_none(dn_kivi_pt),
        }

    # Restore bloom hooks if patched
    if bloom_patched:
        for att_m, orig_f in _bloom_orig_fwds:
            att_m.forward = orig_f

    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1)
    # Build primary paired contrasts
    def _diff(lg, arm):
        a = regime_a_out[lg]["mid_evict"]["arms"][arm]["mean_kl_full_nats"]
        b = regime_a_out["EN"]["mid_evict"]["arms"][arm]["mean_kl_full_nats"]
        return (float(a) - float(b)) if (a is not None and b is not None) else None

    h1 = _diff("ZH", "h2o_502")
    h2 = _diff("RU", "h2o_502")
    k_zh = _diff("ZH", "kivi_int4")
    k_ru = _diff("RU", "kivi_int4")
    h3 = (0.5 * (k_zh + k_ru)) if (k_zh is not None and k_ru is not None) else None

    res = {
        "model_id": mid, "family_id": fid, "group": grp, "revision": rev, "arch": arch0,
        "kvh": kvh_obs, "head_dim": hd_obs, "n_layers": n_lay_obs, "is_alibi": is_alibi,
        "env_provenance": ENV_PROV, "hf_device_map_unique": dm_unique,
        "n_transformer_layers_offloaded": 0, "embed_head_on_cpu": embed_head_on_cpu,
        "attn_implementation_used": native_impl, "peak_vram_allocated_mib": peak_mib,
        "sdpa_profiler": sdpa_prof, "pool_info": {"pool_kind": pool_info["pool_kind"], "n_codes": pool_info["n_codes"]},
        "fertility": fertility, "gate_per_lang": gate_res, "fp16_finite_ok": all_finite_ok,
        "regime_A_T1536_K502": regime_a_out,
        "regime_B_parallel_semantic": {"T_L_used": reg_b_bank["T_L_used"], "K_B1_fixed": k_b1, "K_B2_prop": k_b2_map, "langs": reg_b_langs, "en_len_matched": en_len_out, "decomposition": decomp_out},
        "native_script_control_outside_holm": nat_out,
        "primary_contrasts": {
            "H1_h2o502_ZH_vs_EN_dKL": h1,
            "H2_h2o502_RU_vs_EN_dKL": h2,
            "H3_kivi4_RUZH_vs_EN_dKL": h3,
            "kivi4_ZH_vs_EN_dKL": k_zh,
            "kivi4_RU_vs_EN_dKL": k_ru,
            "h2o502_DE_vs_EN_dKL": _diff("DE", "h2o_502"),
            "h2o502_FR_vs_EN_dKL": _diff("FR", "h2o_502"),
            "kivi4_DE_vs_EN_dKL": _diff("DE", "kivi_int4"),
            "kivi4_FR_vs_EN_dKL": _diff("FR", "kivi_int4"),
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "OK",
    }
    return res

def main():
    mid = SPEC["model_id"]
    out_p = OUT_DIR / (re.sub(r"[^A-Za-z0-9._-]+", "__", mid) + ".json")
    try:
        res = _run()
    except Exception as exc:
        res = {"model_id": mid, "family_id": SPEC["family_id"], "group": SPEC["group"], "status": "ERROR", "error": str(exc), "traceback": traceback.format_exc()[-2500:], "env_provenance": ENV_PROV}
        print(f"[ERROR] {mid}: {exc}\n{traceback.format_exc()[-1000:]}", flush=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SHARD DONE] {mid} status={res['status']} elapsed={res.get('elapsed_sec')}s", flush=True)

if __name__ == "__main__":
    main()
'''


def _exec(tp: pathlib.Path, rt_name: str, sess: str, code: str, timeout: int = 180) -> Tuple[str, str]:
    for att in range(10):
        try:
            res = cm.call_colab_tool(
                "execute_code",
                {"session": sess, "executionId": str(uuid.uuid4()), "code": code},
                timeout=timeout,
                token_path=tp,
            )
            err = res.get("error") or res.get("traceback") or ""
            if err:
                raise RuntimeError(f"Remote error: {str(err)[-1200:]}")
            return str(res.get("stdout") or ""), sess
        except Exception as exc:
            s_exc = str(exc)
            if "Remote error:" in s_exc or att == 9:
                raise
            if any(t in s_exc for t in ("429", "Quota exceeded", "502", "503", "504", "no such host", "tunnel", "Bad Gateway", "timed out")):
                time.sleep(8.0 * (att + 1))
                continue
            try:
                so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip18-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
                sess = str(so.get("name") or sess)
            except Exception:
                pass
            time.sleep(5.0)
    raise RuntimeError("exec retries exhausted")


def _upload(tp: pathlib.Path, rt_name: str, sess: str, rpath: str, data: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    parent = str(pathlib.PurePosixPath(rpath).parent)
    _, sess = _exec(tp, rt_name, sess, f"import pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}+'.b64').write_text('', encoding='ascii')")
    for i in range(0, len(b64), 85000):
        part = b64[i : i + 85000]
        _, sess = _exec(tp, rt_name, sess, f"open({rpath!r}+'.b64','a',encoding='ascii').write({part!r})")
    _, sess = _exec(tp, rt_name, sess, f"import base64,zlib,pathlib; p=pathlib.Path({rpath!r}); bp=pathlib.Path({rpath!r}+'.b64'); p.write_bytes(zlib.decompress(base64.b64decode(bp.read_text('ascii')))); bp.unlink()")
    return sess


def _download(tp: pathlib.Path, rt_name: str, sess: str, rpath: str) -> Tuple[bytes, str]:
    sz_s, sess = _exec(tp, rt_name, sess, f"import base64,pathlib; raw=pathlib.Path({rpath!r}).read_bytes(); enc=base64.b64encode(raw).decode('ascii'); pathlib.Path({rpath!r}+'.dl').write_text(enc, encoding='ascii'); print(len(enc))")
    n = int(sz_s.strip().splitlines()[-1])
    chunks = []
    for off in range(0, n, 85000):
        part, sess = _exec(tp, rt_name, sess, f"s=open({rpath!r}+'.dl','r',encoding='ascii'); s.seek({off}); print(s.read(85000), end='')")
        chunks.append(part)
    return base64.b64decode("".join(chunks)), sess


def _find_idle_gpu_tokens(need: int) -> List[pathlib.Path]:
    cands = sorted([p for p in cm.CONFIG_DIR.glob("colab_cred*.json") if p.name not in SKIP_TOKENS], key=lambda p: p.name)
    picked: List[pathlib.Path] = []
    for tp in cands:
        if len(picked) >= need:
            break
        try:
            rts = cm.call_colab_tool("list_runtimes", {}, timeout=15, token_path=tp).get("runtimes") or []
            if rts:
                continue
            specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=15, token_path=tp).get("runtimeSpecs") or []
            elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
            if elig:
                picked.append(tp)
        except Exception:
            continue
    return picked


def _build_pkg_b64() -> str:
    pkg_files: Dict[str, str] = {}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        pkg_files[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text(encoding="utf-8")
    pkg_files["pyproject.toml"] = (
        '[build-system]\nrequires = ["setuptools>=68.0", "wheel"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "omri"\nversion = "1.2.4"\nrequires-python = ">=3.10"\ndependencies = ["numpy>=1.24.0"]\n'
        '[tool.setuptools.packages.find]\ninclude = ["omri*"]\n'
    )
    return base64.b64encode(zlib.compress(json.dumps(pkg_files, sort_keys=True).encode("utf-8"), 9)).decode("ascii")


def _run_one_model(spec: Dict[str, Any], tp: pathlib.Path, bundle_b64: str) -> Dict[str, Any]:
    mid = spec["model_id"]
    out_file = SHARD_DIR / (_safe_name(mid) + ".json")
    t0 = time.time()
    specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
    elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
    chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
    cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=tp)
    rt_name = str(cr.get("name") or "")
    assert rt_name, f"Empty runtime name on {tp.name}"
    so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip18-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so.get("name") or "")
    print(f"[LAUNCH] {mid} -> {tp.name} ({rt_name})", flush=True)
    orphans = -1
    try:
        setup_code = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            f"pkg_b64 = {bundle_b64!r}",
            "pkg = pathlib.Path('/tmp/omri_p18_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
            "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('P18_SETUP_OK', flush=True)",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
        assert "P18_SETUP_OK" in out_s, f"Setup failed {mid}: {out_s[-400:]}"

        rev_info = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{mid}", headers={"User-Agent": "OMRI/1.2.3"}), timeout=25).read().decode("utf-8"))
        sp_full = dict(spec)
        sp_full["revision"] = str(rev_info["sha"])
        sess = _upload(tp, rt_name, sess, "/tmp/omri_p18_spec.json", json.dumps(sp_full).encode("utf-8"))
        sess = _upload(tp, rt_name, sess, "/tmp/run_p18_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))

        # Detached Popen + lightweight 20s poll (prevents duplicate-process HTTP retry OOMs!)
        launch_py = (
            "import subprocess, sys, pathlib\n"
            "log = open('/tmp/p18.log', 'w')\n"
            "p = subprocess.Popen([sys.executable, '-B', '-u', '/tmp/run_p18_colab.py'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "pathlib.Path('/tmp/p18.pid').write_text(str(p.pid))\n"
            "print('PID', p.pid)\n"
        )
        _, sess = _exec(tp, rt_name, sess, launch_py, timeout=60)

        done = False
        for poll_i in range(135):  # up to 45 min
            time.sleep(20.0)
            chk_py = (
                "import os, pathlib\n"
                "pid = int(pathlib.Path('/tmp/p18.pid').read_text().strip())\n"
                "alive = False\n"
                "try:\n"
                "    os.kill(pid, 0)\n"
                "    st = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'\n"
                "    alive = (st != 'Z')\n"
                "except Exception:\n"
                "    alive = False\n"
                "tail = pathlib.Path('/tmp/p18.log').read_text('utf-8', errors='replace')[-600:] if pathlib.Path('/tmp/p18.log').is_file() else ''\n"
                "print('ALIVE=' + str(alive))\n"
                "print('__TAIL__')\n"
                "print(tail)\n"
            )
            st_out, sess = _exec(tp, rt_name, sess, chk_py, timeout=60)
            is_alive = "ALIVE=True" in st_out
            if not is_alive or "SHARD DONE" in st_out:
                done = True
                break
            if poll_i % 6 == 0:
                last_ln = [x for x in st_out.split("__TAIL__")[-1].splitlines() if x.strip()][-1:]
                print(f"  [POLL {poll_i+1}] {mid} ({time.time()-t0:.0f}s): {last_ln[0][:90] if last_ln else '...'}", flush=True)
        assert done, f"Timed out polling {mid}"

        r_json_path = f"/tmp/paper18_shards/{_safe_name(mid)}.json"
        raw_bytes, sess = _download(tp, rt_name, sess, r_json_path)
        obj = json.loads(raw_bytes.decode("utf-8"))
        with LOCK:
            atomic_write_json(out_file, obj)
        print(f"[DONE] {mid}: status={obj.get('status')} vram={obj.get('peak_vram_allocated_mib')}MiB off={obj.get('n_transformer_layers_offloaded')} cpu_emb={obj.get('embed_head_on_cpu')} elapsed={obj.get('elapsed_sec')}s", flush=True)
        return obj
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception:
            pass
        try:
            orphans = len(cm.call_colab_tool("list_runtimes", {}, timeout=25, token_path=tp).get("runtimes") or [])
        except Exception:
            orphans = -1
        if orphans != 0:
            print(f"  [WARN ORPHAN] {tp.name} orphans={orphans}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated family_ids to run")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    targets = list(COHORT)
    if args.only.strip():
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        targets = [m for m in targets if m["family_id"] in want]
    if args.skip_existing:
        rem = []
        for m in targets:
            fp = SHARD_DIR / (_safe_name(m["model_id"]) + ".json")
            if fp.is_file():
                try:
                    if json.loads(fp.read_text("utf-8")).get("status") == "OK":
                        continue
                except Exception:
                    pass
            rem.append(m)
        targets = rem

    if not targets:
        print("[NO TARGETS] All requested shards already OK.", flush=True)
        return

    toks = _find_idle_gpu_tokens(len(targets))
    print(f"[FLEET] Launching {len(targets)} models across {len(toks)} idle Colab T4 VMs (pinned transformers=={PIN_TRANSFORMERS})", flush=True)
    assert len(toks) >= len(targets), f"Need {len(targets)} idle T4 tokens, found {len(toks)}"
    bundle_b64 = _build_pkg_b64()

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as ex:
        futs = {ex.submit(_run_one_model, sp, tp, bundle_b64): sp["model_id"] for sp, tp in zip(targets, toks)}
        ok_n = 0
        err_n = 0
        for fut in concurrent.futures.as_completed(futs):
            mid = futs[fut]
            try:
                res = fut.result()
                if res.get("status") == "OK":
                    ok_n += 1
                else:
                    err_n += 1
                    print(f"[SHARD ERR] {mid}: {str(res.get('error'))[:200]}", flush=True)
            except Exception as exc:
                err_n += 1
                print(f"[VM ERR] {mid}: {exc}", flush=True)
    print(f"[FLEET SUMMARY] ok={ok_n} err={err_n} total={len(targets)}", flush=True)


if __name__ == "__main__":
    main()

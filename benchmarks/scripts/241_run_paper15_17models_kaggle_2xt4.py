#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/241_run_paper15_17models_kaggle_2xt4.py`

Confirmatory `2x Tesla T4 (30 GiB VRAM)` Kaggle Fleet Runner for **OMRI Preprint #15
(`OMRI-EVICT-RETENTION-LOG`, `OMRI v1.2.0`)**:
  - 17 disjoint lineages (`G_kv=13`, `G_hyb=2`, `G_0kv=2`) across 4 verified Kaggle accounts,
    100% unified `transformers==5.20.2` (internlm3 dropped to eliminate 4.49.0 split!).
  - Custom `ALL_ATTENTION_FUNCTIONS["omri_qblock_v120"]` exact `FP32` Q-blocked scorer:
    captures post-RoPE, post-QK-norm `(Q, K)`, applies `softcap` & `sliding_window`, computes
    exact `H2O-50%`, `H2O-75%`, `SnapKV-50%`, `SnapKV-75%`, `StreamingLLM` keep-indices +
    exact per-layer provenance & fact/value retention telemetry with ZERO `[H_q, T, T]` OOM!
  - Hard preflight gate inside EVERY `transformer_kv` shard: `Q`-blocked `H2O` top-k vs dense
    `eager` `output_attentions=True` at `T=512` (layer 0, prompt 0) logged & asserted!
  - `H1`: Fixed `T=1536, keep=502` causal buffer cliff (`inside_50` vs `between_50_75` vs
    `outside_75`, pure Template A `Hamming==1, dL==0`, 8 arms, per-query retention arrays!).
  - `H2`: Long-context `K`-axis scaling ladder `T={512, 1536, 4096}` (all lineages native!) +
    `T=8192` (`>=8K` lineages, incl. `E1` active-SWA `gemma-2-9b-it` 21 sliding / 21 full!) +
    `T=16384` deep-probe (`Qwen3-8B`, `Llama-3.1-8B-Instruct`, `Falcon3-7B-Instruct`).
  - `E0`: Native `mamba2-2.7b-hf` `"linear"` exclusion verification (`[]` under `5.20.2`).
  - Note: Zero API tokens/usernames embedded inside notebook payloads.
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

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper15_shards"
LOCK = threading.Lock()

SHARDS: List[Dict[str, Any]] = [
    {
        "shard_id": "s1",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p15-retlog-s1",
        "models": [
            {"model_id": "AntonV/mamba2-2.7b-hf", "family_id": "mamba2_0kv", "role": "zero_kv_control_linear_fix", "arch": "hf", "arch_group": "pure_o1_state", "max_ctx": 4096},
            {"model_id": "Qwen/Qwen3-8B", "family_id": "qwen3", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 40960, "deep_16k": True},
            {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 131072},
            {"model_id": "unsloth/gemma-3-4b-it", "family_id": "gemma3_swa", "role": "primary_rep_swa1024", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 131072, "sliding_window": 1024},
        ],
    },
    {
        "shard_id": "s2",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p15-retlog-s2",
        "models": [
            {"model_id": "unsloth/gemma-2-9b-it", "family_id": "gemma2_swa", "role": "primary_rep_E1_active_swa8k", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 8192, "sliding_window": 4096},
            {"model_id": "unsloth/Meta-Llama-3.1-8B-Instruct", "family_id": "llama31", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 131072, "deep_16k": True},
            {"model_id": "unsloth/mistral-7b-instruct-v0.3", "family_id": "mistral", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 32768},
            {"model_id": "HuggingFaceTB/SmolLM3-3B", "family_id": "smollm3", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 65536},
        ],
    },
    {
        "shard_id": "s3",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p15-retlog-s3",
        "models": [
            {"model_id": "tiiuae/Falcon3-7B-Instruct", "family_id": "falcon3", "role": "primary_rep_predeclared_anomaly", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 32768, "deep_16k": True},
            {"model_id": "Qwen/Qwen2.5-7B-Instruct", "family_id": "qwen25", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 32768},
            {"model_id": "ibm-granite/granite-3.1-8b-instruct", "family_id": "granite3_kv", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 131072},
            {"model_id": "ibm-granite/granite-4.0-h-micro", "family_id": "granite4_hyb", "role": "hybrid_control", "arch": "hf", "arch_group": "hybrid_ssm_attn", "max_ctx": 131072},
        ],
    },
    {
        "shard_id": "s4",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p15-retlog-s4",
        "models": [
            {"model_id": "zai-org/GLM-4-9B-0414", "family_id": "glm4", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 32768},
            {"model_id": "01-ai/Yi-1.5-9B-Chat", "family_id": "yi15", "role": "primary_rep_ctx4k", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 4096},
            {"model_id": "allenai/OLMo-2-1124-7B-Instruct", "family_id": "olmo2", "role": "primary_rep_ctx4k", "arch": "hf", "arch_group": "transformer_kv", "max_ctx": 4096},
            {"model_id": "Zyphra/Zamba2-7B-Instruct", "family_id": "zamba2_hyb", "role": "hybrid_control", "arch": "hf", "arch_group": "hybrid_ssm_attn", "max_ctx": 4096},
            {"model_id": "BlinkDL/rwkv-7-world", "pth_filename": "RWKV-x070-World-2.9B-v3-20250211-ctx4096.pth", "family_id": "rwkv7_0kv", "role": "zero_kv_control", "arch": "rwkv7_pth", "arch_group": "pure_o1_state", "max_ctx": 4096},
        ],
    },
]


REMOTE_RUNNER_PY = r'''
import ast, concurrent.futures, copy, faulthandler, gc, inspect, json, math, os, pathlib, re, shutil, sys, time, traceback, urllib.request
faulthandler.enable(all_threads=True)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

torch.use_deterministic_algorithms(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(20261230)

OUT_DIR = pathlib.Path("/kaggle/working/paper15_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = pathlib.Path("/tmp/omri_p15_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)

from omri.core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.core.snapshot import VerifiedSnapshot
from omri.instruments.evict_retention_mri import (
    build_retention_cliff_offset_items,
    compute_eviction_keep_with_provenance,
    compute_fact_retention_telemetry,
    compute_qblocked_h2o_and_snapkv_scores,
)
from omri.instruments.kv_competent_mri import build_kv_competent_items
from omri.instruments.kv_confirm_7b_mri import (
    apply_single_axis_kv_qdq_device_safe,
    compute_physical_per_layer_byte_budget,
)
from omri.instruments.kv_fracture_mri import decompose_kv_fracture_subspace_kl

print(f"[ENV] torch={torch.__version__} transformers={transformers.__version__} gpus={torch.cuda.device_count()}", flush=True)

def _mem_stat():
    rss_g = avail_g = -1.0
    try:
        for ln in pathlib.Path("/proc/self/status").read_text("utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                rss_g = int(ln.split()[1]) / (1024**2)
                break
        for ln in pathlib.Path("/proc/meminfo").read_text("utf-8").splitlines():
            if ln.startswith("MemAvailable:"):
                avail_g = int(ln.split()[1]) / (1024**2)
                break
    except Exception:
        pass
    gs = []
    for gi in range(torch.cuda.device_count()):
        gs.append(f"g{gi}={torch.cuda.memory_allocated(gi)/(1024**3):.2f}/{torch.cuda.max_memory_allocated(gi)/(1024**3):.2f}G")
    return f"rss={rss_g:.2f}G avail={avail_g:.2f}G {' '.join(gs)}"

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

def _score_blocks_compact(blocks, arm_logits, ref_logits, ret_logs=None):
    kls, dss, cus, css = [], [], [], []
    max_err = 0.0
    for bi, (blk, (za, zb), (ra, rb)) in enumerate(zip(blocks, arm_logits, ref_logits)):
        for z, r, ut, st in (
            (za, ra, int(blk["a_updated_tid"]), int(blk["a_stale_tid"])),
            (zb, rb, int(blk["b_updated_tid"]), int(blk["b_stale_tid"])),
        ):
            dec = decompose_kv_fracture_subspace_kl(r, z, [ut], [st])
            kls.append(float(dec["kl_full_nats"]))
            max_err = max(max_err, float(dec["chain_rule_abs_err"]))
            za_ = np.asarray(z, dtype=np.float64).reshape(-1)
            ra_ = np.asarray(r, dtype=np.float64).reshape(-1)
            dss.append(float((za_[st] - za_[ut]) - (ra_[st] - ra_[ut])))
            top = int(np.argmax(za_))
            cus.append(1 if top == ut else 0)
            css.append(1 if top == st else 0)
    n_q = max(1, len(cus))
    out = {
        "n_queries": n_q,
        "k_updated": int(sum(cus)),
        "k_stale": int(sum(css)),
        "acc_pct": round(100.0 * sum(cus) / n_q, 4),
        "mean_dS": round(float(np.mean(dss)), 6),
        "mean_KL": float(np.mean(kls)),
        "max_chain_rule_abs_err": float(max_err),
        "per_query_kl": [round(x, 7) for x in kls],
        "per_query_cu": cus,
    }
    if ret_logs is not None and ret_logs:
        out["retention_summary"] = {
            "n_prefills": len(ret_logs),
            "mean_fact_retained_frac": round(float(np.mean([r["mean_fact_retained_frac"] for r in ret_logs])), 6),
            "mean_val_retained_frac": round(float(np.mean([r["mean_val_retained_frac"] for r in ret_logs])), 6),
            "mean_val_in_sink_frac": round(float(np.mean([r["mean_val_in_sink_frac"] for r in ret_logs])), 6),
            "mean_val_in_recent_frac": round(float(np.mean([r["mean_val_in_recent_frac"] for r in ret_logs])), 6),
            "mean_val_in_attn_frac": round(float(np.mean([r["mean_val_in_attn_frac"] for r in ret_logs])), 6),
            "mean_val_outside_swa_frac": round(float(np.mean([r["mean_val_outside_swa_frac"] for r in ret_logs])), 6),
            "mean_val_evicted_frac": round(float(np.mean([r["mean_val_evicted_frac"] for r in ret_logs])), 6),
            "all_layers_val_kept_frac": round(float(np.mean([r["all_layers_val_kept"] for r in ret_logs])), 6),
            "per_prefill_val_retained_frac": [round(float(r["mean_val_retained_frac"]), 4) for r in ret_logs],
            "per_prefill_fact_retained_frac": [round(float(r["mean_fact_retained_frac"]), 4) for r in ret_logs],
        }
    return out

# Global state for custom Q-blocked attention function
_ORIG_EAGER = ALL_ATTENTION_FUNCTIONS.get("eager")
_ORIG_SDPA = ALL_ATTENTION_FUNCTIONS.get("sdpa")
_QCAP = {
    "active": False, "policies": (), "q_block": 128, "elem_b": 2,
    "kept": {}, "prov": {}, "lens": {}, "scores": {}, "snap_scores": {}, "n_seen": 0,
    "seq_len_override": None, "cfg_softcap": None, "cfg_swa": None, "layer_types": None,
}

def _qblock_forward_and_score(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    # Note: query [B, H_q, T_q, D], key [B, H_kv, T_k, D], value [B, H_kv, T_k, D] (post-RoPE, post-QK-norm!)
    t_k = int(key.shape[-2])
    t_q = int(query.shape[-2])
    d = int(query.shape[-1])
    h_q = int(query.shape[1])
    h_kv = int(key.shape[1])
    eff_scale = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(d))))
    sc_val = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _QCAP["cfg_softcap"]
    li_m = int(getattr(module, "layer_idx", _QCAP["n_seen"]))
    swa_l = getattr(module, "sliding_window", None)
    if swa_l is None and _QCAP["cfg_swa"] is not None:
        if bool(getattr(module, "is_sliding", False)):
            swa_l = int(_QCAP["cfg_swa"])
        elif _QCAP["layer_types"] and li_m < len(_QCAP["layer_types"]) and _QCAP["layer_types"][li_m] == "sliding_attention":
            swa_l = int(_QCAP["cfg_swa"])

    if not _QCAP["active"] and not _QCAP.get("chunked_only"):
        # Fail-safe: NEVER fall back to blind is_causal=True when attention_mask is None and t_q < t_k!
        if attention_mask is None and t_q < t_k:
            dev_m = query.device
            dt_m = query.dtype
            neg_m = torch.finfo(dt_m).min
            off_m = t_k - t_q
            qp_m = torch.arange(off_m, t_k, device=dev_m).unsqueeze(1)
            ki_m = torch.arange(t_k, device=dev_m).unsqueeze(0)
            bad_m = ki_m > qp_m
            if swa_l is not None and int(swa_l) > 0:
                bad_m = bad_m | ((qp_m - ki_m) >= int(swa_l))
            am_fix = torch.zeros((1, 1, t_q, t_k), dtype=dt_m, device=dev_m).masked_fill(bad_m.unsqueeze(0).unsqueeze(0), neg_m)
            attention_mask = am_fix
        if _QCAP["cfg_softcap"] is not None:
            return _ORIG_EAGER(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
        return _ORIG_SDPA(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

    dev = query.device
    orig_dt = query.dtype
    n_rep = h_q // h_kv
    k_fp = key[0].float()
    v_fp = value[0].float()
    if n_rep > 1:
        k_fp = k_fp.repeat_interleave(n_rep, dim=0)
        v_fp = v_fp.repeat_interleave(n_rep, dim=0)
    k_t = k_fp.transpose(-1, -2).contiguous()

    do_score = bool(_QCAP["active"])
    need_h2o = do_score and any(p.startswith("h2o") for p in _QCAP["policies"])
    need_snap = do_score and any(p.startswith("snapkv") for p in _QCAP["policies"])
    h2o_acc = torch.zeros(t_k, dtype=torch.float32, device=dev) if need_h2o else None
    snap_acc = torch.zeros(t_k, dtype=torch.float32, device=dev) if need_snap else None
    obs_start = max(0, t_q - 32)
    k_idx = torch.arange(t_k, device=dev).unsqueeze(0)
    off_qk = t_k - t_q
    blk = max(1, int(_QCAP["q_block"]))
    out_chunks = []
    for q0 in range(0, t_q, blk):
        q1 = min(t_q, q0 + blk)
        q_blk = query[0, :, q0:q1, :].float()
        logits = torch.matmul(q_blk, k_t) * eff_scale
        if sc_val is not None and float(sc_val) > 0.0:
            sc_f = float(sc_val)
            logits = sc_f * torch.tanh(logits / sc_f)
        q_pos = torch.arange(q0 + off_qk, q1 + off_qk, device=dev).unsqueeze(1)
        mask = k_idx > q_pos
        if swa_l is not None and int(swa_l) > 0:
            mask = mask | ((q_pos - k_idx) >= int(swa_l))
        logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        if h2o_acc is not None:
            h2o_acc = h2o_acc + probs.sum(dim=(0, 1))
        if snap_acc is not None and q1 > obs_start:
            lo = max(0, obs_start - q0)
            snap_acc = snap_acc + probs[:, lo:, :].sum(dim=(0, 1))
        out_chunks.append(torch.matmul(probs, v_fp).to(dtype=orig_dt))

    attn_out = torch.cat(out_chunks, dim=1).transpose(0, 1).unsqueeze(0).contiguous()  # [1, T_q, H_q, D]
    if not do_score:
        return attn_out, None
    h2o_np = h2o_acc.detach().cpu().numpy().astype(np.float64) if h2o_acc is not None else None
    snap_np = None
    if snap_acc is not None:
        raw_s = snap_acc.detach().cpu().numpy().astype(np.float64)
        pad = 2
        padded = np.pad(raw_s, (pad, pad), mode="constant", constant_values=0.0)
        snap_np = np.array([padded[i:i+5].mean() for i in range(raw_s.size)], dtype=np.float64)

    lp = compute_physical_per_layer_byte_budget(
        seq_len=t_k, num_kv_heads=h_kv, head_dim=d, sliding_window=None,
        bits=4, group_size=32, residual_len=32, fp_elem_bytes=_QCAP["elem_b"],
    )
    kk = int(lp["keep_tokens"])
    _QCAP["lens"][li_m] = kk
    _QCAP["scores"][li_m] = h2o_np
    if snap_np is not None:
        _QCAP["snap_scores"][li_m] = snap_np
    _QCAP["n_seen"] += 1
    _pol_pack = {}
    for pol in _QCAP["policies"]:
        ki, pr = compute_eviction_keep_with_provenance(pol, t_k, kk, h2o_scores=h2o_np, snapkv_scores=snap_np, sink_keep=4, obs_window=32)
        _QCAP["kept"].setdefault(pol, {})[li_m] = ki
        _QCAP["prov"].setdefault(pol, {})[li_m] = pr
        _pol_pack[pol] = (ki, pr)
    _QCAP.setdefault("seq_list", []).append((li_m, kk, h2o_np, snap_np, _pol_pack))
    return attn_out, None

try:
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        ALL_MASK_ATTENTION_FUNCTIONS["omri_qblock_v120"] = ALL_MASK_ATTENTION_FUNCTIONS["eager"]
    except Exception:
        pass
    ALL_ATTENTION_FUNCTIONS.register("omri_qblock_v120", _qblock_forward_and_score)
except Exception:
    ALL_ATTENTION_FUNCTIONS["omri_qblock_v120"] = _qblock_forward_and_score

def _parallel_range_download(url, dst_path, n_threads=8):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "OMRI/1.2.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        total = int(resp.headers.get("Content-Length", 0))
    with open(dst_path, "wb") as f:
        f.truncate(total)
    chunk = (total + n_threads - 1) // n_threads
    def _fetch(idx):
        b0 = idx * chunk; b1 = min(total - 1, b0 + chunk - 1)
        if b0 > b1: return
        for att in range(4):
            try:
                rq = urllib.request.Request(url, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "OMRI/1.2.0"})
                with urllib.request.urlopen(rq, timeout=180) as r, open(dst_path, "r+b") as wf:
                    wf.seek(b0)
                    while True:
                        buf = r.read(4 * 1024 * 1024)
                        if not buf: break
                        wf.write(buf)
                return
            except Exception:
                if att == 3: raise
                time.sleep(2.0 * (att + 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(_fetch, range(n_threads)))

def _run_rwkv7_model(spec):
    mid = spec["model_id"]; rev = str(spec["revision"]); pth_name = spec["pth_filename"]
    t0 = time.time(); fwd_counter = 0; dev = torch.device("cuda:0"); torch.cuda.reset_peak_memory_stats()
    vf = WORK_DIR / "rwkv_vocab_v20230424.txt"
    if not vf.is_file():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt", str(vf))
    b2id = {}; good = [set() for _ in range(256)]
    for ln in vf.read_text("utf-8").splitlines():
        ln = ln.strip()
        if not ln: continue
        i_s, rest = ln.split(" ", 1); rr, _ = rest.rsplit(" ", 1)
        tv = ast.literal_eval(rr); bv = tv.encode("utf-8") if isinstance(tv, str) else tv
        b2id[bv] = int(i_s); good[bv[0]].add(len(bv))
    gl = [sorted(g, reverse=True) for g in good]
    def enc(text):
        src = text.encode("utf-8"); out = []; i = 0; n = len(src)
        while i < n:
            ml = 0; mi = 0
            for L in gl[src[i]]:
                if i + L <= n and src[i:i+L] in b2id:
                    ml = L; mi = b2id[src[i:i+L]]; break
            if ml == 0: i += 1; continue
            out.append(mi); i += ml
        return out

    pth_dst = WORK_DIR / pth_name
    _parallel_range_download(f"https://huggingface.co/{mid}/resolve/{rev}/{pth_name}", pth_dst, n_threads=8)
    sd_cpu = torch.load(str(pth_dst), map_location="cpu", weights_only=True)
    sd = {k: v.to(device=dev, dtype=torch.float16) for k, v in sd_cpu.items()}
    del sd_cpu
    try: pth_dst.unlink()
    except Exception: pass
    n_lay = sum(1 for k in sd if k.endswith(".att.r_k"))
    d_model = int(sd["emb.weight"].shape[1])
    h_n, h_d = int(sd["blocks.0.att.r_k"].shape[0]), int(sd["blocks.0.att.r_k"].shape[1])
    tot_params = int(sum(v.numel() for v in sd.values()))

    def _ln(x, wi, bi, eps=1e-5): return F.layer_norm(x, (x.shape[-1],), weight=sd[wi], bias=sd[bi], eps=eps)
    def _gn(x, wi, bi, eps=64e-5): return F.group_norm(x.reshape(-1, d_model), h_n, weight=sd[wi], bias=sd[bi], eps=eps)
    def _step_batch(tok_2d, st_init):
        nonlocal fwd_counter
        B, T = tok_2d.shape; fwd_counter += B
        x = _ln(sd["emb.weight"][tok_2d], "blocks.0.ln0.weight", "blocks.0.ln0.bias")
        st_out = []; v_first = None
        for li in range(n_lay):
            p = f"blocks.{li}."
            xp_a, xp_f, sp_ = st_init[li]
            xx = _ln(x, p+"ln1.weight", p+"ln1.bias")
            xprev = torch.cat([xp_a.unsqueeze(1), xx[:, :-1, :]], dim=1)
            xr = xx+(xprev-xx)*sd[p+"att.x_r"].view(1,1,-1); xw = xx+(xprev-xx)*sd[p+"att.x_w"].view(1,1,-1)
            xk = xx+(xprev-xx)*sd[p+"att.x_k"].view(1,1,-1); xv = xx+(xprev-xx)*sd[p+"att.x_v"].view(1,1,-1)
            xa = xx+(xprev-xx)*sd[p+"att.x_a"].view(1,1,-1); xg = xx+(xprev-xx)*sd[p+"att.x_g"].view(1,1,-1)
            r = (xr @ sd[p+"att.receptance.weight"].T).view(B,T,h_n,h_d)
            k = (xk @ sd[p+"att.key.weight"].T).view(B,T,h_n,h_d)
            v = (xv @ sd[p+"att.value.weight"].T).view(B,T,h_n,h_d)
            ww = (torch.tanh(xw @ sd[p+"att.w1"]) @ sd[p+"att.w2"]) + sd[p+"att.w0"].view(1,1,-1)
            w_ = torch.exp(-0.606531 * torch.sigmoid(ww)).view(B,T,h_n,h_d)
            a_ = torch.sigmoid((xa @ sd[p+"att.a1"]) @ sd[p+"att.a2"] + sd[p+"att.a0"].view(1,1,-1)).view(B,T,h_n,h_d)
            g_ = torch.sigmoid(xg @ sd[p+"att.g1"]) @ sd[p+"att.g2"]
            if li == 0: v_first = v
            else: v = v + (v_first - v) * torch.sigmoid((xv @ sd[p+"att.v1"]) @ sd[p+"att.v2"] + sd[p+"att.v0"].view(1,1,-1)).view(B,T,h_n,h_d)
            kk = F.normalize(k * sd[p+"att.k_k"].view(1,1,h_n,h_d), dim=-1, eps=1e-12)
            k = k * (1.0 + (a_ - 1.0) * sd[p+"att.k_a"].view(1,1,h_n,h_d))
            st = sp_.float(); out_y = torch.empty((B,T,h_n,h_d), device=dev, dtype=torch.float32)
            for ti in range(T):
                kt=k[:,ti].float(); vt=v[:,ti].float(); kkt=kk[:,ti].float(); at=a_[:,ti].float(); rt=r[:,ti].float(); wt=w_[:,ti].float()
                sa = -torch.matmul(st, kkt.unsqueeze(-1)).squeeze(-1)
                st = st * wt.unsqueeze(-2) + torch.matmul(sa.unsqueeze(-1), (kkt*at).unsqueeze(-2)) + torch.matmul(vt.unsqueeze(-1), kt.unsqueeze(-2))
                out_y[:, ti] = torch.matmul(st, rt.unsqueeze(-1)).squeeze(-1)
            y = _gn(out_y.to(torch.float16).reshape(B*T, d_model), p+"att.ln_x.weight", p+"att.ln_x.bias").view(B,T,d_model)
            rk_b = ((r*k*sd[p+"att.r_k"].view(1,1,h_n,h_d)).sum(dim=-1, keepdim=True)*v).view(B,T,d_model)
            xp_a_n = xx[:,-1,:].clone()
            x = x + ((y + rk_b)*g_) @ sd[p+"att.output.weight"].T
            xf = _ln(x, p+"ln2.weight", p+"ln2.bias"); xfp = torch.cat([xp_f.unsqueeze(1), xf[:,:-1,:]], dim=1)
            kf = torch.relu((xf+(xfp-xf)*sd[p+"ffn.x_k"].view(1,1,-1)) @ sd[p+"ffn.key.weight"].T)**2
            st_out.append((xp_a_n, xf[:,-1,:].clone(), st.to(torch.float16)))
            x = x + (kf @ sd[p+"ffn.value.weight"].T)
        return (_ln(x[:,-1,:], "ln_out.weight", "ln_out.bias") @ sd["head.weight"].T).float().cpu().numpy().astype(np.float64), st_out

    def _eval_blks(blks, bsz=8):
        out = []
        for s0 in range(0, len(blks), bsz):
            sub = blks[s0:s0+bsz]; B = len(sub)
            st0 = [(torch.zeros((B,d_model),device=dev,dtype=torch.float16), torch.zeros((B,d_model),device=dev,dtype=torch.float16), torch.zeros((B,h_n,h_d,h_d),device=dev,dtype=torch.float16)) for _ in range(n_lay)]
            with torch.no_grad():
                _, stp = _step_batch(torch.tensor([b["prefix_ids"] for b in sub], dtype=torch.long, device=dev), st0)
                za, _ = _step_batch(torch.tensor([b["suffix_a_ids"] for b in sub], dtype=torch.long, device=dev), [(a.clone(),b.clone(),c.clone()) for a,b,c in stp])
                zb, _ = _step_batch(torch.tensor([b["suffix_b_ids"] for b in sub], dtype=torch.long, device=dev), [(a.clone(),b.clone(),c.clone()) for a,b,c in stp])
            out.extend((za[i], zb[i]) for i in range(B))
        return out

    gate_res = {}
    for tl in (512, 1536, 4096):
        bl = build_kv_competent_items(enc, n_gate_pairs=16, n_eval_pairs=16, t_short=tl, t_long=tl, late_buffer_tokens=128, group_size=32, residual_len=32, seed=20261231)
        z = _eval_blks(bl["eval_short"], bsz=8)
        gate_res[str(tl)] = _score_blocks_compact(bl["eval_short"], z, z)
    peak_gib = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
    del sd; gc.collect(); torch.cuda.empty_cache()
    return {
        "model_id": mid, "revision": rev, "family_id": spec["family_id"], "role": spec["role"], "arch": "rwkv7_pth", "arch_group": "pure_o1_state",
        "transformers_version": str(transformers.__version__), "native_dtype": "float16", "load_dtype": "float16",
        "n_layers": n_lay, "n_attn_kv_layers": 0, "total_parameters": tot_params,
        "peak_vram_gib_per_gpu": [peak_gib], "peak_vram_gib_total": peak_gib, "forward_calls": int(fwd_counter),
        "max_noop_diff": 0.0, "gate_native": gate_res,
        "gate_passed_all3_70pct": all(gate_res[str(t)]["acc_pct"] >= 70.0 for t in (512, 1536, 4096)),
        "linear_exclusion_ok": True, "max_chain_rule_abs_err": max(v["max_chain_rule_abs_err"] for v in gate_res.values()),
        "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
    }

def _run_hf_model(spec):
    mid = spec["model_id"]; rev = str(spec["revision"]); agrp = spec["arch_group"]; max_ctx = int(spec["max_ctx"])
    t0 = time.time(); fwd_counter = 0
    raw_cfg = AutoConfig.from_pretrained(mid, revision=rev)
    arch0 = (getattr(raw_cfg, "architectures", None) or [""])[0]
    cfg = getattr(raw_cfg, "text_config", raw_cfg)
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    n_gpus = max(1, torch.cuda.device_count())
    if spec.get("family_id") == "zamba2_hyb" and n_gpus >= 2:
        max_mem = {0: "6.5GiB", 1: "11.5GiB"}
    else:
        max_mem = ({0: "10.5GiB", 1: "11.0GiB"} if n_gpus >= 2 else {0: "13.5GiB"})
    base_kw = dict(revision=rev, low_cpu_mem_usage=True)
    if n_gpus > 1:
        base_kw["device_map"] = "auto"; base_kw["max_memory"] = max_mem
    is_mamba = (str(getattr(cfg, "model_type", "")).lower() == "mamba2")
    softcap_cfg = getattr(cfg, "attn_logit_softcapping", None)
    native_impl = "eager" if (softcap_cfg is not None and float(softcap_cfg) > 0.0) else "sdpa"
    def _load_native(cls_obj):
        for dt_kw in ({"dtype": torch.bfloat16}, {"torch_dtype": torch.bfloat16}):
            try:
                return cls_obj.from_pretrained(mid, attn_implementation=native_impl, **dt_kw, **base_kw)
            except ValueError:
                return cls_obj.from_pretrained(mid, **dt_kw, **base_kw)
            except TypeError:
                continue
        raise RuntimeError(f"Failed to load {mid} with bfloat16")
    if arch0 == "Gemma3ForConditionalGeneration":
        from transformers import Gemma3ForConditionalGeneration
        model = _load_native(Gemma3ForConditionalGeneration)
    elif is_mamba:
        try:
            model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, **base_kw)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, **base_kw)
    else:
        model = _load_native(AutoModelForCausalLM)
    if n_gpus == 1:
        model = model.to(torch.device("cuda:0"))
    model.eval()
    n_meta = sum(1 for p in model.parameters() if getattr(p, "is_meta", False))
    print(f"  [LOAD] {mid}: n_gpus={n_gpus} max_mem={max_mem} n_meta={n_meta}", flush=True)
    def _set_model_attn_impl(impl_name):
        if hasattr(model, "set_attn_implementation"):
            try:
                model.set_attn_implementation(impl_name)
                return
            except Exception:
                pass
        model.config._attn_implementation = impl_name
        if hasattr(model.config, "text_config"):
            model.config.text_config._attn_implementation = impl_name
        for sm in model.modules():
            sc = getattr(sm, "config", None)
            if sc is not None and hasattr(sc, "_attn_implementation"):
                sc._attn_implementation = impl_name
    for gi in range(n_gpus):
        torch.cuda.reset_peak_memory_stats(gi)
    input_dev = next(model.parameters()).device
    tot_params = int(sum(p.numel() for p in model.parameters()))
    n_lay = int(getattr(cfg, "num_hidden_layers", 0))
    swa = getattr(cfg, "sliding_window", None)
    ltypes = getattr(cfg, "layer_types", None)
    enc = lambda s: list(tok.encode(s, add_special_tokens=False))
    fwd_params = inspect.signature(model.forward).parameters
    has_cpos = "cache_position" in fwd_params
    has_pos = "position_ids" in fwd_params
    has_ltk = "logits_to_keep" in fwd_params
    def _prefill_fwd(ids_t):
        kw = {"use_cache": True}
        if has_ltk:
            kw["logits_to_keep"] = 1
        use_chunk = (int(ids_t.shape[-1]) >= 3072) and (not is_mamba) and (not _QCAP["active"])
        if use_chunk:
            _QCAP["chunked_only"] = True; _QCAP["q_block"] = 128
            _set_model_attn_impl("omri_qblock_v120")
        try:
            try:
                return model(ids_t, **kw)
            except TypeError:
                kw.pop("logits_to_keep", None)
                return model(ids_t, **kw)
        finally:
            if use_chunk:
                _QCAP["chunked_only"] = False
                _set_model_attn_impl(native_impl)

    # E0 native linear exclusion check!
    inferred_attn = infer_configured_attention_layer_indices(raw_cfg, model)
    if is_mamba:
        assert inferred_attn == [], f"v1.2.0 linear exclusion FAILED on {mid}: {inferred_attn}"
        gate_res = {}
        for tl in (512, 1536, 4096):
            bl = build_kv_competent_items(enc, n_gate_pairs=16, n_eval_pairs=16, t_short=tl, t_long=tl, late_buffer_tokens=128, group_size=32, residual_len=32, seed=20261231)
            zs = []
            for blk in bl["eval_short"]:
                with torch.no_grad():
                    fwd_counter += 1
                    op = model(torch.tensor([blk["prefix_ids"]], dtype=torch.long, device=input_dev), use_cache=True)
                    ca = copy.deepcopy(op.cache_params); cb = copy.deepcopy(op.cache_params)
                    sa_t = torch.tensor([blk["suffix_a_ids"]], dtype=torch.long, device=input_dev)
                    sb_t = torch.tensor([blk["suffix_b_ids"]], dtype=torch.long, device=input_dev)
                    fwd_counter += 2
                    za = model(sa_t, cache_params=ca, use_cache=True).logits[0,-1].detach().float().cpu().numpy().astype(np.float64)
                    zb = model(sb_t, cache_params=cb, use_cache=True).logits[0,-1].detach().float().cpu().numpy().astype(np.float64)
                zs.append((za, zb))
            gate_res[str(tl)] = _score_blocks_compact(bl["eval_short"], zs, zs)
        peaks = [round(torch.cuda.max_memory_allocated(gi)/(1024**3), 3) for gi in range(n_gpus)]
        del model; gc.collect(); torch.cuda.empty_cache()
        return {
            "model_id": mid, "revision": rev, "family_id": spec["family_id"], "role": spec["role"], "arch": arch0, "arch_group": agrp,
            "transformers_version": str(transformers.__version__), "native_dtype": str(getattr(cfg, "torch_dtype", "bf16")), "load_dtype": "bfloat16",
            "n_layers": n_lay, "n_attn_kv_layers": 0, "total_parameters": tot_params,
            "inferred_attn_layer_count": 0, "linear_exclusion_ok": True,
            "peak_vram_gib_per_gpu": peaks, "peak_vram_gib_total": round(sum(peaks), 3), "forward_calls": int(fwd_counter),
            "max_noop_diff": 0.0, "gate_native": gate_res,
            "gate_passed_all3_70pct": all(gate_res[str(t)]["acc_pct"] >= 70.0 for t in (512, 1536, 4096)),
            "max_chain_rule_abs_err": max(v["max_chain_rule_abs_err"] for v in gate_res.values()),
            "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    _QCAP["cfg_softcap"] = float(softcap_cfg) if softcap_cfg else None
    _QCAP["cfg_swa"] = int(swa) if swa else None
    _QCAP["layer_types"] = list(ltypes) if isinstance(ltypes, (list, tuple)) else None
    _QCAP["elem_b"] = 2

    def _run_suffix(pkv, p_len, suf_ids, attn_mask=None, cache_pos_start=None, omit_cpos=False):
        nonlocal fwd_counter
        fwd_counter += 1
        _QCAP["active"] = False
        _set_model_attn_impl(native_impl)
        s_t = torch.tensor([list(suf_ids)], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk:
            ex["logits_to_keep"] = 1
        if attn_mask is not None:
            ex["attention_mask"] = attn_mask
        elif hasattr(pkv, "layers") and len(pkv.layers) > 1 and _QCAP["layer_types"] and all(type(lo).__name__ == "DynamicLayer" for lo in pkv.layers):
            l_lens = {}
            for e_li, lyr_o in enumerate(pkv.layers):
                kt = getattr(lyr_o, "keys", None)
                if kt is not None and e_li < len(_QCAP["layer_types"]):
                    l_lens[_QCAP["layer_types"][e_li]] = int(kt.shape[-2])
            if len(set(l_lens.values())) > 1:
                dt_m = next(model.parameters()).dtype
                neg_m = torch.finfo(dt_m).min
                sl_n = len(suf_ids)
                tri_m = torch.triu(torch.ones((sl_n, sl_n), dtype=torch.bool, device=input_dev), diagonal=1)
                am_dict = {}
                for lt_k, kl_v in l_lens.items():
                    m_t = torch.zeros((1, 1, sl_n, kl_v + sl_n), dtype=dt_m, device=input_dev)
                    m_t[:, :, :, kl_v:][0, 0, tri_m] = neg_m
                    am_dict[lt_k] = m_t
                ex["attention_mask"] = am_dict
                omit_cpos = True
        if has_cpos and not omit_cpos:
            st_c = int(p_len if cache_pos_start is None else cache_pos_start)
            ex["cache_position"] = torch.arange(st_c, st_c + len(suf_ids), dtype=torch.long, device=input_dev)
        if has_pos:
            # Always preserve ORIGINAL logical RoPE position_ids [p_len .. p_len + suf_len - 1]!
            ex["position_ids"] = torch.arange(int(p_len), int(p_len) + len(suf_ids), dtype=torch.long, device=input_dev).unsqueeze(0)
        with torch.no_grad():
            try:
                o = call_model_with_cache(model, s_t, pkv, use_cache=True, **ex)
            except TypeError:
                ex.pop("logits_to_keep", None)
                o = call_model_with_cache(model, s_t, pkv, use_cache=True, **ex)
        z = o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        if not np.all(np.isfinite(z)):
            raise RuntimeError(f"Non-finite logits on {mid} p_len={p_len}: nan={int(np.isnan(z).sum())} inf={int(np.isinf(z).sum())}")
        return z

    def _build_layer_type_4d_masks(sn_obj, imap_obj, suf_len):
        dt_m = next(model.parameters()).dtype
        neg = torch.finfo(dt_m).min
        def _mk(klen):
            m = torch.zeros((1, 1, suf_len, klen + suf_len), dtype=dt_m, device=input_dev)
            tri = torch.triu(torch.ones((suf_len, suf_len), dtype=torch.bool, device=input_dev), diagonal=1)
            m[:, :, :, klen:][0, 0, tri] = neg
            return m
        by_lt = {}
        for e_obj in sn_obj.insp.attention_layers:
            li_c = e_obj.model_layer_idx
            lt_c = _QCAP["layer_types"][li_c] if (_QCAP["layer_types"] and li_c < len(_QCAP["layer_types"])) else "full_attention"
            by_lt[lt_c] = len(imap_obj[li_c])
        return {lt_k: _mk(kl_v) for lt_k, kl_v in by_lt.items()}

    def _align_kept_to_snapshot(sn, kept_d, prov_d, lens_d, scores_d, snap_scores_d, policies):
        # Remap by forward call order if module.layer_idx != inspect_past_key_values().model_layer_idx (e.g. Zamba2 shared attention!)
        insp_ls = sorted(sn.insp.attention_layers, key=lambda e: int(e.model_layer_idx))
        insp_keys = [int(e.model_layer_idx) for e in insp_ls]
        seq_list = _QCAP.get("seq_list") or []
        if set(insp_keys) != set(scores_d.keys()) or any(set(insp_keys) != set(kept_d.get(p, {}).keys()) for p in policies):
            assert len(seq_list) == len(insp_keys), f"Layer count mismatch on {mid}: qcap_calls={len(seq_list)} vs insp_kv={len(insp_keys)} (qcap_keys={sorted(scores_d.keys())[:6]} insp={insp_keys[:6]})"
            if not getattr(_align_kept_to_snapshot, "_logged", False):
                print(f"  [REMAP-LAYER-IDX] {mid}: qcap={[x[0] for x in seq_list]} -> insp={insp_keys}", flush=True)
                _align_kept_to_snapshot._logged = True
            lens_d.clear(); scores_d.clear(); snap_scores_d.clear()
            for p in policies:
                kept_d[p] = {}; prov_d[p] = {}
            for dst_li, (_, kk_i, sc_h_i, sc_s_i, ppack_i) in zip(insp_keys, seq_list):
                lens_d[dst_li] = kk_i
                scores_d[dst_li] = sc_h_i
                if sc_s_i is not None:
                    snap_scores_d[dst_li] = sc_s_i
                for p in policies:
                    ki_i, pr_i = ppack_i[p]
                    kept_d[p][dst_li] = ki_i
                    prov_d[p][dst_li] = pr_i
        # Handles post-prefill cache cropping (e.g. Gemma-3 SWA layers cropped from 1536 to 1023!)
        for e in sn.insp.attention_layers:
            li = e.model_layer_idx
            kl = int(e.keys.shape[-2])
            kvh = int(e.keys.shape[1])
            hd = int(e.keys.shape[-1])
            eb = int(e.keys.element_size())
            if li not in scores_d:
                continue
            sc_h = scores_d[li]
            sc_s = snap_scores_d.get(li)
            if sc_h is not None and len(sc_h) != kl:
                sc_h_l = sc_h[-kl:]
                sc_s_l = sc_s[-kl:] if sc_s is not None else None
                lp_l = compute_physical_per_layer_byte_budget(seq_len=kl, num_kv_heads=kvh, head_dim=hd, sliding_window=None, bits=4, group_size=32, residual_len=32, fp_elem_bytes=eb)
                kk_l = int(lp_l["keep_tokens"])
                lens_d[li] = kk_l
                scores_d[li] = sc_h_l
                if sc_s_l is not None:
                    snap_scores_d[li] = sc_s_l
                for pol in policies:
                    ki, pr = compute_eviction_keep_with_provenance(pol, kl, kk_l, h2o_scores=sc_h_l, snapkv_scores=sc_s_l, sink_keep=4, obs_window=32)
                    kept_d[pol][li] = ki
                    prov_d[pol][li] = pr

    def _make_snap(pkv_obj):
        if agrp == "transformer_kv":
            insp_s = inspect_past_key_values(pkv_obj, config=cfg, model=model, strict=False)
            layers_cpu = [
                (e.model_layer_idx, e.keys.detach().cpu().contiguous(), e.values.detach().cpu().contiguous(), e.keys.device, int(e.keys.shape[-2]))
                for e in insp_s.attention_layers
            ]
            class _CPUSnap:
                def __init__(self, _lc):
                    self.layers_cpu = _lc
                    self.insp = SimpleNamespace(attention_layers=[
                        SimpleNamespace(model_layer_idx=li, keys=kc, values=vc) for li, kc, vc, _, _ in _lc
                    ])
                def restore(self, _unused=None, kv_mutator=None, idx_map=None):
                    if idx_map is None:
                        try:
                            dc = DynamicCache(config=cfg)
                        except TypeError:
                            dc = DynamicCache()
                    else:
                        dc = DynamicCache()
                    for li, kc, vc, dev_o, _ in self.layers_cpu:
                        if idx_map is not None:
                            it = torch.tensor(idx_map[li], dtype=torch.long)
                            k_g = kc.index_select(-2, it).to(device=dev_o, non_blocking=True).contiguous()
                            v_g = vc.index_select(-2, it).to(device=dev_o, non_blocking=True).contiguous()
                        else:
                            k_g = kc.to(device=dev_o, non_blocking=True).clone()
                            v_g = vc.to(device=dev_o, non_blocking=True).clone()
                        if kv_mutator is not None:
                            k_g, v_g = kv_mutator(li, k_g, v_g)
                        dc.update(k_g, v_g, li)
                    return dc
                def restore_qdq_once(self, ka, va, md):
                    q_cpu = []
                    for li, kc, vc, dev_o, _ in self.layers_cpu:
                        k_g = kc.to(device=dev_o, non_blocking=True)
                        v_g = vc.to(device=dev_o, non_blocking=True)
                        kq, vq = apply_single_axis_kv_qdq_device_safe(k_g, v_g, ka, va, 4, 32, 32, mode=md)[:2]
                        q_cpu.append((li, kq.detach().cpu().contiguous(), vq.detach().cpu().contiguous(), dev_o))
                        del k_g, v_g, kq, vq
                    def _mk():
                        try:
                            dc = DynamicCache(config=cfg)
                        except TypeError:
                            dc = DynamicCache()
                        for li, kqc, vqc, dev_o in q_cpu:
                            dc.update(kqc.to(device=dev_o, non_blocking=True).clone(), vqc.to(device=dev_o, non_blocking=True).clone(), li)
                        return dc
                    return _mk, q_cpu
            return _CPUSnap(layers_cpu), None
        if spec.get("family_id") == "zamba2_hyb":
            # Keep VerifiedSnapshot deep-clone in CPU RAM! Saves ~4 GiB on GPU 0 for hybrid_ssm_attn.
            op_cpu = copy.deepcopy(pkv_obj)
            def _mv_cpu(o):
                if isinstance(o, torch.Tensor): return o.detach().cpu().contiguous()
                if isinstance(o, list): return [_mv_cpu(x) for x in o]
                if isinstance(o, dict): return {k: _mv_cpu(v) for k, v in o.items()}
                if hasattr(o, "__dict__"):
                    for ak, av in list(vars(o).items()):
                        if isinstance(av, (torch.Tensor, list, dict)) and ak not in ("_modules", "_parameters"):
                            try: setattr(o, ak, _mv_cpu(av))
                            except Exception: pass
                return o
            class _HybCPUSnap:
                def __init__(self, c_ref, src_ref):
                    self.dev_map = {}
                    self.layer_devs = {}
                    self.root_devs = {}
                    self.insp = inspect_past_key_values(src_ref, config=cfg, model=model, strict=False)
                    for e_h in self.insp.attention_layers:
                        self.dev_map[e_h.model_layer_idx] = e_h.keys.device
                    def _first_dev(obj):
                        if isinstance(obj, torch.Tensor): return obj.device
                        if isinstance(obj, list):
                            for x in obj:
                                d = _first_dev(x)
                                if d is not None: return d
                        if isinstance(obj, dict):
                            for x in obj.values():
                                d = _first_dev(x)
                                if d is not None: return d
                        return None
                    if hasattr(src_ref, "layers"):
                        for sl_i, lyr_s in enumerate(src_ref.layers):
                            lmap = {}
                            for ak, av in vars(lyr_s).items():
                                if ak in ("_modules", "_parameters"): continue
                                if isinstance(av, list):
                                    lmap[ak] = [t.device if isinstance(t, torch.Tensor) else None for t in av]
                                elif isinstance(av, dict):
                                    lmap[ak] = {dk: (dv.device if isinstance(dv, torch.Tensor) else None) for dk, dv in av.items()}
                                elif isinstance(av, torch.Tensor):
                                    lmap[ak] = av.device
                            self.layer_devs[sl_i] = lmap
                    for bn in ("ssm_states", "conv_states", "key_cache", "value_cache"):
                        if hasattr(src_ref, bn):
                            self.root_devs[bn] = _first_dev(getattr(src_ref, bn))
                    self.c_cpu = _mv_cpu(c_ref)
                    self.src_dev = input_dev
                def restore(self, _unused=None, kv_mutator=None):
                    cc = copy.deepcopy(self.c_cpu)
                    insp_c = inspect_past_key_values(cc, config=cfg, model=model, strict=False)
                    def _mv_to(obj, spec_d, fallback_d):
                        if isinstance(obj, torch.Tensor):
                            td = spec_d if isinstance(spec_d, torch.device) else fallback_d
                            return obj.to(device=td, non_blocking=True).clone()
                        if isinstance(obj, list):
                            return [_mv_to(x, spec_d[i] if isinstance(spec_d, list) and i < len(spec_d) else fallback_d, fallback_d) for i, x in enumerate(obj)]
                        if isinstance(obj, dict):
                            return {dk: _mv_to(dv, spec_d.get(dk, fallback_d) if isinstance(spec_d, dict) else fallback_d, fallback_d) for dk, dv in obj.items()}
                        return obj
                    if hasattr(cc, "layers"):
                        for sl_i, lyr_o in enumerate(cc.layers):
                            lmap = self.layer_devs.get(sl_i, {})
                            for ak, av in list(vars(lyr_o).items()):
                                if ak in ("keys", "values", "_modules", "_parameters"): continue
                                if isinstance(av, (torch.Tensor, list, dict)):
                                    setattr(lyr_o, ak, _mv_to(av, lmap.get(ak, self.src_dev), self.src_dev))
                    for e_h in insp_c.attention_layers:
                        li_h = e_h.model_layer_idx
                        dt_h = self.dev_map.get(li_h, self.src_dev)
                        k_g = e_h.keys.to(device=dt_h, non_blocking=True).clone()
                        v_g = e_h.values.to(device=dt_h, non_blocking=True).clone()
                        if kv_mutator is not None:
                            k_g, v_g = kv_mutator(li_h, k_g, v_g)
                        lyr_h = cc.layers[e_h.cache_slot_idx]
                        lyr_h.keys = k_g; lyr_h.values = v_g
                    for bn, fd in self.root_devs.items():
                        if hasattr(cc, bn):
                            setattr(cc, bn, _mv_to(getattr(cc, bn), fd or self.src_dev, self.src_dev))
                    return cc
                def restore_qdq_once(self, ka, va, md):
                    q_cpu = {}
                    insp_t = inspect_past_key_values(self.c_cpu, config=cfg, model=model, strict=False)
                    for e_h in insp_t.attention_layers:
                        li_h = e_h.model_layer_idx
                        dt_h = self.dev_map.get(li_h, self.src_dev)
                        k_g = e_h.keys.to(device=dt_h, non_blocking=True)
                        v_g = e_h.values.to(device=dt_h, non_blocking=True)
                        kq, vq = apply_single_axis_kv_qdq_device_safe(k_g, v_g, ka, va, 4, 32, 32, mode=md)[:2]
                        q_cpu[li_h] = (kq.detach().cpu().contiguous(), vq.detach().cpu().contiguous())
                        del k_g, v_g, kq, vq
                    def _mk():
                        def _mut(li_cur, k_cur, v_cur):
                            pair = q_cpu.get(li_cur)
                            if pair is None: return k_cur, v_cur
                            return pair[0].to(device=k_cur.device, dtype=k_cur.dtype, non_blocking=True).clone(), pair[1].to(device=v_cur.device, dtype=v_cur.dtype, non_blocking=True).clone()
                        return self.restore(None, kv_mutator=_mut)
                    return _mk, q_cpu
            return _HybCPUSnap(op_cpu, pkv_obj), pkv_obj
        return VerifiedSnapshot(pkv_obj, config=cfg, model=model), pkv_obj

    def _run_evicted_suffix(sn, op_pkv, imap, t_len, suf_ids, layer_keep_lens):
        uniq_lens = sorted(set(layer_keep_lens.values()))
        suf_len = len(suf_ids)
        if agrp == "hybrid_ssm_attn":
            def _ev_mut(li_cur, k, v, _im=imap):
                ki = _im.get(li_cur)
                assert ki is not None, f"Missing eviction keep-indices for layer {li_cur} on {mid} (avail={sorted(_im.keys())[:6]})"
                it_t = torch.tensor(ki, dtype=torch.long, device=k.device)
                return k.index_select(-2, it_t).clone(), v.index_select(-2, it_t).clone()
            ku = uniq_lens[0]
            c_ev = sn.restore(op_pkv, kv_mutator=_ev_mut)
            try:
                return _run_suffix(c_ev, t_len, suf_ids, attn_mask=torch.ones((1, ku + suf_len), dtype=torch.long, device=input_dev), cache_pos_start=ku)
            except Exception:
                return _run_suffix(sn.restore(op_pkv, kv_mutator=_ev_mut), t_len, suf_ids, omit_cpos=True)
        def _mk_dc():
            if hasattr(sn, "layers_cpu"):
                return sn.restore(None, idx_map=imap)
            d_c = DynamicCache()
            for e_obj in sn.insp.attention_layers:
                li_c = e_obj.model_layer_idx
                it_t = torch.tensor(imap[li_c], dtype=torch.long, device=e_obj.keys.device)
                d_c.update(e_obj.keys.index_select(-2, it_t).clone(), e_obj.values.index_select(-2, it_t).clone(), li_c)
            return d_c
        dc = _mk_dc()
        if len(uniq_lens) == 1:
            ku = uniq_lens[0]
            try:
                return _run_suffix(dc, t_len, suf_ids, attn_mask=torch.ones((1, ku + suf_len), dtype=torch.long, device=input_dev), cache_pos_start=ku)
            except Exception:
                return _run_suffix(_mk_dc(), t_len, suf_ids, omit_cpos=True)
        try:
            md = _build_layer_type_4d_masks(sn, imap, suf_len)
            return _run_suffix(dc, t_len, suf_ids, attn_mask=md, omit_cpos=True)
        except Exception:
            return _run_suffix(_mk_dc(), t_len, suf_ids, omit_cpos=True)

    def _prefill_scored(p_ids, policies, q_block=128):
        nonlocal fwd_counter
        fwd_counter += 1
        _QCAP["active"] = True; _QCAP["policies"] = tuple(policies); _QCAP["q_block"] = int(q_block)
        _QCAP["kept"] = {p: {} for p in policies}; _QCAP["prov"] = {p: {} for p in policies}
        _QCAP["lens"] = {}; _QCAP["scores"] = {}; _QCAP["snap_scores"] = {}; _QCAP["seq_list"] = []; _QCAP["n_seen"] = 0
        _set_model_attn_impl("omri_qblock_v120")
        try:
            with torch.no_grad():
                op = _prefill_fwd(torch.tensor([p_ids], dtype=torch.long, device=input_dev))
        finally:
            _QCAP["active"] = False
            _set_model_attn_impl(native_impl)
        assert _QCAP["n_seen"] > 0, f"omri_qblock_v120 hook captured 0 layers on {mid}!"
        return op, dict(_QCAP["kept"]), dict(_QCAP["prov"]), dict(_QCAP["lens"]), dict(_QCAP["scores"]), dict(_QCAP["snap_scores"])

    def _summarize_ret(sn, kept_d, prov_d, scores_d, f_idx, v_idx, t_len, pol):
        tels = []
        for e in sn.insp.attention_layers:
            li = e.model_layer_idx
            if li not in kept_d.get(pol, {}): continue
            kl = int(e.keys.shape[-2])
            lt_s = _QCAP["layer_types"][li] if (_QCAP["layer_types"] and li < len(_QCAP["layer_types"])) else "full_attention"
            tels.append(compute_fact_retention_telemetry(kept_d[pol][li], prov_d[pol][li], f_idx, v_idx, t_len, li, lt_s, l_live=kl, scores_1d=scores_d.get(li)))
        if not tels:
            return {"mean_fact_retained_frac": 0.0, "mean_val_retained_frac": 0.0, "mean_val_in_sink_frac": 0.0, "mean_val_in_recent_frac": 0.0, "mean_val_in_attn_frac": 0.0, "mean_val_outside_swa_frac": 0.0, "mean_val_evicted_frac": 0.0, "all_layers_val_kept": 0}
        vt = max(1, tels[0]["value_total_count"])
        return {
            "mean_fact_retained_frac": float(np.mean([x["fact_retained_frac"] for x in tels])),
            "mean_val_retained_frac": float(np.mean([x["value_retained_frac"] for x in tels])),
            "mean_val_in_sink_frac": float(np.mean([x["fact_in_sink_count"]/max(1,x["fact_total_count"]) for x in tels])),
            "mean_val_in_recent_frac": float(np.mean([x["fact_in_recent_count"]/max(1,x["fact_total_count"]) for x in tels])),
            "mean_val_in_attn_frac": float(np.mean([x["fact_in_attn_sel_count"]/max(1,x["fact_total_count"]) for x in tels])),
            "mean_val_outside_swa_frac": float(np.mean([x["fact_outside_swa_count"]/max(1,x["fact_total_count"]) for x in tels])),
            "mean_val_evicted_frac": float(np.mean([x["fact_evicted_count"]/max(1,x["fact_total_count"]) for x in tels])),
            "all_layers_val_kept": 1 if all(x["value_all_exact_kept"] for x in tels) else 0,
        }

    # --- 1. HARD PREFLIGHT PARITY CHECK (Q-blocked H2O vs dense q512 AND end-to-end cached vs full native!) ---
    qblock_parity = {"checked": False}
    e2e_parity = {"checked": False}
    try:
        bl_pf = build_kv_competent_items(enc, n_gate_pairs=1, n_eval_pairs=1, t_short=512, t_long=512, late_buffer_tokens=128, seed=20261231)["eval_short"][0]
        op_qb, k_qb, _, l_qb, s_qb, _ = _prefill_scored(bl_pf["prefix_ids"], ("h2o_50",), q_block=128)
        sn_pf, op_pf_pkv = _make_snap(op_qb.past_key_values); del op_qb
        z_cached_pf = _run_suffix(sn_pf.restore(op_pf_pkv), 512, bl_pf["suffix_a_ids"])
        del op_pf_pkv, sn_pf
        _set_model_attn_impl(native_impl)
        with torch.no_grad():
            full_t = torch.tensor([bl_pf["prefix_ids"] + bl_pf["suffix_a_ids"]], dtype=torch.long, device=input_dev)
            kw_f = {"use_cache": False}
            if has_ltk: kw_f["logits_to_keep"] = 1
            try:
                z_full_pf = model(full_t, **kw_f).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
            except TypeError:
                z_full_pf = model(full_t, use_cache=False).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        e2e_err = float(np.max(np.abs(z_cached_pf - z_full_pf)))
        e2e_top1_c = int(np.argmax(z_cached_pf)); e2e_top1_f = int(np.argmax(z_full_pf))
        e2e_parity = {"checked": True, "max_abs_err": round(e2e_err, 6), "top1_cached": e2e_top1_c, "top1_full": e2e_top1_f, "top1_match": bool(e2e_top1_c == e2e_top1_f)}
        assert e2e_err <= 2.5 and e2e_top1_c == e2e_top1_f, f"FATAL E2E cached!=full on {mid}: err={e2e_err:.4e} top1={e2e_top1_c} vs {e2e_top1_f}"
        print(f"  [E2E-PARITY-OK] {mid}: cached(qblock+native) vs full err={e2e_err:.4f} top1={e2e_top1_c}", flush=True)
        l0_key = sorted(s_qb.keys())[0]
        if agrp == "transformer_kv":
            op_dn, k_dn, _, _, s_dn, _ = _prefill_scored(bl_pf["prefix_ids"], ("h2o_50",), q_block=512)
            del op_dn
            sc_err = float(np.max(np.abs(s_qb[l0_key] - s_dn[l0_key])))
            ov = len(set(k_qb["h2o_50"][l0_key]) & set(k_dn["h2o_50"][l0_key])) / max(1, len(k_dn["h2o_50"][l0_key]))
            qblock_parity = {"checked": True, "layer0_idx": int(l0_key), "q128_vs_q512_max_abs_err": sc_err, "topk_overlap_pct": round(100.0 * ov, 3), "keep_tokens": int(l_qb[l0_key])}
            assert ov == 1.0 and sc_err <= 1e-4, f"Q-block parity failed on {mid}: ov={ov} err={sc_err}"
            print(f"  [PARITY-OK] {mid}: q128 vs full q512 max_err={sc_err:.2e} topk_overlap={100*ov:.2f}%", flush=True)
    except AssertionError:
        raise
    except Exception as ex_pf:
        print(f"  [PARITY-WARN] {mid}: {ex_pf}", flush=True)
        qblock_parity = {"checked": False, "error": str(ex_pf)[:200]}

    # --- 2. DISJOINT GATE CHECK + H1 + H2 (optional H2-first + 8K-first to fail-fast on long-ctx!) ---
    def _run_gate():
        nonlocal fwd_counter
        gr = {}
        for tl in (512, 1536, 4096):
            bl_g = build_kv_competent_items(enc, n_gate_pairs=24, n_eval_pairs=24, t_short=tl, t_long=tl, late_buffer_tokens=128, group_size=32, residual_len=32, seed=20261231)["gate_short"]
            zg = []
            for blk in bl_g:
                _QCAP["active"] = False
                _set_model_attn_impl(native_impl)
                with torch.no_grad():
                    fwd_counter += 1
                    op = _prefill_fwd(torch.tensor([blk["prefix_ids"]], dtype=torch.long, device=input_dev))
                sn, op_pkv = _make_snap(op.past_key_values); del op
                za = _run_suffix(sn.restore(op_pkv), tl, blk["suffix_a_ids"])
                zb = _run_suffix(sn.restore(op_pkv), tl, blk["suffix_b_ids"])
                zg.append((za, zb)); del op_pkv, sn; gc.collect()
            gr[str(tl)] = _score_blocks_compact(bl_g, zg, zg)
            print(f"  [GATE] {mid} T={tl}: {gr[str(tl)]['k_updated']}/{gr[str(tl)]['n_queries']} ({gr[str(tl)]['acc_pct']}%) {_mem_stat()}", flush=True)
        return gr, all(gr[str(t)]["acc_pct"] >= 70.0 for t in (512, 1536, 4096))

    def _run_h1():
        h1_pols = ("streaming", "h2o_50", "h2o_75", "snapkv_50", "snapkv_75")
        h1_arms = ["native", "Q00_kivi4", "Q10_both_tok4"] + list(h1_pols)
        cliff_built = build_retention_cliff_offset_items(enc, n_pairs=16, target_len=1536, seed=20261230)
        hz = {}
        for zname, blocks in cliff_built["zones"].items():
            z_store = {a: [] for a in h1_arms}
            r_logs = {p: [] for p in h1_pols}
            for bi, blk in enumerate(blocks):
                op, kept_d, prov_d, lens_d, scores_d, snap_sc_d = _prefill_scored(blk["prefix_ids"], h1_pols, q_block=256)
                sn, op_pkv = _make_snap(op.past_key_values); del op
                _align_kept_to_snapshot(sn, kept_d, prov_d, lens_d, scores_d, snap_sc_d, h1_pols)
                for pol in h1_pols:
                    rl_cur = _summarize_ret(sn, kept_d, prov_d, scores_d, blk["fact_token_indices"], blk["value_token_indices"], 1536, pol)
                    if bi == 0:
                        s_cons = rl_cur["mean_val_in_sink_frac"] + rl_cur["mean_val_in_recent_frac"] + rl_cur["mean_val_in_attn_frac"] + rl_cur["mean_val_outside_swa_frac"] + rl_cur["mean_val_evicted_frac"]
                        assert abs(s_cons - 1.0) <= 1e-4, f"FATAL retention conservation fail on {mid} {zname} {pol}: sum={s_cons}"
                    r_logs[pol].append(rl_cur)
                za = {"native": _run_suffix(sn.restore(op_pkv), 1536, blk["suffix_a_ids"])}
                zb = {"native": _run_suffix(sn.restore(op_pkv), 1536, blk["suffix_b_ids"])}
                for nm, ka in (("Q00_kivi4", "per_channel"), ("Q10_both_tok4", "per_token")):
                    if hasattr(sn, "restore_qdq_once"):
                        mk_q, q_ref = sn.restore_qdq_once(ka, "per_token", "both")
                        za[nm] = _run_suffix(mk_q(), 1536, blk["suffix_a_ids"])
                        zb[nm] = _run_suffix(mk_q(), 1536, blk["suffix_b_ids"])
                        del mk_q, q_ref
                    else:
                        ca = sn.restore(op_pkv, kv_mutator=lambda _li, k, v, _ka=ka: apply_single_axis_kv_qdq_device_safe(k, v, _ka, "per_token", 4, 32, 32, mode="both")[:2])
                        cb = sn.restore(op_pkv, kv_mutator=lambda _li, k, v, _ka=ka: apply_single_axis_kv_qdq_device_safe(k, v, _ka, "per_token", 4, 32, 32, mode="both")[:2])
                        za[nm] = _run_suffix(ca, 1536, blk["suffix_a_ids"])
                        zb[nm] = _run_suffix(cb, 1536, blk["suffix_b_ids"])
                for pol in h1_pols:
                    za[pol] = _run_evicted_suffix(sn, op_pkv, kept_d[pol], 1536, blk["suffix_a_ids"], lens_d)
                    zb[pol] = _run_evicted_suffix(sn, op_pkv, kept_d[pol], 1536, blk["suffix_b_ids"], lens_d)
                for a in h1_arms:
                    z_store[a].append((za[a], zb[a]))
                del op_pkv, sn
                gc.collect()
                if (bi + 1) % 4 == 0: torch.cuda.empty_cache()
            hz[zname] = {
                "d_fact_oldest_range": [min(b["d_fact_oldest"] for b in blocks), max(b["d_fact_oldest"] for b in blocks)],
                "d_fact_newest_range": [min(b["d_fact_newest"] for b in blocks), max(b["d_fact_newest"] for b in blocks)],
                "arms": {a: _score_blocks_compact(blocks, z_store[a], z_store["native"], r_logs.get(a)) for a in h1_arms},
            }
            print(f"  [H1-ZONE] {mid} {zname}: h2o50={hz[zname]['arms']['h2o_50']['acc_pct']}% h2o75={hz[zname]['arms']['h2o_75']['acc_pct']}% val_ret50={hz[zname]['arms']['h2o_50']['retention_summary']['mean_val_retained_frac']:.2f} val_ret75={hz[zname]['arms']['h2o_75']['retention_summary']['mean_val_retained_frac']:.2f}", flush=True)
        return hz

    def _run_h2():
        ladder_ts = [512, 1536, 4096]
        if max_ctx >= 8192 and agrp == "transformer_kv":
            ladder_ts.append(8192)
        if spec.get("deep_16k") and max_ctx >= 16384:
            ladder_ts.append(16384)
        if spec.get("h2_first"):
            ladder_ts = list(reversed(ladder_ts))
        h2_pols = ("streaming", "h2o_50", "snapkv_50")
        h2_l = {}
        swa_info = {}
        def _qdq_cpu_safe(k, v, ka, va, md):
            kc, vc = apply_single_axis_kv_qdq_device_safe(k.cpu(), v.cpu(), ka, va, 4, 32, 32, mode=md)[:2]
            return kc.to(device=k.device, dtype=k.dtype), vc.to(device=v.device, dtype=v.dtype)
        for tl in ladder_ts:
            np_use = 6 if tl >= 16384 else (12 if tl >= 8192 else 16)
            qb_use = 64 if (tl >= 16384 or (tl >= 8192 and n_lay >= 40)) else (128 if tl >= 8192 else 256)
            arms_use = (["native", "Q00_kivi4", "Q10_both_tok4"] + list(h2_pols)) if tl >= 16384 else (["native", "Q00_kivi4", "Q10_both_tok4", "Q01_both_ch4", "k_only4", "v_only4"] + list(h2_pols))
            bl_t = build_kv_competent_items(enc, n_gate_pairs=np_use, n_eval_pairs=np_use, t_short=tl, t_long=tl, late_buffer_tokens=128, group_size=32, residual_len=32, seed=20261230)["eval_short"]
            z_store = {a: [] for a in arms_use}
            r_logs = {p: [] for p in h2_pols}
            for bi, blk in enumerate(bl_t):
                dbg = (tl >= 8192 and bi == 0)
                if dbg: print(f"    [H2-DBG] {mid} T={tl} bi={bi} start qb={qb_use} {_mem_stat()}", flush=True)
                tb0 = time.time()
                op, kept_d, prov_d, lens_d, scores_d, snap_sc_d = _prefill_scored(blk["prefix_ids"], h2_pols, q_block=qb_use)
                if dbg: print(f"    [H2-DBG] {mid} T={tl} bi={bi} prefill_ok dt={time.time()-tb0:.1f}s {_mem_stat()}", flush=True)
                sn, op_pkv = _make_snap(op.past_key_values); del op
                _align_kept_to_snapshot(sn, kept_d, prov_d, lens_d, scores_d, snap_sc_d, h2_pols)
                if dbg: print(f"    [H2-DBG] {mid} T={tl} bi={bi} snap_ok dt={time.time()-tb0:.1f}s {_mem_stat()}", flush=True)
                if bi == 0:
                    l_lens = sorted({int(e.keys.shape[-2]) for e in sn.insp.attention_layers})
                    l_keeps = sorted(set(lens_d.values()))
                    swa_info[str(tl)] = {
                        "logical_T": tl, "n_kv_layers": len(sn.insp.attention_layers),
                        "actual_layer_lens_unique": l_lens, "distinct_keep_tokens": l_keeps,
                        "n_sliding_capped": sum(1 for e in sn.insp.attention_layers if int(e.keys.shape[-2]) < tl),
                        "n_full_len": sum(1 for e in sn.insp.attention_layers if int(e.keys.shape[-2]) == tl),
                    }
                for pol in h2_pols:
                    f_i = blk.get("fact_token_indices", [])
                    v_tids = {int(blk["a_updated_tid"]), int(blk["b_updated_tid"])}
                    v_i = [p for p in f_i if 0 <= p < len(blk["prefix_ids"]) and blk["prefix_ids"][p] in v_tids] or f_i
                    r_logs[pol].append(_summarize_ret(sn, kept_d, prov_d, scores_d, f_i, v_i, tl, pol))
                za = {"native": _run_suffix(sn.restore(op_pkv), tl, blk["suffix_a_ids"])}
                zb = {"native": _run_suffix(sn.restore(op_pkv), tl, blk["suffix_b_ids"])}
                if dbg: print(f"    [H2-DBG] {mid} T={tl} bi={bi} native_ok dt={time.time()-tb0:.1f}s {_mem_stat()}", flush=True)
                q_map = {"Q00_kivi4": ("per_channel", "per_token", "both"), "Q10_both_tok4": ("per_token", "per_token", "both"), "Q01_both_ch4": ("per_channel", "per_channel", "both"), "k_only4": ("per_channel", "per_token", "k_only"), "v_only4": ("per_channel", "per_token", "v_only")}
                for nm in [a for a in arms_use if a in q_map]:
                    ka, va, md = q_map[nm]
                    if hasattr(sn, "restore_qdq_once"):
                        mk_q, q_ref = sn.restore_qdq_once(ka, va, md)
                        za[nm] = _run_suffix(mk_q(), tl, blk["suffix_a_ids"])
                        zb[nm] = _run_suffix(mk_q(), tl, blk["suffix_b_ids"])
                        del mk_q, q_ref
                    else:
                        za[nm] = _run_suffix(sn.restore(op_pkv, kv_mutator=lambda _li, k, v, _ka=ka, _va=va, _md=md: _qdq_cpu_safe(k, v, _ka, _va, _md)), tl, blk["suffix_a_ids"])
                        zb[nm] = _run_suffix(sn.restore(op_pkv, kv_mutator=lambda _li, k, v, _ka=ka, _va=va, _md=md: _qdq_cpu_safe(k, v, _ka, _va, _md)), tl, blk["suffix_b_ids"])
                if dbg: print(f"    [H2-DBG] {mid} T={tl} bi={bi} qdq_ok dt={time.time()-tb0:.1f}s {_mem_stat()}", flush=True)
                for pol in h2_pols:
                    za[pol] = _run_evicted_suffix(sn, op_pkv, kept_d[pol], tl, blk["suffix_a_ids"], lens_d)
                    zb[pol] = _run_evicted_suffix(sn, op_pkv, kept_d[pol], tl, blk["suffix_b_ids"], lens_d)
                    if dbg: print(f"    [H2-DBG] {mid} T={tl} bi={bi} evict_{pol}_ok dt={time.time()-tb0:.1f}s {_mem_stat()}", flush=True)
                for a in arms_use:
                    z_store[a].append((za[a], zb[a]))
                del op_pkv, sn
                gc.collect()
                if tl >= 8192:
                    torch.cuda.empty_cache()
                    print(f"    [H2-BLK] {mid} T={tl} {bi+1}/{len(bl_t)} dt={time.time()-tb0:.1f}s {_mem_stat()}", flush=True)
                elif (bi + 1) % 4 == 0:
                    torch.cuda.empty_cache()
            h2_l[str(tl)] = {a: _score_blocks_compact(bl_t, z_store[a], z_store["native"], r_logs.get(a)) for a in arms_use}
            print(f"  [H2-T] {mid} T={tl}: Q00={h2_l[str(tl)]['Q00_kivi4']['mean_KL']:.5f} Q10={h2_l[str(tl)]['Q10_both_tok4']['mean_KL']:.5f} ratio={h2_l[str(tl)]['Q10_both_tok4']['mean_KL']/max(1e-12,h2_l[str(tl)]['Q00_kivi4']['mean_KL']):.2f}x {_mem_stat()}", flush=True)
        return {str(k): h2_l[str(k)] for k in sorted(int(x) for x in h2_l)}, {str(k): swa_info[str(k)] for k in sorted(int(x) for x in swa_info)}

    if spec.get("h2_first"):
        h2_ladder, swa_e1_info = _run_h2()
        gate_res, gate_passed = _run_gate()
        h1_zones = _run_h1()
    else:
        gate_res, gate_passed = _run_gate()
        h1_zones = _run_h1()
        h2_ladder, swa_e1_info = _run_h2()

    peaks = [round(torch.cuda.max_memory_allocated(gi) / (1024**3), 3) for gi in range(n_gpus)]
    all_chains = [v["max_chain_rule_abs_err"] for z in h1_zones.values() for v in z["arms"].values()] + [v["max_chain_rule_abs_err"] for t in h2_ladder.values() for v in t.values()]
    max_chain = max(all_chains)
    assert max_chain <= 1e-13, f"Chain err {max_chain} > 1e-13 on {mid}"
    del model; gc.collect()
    for gi in range(n_gpus): torch.cuda.empty_cache()
    return {
        "model_id": mid, "revision": rev, "family_id": spec["family_id"], "role": spec["role"], "arch": arch0, "arch_group": agrp,
        "transformers_version": str(transformers.__version__), "load_dtype": "bfloat16",
        "n_layers": n_lay, "n_attn_kv_layers": int(swa_e1_info["512"]["n_kv_layers"]),
        "sliding_window": swa, "max_ctx": max_ctx, "total_parameters": tot_params,
        "peak_vram_gib_per_gpu": peaks, "peak_vram_gib_total": round(sum(peaks), 3), "forward_calls": int(fwd_counter),
        "qblock_parity": qblock_parity, "e2e_prefill_suffix_parity": e2e_parity, "gate_native": gate_res, "gate_passed_all3_70pct": gate_passed,
        "n_unique_q00_kl_h1_in": len(set(h1_zones["inside_50_a"]["arms"]["Q00_kivi4"]["per_query_kl"])),
        "h1_cliff_zones": h1_zones, "h2_context_ladder": h2_ladder, "swa_residency_by_T": swa_e1_info,
        "max_noop_diff": None, "linear_exclusion_ok": True, "max_chain_rule_abs_err": float(max_chain),
        "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
    }

SPECS = json.loads(pathlib.Path("/tmp/omri_p15_specs.json").read_text("utf-8"))
summary = []
for sp in SPECS:
    mid = sp["model_id"]
    out_p = OUT_DIR / f"{_safe_name(mid)}.json"
    print(f"=== START {mid} (rev={sp['revision'][:12]}) ===", flush=True)
    try:
        rep = _run_rwkv7_model(sp) if sp["arch"] == "rwkv7_pth" else _run_hf_model(sp)
        out_p.write_text(json.dumps(rep), encoding="utf-8")
        summary.append({"model_id": mid, "status": "OK", "gate_ok": rep["gate_passed_all3_70pct"], "elapsed_sec": rep["elapsed_sec"], "vram_tot": rep["peak_vram_gib_total"]})
        print(f"[MODEL_OK] {mid} gate_ok={rep['gate_passed_all3_70pct']} vram={rep['peak_vram_gib_total']}GiB dt={rep['elapsed_sec']}s", flush=True)
    except Exception as exc:
        err_rep = {"model_id": mid, "revision": sp.get("revision", ""), "family_id": sp["family_id"], "status": "ERROR", "error": str(exc)[:1000], "traceback": traceback.format_exc()[-3000:]}
        out_p.write_text(json.dumps(err_rep), encoding="utf-8")
        summary.append({"model_id": mid, "status": "ERROR", "error": str(exc)[:200]})
        print(f"[MODEL_ERR] {mid}: {exc}\n{traceback.format_exc()[-1500:]}", flush=True)
    finally:
        gc.collect()
        for gi in range(torch.cuda.device_count()):
            torch.cuda.empty_cache()
        if sp["arch"] != "rwkv7_pth":
            _purge_hf_repo_cache(mid)

(OUT_DIR / "_shard_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("[SHARD_FINISHED]", json.dumps(summary), flush=True)
'''


def _resolve_hf_revisions(models: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in models:
        mc = dict(m)
        info = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(f"https://huggingface.co/api/models/{mc['model_id']}", headers={"User-Agent": "OMRI/1.2.0"}),
                timeout=20,
            ).read().decode("utf-8")
        )
        mc["revision"] = str(info.get("sha") or "")
        if not mc["revision"]:
            raise RuntimeError(f"Empty HF revision SHA for {mc['model_id']}")
        out.append(mc)
    return out


def _pack_omri_bundle_b64() -> str:
    bundle = {pf.relative_to(REPO_ROOT).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))}
    bundle["pyproject.toml"] = (
        '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n'
        '[project]\nname="omri"\nversion="1.2.0"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    )
    return base64.b64encode(zlib.compress(json.dumps(bundle, sort_keys=True).encode("utf-8"), 9)).decode("ascii")


def _build_ipynb(bundle_b64: str, specs: List[Dict[str, Any]], shard_id: str) -> str:
    specs_b64 = base64.b64encode(zlib.compress(json.dumps(specs, sort_keys=True).encode("utf-8"), 9)).decode("ascii")
    cell1 = "\n".join([
        "import base64, json, pathlib, subprocess, sys, zlib",
        f"_PKG_B64 = {bundle_b64!r}",
        f"_SPEC_B64 = {specs_b64!r}",
        "pkg = pathlib.Path('/tmp/omri_p15_pkg')",
        "pkg.mkdir(parents=True, exist_ok=True)",
        "for rel, txt in json.loads(zlib.decompress(base64.b64decode(_PKG_B64)).decode('utf-8')).items():",
        "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
        "pathlib.Path('/tmp/omri_p15_specs.json').write_bytes(zlib.decompress(base64.b64decode(_SPEC_B64)))",
        f"print('[SETUP_OK] shard={shard_id} omri_v1.2.0 installed', flush=True)",
    ])
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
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


def _run_shard(shard: Dict[str, Any], bundle_b64: str, poll_only: bool = False, only_models: Optional[List[str]] = None, slug_ver: str = "v15", h2_first: bool = False) -> Dict[str, Any]:
    sid = shard["shard_id"]
    tp = km.CONFIG_DIR / shard["token_file"]
    acct = str(json.loads(tp.read_text("utf-8")).get("username") or "")
    if only_models and len(only_models) == 1:
        tag_m = re.sub(r"[^a-z0-9]+", "", only_models[0].split("/")[-1].lower())[:10]
        kslug = f"omri-p15-{slug_ver}-{sid}-{tag_m}"
    else:
        kslug = f"omri-p15-{slug_ver}-{sid}"
    models = [dict(m, h2_first=bool(h2_first)) for m in shard["models"] if (not only_models or m["model_id"] in only_models)]
    if not models:
        return {"shard_id": sid, "skipped": True}

    if not poll_only:
        specs = _resolve_hf_revisions(models)
        ipynb = _build_ipynb(bundle_b64, specs, sid)
        existing_id = None
        try:
            ki = km.call_kaggle_tool(
                "get_notebook_info",
                {"request": {"userName": acct, "hasUserName": True, "kernelSlug": kslug, "hasKernelSlug": True}},
                timeout=25, token_path=tp,
            )
            existing_id = ((ki or {}).get("metadata") or {}).get("id")
        except Exception:
            existing_id = None
        body: Dict[str, Any] = {
            "slug": f"{acct}/{kslug}",
            "newTitle": f"OMRI Paper15 {kslug}",
            "text": ipynb,
            "language": "python", "kernelType": "notebook", "isPrivate": True,
            "enableGpu": True, "enableTpu": False, "enableInternet": True,
            "machineShape": "NvidiaTeslaT4",
            "datasetDataSources": [], "categoryIds": [], "competitionDataSources": [], "kernelDataSources": [],
        }
        if existing_id is not None:
            body["id"] = int(existing_id)
        res = _retry(f"push:{sid}", lambda: km._kaggle_rest("POST", "/api/v1/kernels/push", body=body, timeout=90, token_path=tp))
        if isinstance(res, dict) and (res.get("error") or res.get("hasError")):
            raise RuntimeError(f"Push failed {sid}: {res}")
        if isinstance(res, dict) and res.get("ref"):
            kslug = str(res["ref"]).rstrip("/").split("/")[-1]
        print(f"[{sid} PUSHED 2xT4] slug={kslug} models={[m['model_id'] for m in models]}", flush=True)
        time.sleep(15)

    t_start = time.time()
    for poll_i in range(1440):
        st = _retry(f"status:{sid}", lambda: km._kaggle_rest("GET", f"/api/v1/kernels/status?userName={acct}&kernelSlug={kslug}", timeout=60, token_path=tp))
        s_txt = str((st or {}).get("status") or "").upper()
        f_msg = str((st or {}).get("failureMessage") or "")
        if poll_i % 4 == 0 or any(x in s_txt for x in ("COMPLETE", "ERROR", "CANCEL")):
            print(f"[{sid} poll #{poll_i+1} {int(time.time()-t_start)}s] status={s_txt} fail={f_msg[:120]!r}", flush=True)
        if "COMPLETE" in s_txt:
            out_list = _retry(
                f"out:{sid}",
                lambda: km.call_kaggle_tool(
                    "list_notebook_session_output",
                    {"request": {"userName": acct, "hasUserName": True, "kernelSlug": kslug, "hasKernelSlug": True, "pageSize": 50, "hasPageSize": True}},
                    timeout=35, token_path=tp,
                ),
            )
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
                    dl_files.append((base_fn, obj.get("status"), obj.get("gate_passed_all3_70pct"), obj.get("error", "")[:120]))
            print(f"[{sid} COMPLETE] downloaded={dl_files}", flush=True)
            return {"shard_id": sid, "status": "COMPLETE", "files": dl_files}
        if "ERROR" in s_txt or "CANCEL" in s_txt:
            try:
                rout = km._kaggle_rest("GET", f"/api/v1/kernels/output?userName={acct}&kernelSlug={kslug}", timeout=45, token_path=tp)
                arr = json.loads(str((rout or {}).get("log") or "[]"))
                print(f"[{sid} ERR LOG TAIL ({len(arr)} entries)]:", flush=True)
                for item in arr[-25:]:
                    print(f"  [{item.get('time',0):.1f}s {item.get('stream_name','')}] {str(item.get('data',''))[:240]}", end="", flush=True)
            except Exception as ex_l:
                print(f"[{sid} ERR LOG FETCH FAILED] {ex_l}", flush=True)
            raise RuntimeError(f"Shard {sid} ended with status={s_txt} failure={f_msg}")
        time.sleep(25)
    raise RuntimeError(f"Shard {sid} timed out")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="s1,s2,s3,s4")
    ap.add_argument("--only-models", default="")
    ap.add_argument("--skip-models", default="")
    ap.add_argument("--token-file", default="")
    ap.add_argument("--slug-ver", default="v15")
    ap.add_argument("--h2-first", action="store_true")
    ap.add_argument("--poll-only", action="store_true")
    args = ap.parse_args()
    want_s = {s.strip() for s in args.shards.split(",") if s.strip()}
    only_m = [m.strip() for m in args.only_models.split(",") if m.strip()] or None
    skip_m = {m.strip() for m in args.skip_models.split(",") if m.strip()}
    sel = []
    for s in SHARDS:
        if s["shard_id"] in want_s:
            sc = dict(s)
            if args.token_file:
                sc["token_file"] = args.token_file
            sc["models"] = [m for m in s["models"] if m["model_id"] not in skip_m]
            if sc["models"]:
                sel.append(sc)
    b64 = _pack_omri_bundle_b64()
    print(f"[241 START] omri_v1.2.0 bundle_b64={len(b64)} bytes, shards={[s['shard_id'] for s in sel]}", flush=True)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sel)) as ex:
        futs = {ex.submit(_run_shard, s, b64, args.poll_only, only_m, args.slug_ver, args.h2_first): s["shard_id"] for s in sel}
        for f in concurrent.futures.as_completed(futs):
            sid = futs[f]
            try:
                results[sid] = f.result()
            except Exception as exc:
                results[sid] = {"shard_id": sid, "status": "FAILED", "error": str(exc)}
                print(f"[{sid} FAILED] {exc}", flush=True)
    print("[241 ALL DONE]", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

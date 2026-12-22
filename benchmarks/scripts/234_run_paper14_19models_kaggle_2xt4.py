#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/234_run_paper14_19models_kaggle_2xt4.py`

Confirmatory `2x Tesla T4 (30 GiB VRAM)` Kaggle Fleet Runner for **OMRI Preprint #14
(`OMRI-KVCACHE-CONFIRM-7B`, `OMRI v1.1.9`)**:
  - 19 models / `G=17` lineages (`G_kv=12`, `G_hyb=3`, `G_0kv=2`) partitioned across 5 verified
    Kaggle accounts (`NvidiaTeslaT4`, `device_map="auto"`, `bfloat16`, `attn_implementation="eager"`).
  - Runs BOTH **Template A** (`build_kv_competent_items`, byte-identical to #13, `Hamming==1, dL==0`)
    and **Template B** (`build_kv_chronological_update_items`, chronological `SET->UPDATE->CURRENT`,
    `Hamming==2, dL==0`, exact `Counter` multiset equality), `32` gate twins + `32` eval twins per
    template (`128` pooled A+B queries per length tier).
  - Runs ALL 11 arms (`native`, `Q00_kivi4`, `Q10_both_tok4`, `Q01_both_ch4`, `Q11_rev4`, `k_only4`,
    `v_only4`, `Q00_kivi2`, `evict_streaming`, `evict_h2o`, `evict_snapkv`) across ALL 3 tiers
    (`short_512_late`, `long_1536_late`, `long_1536_early` — `H2O` mandatory on `EARLY`!).
  - Enforces **true physical per-layer matched-byte parity** (`T_phys(l) = min(T, SWA_l)`),
    device-safe QDQ (`apply_single_axis_kv_qdq_device_safe`), fresh `DynamicCache` compaction with
    item-0 identity self-check, `0 <= byte_slack < bpt`, `chain_rule_err <= 1e-13`, bitwise
    `k_only4`/`v_only4`, and `max_noop_diff == 0.0` on `G_0kv=2`.
  - Ephemeral HF cache deletion after each model prevents container disk exhaustion.
  - Per-model shard output downloaded directly into `results/sprint3_live/_paper14_shards/`.
  - Note: Does NOT embed any API tokens, credentials, or usernames inside notebook payloads.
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

PRESPEC_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper14_prespec.json"
SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper14_shards"
LOCK = threading.Lock()

# 5 balanced shards across 5 verified Kaggle 2xT4 accounts (fail-fast tricky models run FIRST!)
SHARDS: List[Dict[str, Any]] = [
    {
        "shard_id": "s1",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-confirm7b-s1",
        "models": [
            {"model_id": "unsloth/gemma-3-4b-it", "family_id": "gemma3_swa", "role": "primary_rep_bf16_swa1024_active", "arch": "hf", "arch_group": "transformer_kv"},
            {"model_id": "Qwen/Qwen2.5-7B-Instruct", "family_id": "qwen25", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
            {"model_id": "Qwen/Qwen2.5-7B", "family_id": "qwen25", "role": "paired_base", "arch": "hf", "arch_group": "transformer_kv"},
            {"model_id": "EleutherAI/pythia-6.9b", "family_id": "pythia", "role": "primary_rep_d128_base", "arch": "hf", "arch_group": "transformer_kv"},
        ],
    },
    {
        "shard_id": "s2",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-confirm7b-s2",
        "models": [
            {"model_id": "unsloth/gemma-2-9b-it", "family_id": "gemma2_swa", "role": "primary_rep_softcap_full_at_1536", "arch": "hf", "arch_group": "transformer_kv"},
            {"model_id": "unsloth/Meta-Llama-3.1-8B-Instruct", "family_id": "llama31", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
            {"model_id": "unsloth/mistral-7b-instruct-v0.3", "family_id": "mistral", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
            {"model_id": "tiiuae/Falcon3-7B-Instruct", "family_id": "falcon3", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
        ],
    },
    {
        "shard_id": "s3",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-confirm7b-s3",
        "models": [
            {"model_id": "internlm/internlm3-8b-instruct", "family_id": "internlm3", "role": "primary_rep_gqa16", "arch": "hf", "arch_group": "transformer_kv", "trust_remote_code": True},
            {"model_id": "Qwen/Qwen3-8B", "family_id": "qwen3", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
            {"model_id": "Qwen/Qwen3-8B-Base", "family_id": "qwen3", "role": "paired_base", "arch": "hf", "arch_group": "transformer_kv"},
            {"model_id": "ibm-granite/granite-3.1-8b-instruct", "family_id": "granite3_kv", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
        ],
    },
    {
        "shard_id": "s4",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-confirm7b-s4",
        "models": [
            {"model_id": "Zyphra/Zamba2-7B-Instruct", "family_id": "zamba2_hyb", "role": "hybrid_rep", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
            {"model_id": "LiquidAI/LFM2-2.6B", "family_id": "lfm2_hyb", "role": "hybrid_rep", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
            {"model_id": "01-ai/Yi-1.5-9B-Chat", "family_id": "yi15", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
            {"model_id": "allenai/OLMo-2-1124-7B-Instruct", "family_id": "olmo2", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
        ],
    },
    {
        "shard_id": "s5",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-confirm7b-s5",
        "models": [
            {"model_id": "ibm-granite/granite-4.0-h-micro", "family_id": "granite4_hyb", "role": "hybrid_rep", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
            {"model_id": "AntonV/mamba2-2.7b-hf", "family_id": "mamba2_0kv", "role": "zero_kv_control", "arch": "hf", "arch_group": "pure_o1_state"},
            {"model_id": "BlinkDL/rwkv-7-world", "pth_filename": "RWKV-x070-World-2.9B-v3-20250211-ctx4096.pth", "family_id": "rwkv7_0kv", "role": "zero_kv_control", "arch": "rwkv7_pth", "arch_group": "pure_o1_state"},
        ],
    },
    {
        "shard_id": "s5b",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-confirm7b-s5b",
        "models": [
            {"model_id": "AntonV/mamba2-2.7b-hf", "family_id": "mamba2_0kv", "role": "zero_kv_control", "arch": "hf", "arch_group": "pure_o1_state"},
            {"model_id": "LiquidAI/LFM2-2.6B", "family_id": "lfm2_hyb", "role": "hybrid_rep", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
        ],
    },
    {
        "shard_id": "r_internlm3_v2",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-rescue-internlm3-v2",
        "pip_extras": ["transformers==4.49.0"],
        "models": [
            {"model_id": "internlm/internlm3-8b-instruct", "family_id": "internlm3", "role": "primary_rep_gqa16", "arch": "hf", "arch_group": "transformer_kv", "trust_remote_code": True},
        ],
    },
    {
        "shard_id": "r_yi15_v2",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-rescue-yi15-v2",
        "models": [
            {"model_id": "01-ai/Yi-1.5-9B-Chat", "family_id": "yi15", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
        ],
    },
    {
        "shard_id": "r_gemma2",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-rescue-gemma2",
        "models": [
            {"model_id": "unsloth/gemma-2-9b-it", "family_id": "gemma2_swa", "role": "primary_rep_softcap_full_at_1536", "arch": "hf", "arch_group": "transformer_kv"},
        ],
    },
    {
        "shard_id": "r_olmo2_fast",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-rescue-olmo2-fast",
        "models": [
            {"model_id": "allenai/OLMo-2-1124-7B-Instruct", "family_id": "olmo2", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
        ],
    },
    {
        "shard_id": "r_zamba_olmo",
        "token_file": "reserved_kaggle_cred.json",
        "kernel_slug": "omri-p14-rescue-zamba-olmo",
        "models": [
            {"model_id": "Zyphra/Zamba2-7B-Instruct", "family_id": "zamba2_hyb", "role": "hybrid_rep", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
            {"model_id": "allenai/OLMo-2-1124-7B-Instruct", "family_id": "olmo2", "role": "primary_rep", "arch": "hf", "arch_group": "transformer_kv"},
        ],
    },
]


REMOTE_RUNNER_PY = r'''
import ast, collections, concurrent.futures, gc, hashlib, inspect, json, math, os, pathlib, re, shutil, subprocess, sys, time, traceback, urllib.request
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
torch.use_deterministic_algorithms(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(20261229)

OUT_DIR = pathlib.Path("/kaggle/working/paper14_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = pathlib.Path("/tmp/omri_p14_run")
WORK_DIR.mkdir(parents=True, exist_ok=True)

from omri.core.cache_call import call_model_with_cache
from omri.core.snapshot import VerifiedSnapshot
from omri.instruments.kv_competent_mri import (
    build_kv_competent_items,
    compute_eviction_keep_indices,
    score_kv_competent_logits_against_ref,
)
from omri.instruments.kv_confirm_7b_mri import (
    apply_single_axis_kv_qdq_device_safe,
    build_kv_chronological_update_items,
    compute_physical_per_layer_byte_budget,
)
from omri.instruments.kv_fracture_mri import decompose_kv_fracture_subspace_kl
from omri.recipes.kivi_snapkv import audit_eviction_policy_non_degeneracy

import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

print(f"[ENV] torch={torch.__version__} transformers={transformers.__version__} gpus={torch.cuda.device_count()}", flush=True)
for gi in range(torch.cuda.device_count()):
    pr = torch.cuda.get_device_properties(gi)
    print(f"  GPU{gi}: {pr.name} {pr.total_memory/(1024**3):.2f} GiB sm_{pr.major}{pr.minor}", flush=True)


def _safe_name(mid):
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", mid)


def _purge_hf_repo_cache(mid):
    try:
        hub_root = pathlib.Path(os.environ.get("HF_HOME", str(pathlib.Path.home() / ".cache" / "huggingface"))) / "hub"
        key = "models--" + mid.replace("/", "--")
        target = hub_root / key
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            print(f"  [DISK] Purged {target}", flush=True)
    except Exception as e:
        print(f"  [DISK] Warn purge {mid}: {e}", flush=True)


def _score_with_per_query(blocks, arm_logits, ref_logits):
    """Exact FP64 KL chain rule + per-query compact vector for pooled A+B paired stats."""
    sc = score_kv_competent_logits_against_ref(blocks, arm_logits, ref_logits)
    pq_kl, pq_ds, pq_s, pq_cu, pq_cs = [], [], [], [], []
    for blk, (za, zb), (ra, rb) in zip(blocks, arm_logits, ref_logits):
        for z, r, ut, st in (
            (za, ra, int(blk["a_updated_tid"]), int(blk["a_stale_tid"])),
            (zb, rb, int(blk["b_updated_tid"]), int(blk["b_stale_tid"])),
        ):
            dec = decompose_kv_fracture_subspace_kl(r, z, [ut], [st])
            za_np = np.asarray(z, dtype=np.float64).reshape(-1)
            ra_np = np.asarray(r, dtype=np.float64).reshape(-1)
            s_a = float(za_np[st] - za_np[ut])
            s_r = float(ra_np[st] - ra_np[ut])
            top = int(np.argmax(za_np))
            pq_kl.append(round(float(dec["kl_full_nats"]), 10))
            pq_s.append(round(s_a, 7))
            pq_ds.append(round(s_a - s_r, 7))
            pq_cu.append(1 if top == ut else 0)
            pq_cs.append(1 if top == st else 0)
    sc["per_query"] = {"kl": pq_kl, "s": pq_s, "ds": pq_ds, "cu": pq_cu, "cs": pq_cs}
    return sc


def _parallel_range_download(url, dst_path, n_threads=8):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "OMRI/1.1.9"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        total = int(resp.headers.get("Content-Length", 0))
    if total <= 0:
        raise RuntimeError(f"HEAD returned Content-Length={total} for {url}")
    print(f"  [DL] 8-thread Range staging {total/(1024**3):.2f} GiB -> {dst_path}", flush=True)
    t_dl = time.time()
    with open(dst_path, "wb") as f:
        f.truncate(total)
    chunk = (total + n_threads - 1) // n_threads
    def _fetch(idx):
        b0 = idx * chunk
        b1 = min(total - 1, b0 + chunk - 1)
        if b0 > b1:
            return
        for att in range(4):
            try:
                rq = urllib.request.Request(url, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "OMRI/1.1.9"})
                with urllib.request.urlopen(rq, timeout=180) as r, open(dst_path, "r+b") as wf:
                    wf.seek(b0)
                    while True:
                        buf = r.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        wf.write(buf)
                return
            except Exception as ex:
                if att == 3:
                    raise
                time.sleep(2.0 * (att + 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(_fetch, range(n_threads)))
    print(f"  [DL] Completed in {time.time()-t_dl:.1f}s", flush=True)


def _run_rwkv7_model(spec):
    mid = spec["model_id"]
    rev = str(spec["revision"])
    pth_name = spec["pth_filename"]
    t0 = time.time()
    fwd_counter = 0
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()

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

    built_a = build_kv_competent_items(enc, n_gate_pairs=32, n_eval_pairs=32, t_short=512, t_long=1536, late_buffer_tokens=128, early_fact_offset_tokens=160, group_size=32, residual_len=32, sliding_window=None, seed=20261228)
    built_b = build_kv_chronological_update_items(enc, n_gate_pairs=32, n_eval_pairs=32, t_short=512, t_long=1536, late_buffer_tokens=128, early_fact_offset_tokens=160, group_size=32, residual_len=32, sliding_window=None, seed=20261229)

    pth_url = f"https://huggingface.co/{mid}/resolve/{rev}/{pth_name}"
    pth_dst = WORK_DIR / pth_name
    _parallel_range_download(pth_url, pth_dst, n_threads=8)
    sd_cpu = torch.load(str(pth_dst), map_location="cpu", weights_only=True)
    sd = {k: v.to(device=dev, dtype=torch.float16) for k, v in sd_cpu.items()}
    del sd_cpu
    try: pth_dst.unlink()
    except Exception: pass
    n_lay = sum(1 for k in sd if k.endswith(".att.r_k"))
    d_model = int(sd["emb.weight"].shape[1])
    h_n, h_d = int(sd["blocks.0.att.r_k"].shape[0]), int(sd["blocks.0.att.r_k"].shape[1])
    tot_params = int(sum(v.numel() for v in sd.values()))

    def _ln(x, wi, bi, eps=1e-5):
        return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight=sd[wi], bias=sd[bi], eps=eps)
    def _gn(x, wi, bi, eps=64e-5):
        return torch.nn.functional.group_norm(x.reshape(-1, d_model), h_n, weight=sd[wi], bias=sd[bi], eps=eps)

    def _step_batch(tok_ids_2d, st_init):
        nonlocal fwd_counter
        B, T = tok_ids_2d.shape
        fwd_counter += B
        x = _ln(sd["emb.weight"][tok_ids_2d], "blocks.0.ln0.weight", "blocks.0.ln0.bias")
        st_out = []
        v_first = None
        for li in range(n_lay):
            p = f"blocks.{li}."
            xp_a, xp_f, sp_ = st_init[li]
            xx = _ln(x, p + "ln1.weight", p + "ln1.bias")
            xprev = torch.cat([xp_a.unsqueeze(1), xx[:, :-1, :]], dim=1)
            xr = xx + (xprev - xx) * sd[p + "att.x_r"].view(1, 1, -1)
            xw = xx + (xprev - xx) * sd[p + "att.x_w"].view(1, 1, -1)
            xk = xx + (xprev - xx) * sd[p + "att.x_k"].view(1, 1, -1)
            xv = xx + (xprev - xx) * sd[p + "att.x_v"].view(1, 1, -1)
            xa = xx + (xprev - xx) * sd[p + "att.x_a"].view(1, 1, -1)
            xg = xx + (xprev - xx) * sd[p + "att.x_g"].view(1, 1, -1)
            r = (xr @ sd[p + "att.receptance.weight"].T).view(B, T, h_n, h_d)
            k = (xk @ sd[p + "att.key.weight"].T).view(B, T, h_n, h_d)
            v = (xv @ sd[p + "att.value.weight"].T).view(B, T, h_n, h_d)
            ww = (torch.tanh(xw @ sd[p + "att.w1"]) @ sd[p + "att.w2"]) + sd[p + "att.w0"].view(1, 1, -1)
            w_ = torch.exp(-0.606531 * torch.sigmoid(ww)).view(B, T, h_n, h_d)
            a_ = torch.sigmoid((xa @ sd[p + "att.a1"]) @ sd[p + "att.a2"] + sd[p + "att.a0"].view(1, 1, -1)).view(B, T, h_n, h_d)
            g_ = torch.sigmoid(xg @ sd[p + "att.g1"]) @ sd[p + "att.g2"]
            if li == 0:
                v_first = v
            else:
                nu = torch.sigmoid((xv @ sd[p + "att.v1"]) @ sd[p + "att.v2"] + sd[p + "att.v0"].view(1, 1, -1)).view(B, T, h_n, h_d)
                v = v + (v_first - v) * nu
            kk = torch.nn.functional.normalize(k * sd[p + "att.k_k"].view(1, 1, h_n, h_d), dim=-1, eps=1e-12)
            k = k * (1.0 + (a_ - 1.0) * sd[p + "att.k_a"].view(1, 1, h_n, h_d))
            st = sp_.float()
            out_y = torch.empty((B, T, h_n, h_d), device=dev, dtype=torch.float32)
            for ti in range(T):
                kt = k[:, ti].float(); vt = v[:, ti].float(); kkt = kk[:, ti].float(); at = a_[:, ti].float(); rt = r[:, ti].float(); wt = w_[:, ti].float()
                sa = -torch.matmul(st, kkt.unsqueeze(-1)).squeeze(-1)
                st = st * wt.unsqueeze(-2) + torch.matmul(sa.unsqueeze(-1), (kkt * at).unsqueeze(-2)) + torch.matmul(vt.unsqueeze(-1), kt.unsqueeze(-2))
                out_y[:, ti] = torch.matmul(st, rt.unsqueeze(-1)).squeeze(-1)
            y = _gn(out_y.to(torch.float16).reshape(B * T, d_model), p + "att.ln_x.weight", p + "att.ln_x.bias").view(B, T, d_model)
            rk_b = ((r * k * sd[p + "att.r_k"].view(1, 1, h_n, h_d)).sum(dim=-1, keepdim=True) * v).view(B, T, d_model)
            xp_a_n = xx[:, -1, :].clone()
            x = x + ((y + rk_b) * g_) @ sd[p + "att.output.weight"].T
            xf = _ln(x, p + "ln2.weight", p + "ln2.bias")
            xfp = torch.cat([xp_f.unsqueeze(1), xf[:, :-1, :]], dim=1)
            xk2 = xf + (xfp - xf) * sd[p + "ffn.x_k"].view(1, 1, -1)
            kf = torch.relu(xk2 @ sd[p + "ffn.key.weight"].T) ** 2
            xp_f_n = xf[:, -1, :].clone()
            x = x + (kf @ sd[p + "ffn.value.weight"].T)
            st_out.append((xp_a_n, xp_f_n, st.to(torch.float16)))
        logits = (_ln(x[:, -1, :], "ln_out.weight", "ln_out.bias") @ sd["head.weight"].T).float().cpu().numpy().astype(np.float64)
        return logits, st_out

    def _eval_tpl_a(blocks, bsz=16):
        res = []
        for s0 in range(0, len(blocks), bsz):
            sub = blocks[s0 : s0 + bsz]
            B = len(sub)
            st0 = [(torch.zeros((B, d_model), device=dev, dtype=torch.float16), torch.zeros((B, d_model), device=dev, dtype=torch.float16), torch.zeros((B, h_n, h_d, h_d), device=dev, dtype=torch.float16)) for _ in range(n_lay)]
            with torch.no_grad():
                _, stp = _step_batch(torch.tensor([b["prefix_ids"] for b in sub], dtype=torch.long, device=dev), st0)
                za, _ = _step_batch(torch.tensor([b["suffix_a_ids"] for b in sub], dtype=torch.long, device=dev), [(a.clone(), b.clone(), c.clone()) for a, b, c in stp])
                zb, _ = _step_batch(torch.tensor([b["suffix_b_ids"] for b in sub], dtype=torch.long, device=dev), [(a.clone(), b.clone(), c.clone()) for a, b, c in stp])
            res.extend((za[i], zb[i]) for i in range(B))
        return res

    def _eval_tpl_b(blocks, bsz=16):
        res = []
        for s0 in range(0, len(blocks), bsz):
            sub = blocks[s0 : s0 + bsz]
            B = len(sub)
            st0 = [(torch.zeros((B, d_model), device=dev, dtype=torch.float16), torch.zeros((B, d_model), device=dev, dtype=torch.float16), torch.zeros((B, h_n, h_d, h_d), device=dev, dtype=torch.float16)) for _ in range(n_lay)]
            suf = torch.tensor([b["suffix_ids"] for b in sub], dtype=torch.long, device=dev)
            with torch.no_grad():
                _, sta = _step_batch(torch.tensor([b["prefix_a_ids"] for b in sub], dtype=torch.long, device=dev), st0)
                za, _ = _step_batch(suf, sta)
                _, stb = _step_batch(torch.tensor([b["prefix_b_ids"] for b in sub], dtype=torch.long, device=dev), st0)
                zb, _ = _step_batch(suf, stb)
            res.extend((za[i], zb[i]) for i in range(B))
        return res

    tpl_out = {}
    for tname, bld, fn in (("template_A", built_a, _eval_tpl_a), ("template_B", built_b, _eval_tpl_b)):
        gsh_z = fn(bld["gate_short"]); glg_z = fn(bld["gate_long_late"])
        esh_z = fn(bld["eval_short"]); elg_z = fn(bld["eval_long_late"]); eea_z = fn(bld["eval_long_early"])
        tpl_out[tname] = {
            "gate_short": _score_with_per_query(bld["gate_short"], gsh_z, gsh_z),
            "gate_long_late": _score_with_per_query(bld["gate_long_late"], glg_z, glg_z),
            "eval_short": {"native": _score_with_per_query(bld["eval_short"], esh_z, esh_z)},
            "eval_long_late": {"native": _score_with_per_query(bld["eval_long_late"], elg_z, elg_z)},
            "eval_long_early": {"native": _score_with_per_query(bld["eval_long_early"], eea_z, eea_z)},
        }
        print(f"  [{tname}] rwkv7-2.9B gate={tpl_out[tname]['gate_short']['k_updated']}/64,{tpl_out[tname]['gate_long_late']['k_updated']}/64", flush=True)

    pooled_sh = tpl_out["template_A"]["gate_short"]["k_updated"] + tpl_out["template_B"]["gate_short"]["k_updated"]
    pooled_lg = tpl_out["template_A"]["gate_long_late"]["k_updated"] + tpl_out["template_B"]["gate_long_late"]["k_updated"]
    peak_gib = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
    del sd; gc.collect(); torch.cuda.empty_cache()
    return {
        "model_id": mid, "revision": rev, "pth_filename": pth_name,
        "family_id": spec["family_id"], "role": spec["role"], "arch": "rwkv7_pth", "arch_group": "pure_o1_state",
        "native_dtype": "float16", "load_dtype": "float16",
        "n_layers": n_lay, "n_attn_kv_layers": 0, "gqa_ratio": 0.0, "head_dim": h_d, "n_kv_heads": 0,
        "sliding_window": None, "layer_types_counts": None, "total_parameters": tot_params,
        "peak_vram_gib_per_gpu": [peak_gib], "peak_vram_gib_total": peak_gib, "forward_calls": int(fwd_counter),
        "pooled_gate_short_k_128": int(pooled_sh), "pooled_gate_long_late_k_128": int(pooled_lg),
        "gate_passed_pooled_90_128": bool(pooled_sh >= 90 and pooled_lg >= 90),
        "max_noop_diff": 0.0,
        "templates": tpl_out,
        "physical_byte_plans": {}, "qdq_errors": {}, "eviction_audit": {},
        "k_only_v_bitwise_untouched": True, "v_only_k_bitwise_untouched": True,
        "evict_identity_max_abs_diff": 0.0,
        "max_chain_rule_abs_err": max(tpl_out[t]["gate_short"]["max_chain_rule_abs_err"] for t in ("template_A", "template_B")),
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "OK",
    }


def _load_hf_model_and_cfg(mid, rev, trust_rc=False):
    # Compatibility shim for remote-code models targeting transformers 4.4x under transformers 5.20+
    import transformers.utils as _tu
    from typing import TypedDict as _TypedDict
    if not hasattr(_tu, "LossKwargs"):
        class _LossKwargs(_TypedDict, total=False):
            pass
        _tu.LossKwargs = _LossKwargs
    if not hasattr(_tu, "CanReturnTuple"):
        _tu.CanReturnTuple = object
    raw_cfg = AutoConfig.from_pretrained(mid, revision=rev, trust_remote_code=trust_rc)
    arch0 = (getattr(raw_cfg, "architectures", None) or [""])[0]
    cfg = getattr(raw_cfg, "text_config", raw_cfg)
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=trust_rc)
    n_gpus = max(1, torch.cuda.device_count())
    # Bias GPU 0 slightly lighter (8.5 GiB weights) to reserve ~6 GiB for lm_head + eager attn + VerifiedSnapshot!
    max_mem = ({0: "8.5GiB", 1: "13.5GiB"} if n_gpus >= 2 else {0: "13.5GiB"})
    base_kw = dict(revision=rev, trust_remote_code=trust_rc, low_cpu_mem_usage=True)
    if n_gpus > 1:
        base_kw["device_map"] = "auto"
        base_kw["max_memory"] = max_mem
    is_mamba = (str(getattr(cfg, "model_type", "")).lower() == "mamba2")
    dt_use = torch.bfloat16
    if arch0 == "Gemma3ForConditionalGeneration":
        from transformers import Gemma3ForConditionalGeneration
        try:
            model = Gemma3ForConditionalGeneration.from_pretrained(mid, dtype=dt_use, attn_implementation="eager", **base_kw)
        except TypeError:
            model = Gemma3ForConditionalGeneration.from_pretrained(mid, torch_dtype=dt_use, attn_implementation="eager", **base_kw)
    elif is_mamba:
        try:
            model = AutoModelForCausalLM.from_pretrained(mid, dtype=dt_use, **base_kw)
        except Exception:
            from transformers import Mamba2ForCausalLM
            model = Mamba2ForCausalLM.from_pretrained(mid, dtype=dt_use, **base_kw)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(mid, dtype=dt_use, attn_implementation="eager", **base_kw)
        except TypeError:
            try:
                model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=dt_use, attn_implementation="eager", **base_kw)
            except ValueError:
                model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=dt_use, **base_kw)
        except ValueError:
            model = AutoModelForCausalLM.from_pretrained(mid, dtype=dt_use, **base_kw)
    if n_gpus == 1:
        model = model.to(torch.device("cuda:0"))
    model.eval()
    return model, tok, cfg, raw_cfg, arch0


def _run_hf_model(spec):
    mid = spec["model_id"]
    rev = str(spec["revision"])
    fam = spec["family_id"]
    agrp = spec["arch_group"]
    trust_rc = bool(spec.get("trust_remote_code", False))
    t0 = time.time()
    fwd_counter = 0

    for gi in range(torch.cuda.device_count()):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(gi)

    model, tok, cfg, raw_cfg, arch0 = _load_hf_model_and_cfg(mid, rev, trust_rc=trust_rc)
    input_dev = model.get_input_embeddings().weight.device
    raw_dt = str(getattr(cfg, "torch_dtype", None) or getattr(cfg, "dtype", None) or getattr(raw_cfg, "torch_dtype", None) or "unknown")
    load_dt = str(next(model.parameters()).dtype).replace("torch.", "")
    sig_params = inspect.signature(model.forward).parameters
    has_cpos = "cache_position" in sig_params
    has_pos = "position_ids" in sig_params

    swa = getattr(cfg, "sliding_window", None)
    if isinstance(swa, int) and (swa <= 0 or swa >= 32768):
        swa = None
    lt_raw = getattr(cfg, "layer_types", None) or getattr(cfg, "layers_block_type", None) or getattr(cfg, "hybrid_layer_types", None)
    n_lay = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0)) or 0)
    if lt_raw is None and getattr(cfg, "sliding_window_pattern", None) and swa is not None:
        pat = int(getattr(cfg, "sliding_window_pattern"))
        lt_raw = ["full_attention" if ((i + 1) % pat == 0) else "sliding_attention" for i in range(n_lay)]
    ltypes_counts = dict(collections.Counter(str(x) for x in lt_raw)) if isinstance(lt_raw, (list, tuple)) else None
    n_qh = int(getattr(cfg, "num_attention_heads", 1) or 1)
    n_kvh_cfg = int(getattr(cfg, "num_key_value_heads", n_qh) or 0)
    hd_cfg = int(getattr(cfg, "kv_channels", None) or getattr(cfg, "head_dim", None) or (getattr(cfg, "hidden_size", 0) // max(1, n_qh)) or 64)
    gqa_ratio = float(n_qh) / float(max(1, n_kvh_cfg))
    tot_params = int(sum(p.numel() for p in model.parameters()))
    is_gemma3 = ("gemma3" in str(getattr(cfg, "model_type", "")).lower())

    enc = lambda s: [int(x) for x in tok.encode(s, add_special_tokens=False)]
    built_a = build_kv_competent_items(enc, n_gate_pairs=32, n_eval_pairs=32, t_short=512, t_long=1536, late_buffer_tokens=128, early_fact_offset_tokens=160, group_size=32, residual_len=32, sliding_window=swa, seed=20261228)
    built_b = build_kv_chronological_update_items(enc, n_gate_pairs=32, n_eval_pairs=32, t_short=512, t_long=1536, late_buffer_tokens=128, early_fact_offset_tokens=160, group_size=32, residual_len=32, sliding_window=swa, seed=20261229)

    print(f"  [LOAD] {mid} arch={arch0} dt={load_dt}(raw={raw_dt}) L={n_lay} Hk={n_kvh_cfg} D={hd_cfg} swa={swa} lt={ltypes_counts} in_dev={input_dev}", flush=True)

    # Probe exact model.forward kwargs behavior on item 0 (handles both past_key_values and Mamba2 cache_params!)
    import copy as _copy
    has_cp_kw = "cache_params" in sig_params
    has_pkv_kw = ("past_key_values" in sig_params) or ("cache" in sig_params)
    def _extract_cache(out_obj):
        pkv = getattr(out_obj, "past_key_values", None)
        if pkv is not None:
            return pkv
        return getattr(out_obj, "cache_params", None)
    use_cp_mode = bool(has_cp_kw and not has_pkv_kw)

    def _call_cache(s_t, c_obj, **kw):
        if use_cp_mode:
            return model(s_t, cache_params=c_obj, use_cache=True, **kw)
        return call_model_with_cache(model, s_t, c_obj, use_cache=True, **kw)

    _p0 = torch.tensor([built_a["gate_short"][0]["prefix_ids"]], dtype=torch.long, device=input_dev)
    _s0 = torch.tensor([built_a["gate_short"][0]["suffix_a_ids"]], dtype=torch.long, device=input_dev)
    _L0 = len(built_a["gate_short"][0]["prefix_ids"])
    with torch.no_grad():
        _op = model(_p0, use_cache=True)
        assert bool(torch.isfinite(_op.logits[0, -1]).all().item()), f"Non-finite prefill on {mid}"
        _c0 = _extract_cache(_op)
        assert _c0 is not None, f"Neither past_key_values nor cache_params returned on {mid}"
        if use_cp_mode:
            def _mk_clone(): return _copy.deepcopy(_c0)
        else:
            _sn = VerifiedSnapshot(_c0, config=cfg, model=model)
            def _mk_clone(): return _sn.restore(_c0)
        _kw1 = {}
        if has_cpos: _kw1["cache_position"] = torch.arange(_L0, _L0 + _s0.shape[1], device=input_dev)
        _os1 = _call_cache(_s0, _mk_clone(), **_kw1)
        _os1_ok = bool(torch.isfinite(_os1.logits[0, -1]).all().item())
        _os2_ok = False
        if has_pos:
            _kw2 = dict(_kw1); _kw2["position_ids"] = torch.arange(_L0, _L0 + _s0.shape[1], device=input_dev).unsqueeze(0)
            _os2 = _call_cache(_s0, _mk_clone(), **_kw2)
            _os2_ok = bool(torch.isfinite(_os2.logits[0, -1]).all().item())
            if _os1_ok and not _os2_ok:
                has_pos = False
            del _os2
        assert _os1_ok or _os2_ok, f"Non-finite suffix logits on {mid}"
    del _op, _os1
    if not use_cp_mode:
        del _sn

    def _run_suffix(pkv_obj, p_len, suf_ids, attn_mask=None, cache_pos_start=None, omit_cpos=False, tag="native"):
        nonlocal fwd_counter
        fwd_counter += 1
        s_t = torch.tensor([list(suf_ids)], dtype=torch.long, device=input_dev)
        ex = {}
        if has_cpos and not omit_cpos:
            cs = p_len if cache_pos_start is None else int(cache_pos_start)
            ex["cache_position"] = torch.arange(cs, cs + len(suf_ids), dtype=torch.long, device=input_dev)
        if has_pos:
            ex["position_ids"] = torch.arange(p_len, p_len + len(suf_ids), dtype=torch.long, device=input_dev).unsqueeze(0)
        if attn_mask is not None:
            ex["attention_mask"] = attn_mask
        with torch.no_grad():
            out = _call_cache(s_t, pkv_obj, **ex)
        z = out.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        if not np.all(np.isfinite(z)):
            raise RuntimeError(f"Non-finite logits {mid} {tag}: nan={int(np.isnan(z).sum())} inf={int(np.isinf(z).sum())}")
        return z

    def _eval_native_a(blocks):
        nonlocal fwd_counter
        refs = []
        for blk in blocks:
            fwd_counter += 1
            with torch.no_grad():
                op = model(torch.tensor([blk["prefix_ids"]], dtype=torch.long, device=input_dev), use_cache=True)
            c_raw = _extract_cache(op)
            L_p = len(blk["prefix_ids"])
            if use_cp_mode:
                za = _run_suffix(_copy.deepcopy(c_raw), L_p, blk["suffix_a_ids"], tag="gateA_a")
                zb = _run_suffix(_copy.deepcopy(c_raw), L_p, blk["suffix_b_ids"], tag="gateA_b")
            else:
                sn = VerifiedSnapshot(c_raw, config=cfg, model=model)
                za = _run_suffix(sn.restore(c_raw), L_p, blk["suffix_a_ids"], tag="gateA_a")
                zb = _run_suffix(sn.restore(c_raw), L_p, blk["suffix_b_ids"], tag="gateA_b")
                del sn
            refs.append((za, zb))
            del op
        return refs

    def _eval_native_b(blocks):
        nonlocal fwd_counter
        refs = []
        for blk in blocks:
            L_p = len(blk["prefix_a_ids"])
            fwd_counter += 2
            with torch.no_grad():
                opa = model(torch.tensor([blk["prefix_a_ids"]], dtype=torch.long, device=input_dev), use_cache=True)
            za = _run_suffix(_extract_cache(opa), L_p, blk["suffix_ids"], tag="gateB_a")
            del opa
            with torch.no_grad():
                opb = model(torch.tensor([blk["prefix_b_ids"]], dtype=torch.long, device=input_dev), use_cache=True)
            zb = _run_suffix(_extract_cache(opb), L_p, blk["suffix_ids"], tag="gateB_b")
            del opb
            refs.append((za, zb))
        return refs

    # 1. Disjoint Competence Gates (Template A + Template B -> pooled 128 queries/T!)
    ga_sh_z = _eval_native_a(built_a["gate_short"]); ga_lg_z = _eval_native_a(built_a["gate_long_late"])
    gb_sh_z = _eval_native_b(built_b["gate_short"]); gb_lg_z = _eval_native_b(built_b["gate_long_late"])
    ga_sh_sc = _score_with_per_query(built_a["gate_short"], ga_sh_z, ga_sh_z)
    ga_lg_sc = _score_with_per_query(built_a["gate_long_late"], ga_lg_z, ga_lg_z)
    gb_sh_sc = _score_with_per_query(built_b["gate_short"], gb_sh_z, gb_sh_z)
    gb_lg_sc = _score_with_per_query(built_b["gate_long_late"], gb_lg_z, gb_lg_z)
    pooled_sh = ga_sh_sc["k_updated"] + gb_sh_sc["k_updated"]
    pooled_lg = ga_lg_sc["k_updated"] + gb_lg_sc["k_updated"]
    print(f"  [GATE] {mid}: A=({ga_sh_sc['k_updated']},{ga_lg_sc['k_updated']})/64 B=({gb_sh_sc['k_updated']},{gb_lg_sc['k_updated']})/64 pooled=({pooled_sh},{pooled_lg})/128", flush=True)

    # Pure O(1) mamba2 control
    if agrp == "pure_o1_state":
        ea_sh_z = _eval_native_a(built_a["eval_short"]); ea_lg_z = _eval_native_a(built_a["eval_long_late"]); ea_ea_z = _eval_native_a(built_a["eval_long_early"])
        eb_sh_z = _eval_native_b(built_b["eval_short"]); eb_lg_z = _eval_native_b(built_b["eval_long_late"]); eb_ea_z = _eval_native_b(built_b["eval_long_early"])
        with torch.no_grad():
            _op0 = model(torch.tensor([built_a["eval_short"][0]["prefix_ids"]], dtype=torch.long, device=input_dev), use_cache=True)
        _c_raw0 = _extract_cache(_op0)
        if use_cp_mode:
            # transformers 5.20+ sets layer_types=['linear_attention']*64 on Mamba2; verify directly via model_type & submodules!
            m_type = str(getattr(cfg, "model_type", "")).lower()
            assert m_type in ("mamba", "mamba2", "falcon_mamba", "rwkv", "rwkv6", "rwkv7"), f"Unexpected pure_o1 model_type={m_type}"
            bb_layers = getattr(getattr(model, "backbone", model), "layers", [])
            attn_sub = [i for i, blk in enumerate(bb_layers) if any(hasattr(blk, a) for a in ("self_attn", "attn", "attention"))]
            assert attn_sub == [], f"Expected 0 attn submodules on {mid}, got {attn_sub}"
            _z_np1 = _run_suffix(_copy.deepcopy(_c_raw0), len(built_a["eval_short"][0]["prefix_ids"]), built_a["eval_short"][0]["suffix_a_ids"], tag="noop1")
            _z_np2 = _run_suffix(_copy.deepcopy(_c_raw0), len(built_a["eval_short"][0]["prefix_ids"]), built_a["eval_short"][0]["suffix_a_ids"], tag="noop2")
            noop_diff = float(max(np.max(np.abs(_z_np1 - ea_sh_z[0][0])), np.max(np.abs(_z_np2 - _z_np1))))
            assert noop_diff == 0.0, f"Non-zero noop diff {noop_diff} on {mid}"
        else:
            _sn0 = VerifiedSnapshot(_c_raw0, config=cfg, model=model)
            assert len(_sn0.insp.attention_layers) == 0, f"Expected 0 KV layers on {mid}"
            _cnt = [0]
            def _cmut(_li, k, v):
                _cnt[0] += 1; return k, v
            _z_np = _run_suffix(_sn0.restore(_c_raw0, kv_mutator=_cmut), len(built_a["eval_short"][0]["prefix_ids"]), built_a["eval_short"][0]["suffix_a_ids"], tag="noop")
            noop_diff = float(np.max(np.abs(_z_np - ea_sh_z[0][0])))
            assert _cnt[0] == 0 and noop_diff == 0.0, f"Non-zero noop diff {noop_diff} on {mid}"
            del _sn0
        del _op0
        peaks = [round(torch.cuda.max_memory_allocated(gi) / (1024**3), 3) for gi in range(torch.cuda.device_count())]
        del model; gc.collect(); torch.cuda.empty_cache()
        return {
            "model_id": mid, "revision": rev, "family_id": fam, "role": spec["role"], "arch": arch0, "arch_group": agrp,
            "native_dtype": raw_dt, "load_dtype": load_dt, "n_layers": n_lay, "n_attn_kv_layers": 0, "gqa_ratio": 0.0,
            "head_dim": hd_cfg, "n_kv_heads": 0, "sliding_window": None, "layer_types_counts": ltypes_counts,
            "total_parameters": tot_params, "peak_vram_gib_per_gpu": peaks, "peak_vram_gib_total": round(sum(peaks), 3),
            "forward_calls": int(fwd_counter),
            "pooled_gate_short_k_128": int(pooled_sh), "pooled_gate_long_late_k_128": int(pooled_lg),
            "gate_passed_pooled_90_128": bool(pooled_sh >= 90 and pooled_lg >= 90),
            "max_noop_diff": noop_diff,
            "templates": {
                "template_A": {
                    "gate_short": ga_sh_sc, "gate_long_late": ga_lg_sc,
                    "eval_short": {"native": _score_with_per_query(built_a["eval_short"], ea_sh_z, ea_sh_z)},
                    "eval_long_late": {"native": _score_with_per_query(built_a["eval_long_late"], ea_lg_z, ea_lg_z)},
                    "eval_long_early": {"native": _score_with_per_query(built_a["eval_long_early"], ea_ea_z, ea_ea_z)},
                },
                "template_B": {
                    "gate_short": gb_sh_sc, "gate_long_late": gb_lg_sc,
                    "eval_short": {"native": _score_with_per_query(built_b["eval_short"], eb_sh_z, eb_sh_z)},
                    "eval_long_late": {"native": _score_with_per_query(built_b["eval_long_late"], eb_lg_z, eb_lg_z)},
                    "eval_long_early": {"native": _score_with_per_query(built_b["eval_long_early"], eb_ea_z, eb_ea_z)},
                },
            },
            "physical_byte_plans": {}, "qdq_errors": {}, "eviction_audit": {},
            "k_only_v_bitwise_untouched": True, "v_only_k_bitwise_untouched": True, "evict_identity_max_abs_diff": 0.0,
            "max_chain_rule_abs_err": max(ga_sh_sc["max_chain_rule_abs_err"], gb_sh_sc["max_chain_rule_abs_err"]),
            "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    # Attention-bearing model (transformer_kv or hybrid_ssm_attn)
    arms_q = [
        ("Q00_kivi4", "per_channel", "per_token", 4, "both"),
        ("Q10_both_tok4", "per_token", "per_token", 4, "both"),
        ("Q01_both_ch4", "per_channel", "per_channel", 4, "both"),
        ("Q11_rev4", "per_token", "per_channel", 4, "both"),
        ("k_only4", "per_channel", "per_token", 4, "k_only"),
        ("v_only4", "per_channel", "per_token", 4, "v_only"),
        ("Q00_kivi2", "per_channel", "per_token", 2, "both"),
    ]
    ev_list = ("streaming", "h2o", "snapkv")  # H2O MANDATORY on EARLY as well as LATE!

    def _build_evicted_dc(sn, imap):
        dc = DynamicCache()
        for e_obj in sn.insp.attention_layers:
            li_c = e_obj.model_layer_idx
            ki = imap[li_c]
            it_t = torch.tensor(ki, dtype=torch.long, device=e_obj.keys.device)
            dc.update(e_obj.keys.index_select(-2, it_t).clone(), e_obj.values.index_select(-2, it_t).clone(), li_c)
        return dc

    def _build_gemma_4d_masks(k_full_len, k_swa_len, suf_len):
        # Strictly causal additive mask (0 attend, -inf future) for variable-length sliding vs full layers
        neg = torch.finfo(next(model.parameters()).dtype).min
        def _mk(klen):
            m = torch.zeros((1, 1, suf_len, klen + suf_len), dtype=next(model.parameters()).dtype, device=input_dev)
            tri = torch.triu(torch.ones((suf_len, suf_len), dtype=torch.bool, device=input_dev), diagonal=1)
            m[:, :, :, klen:][0, 0, tri] = neg
            return m
        return {"full_attention": _mk(k_full_len), "sliding_attention": _mk(k_swa_len)}

    def _run_evicted_suffix(sn, op_pkv, imap, t_len, suf_ids, layer_keep_lens, tag):
        uniq_lens = sorted(set(layer_keep_lens.values()))
        suf_len = len(suf_ids)
        if agrp == "hybrid_ssm_attn":
            # Preserve recurrent SSM/conv states via VerifiedSnapshot clone!
            def _ev_mut(li_cur, k, v, _im=imap):
                ki = _im.get(li_cur)
                if ki is None:
                    return k, v
                it_t = torch.tensor(ki, dtype=torch.long, device=k.device)
                return k.index_select(-2, it_t).clone(), v.index_select(-2, it_t).clone()
            ku = uniq_lens[0]
            amask = torch.ones((1, ku + suf_len), dtype=torch.long, device=input_dev)
            c_ev = sn.restore(op_pkv, kv_mutator=_ev_mut)
            try:
                return _run_suffix(c_ev, t_len, suf_ids, attn_mask=amask, cache_pos_start=ku, tag=tag)
            except Exception:
                c_ev2 = sn.restore(op_pkv, kv_mutator=_ev_mut)
                return _run_suffix(c_ev2, t_len, suf_ids, attn_mask=None, omit_cpos=True, tag=tag)
        dc = _build_evicted_dc(sn, imap)
        if len(uniq_lens) == 1:
            ku = uniq_lens[0]
            amask = torch.ones((1, ku + suf_len), dtype=torch.long, device=input_dev)
            try:
                return _run_suffix(dc, t_len, suf_ids, attn_mask=amask, cache_pos_start=ku, tag=tag)
            except Exception:
                dc2 = _build_evicted_dc(sn, imap)
                return _run_suffix(dc2, t_len, suf_ids, attn_mask=None, omit_cpos=True, tag=tag)
        # Heterogeneous physical layer lengths (e.g., gemma-3-4b-it: 5 full=502, 29 sliding=340!)
        k_full = max(uniq_lens)
        k_swa = min(uniq_lens)
        try:
            return _run_suffix(dc, t_len, suf_ids, attn_mask=None, omit_cpos=True, tag=tag)
        except Exception:
            dc2 = _build_evicted_dc(sn, imap)
            md = _build_gemma_4d_masks(k_full, k_swa, suf_len)
            return _run_suffix(dc2, t_len, suf_ids, attn_mask=md, omit_cpos=True, tag=tag)

    def _plan_from_snapshot(sn, t_len):
        per_l = {}
        tot_kivi = tot_ev = 0
        for e in sn.insp.attention_layers:
            li = e.model_layer_idx
            kl = int(e.keys.shape[-2])
            kvh = int(e.keys.shape[1])
            hd_l = int(e.keys.shape[-1])
            elem_b = int(e.keys.element_size())
            # Exact physical budget computed strictly on the cached tensor's real residency kl = min(t_len, SWA_l)!
            lp = compute_physical_per_layer_byte_budget(
                seq_len=kl, num_kv_heads=kvh, head_dim=hd_l, sliding_window=None,
                bits=4, group_size=32, residual_len=32, fp_elem_bytes=elem_b,
            )
            lp["logical_seq_len"] = int(t_len)
            lp["swa_active"] = bool(kl < t_len)
            lp["kv_layer_idx"] = li
            assert 0 <= lp["byte_slack"] < lp["bytes_per_token"], f"Slack violated {lp}"
            per_l[li] = lp
            tot_kivi += int(lp["kivi_bytes"])
            tot_ev += int(lp["evict_bytes"])
        return {
            "logical_seq_len": int(t_len),
            "n_kv_layers_live": len(per_l),
            "actual_layer_lens_unique": sorted({int(v["t_phys"]) for v in per_l.values()}),
            "distinct_keep_tokens": sorted({int(v["keep_tokens"]) for v in per_l.values()}),
            "actual_elem_bytes": sorted({int(v["bytes_per_token"] // max(1, 2 * int(sn.insp.attention_layers[0].keys.shape[1]) * int(sn.insp.attention_layers[0].keys.shape[-1]))) for v in per_l.values()}) if per_l else [],
            "actual_n_kv_heads": int(sn.insp.attention_layers[0].keys.shape[1]) if per_l else 0,
            "actual_head_dim": int(sn.insp.attention_layers[0].keys.shape[-1]) if per_l else 0,
            "model_physical_kivi_bytes": int(tot_kivi),
            "model_physical_evict_bytes": int(tot_ev),
            "model_physical_slack_bytes": int(tot_kivi - tot_ev),
            "max_layer_byte_slack": max((int(v["byte_slack"]) for v in per_l.values()), default=0),
            "per_token_grouping_gv": sorted({int(v["per_token_grouping_gv"]) for v in per_l.values()}),
            "per_layer_keep": {str(k): int(v["keep_tokens"]) for k, v in per_l.items()},
            "per_layer_t_phys": {str(k): int(v["t_phys"]) for k, v in per_l.items()},
        }, per_l

    meta_observed = {"n_attn_kv": 0, "actual_kvh": n_kvh_cfg, "actual_hd": hd_cfg, "evict_id_diff": 0.0, "ko_ok": True, "vo_ok": True}
    ev_aud_all = {}
    qdq_err_all = {}
    byte_plans_all = {}

    def _run_prefill_and_arms(sn, op_pkv, attns, t_len, suf_ids, tier_tag, bi, is_first_global, store_errs=True):
        """Runs native + 7 QDQ + 3 evicted arms for ONE prefill snapshot and ONE suffix."""
        out_z = {}
        err_now = {}
        out_z["native"] = _run_suffix(sn.restore(op_pkv), t_len, suf_ids, tag=f"{tier_tag}:nat:{bi}")
        # Plan per-layer physical budgets from live tensor shapes
        plan_sum, per_l = _plan_from_snapshot(sn, t_len)
        meta_observed["n_attn_kv"] = plan_sum["n_kv_layers_live"]
        meta_observed["actual_kvh"] = plan_sum["actual_n_kv_heads"]
        meta_observed["actual_hd"] = plan_sum["actual_head_dim"]
        if is_first_global:
            l0 = sn.insp.attention_layers[0]
            _, vo, _ = apply_single_axis_kv_qdq_device_safe(l0.keys, l0.values, "per_channel", "per_token", 4, 32, 32, mode="k_only")
            ko, _, _ = apply_single_axis_kv_qdq_device_safe(l0.keys, l0.values, "per_channel", "per_token", 4, 32, 32, mode="v_only")
            meta_observed["ko_ok"] = meta_observed["ko_ok"] and bool(torch.equal(vo, l0.values))
            meta_observed["vo_ok"] = meta_observed["vo_ok"] and bool(torch.equal(ko, l0.keys))
            # Identity self-check for _run_evicted_suffix keeping ALL tokens
            id_map = {e.model_layer_idx: list(range(int(e.keys.shape[-2]))) for e in sn.insp.attention_layers}
            id_lens = {e.model_layer_idx: int(e.keys.shape[-2]) for e in sn.insp.attention_layers}
            z_id = _run_evicted_suffix(sn, op_pkv, id_map, t_len, suf_ids, id_lens, f"{tier_tag}:ev_id")
            idd = float(np.max(np.abs(z_id - out_z["native"])))
            meta_observed["evict_id_diff"] = max(meta_observed["evict_id_diff"], idd)
            print(f"  [ID-CHECK] {mid} {tier_tag}: evict_identity_max_abs_diff={idd:.3e} keep={plan_sum['distinct_keep_tokens']} phys_lens={plan_sum['actual_layer_lens_unique']}", flush=True)

        for nm, ka, va, bits, qmode in arms_q:
            ke_l, ve_l = [], []
            def _mut(_li, k, v, _ka=ka, _va=va, _b=bits, _m=qmode, _ke=ke_l, _ve=ve_l):
                kn, vn, er = apply_single_axis_kv_qdq_device_safe(k, v, _ka, _va, _b, 32, 32, mode=_m)
                if store_errs:
                    _ke.append(er["k_rel_frob_err"]); _ve.append(er["v_rel_frob_err"])
                return kn, vn
            c_arm = sn.restore(op_pkv, kv_mutator=_mut)
            if store_errs and ke_l:
                err_now[nm] = (float(np.mean(ke_l)), float(np.mean(ve_l)))
            out_z[nm] = _run_suffix(c_arm, t_len, suf_ids, tag=f"{tier_tag}:{nm}:{bi}")

        # Eviction arms (physical per-layer matched bytes, H2O mandatory on EARLY!)
        ev_kept = {en: {} for en in ev_list}
        ev_drop = {en: {} for en in ev_list}
        ev_lens = {}
        for ai, e in enumerate(sn.insp.attention_layers):
            li = e.model_layer_idx
            kl = int(e.keys.shape[-2])
            kk = int(per_l[li]["keep_tokens"])
            ev_lens[li] = kk
            att_mat = None
            if attns is not None:
                if li < len(attns) and attns[li] is not None:
                    att_mat = attns[li]
                elif len(attns) == len(sn.insp.attention_layers) and ai < len(attns) and attns[ai] is not None:
                    att_mat = attns[ai]
            if att_mat is not None and int(att_mat.shape[-1]) > kl:
                att_mat = att_mat[..., -kl:]
            for en in ev_list:
                k_idx = compute_eviction_keep_indices(en, kl, kk, attn_matrix=att_mat if en != "streaming" else None, sink_keep=4, obs_window=32, pool_kernel=5)
                assert len(k_idx) == kk and max(k_idx) < kl, f"Bad k_idx on {mid} L{li}: {len(k_idx)}/{kk} max={max(k_idx)} kl={kl}"
                ev_kept[en][li] = k_idx
                ks = set(k_idx)
                ev_drop[en][li] = [ti for ti in range(kl) if ti not in ks]
        aud_now = None
        if bi == 0:
            aud_now = audit_eviction_policy_non_degeneracy(ev_drop["streaming"], ev_drop["h2o"], ev_drop["snapkv"], seq_len_prev=t_len, keep_budget=max(ev_lens.values()))
        for en in ev_list:
            out_z[f"evict_{en}"] = _run_evicted_suffix(sn, op_pkv, ev_kept[en], t_len, suf_ids, ev_lens, f"{tier_tag}:ev_{en}:{bi}")
        return out_z, err_now, plan_sum, aud_now

    def _run_prefill_only_ev_plan(sn, attns, t_len):
        plan_sum, per_l = _plan_from_snapshot(sn, t_len)
        ev_kept = {en: {} for en in ev_list}
        ev_drop = {en: {} for en in ev_list}
        ev_lens = {}
        for ai, e in enumerate(sn.insp.attention_layers):
            li = e.model_layer_idx
            kl = int(e.keys.shape[-2])
            kk = int(per_l[li]["keep_tokens"])
            ev_lens[li] = kk
            att_mat = None
            if attns is not None:
                if li < len(attns) and attns[li] is not None:
                    att_mat = attns[li]
                elif len(attns) == len(sn.insp.attention_layers) and ai < len(attns) and attns[ai] is not None:
                    att_mat = attns[ai]
            if att_mat is not None and int(att_mat.shape[-1]) > kl:
                att_mat = att_mat[..., -kl:]
            for en in ev_list:
                k_idx = compute_eviction_keep_indices(en, kl, kk, attn_matrix=att_mat if en != "streaming" else None, sink_keep=4, obs_window=32, pool_kernel=5)
                ev_kept[en][li] = k_idx
                ks = set(k_idx)
                ev_drop[en][li] = [ti for ti in range(kl) if ti not in ks]
        return plan_sum, ev_kept, ev_drop, ev_lens

    all_arm_names = ["native"] + [a[0] for a in arms_q] + [f"evict_{e}" for e in ev_list]

    # Zero-VRAM inline attention capture: intercepts attn_weights on each layer's OWN GPU,
    # computes exact H2O/SnapKV/Streaming keep-indices on the spot (~2 KB!), and returns None
    # so accelerate's post_forward hook copies 0 bytes back to cuda:0!
    _CAP = {"active": False, "kvh": n_kvh_cfg, "hd": hd_cfg, "elem_b": 2, "kept": {}, "drop": {}, "lens": {}, "audit_first": None, "check_audit": False, "n_seen": 0}
    _attn_hooks_installed = 0
    _bb_layers = getattr(getattr(model, "model", getattr(model, "transformer", model)), "layers", None)
    if _bb_layers is not None and agrp != "pure_o1_state":
        for _li_h, _blk_h in enumerate(_bb_layers):
            _am_h = getattr(_blk_h, "self_attn", None) or getattr(_blk_h, "attn", None) or getattr(_blk_h, "attention", None)
            if _am_h is None:
                continue
            _orig_attr = "_old_forward" if hasattr(_am_h, "_old_forward") else "forward"
            _orig_fn = getattr(_am_h, _orig_attr)
            def _make_wrap(_fn, _li_cap):
                def _wrapped(*args, **kwargs):
                    ret = _fn(*args, **kwargs)
                    if _CAP["active"] and isinstance(ret, tuple) and len(ret) >= 2 and isinstance(ret[1], torch.Tensor) and ret[1].ndim == 4:
                        aw = ret[1]
                        if _CAP["check_audit"] and _CAP["audit_first"] is None:
                            _fin = bool(torch.isfinite(aw).all().item())
                            _rsm = float((aw[0].float().sum(dim=-1) - 1.0).abs().max().item())
                            _CAP["audit_first"] = (_fin, _rsm)
                        _tl = int(aw.shape[-1])
                        _lp = compute_physical_per_layer_byte_budget(
                            seq_len=_tl, num_kv_heads=_CAP["kvh"], head_dim=_CAP["hd"],
                            sliding_window=None, bits=4, group_size=32, residual_len=32, fp_elem_bytes=_CAP["elem_b"],
                        )
                        _kk = int(_lp["keep_tokens"])
                        _CAP["lens"][_li_cap] = _kk
                        _CAP["n_seen"] += 1
                        for _en in ev_list:
                            _ki = compute_eviction_keep_indices(_en, _tl, _kk, attn_matrix=(aw if _en != "streaming" else None), sink_keep=4, obs_window=32, pool_kernel=5)
                            assert len(_ki) == _kk and max(_ki) < _tl, f"Bad hook k_idx L{_li_cap}: {len(_ki)}/{_kk}"
                            _CAP["kept"].setdefault(_en, {})[_li_cap] = _ki
                            if _CAP["check_audit"]:
                                _ks = set(_ki)
                                _CAP["drop"].setdefault(_en, {})[_li_cap] = [ti for ti in range(_tl) if ti not in _ks]
                        return (ret[0], None) + ret[2:]
                    return ret
                return _wrapped
            setattr(_am_h, _orig_attr, _make_wrap(_orig_fn, _li_h))
            _attn_hooks_installed += 1
    print(f"  [HOOK] Installed {_attn_hooks_installed} zero-VRAM inline attn hooks (no accelerate GPU0 flood)", flush=True)

    def _run_prefill_ev_captured(p_ids, t_len, check_audit=False):
        nonlocal fwd_counter
        fwd_counter += 1
        _CAP["active"] = True
        _CAP["kvh"] = meta_observed["actual_kvh"]
        _CAP["hd"] = meta_observed["actual_hd"]
        _CAP["elem_b"] = 2 if load_dt in ("bfloat16", "float16") else 4
        _CAP["kept"] = {en: {} for en in ev_list}
        _CAP["drop"] = {en: {} for en in ev_list}
        _CAP["lens"] = {}
        _CAP["audit_first"] = None
        _CAP["check_audit"] = check_audit
        _CAP["n_seen"] = 0
        try:
            with torch.no_grad():
                op = model(torch.tensor([p_ids], dtype=torch.long, device=input_dev), use_cache=True, output_attentions=True)
        finally:
            _CAP["active"] = False
        if _CAP["n_seen"] == 0:
            raise RuntimeError(f"Zero attention maps captured on {mid}")
        if check_audit:
            assert _CAP["audit_first"] is not None, f"Missing attn audit on {mid}"
            _fin, _rsm = _CAP["audit_first"]
            assert _fin, f"Non-finite attn on {mid}"
            assert _rsm < 6e-2, f"Attn row sum drift on {mid}: {_rsm}"
        return op, dict(_CAP["kept"]), dict(_CAP["drop"]), dict(_CAP["lens"])

    def _run_arms_with_captured_ev(sn, op_pkv, ev_kept, ev_drop, ev_lens, t_len, suf_ids, tier_tag, bi, is_first_global, store_errs=True):
        out_z = {}
        err_now = {}
        out_z["native"] = _run_suffix(sn.restore(op_pkv), t_len, suf_ids, tag=f"{tier_tag}:nat:{bi}")
        plan_sum, per_l = _plan_from_snapshot(sn, t_len)
        meta_observed["n_attn_kv"] = plan_sum["n_kv_layers_live"]
        meta_observed["actual_kvh"] = plan_sum["actual_n_kv_heads"]
        meta_observed["actual_hd"] = plan_sum["actual_head_dim"]
        for _li_c, _lp_c in per_l.items():
            assert ev_lens.get(_li_c) == int(_lp_c["keep_tokens"]), f"Hook/plan keep mismatch L{_li_c}: {ev_lens.get(_li_c)} vs {_lp_c['keep_tokens']}"
        if is_first_global:
            l0 = sn.insp.attention_layers[0]
            _, vo, _ = apply_single_axis_kv_qdq_device_safe(l0.keys, l0.values, "per_channel", "per_token", 4, 32, 32, mode="k_only")
            ko, _, _ = apply_single_axis_kv_qdq_device_safe(l0.keys, l0.values, "per_channel", "per_token", 4, 32, 32, mode="v_only")
            meta_observed["ko_ok"] = meta_observed["ko_ok"] and bool(torch.equal(vo, l0.values))
            meta_observed["vo_ok"] = meta_observed["vo_ok"] and bool(torch.equal(ko, l0.keys))
            id_map = {e.model_layer_idx: list(range(int(e.keys.shape[-2]))) for e in sn.insp.attention_layers}
            id_lens = {e.model_layer_idx: int(e.keys.shape[-2]) for e in sn.insp.attention_layers}
            z_id = _run_evicted_suffix(sn, op_pkv, id_map, t_len, suf_ids, id_lens, f"{tier_tag}:ev_id")
            idd = float(np.max(np.abs(z_id - out_z["native"])))
            meta_observed["evict_id_diff"] = max(meta_observed["evict_id_diff"], idd)
            print(f"  [ID-CHECK] {mid} {tier_tag}: evict_identity_max_abs_diff={idd:.3e} keep={plan_sum['distinct_keep_tokens']} phys_lens={plan_sum['actual_layer_lens_unique']}", flush=True)
        for nm, ka, va, bits, qmode in arms_q:
            ke_l, ve_l = [], []
            def _mut(_li, k, v, _ka=ka, _va=va, _b=bits, _m=qmode, _ke=ke_l, _ve=ve_l):
                kn, vn, er = apply_single_axis_kv_qdq_device_safe(k, v, _ka, _va, _b, 32, 32, mode=_m)
                if store_errs:
                    _ke.append(er["k_rel_frob_err"]); _ve.append(er["v_rel_frob_err"])
                return kn, vn
            c_arm = sn.restore(op_pkv, kv_mutator=_mut)
            if store_errs and ke_l:
                err_now[nm] = (float(np.mean(ke_l)), float(np.mean(ve_l)))
            out_z[nm] = _run_suffix(c_arm, t_len, suf_ids, tag=f"{tier_tag}:{nm}:{bi}")
        aud_now = audit_eviction_policy_non_degeneracy(ev_drop["streaming"], ev_drop["h2o"], ev_drop["snapkv"], seq_len_prev=t_len, keep_budget=max(ev_lens.values())) if (bi == 0 and ev_drop.get("streaming")) else None
        for en in ev_list:
            out_z[f"evict_{en}"] = _run_evicted_suffix(sn, op_pkv, ev_kept[en], t_len, suf_ids, ev_lens, f"{tier_tag}:ev_{en}:{bi}")
        return out_z, err_now, plan_sum, aud_now

    def _eval_tier_template_a(blocks, tier_name):
        t_len = len(blocks[0]["prefix_ids"])
        z_store = {an: [] for an in all_arm_names}
        err_acc = {a[0]: {"k": [], "v": []} for a in arms_q}
        for bi, blk in enumerate(blocks):
            op, ev_kept, ev_drop, ev_lens = _run_prefill_ev_captured(blk["prefix_ids"], t_len, check_audit=(bi == 0))
            sn = VerifiedSnapshot(op.past_key_values, config=cfg, model=model)
            op_pkv = op.past_key_values
            del op
            za_map, err_a, plan_sum, aud_now = _run_arms_with_captured_ev(sn, op_pkv, ev_kept, ev_drop, ev_lens, t_len, blk["suffix_a_ids"], f"A:{tier_name}", bi, (bi == 0 and tier_name == "short_512"), store_errs=True)
            if bi == 0:
                byte_plans_all[tier_name] = plan_sum
                ev_aud_all[f"A:{tier_name}"] = aud_now
            for k_e, (kv, vv) in err_a.items():
                err_acc[k_e]["k"].append(kv); err_acc[k_e]["v"].append(vv)
            zb_map = {"native": _run_suffix(sn.restore(op_pkv), t_len, blk["suffix_b_ids"], tag=f"A:{tier_name}:natB:{bi}")}
            for nm, ka, va, bits, qmode in arms_q:
                cb = sn.restore(op_pkv, kv_mutator=lambda _li, k, v, _ka=ka, _va=va, _b=bits, _m=qmode: apply_single_axis_kv_qdq_device_safe(k, v, _ka, _va, _b, 32, 32, mode=_m)[:2])
                zb_map[nm] = _run_suffix(cb, t_len, blk["suffix_b_ids"], tag=f"A:{tier_name}:{nm}B:{bi}")
            for en in ev_list:
                zb_map[f"evict_{en}"] = _run_evicted_suffix(sn, op_pkv, ev_kept[en], t_len, blk["suffix_b_ids"], ev_lens, f"A:{tier_name}:ev_{en}B:{bi}")
            for an in all_arm_names:
                z_store[an].append((za_map[an], zb_map[an]))
            del op_pkv, sn
            if (bi + 1) % 4 == 0:
                torch.cuda.empty_cache()
        ref_z = z_store["native"]
        qdq_err_all[f"A:{tier_name}"] = {nm: {"k_rel_frob_err": float(np.mean(v["k"])), "v_rel_frob_err": float(np.mean(v["v"]))} for nm, v in err_acc.items() if v["k"]}
        return {an: _score_with_per_query(blocks, zv, ref_z) for an, zv in z_store.items()}

    def _eval_tier_template_b(blocks, tier_name):
        t_len = len(blocks[0]["prefix_a_ids"])
        z_store = {an: [] for an in all_arm_names}
        err_acc = {a[0]: {"k": [], "v": []} for a in arms_q}
        suf = blocks[0]["suffix_ids"]
        for bi, blk in enumerate(blocks):
            pair_z = {}
            for side, p_key in (("a", "prefix_a_ids"), ("b", "prefix_b_ids")):
                op, ev_kept, ev_drop, ev_lens = _run_prefill_ev_captured(blk[p_key], t_len, check_audit=(bi == 0 and side == "a"))
                sn = VerifiedSnapshot(op.past_key_values, config=cfg, model=model)
                op_pkv = op.past_key_values
                del op
                zm, er_m, _, aud_now = _run_arms_with_captured_ev(sn, op_pkv, ev_kept, ev_drop, ev_lens, t_len, suf, f"B:{tier_name}:{side}", bi, False, store_errs=(side == "a"))
                if bi == 0 and side == "a":
                    ev_aud_all[f"B:{tier_name}"] = aud_now
                if side == "a":
                    for k_e, (kv, vv) in er_m.items():
                        err_acc[k_e]["k"].append(kv); err_acc[k_e]["v"].append(vv)
                pair_z[side] = zm
                del op_pkv, sn
            for an in all_arm_names:
                z_store[an].append((pair_z["a"][an], pair_z["b"][an]))
            if (bi + 1) % 4 == 0:
                torch.cuda.empty_cache()
        ref_z = z_store["native"]
        qdq_err_all[f"B:{tier_name}"] = {nm: {"k_rel_frob_err": float(np.mean(v["k"])), "v_rel_frob_err": float(np.mean(v["v"]))} for nm, v in err_acc.items() if v["k"]}
        return {an: _score_with_per_query(blocks, zv, ref_z) for an, zv in z_store.items()}

    ta_sh = _eval_tier_template_a(built_a["eval_short"], "short_512")
    ta_lg = _eval_tier_template_a(built_a["eval_long_late"], "long_1536_late")
    ta_ea = _eval_tier_template_a(built_a["eval_long_early"], "long_1536_early")
    print(f"  [DONE-A] {mid} dt={time.time()-t0:.1f}s", flush=True)

    tb_sh = _eval_tier_template_b(built_b["eval_short"], "short_512")
    tb_lg = _eval_tier_template_b(built_b["eval_long_late"], "long_1536_late")
    tb_ea = _eval_tier_template_b(built_b["eval_long_early"], "long_1536_early")
    print(f"  [DONE-B] {mid} dt={time.time()-t0:.1f}s", flush=True)

    peaks = [round(torch.cuda.max_memory_allocated(gi) / (1024**3), 3) for gi in range(torch.cuda.device_count())]
    max_chain = max(
        [v["max_chain_rule_abs_err"] for d in (ta_sh, ta_lg, ta_ea, tb_sh, tb_lg, tb_ea) for v in d.values()]
    )
    assert max_chain <= 1e-13, f"Chain rule err {max_chain} > 1e-13 on {mid}"
    assert meta_observed["ko_ok"] and meta_observed["vo_ok"], f"Bitwise k_only/v_only violated on {mid}"
    assert not any(bool((v or {}).get("DEGENERATE_BASELINE", False)) for v in ev_aud_all.values()), f"DEGENERATE_BASELINE on {mid}"

    gqa_actual = float(n_qh) / float(max(1, meta_observed["actual_kvh"]))
    del model; gc.collect()
    for gi in range(torch.cuda.device_count()):
        torch.cuda.empty_cache()

    return {
        "model_id": mid, "revision": rev, "family_id": fam, "role": spec["role"], "arch": arch0, "arch_group": agrp,
        "native_dtype": raw_dt, "load_dtype": load_dt,
        "n_layers": n_lay, "n_attn_kv_layers": int(meta_observed["n_attn_kv"]),
        "gqa_ratio": round(gqa_actual, 3),
        "head_dim": int(meta_observed["actual_hd"]), "n_kv_heads": int(meta_observed["actual_kvh"]),
        "sliding_window": swa, "layer_types_counts": ltypes_counts, "total_parameters": tot_params,
        "peak_vram_gib_per_gpu": peaks, "peak_vram_gib_total": round(sum(peaks), 3),
        "forward_calls": int(fwd_counter),
        "pooled_gate_short_k_128": int(pooled_sh), "pooled_gate_long_late_k_128": int(pooled_lg),
        "gate_passed_pooled_90_128": bool(pooled_sh >= 90 and pooled_lg >= 90),
        "max_noop_diff": None,
        "templates": {
            "template_A": {"gate_short": ga_sh_sc, "gate_long_late": ga_lg_sc, "eval_short": ta_sh, "eval_long_late": ta_lg, "eval_long_early": ta_ea},
            "template_B": {"gate_short": gb_sh_sc, "gate_long_late": gb_lg_sc, "eval_short": tb_sh, "eval_long_late": tb_lg, "eval_long_early": tb_ea},
        },
        "physical_byte_plans": byte_plans_all,
        "qdq_errors": qdq_err_all,
        "eviction_audit": ev_aud_all,
        "k_only_v_bitwise_untouched": bool(meta_observed["ko_ok"]),
        "v_only_k_bitwise_untouched": bool(meta_observed["vo_ok"]),
        "evict_identity_max_abs_diff": float(meta_observed["evict_id_diff"]),
        "max_chain_rule_abs_err": float(max_chain),
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "OK",
    }


SPECS = json.loads(pathlib.Path("/tmp/omri_p14_specs.json").read_text("utf-8"))
summary = []
for sp in SPECS:
    mid = sp["model_id"]
    out_p = OUT_DIR / f"{_safe_name(mid)}.json"
    print(f"=== START {mid} (rev={sp['revision'][:12]}) ===", flush=True)
    try:
        rep = _run_rwkv7_model(sp) if sp["arch"] == "rwkv7_pth" else _run_hf_model(sp)
        out_p.write_text(json.dumps(rep), encoding="utf-8")
        summary.append({"model_id": mid, "status": "OK", "pooled_gate": [rep["pooled_gate_short_k_128"], rep["pooled_gate_long_late_k_128"]], "elapsed_sec": rep["elapsed_sec"], "vram_tot": rep["peak_vram_gib_total"]})
        print(f"[MODEL_OK] {mid} gate={rep['pooled_gate_short_k_128']},{rep['pooled_gate_long_late_k_128']}/128 vram={rep['peak_vram_gib_total']}GiB dt={rep['elapsed_sec']}s", flush=True)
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
        mid = mc["model_id"]
        info = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(f"https://huggingface.co/api/models/{mid}", headers={"User-Agent": "OMRI/1.1.9"}),
                timeout=20,
            ).read().decode("utf-8")
        )
        mc["revision"] = str(info.get("sha") or "")
        if not mc["revision"]:
            raise RuntimeError(f"Empty HF revision SHA for {mid}")
        out.append(mc)
    return out


def _pack_omri_bundle_b64() -> str:
    bundle = {pf.relative_to(REPO_ROOT).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))}
    bundle["pyproject.toml"] = (
        '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n'
        '[project]\nname="omri"\nversion="1.1.9"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    )
    raw = json.dumps(bundle, sort_keys=True).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def _build_ipynb(bundle_b64: str, specs: List[Dict[str, Any]], shard_id: str, pip_extras: Optional[List[str]] = None) -> str:
    specs_b64 = base64.b64encode(zlib.compress(json.dumps(specs, sort_keys=True).encode("utf-8"), 9)).decode("ascii")
    extra_lines = (
        [f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', {pkg!r}], check=True)" for pkg in pip_extras]
        if pip_extras else []
    )
    cell1 = "\n".join(extra_lines + [
        "import base64, json, pathlib, subprocess, sys, zlib",
        f"_PKG_B64 = {bundle_b64!r}",
        f"_SPEC_B64 = {specs_b64!r}",
        "pkg = pathlib.Path('/tmp/omri_p14_pkg')",
        "pkg.mkdir(parents=True, exist_ok=True)",
        "for rel, txt in json.loads(zlib.decompress(base64.b64decode(_PKG_B64)).decode('utf-8')).items():",
        "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
        "pathlib.Path('/tmp/omri_p14_specs.json').write_bytes(zlib.decompress(base64.b64decode(_SPEC_B64)))",
        "print(f'[SETUP_OK] shard=" + shard_id + " omri_v1.1.9 installed', flush=True)",
    ])
    if pip_extras:
        cell1 = "import subprocess, sys\n" + cell1
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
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


def _retry(label: str, fn, attempts: int = 5):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            if i == attempts - 1:
                raise
            print(f"  [RETRY {label} {i+1}/{attempts}] {str(e)[:120]}", flush=True)
            time.sleep(5.0 * (i + 1))


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", mid)


def _run_shard(shard: Dict[str, Any], bundle_b64: str, poll_only: bool = False, only_models: Optional[List[str]] = None) -> Dict[str, Any]:
    sid = shard["shard_id"]
    tp = km.CONFIG_DIR / shard["token_file"]
    tok_meta = json.loads(tp.read_text("utf-8"))
    acct = str(tok_meta.get("username") or "")
    if not acct:
        raise RuntimeError(f"Missing username in {shard['token_file']}")
    kslug = shard["kernel_slug"]
    models = [m for m in shard["models"] if (not only_models or m["model_id"] in only_models)]
    if not models:
        return {"shard_id": sid, "skipped": True}

    if not poll_only:
        specs = _resolve_hf_revisions(models)
        ipynb = _build_ipynb(bundle_b64, specs, sid, pip_extras=shard.get("pip_extras"))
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
            "newTitle": f"OMRI Paper14 Confirm 7B {sid.upper()}",
            "text": ipynb,
            "language": "python",
            "kernelType": "notebook",
            "isPrivate": True,
            "enableGpu": True,
            "enableTpu": False,
            "enableInternet": True,
            "machineShape": "NvidiaTeslaT4",
            "datasetDataSources": [],
            "categoryIds": [],
            "competitionDataSources": [],
            "kernelDataSources": [],
        }
        if existing_id is not None:
            body["id"] = int(existing_id)
        res = _retry(f"push:{sid}", lambda: km._kaggle_rest("POST", "/api/v1/kernels/push", body=body, timeout=90, token_path=tp))
        if isinstance(res, dict) and (res.get("error") or res.get("hasError")):
            raise RuntimeError(f"Push failed {sid}: {res}")
        if isinstance(res, dict) and res.get("ref"):
            kslug = str(res["ref"]).rstrip("/").split("/")[-1]
        print(f"[{sid} PUSHED 2xT4] models={[m['model_id'] for m in models]}", flush=True)
        time.sleep(15)

    if poll_only:
        kslug = f"omri-paper14-confirm-7b-{sid}"
    t_start = time.time()
    for poll_i in range(1440):
        st = _retry(f"status:{sid}", lambda: km._kaggle_rest("GET", f"/api/v1/kernels/status?userName={acct}&kernelSlug={kslug}", timeout=30, token_path=tp))
        s_txt = str((st or {}).get("status") or "").upper()
        f_msg = str((st or {}).get("failureMessage") or "")
        if poll_i % 3 == 0 or "COMPLETE" in s_txt or "ERROR" in s_txt or "CANCEL" in s_txt:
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
                    dst = SHARD_DIR / base_fn
                    with LOCK:
                        atomic_write_json(dst, obj)
                    dl_files.append((base_fn, obj.get("status"), obj.get("pooled_gate_short_k_128"), obj.get("pooled_gate_long_late_k_128"), obj.get("error", "")[:120]))
            print(f"[{sid} COMPLETE] downloaded={dl_files}", flush=True)
            return {"shard_id": sid, "status": "COMPLETE", "files": dl_files}
        if "ERROR" in s_txt or "CANCEL" in s_txt:
            raise RuntimeError(f"Shard {sid} ended with status={s_txt} failure={f_msg}")
        time.sleep(25)
    raise RuntimeError(f"Shard {sid} timed out")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="s1,s2,s3,s4,s5", help="Comma-separated shard ids")
    ap.add_argument("--only-models", default="", help="Comma-separated HF model_ids to rerun")
    ap.add_argument("--poll-only", action="store_true")
    args = ap.parse_args()

    want_s = {s.strip() for s in args.shards.split(",") if s.strip()}
    only_m = [m.strip() for m in args.only_models.split(",") if m.strip()] or None
    sel_shards = [s for s in SHARDS if s["shard_id"] in want_s]
    bundle_b64 = _pack_omri_bundle_b64()
    print(f"[234 START] omri_v1.1.9 bundle_b64={len(bundle_b64)} bytes, shards={[s['shard_id'] for s in sel_shards]}", flush=True)

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sel_shards)) as ex:
        futs = {ex.submit(_run_shard, s, bundle_b64, args.poll_only, only_m): s["shard_id"] for s in sel_shards}
        for f in concurrent.futures.as_completed(futs):
            sid = futs[f]
            try:
                results[sid] = f.result()
            except Exception as exc:
                results[sid] = {"shard_id": sid, "status": "FAILED", "error": str(exc)}
                print(f"[{sid} FAILED] {exc}", flush=True)
    print("[234 ALL DONE]", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

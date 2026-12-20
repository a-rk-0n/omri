#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/183_run_paper9_quant_mri_v2_t4.py`

Preprint #9 (`OMRI-QUANT v2`: Breaking the `G = 8` Sign-Flip Floor, `n = 1` Hybrid Ceiling,
Additive 1D Ranking, and Simulated-Only Quantization Across `19` Open-Weight Models / `G = 15`
Disjoint Families on Parallel `NVIDIA Tesla T4` GPUs):

  - Scales from `G = 8` (`0.34B-1.71B`, `1` hybrid) -> **`G = 15` pretraining-disjoint families**
    (`19` models including `Qwen2.5-3B`, `Llama-3.2-3B`, `Falcon3-3B`, `Phi-4-mini 3.8B`,
    `Pythia-2.8B`, and **`4` Hybrid checkpoints across `3` disjoint hybrid families**:
    `Granite-4.0-H-350M`, `Granite-4.0-H-1B`, `Zamba2-1.2B`, `LFM2-1.2B`)!
    Exact two-sided sign-flip floor drops `64x` (`2/256 = 0.007812` -> `2/32768 = 0.000061`).
  - **Module A (`2-Player Exact Shapley Operator Decomposition & Exact-Byte Knapsack`):**
    Per-layer `attn/mixer-only` (`F_l,attn`) & `ffn/mlp-only` (`F_l,ffn`) scans, exact
    `phi_attn + phi_ffn == F_full`, super-additivity `I_l`, and strict `<=` exact-parameter-budget
    comparison of `omri_top25_layer_fp16` vs `omri_operator_solo_fp16` vs `omri_operator_shapley_fp16`!
  - **Module B (`Real Packed CUDA bitsandbytes Kernels`):**
    Directly compares IEEE simulated `w8_per_channel` / `nf4_g64` vs **real fused `bitsandbytes`
    `LLM.int8()` & `NF4` double-quant CUDA kernels** (`2hop_12rule` + neutral prose `KL`).
  - **Module C (`gold - rival Margin Calibration Curves`):**
    Stores per-trial `(margin_fp16, margin_q, hit_fp16, hit_q, q_top1_prob)` for `ECE`, `Brier`,
    margin collapse shifts, and fragile-margin flip-hazard analysis explaining `CE` vs `argmax`.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import sys
import threading
import time
import uuid
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import colab_cloud_mcp as cm  # noqa: E402
from omri.config import atomic_write_json  # noqa: E402
from omri.core.stats import holm_bonferroni, sign_flip_pvalue  # noqa: E402
from omri.instruments.factorial_anova import paired_contrast_summary  # noqa: E402
from omri.instruments.quant_mri import analyze_quant_yates_2x2x2_cohort, evaluate_quant_lomo_lofo_cv  # noqa: E402

OUT_EMPIRICAL_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper9_quant_mri_v2_empirical.json"
SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper9_shards"

# 19 models across G=15 pretraining-disjoint families (4 Hybrid checkpoints, 5 models in 2.8B-3.8B band!)
MODELS_COHORT: List[Dict[str, Any]] = [
    {"model_id": "Qwen/Qwen2.5-1.5B", "family_id": "qwen25", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 0, "pair_id": "qwen25_1p5b", "batch_size": 8},
    {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "family_id": "qwen25", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 1, "pair_id": "qwen25_1p5b", "batch_size": 8},
    {"model_id": "Qwen/Qwen2.5-3B", "family_id": "qwen25", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 4},
    {"model_id": "Qwen/Qwen3-0.6B-Base", "family_id": "qwen3", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 0, "pair_id": "qwen3_0p6b", "batch_size": 8},
    {"model_id": "Qwen/Qwen3-0.6B", "family_id": "qwen3", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 1, "pair_id": "qwen3_0p6b", "batch_size": 8},
    {"model_id": "HuggingFaceTB/SmolLM2-1.7B", "family_id": "smollm2", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 8},
    {"model_id": "unsloth/Llama-3.2-3B", "family_id": "llama32", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 4},
    {"model_id": "unsloth/gemma-3-1b-pt", "family_id": "gemma3_swa", "arch": "hf", "dtype": "float32", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 1},
    {"model_id": "ibm-granite/granite-4.0-h-350m", "family_id": "granite4_hybrid", "arch": "hf", "has_kv": 1, "is_hybrid": 1, "is_post_trained": 0, "pair_id": None, "batch_size": 4},
    {"model_id": "ibm-granite/granite-4.0-h-1b", "family_id": "granite4_hybrid", "arch": "hf", "has_kv": 1, "is_hybrid": 1, "is_post_trained": 0, "pair_id": None, "batch_size": 4},
    {"model_id": "AntonV/mamba2-1.3b-hf", "family_id": "mamba2_ssm", "arch": "hf", "has_kv": 0, "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 8},
    {"model_id": "BlinkDL/rwkv7-world-1.5B", "hf_repo": "BlinkDL/rwkv-7-world", "pth_filename": "RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth", "family_id": "rwkv7_dplr", "arch": "rwkv7_pth", "has_kv": 0, "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 8},
    # 7 NEW pretraining-disjoint families (G: 8 -> 15!)
    {"model_id": "allenai/OLMo-2-0425-1B", "family_id": "olmo2", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 8},
    {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4_longrope", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 1, "pair_id": None, "batch_size": 2},
    {"model_id": "tiiuae/Falcon3-3B-Base", "family_id": "falcon3", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 4},
    {"model_id": "EleutherAI/pythia-2.8b", "family_id": "pythia", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 4},
    {"model_id": "stabilityai/stablelm-2-1_6b", "family_id": "stablelm2", "arch": "hf", "has_kv": 1, "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 8},
    {"model_id": "Zyphra/Zamba2-1.2B", "family_id": "zamba2_hybrid", "arch": "hf", "has_kv": 1, "is_hybrid": 1, "is_post_trained": 0, "pair_id": None, "batch_size": 4},
    {"model_id": "LiquidAI/LFM2-1.2B", "family_id": "lfm2_hybrid", "arch": "hf", "has_kv": 1, "is_hybrid": 1, "is_post_trained": 0, "pair_id": None, "batch_size": 4},
]

_PROV_LOCK = threading.Lock()
_CLAIMED_TOKENS: set[str] = set()


REMOTE_WORKER_V2_PY = r"""
import ast, concurrent.futures, gc, hashlib, json, math, os, pathlib, re, shutil, subprocess, sys, time, urllib.request
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import HfApi

w = pathlib.Path("/tmp/omri_paper9")
pkg_dir = w / "pkg"
pkg_dir.mkdir(parents=True, exist_ok=True)
bundle = json.loads((w / "bundle.json").read_text(encoding="utf-8"))
for rel, content in bundle.items():
    fp = pkg_dir / rel
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(content, encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "--prefer-binary", "--no-cache-dir", "--no-deps", str(pkg_dir)], check=True)
# Install bitsandbytes lazily for real fused CUDA NF4/INT8 kernel audit on HF models
BNB_OK = False
try:
    import bitsandbytes as bnb  # noqa: F401
    BNB_OK = True
except Exception:
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "--prefer-binary", "--no-cache-dir", "-q", "bitsandbytes>=0.45.0"], check=True)
        import bitsandbytes as bnb  # noqa: F401
        BNB_OK = True
    except Exception:
        BNB_OK = False

from omri.config import ScanConfig
from omri.core.numerics import kl_divergence_from_logits, set_deterministic_environment
from omri.core.session import ModelSession, resolve_hf_backbone_anatomy
from omri.instruments.quant_mri import (
    QUANT_SCHEME_EFF_BITS,
    build_quant_mri_benchmark_prompts,
    decompose_quant_fracture_subspace_kl,
    evaluate_quant_condition_from_logits,
    quantize_dequantize_torch,
    select_quant_fragile_pillar_layers,
)
from omri.instruments.quant_v2 import (
    compute_margin_calibration_diagnostics,
    compute_two_player_shapley_operator_decomposition,
    select_operator_exact_byte_budget_fp16,
)
from omri.instruments.rag_kag_mri import _candidate_ce_and_margin

SEED = 20261221
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
set_deterministic_environment(SEED)
spec = json.loads((w / "spec.json").read_text(encoding="utf-8"))
mid = spec["model_id"]
t0_m = time.time()

def _stage_file_8thread(url: str, dst: pathlib.Path, n_threads: int = 8) -> int:
    req_h = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "OMRI-Paper9/1.1"})
    with urllib.request.urlopen(req_h, timeout=60) as r:
        total = int(r.headers.get("Content-Length") or 0)
        final_url = r.geturl()
    if total <= 0:
        urllib.request.urlretrieve(url, str(dst))
        return int(dst.stat().st_size)
    with open(dst, "wb") as f:
        f.truncate(total)
    chunk = (total + n_threads - 1) // n_threads
    def _dl(i: int) -> None:
        b0 = i * chunk
        b1 = min(total - 1, b0 + chunk - 1)
        if b0 > b1:
            return
        for att in range(5):
            try:
                rq = urllib.request.Request(final_url, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "OMRI-Paper9/1.1"})
                with urllib.request.urlopen(rq, timeout=180) as rs:
                    data = rs.read()
                if len(data) != (b1 - b0 + 1):
                    raise RuntimeError("short read")
                with open(dst, "r+b") as fw:
                    fw.seek(b0); fw.write(data)
                return
            except Exception:
                if att == 4:
                    raise
                time.sleep(2.0 * (att + 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(_dl, range(n_threads)))
    return total

def _sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fr:
        while True:
            b = fr.read(4 * 1024 * 1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

def _classify_op(pname: str) -> str:
    pl = pname.lower()
    if any(k in pl for k in ("mlp", "ffn", "feed_forward", "shared_mlp", "block_sparse_moe", "experts", "gate_proj", "up_proj", "down_proj", "dense_h_to_4h", "dense_4h_to_h", "w1", "w2", "w3")):
        return "ffn"
    return "attn"

def _cand_top1_probs(vec, tids_y):
    z = np.asarray(vec, dtype=np.float64)[np.asarray(tids_y, dtype=np.int64)]
    z = z - np.max(z)
    ex = np.exp(z)
    return float(np.max(ex) / np.sum(ex))

def _extract_trial_margin_stats(ref_ev_v, pol_ev_v, eval_trials, tids_y):
    rm, qm, rh, qh, qp = [], [], [], [], []
    for zr, zq, tr in zip(ref_ev_v, pol_ev_v, eval_trials):
        hr, _cr, mr = _candidate_ce_and_margin(zr, tids_y, int(tr["gold_idx"]))
        hq, _cq, mq = _candidate_ce_and_margin(zq, tids_y, int(tr["gold_idx"]))
        rm.append(float(mr)); qm.append(float(mq)); rh.append(int(hr)); qh.append(int(hq))
        qp.append(_cand_top1_probs(zq, tids_y))
    return compute_margin_calibration_diagnostics(rm, qm, rh, qh, q_top1_probs=qp, n_bins=10)

if spec["arch"] == "rwkv7_pth":
    hf_api = HfApi()
    repo_id = spec["hf_repo"]
    pth_name = spec["pth_filename"]
    commit_sha = str(hf_api.model_info(repo_id).sha)
    pth_url = f"https://huggingface.co/{repo_id}/resolve/{commit_sha}/{pth_name}"
    pth_p = w / pth_name
    _stage_file_8thread(pth_url, pth_p, n_threads=8)
    pth_sha256 = _sha256_file(pth_p)
    vocab_p = w / "rwkv_vocab_v20230424.txt"
    urllib.request.urlretrieve("https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt", str(vocab_p))

    class RWKV7Tok:
        def __init__(self, vf):
            self.b2id = {}; self.good = [set() for _ in range(256)]
            for ln in vf.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln: continue
                i_s, rest = ln.split(" ", 1)
                rr, _ls = rest.rsplit(" ", 1)
                tv = ast.literal_eval(rr)
                bv = tv.encode("utf-8") if isinstance(tv, str) else tv
                self.b2id[bv] = int(i_s); self.good[bv[0]].add(len(bv))
            self.gl = [sorted(g, reverse=True) for g in self.good]
        def encode(self, text):
            src = text.encode("utf-8"); out = []; i = 0; n = len(src)
            while i < n:
                ml = 0; mi = 0
                for L in self.gl[src[i]]:
                    if i + L <= n and src[i:i+L] in self.b2id:
                        ml = L; mi = self.b2id[src[i:i+L]]; break
                if ml == 0: i += 1; continue
                out.append(mi); i += ml
            return out

    @torch.jit.script
    def _wkv7_scan(st_h, kk, d_dec, vh, ks, bb, rh):
        T = kk.shape[1]
        ys = torch.jit.annotate(list[torch.Tensor], [])
        for ti in range(T):
            sa = -torch.matmul(st_h, kk[:, ti].unsqueeze(-1)).squeeze(-1)
            st_h = st_h * d_dec[:, ti].unsqueeze(-2) + torch.matmul(vh[:, ti].unsqueeze(-1), ks[:, ti].unsqueeze(-2)) + torch.matmul(sa.unsqueeze(-1), bb[:, ti].unsqueeze(-2))
            ys.append(torch.matmul(st_h, rh[:, ti].unsqueeze(-1)).squeeze(-1))
        return torch.stack(ys, dim=1), st_h

    raw_sd = torch.load(str(pth_p), map_location="cpu", weights_only=True)
    pth_p.unlink(missing_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_params = sum(int(v.numel()) for v in raw_sd.values())
    n_layers = max(int(k.split(".")[1]) for k in raw_sd if k.startswith("blocks.")) + 1
    d_model = int(raw_sd["emb.weight"].shape[1])
    head_sz = 64
    n_heads = d_model // head_sz
    f32_keys = {
        "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias",
        "att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g",
        "att.w0", "att.a0", "att.v0", "att.k_k", "att.k_a", "att.r_k",
        "att.ln_x.weight", "att.ln_x.bias", "ffn.x_k",
    }
    blocks_gpu = []
    for li in range(n_layers):
        pf = f"blocks.{li}."
        bd = {}
        for k, v in raw_sd.items():
            if not k.startswith(pf):
                continue
            sub_k = k[len(pf):]
            if sub_k in f32_keys:
                bd[k] = v.to(device=dev, dtype=torch.float32)
            elif v.is_floating_point():
                bd[k] = v.to(device=dev, dtype=torch.float16)
            else:
                bd[k] = v.to(device=dev)
        blocks_gpu.append(bd)
    emb_w = raw_sd["emb.weight"].float()
    ln0_w = raw_sd["blocks.0.ln0.weight"].to(device=dev, dtype=torch.float32)
    ln0_b = raw_sd["blocks.0.ln0.bias"].to(device=dev, dtype=torch.float32)
    lno_w = raw_sd["ln_out.weight"].to(device=dev, dtype=torch.float32)
    lno_b = raw_sd["ln_out.bias"].to(device=dev, dtype=torch.float32)
    head_w = raw_sd["head.weight"].to(device=dev, dtype=torch.float16)
    del raw_sd; gc.collect()

    def _rwkv_fwd_exact(t_lists):
        out_v = [None] * len(t_lists)
        bsz = int(spec["batch_size"])
        dt = torch.float16
        with torch.no_grad():
            for b0 in range(0, len(t_lists), bsz):
                sub = t_lists[b0:b0+bsz]
                lmin = min(len(z) for z in sub)
                B = len(sub)
                def _run_seq(ids_cpu, init_st):
                    BB, TT = ids_cpu.shape
                    x = F.layer_norm(emb_w[ids_cpu].to(device=dev, dtype=torch.float32), (d_model,), ln0_w, ln0_b, eps=1e-5)
                    vf = None; nst = []
                    for li in range(n_layers):
                        sd = blocks_gpu[li]; pf = f"blocks.{li}."
                        px_a, px_f, sh = init_st[li]
                        xx = F.layer_norm(x, (d_model,), sd[pf+"ln1.weight"], sd[pf+"ln1.bias"], eps=1e-5)
                        xpr = torch.cat([px_a.unsqueeze(1), xx[:, :-1, :]], dim=1) if TT > 1 else px_a.unsqueeze(1)
                        xd = xpr - xx
                        xr = (xx + xd * sd[pf+"att.x_r"].view(1,1,-1)).to(dt)
                        xw = (xx + xd * sd[pf+"att.x_w"].view(1,1,-1)).to(dt)
                        xk = (xx + xd * sd[pf+"att.x_k"].view(1,1,-1)).to(dt)
                        xv = (xx + xd * sd[pf+"att.x_v"].view(1,1,-1)).to(dt)
                        xa = (xx + xd * sd[pf+"att.x_a"].view(1,1,-1)).to(dt)
                        xg = (xx + xd * sd[pf+"att.x_g"].view(1,1,-1)).to(dt)
                        r = torch.matmul(xr, sd[pf+"att.receptance.weight"].T).float()
                        k = torch.matmul(xk, sd[pf+"att.key.weight"].T).float()
                        vr = torch.matmul(xv, sd[pf+"att.value.weight"].T).float()
                        if li == 0 or vf is None:
                            vf = vr; v = vr
                        else:
                            vg = torch.sigmoid(sd[pf+"att.v0"].view(1,1,-1) + torch.matmul(torch.matmul(xv, sd[pf+"att.v1"]), sd[pf+"att.v2"]).float())
                            v = vr + (vf - vr) * vg
                        wp = sd[pf+"att.w0"].view(1,1,-1) + torch.matmul(torch.tanh(torch.matmul(xw, sd[pf+"att.w1"])), sd[pf+"att.w2"]).float()
                        w_log = -F.softplus(-wp) - 0.5
                        a_vec = torch.sigmoid(sd[pf+"att.a0"].view(1,1,-1) + torch.matmul(torch.matmul(xa, sd[pf+"att.a1"]), sd[pf+"att.a2"]).float())
                        g = torch.matmul(torch.sigmoid(torch.matmul(xg, sd[pf+"att.g1"])), sd[pf+"att.g2"]).float()
                        kk = F.normalize((k * sd[pf+"att.k_k"].view(1,1,-1)).view(BB, TT, n_heads, head_sz), p=2.0, dim=-1, eps=1e-6)
                        ks = (k * (1.0 + (a_vec - 1.0) * sd[pf+"att.k_a"].view(1,1,-1))).view(BB, TT, n_heads, head_sz)
                        dd = torch.exp(-torch.exp(w_log.view(BB, TT, n_heads, head_sz)))
                        bb = kk * a_vec.view(BB, TT, n_heads, head_sz)
                        rh = r.view(BB, TT, n_heads, head_sz)
                        vh = v.view(BB, TT, n_heads, head_sz)
                        yv, sn = _wkv7_scan(sh, kk, dd, vh, ks, bb, rh)
                        yw = F.group_norm(yv.reshape(BB * TT, d_model), n_heads, sd[pf+"att.ln_x.weight"], sd[pf+"att.ln_x.bias"], eps=64e-5).view(BB, TT, n_heads, head_sz)
                        bon = (rh * ks * sd[pf+"att.r_k"].view(1,1,n_heads,head_sz)).sum(dim=-1, keepdim=True) * vh
                        att_y = ((yw + bon) * g.view(BB, TT, n_heads, head_sz)).reshape(BB, TT, d_model)
                        x = x + torch.matmul(att_y.clamp(-65000.0, 65000.0).to(dt), sd[pf+"att.output.weight"].T).float()
                        xx2 = F.layer_norm(x, (d_model,), sd[pf+"ln2.weight"], sd[pf+"ln2.bias"], eps=1e-5)
                        xp2 = torch.cat([px_f.unsqueeze(1), xx2[:, :-1, :]], dim=1) if TT > 1 else px_f.unsqueeze(1)
                        kf = (xx2 + (xp2 - xx2) * sd[pf+"ffn.x_k"].view(1,1,-1)).to(dt)
                        act2 = F.relu(torch.matmul(kf, sd[pf+"ffn.key.weight"].T).float()).square()
                        x = x + torch.matmul(act2.clamp(max=65000.0).to(dt), sd[pf+"ffn.value.weight"].T).float()
                        nst.append((xx[:, -1].detach(), xx2[:, -1].detach(), sn.detach()))
                    return x[:, -1], nst
                st_p = [(torch.zeros((B, d_model), device=dev, dtype=torch.float32), torch.zeros((B, d_model), device=dev, dtype=torch.float32), torch.zeros((B, n_heads, head_sz, head_sz), device=dev, dtype=torch.float32)) for _ in range(n_layers)]
                pref_cpu = torch.tensor([z[:lmin] for z in sub], dtype=torch.long)
                hx = None
                for t0 in range(0, lmin, 256):
                    hx, st_p = _run_seq(pref_cpu[:, t0:min(lmin, t0+256)], st_p)
                for ki, z in enumerate(sub):
                    tail = z[lmin:]
                    if not tail:
                        h_fin = hx[ki:ki+1]
                    else:
                        stk = [(a[ki:ki+1], b[ki:ki+1], c[ki:ki+1]) for a, b, c in st_p]
                        h_fin, _ = _run_seq(torch.tensor([tail], dtype=torch.long), stk)
                    xn = F.layer_norm(h_fin, (d_model,), lno_w, lno_b, eps=1e-5).to(dt)
                    z_lg = torch.matmul(xn, head_w.T)[0].float().cpu().numpy()
                    assert np.all(np.isfinite(z_lg)), "Non-finite RWKV-7 logits!"
                    out_v[b0 + ki] = z_lg
        return out_v

    rwkv_tok = RWKV7Tok(vocab_p)
    encode_fn = lambda s: rwkv_tok.encode(s)
    fwd_counter = 0
    def forward_prompts(ps):
        global fwd_counter
        fwd_counter += len(ps)
        return _rwkv_fwd_exact([rwkv_tok.encode(p) for p in ps])

    layer_params = []
    for li, bd in enumerate(blocks_gpu):
        ents = []
        for pn, pt in bd.items():
            if pt.is_floating_point() and pt.ndim >= 2:
                opk = "ffn" if ".ffn." in pn else "attn"
                ents.append((pn, pt, pt.detach().cpu().clone(), opk))
        layer_params.append(ents)
    arch_class = "RWKV7_x070_DPLR"
    model = None
else:
    hf_api = HfApi()
    commit_sha = str(hf_api.model_info(mid).sha)
    dt_str = spec.get("dtype", "float16")
    cfg_s = ScanConfig(model_id=mid, revision=commit_sha, dtype_str=dt_str, trust_remote_code=False, seed=SEED)
    sess = ModelSession(cfg_s)
    sess.__enter__()
    model = sess.model
    tok = sess.tokenizer
    anat = resolve_hf_backbone_anatomy(model)
    n_params = sum(int(p.numel()) for p in model.parameters())
    arch_class = model.__class__.__name__
    bsz = int(spec["batch_size"])
    fwd_counter = 0
    encode_fn = lambda s: list(tok.encode(s, add_special_tokens=False))
    def forward_prompts(ps):
        global fwd_counter
        fwd_counter += len(ps)
        return sess.forward_prompts_last_logits_lmin(ps, batch_size=bsz, verify_invariance_once=True)
    layer_params = []
    for lmod in anat["layers"]:
        ents = []
        for pn, pt in lmod.named_parameters():
            if pt.is_floating_point() and pt.ndim >= 2:
                ents.append((pn, pt, pt.detach().cpu().clone(), _classify_op(pn)))
        layer_params.append(ents)
    pth_sha256 = None

n_layers = len(layer_params)
per_layer_numel = [sum(int(p.numel()) for _, p, _, _ in es) for es in layer_params]
per_layer_numel_attn = [sum(int(p.numel()) for _, p, _, k in es if k == "attn") for es in layer_params]
per_layer_numel_ffn = [sum(int(p.numel()) for _, p, _, k in es if k == "ffn") for es in layer_params]
per_layer_rms = [math.sqrt(sum(float((b.float()*b.float()).sum().item()) for _, _, b, _ in es) / max(1, per_layer_numel[i])) for i, es in enumerate(layer_params)]
total_dec_weights = max(1, sum(per_layer_numel))

def _restore_layers(idxs):
    md = 0.0
    with torch.no_grad():
        for li in idxs:
            for _, pt, bak, _ in layer_params[li]:
                pt.copy_(bak.to(device=pt.device, dtype=pt.dtype))
                dr = float((pt.detach().cpu() - bak).abs().max().item())
                if dr > md: md = dr
    return md

def _quant_filter(idxs, scheme, op_filter=None):
    if scheme == "fp16_reference": return 99.0
    snrs = []
    with torch.no_grad():
        for li in idxs:
            for _, pt, bak, opk in layer_params[li]:
                if op_filter is not None and opk != op_filter:
                    continue
                qt, st = quantize_dequantize_torch(bak.to(device=pt.device, dtype=pt.dtype), scheme=scheme)
                pt.copy_(qt)
                snrs.append(st["snr_db"])
    return float(np.mean(snrs)) if snrs else 0.0

def _quant_ops_except(protected_ops_set, scheme):
    snrs = []
    with torch.no_grad():
        for li in range(n_layers):
            for _, pt, bak, opk in layer_params[li]:
                if (li, opk) in protected_ops_set:
                    continue
                qt, st = quantize_dequantize_torch(bak.to(device=pt.device, dtype=pt.dtype), scheme=scheme)
                pt.copy_(qt)
                snrs.append(st["snr_db"])
    return float(np.mean(snrs)) if snrs else 0.0

def _eff_bits_from_prot_numel(prot_numel, sch):
    qw = max(0, total_dec_weights - int(prot_numel))
    return round((float(qw) * float(QUANT_SCHEME_EFF_BITS[sch]) + float(prot_numel) * 16.0) / float(total_dec_weights), 4)

bench = build_quant_mri_benchmark_prompts(encode_fn, m_candidates=16, high_rules=12, low_rules=4, target_context_tokens=580, n_cal=8, n_eval=24, seed=SEED)
tids_b, tids_y = bench["bridge_tids_B"], bench["target_tids_Y"]
prose_ps = list(bench["neutral_prose_probes"])
np_n = len(prose_ps)
conds = bench["conditions"]
cond_order = ["2hop_12rule", "2hop_4rule", "1hop_12rule", "1hop_4rule"]

def _eval_4conds():
    fp = list(prose_ps); slices = {}
    for cid in cond_order:
        cb = conds[cid]; i0 = len(fp)
        fp.extend(p["p_clean"] for p in cb["calib_probes"])
        fp.extend(p["p_patch_path"] for p in cb["calib_probes"])
        fp.extend(p["p_patch_null"] for p in cb["calib_probes"])
        fp.extend(t["prompt"] for t in cb["eval_trials"])
        slices[cid] = (i0, len(cb["calib_probes"]), len(cb["eval_trials"]))
    av = forward_prompts(fp); outs = {}
    for cid in cond_order:
        i0, nc, ne = slices[cid]
        outs[cid] = (av[i0:i0+nc], av[i0+nc:i0+2*nc], av[i0+2*nc:i0+3*nc], av[i0+3*nc:i0+3*nc+ne])
    return av[:np_n], outs

def _eval_c2_only():
    cb = conds["2hop_12rule"]
    fp = list(prose_ps) + [p["p_clean"] for p in cb["calib_probes"]] + [p["p_patch_path"] for p in cb["calib_probes"]] + [p["p_patch_null"] for p in cb["calib_probes"]] + [t["prompt"] for t in cb["eval_trials"]]
    av = forward_prompts(fp)
    nc, ne = len(cb["calib_probes"]), len(cb["eval_trials"])
    i0 = np_n
    return av[:np_n], (av[i0:i0+nc], av[i0+nc:i0+2*nc], av[i0+2*nc:i0+3*nc], av[i0+3*nc:i0+3*nc+ne])

max_drift = 0.0; max_chain = 0.0
ref_prose, ref_vecs = _eval_4conds()
ref_metrics = {}
for cid in cond_order:
    rc, rp, rn, re_v = ref_vecs[cid]
    rm = evaluate_quant_condition_from_logits(rc, rc, rp, rn, re_v, conds[cid], tids_b, tids_y, neutral_prose_kl_nats=0.0)
    ref_metrics[cid] = rm
    max_chain = max(max_chain, float(rm["subspace_kl_chain_rule_max_abs_err"]))
print(f"[REF_CHECK] {mid} 2hop_12rule FP16_CE={ref_metrics['2hop_12rule']['ce_eval_nats']:.4f} ACC={ref_metrics['2hop_12rule']['acc_eval_summary']['accuracy_pct']:.1f}%", flush=True)

# Module A: Per-layer Full + Attn-only + FFN-only Fracture Scan -> Exact 2-Player Shapley!
c2_clean_ps = [p["p_clean"] for p in conds["2hop_12rule"]["calib_probes"]]
ref_c2_c = ref_vecs["2hop_12rule"][0]
ref_c2_ev = ref_vecs["2hop_12rule"][3]
def _scan_mode(op_filter):
    vals = []
    global max_drift, max_chain
    t_sm = time.time()
    for li in range(n_layers):
        _quant_filter([li], "w3_g64", op_filter=op_filter)
        lv = forward_prompts(c2_clean_ps)
        dr = _restore_layers([li])
        max_drift = max(max_drift, dr)
        fk = []
        for zr, zl in zip(ref_c2_c, lv):
            df = decompose_quant_fracture_subspace_kl(zr, zl, tids_b, tids_y)
            fk.append(df["kl_cond_target_Y"])
            max_chain = max(max_chain, float(df["chain_rule_abs_err"]))
        vals.append(round(float(np.mean(fk)), 7))
        if (li + 1) in (1, 4, 8, 12, 16, 24, 32, 40, n_layers):
            print(f"[scan {op_filter or 'full'}] {li+1}/{n_layers} ({time.time()-t_sm:.1f}s)", flush=True)
    return vals

f_full_l = _scan_mode(None)
f_attn_l = _scan_mode("attn")
f_ffn_l = _scan_mode("ffn")
shapley_rep = compute_two_player_shapley_operator_decomposition(f_full_l, f_attn_l, f_ffn_l, per_layer_numel_attn, per_layer_numel_ffn)
pillar_sel = select_quant_fragile_pillar_layers(f_full_l, per_layer_rms, pillar_fraction=0.25)
all_idxs = list(range(n_layers))
top_set = set(pillar_sel["omri_top_fracture_pillar_layers"])
bot_set = set(pillar_sel["control_bottom_fracture_layers"])
rms_set = set(pillar_sel["control_static_rms_top_layers"])
top25_budget_numel = sum(per_layer_numel[i] for i in top_set)

op_solo_sel = select_operator_exact_byte_budget_fp16(shapley_rep["per_layer"], top25_budget_numel, ranking_mode="solo_density")
op_shap_sel = select_operator_exact_byte_budget_fp16(shapley_rep["per_layer"], top25_budget_numel, ranking_mode="shapley_density")

print(f"[{mid}] L={n_layers} | Shapley attn={shapley_rep['attn_shapley_share_pct']}% ffn={shapley_rep['ffn_shapley_share_pct']}% inter={shapley_rep['interaction_share_of_full_pct']}%", flush=True)

# Full 4-condition Yates policies + 2hop_12rule ladder + Module A operator policies + Module C margins!
repair_2h12 = {"fp16_reference": {**ref_metrics["2hop_12rule"], "policy_id": "fp16_reference", "eff_bits": 16.0, "weight_snr_db": 99.0, "n_protected_fp16_layers": n_layers}}
margin_diag = {}
yates_cells = {}
multi_cells = []

def _pack_cell(res, pid, eb, snr_v, n_prot, cid):
    res.update({
        "policy_id": pid, "eff_bits": eb, "weight_snr_db": round(snr_v, 3), "n_protected_fp16_layers": n_prot,
        "ref_fp16_delta_k_path_kl_nats": ref_metrics[cid]["delta_k_path_quant_kl_nats"],
        "ref_fp16_acc_pct": ref_metrics[cid]["acc_eval_summary"]["accuracy_pct"],
        "model_id": mid, "family_id": spec["family_id"], "log10_params": round(math.log10(max(float(n_params), 1.0)), 5),
        "has_kv": int(spec["has_kv"]), "is_hybrid": int(spec["is_hybrid"]), "is_post_trained": int(spec["is_post_trained"]), "m_candidates": 16,
    })
    return res

for pid, q_idxs, sch in [
    ("uniform_w3_g64", all_idxs, "w3_g64"),
    ("omri_top25_fp16_w3", [i for i in all_idxs if i not in top_set], "w3_g64"),
    ("uniform_nf4_g64", all_idxs, "nf4_g64"),
]:
    _restore_layers(all_idxs)
    snr_v = _quant_filter(q_idxs, sch)
    prot_n = sum(per_layer_numel[i] for i in all_idxs if i not in set(q_idxs))
    eb = _eff_bits_from_prot_numel(prot_n, sch)
    pp_v, pv = _eval_4conds()
    np_kl = float(np.mean([kl_divergence_from_logits(zr, zq)[0] for zr, zq in zip(ref_prose, pp_v)]))
    for cid in cond_order:
        cm_r = evaluate_quant_condition_from_logits(ref_vecs[cid][0], pv[cid][0], pv[cid][1], pv[cid][2], pv[cid][3], conds[cid], tids_b, tids_y, neutral_prose_kl_nats=np_kl)
        max_chain = max(max_chain, float(cm_r["subspace_kl_chain_rule_max_abs_err"]))
        _pack_cell(cm_r, pid, eb, snr_v, n_layers - len(q_idxs), cid)
        multi_cells.append(cm_r)
        if pid in ("uniform_w3_g64", "omri_top25_fp16_w3"):
            code = ("1" if pid == "omri_top25_fp16_w3" else "0") + ("1" if conds[cid]["is_1hop"] else "0") + ("1" if conds[cid]["is_low_4rule"] else "0")
            yates_cells[code] = cm_r
        if cid == "2hop_12rule":
            repair_2h12[pid] = cm_r
            margin_diag[pid] = _extract_trial_margin_stats(ref_c2_ev, pv[cid][3], conds[cid]["eval_trials"], tids_y)

# Extra 2hop_12rule policies (W8, W4g128, Bottom-25, Static-RMS-25)
for pid, q_idxs, sch in [
    ("w8_per_channel", all_idxs, "w8_per_channel"),
    ("uniform_w4_g128", all_idxs, "w4_g128"),
    ("control_bottom25_fp16_w3", [i for i in all_idxs if i not in bot_set], "w3_g64"),
    ("control_rms_top25_fp16_w3", [i for i in all_idxs if i not in rms_set], "w3_g64"),
]:
    _restore_layers(all_idxs)
    snr_v = _quant_filter(q_idxs, sch)
    prot_n = sum(per_layer_numel[i] for i in all_idxs if i not in set(q_idxs))
    eb = _eff_bits_from_prot_numel(prot_n, sch)
    pp_v, pv = _eval_c2_only()
    np_kl = float(np.mean([kl_divergence_from_logits(zr, zq)[0] for zr, zq in zip(ref_prose, pp_v)]))
    cm_r = evaluate_quant_condition_from_logits(ref_c2_c, pv[0], pv[1], pv[2], pv[3], conds["2hop_12rule"], tids_b, tids_y, neutral_prose_kl_nats=np_kl)
    max_chain = max(max_chain, float(cm_r["subspace_kl_chain_rule_max_abs_err"]))
    _pack_cell(cm_r, pid, eb, snr_v, n_layers - len(q_idxs), "2hop_12rule")
    repair_2h12[pid] = cm_r
    multi_cells.append(cm_r)
    margin_diag[pid] = _extract_trial_margin_stats(ref_c2_ev, pv[3], conds["2hop_12rule"]["eval_trials"], tids_y)

# Module A Operator-level exact-byte-budget policies (`<= top25_budget_numel`, 0 extra bitrate!)
for pid, op_sel in [("omri_op_solo_knapsack_w3", op_solo_sel), ("omri_op_shapley_knapsack_w3", op_shap_sel)]:
    _restore_layers(all_idxs)
    pset = {(x["layer_idx"], x["op_kind"]) for x in op_sel["selected_ops"]}
    snr_v = _quant_ops_except(pset, "w3_g64")
    eb = _eff_bits_from_prot_numel(op_sel["selected_fp16_numel"], "w3_g64")
    pp_v, pv = _eval_c2_only()
    np_kl = float(np.mean([kl_divergence_from_logits(zr, zq)[0] for zr, zq in zip(ref_prose, pp_v)]))
    cm_r = evaluate_quant_condition_from_logits(ref_c2_c, pv[0], pv[1], pv[2], pv[3], conds["2hop_12rule"], tids_b, tids_y, neutral_prose_kl_nats=np_kl)
    max_chain = max(max_chain, float(cm_r["subspace_kl_chain_rule_max_abs_err"]))
    _pack_cell(cm_r, pid, eb, snr_v, -1, "2hop_12rule")
    cm_r["protected_fp16_numel"] = int(op_sel["selected_fp16_numel"])
    cm_r["top25_layer_budget_numel"] = int(top25_budget_numel)
    repair_2h12[pid] = cm_r
    multi_cells.append(cm_r)
    margin_diag[pid] = _extract_trial_margin_stats(ref_c2_ev, pv[3], conds["2hop_12rule"]["eval_trials"], tids_y)

max_drift = max(max_drift, _restore_layers(all_idxs))

# Module B: Real Fused CUDA `bitsandbytes` `NF4` (double-quant) & `LLM.int8()` check on HF models!
real_bnb_audit = {"supported": False}
if spec["arch"] == "hf" and BNB_OK:
    # Free FP16 model completely BEFORE loading packed bnb models (safe for 3.8B on 15 GiB T4!)
    del layer_params, model
    sess.__exit__(None, None, None)
    del sess; gc.collect(); torch.cuda.empty_cache()

    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    real_bnb_audit = {"supported": True, "schemes": {}}
    for bname, qcfg in [
        ("bnb_int8_llm", BitsAndBytesConfig(load_in_8bit=True)),
        ("bnb_nf4_dq", BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)),
    ]:
        try:
            mb = AutoModelForCausalLM.from_pretrained(mid, revision=commit_sha, quantization_config=qcfg, device_map="auto", trust_remote_code=False)
            mb.eval()
            def _fwd_bnb(ps):
                out_l = []
                with torch.no_grad():
                    for pr in ps:
                        ids = torch.tensor([encode_fn(pr)], dtype=torch.long, device=next(mb.parameters()).device)
                        out_l.append(mb(ids, use_cache=False).logits[0, -1].float().cpu().numpy())
                return out_l
            cb = conds["2hop_12rule"]
            fp = list(prose_ps) + [p["p_clean"] for p in cb["calib_probes"]] + [p["p_patch_path"] for p in cb["calib_probes"]] + [p["p_patch_null"] for p in cb["calib_probes"]] + [t["prompt"] for t in cb["eval_trials"]]
            av = _fwd_bnb(fp)
            nc, ne = len(cb["calib_probes"]), len(cb["eval_trials"])
            i0 = np_n
            np_kl_b = float(np.mean([kl_divergence_from_logits(zr, zq)[0] for zr, zq in zip(ref_prose, av[:np_n])]))
            cm_b = evaluate_quant_condition_from_logits(ref_c2_c, av[i0:i0+nc], av[i0+nc:i0+2*nc], av[i0+2*nc:i0+3*nc], av[i0+3*nc:i0+3*nc+ne], cb, tids_b, tids_y, neutral_prose_kl_nats=np_kl_b)
            real_bnb_audit["schemes"][bname] = {
                "ok": True,
                "acc_eval_pct": cm_b["acc_eval_summary"]["accuracy_pct"],
                "ce_eval_nats": cm_b["ce_eval_nats"],
                "quant_fracture_target_kl_nats": cm_b["quant_fracture_target_kl_nats"],
                "neutral_prose_quant_kl_nats": cm_b["neutral_prose_quant_kl_nats"],
                "sqfr_vs_neutral_prose": cm_b["silent_fracture_ratio_target_over_neutral_prose"],
                "margin_diag": _extract_trial_margin_stats(ref_c2_ev, av[i0+3*nc:i0+3*nc+ne], cb["eval_trials"], tids_y),
            }
            del mb; gc.collect(); torch.cuda.empty_cache()
        except Exception as e_b:
            real_bnb_audit["schemes"][bname] = {"ok": False, "error": str(e_b)[:260]}
elif spec["arch"] == "hf":
    sess.__exit__(None, None, None)

rec = {
    "model_id": mid,
    "family_id": spec["family_id"],
    "arch": spec["arch"],
    "architecture_class": arch_class,
    "revision": commit_sha,
    "pth_sha256": pth_sha256,
    "total_parameters": int(n_params),
    "n_layers": int(n_layers),
    "has_kv": int(spec["has_kv"]),
    "is_hybrid": int(spec["is_hybrid"]),
    "is_post_trained": int(spec["is_post_trained"]),
    "pair_id": spec.get("pair_id"),
    "elapsed_sec": round(time.time() - t0_m, 2),
    "forward_evaluations_count": int(fwd_counter),
    "max_weight_restore_abs_drift": float(max_drift),
    "subspace_kl_chain_rule_max_abs_err": float(f"{max_chain:.3e}"),
    "top25_layer_budget_numel": int(top25_budget_numel),
    "pillar_selection": pillar_sel,
    "shapley_operator_decomposition": shapley_rep,
    "operator_knapsack_solo": op_solo_sel,
    "operator_knapsack_shapley": op_shap_sel,
    "yates_cells": yates_cells,
    "repair_policies_2hop_12rule": repair_2h12,
    "margin_calibration_2hop_12rule": margin_diag,
    "real_cuda_bitsandbytes_audit": real_bnb_audit,
    "multi_scheme_cells": multi_cells,
}
(w / "out.json").write_text(json.dumps(rec), encoding="utf-8")
print(f"OMRI_P9_DONE {mid} elapsed={rec['elapsed_sec']}s drift={max_drift} chain={max_chain:.2e}", flush=True)
"""


def _provision_token(prefer_idx: int) -> Tuple[pathlib.Path, str, str]:
    order = [prefer_idx] + [i for i in range(2, 24) if i != prefer_idx]
    for i in order:
        cand = os.environ.get(f"OMRI_COLAB_CRED_FILE_{i}", f"cred_slot_{i}.json")  # sanitized placeholder
        with _PROV_LOCK:
            if cand in _CLAIMED_TOKENS:
                continue
            tp = cm.CONFIG_DIR / cand
            if not tp.is_file():
                continue
            _CLAIMED_TOKENS.add(cand)
        try:
            rts = cm.call_colab_tool("list_runtimes", {}, timeout=20, token_path=tp).get("runtimes") or []
            if rts:
                continue
            specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=20, token_path=tp).get("runtimeSpecs") or []
            t4s = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU" and "T4" in str(s["key"].get("accelerator", "")).upper()]
            if not t4s:
                continue
            cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": t4s[0]}}, timeout=260, token_path=tp)
            rt_name = str(cr.get("name") or "")
            if not rt_name:
                continue
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"p9-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            return tp, rt_name, str(so.get("name") or "")
        except Exception:
            continue
    raise RuntimeError(f"No idle T4 slot available for worker idx={prefer_idx}")


def _exec_colab(tp: pathlib.Path, rt_name: str, sess_name: str, code: str, timeout: int = 1800) -> Tuple[str, str]:
    for att in range(4):
        try:
            res = cm.call_colab_tool("execute_code", {"session": sess_name, "executionId": str(uuid.uuid4()), "code": code}, timeout=timeout, token_path=tp)
            err = res.get("error") or res.get("traceback") or ""
            if err:
                raise RuntimeError(f"Remote Python error: {str(err)[-1100:]}")
            return str(res.get("stdout") or ""), sess_name
        except Exception as exc:
            if "Remote Python error:" in str(exc) or att == 3:
                raise
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"p9-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            sess_name = str(so.get("name") or sess_name)
            time.sleep(2.5)
    raise RuntimeError("exec_colab exhausted")


def _upload_bytes(tp: pathlib.Path, rt_name: str, sess_name: str, remote_path: str, data: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    pdir = str(pathlib.PurePosixPath(remote_path).parent)
    _, sess_name = _exec_colab(tp, rt_name, sess_name, f"import pathlib; pathlib.Path({pdir!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({remote_path!r}+'.b64').write_text('', encoding='ascii')")
    for s0 in range(0, len(b64), 38000):
        _, sess_name = _exec_colab(tp, rt_name, sess_name, f"open({remote_path!r}+'.b64','a',encoding='ascii').write({b64[s0:s0+38000]!r})")
    _, sess_name = _exec_colab(tp, rt_name, sess_name, f"import base64, zlib, pathlib; pathlib.Path({remote_path!r}).write_bytes(zlib.decompress(base64.b64decode(pathlib.Path({remote_path!r}+'.b64').read_text('ascii')))); pathlib.Path({remote_path!r}+'.b64').unlink()")
    return sess_name


def _run_one_model(idx: int, spec: Dict[str, Any], raw_bundle: bytes) -> Dict[str, Any]:
    safe_name = spec["model_id"].replace("/", "__")
    shard_p = SHARD_DIR / f"{safe_name}.json"
    if shard_p.is_file():
        print(f"[SKIP cached] {spec['model_id']}", flush=True)
        return json.loads(shard_p.read_text(encoding="utf-8"))

    tp, rt_name, sess_name = _provision_token(2 + idx)
    orphan = 0
    try:
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper9/bundle.json", raw_bundle)
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper9/spec.json", json.dumps(spec).encode("utf-8"))
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper9/worker.py", REMOTE_WORKER_V2_PY.encode("utf-8"))
        _exec_colab(
            tp, rt_name, sess_name,
            "import subprocess, sys; open('/tmp/omri_paper9/worker.log','w').close(); p = subprocess.Popen([sys.executable, '-u', '-B', '/tmp/omri_paper9/worker.py'], stdout=open('/tmp/omri_paper9/worker.log','a',encoding='utf-8'), stderr=subprocess.STDOUT); open('/tmp/omri_paper9/worker.pid','w').write(str(p.pid)); print('STARTED_PID', p.pid)",
            timeout=120,
        )
        t_poll0 = time.time()
        last_sz = 0
        while True:
            time.sleep(25)
            st_o, sess_name = _exec_colab(
                tp, rt_name, sess_name,
                "import os, pathlib; pid=int(pathlib.Path('/tmp/omri_paper9/worker.pid').read_text().strip()); alive=True\ntry:\n wp, ws = os.waitpid(-1, os.WNOHANG)\nexcept ChildProcessError:\n wp, ws = pid, 0\nif wp==pid:\n alive=False\n rc=os.waitstatus_to_exitcode(ws)\nelse:\n rc=None\n try:\n  os.kill(pid, 0)\n except OSError:\n  alive=False; rc=0 if pathlib.Path('/tmp/omri_paper9/out.json').is_file() else -1\nlp=pathlib.Path('/tmp/omri_paper9/worker.log'); txt=lp.read_text(encoding='utf-8', errors='replace') if lp.is_file() else ''; print(f'ALIVE={alive}|RC={rc}|SZ={len(txt)}'); print(txt[-1200:])",
                timeout=90,
            )
            head_l = st_o.splitlines()[0] if st_o.splitlines() else ""
            tail_l = "\n".join(st_o.splitlines()[1:]).strip()
            if len(st_o) != last_sz or (time.time() - t_poll0) > 0:
                last_line = [ln for ln in tail_l.splitlines() if ln.strip()][-1:] or [""]
                print(f"[{spec['model_id']} +{time.time()-t_poll0:.0f}s] {head_l} | {last_line[0][:120]}", flush=True)
                last_sz = len(st_o)
            if "ALIVE=False" in head_l:
                if "RC=0" not in head_l:
                    raise RuntimeError(f"Worker failed on {spec['model_id']} ({head_l}):\n{tail_l}")
                break
            if time.time() - t_poll0 > 2400:
                raise TimeoutError(f"Worker exceeded 2400s on {spec['model_id']}:\n{tail_l}")
        print(f"=== {spec['model_id']} ===\n{tail_l[-700:]}", flush=True)
        raw_j, sess_name = _exec_colab(tp, rt_name, sess_name, "import pathlib; print('__JS__'); print(pathlib.Path('/tmp/omri_paper9/out.json').read_text('utf-8')); print('__JE__')", timeout=120)
        rec = json.loads(raw_j.split("__JS__", 1)[1].split("__JE__", 1)[0].strip())
        shard_p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(shard_p, rec)
        return rec
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception:
            pass
        try:
            orphan = len(cm.call_colab_tool("list_runtimes", {}, timeout=20, token_path=tp).get("runtimes") or [])
        except Exception:
            orphan = 0
        if orphan:
            print(f"[WARN] orphan={orphan} on {tp.name}", flush=True)


def aggregate_paper9(records: List[Dict[str, Any]], bundle_sha: str, elapsed_wall: float) -> Dict[str, Any]:
    ok_recs = [r for r in records if r and not r.get("error")]
    fams = sorted({r["family_id"] for r in ok_recs})
    G = len(fams)
    yates_res = analyze_quant_yates_2x2x2_cohort(ok_recs)

    y80_cells = [c for r in ok_recs for c in r["yates_cells"].values()]
    all_cells = [c for r in ok_recs for c in r["multi_scheme_cells"]]
    cv_y = evaluate_quant_lomo_lofo_cv(y80_cells)
    cv_all = evaluate_quant_lomo_lofo_cv(all_cells)

    # Family-mean Module A Shapley operator comparison (`omri_op_shapley_knapsack_w3` vs `omri_top25_fp16_w3` & `omri_op_solo_knapsack_w3`)
    def _fam_contrast(pol_a: str, pol_b: str, field: str = "ce_eval_nats") -> Dict[str, Any]:
        by_fam_a: Dict[str, List[float]] = {}
        by_fam_b: Dict[str, List[float]] = {}
        for r in ok_recs:
            rp = r["repair_policies_2hop_12rule"]
            if pol_a in rp and pol_b in rp:
                fid = r["family_id"]
                by_fam_a.setdefault(fid, []).append(float(rp[pol_a][field]))
                by_fam_b.setdefault(fid, []).append(float(rp[pol_b][field]))
        common_f = sorted(set(by_fam_a) & set(by_fam_b))
        deltas = [float(np.mean(by_fam_a[f]) - np.mean(by_fam_b[f])) for f in common_f]
        res = paired_contrast_summary(deltas, f"{pol_a}_minus_{pol_b}_{field}")
        res["n_families"] = len(common_f)
        res["exact_sign_flip_p_two_sided"] = sign_flip_pvalue(deltas)
        res["n_neg"] = sum(1 for d in deltas if d < 0)
        res["n_pos"] = sum(1 for d in deltas if d > 0)
        return res

    op_contrasts = {
        "shapley_op_vs_uniform_w3_ce": _fam_contrast("omri_op_shapley_knapsack_w3", "uniform_w3_g64", "ce_eval_nats"),
        "shapley_op_vs_layer_top25_ce": _fam_contrast("omri_op_shapley_knapsack_w3", "omri_top25_fp16_w3", "ce_eval_nats"),
        "shapley_op_vs_solo_op_ce": _fam_contrast("omri_op_shapley_knapsack_w3", "omri_op_solo_knapsack_w3", "ce_eval_nats"),
        "shapley_op_vs_bottom25_ce": _fam_contrast("omri_op_shapley_knapsack_w3", "control_bottom25_fp16_w3", "ce_eval_nats"),
        "shapley_op_vs_rms25_ce": _fam_contrast("omri_op_shapley_knapsack_w3", "control_rms_top25_fp16_w3", "ce_eval_nats"),
        "shapley_op_vs_layer_top25_acc_pp": _fam_contrast("omri_op_shapley_knapsack_w3", "omri_top25_fp16_w3", "acc_eval"),
        "solo_op_vs_layer_top25_ce": _fam_contrast("omri_op_solo_knapsack_w3", "omri_top25_fp16_w3", "ce_eval_nats"),
        "nf4_vs_fp16_ce": _fam_contrast("uniform_nf4_g64", "fp16_reference", "ce_eval_nats"),
    }
    holm_keys = ("shapley_op_vs_uniform_w3_ce", "shapley_op_vs_layer_top25_ce", "shapley_op_vs_solo_op_ce", "shapley_op_vs_bottom25_ce", "shapley_op_vs_rms25_ce", "nf4_vs_fp16_ce")
    raw_ps = [op_contrasts[k]["exact_sign_flip_p_two_sided"] for k in holm_keys]
    adj_ps, adj_rej = holm_bonferroni(raw_ps)
    for k, ap, rj in zip(holm_keys, adj_ps, adj_rej):
        op_contrasts[k]["holm6_sign_flip_p"] = float(ap)
        op_contrasts[k]["holm6_reject_alpha_0p05"] = bool(rj)

    # Module B: Fake IEEE vs Real Fused CUDA bitsandbytes Spearman correlation
    sim_f_nf4, bnb_f_nf4, sim_f_i8, bnb_f_i8 = [], [], [], []
    sim_a_nf4, bnb_a_nf4 = [], []
    for r in ok_recs:
        rb = r.get("real_cuda_bitsandbytes_audit") or {}
        if not rb.get("supported"): continue
        schs = rb.get("schemes") or {}
        if (schs.get("bnb_nf4_dq") or {}).get("ok"):
            sim_f_nf4.append(float(r["repair_policies_2hop_12rule"]["uniform_nf4_g64"]["quant_fracture_target_kl_nats"]))
            bnb_f_nf4.append(float(schs["bnb_nf4_dq"]["quant_fracture_target_kl_nats"]))
            sim_a_nf4.append(float(r["repair_policies_2hop_12rule"]["uniform_nf4_g64"]["acc_eval_summary"]["accuracy_pct"]))
            bnb_a_nf4.append(float(schs["bnb_nf4_dq"]["acc_eval_pct"]))
        if (schs.get("bnb_int8_llm") or {}).get("ok"):
            sim_f_i8.append(float(r["repair_policies_2hop_12rule"]["w8_per_channel"]["quant_fracture_target_kl_nats"]))
            bnb_f_i8.append(float(schs["bnb_int8_llm"]["quant_fracture_target_kl_nats"]))

    def _spearman(x, y):
        if len(x) < 3: return None
        rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
        ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
        rx -= rx.mean(); ry -= ry.mean()
        den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
        return round(float((rx * ry).sum() / den), 4) if den > 1e-12 else 0.0

    # Module C: Hybrid models subset summary & global margin-flip share
    hybrids = [
        {
            "model_id": r["model_id"], "family_id": r["family_id"], "n_layers": r["n_layers"],
            "attn_shapley_pct": r["shapley_operator_decomposition"]["attn_shapley_share_pct"],
            "ffn_shapley_pct": r["shapley_operator_decomposition"]["ffn_shapley_share_pct"],
            "inter_pct": r["shapley_operator_decomposition"]["interaction_share_of_full_pct"],
            "ce_uW3": r["repair_policies_2hop_12rule"]["uniform_w3_g64"]["ce_eval_nats"],
            "ce_layer25": r["repair_policies_2hop_12rule"]["omri_top25_fp16_w3"]["ce_eval_nats"],
            "ce_bot25": r["repair_policies_2hop_12rule"]["control_bottom25_fp16_w3"]["ce_eval_nats"],
            "ce_rms25": r["repair_policies_2hop_12rule"]["control_rms_top25_fp16_w3"]["ce_eval_nats"],
            "ce_op_shap": r["repair_policies_2hop_12rule"]["omri_op_shapley_knapsack_w3"]["ce_eval_nats"],
        }
        for r in ok_recs if r.get("is_hybrid")
    ]
    fragile_shares = [float(r["margin_calibration_2hop_12rule"]["omri_top25_fp16_w3"]["fragile_margin_band_lt_1p5_share_of_flips_pct"]) for r in ok_recs if r["margin_calibration_2hop_12rule"]["omri_top25_fp16_w3"]["n_flipped_correct_to_wrong"] > 0]

    return {
        "suite": "Preprint #9: OMRI-QUANT v2 — Scaled G=15 Cohort, Exact 2-Player Shapley Operator Knapsack, Real CUDA bitsandbytes Kernels & Margin Calibration",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_wall_sec": round(elapsed_wall, 2),
        "omri_bundle_sha256": bundle_sha,
        "protocol": {
            "n_models_completed": len(ok_recs),
            "n_disjoint_families_G": G,
            "exact_two_sided_sign_flip_floor": round(2.0 / (2 ** G), 8),
            "joint_holm12_theoretical_floor": round(min(1.0, 12.0 * 2.0 / (2 ** G)), 8),
            "n_hybrid_checkpoints": len(hybrids),
            "n_scale_3b_class_models": sum(1 for r in ok_recs if r["total_parameters"] >= 2_500_000_000),
            "total_forward_evaluations": sum(int(r["forward_evaluations_count"]) for r in ok_recs),
            "max_weight_restore_abs_drift_global": max(float(r["max_weight_restore_abs_drift"]) for r in ok_recs),
            "max_subspace_kl_chain_rule_err_global": max(float(r["subspace_kl_chain_rule_max_abs_err"]) for r in ok_recs),
        },
        "yates_2x2x2_cohort": yates_res,
        "cv_yates_orthogonal": cv_y,
        "cv_all_multi_scheme": cv_all,
        "module_a_operator_shapley_contrasts": op_contrasts,
        "module_a_hybrid_subset_breakdown": hybrids,
        "module_b_real_cuda_bnb_vs_simulated": {
            "n_nf4_models": len(sim_f_nf4),
            "nf4_target_fracture_kl_spearman": _spearman(sim_f_nf4, bnb_f_nf4),
            "nf4_target_fracture_kl_mae_nats": round(float(np.mean(np.abs(np.asarray(sim_f_nf4) - np.asarray(bnb_f_nf4)))), 5) if sim_f_nf4 else None,
            "nf4_acc_pct_spearman": _spearman(sim_a_nf4, bnb_a_nf4),
            "nf4_mean_acc_sim_pct": round(float(np.mean(sim_a_nf4)), 2) if sim_a_nf4 else None,
            "nf4_mean_acc_bnb_pct": round(float(np.mean(bnb_a_nf4)), 2) if bnb_a_nf4 else None,
            "n_int8_models": len(sim_f_i8),
            "int8_target_fracture_kl_spearman": _spearman(sim_f_i8, bnb_f_i8),
        },
        "module_c_margin_calibration_summary": {
            "mean_fragile_band_le_1p5_share_of_omri25_flips_pct": round(float(np.mean(fragile_shares)), 2) if fragile_shares else None,
            "n_models_with_omri25_flips": len(fragile_shares),
        },
        "models": ok_recs,
    }


def main() -> None:
    t0 = time.time()
    bundle: Dict[str, str] = {}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        bundle[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text(encoding="utf-8")
    bundle["pyproject.toml"] = (
        '[build-system]\nrequires = ["setuptools>=68.0", "wheel"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "omri"\nversion = "1.1.3"\n[tool.setuptools.packages.find]\ninclude = ["omri*"]\n'
    )
    raw_bundle = json.dumps(bundle, sort_keys=True).encode("utf-8")
    b_sha = hashlib.sha256(raw_bundle).hexdigest()
    SHARD_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[Paper #9 OMRI-QUANT v2] Launching {len(MODELS_COHORT)} models across parallel Tesla T4 VMs (bundle SHA={b_sha[:12]})...", flush=True)
    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        fut_map = {ex.submit(_run_one_model, idx, sp, raw_bundle): sp["model_id"] for idx, sp in enumerate(MODELS_COHORT)}
        for fut in concurrent.futures.as_completed(fut_map):
            mid = fut_map[fut]
            try:
                records.append(fut.result())
            except Exception as exc:
                print(f"[FAIL] {mid}: {str(exc)[:300]}", flush=True)
                errors.append({"model_id": mid, "error": str(exc)[:500]})

    out = aggregate_paper9(records, b_sha, time.time() - t0)
    out["failed_models"] = errors
    sha_f = atomic_write_json(OUT_EMPIRICAL_JSON, out)
    print(f"[DONE] Saved -> {OUT_EMPIRICAL_JSON} (SHA-256: {sha_f}) | completed={len(records)}/{len(MODELS_COHORT)} | G={out['protocol']['n_disjoint_families_G']}", flush=True)


if __name__ == "__main__":
    main()

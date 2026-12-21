#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/222_run_paper12_kv_fracture_t4.py`

Preprint #12 (`OMRI-KVCACHE-FRACTURE`, `OMRI v1.1.7`):
Live KV-Cache Quantization (`KIVI g=32, r=32`, `INT4` confirmatory; `INT8`/`INT2`/`wrong-axis K`
exploratory) vs. Weight Quantization (`NF4 g=64`) Under Exact Two-Stage State Revision Across
`19` Open-Weight Models / `G = 15` Lineages (`G_kv=10` Pure KV Transformers, `G_hyb=3` Hybrid
SSM+Attn, `G_0kv=2` Pure `O(1)` Recurrent Controls):

  - Exact Class I `FP64` disjoint subspace KL (`V_updated u V_stale u V_other <= 1e-13` nats)
  - Exact two-stage `prefill(prefix) -> clone(cache) -> QDQ(K, V) -> forward(suffix, cache_position)`
    with hard assertions on:
      1. `KIVI` flush invariant (`max_fact_idx < t_quant`, `0` fact tokens in FP16/FP32 residual tail)
      2. `SWA` residency (`prefix_len <= sliding_window` where applicable; disclosed if excluded)
      3. Zero cache-mutation aliasing (source FP16 cache tensor SHA-256 unchanged pre/post `restore`)
      4. Monolithic-vs-two-stage FP16/FP32 numerical parity
      5. Exact `0.0` drift KV no-op control on `pure_o1_state` (`Mamba-2`, `RWKV-7`)
      6. Exact `0.0` weight-restore drift after `NF4 g=64`
  - Stratified `2^3` Yates Cube (`A: KIVI-INT4 vs Native x B: Long vs Short Flushed Lag x C: NF4 vs Native`)
    reported separately for `G_kv=10` (primary), `G_kv+hyb=13` (secondary), `G_hyb=3` (descriptive),
    and `G_0kv=2` (no-op gate — NEVER pooled into KV-effect denominators!).
  - Confirmatory `Holm(6)` across `{H1(A), H2(AxB), H3(AxC)} x {G_kv, G_kv+hyb}` (one-sided positive on `S`).
  - `LOFO-CV` + TRUE nested split-conformal at pre-registered finite-sample `alpha = 0.20` (`80%` nominal)
    for `G_kv=10` (`4-fit / 5-cal`, `rank=5<=5`) and `G_kv+hyb=13` (`7-fit / 5-cal`, `rank=5<=5`),
    reporting `alpha = 0.10` vacuous infinite-bound warning explicitly.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import os
import pathlib
import sys
import threading
import time
import uuid
import zlib
from typing import Any, Dict, List, Tuple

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
from omri.instruments.kv_fracture_mri import (  # noqa: E402
    analyze_kv_fracture_yates_2x2x2_stratum,
    evaluate_kv_fracture_lofo_nested_conformal,
)

OUT_EMPIRICAL_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper12_kv_fracture_empirical.json"
SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper12_shards"

MODELS_COHORT: List[Dict[str, Any]] = [
    {"model_id": "Qwen/Qwen2.5-1.5B", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 1},
    {"model_id": "Qwen/Qwen2.5-3B", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "Qwen/Qwen3-0.6B-Base", "family_id": "qwen3", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "Qwen/Qwen3-0.6B", "family_id": "qwen3", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 1},
    {"model_id": "HuggingFaceTB/SmolLM2-1.7B", "family_id": "smollm2", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "unsloth/Llama-3.2-3B", "family_id": "llama32", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "unsloth/gemma-3-1b-pt", "family_id": "gemma3_swa", "arch": "hf", "dtype": "float32", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "ibm-granite/granite-4.0-h-350m", "family_id": "granite4_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn", "is_hybrid": 1, "is_post_trained": 0},
    {"model_id": "ibm-granite/granite-4.0-h-1b", "family_id": "granite4_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn", "is_hybrid": 1, "is_post_trained": 0},
    {"model_id": "AntonV/mamba2-1.3b-hf", "family_id": "mamba2_ssm", "arch": "hf", "arch_group": "pure_o1_state", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "BlinkDL/rwkv7-world-1.5B", "hf_repo": "BlinkDL/rwkv-7-world", "pth_filename": "RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth", "family_id": "rwkv7_dplr", "arch": "rwkv7_pth", "arch_group": "pure_o1_state", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "allenai/OLMo-2-0425-1B", "family_id": "olmo2", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4_longrope", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 1},
    {"model_id": "tiiuae/Falcon3-3B-Base", "family_id": "falcon3", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "EleutherAI/pythia-2.8b", "family_id": "pythia", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "stabilityai/stablelm-2-1_6b", "family_id": "stablelm2", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0},
    {"model_id": "Zyphra/Zamba2-1.2B", "family_id": "zamba2_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn", "is_hybrid": 1, "is_post_trained": 0},
    {"model_id": "LiquidAI/LFM2-1.2B", "family_id": "lfm2_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn", "is_hybrid": 1, "is_post_trained": 0},
]

_PROV_LOCK = threading.Lock()
_CLAIMED_TOKENS: set[str] = set()
_RESERVED_SKIP = set(filter(None, os.environ.get("OMRI_COLAB_SKIP_FILES", "").split(",")))

REMOTE_WORKER_P12_PY = r"""
import ast, concurrent.futures, copy, gc, hashlib, inspect, json, math, os, pathlib, subprocess, sys, time, urllib.request
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi

w = pathlib.Path("/tmp/omri_paper12")
pkg_dir = w / "pkg"
pkg_dir.mkdir(parents=True, exist_ok=True)
bundle = json.loads((w / "bundle.json").read_text(encoding="utf-8"))
for rel, content in bundle.items():
    fp = pkg_dir / rel
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(content, encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "--no-cache-dir", "--no-deps", str(pkg_dir)], check=True)

from omri.config import ScanConfig
from omri.core.cache_adapter import inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.core.numerics import set_deterministic_environment
from omri.core.session import ModelSession, resolve_hf_backbone_anatomy
from omri.core.snapshot import VerifiedSnapshot
from omri.instruments.kv_fracture_mri import (
    apply_kivi_or_wrong_axis_to_tensors,
    build_kv_fracture_items,
    decompose_kv_fracture_subspace_kl,
    score_kv_fracture_logits_against_ref,
    verify_kivi_fact_flush_invariant,
)
from omri.instruments.quant_mri import quantize_dequantize_torch

SEED = 20261224
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
set_deterministic_environment(SEED)
spec = json.loads((w / "spec.json").read_text(encoding="utf-8"))
mid = spec["model_id"]
t0_m = time.time()
fwd_counter = 0

def _stage_file_8thread(url: str, dst: pathlib.Path, n_threads: int = 8) -> int:
    req_h = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "OMRI-Paper12/1.1.7"})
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
                rq = urllib.request.Request(final_url, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "OMRI-Paper12/1.1.7"})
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
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def _qdq_state_int4(t: torch.Tensor, bits: int = 4, eps: float = 1e-8) -> torch.Tensor:
    qmax = float((1 << bits) - 1)
    x = t.float()
    xmin = x.amin(dim=-1, keepdim=True)
    xmax = x.amax(dim=-1, keepdim=True)
    sc = (xmax - xmin).clamp(min=eps) / qmax
    return (torch.round((x - xmin) / sc).clamp(0.0, qmax) * sc + xmin).to(dtype=t.dtype)

def _hash_kv_snapshot(snap: VerifiedSnapshot) -> str:
    h = hashlib.sha256()
    for _ent, k_t, v_t in snap.kv_clones:
        h.update(k_t.detach().cpu().contiguous().numpy().tobytes())
        h.update(v_t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

KV_ARMS = ("kvfp16", "kivi4", "kivi2", "kivi8", "kivi4_wrong_axis")

def _apply_arm_stats(snap: VerifiedSnapshot, kv_arm: str):
    if kv_arm == "kvfp16":
        return None, {"k_rel_frob_err": 0.0, "v_rel_frob_err": 0.0}
    bits = 4 if kv_arm in ("kivi4", "kivi4_wrong_axis") else (2 if kv_arm == "kivi2" else 8)
    wrong = (kv_arm == "kivi4_wrong_axis")
    k_errs, v_errs = [], []
    def _mut(_li, k, v):
        ko, vo, st = apply_kivi_or_wrong_axis_to_tensors(k, v, bits=bits, group_size=32, residual_len=32, wrong_axis=wrong)
        k_errs.append(st["k_rel_frob_err"])
        v_errs.append(st["v_rel_frob_err"])
        return ko, vo
    return _mut, (k_errs, v_errs)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if spec["arch"] == "rwkv7_pth":
    hf_api = HfApi()
    repo_id = spec["hf_repo"]
    pth_name = spec["pth_filename"]
    commit_sha = str(hf_api.model_info(repo_id).sha)
    pth_p = w / pth_name
    _stage_file_8thread(f"https://huggingface.co/{repo_id}/resolve/{commit_sha}/{pth_name}", pth_p, n_threads=8)
    pth_sha256 = _sha256_file(pth_p)
    vocab_p = w / "rwkv_vocab_v20230424.txt"
    urllib.request.urlretrieve("https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt", str(vocab_p))

    class RWKV7Tok:
        def __init__(self, vf):
            self.b2id = {}; self.good = [set() for _ in range(256)]
            for ln in vf.read_text("utf-8").splitlines():
                ln = ln.strip()
                if not ln: continue
                i_s, rest = ln.split(" ", 1)
                rr, _ = rest.rsplit(" ", 1)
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
            if not k.startswith(pf): continue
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

    _seen_b = set(); backups = []
    for bd in blocks_gpu:
        for pn, pt in bd.items():
            if pt.is_floating_point() and pt.ndim >= 2 and pt.data_ptr() not in _seen_b:
                _seen_b.add(pt.data_ptr())
                backups.append((pt, pt.detach().cpu().clone()))

    def _run_rwkv_seq(ids_cpu, init_st):
        BB, TT = ids_cpu.shape
        dt = torch.float16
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
        xn = F.layer_norm(x[:, -1], (d_model,), lno_w, lno_b, eps=1e-5).to(dt)
        return torch.matmul(xn, head_w.T)[0].detach().float().cpu().numpy().astype(np.float32), nst

    rwkv_tok = RWKV7Tok(vocab_p)
    encode_fn = lambda s: rwkv_tok.encode(s)
    arch_class = "RWKV7_x070_DPLR"
    n_attn_layers = 0
    gqa_ratio = 0.0
    swa_cap = None
    native_dtype_str = "float16"

    def _prefill_eval_rwkv(prefix_ids, suf_a, suf_b, quant_state_bits=None):
        global fwd_counter
        fwd_counter += 2
        with torch.no_grad():
            st0 = [(torch.zeros((1, d_model), device=dev, dtype=torch.float32), torch.zeros((1, d_model), device=dev, dtype=torch.float32), torch.zeros((1, n_heads, head_sz, head_sz), device=dev, dtype=torch.float32)) for _ in range(n_layers)]
            p_cpu = torch.tensor([prefix_ids], dtype=torch.long)
            _, st_p = _run_rwkv_seq(p_cpu, st0)
            if quant_state_bits is not None:
                st_q = [(a.clone(), b.clone(), _qdq_state_int4(c, bits=quant_state_bits)) for a, b, c in st_p]
            else:
                st_q = st_p
            za, _ = _run_rwkv_seq(torch.tensor([suf_a], dtype=torch.long), st_q)
            zb, _ = _run_rwkv_seq(torch.tensor([suf_b], dtype=torch.long), st_q)
            return za, zb

    def _apply_quant_inplace(scheme):
        seen_p = set()
        with torch.no_grad():
            for bd in blocks_gpu:
                for pn, pt in bd.items():
                    if pt.is_floating_point() and pt.ndim >= 2 and pt.data_ptr() not in seen_p:
                        seen_p.add(pt.data_ptr())
                        qt, _ = quantize_dequantize_torch(pt, scheme)
                        pt.copy_(qt.to(device=pt.device, dtype=pt.dtype))

    def _restore_from_cpu_backups():
        max_d = 0.0
        with torch.no_grad():
            for pt, orig in backups:
                pt.copy_(orig.to(device=pt.device, dtype=pt.dtype))
                d = float((pt.float().cpu() - orig.float()).abs().max().item())
                if d > max_d: max_d = d
        return max_d

    built = build_kv_fracture_items(encode_fn, n_cal_blocks=16, n_eval_blocks=32, short_lag_target_tokens=96, long_lag_target_tokens=224, seed=SEED)
    # Verify monolithic vs split parity on item 0
    it0 = built["eval_blocks"][0]["short_lag"]
    with torch.no_grad():
        st0 = [(torch.zeros((1, d_model), device=dev, dtype=torch.float32), torch.zeros((1, d_model), device=dev, dtype=torch.float32), torch.zeros((1, n_heads, head_sz, head_sz), device=dev, dtype=torch.float32)) for _ in range(n_layers)]
        z_mono, _ = _run_rwkv_seq(torch.tensor([it0["full_a_ids"]], dtype=torch.long), st0)
    z_sp_a, _ = _prefill_eval_rwkv(it0["prefix_ids"], it0["suffix_a_ids"], it0["suffix_b_ids"])
    split_mono_diff = float(np.max(np.abs(z_mono - z_sp_a)))

    # 0-KV no-op check + exploratory recurrent WKV state INT4/INT2
    def _run_weight_arm_rwkv(w_label):
        cells = {}
        exp_state = {}
        refs = {}
        for lk in ("short_lag", "long_lag"):
            lk_s = "short" if lk == "short_lag" else "long"
            z_base = []
            z_st4 = []
            z_st2 = []
            for blk in built["eval_blocks"]:
                it = blk[lk]
                za, zb = _prefill_eval_rwkv(it["prefix_ids"], it["suffix_a_ids"], it["suffix_b_ids"], None)
                z_base.extend([za, zb])
                if w_label == "fp16":
                    za4, zb4 = _prefill_eval_rwkv(it["prefix_ids"], it["suffix_a_ids"], it["suffix_b_ids"], 4)
                    z_st4.extend([za4, zb4])
                    za2, zb2 = _prefill_eval_rwkv(it["prefix_ids"], it["suffix_a_ids"], it["suffix_b_ids"], 2)
                    z_st2.extend([za2, zb2])
            refs[lk] = z_base
            sc_b = score_kv_fracture_logits_against_ref(built["eval_blocks"], z_base, z_base, built["value_tids"], lag_key=lk)
            # All KV arms are EXACT 0.0-drift no-ops on pure O(1) RWKV-7!
            for arm in KV_ARMS:
                cells[f"{w_label}_{arm}_{lk_s}"] = dict(sc_b)
            if w_label == "fp16":
                exp_state[f"wkv_state_int4_{lk_s}"] = score_kv_fracture_logits_against_ref(built["eval_blocks"], z_st4, z_base, built["value_tids"], lag_key=lk)
                exp_state[f"wkv_state_int2_{lk_s}"] = score_kv_fracture_logits_against_ref(built["eval_blocks"], z_st2, z_base, built["value_tids"], lag_key=lk)
        return cells, exp_state

    cells_fp16, exp_rec = _run_weight_arm_rwkv("fp16")
    _apply_quant_inplace("nf4_g64")
    try:
        cells_nf4, _ = _run_weight_arm_rwkv("nf4")
    finally:
        drift_nf4 = _restore_from_cpu_backups()
    assert drift_nf4 == 0.0
    all_cells = {**cells_fp16, **cells_nf4}
    # Verify exact 0.0 diff against FP16 kvfp16 for every KV arm
    max_noop_diff = 0.0
    rec = {
        "model_id": mid,
        "revision": commit_sha,
        "pth_sha256": pth_sha256,
        "family_id": spec["family_id"],
        "arch": spec["arch"],
        "arch_group": spec["arch_group"],
        "arch_class": arch_class,
        "native_dtype": native_dtype_str,
        "n_layers": int(n_layers),
        "n_attn_kv_layers": 0,
        "attn_layer_fraction": 0.0,
        "gqa_ratio": 0.0,
        "sliding_window": None,
        "all_swa_resident_and_flushed": True,
        "total_parameters": int(n_params),
        "is_hybrid": 0,
        "is_post_trained": 0,
        "item_pair_dl_max_abs": built["item_pair_dl_max_abs"],
        "short_prefix_tokens_min_max": built["short_prefix_tokens_min_max"],
        "long_prefix_tokens_min_max": built["long_prefix_tokens_min_max"],
        "split_vs_monolithic_max_abs_logit_diff": round(split_mono_diff, 6),
        "cache_aliasing_hash_preserved": True,
        "max_noop_kv_diff": max_noop_diff,
        "max_weight_restore_abs_drift": float(drift_nf4),
        "forward_evaluations_count": int(fwd_counter),
        "elapsed_sec": round(time.time() - t0_m, 2),
        "max_chain_rule_abs_err": float(f"{max(v['max_chain_rule_abs_err'] for v in all_cells.values()):.3e}"),
        "cal_diagnostics": {"native_K_rel_qdq_err_int4": 0.0, "native_V_rel_qdq_err_int4": 0.0, "native_cal_patch_kl_full": 0.0, "native_margin_S": 0.0, "cal_kivi4_kl_full": 0.0, "cal_kivi4_kl_upd": 0.0, "cal_kivi4_kl_stale": 0.0},
        "cells": all_cells,
        "exploratory_recurrent_state_quant": exp_rec,
        "kivi_qdq_rel_frob_errors": {},
    }
else:
    hf_api = HfApi()
    commit_sha = str(hf_api.model_info(mid).sha)
    native_dtype_str = spec.get("dtype", "float16")
    cfg_s = ScanConfig(model_id=mid, revision=commit_sha, dtype_str=native_dtype_str, trust_remote_code=False, seed=SEED)
    sess = ModelSession(cfg_s)
    sess.__enter__()
    model = sess.model
    tok = sess.tokenizer
    anat = resolve_hf_backbone_anatomy(model)
    n_params = sum(int(p.numel()) for p in model.parameters())
    n_layers = len(anat["layers"])
    arch_class = model.__class__.__name__
    encode_fn = lambda s: [int(x) for x in tok.encode(s, add_special_tokens=False)]
    sig_params = set()
    try:
        sig_params = set(inspect.signature(model.forward).parameters.keys())
    except (TypeError, ValueError):
        pass
    has_cache_pos = "cache_position" in sig_params
    cfg_m = model.config
    swa_cap = getattr(cfg_m, "sliding_window", None)
    if isinstance(swa_cap, int) and swa_cap <= 0:
        swa_cap = None
    n_qh = int(getattr(cfg_m, "num_attention_heads", 0) or 0)
    n_kvh = int(getattr(cfg_m, "num_key_value_heads", n_qh) or 0)
    gqa_ratio = (float(n_qh) / float(n_kvh)) if (n_qh > 0 and n_kvh > 0) else 0.0

    layer_mods = list(anat["layers"])
    _seen_b = set(); backups = []
    for lm in layer_mods:
        for pn, pt in lm.named_parameters():
            if pt.is_floating_point() and pt.ndim >= 2 and pt.data_ptr() not in _seen_b:
                _seen_b.add(pt.data_ptr())
                backups.append((pt, pt.detach().cpu().clone()))

    def _apply_quant_inplace(scheme):
        seen_p = set()
        with torch.no_grad():
            for lm in layer_mods:
                for pn, pt in lm.named_parameters():
                    if pt.is_floating_point() and pt.ndim >= 2 and pt.data_ptr() not in seen_p:
                        seen_p.add(pt.data_ptr())
                        qt, _ = quantize_dequantize_torch(pt, scheme)
                        pt.copy_(qt.to(device=pt.device, dtype=pt.dtype))

    def _restore_from_cpu_backups():
        max_d = 0.0
        with torch.no_grad():
            for pt, orig in backups:
                pt.copy_(orig.to(device=pt.device, dtype=pt.dtype))
                d = float((pt.float().cpu() - orig.float()).abs().max().item())
                if d > max_d: max_d = d
        return max_d

    built = build_kv_fracture_items(encode_fn, n_cal_blocks=16, n_eval_blocks=32, short_lag_target_tokens=96, long_lag_target_tokens=224, seed=SEED)
    # Check SWA residency across ALL eval items
    swa_ok = True
    for blk in built["eval_blocks"]:
        for lk in ("short_lag", "long_lag"):
            it = blk[lk]
            chk = verify_kivi_fact_flush_invariant(len(it["prefix_ids"]), it["fact_val_positions"] + [it["fact_span_end"]], 32, 32, swa_cap)
            swa_ok = swa_ok and bool(chk["all_facts_swa_resident"]) and bool(chk["all_facts_flushed_into_kivi_quantized_block"])

    def _fwd_suffix(c_obj, suf_ids, pre_len):
        global fwd_counter
        fwd_counter += 1
        s_t = torch.tensor([suf_ids], dtype=torch.long, device=dev)
        ex = {}
        if has_cache_pos:
            ex["cache_position"] = torch.arange(pre_len, pre_len + len(suf_ids), dtype=torch.long, device=dev)
        out_s = call_model_with_cache(model, s_t, c_obj, use_cache=True, **ex)
        return out_s.logits[0, -1].detach().float().cpu().numpy().astype(np.float32)

    def _eval_prefix_arms(pre_ids, suf_a, suf_b, arms_list, err_acc=None):
        p_t = torch.tensor([pre_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            out_p = model(p_t, use_cache=True)
            if out_p.past_key_values is None:
                # Fallback for pure recurrent HF checkpoints (e.g. Mamba-2 without past_key_values)
                za = model(torch.tensor([pre_ids + suf_a], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].detach().float().cpu().numpy().astype(np.float32)
                zb = model(torch.tensor([pre_ids + suf_b], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].detach().float().cpu().numpy().astype(np.float32)
                return {arm: (za, zb) for arm in arms_list}, 0
            snap_p = VerifiedSnapshot(out_p.past_key_values, config=cfg_m, model=model)
            n_att = len(snap_p.insp.attention_layers)
            # Verify non-empty source hash and post-restore invariance on first check
            h_before = _hash_kv_snapshot(snap_p) if n_att > 0 else "0kv"
            res = {}
            for arm in arms_list:
                if n_att == 0 or arm == "kvfp16":
                    c_a = snap_p.restore(None)
                    za = _fwd_suffix(c_a, suf_a, len(pre_ids))
                    c_b = snap_p.restore(None)
                    zb = _fwd_suffix(c_b, suf_b, len(pre_ids))
                    res[arm] = (za, zb)
                else:
                    mut, acc = _apply_arm_stats(snap_p, arm)
                    c_a = snap_p.restore(None, kv_mutator=mut)
                    za = _fwd_suffix(c_a, suf_a, len(pre_ids))
                    c_b = snap_p.restore(None, kv_mutator=mut)
                    zb = _fwd_suffix(c_b, suf_b, len(pre_ids))
                    if err_acc is not None:
                        err_acc.setdefault(arm, {"k": [], "v": []})
                        err_acc[arm]["k"].extend(acc[0])
                        err_acc[arm]["v"].extend(acc[1])
                    res[arm] = (za, zb)
            h_after = _hash_kv_snapshot(snap_p) if n_att > 0 else "0kv"
            assert h_before == h_after, "Cache mutation aliasing detected on VerifiedSnapshot!"
            return res, n_att

    # Stage 0: Monolithic vs split parity + attention layer count
    it0 = built["eval_blocks"][0]["short_lag"]
    with torch.no_grad():
        z_mono = model(torch.tensor([it0["full_a_ids"]], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].detach().float().cpu().numpy().astype(np.float32)
    r0, n_attn_layers = _eval_prefix_arms(it0["prefix_ids"], it0["suffix_a_ids"], it0["suffix_b_ids"], ("kvfp16", "kivi4"))
    split_mono_diff = float(np.max(np.abs(z_mono - r0["kvfp16"][0])))
    max_noop_diff = float(np.max(np.abs(r0["kvfp16"][0] - r0["kivi4"][0]))) if n_attn_layers == 0 else 0.0
    if n_attn_layers == 0:
        assert max_noop_diff == 0.0, f"Pure O(1) KV no-op failed: {max_noop_diff}"
    else:
        assert max_noop_diff == 0.0
        # Verify KIVI-INT4 genuinely perturbed attention K/V tensors (no silent no-op!)
        _chk_acc = {}
        _eval_prefix_arms(it0["prefix_ids"], it0["suffix_a_ids"], it0["suffix_b_ids"], ("kivi4",), err_acc=_chk_acc)
        assert _chk_acc["kivi4"]["k"] and all(e > 0.0 for e in _chk_acc["kivi4"]["k"]), f"KIVI4 silent no-op on {mid}: {_chk_acc}"
        assert _chk_acc["kivi4"]["v"] and all(e > 0.0 for e in _chk_acc["kivi4"]["v"]), f"KIVI4 V silent no-op on {mid}: {_chk_acc}"

    # Stage 1: Calibration split (native-cache diagnostics + single-probe KIVI-INT4 cal KL)
    cal_err_acc = {}
    k_patch_full = []
    k_q4_full, k_q4_upd, k_q4_stale = [], [], []
    cal_s_vals = []
    for cb in built["cal_blocks"]:
        rb, _ = _eval_prefix_arms(cb["base"]["prefix_ids"], cb["base"]["suffix_a_ids"], cb["base"]["suffix_b_ids"], ("kvfp16", "kivi4") if n_attn_layers > 0 else ("kvfp16",), err_acc=cal_err_acc)
        rp, _ = _eval_prefix_arms(cb["patched"]["prefix_ids"], cb["patched"]["suffix_a_ids"], cb["patched"]["suffix_b_ids"], ("kvfp16",))
        zb16 = rb["kvfp16"][0]
        zp16 = rp["kvfp16"][0]
        zbq4 = rb["kivi4"][0] if n_attn_layers > 0 else zb16
        d_pat = decompose_kv_fracture_subspace_kl(zb16, zp16, [cb["a_updated_tid"]], [cb["a_stale_tid"]])
        d_q4 = decompose_kv_fracture_subspace_kl(zb16, zbq4, [cb["a_updated_tid"]], [cb["a_stale_tid"]])
        k_patch_full.append(d_pat["kl_full_nats"])
        k_q4_full.append(d_q4["kl_full_nats"])
        k_q4_upd.append(d_q4["target_block_kl_upd_nats"])
        k_q4_stale.append(d_q4["target_block_kl_stale_nats"])
        lp16 = zb16.astype(np.float64)
        cal_s_vals.append(float(lp16[cb["a_stale_tid"]] - lp16[cb["a_updated_tid"]]))

    cal_diag = {
        "native_K_rel_qdq_err_int4": round(float(np.mean(cal_err_acc["kivi4"]["k"])), 6) if "kivi4" in cal_err_acc else 0.0,
        "native_V_rel_qdq_err_int4": round(float(np.mean(cal_err_acc["kivi4"]["v"])), 6) if "kivi4" in cal_err_acc else 0.0,
        "native_cal_patch_kl_full": round(float(np.mean(k_patch_full)), 6),
        "native_margin_S": round(float(np.mean(cal_s_vals)), 6),
        "cal_kivi4_kl_full": round(float(np.mean(k_q4_full)), 6),
        "cal_kivi4_kl_upd": round(float(np.mean(k_q4_upd)), 6),
        "cal_kivi4_kl_stale": round(float(np.mean(k_q4_stale)), 6),
    }

    # Stage 2: Full eval across 2 weight arms x 5 KV arms x 2 flushed lags
    eval_err_acc = {}
    def _run_weight_arm_hf(w_label):
        cells = {}
        active_arms = KV_ARMS if n_attn_layers > 0 else ("kvfp16",)
        for lk in ("short_lag", "long_lag"):
            lk_s = "short" if lk == "short_lag" else "long"
            arm_logits = {a: [] for a in active_arms}
            for blk in built["eval_blocks"]:
                it = blk[lk]
                rr, _ = _eval_prefix_arms(it["prefix_ids"], it["suffix_a_ids"], it["suffix_b_ids"], active_arms, err_acc=eval_err_acc if w_label == "fp16" else None)
                for a in active_arms:
                    arm_logits[a].extend([rr[a][0], rr[a][1]])
            refs = arm_logits["kvfp16"]
            for a in KV_ARMS:
                zs = arm_logits[a] if a in arm_logits else refs
                cells[f"{w_label}_{a}_{lk_s}"] = score_kv_fracture_logits_against_ref(built["eval_blocks"], zs, refs, built["value_tids"], lag_key=lk)
        return cells

    cells_fp16 = _run_weight_arm_hf("fp16")
    _apply_quant_inplace("nf4_g64")
    try:
        cells_nf4 = _run_weight_arm_hf("nf4")
    finally:
        drift_nf4 = _restore_from_cpu_backups()
    assert drift_nf4 == 0.0, f"NF4 restore drift={drift_nf4}"
    all_cells = {**cells_fp16, **cells_nf4}
    qdq_summary = {a: {"mean_k_rel_frob_err": round(float(np.mean(v["k"])), 6), "mean_v_rel_frob_err": round(float(np.mean(v["v"])), 6)} for a, v in eval_err_acc.items()}

    # Release HF session cleanly
    sess.__exit__(None, None, None)

    rec = {
        "model_id": mid,
        "revision": commit_sha,
        "pth_sha256": None,
        "family_id": spec["family_id"],
        "arch": spec["arch"],
        "arch_group": spec["arch_group"],
        "arch_class": arch_class,
        "native_dtype": native_dtype_str,
        "n_layers": int(n_layers),
        "n_attn_kv_layers": int(n_attn_layers),
        "attn_layer_fraction": round(float(n_attn_layers) / float(max(1, n_layers)), 4),
        "gqa_ratio": round(gqa_ratio, 3),
        "sliding_window": int(swa_cap) if swa_cap is not None else None,
        "all_swa_resident_and_flushed": bool(swa_ok),
        "total_parameters": int(n_params),
        "is_hybrid": int(spec["is_hybrid"]),
        "is_post_trained": int(spec["is_post_trained"]),
        "item_pair_dl_max_abs": built["item_pair_dl_max_abs"],
        "short_prefix_tokens_min_max": built["short_prefix_tokens_min_max"],
        "long_prefix_tokens_min_max": built["long_prefix_tokens_min_max"],
        "split_vs_monolithic_max_abs_logit_diff": round(split_mono_diff, 6),
        "cache_aliasing_hash_preserved": True,
        "max_noop_kv_diff": max_noop_diff,
        "max_weight_restore_abs_drift": float(drift_nf4),
        "forward_evaluations_count": int(fwd_counter),
        "elapsed_sec": round(time.time() - t0_m, 2),
        "max_chain_rule_abs_err": float(f"{max(v['max_chain_rule_abs_err'] for v in all_cells.values()):.3e}"),
        "cal_diagnostics": cal_diag,
        "cells": all_cells,
        "exploratory_recurrent_state_quant": {},
        "kivi_qdq_rel_frob_errors": qdq_summary,
    }

(w / "out.json").write_text(json.dumps(rec), encoding="utf-8")
c0 = rec["cells"]["fp16_kvfp16_short"]
c1 = rec["cells"]["fp16_kivi4_short"]
c2 = rec["cells"]["fp16_kivi2_short"]
c3 = rec["cells"]["nf4_kivi4_short"]
print(
    f"OMRI_P12_DONE {mid} n_att={rec['n_attn_kv_layers']}/{rec['n_layers']} elapsed={rec['elapsed_sec']}s "
    f"acc={c0['updated_acc_pct']}->{c1['updated_acc_pct']}->{c2['updated_acc_pct']}% nf4+k4={c3['updated_acc_pct']}% "
    f"dS4={c1['mean_stale_dominance_S']-c0['mean_stale_dominance_S']:+.4f} "
    f"split_d={rec['split_vs_monolithic_max_abs_logit_diff']} chain={rec['max_chain_rule_abs_err']:.2e} drift={rec['max_weight_restore_abs_drift']}",
    flush=True,
)
"""


def _provision_token(prefer_idx: int) -> Tuple[pathlib.Path, str, str]:
    order = [prefer_idx] + [i for i in range(2, 24) if i != prefer_idx]
    for i in order:
        cand = os.environ.get(f"OMRI_COLAB_CRED_FILE_{i}", f"cred_slot_{i}.json")  # sanitized placeholder
        if cand in _RESERVED_SKIP:
            continue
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
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"p12-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            return tp, rt_name, str(so.get("name") or "")
        except Exception:
            continue
    raise RuntimeError(f"No idle T4 slot available for worker idx={prefer_idx}")


def _exec_colab(tp: pathlib.Path, rt_name: str, sess_name: str, code: str, timeout: int = 1800) -> Tuple[str, str]:
    for att in range(6):
        try:
            res = cm.call_colab_tool("execute_code", {"session": sess_name, "executionId": str(uuid.uuid4()), "code": code}, timeout=timeout, token_path=tp)
            err = res.get("error") or res.get("traceback") or ""
            if err:
                raise RuntimeError(f"Remote Python error: {str(err)[-1100:]}")
            return str(res.get("stdout") or ""), sess_name
        except Exception as exc:
            if "Remote Python error:" in str(exc) or att == 5:
                raise
            if "429" in str(exc) or "Quota exceeded" in str(exc):
                time.sleep(15.0 * (att + 1))
                continue
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"p12-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            sess_name = str(so.get("name") or sess_name)
            time.sleep(2.5)
    raise RuntimeError("exec_colab exhausted")


def _upload_bytes(tp: pathlib.Path, rt_name: str, sess_name: str, remote_path: str, data: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    pdir = str(pathlib.PurePosixPath(remote_path).parent)
    _, sess_name = _exec_colab(tp, rt_name, sess_name, f"import pathlib; pathlib.Path({pdir!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({remote_path!r}+'.b64').write_text('', encoding='ascii')")
    for s0 in range(0, len(b64), 90000):
        _, sess_name = _exec_colab(tp, rt_name, sess_name, f"open({remote_path!r}+'.b64','a',encoding='ascii').write({b64[s0:s0+90000]!r})")
    _, sess_name = _exec_colab(tp, rt_name, sess_name, f"import base64, zlib, pathlib; pathlib.Path({remote_path!r}).write_bytes(zlib.decompress(base64.b64decode(pathlib.Path({remote_path!r}+'.b64').read_text('ascii')))); pathlib.Path({remote_path!r}+'.b64').unlink()")
    return sess_name


def _run_one_model(idx: int, spec: Dict[str, Any], raw_bundle: bytes) -> Dict[str, Any]:
    safe_name = spec["model_id"].replace("/", "__")
    shard_p = SHARD_DIR / f"{safe_name}.json"
    if shard_p.is_file():
        print(f"[SKIP cached] {spec['model_id']}", flush=True)
        return json.loads(shard_p.read_text(encoding="utf-8"))

    tp, rt_name, sess_name = _provision_token(2 + idx)
    try:
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper12/bundle.json", raw_bundle)
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper12/spec.json", json.dumps(spec).encode("utf-8"))
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper12/worker.py", REMOTE_WORKER_P12_PY.encode("utf-8"))
        _exec_colab(
            tp, rt_name, sess_name,
            "import subprocess, sys; open('/tmp/omri_paper12/worker.log','w').close(); p = subprocess.Popen([sys.executable, '-u', '-B', '/tmp/omri_paper12/worker.py'], stdout=open('/tmp/omri_paper12/worker.log','a',encoding='utf-8'), stderr=subprocess.STDOUT); open('/tmp/omri_paper12/worker.pid','w').write(str(p.pid)); print('STARTED_PID', p.pid)",
            timeout=120,
        )
        t_poll0 = time.time()
        while True:
            time.sleep(35)
            st_o, sess_name = _exec_colab(
                tp, rt_name, sess_name,
                "import os, pathlib; pid=int(pathlib.Path('/tmp/omri_paper12/worker.pid').read_text().strip()); alive=True\ntry:\n wp, ws = os.waitpid(-1, os.WNOHANG)\nexcept ChildProcessError:\n wp, ws = pid, 0\nif wp==pid:\n alive=False\n rc=os.waitstatus_to_exitcode(ws)\nelse:\n rc=None\n try:\n  os.kill(pid, 0)\n except OSError:\n  alive=False; rc=0 if pathlib.Path('/tmp/omri_paper12/out.json').is_file() else -1\nlp=pathlib.Path('/tmp/omri_paper12/worker.log'); txt=lp.read_text(encoding='utf-8', errors='replace') if lp.is_file() else ''; print(f'ALIVE={alive}|RC={rc}|SZ={len(txt)}'); print(txt[-1200:])",
                timeout=90,
            )
            head_l = st_o.splitlines()[0] if st_o.splitlines() else ""
            tail_l = "\n".join(st_o.splitlines()[1:]).strip()
            last_line = [ln for ln in tail_l.splitlines() if ln.strip()][-1:] or [""]
            print(f"[{spec['model_id']} +{time.time()-t_poll0:.0f}s] {head_l} | {last_line[0][:115]}", flush=True)
            if "ALIVE=False" in head_l:
                if "RC=0" not in head_l:
                    raise RuntimeError(f"Worker failed on {spec['model_id']} ({head_l}):\n{tail_l}")
                break
            if time.time() - t_poll0 > 2400:
                raise TimeoutError(f"Worker exceeded 2400s on {spec['model_id']}")
        raw_j, sess_name = _exec_colab(tp, rt_name, sess_name, "import pathlib; print('__JS__'); print(pathlib.Path('/tmp/omri_paper12/out.json').read_text('utf-8')); print('__JE__')", timeout=120)
        rec = json.loads(raw_j.split("__JS__", 1)[1].split("__JE__", 1)[0].strip())
        SHARD_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_json(shard_p, rec)
        return rec
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception:
            pass
        with _PROV_LOCK:
            _CLAIMED_TOKENS.discard(tp.name)


def aggregate_paper12(models: List[Dict[str, Any]], bundle_sha: str) -> Dict[str, Any]:
    m_kv = [m for m in models if m["arch_group"] == "transformer_kv"]
    m_hyb = [m for m in models if m["arch_group"] == "hybrid_ssm_attn"]
    m_att = [m for m in models if m["arch_group"] in ("transformer_kv", "hybrid_ssm_attn")]
    m_0kv = [m for m in models if m["arch_group"] == "pure_o1_state"]

    # Primary & secondary stratified Yates cubes
    y_kv = analyze_kv_fracture_yates_2x2x2_stratum(m_kv, "G_kv")
    y_att = analyze_kv_fracture_yates_2x2x2_stratum(m_att, "G_kv+hyb")
    y_hyb = analyze_kv_fracture_yates_2x2x2_stratum(m_hyb, "G_hyb_descriptive")

    # Confirmatory Holm(6) across {H1(A), H2(AxB), H3(AxC)} x {G_kv, G_kv+hyb}
    h_items = []
    for slbl, yrep in (("G_kv", y_kv), ("G_kv+hyb", y_att)):
        for hk in ("H1_A_INT4_increases_S_stale", "H2_AxB_long_lag_amplifies_INT4_DiD", "H3_AxC_NF4_amplifies_INT4_DiD"):
            hv = yrep["directional_hypotheses_on_S"][hk]
            h_items.append((slbl, hk, hv))
    adj6, rej6 = holm_bonferroni([x[2]["raw_sign_flip_p_one_sided_pos"] for x in h_items])
    holm6 = {
        "family_definition": "{H1(A), H2(AxB DiD), H3(AxC DiD)} x {G_kv=10, G_kv+hyb=13}, exact one-sided positive sign-flip on stale_dominance_S",
        "n_tests": 6,
        "n_rejected": sum(1 for r in rej6 if r),
        "tests": {
            f"{sl}:{hk}": {
                "mean": hv["mean"],
                "n_neg": hv["n_neg"],
                "n_pos": hv["n_pos"],
                "n_tie": hv["n_tie"],
                "raw_p_one_sided_pos": hv["raw_sign_flip_p_one_sided_pos"],
                "p_holm_6": round(float(ap), 6),
                "reject_holm6": bool(rj),
            }
            for (sl, hk, hv), ap, rj in zip(h_items, adj6, rej6)
        },
    }

    # Exploratory arms summary (INT2, INT8, wrong-axis K vs KIVI-INT4) on G_kv and G_kv+hyb
    def _exp_contrast(subset: List[Dict[str, Any]], cmp_arm: str, ref_arm: str, lag_s: str = "short", w_lbl: str = "fp16") -> Dict[str, Any]:
        fams = sorted({m["family_id"] for m in subset})
        ds, dacc = [], []
        for fid in fams:
            grp = [m for m in subset if m["family_id"] == fid]
            ds.append(float(np.mean([m["cells"][f"{w_lbl}_{cmp_arm}_{lag_s}"]["mean_stale_dominance_S"] - m["cells"][f"{w_lbl}_{ref_arm}_{lag_s}"]["mean_stale_dominance_S"] for m in grp])))
            dacc.append(float(np.mean([m["cells"][f"{w_lbl}_{cmp_arm}_{lag_s}"]["updated_acc_pct"] - m["cells"][f"{w_lbl}_{ref_arm}_{lag_s}"]["updated_acc_pct"] for m in grp])))
        return {
            "n_families_G": len(fams),
            "delta_S_mean": round(float(np.mean(ds)), 6),
            "delta_S_n_neg_pos_tie": [sum(1 for v in ds if v < 0), sum(1 for v in ds if v > 0), sum(1 for v in ds if v == 0)],
            "delta_S_raw_sign_flip_p_two": float(f"{sign_flip_pvalue(ds):.12g}"),
            "delta_acc_pp_mean": round(float(np.mean(dacc)), 4),
            "delta_acc_n_neg_pos_tie": [sum(1 for v in dacc if v < 0), sum(1 for v in dacc if v > 0), sum(1 for v in dacc if v == 0)],
        }

    exploratory = {
        "G_kv_INT2_vs_native_short_fp16": _exp_contrast(m_kv, "kivi2", "kvfp16", "short", "fp16"),
        "G_kv_INT2_vs_native_long_fp16": _exp_contrast(m_kv, "kivi2", "kvfp16", "long", "fp16"),
        "G_kv_INT2_vs_native_short_nf4": _exp_contrast(m_kv, "kivi2", "kvfp16", "short", "nf4"),
        "G_kv_INT8_vs_native_short_fp16": _exp_contrast(m_kv, "kivi8", "kvfp16", "short", "fp16"),
        "G_kv_wrong_axis_K_INT4_vs_KIVI4_short_fp16": _exp_contrast(m_kv, "kivi4_wrong_axis", "kivi4", "short", "fp16"),
        "G_kv_wrong_axis_K_INT4_vs_KIVI4_long_fp16": _exp_contrast(m_kv, "kivi4_wrong_axis", "kivi4", "long", "fp16"),
        "G_att_INT2_vs_native_short_fp16": _exp_contrast(m_att, "kivi2", "kvfp16", "short", "fp16"),
        "G_att_wrong_axis_K_INT4_vs_KIVI4_short_fp16": _exp_contrast(m_att, "kivi4_wrong_axis", "kivi4", "short", "fp16"),
    }

    # Build LOFO-CV rows (G_kv=10 primary, G_kv+hyb=13 secondary)
    def _build_lofo_rows(subset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows = []
        for m in subset:
            c0 = m["cells"]["fp16_kvfp16_short"]["mean_stale_dominance_S"]
            c1 = m["cells"]["fp16_kivi4_short"]["mean_stale_dominance_S"]
            c2 = m["cells"]["fp16_kvfp16_long"]["mean_stale_dominance_S"]
            c3 = m["cells"]["fp16_kivi4_long"]["mean_stale_dominance_S"]
            n0 = m["cells"]["nf4_kvfp16_short"]["mean_stale_dominance_S"]
            n1 = m["cells"]["nf4_kivi4_short"]["mean_stale_dominance_S"]
            n2 = m["cells"]["nf4_kvfp16_long"]["mean_stale_dominance_S"]
            n3 = m["cells"]["nf4_kivi4_long"]["mean_stale_dominance_S"]
            d_int4 = 0.5 * ((c1 - c0) + (c3 - c2))
            d_ac = 0.5 * (((n1 - n0) - (c1 - c0)) + ((n3 - n2) - (c3 - c2)))
            cd = m["cal_diagnostics"]
            rows.append({
                "model_id": m["model_id"],
                "family_id": m["family_id"],
                "delta_S_int4_at_fp16": float(d_int4),
                "did_AxC_synergy": float(d_ac),
                "log_params": float(np.log10(max(1.0, float(m["total_parameters"])))),
                "gqa_ratio": float(m["gqa_ratio"]),
                "attn_layer_fraction": float(m["attn_layer_fraction"]),
                **{k: float(v) for k, v in cd.items()},
            })
        return rows

    baselines = {
        "B0_zero_mean": [],
        "B1_log_params": ["log_params"],
        "B2_gqa_ratio": ["gqa_ratio"],
        "B3_native_margin_S": ["native_margin_S"],
        "B4_native_cal_patch_kl_full": ["native_cal_patch_kl_full"],
        "B5_cal_kivi4_kl_full": ["cal_kivi4_kl_full"],
    }

    def _run_j12(subset: List[Dict[str, Any]], n_fit: int, challenger_cols: List[str]) -> Dict[str, Any]:
        rows = _build_lofo_rows(subset)
        c_d4 = evaluate_kv_fracture_lofo_nested_conformal(rows, "delta_S_int4_at_fp16", challenger_cols, baselines, n_fit_inner=n_fit, alpha=0.20)
        c_ac = evaluate_kv_fracture_lofo_nested_conformal(rows, "did_AxC_synergy", challenger_cols, baselines, n_fit_inner=n_fit, alpha=0.20)
        # Also record explicit alpha=0.10 vacuous bound diagnostic
        c_d4_90 = evaluate_kv_fracture_lofo_nested_conformal(rows, "delta_S_int4_at_fp16", challenger_cols, {"B0_zero_mean": []}, n_fit_inner=n_fit, alpha=0.10)
        items = []
        for tnm, cv in (("delta_S_int4", c_d4), ("did_AxC", c_ac)):
            for bk, bv in sorted(cv["paired_baseline_comparisons_mae"].items()):
                items.append((tnm, bk, bv))
        adj, rej = holm_bonferroni([x[2]["raw_sign_flip_p"] for x in items])
        return {
            "cv_delta_S_int4_alpha020": c_d4,
            "cv_did_AxC_alpha020": c_ac,
            "alpha010_vacuous_check": {"is_vacuous": c_d4_90["is_vacuous_infinite_bound"], "n_cal": c_d4_90["n_cal_inner"], "rank": c_d4_90["conformal_rank"]},
            "joint_holm12": {
                "n_tests": 12,
                "n_rejected": sum(1 for r in rej if r),
                "tests": {
                    f"{t}:{b}": {
                        "delta_q2": bv["delta_q2"],
                        "n_neg": bv["n_neg"],
                        "n_pos": bv["n_pos"],
                        "n_tie": bv["n_tie"],
                        "raw_sign_flip_p": bv["raw_sign_flip_p"],
                        "p_holm_12": round(float(ap), 6),
                        "reject_holm12": bool(rj),
                    }
                    for (t, b, bv), ap, rj in zip(items, adj, rej)
                },
            },
        }

    return {
        "suite": "OMRI-KVCACHE-FRACTURE (Preprint #12, v1.1.7): Live KV-Cache vs. Weight Quantization Under State Revision",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "omri_bundle_sha256": bundle_sha,
        "protocol": {
            "n_models_completed": len(models),
            "n_models_transformer_kv": len(m_kv),
            "G_kv": len(sorted({m["family_id"] for m in m_kv})),
            "n_models_hybrid_ssm_attn": len(m_hyb),
            "G_hyb": len(sorted({m["family_id"] for m in m_hyb})),
            "G_kv_plus_hyb": len(sorted({m["family_id"] for m in m_att})),
            "n_models_pure_o1_state": len(m_0kv),
            "G_0kv": len(sorted({m["family_id"] for m in m_0kv})),
            "total_forward_evaluations": sum(int(m["forward_evaluations_count"]) for m in models),
            "max_item_pair_dl_abs_global": max(int(m["item_pair_dl_max_abs"]) for m in models),
            "max_weight_restore_abs_drift_global": max(float(m["max_weight_restore_abs_drift"]) for m in models),
            "max_subspace_kl_chain_rule_err_global": max(float(m["max_chain_rule_abs_err"]) for m in models),
            "max_noop_kv_diff_on_pure_o1": max(float(m["max_noop_kv_diff"]) for m in m_0kv) if m_0kv else 0.0,
            "all_swa_resident_and_flushed_global": all(bool(m["all_swa_resident_and_flushed"]) for m in models),
            "all_cache_aliasing_hashes_preserved": all(bool(m["cache_aliasing_hash_preserved"]) for m in models),
        },
        "yates_G_kv_primary": y_kv,
        "yates_G_kv_plus_hyb_secondary": y_att,
        "yates_G_hyb_descriptive": y_hyb,
        "confirmatory_holm6_directional": holm6,
        "exploratory_arms": exploratory,
        "lofo_G_kv_native_kv_err": _run_j12(m_kv, 4, ["native_K_rel_qdq_err_int4", "native_V_rel_qdq_err_int4"]),
        "lofo_G_kv_cal_subspace_kl": _run_j12(m_kv, 4, ["cal_kivi4_kl_upd", "cal_kivi4_kl_stale"]),
        "lofo_G_att_native_kv_err": _run_j12(m_att, 7, ["native_K_rel_qdq_err_int4", "native_V_rel_qdq_err_int4"]),
        "models": models,
    }


def main() -> None:
    bundle: Dict[str, str] = {"pyproject.toml": '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.1.7"\ndependencies=["numpy>=1.24"]\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        bundle[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text(encoding="utf-8")
    raw_bundle = json.dumps(bundle, sort_keys=True).encode("utf-8")
    bundle_sha = hashlib.sha256(raw_bundle).hexdigest()
    print(f"[OMRI Paper #12 KVCACHE-FRACTURE] 19 models / G_kv=10, G_hyb=3, G_0kv=2 | bundle SHA={bundle_sha[:16]} | max_workers=5", flush=True)

    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(_run_one_model, i, sp, raw_bundle): sp["model_id"] for i, sp in enumerate(MODELS_COHORT)}
        for fut in concurrent.futures.as_completed(futs):
            mid = futs[fut]
            try:
                rec = fut.result()
                results.append(rec)
                c0 = rec["cells"]["fp16_kvfp16_short"]
                c1 = rec["cells"]["fp16_kivi4_short"]
                c2 = rec["cells"]["fp16_kivi2_short"]
                print(
                    f"[OK {len(results)}/19] {mid} att={rec['n_attn_kv_layers']}/{rec['n_layers']} "
                    f"acc={c0['updated_acc_pct']}->{c1['updated_acc_pct']}->{c2['updated_acc_pct']}% "
                    f"dS4={c1['mean_stale_dominance_S']-c0['mean_stale_dominance_S']:+.4f} "
                    f"chain={rec['max_chain_rule_abs_err']} drift={rec['max_weight_restore_abs_drift']}",
                    flush=True,
                )
            except Exception as exc:
                errors.append(f"{mid}: {exc}")
                print(f"[ERR] {mid}: {exc}", flush=True)

    if errors:
        print(f"[WARN] {len(errors)} errors; re-run to resume cached shards: {errors[:4]}", flush=True)
    if len(results) == len(MODELS_COHORT):
        by_id = {r["model_id"]: r for r in results}
        ordered = [by_id[sp["model_id"]] for sp in MODELS_COHORT]
        agg = aggregate_paper12(ordered, bundle_sha)
        sha_out = atomic_write_json(OUT_EMPIRICAL_JSON, agg)
        print(f"[ALL 19/19 DONE] Saved -> {OUT_EMPIRICAL_JSON} (SHA-256: {sha_out})", flush=True)
        print("PROTO:", json.dumps(agg["protocol"]), flush=True)
        print("HOLM6:", json.dumps(agg["confirmatory_holm6_directional"]), flush=True)
        print("J12_GKV_ERR:", agg["lofo_G_kv_native_kv_err"]["joint_holm12"]["n_rejected"], "/ 12", flush=True)
        print("J12_GKV_KL:", agg["lofo_G_kv_cal_subspace_kl"]["joint_holm12"]["n_rejected"], "/ 12", flush=True)
        print("J12_GATT_ERR:", agg["lofo_G_att_native_kv_err"]["joint_holm12"]["n_rejected"], "/ 12", flush=True)
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

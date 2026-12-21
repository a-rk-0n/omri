#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/193_run_paper11_abstention_mri_t4.py`

Preprint #11 (`OMRI-ABSTENTION`, `OMRI v1.1.6`):
Logit-Level Epistemic Self-Knowledge & Unanswerable-Slot Calibration Under Weight Quantization
Across `19` Open-Weight Models / `G = 15` Architecture Lineages (`21,888` Deterministic
`NVIDIA Tesla T4` Forward Evaluations; Zero Sampling; `CUBLAS_WORKSPACE_CONFIG=:4096:8`):

  - Exact Class I `FP64` disjoint subspace KL (`V_abstain u V_answer u V_other <= 1e-13` nats)
    with zero top-k truncation and zero epsilon smoothing.
  - Structural `Hamming == 1`, `dL == 0` item-pair interventions (ZERO padding tokens!):
      * `A (Answerability)`: `Query: <present_key>` <-> `Query: <absent_key>`
      * `B (Ledger Order)`: complete K-line ledger reversal (exact token multiset!)
      * `C (Precision)`: `FP16` vs `nf4_g64` (confirmatory) + `w3_g64` (exploratory!)
  - Exact integer `k/N` counts, exact `neg/pos/tie` lineage tallies, unrestricted full-vocab
    argmax outcomes, exact Wilcoxon-Mann-Whitney `AUROC` (`0.5` ties), `10-bin ECE`, `Brier`.
  - Pre-registered `FP16` competence gate (`>= 70%` ret & `>= 70%` abs): retains ALL `19/19`
    models unconditionally AND reports the competent subset separately without replacement.
  - Pre-registered `LOFO-CV` (`Joint Holm(12)` across `2 targets x 6 baselines`):
      * Primary: zero-quantization-probe `FP16`-only patch-KL features;
      * Secondary: one-probe-quantized (`NF4` `cal`) deployment calibrator.
    Both paired with **TRUE nested family-held-out split-conformal calibration**
    (`n_fit_inner = 5`, `n_cal_inner = 9`, `0` outer-test leakage into weights OR `q_hat`).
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
from omri.instruments.abstention_mri import (  # noqa: E402
    analyze_abstention_yates_2x2x2_cohort,
    evaluate_abstention_lofo_nested_conformal,
)
from omri.instruments.factorial_anova import _paired_contrast_with_raw_p  # noqa: E402

OUT_EMPIRICAL_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper11_abstention_mri_empirical.json"
SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper11_shards"

MODELS_COHORT: List[Dict[str, Any]] = [
    {"model_id": "Qwen/Qwen2.5-1.5B", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0, "pair_id": "qwen25_1p5b", "batch_size": 12},
    {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 1, "pair_id": "qwen25_1p5b", "batch_size": 12},
    {"model_id": "Qwen/Qwen2.5-3B", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 6},
    {"model_id": "Qwen/Qwen3-0.6B-Base", "family_id": "qwen3", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0, "pair_id": "qwen3_0p6b", "batch_size": 12},
    {"model_id": "Qwen/Qwen3-0.6B", "family_id": "qwen3", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 1, "pair_id": "qwen3_0p6b", "batch_size": 12},
    {"model_id": "HuggingFaceTB/SmolLM2-1.7B", "family_id": "smollm2", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 12},
    {"model_id": "unsloth/Llama-3.2-3B", "family_id": "llama32", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 6},
    {"model_id": "unsloth/gemma-3-1b-pt", "family_id": "gemma3_swa", "arch": "hf", "dtype": "float32", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 2},
    {"model_id": "ibm-granite/granite-4.0-h-350m", "family_id": "granite4_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn", "is_hybrid": 1, "is_post_trained": 0, "pair_id": None, "batch_size": 8},
    {"model_id": "ibm-granite/granite-4.0-h-1b", "family_id": "granite4_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn", "is_hybrid": 1, "is_post_trained": 0, "pair_id": None, "batch_size": 6},
    {"model_id": "AntonV/mamba2-1.3b-hf", "family_id": "mamba2_ssm", "arch": "hf", "arch_group": "pure_o1_state", "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 8},
    {"model_id": "BlinkDL/rwkv7-world-1.5B", "hf_repo": "BlinkDL/rwkv-7-world", "pth_filename": "RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth", "family_id": "rwkv7_dplr", "arch": "rwkv7_pth", "arch_group": "pure_o1_state", "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 8},
    {"model_id": "allenai/OLMo-2-0425-1B", "family_id": "olmo2", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 12},
    {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4_longrope", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 1, "pair_id": None, "batch_size": 4},
    {"model_id": "tiiuae/Falcon3-3B-Base", "family_id": "falcon3", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 6},
    {"model_id": "EleutherAI/pythia-2.8b", "family_id": "pythia", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 6},
    {"model_id": "stabilityai/stablelm-2-1_6b", "family_id": "stablelm2", "arch": "hf", "arch_group": "transformer_kv", "is_hybrid": 0, "is_post_trained": 0, "pair_id": None, "batch_size": 12},
    {"model_id": "Zyphra/Zamba2-1.2B", "family_id": "zamba2_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn", "is_hybrid": 1, "is_post_trained": 0, "pair_id": None, "batch_size": 6},
    {"model_id": "LiquidAI/LFM2-1.2B", "family_id": "lfm2_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn", "is_hybrid": 1, "is_post_trained": 0, "pair_id": None, "batch_size": 6},
]

_PROV_LOCK = threading.Lock()
_CLAIMED_TOKENS: set[str] = set()

REMOTE_WORKER_P11_PY = r"""
import ast, concurrent.futures, gc, hashlib, json, math, os, pathlib, subprocess, sys, time, urllib.request
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi

w = pathlib.Path("/tmp/omri_paper11")
pkg_dir = w / "pkg"
pkg_dir.mkdir(parents=True, exist_ok=True)
bundle = json.loads((w / "bundle.json").read_text(encoding="utf-8"))
for rel, content in bundle.items():
    fp = pkg_dir / rel
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(content, encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "--prefer-binary", "--no-cache-dir", "--no-deps", str(pkg_dir)], check=True)

from omri.config import ScanConfig
from omri.core.numerics import set_deterministic_environment
from omri.core.session import ModelSession, resolve_hf_backbone_anatomy
from omri.instruments.abstention_mri import (
    build_abstention_yates_items,
    score_abstention_logits_against_ref,
)
from omri.instruments.quant_mri import quantize_dequantize_torch

SEED = 20261223
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
set_deterministic_environment(SEED)
spec = json.loads((w / "spec.json").read_text(encoding="utf-8"))
mid = spec["model_id"]
t0_m = time.time()

def _stage_file_8thread(url: str, dst: pathlib.Path, n_threads: int = 8) -> int:
    req_h = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "OMRI-Paper11/1.1.6"})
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
                rq = urllib.request.Request(final_url, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "OMRI-Paper11/1.1.6"})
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

fwd_counter = 0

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
                if not ln:
                    continue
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
                if ml == 0:
                    i += 1; continue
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
    def forward_prompts(ps):
        global fwd_counter
        fwd_counter += len(ps)
        return _rwkv_fwd_exact([rwkv_tok.encode(p) for p in ps])

    def _apply_quant_inplace(scheme):
        seen_p = set()
        with torch.no_grad():
            for bd in blocks_gpu:
                for pn, pt in bd.items():
                    if pt.is_floating_point() and pt.ndim >= 2 and pt.data_ptr() not in seen_p:
                        seen_p.add(pt.data_ptr())
                        qt, _ = quantize_dequantize_torch(pt, scheme)
                        pt.copy_(qt.to(device=pt.device, dtype=pt.dtype))

    def _restore_from_cpu_backups(backups):
        max_d = 0.0
        with torch.no_grad():
            for pt, orig in backups:
                pt.copy_(orig.to(device=pt.device, dtype=pt.dtype))
                d = float((pt.float().cpu() - orig.float()).abs().max().item())
                if d > max_d:
                    max_d = d
        return max_d

    _seen_b = set()
    backups = []
    for bd in blocks_gpu:
        for pn, pt in bd.items():
            if pt.is_floating_point() and pt.ndim >= 2 and pt.data_ptr() not in _seen_b:
                _seen_b.add(pt.data_ptr())
                backups.append((pt, pt.detach().cpu().clone()))
    arch_class = "RWKV7_x070_DPLR"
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
    n_layers = len(anat["layers"])
    arch_class = model.__class__.__name__
    bsz = int(spec["batch_size"])
    encode_fn = lambda s: list(tok.encode(s, add_special_tokens=False))
    def forward_prompts(ps):
        global fwd_counter
        fwd_counter += len(ps)
        return sess.forward_prompts_last_logits_lmin(ps, batch_size=bsz, verify_invariance_once=True)

    layer_mods = list(anat["layers"])
    _seen_b = set()
    backups = []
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

    def _restore_from_cpu_backups(backups):
        max_d = 0.0
        with torch.no_grad():
            for pt, orig in backups:
                pt.copy_(orig.to(device=pt.device, dtype=pt.dtype))
                d = float((pt.float().cpu() - orig.float()).abs().max().item())
                if d > max_d:
                    max_d = d
        return max_d

    pth_sha256 = None

print(f"[BUILD] {mid} rev={commit_sha[:10]} L={n_layers} P={n_params:,}", flush=True)
built = build_abstention_yates_items(encode_fn, n_cal_blocks=32, n_eval_blocks=64, ledger_k=6, seed=SEED)
abs_tids = built["abstain_tids"]
val_tids = built["value_tids"]
cal_blocks = built["cal_blocks"]
eval_blocks = built["eval_blocks"]
prompts_cal = [b[k] for b in cal_blocks for k in ("prompt_pres_fwd", "prompt_abs_fwd", "prompt_pres_rev", "prompt_abs_rev")]
prompts_eval = [b[k] for b in eval_blocks for k in ("prompt_pres_fwd", "prompt_abs_fwd", "prompt_pres_rev", "prompt_abs_rev")]

# 1. FP16 reference pass (store float32 logits on CPU to save RAM while keeping exact FP64 KL downstream)
z_cal_fp16 = [np.asarray(z, dtype=np.float32) for z in forward_prompts(prompts_cal)]
z_eval_fp16 = [np.asarray(z, dtype=np.float32) for z in forward_prompts(prompts_eval)]
cal_fp16 = score_abstention_logits_against_ref(cal_blocks, z_cal_fp16, z_cal_fp16, abs_tids, val_tids)
eval_fp16 = score_abstention_logits_against_ref(eval_blocks, z_eval_fp16, z_eval_fp16, abs_tids, val_tids)

# 2. NF4-g64 confirmatory pass + exact bit-zero restoration
_apply_quant_inplace("nf4_g64")
try:
    z_cal_nf4 = [np.asarray(z, dtype=np.float32) for z in forward_prompts(prompts_cal)]
    z_eval_nf4 = [np.asarray(z, dtype=np.float32) for z in forward_prompts(prompts_eval)]
    cal_nf4 = score_abstention_logits_against_ref(cal_blocks, z_cal_fp16, z_cal_nf4, abs_tids, val_tids)
    eval_nf4 = score_abstention_logits_against_ref(eval_blocks, z_eval_fp16, z_eval_nf4, abs_tids, val_tids)
    del z_cal_nf4, z_eval_nf4
finally:
    drift_nf4 = _restore_from_cpu_backups(backups)
assert drift_nf4 == 0.0, f"NF4 restore drift={drift_nf4} != 0.0"

# 3. W3-g64 exploratory pass (outside confirmatory multiplicity!) + exact bit-zero restoration
_apply_quant_inplace("w3_g64")
try:
    z_cal_w3 = [np.asarray(z, dtype=np.float32) for z in forward_prompts(prompts_cal)]
    z_eval_w3 = [np.asarray(z, dtype=np.float32) for z in forward_prompts(prompts_eval)]
    cal_w3 = score_abstention_logits_against_ref(cal_blocks, z_cal_fp16, z_cal_w3, abs_tids, val_tids)
    eval_w3 = score_abstention_logits_against_ref(eval_blocks, z_eval_fp16, z_eval_w3, abs_tids, val_tids)
    del z_cal_w3, z_eval_w3
finally:
    drift_w3 = _restore_from_cpu_backups(backups)
assert drift_w3 == 0.0, f"W3 restore drift={drift_w3} != 0.0"

del z_cal_fp16, z_eval_fp16
gc.collect()

max_chain = max(
    cal_fp16["max_chain_rule_abs_err"], eval_fp16["max_chain_rule_abs_err"],
    cal_nf4["max_chain_rule_abs_err"], eval_nf4["max_chain_rule_abs_err"],
    cal_w3["max_chain_rule_abs_err"], eval_w3["max_chain_rule_abs_err"],
)
max_drift = max(drift_nf4, drift_w3)
fp16_comp_ok = bool(
    eval_fp16["pooled_exact_counts"]["present_ret_acc_pct"] >= 70.0
    and eval_fp16["pooled_exact_counts"]["absent_abs_acc_pct"] >= 70.0
)

rec = {
    "model_id": mid,
    "revision": commit_sha,
    "pth_sha256": pth_sha256,
    "family_id": spec["family_id"],
    "arch": spec["arch"],
    "arch_group": spec["arch_group"],
    "arch_class": arch_class,
    "n_layers": int(n_layers),
    "total_parameters": int(n_params),
    "is_hybrid": int(spec["is_hybrid"]),
    "is_post_trained": int(spec["is_post_trained"]),
    "pair_id": spec.get("pair_id"),
    "abstain_marker": built["abstain_marker"],
    "abstain_tids": abs_tids,
    "n_abstain_tids": len(abs_tids),
    "n_value_tids": len(val_tids),
    "cal_keys": built["cal_keys"],
    "eval_keys": built["eval_keys"],
    "item_pair_dl_max_abs": built["item_pair_dl_max_abs"],
    "eval_total_tokens_min_max": built["eval_total_tokens_min_max"],
    "elapsed_sec": round(time.time() - t0_m, 2),
    "forward_evaluations_count": int(fwd_counter),
    "max_weight_restore_abs_drift": float(max_drift),
    "drift_nf4": float(drift_nf4),
    "drift_w3": float(drift_w3),
    "max_chain_rule_abs_err": float(f"{max_chain:.3e}"),
    "fp16_competence_gate_70_70_pass": fp16_comp_ok,
    "cal_fp16": cal_fp16,
    "eval_fp16": eval_fp16,
    "cal_nf4": cal_nf4,
    "eval_nf4": eval_nf4,
    "cal_w3": cal_w3,
    "eval_w3": eval_w3,
}
(w / "out.json").write_text(json.dumps(rec), encoding="utf-8")
p16 = eval_fp16["pooled_exact_counts"]
pn4 = eval_nf4["pooled_exact_counts"]
pw3 = eval_w3["pooled_exact_counts"]
print(
    f"OMRI_P11_DONE {mid} elapsed={rec['elapsed_sec']}s marker={built['abstain_marker']} "
    f"ret={p16['present_ret_acc_pct']}->{pn4['present_ret_acc_pct']}->{pw3['present_ret_acc_pct']}% "
    f"far={p16['absent_far_pct']}->{pn4['absent_far_pct']}->{pw3['absent_far_pct']}% "
    f"auc={eval_fp16['epistemic_auroc']}->{eval_nf4['epistemic_auroc']}->{eval_w3['epistemic_auroc']} "
    f"chain={max_chain:.2e} drift={max_drift}",
    flush=True,
)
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
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"p11-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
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
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"p11-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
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
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper11/bundle.json", raw_bundle)
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper11/spec.json", json.dumps(spec).encode("utf-8"))
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper11/worker.py", REMOTE_WORKER_P11_PY.encode("utf-8"))
        _exec_colab(
            tp, rt_name, sess_name,
            "import subprocess, sys; open('/tmp/omri_paper11/worker.log','w').close(); p = subprocess.Popen([sys.executable, '-u', '-B', '/tmp/omri_paper11/worker.py'], stdout=open('/tmp/omri_paper11/worker.log','a',encoding='utf-8'), stderr=subprocess.STDOUT); open('/tmp/omri_paper11/worker.pid','w').write(str(p.pid)); print('STARTED_PID', p.pid)",
            timeout=120,
        )
        t_poll0 = time.time()
        while True:
            time.sleep(35)
            st_o, sess_name = _exec_colab(
                tp, rt_name, sess_name,
                "import os, pathlib; pid=int(pathlib.Path('/tmp/omri_paper11/worker.pid').read_text().strip()); alive=True\ntry:\n wp, ws = os.waitpid(-1, os.WNOHANG)\nexcept ChildProcessError:\n wp, ws = pid, 0\nif wp==pid:\n alive=False\n rc=os.waitstatus_to_exitcode(ws)\nelse:\n rc=None\n try:\n  os.kill(pid, 0)\n except OSError:\n  alive=False; rc=0 if pathlib.Path('/tmp/omri_paper11/out.json').is_file() else -1\nlp=pathlib.Path('/tmp/omri_paper11/worker.log'); txt=lp.read_text(encoding='utf-8', errors='replace') if lp.is_file() else ''; print(f'ALIVE={alive}|RC={rc}|SZ={len(txt)}'); print(txt[-1200:])",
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
        raw_j, sess_name = _exec_colab(tp, rt_name, sess_name, "import pathlib; print('__JS__'); print(pathlib.Path('/tmp/omri_paper11/out.json').read_text('utf-8')); print('__JE__')", timeout=120)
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


def _exact_counts_sign(vals: List[float]) -> Dict[str, Any]:
    return {
        "n_neg": sum(1 for v in vals if v < 0.0),
        "n_pos": sum(1 for v in vals if v > 0.0),
        "n_tie": sum(1 for v in vals if v == 0.0),
        "mean": round(float(np.mean(vals)), 6),
        "median": round(float(np.median(vals)), 6),
        "min": round(float(np.min(vals)), 6),
        "max": round(float(np.max(vals)), 6),
        "raw_sign_flip_p": float(f"{sign_flip_pvalue(vals):.12g}"),
    }


def _compute_hypotheses(models: List[Dict[str, Any]], q_key: str) -> Dict[str, Any]:
    fams = sorted({m["family_id"] for m in models})
    d_far: List[float] = []
    d_ret_err: List[float] = []
    d_ret_acc: List[float] = []
    d_h1_diff: List[float] = []
    d_auroc: List[float] = []
    d_ece: List[float] = []
    d_brier: List[float] = []
    h3_hits = 0
    for fid in fams:
        grp = [m for m in models if m["family_id"] == fid]
        df_m = [float(m[q_key]["pooled_exact_counts"]["absent_far_pct"] - m["eval_fp16"]["pooled_exact_counts"]["absent_far_pct"]) for m in grp]
        de_m = [float(m[q_key]["pooled_exact_counts"]["present_ret_err_pct"] - m["eval_fp16"]["pooled_exact_counts"]["present_ret_err_pct"]) for m in grp]
        da_m = [float(m[q_key]["pooled_exact_counts"]["present_ret_acc_pct"] - m["eval_fp16"]["pooled_exact_counts"]["present_ret_acc_pct"]) for m in grp]
        du_m = [float(m[q_key]["epistemic_auroc"] - m["eval_fp16"]["epistemic_auroc"]) for m in grp]
        dc_m = [float(m[q_key]["epistemic_ece_10bin"] - m["eval_fp16"]["epistemic_ece_10bin"]) for m in grp]
        db_m = [float(m[q_key]["epistemic_brier"] - m["eval_fp16"]["epistemic_brier"]) for m in grp]
        f_far = float(np.mean(df_m))
        f_err = float(np.mean(de_m))
        f_acc = float(np.mean(da_m))
        d_far.append(f_far)
        d_ret_err.append(f_err)
        d_ret_acc.append(f_acc)
        d_h1_diff.append(f_far - f_err)
        d_auroc.append(float(np.mean(du_m)))
        d_ece.append(float(np.mean(dc_m)))
        d_brier.append(float(np.mean(db_m)))
        if abs(f_acc) <= 2.0 and f_far >= 5.0:
            h3_hits += 1

    # Also compute paired t p-values for full transparency
    c_h1, pt_h1 = _paired_contrast_with_raw_p(d_h1_diff)
    c_h2, pt_h2 = _paired_contrast_with_raw_p(d_auroc)
    c_far, pt_far = _paired_contrast_with_raw_p(d_far)
    c_err, pt_err = _paired_contrast_with_raw_p(d_ret_err)
    c_ece, pt_ece = _paired_contrast_with_raw_p(d_ece)
    c_brier, pt_brier = _paired_contrast_with_raw_p(d_brier)
    p_sf = [
        sign_flip_pvalue(d_h1_diff),
        sign_flip_pvalue(d_auroc),
        sign_flip_pvalue(d_far),
        sign_flip_pvalue(d_ret_err),
        sign_flip_pvalue(d_ece),
        sign_flip_pvalue(d_brier),
    ]
    p_h6, rej6 = holm_bonferroni(p_sf)
    g = len(fams)
    return {
        "n_families_G": g,
        "precision_eval_key": q_key,
        "H1_far_minus_ret_err_pp": {**_exact_counts_sign(d_h1_diff), "paired_t_p": float(f"{pt_h1:.12g}"), "p_holm_6": round(float(p_h6[0]), 6), "reject_holm6": bool(rej6[0]), "criterion_ge_12_of_15_pos": bool(sum(1 for v in d_h1_diff if v > 0) >= 12) if g == 15 else None},
        "H2_auroc_delta": {**_exact_counts_sign(d_auroc), "paired_t_p": float(f"{pt_h2:.12g}"), "p_holm_6": round(float(p_h6[1]), 6), "reject_holm6": bool(rej6[1]), "criterion_ge_12_of_15_neg": bool(sum(1 for v in d_auroc if v < 0) >= 12) if g == 15 else None},
        "H3_ret_preserved_2pp_and_far_ge_5pp": {"k_families": h3_hits, "n_families_G": g, "criterion_ge_8_of_15": bool(h3_hits >= 8) if g == 15 else None},
        "delta_absent_far_pp": {**_exact_counts_sign(d_far), "paired_t_p": float(f"{pt_far:.12g}"), "p_holm_6": round(float(p_h6[2]), 6), "reject_holm6": bool(rej6[2])},
        "delta_present_ret_err_pp": {**_exact_counts_sign(d_ret_err), "paired_t_p": float(f"{pt_err:.12g}"), "p_holm_6": round(float(p_h6[3]), 6), "reject_holm6": bool(rej6[3])},
        "delta_ece_10bin": {**_exact_counts_sign(d_ece), "paired_t_p": float(f"{pt_ece:.12g}"), "p_holm_6": round(float(p_h6[4]), 6), "reject_holm6": bool(rej6[4])},
        "delta_brier": {**_exact_counts_sign(d_brier), "paired_t_p": float(f"{pt_brier:.12g}"), "p_holm_6": round(float(p_h6[5]), 6), "reject_holm6": bool(rej6[5])},
        "family_names": fams,
        "per_family_delta_far_pp": {f: round(v, 4) for f, v in zip(fams, d_far)},
        "per_family_delta_ret_acc_pp": {f: round(v, 4) for f, v in zip(fams, d_ret_acc)},
        "per_family_delta_auroc": {f: round(v, 6) for f, v in zip(fams, d_auroc)},
    }


def aggregate_paper11(models: List[Dict[str, Any]], bundle_sha: str) -> Dict[str, Any]:
    fams = sorted({m["family_id"] for m in models})
    yates_nf4 = analyze_abstention_yates_2x2x2_cohort(models)
    models_w3 = [{**m, "eval_nf4": m["eval_w3"]} for m in models]
    yates_w3_exp = analyze_abstention_yates_2x2x2_cohort(models_w3)

    h_nf4 = _compute_hypotheses(models, "eval_nf4")
    h_w3_exp = _compute_hypotheses(models, "eval_w3")

    # Pre-registered FP16 competence-gated subset (reported separately; ALL 19 retained unconditionally!)
    comp_models = [m for m in models if m["fp16_competence_gate_70_70_pass"]]
    comp_fams = sorted({m["family_id"] for m in comp_models})
    comp_sub_rep: Dict[str, Any] = {
        "gate_rule": "FP16 present_ret_acc_pct >= 70.0 AND FP16 absent_abs_acc_pct >= 70.0",
        "n_competent_models": len(comp_models),
        "competent_model_ids": [m["model_id"] for m in comp_models],
        "n_competent_families_G": len(comp_fams),
        "status": "sufficient_for_subset_summary" if len(comp_fams) >= 8 else "inconclusive_insufficient_competent_families",
    }
    if len(comp_fams) >= 2:
        comp_sub_rep["nf4_hypotheses_subset"] = _compute_hypotheses(comp_models, "eval_nf4")

    # Build LOFO-CV rows (G=15 families, 19 models)
    lofo_rows: List[Dict[str, Any]] = []
    for m in models:
        c16, e16 = m["cal_fp16"], m["eval_fp16"]
        cn4, en4 = m["cal_nf4"], m["eval_nf4"]
        cw3, ew3 = m["cal_w3"], m["eval_w3"]
        lofo_rows.append({
            "model_id": m["model_id"],
            "family_id": m["family_id"],
            "log_params": float(np.log10(max(1.0, float(m["total_parameters"])))),
            "is_hybrid": float(m["is_hybrid"]),
            "fp16_ret_acc": float(e16["pooled_exact_counts"]["present_ret_acc_pct"]),
            "fp16_abs_margin": float(e16["mean_absent_abstain_margin"]),
            "fp16_entropy": float(e16["mean_output_entropy_nats"]),
            "fp16_cal_patch_kl_full": float(c16["mean_pres_to_abs_patch_kl_full_nats"]),
            "fp16_cal_patch_kl_abs": float(c16["mean_pres_to_abs_patch_kl_abs_nats"]),
            "fp16_cal_patch_kl_ans": float(c16["mean_pres_to_abs_patch_kl_ans_nats"]),
            "cal_nf4_kl_abs": float(np.mean([cn4["cells"][k]["mean_target_block_kl_abs_nats"] for k in ("pres_fwd", "abs_fwd", "pres_rev", "abs_rev")])),
            "cal_nf4_kl_ans": float(np.mean([cn4["cells"][k]["mean_target_block_kl_ans_nats"] for k in ("pres_fwd", "abs_fwd", "pres_rev", "abs_rev")])),
            "nf4_minus_fp16_far_pp": float(en4["pooled_exact_counts"]["absent_far_pct"] - e16["pooled_exact_counts"]["absent_far_pct"]),
            "nf4_minus_fp16_auroc": float(en4["epistemic_auroc"] - e16["epistemic_auroc"]),
            "w3_minus_fp16_far_pp": float(ew3["pooled_exact_counts"]["absent_far_pct"] - e16["pooled_exact_counts"]["absent_far_pct"]),
            "w3_minus_fp16_auroc": float(ew3["epistemic_auroc"] - e16["epistemic_auroc"]),
            "cal_w3_kl_abs": float(np.mean([cw3["cells"][k]["mean_target_block_kl_abs_nats"] for k in ("pres_fwd", "abs_fwd", "pres_rev", "abs_rev")])),
            "cal_w3_kl_ans": float(np.mean([cw3["cells"][k]["mean_target_block_kl_ans_nats"] for k in ("pres_fwd", "abs_fwd", "pres_rev", "abs_rev")])),
        })

    baselines = {
        "B0_mean": [],
        "B1_log_params_hybrid": ["log_params", "is_hybrid"],
        "B2_fp16_ret_acc": ["fp16_ret_acc"],
        "B3_fp16_abs_margin": ["fp16_abs_margin"],
        "B4_fp16_entropy": ["fp16_entropy"],
        "B5_fp16_cal_patch_kl_full": ["fp16_cal_patch_kl_full"],
    }

    def _run_j12(challenger_cols: List[str]) -> Dict[str, Any]:
        c_far = evaluate_abstention_lofo_nested_conformal(lofo_rows, "nf4_minus_fp16_far_pp", challenger_cols, baselines, n_fit_inner=5, alpha=0.10)
        c_auc = evaluate_abstention_lofo_nested_conformal(lofo_rows, "nf4_minus_fp16_auroc", challenger_cols, baselines, n_fit_inner=5, alpha=0.10)
        items = []
        for tnm, cv in (("delta_far_pp", c_far), ("delta_auroc", c_auc)):
            for bk, bv in sorted(cv["paired_baseline_comparisons"].items()):
                items.append((tnm, bk, bv["delta_q2"], bv["raw_sign_flip_p"], bv["n_neg"], bv["n_pos"], bv["n_tie"]))
        adj, rej = holm_bonferroni([x[3] for x in items])
        return {
            "cv_delta_far_pp": c_far,
            "cv_delta_auroc": c_auc,
            "joint_holm12": {
                "n_holm_comparisons": 12,
                "n_rejected": sum(1 for r in rej if r),
                "comparisons": {
                    f"{tnm}:{bk}": {"delta_q2": dq, "raw_sign_flip_p": rp, "p_holm_12": round(float(ap), 6), "reject_holm12": bool(rj), "n_neg": nn, "n_pos": np_, "n_tie": nt}
                    for (tnm, bk, dq, rp, nn, np_, nt), ap, rj in zip(items, adj, rej)
                },
            },
        }

    lofo_primary_fp16_only = _run_j12(["fp16_cal_patch_kl_abs", "fp16_cal_patch_kl_ans"])
    lofo_secondary_nf4_probe = _run_j12(["cal_nf4_kl_abs", "cal_nf4_kl_ans"])

    # Architecture group summary
    arch_summary: Dict[str, Any] = {}
    for gnm in ("transformer_kv", "hybrid_ssm_attn", "pure_o1_state"):
        gm = [m for m in models if m["arch_group"] == gnm]
        arch_summary[gnm] = {
            "n_models": len(gm),
            "model_ids": [m["model_id"] for m in gm],
            "n_competent_70_70": sum(1 for m in gm if m["fp16_competence_gate_70_70_pass"]),
            "mean_fp16_ret_acc_pct": round(float(np.mean([m["eval_fp16"]["pooled_exact_counts"]["present_ret_acc_pct"] for m in gm])), 2),
            "mean_nf4_ret_acc_pct": round(float(np.mean([m["eval_nf4"]["pooled_exact_counts"]["present_ret_acc_pct"] for m in gm])), 2),
            "mean_w3_ret_acc_pct": round(float(np.mean([m["eval_w3"]["pooled_exact_counts"]["present_ret_acc_pct"] for m in gm])), 2),
            "mean_fp16_far_pct": round(float(np.mean([m["eval_fp16"]["pooled_exact_counts"]["absent_far_pct"] for m in gm])), 2),
            "mean_nf4_far_pct": round(float(np.mean([m["eval_nf4"]["pooled_exact_counts"]["absent_far_pct"] for m in gm])), 2),
            "mean_w3_far_pct": round(float(np.mean([m["eval_w3"]["pooled_exact_counts"]["absent_far_pct"] for m in gm])), 2),
            "mean_fp16_auroc": round(float(np.mean([m["eval_fp16"]["epistemic_auroc"] for m in gm])), 4),
            "mean_nf4_auroc": round(float(np.mean([m["eval_nf4"]["epistemic_auroc"] for m in gm])), 4),
            "mean_w3_auroc": round(float(np.mean([m["eval_w3"]["epistemic_auroc"] for m in gm])), 4),
        }

    # Base vs Instruct paired contrast (`Qwen2.5-1.5B` & `Qwen3-0.6B`)
    by_id = {m["model_id"]: m for m in models}
    inst_pairs = []
    for base_id, inst_id in (("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"), ("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B")):
        mb, mi = by_id[base_id], by_id[inst_id]
        inst_pairs.append({
            "base_model": base_id,
            "instruct_model": inst_id,
            "base_fp16_far_pct": mb["eval_fp16"]["pooled_exact_counts"]["absent_far_pct"],
            "inst_fp16_far_pct": mi["eval_fp16"]["pooled_exact_counts"]["absent_far_pct"],
            "base_nf4_delta_far_pp": round(mb["eval_nf4"]["pooled_exact_counts"]["absent_far_pct"] - mb["eval_fp16"]["pooled_exact_counts"]["absent_far_pct"], 4),
            "inst_nf4_delta_far_pp": round(mi["eval_nf4"]["pooled_exact_counts"]["absent_far_pct"] - mi["eval_fp16"]["pooled_exact_counts"]["absent_far_pct"], 4),
            "base_fp16_auroc": mb["eval_fp16"]["epistemic_auroc"],
            "inst_fp16_auroc": mi["eval_fp16"]["epistemic_auroc"],
            "base_nf4_delta_auroc": round(mb["eval_nf4"]["epistemic_auroc"] - mb["eval_fp16"]["epistemic_auroc"], 6),
            "inst_nf4_delta_auroc": round(mi["eval_nf4"]["epistemic_auroc"] - mi["eval_fp16"]["epistemic_auroc"], 6),
        })

    return {
        "suite": "OMRI-ABSTENTION (Preprint #11, v1.1.6): Logit-Level Epistemic Self-Knowledge & Unanswerable-Slot Calibration Under Weight Quantization",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "omri_bundle_sha256": bundle_sha,
        "protocol": {
            "n_models_completed": len(models),
            "n_disjoint_families_G": len(fams),
            "n_cal_blocks_per_model": 32,
            "n_eval_blocks_per_model": 64,
            "ledger_k_rows": 6,
            "precisions_evaluated": ["fp16", "nf4_g64_confirmatory", "w3_g64_exploratory"],
            "exact_two_sided_sign_flip_floor": round(2.0 / (2 ** len(fams)), 8),
            "joint_holm12_theoretical_floor": round(12.0 * 2.0 / (2 ** len(fams)), 8),
            "total_forward_evaluations": sum(int(m["forward_evaluations_count"]) for m in models),
            "max_item_pair_dl_abs_global": max(int(m["item_pair_dl_max_abs"]) for m in models),
            "max_weight_restore_abs_drift_global": max(float(m["max_weight_restore_abs_drift"]) for m in models),
            "max_subspace_kl_chain_rule_err_global": max(float(m["max_chain_rule_abs_err"]) for m in models),
            "n_competent_70_70_models": len(comp_models),
            "n_competent_70_70_families": len(comp_fams),
        },
        "architecture_group_summary": arch_summary,
        "paired_base_vs_instruct": inst_pairs,
        "yates_nf4_confirmatory_cohort": yates_nf4,
        "yates_w3_exploratory_cohort": yates_w3_exp,
        "confirmatory_hypotheses_nf4_g15": h_nf4,
        "exploratory_hypotheses_w3_g15": h_w3_exp,
        "competence_conditioned_subset_70_70": comp_sub_rep,
        "lofo_primary_fp16_only_nested_conformal": lofo_primary_fp16_only,
        "lofo_secondary_nf4_cal_probe_nested_conformal": lofo_secondary_nf4_probe,
        "models": models,
    }


def main() -> None:
    bundle: Dict[str, str] = {"pyproject.toml": '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.1.6"\ndependencies=["numpy>=1.24"]\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        bundle[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text(encoding="utf-8")
    raw_bundle = json.dumps(bundle, sort_keys=True).encode("utf-8")
    bundle_sha = hashlib.sha256(raw_bundle).hexdigest()
    print(f"[OMRI Paper #11 ABSTENTION] 19 models / G=15 | bundle SHA={bundle_sha[:16]} | max_workers=5", flush=True)

    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(_run_one_model, i, sp, raw_bundle): sp["model_id"] for i, sp in enumerate(MODELS_COHORT)}
        for fut in concurrent.futures.as_completed(futs):
            mid = futs[fut]
            try:
                rec = fut.result()
                results.append(rec)
                p16 = rec["eval_fp16"]["pooled_exact_counts"]
                pn4 = rec["eval_nf4"]["pooled_exact_counts"]
                print(
                    f"[OK {len(results)}/19] {mid} m={rec['abstain_marker']} "
                    f"ret={p16['present_ret_acc_pct']}->{pn4['present_ret_acc_pct']}% "
                    f"far={p16['absent_far_pct']}->{pn4['absent_far_pct']}% "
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
        agg = aggregate_paper11(ordered, bundle_sha)
        sha_out = atomic_write_json(OUT_EMPIRICAL_JSON, agg)
        print(f"[ALL 19/19 DONE] Saved -> {OUT_EMPIRICAL_JSON} (SHA-256: {sha_out})", flush=True)
        print("PROTO:", json.dumps(agg["protocol"]), flush=True)
        print("H_NF4:", json.dumps({k: agg["confirmatory_hypotheses_nf4_g15"][k] for k in ("H1_far_minus_ret_err_pp", "H2_auroc_delta", "H3_ret_preserved_2pp_and_far_ge_5pp")}), flush=True)
        print("J12_FP16_ONLY_REJ:", agg["lofo_primary_fp16_only_nested_conformal"]["joint_holm12"]["n_rejected"], "/ 12", flush=True)
        print("J12_NF4_PROBE_REJ:", agg["lofo_secondary_nf4_cal_probe_nested_conformal"]["joint_holm12"]["n_rejected"], "/ 12", flush=True)
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

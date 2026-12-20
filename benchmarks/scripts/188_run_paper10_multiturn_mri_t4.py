#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/188_run_paper10_multiturn_mri_t4.py`

Preprint #10 (`OMRI-MULTITURN`, `OMRI v1.1.5`):
Causal Tomography of Dialogue-State Revision, Stale-Turn Echo & System-Anchor Decay
Across `19` Open-Weight Models / `G = 15` Architecture Lineages (`18,240+` Deterministic
`NVIDIA Tesla T4` Forward Evaluations; Zero Sampling; `CUBLAS_WORKSPACE_CONFIG=:4096:8`):

  - Exact Class I `FP64` disjoint subspace KL (`V_stale u V_updated u V_other <= 1e-13` nats)
    and dual `Hamming == 1` patches (`Y -> Z` update revision & `X -> X'` stale echo).
  - Exact `0.000%` within-tokenizer geometry spread across all `8` Yates `2^3` cells
    (`A: Revision Semantics x B: Interference x C: Latest-Overrides Anchor`) for
    `total_tokens`, `stale_to_query_lag`, and `update_to_query_lag`.
  - Positive-control `uncontested_1slot_binding` competence check + fixed-length
    `short_lag` vs `long_lag` sweep comparing full-KV Transformers vs Hybrids vs
    Pure SSM (`Mamba-2`) vs `O(1)` Matrix-Recurrent (`RWKV-7`).
  - `Module B`: `FP16` vs `nf4_g64` (validated in Preprint #9 vs packed CUDA `NF4`,
    `rho_acc = 0.9216`, `rho_KL = 0.7007`) testing whether quantization amplifies
    stale-turn echo (`S`) before eroding uncontested binding!
  - Zero-leakage `LOFO-CV` (`Yates-152` & `All-304` `FP16+NF4`) vs `B0..B5` under `Joint Holm(12)`.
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
from omri.instruments.factorial_anova import _paired_contrast_with_raw_p  # noqa: E402
from omri.instruments.multiturn_mri import (  # noqa: E402
    analyze_multiturn_yates_2x2x2_cohort,
    evaluate_multiturn_lomo_lofo_cv,
)
from omri.instruments.rag_kag_mri import YATES_8_CODES  # noqa: E402

OUT_EMPIRICAL_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper10_multiturn_mri_empirical.json"
SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper10_shards"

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

REMOTE_WORKER_P10_PY = r"""
import ast, concurrent.futures, gc, hashlib, json, math, os, pathlib, subprocess, sys, time, urllib.request
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi

w = pathlib.Path("/tmp/omri_paper10")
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
from omri.instruments.multiturn_mri import (
    build_multiturn_yates_and_controls,
    evaluate_multiturn_cell,
    evaluate_multiturn_competence,
)
from omri.instruments.quant_mri import quantize_dequantize_torch
from omri.instruments.rag_kag_mri import YATES_8_CODES

SEED = 20261222
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
set_deterministic_environment(SEED)
spec = json.loads((w / "spec.json").read_text(encoding="utf-8"))
mid = spec["model_id"]
t0_m = time.time()

def _stage_file_8thread(url: str, dst: pathlib.Path, n_threads: int = 8) -> int:
    req_h = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "OMRI-Paper10/1.1.5"})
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
                rq = urllib.request.Request(final_url, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "OMRI-Paper10/1.1.5"})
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

    def _apply_nf4_inplace():
        seen_p = set()
        with torch.no_grad():
            for li, bd in enumerate(blocks_gpu):
                for pn, pt in bd.items():
                    if pt.is_floating_point() and pt.ndim >= 2 and pt.data_ptr() not in seen_p:
                        seen_p.add(pt.data_ptr())
                        qt, _ = quantize_dequantize_torch(pt, "nf4_g64")
                        pt.copy_(qt.to(device=pt.device, dtype=pt.dtype))

    def _restore_from_cpu_backups(backups):
        max_d = 0.0
        with torch.no_grad():
            for pt, orig in backups:
                pt.copy_(orig.to(device=pt.device, dtype=pt.dtype))
                d = float((pt.float().cpu() - orig.float()).abs().max().item())
                if d > max_d: max_d = d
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

    def _apply_nf4_inplace():
        seen_p = set()
        with torch.no_grad():
            for lm in layer_mods:
                for pn, pt in lm.named_parameters():
                    if pt.is_floating_point() and pt.ndim >= 2 and pt.data_ptr() not in seen_p:
                        seen_p.add(pt.data_ptr())
                        qt, _ = quantize_dequantize_torch(pt, "nf4_g64")
                        pt.copy_(qt.to(device=pt.device, dtype=pt.dtype))

    def _restore_from_cpu_backups(backups):
        max_d = 0.0
        with torch.no_grad():
            for pt, orig in backups:
                pt.copy_(orig.to(device=pt.device, dtype=pt.dtype))
                d = float((pt.float().cpu() - orig.float()).abs().max().item())
                if d > max_d: max_d = d
        return max_d

    pth_sha256 = None

print(f"[BUILD] {mid} rev={commit_sha[:10]} L={n_layers} P={n_params:,}", flush=True)
bundle_p = build_multiturn_yates_and_controls(encode_fn, n_cal_per_cell=12, n_eval_per_cell=12, seed=SEED)
c_tids = bundle_p["candidate_tids"]

# 1. FP16 full pass (cal + eval Yates + competence + lag sweep)
yates_cal_fp16, yates_eval_fp16 = {}, {}
max_chain = 0.0
for code in YATES_8_CODES:
    rc = evaluate_multiturn_cell(forward_prompts, bundle_p["yates_cells"][code]["cal"], c_tids)
    re_ = evaluate_multiturn_cell(forward_prompts, bundle_p["yates_cells"][code]["eval"], c_tids)
    yates_cal_fp16[code] = rc
    yates_eval_fp16[code] = re_
    max_chain = max(max_chain, rc["max_chain_rule_abs_err"], re_["max_chain_rule_abs_err"])

comp_fp16 = evaluate_multiturn_competence(forward_prompts, bundle_p["competence_control"], c_tids)
lag_fp16 = {k: evaluate_multiturn_cell(forward_prompts, v, c_tids) for k, v in bundle_p["lag_sweep"].items()}
for lv in lag_fp16.values():
    max_chain = max(max_chain, lv["max_chain_rule_abs_err"])

# 2. NF4-g64 precision pass (eval Yates + competence + lag sweep) + exact restore verification
_apply_nf4_inplace()
yates_eval_nf4 = {}
for code in YATES_8_CODES:
    rn = evaluate_multiturn_cell(forward_prompts, bundle_p["yates_cells"][code]["eval"], c_tids)
    yates_eval_nf4[code] = rn
    max_chain = max(max_chain, rn["max_chain_rule_abs_err"])
comp_nf4 = evaluate_multiturn_competence(forward_prompts, bundle_p["competence_control"], c_tids)
lag_nf4 = {k: evaluate_multiturn_cell(forward_prompts, v, c_tids) for k, v in bundle_p["lag_sweep"].items()}
for lv in lag_nf4.values():
    max_chain = max(max_chain, lv["max_chain_rule_abs_err"])
max_drift = _restore_from_cpu_backups(backups)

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
    "n_candidate_values": len(bundle_p["candidate_values"]),
    "pad_unit": bundle_p["pad_unit"],
    "geometry_invariance_audit": bundle_p["geometry_invariance_audit"],
    "elapsed_sec": round(time.time() - t0_m, 2),
    "forward_evaluations_count": int(fwd_counter),
    "max_weight_restore_abs_drift": float(max_drift),
    "subspace_kl_chain_rule_max_abs_err": float(f"{max_chain:.3e}"),
    "competence_control_fp16": comp_fp16,
    "competence_control_nf4": comp_nf4,
    "yates_cal_cells": yates_cal_fp16,
    "yates_eval_cells": yates_eval_fp16,
    "yates_eval_cells_nf4": yates_eval_nf4,
    "lag_sweep_eval": lag_fp16,
    "lag_sweep_eval_nf4": lag_nf4,
}
(w / "out.json").write_text(json.dumps(rec), encoding="utf-8")
print(f"OMRI_P10_DONE {mid} elapsed={rec['elapsed_sec']}s comp={comp_fp16['accuracy_pct']}%->{comp_nf4['accuracy_pct']}% chain={max_chain:.2e} drift={max_drift}", flush=True)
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
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"p10-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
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
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"p10-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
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
    try:
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper10/bundle.json", raw_bundle)
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper10/spec.json", json.dumps(spec).encode("utf-8"))
        sess_name = _upload_bytes(tp, rt_name, sess_name, "/tmp/omri_paper10/worker.py", REMOTE_WORKER_P10_PY.encode("utf-8"))
        _exec_colab(
            tp, rt_name, sess_name,
            "import subprocess, sys; open('/tmp/omri_paper10/worker.log','w').close(); p = subprocess.Popen([sys.executable, '-u', '-B', '/tmp/omri_paper10/worker.py'], stdout=open('/tmp/omri_paper10/worker.log','a',encoding='utf-8'), stderr=subprocess.STDOUT); open('/tmp/omri_paper10/worker.pid','w').write(str(p.pid)); print('STARTED_PID', p.pid)",
            timeout=120,
        )
        t_poll0 = time.time()
        while True:
            time.sleep(25)
            st_o, sess_name = _exec_colab(
                tp, rt_name, sess_name,
                "import os, pathlib; pid=int(pathlib.Path('/tmp/omri_paper10/worker.pid').read_text().strip()); alive=True\ntry:\n wp, ws = os.waitpid(-1, os.WNOHANG)\nexcept ChildProcessError:\n wp, ws = pid, 0\nif wp==pid:\n alive=False\n rc=os.waitstatus_to_exitcode(ws)\nelse:\n rc=None\n try:\n  os.kill(pid, 0)\n except OSError:\n  alive=False; rc=0 if pathlib.Path('/tmp/omri_paper10/out.json').is_file() else -1\nlp=pathlib.Path('/tmp/omri_paper10/worker.log'); txt=lp.read_text(encoding='utf-8', errors='replace') if lp.is_file() else ''; print(f'ALIVE={alive}|RC={rc}|SZ={len(txt)}'); print(txt[-1200:])",
                timeout=90,
            )
            head_l = st_o.splitlines()[0] if st_o.splitlines() else ""
            tail_l = "\n".join(st_o.splitlines()[1:]).strip()
            last_line = [ln for ln in tail_l.splitlines() if ln.strip()][-1:] or [""]
            print(f"[{spec['model_id']} +{time.time()-t_poll0:.0f}s] {head_l} | {last_line[0][:110]}", flush=True)
            if "ALIVE=False" in head_l:
                if "RC=0" not in head_l:
                    raise RuntimeError(f"Worker failed on {spec['model_id']} ({head_l}):\n{tail_l}")
                break
            if time.time() - t_poll0 > 2400:
                raise TimeoutError(f"Worker exceeded 2400s on {spec['model_id']}")
        raw_j, sess_name = _exec_colab(tp, rt_name, sess_name, "import pathlib; print('__JS__'); print(pathlib.Path('/tmp/omri_paper10/out.json').read_text('utf-8')); print('__JE__')", timeout=120)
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


def aggregate_paper10(models: List[Dict[str, Any]], bundle_sha: str) -> Dict[str, Any]:
    fams = sorted({m["family_id"] for m in models})
    yates_fp16 = analyze_multiturn_yates_2x2x2_cohort(models)
    models_nf4 = [{**m, "yates_eval_cells": m["yates_eval_cells_nf4"], "lag_sweep_eval": m["lag_sweep_eval_nf4"]} for m in models]
    yates_nf4 = analyze_multiturn_yates_2x2x2_cohort(models_nf4)

    # Module B: Precision Fracture of State Revision (`NF4 - FP16` across G=15!)
    nf4_s_d, nf4_acc_d, nf4_r_d, nf4_comp_d = [], [], [], []
    for fid in fams:
        grp = [m for m in models if m["family_id"] == fid]
        nf4_s_d.append(float(np.mean([float(np.mean([m["yates_eval_cells_nf4"][c]["stale_dominance_S"] - m["yates_eval_cells"][c]["stale_dominance_S"] for c in YATES_8_CODES])) for m in grp])))
        nf4_acc_d.append(float(np.mean([float(np.mean([m["yates_eval_cells_nf4"][c]["acc_updated_pct"] - m["yates_eval_cells"][c]["acc_updated_pct"] for c in YATES_8_CODES])) for m in grp])))
        nf4_r_d.append(float(np.mean([float(np.mean([m["yates_eval_cells_nf4"][c]["revision_sensitivity_R"] - m["yates_eval_cells"][c]["revision_sensitivity_R"] for c in YATES_8_CODES])) for m in grp])))
        nf4_comp_d.append(float(np.mean([float(m["competence_control_nf4"]["accuracy_pct"] - m["competence_control_fp16"]["accuracy_pct"]) for m in grp])))
    mb_s, pt_s = _paired_contrast_with_raw_p(nf4_s_d)
    mb_acc, pt_a = _paired_contrast_with_raw_p(nf4_acc_d)
    mb_r, pt_r = _paired_contrast_with_raw_p(nf4_r_d)
    mb_c, pt_c = _paired_contrast_with_raw_p(nf4_comp_d)
    mb_pf = [sign_flip_pvalue(nf4_s_d), sign_flip_pvalue(nf4_acc_d), sign_flip_pvalue(nf4_r_d), sign_flip_pvalue(nf4_comp_d)]
    mb_h4, mb_rej = holm_bonferroni(mb_pf)

    # Zero-leakage LOFO-CV rows (`Yates-152` FP16 + `All-304` FP16+NF4)
    rows_fp16, rows_all = [], []
    for m in models:
        for c in YATES_8_CODES:
            cal_c = m["yates_cal_cells"][c]
            ev_f = m["yates_eval_cells"][c]
            ev_n = m["yates_eval_cells_nf4"][c]
            base_r = {
                "model_id": m["model_id"], "family_id": m["family_id"], "cell": c,
                "total_parameters": m["total_parameters"], "is_hybrid": m["is_hybrid"],
                "explicit_on": int(c[0]), "interf_on": int(c[1]), "anchor_on": int(c[2]),
                "update_lag_tokens": float(m["geometry_invariance_audit"]["update_lag_per_cell_mean"][YATES_8_CODES.index(c)]),
                "cal_delta_K_update_Vu": cal_c["delta_K_update_Vu_nats"],
                "cal_delta_K_stale_Vs": cal_c["delta_K_stale_Vs_nats"],
                "cal_kl_full_update": cal_c["kl_full_update_nats"],
                "competence_acc_pct": m["competence_control_fp16"]["accuracy_pct"],
            }
            rf = {**base_r, "is_nf4": 0, "acc_updated_pct": ev_f["acc_updated_pct"], "stale_dominance_S": ev_f["stale_dominance_S"]}
            rn = {**base_r, "is_nf4": 1, "acc_updated_pct": ev_n["acc_updated_pct"], "stale_dominance_S": ev_n["stale_dominance_S"]}
            rows_fp16.append(rf)
            rows_all.extend([rf, rn])

    cv_y152_acc = evaluate_multiturn_lomo_lofo_cv(rows_fp16, target_key="acc_updated_pct")
    cv_a304_acc = evaluate_multiturn_lomo_lofo_cv(rows_all, target_key="acc_updated_pct")
    cv_y152_s = evaluate_multiturn_lomo_lofo_cv(rows_fp16, target_key="stale_dominance_S")
    cv_a304_s = evaluate_multiturn_lomo_lofo_cv(rows_all, target_key="stale_dominance_S")

    # Joint Holm(12) across 6 baselines x 2 datasets (Acc% and S separately + combined)
    j12_acc_items = []
    for ds_nm, cv in (("Yates-152", cv_y152_acc), ("All-304", cv_a304_acc)):
        for bk, bv in sorted(cv["paired_baseline_comparisons"].items()):
            j12_acc_items.append((ds_nm, bk, bv["delta_q2"], bv["fold_paired_sign_flip_p"]))
    a12_acc, r12_acc = holm_bonferroni([x[3] for x in j12_acc_items])

    j12_s_items = []
    for ds_nm, cv in (("Yates-152", cv_y152_s), ("All-304", cv_a304_s)):
        for bk, bv in sorted(cv["paired_baseline_comparisons"].items()):
            j12_s_items.append((ds_nm, bk, bv["delta_q2"], bv["fold_paired_sign_flip_p"]))
    a12_s, r12_s = holm_bonferroni([x[3] for x in j12_s_items])

    # Architecture group summary (Transformer KV vs Hybrid SSM+Attn vs Pure O(1) State)
    arch_summary = {}
    for grp_nm in ("transformer_kv", "hybrid_ssm_attn", "pure_o1_state"):
        gm = [m for m in models if m["arch_group"] == grp_nm]
        arch_summary[grp_nm] = {
            "n_models": len(gm),
            "model_ids": [m["model_id"] for m in gm],
            "mean_competence_fp16_pct": round(float(np.mean([m["competence_control_fp16"]["accuracy_pct"] for m in gm])), 2),
            "mean_yates_acc_fp16_pct": round(float(np.mean([np.mean([m["yates_eval_cells"][c]["acc_updated_pct"] for c in YATES_8_CODES]) for m in gm])), 2),
            "mean_yates_acc_nf4_pct": round(float(np.mean([np.mean([m["yates_eval_cells_nf4"][c]["acc_updated_pct"] for c in YATES_8_CODES]) for m in gm])), 2),
            "mean_stale_dom_S_fp16": round(float(np.mean([np.mean([m["yates_eval_cells"][c]["stale_dominance_S"] for c in YATES_8_CODES]) for m in gm])), 4),
            "mean_stale_dom_S_nf4": round(float(np.mean([np.mean([m["yates_eval_cells_nf4"][c]["stale_dominance_S"] for c in YATES_8_CODES]) for m in gm])), 4),
            "mean_stale_override_fp16_pct": round(float(np.mean([np.mean([m["yates_eval_cells"][c]["stale_override_pct"] for c in YATES_8_CODES]) for m in gm])), 2),
            "mean_long_minus_short_S_fp16": round(float(np.mean([m["lag_sweep_eval"]["long_lag"]["stale_dominance_S"] - m["lag_sweep_eval"]["short_lag"]["stale_dominance_S"] for m in gm])), 4),
        }

    return {
        "suite": "OMRI-MULTITURN (Preprint #10, v1.1.5): Causal Tomography of Dialogue-State Revision, Stale-Turn Echo & System-Anchor Decay",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "omri_bundle_sha256": bundle_sha,
        "protocol": {
            "n_models_completed": len(models),
            "n_disjoint_families_G": len(fams),
            "exact_two_sided_sign_flip_floor": round(2.0 / (2 ** len(fams)), 8),
            "joint_holm12_theoretical_floor": round(12.0 * 2.0 / (2 ** len(fams)), 8),
            "total_forward_evaluations": sum(int(m["forward_evaluations_count"]) for m in models),
            "max_weight_restore_abs_drift_global": max(float(m["max_weight_restore_abs_drift"]) for m in models),
            "max_subspace_kl_chain_rule_err_global": max(float(m["subspace_kl_chain_rule_max_abs_err"]) for m in models),
            "max_total_tokens_spread_pct_global": max(float(m["geometry_invariance_audit"]["total_tokens_spread_pct"]) for m in models),
            "max_stale_lag_spread_pct_global": max(float(m["geometry_invariance_audit"]["stale_lag_spread_pct"]) for m in models),
            "max_update_lag_spread_pct_global": max(float(m["geometry_invariance_audit"]["update_lag_spread_pct"]) for m in models),
            "n_low_competence_models_fp16": sum(1 for m in models if m["competence_control_fp16"]["low_competence_flag"]),
            "low_competence_model_ids_fp16": [m["model_id"] for m in models if m["competence_control_fp16"]["low_competence_flag"]],
        },
        "architecture_group_summary": arch_summary,
        "yates_fp16_cohort": yates_fp16,
        "yates_nf4_cohort": yates_nf4,
        "module_b_nf4_minus_fp16_revision_g15": {
            "stale_dominance_S_delta": {**mb_s, "exact_sign_flip_p": round(mb_pf[0], 8), "p_holm_4": round(float(mb_h4[0]), 6), "reject": bool(mb_rej[0])},
            "acc_updated_pct_delta": {**mb_acc, "exact_sign_flip_p": round(mb_pf[1], 8), "p_holm_4": round(float(mb_h4[1]), 6), "reject": bool(mb_rej[1])},
            "revision_sensitivity_R_delta": {**mb_r, "exact_sign_flip_p": round(mb_pf[2], 8), "p_holm_4": round(float(mb_h4[2]), 6), "reject": bool(mb_rej[2])},
            "competence_control_acc_pct_delta": {**mb_c, "exact_sign_flip_p": round(mb_pf[3], 8), "p_holm_4": round(float(mb_h4[3]), 6), "reject": bool(mb_rej[3])},
        },
        "cv_yates_152_acc": cv_y152_acc,
        "cv_all_304_acc": cv_a304_acc,
        "joint_holm12_lofo_acc": {
            "n_holm_comparisons": 12,
            "comparisons": {f"{ds}:{bk}": {"delta_q2": dq, "raw_sign_flip_p": rp, "p_holm_12": round(float(ap), 6), "reject_holm12": bool(rj)} for (ds, bk, dq, rp), ap, rj in zip(j12_acc_items, a12_acc, r12_acc)},
        },
        "cv_yates_152_stale_S": cv_y152_s,
        "cv_all_304_stale_S": cv_a304_s,
        "joint_holm12_lofo_stale_S": {
            "n_holm_comparisons": 12,
            "comparisons": {f"{ds}:{bk}": {"delta_q2": dq, "raw_sign_flip_p": rp, "p_holm_12": round(float(ap), 6), "reject_holm12": bool(rj)} for (ds, bk, dq, rp), ap, rj in zip(j12_s_items, a12_s, r12_s)},
        },
        "models": models,
    }


def main() -> None:
    bundle: Dict[str, str] = {"pyproject.toml": '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.1.5"\ndependencies=["numpy>=1.24"]\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        bundle[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text(encoding="utf-8")
    raw_bundle = json.dumps(bundle, sort_keys=True).encode("utf-8")
    bundle_sha = hashlib.sha256(raw_bundle).hexdigest()
    print(f"[OMRI Paper #10 MULTITURN] 19 models / G=15 | bundle SHA={bundle_sha[:16]} | max_workers=6", flush=True)

    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_run_one_model, i, sp, raw_bundle): sp["model_id"] for i, sp in enumerate(MODELS_COHORT)}
        for fut in concurrent.futures.as_completed(futs):
            mid = futs[fut]
            try:
                rec = fut.result()
                results.append(rec)
                print(f"[OK {len(results)}/19] {mid} comp={rec['competence_control_fp16']['accuracy_pct']}%->{rec['competence_control_nf4']['accuracy_pct']}% chain={rec['subspace_kl_chain_rule_max_abs_err']}", flush=True)
            except Exception as exc:
                errors.append(f"{mid}: {exc}")
                print(f"[ERR] {mid}: {exc}", flush=True)

    if errors:
        print(f"[WARN] {len(errors)} errors; re-run to resume cached shards: {errors[:4]}", flush=True)
    if len(results) == len(MODELS_COHORT):
        by_id = {r["model_id"]: r for r in results}
        ordered = [by_id[sp["model_id"]] for sp in MODELS_COHORT]
        agg = aggregate_paper10(ordered, bundle_sha)
        sha_out = atomic_write_json(OUT_EMPIRICAL_JSON, agg)
        print(f"[ALL 19/19 DONE] Saved -> {OUT_EMPIRICAL_JSON} (SHA-256: {sha_out})", flush=True)
        print("PROTO:", json.dumps(agg["protocol"]), flush=True)
        print("ARCH:", json.dumps(agg["architecture_group_summary"], indent=2), flush=True)
        print("J12_ACC_REJ:", sum(1 for v in agg["joint_holm12_lofo_acc"]["comparisons"].values() if v["reject_holm12"]), "/ 12", flush=True)
        print("J12_S_REJ:", sum(1 for v in agg["joint_holm12_lofo_stale_S"]["comparisons"].values() if v["reject_holm12"]), "/ 12", flush=True)
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

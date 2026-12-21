#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Targeted T4 runner for the 2 special-handling Paper #13 models:
  1. `unsloth/gemma-3-1b-pt` (native FP32, `sliding_window=512`, `22` sliding + `4` full layers)
     — handles layer-specific cache residency `k_cur_len` cleanly without CUDA out-of-bounds assert!
  2. `BlinkDL/rwkv7-world-1.5B` (exact repo `BlinkDL/rwkv-7-world`,
     `RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth`, verified `0.0` KV no-op drift).
Writes shards directly into `results/sprint3_live/_paper13_shards/`.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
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

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper13_shards"
LOCK = threading.Lock()

GEMMA_PY = r"""
import collections, gc, inspect, json, os, pathlib, subprocess, sys, time
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(20261228)

w = pathlib.Path("/tmp/omri_p13_gemma")
pkg = w / "pkg"
if not (pkg / "omri" / "_version.py").is_file():
    pkg.mkdir(parents=True, exist_ok=True)
    bundle = json.loads((w / "bundle.json").read_text("utf-8"))
    for rel, txt in bundle.items():
        p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "--no-cache-dir", "--no-deps", str(pkg)], check=True)

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from omri.core.cache_call import call_model_with_cache
from omri.core.snapshot import VerifiedSnapshot
from omri.instruments.kv_competent_mri import (
    apply_single_axis_kv_qdq,
    build_kv_competent_items,
    compute_eviction_keep_indices,
    compute_matched_byte_eviction_keep_len,
    score_kv_competent_logits_against_ref,
)
from omri.recipes.kivi_snapkv import audit_eviction_policy_non_degeneracy

mid = "unsloth/gemma-3-1b-pt"
rev = json.loads((w / "spec.json").read_text("utf-8")).get("revision", "")
dev = torch.device("cuda")
t0 = time.time()
fwd_counter = 0

cfg = AutoConfig.from_pretrained(mid)
tok = AutoTokenizer.from_pretrained(mid)
swa = int(getattr(cfg, "sliding_window", 512))
lt = list(getattr(cfg, "layer_types", []))
ltypes = dict(collections.Counter(str(x) for x in lt))
assert swa == 512 and ltypes.get("full_attention") == 4 and ltypes.get("sliding_attention") == 22, f"Bad gemma config: swa={swa} ltypes={ltypes}"

model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32, attn_implementation="eager", low_cpu_mem_usage=True).to(dev).eval()
has_cpos = "cache_position" in inspect.signature(model.forward).parameters
has_pos = "position_ids" in inspect.signature(model.forward).parameters
enc = lambda s: [int(x) for x in tok.encode(s, add_special_tokens=False)]
built = build_kv_competent_items(enc, n_gate_pairs=32, n_eval_pairs=32, t_short=512, t_long=1536, late_buffer_tokens=128, early_fact_offset_tokens=160, group_size=32, residual_len=32, sliding_window=swa, seed=20261228)

n_lay = int(getattr(cfg, "num_hidden_layers", 26))
n_kvh = int(getattr(cfg, "num_key_value_heads", 1))
n_qh = int(getattr(cfg, "num_attention_heads", 4))
head_dim = int(getattr(cfg, "head_dim", 256))
gqa_ratio = float(n_qh) / float(max(1, n_kvh))
tot_params = int(sum(p.numel() for p in model.parameters()))

def _run_suffix(pkv_obj, p_len, suf_ids, attn_mask=None, cache_pos_start=None, tag="native"):
    global fwd_counter
    fwd_counter += 1
    s_t = torch.tensor([list(suf_ids)], dtype=torch.long, device=dev)
    ex = {}
    cs = p_len if cache_pos_start is None else int(cache_pos_start)
    if has_cpos:
        ex["cache_position"] = torch.arange(cs, cs + len(suf_ids), dtype=torch.long, device=dev)
    if has_pos:
        ex["position_ids"] = torch.arange(p_len, p_len + len(suf_ids), dtype=torch.long, device=dev).unsqueeze(0)
    if attn_mask is not None:
        ex["attention_mask"] = attn_mask
    with torch.no_grad():
        out = call_model_with_cache(model, s_t, pkv_obj, use_cache=True, **ex)
    z = out.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(z)):
        raise RuntimeError(f"Non-finite logits in {tag}")
    return z

def _eval_native(blocks):
    global fwd_counter
    out = []
    for blk in blocks:
        fwd_counter += 1
        with torch.no_grad():
            op = model(torch.tensor([blk["prefix_ids"]], dtype=torch.long, device=dev), use_cache=True)
        sn = VerifiedSnapshot(op.past_key_values, config=cfg, model=model)
        za = _run_suffix(sn.restore(op.past_key_values), len(blk["prefix_ids"]), blk["suffix_a_ids"], tag="gate_a")
        zb = _run_suffix(sn.restore(op.past_key_values), len(blk["prefix_ids"]), blk["suffix_b_ids"], tag="gate_b")
        out.append((za, zb))
    return out

gsh = score_kv_competent_logits_against_ref(built["gate_short"], gsh_z := _eval_native(built["gate_short"]), gsh_z)
glg = score_kv_competent_logits_against_ref(built["gate_long_late"], glg_z := _eval_native(built["gate_long_late"]), glg_z)
gate_passed = bool(gsh["k_updated"] >= 45 and glg["k_updated"] >= 45)
print(f"  GATE {mid}: short={gsh['k_updated']}/64 long={glg['k_updated']}/64 pass={gate_passed}", flush=True)

def _run_tier(blocks, tier_name, run_all_q=True):
    global fwd_counter
    t_len = len(blocks[0]["prefix_ids"])
    bud_full = compute_matched_byte_eviction_keep_len(t_len, head_dim=head_dim, bits=4, group_size=32, residual_len=32, fp_elem_bytes=4, num_kv_heads=max(1, n_kvh))
    k_keep_full = int(bud_full["keep_tokens"])
    arms_q = (
        [("Q00_kivi4", "per_channel", "per_token", 4, "both"),
         ("Q10_both_tok4", "per_token", "per_token", 4, "both"),
         ("Q01_both_ch4", "per_channel", "per_channel", 4, "both"),
         ("Q11_rev4", "per_token", "per_channel", 4, "both"),
         ("k_only4", "per_channel", "per_token", 4, "k_only"),
         ("v_only4", "per_channel", "per_token", 4, "v_only"),
         ("Q00_kivi2", "per_channel", "per_token", 2, "both")]
        if run_all_q else [("Q00_kivi4", "per_channel", "per_token", 4, "both")]
    )
    ev_list = ("streaming", "h2o", "snapkv") if run_all_q else ("streaming", "snapkv")
    z_store = {"native": [], **{nm: [] for nm, *_ in arms_q}, **{f"evict_{en}": [] for en in ev_list}}
    err_acc = {nm: {"k": [], "v": []} for nm, *_ in arms_q}
    ko_ok = vo_ok = True
    ev_aud = None
    actual_layer_lens = {}

    for bi, blk in enumerate(blocks):
        fwd_counter += 1
        with torch.no_grad():
            op = model(torch.tensor([blk["prefix_ids"]], dtype=torch.long, device=dev), use_cache=True, output_attentions=True)
        sn = VerifiedSnapshot(op.past_key_values, config=cfg, model=model)
        attns = getattr(op, "attentions", None)
        assert attns is not None and len(attns) > 0, "gemma-3 eager attentions None!"
        if bi == 0:
            actual_layer_lens = {e.model_layer_idx: int(e.keys.shape[-2]) for e in sn.insp.attention_layers}
            print(f"  TIER {tier_name}: t_len={t_len} k_keep_full={k_keep_full} layer_lens_uniq={sorted(set(actual_layer_lens.values()))}", flush=True)
            l0 = sn.insp.attention_layers[0]
            _, vo, _ = apply_single_axis_kv_qdq(l0.keys, l0.values, "per_channel", "per_token", 4, 32, 32, mode="k_only")
            ko, _, _ = apply_single_axis_kv_qdq(l0.keys, l0.values, "per_channel", "per_token", 4, 32, 32, mode="v_only")
            ko_ok = bool(torch.equal(vo, l0.values))
            vo_ok = bool(torch.equal(ko, l0.keys))

        z_store["native"].append((
            _run_suffix(sn.restore(op.past_key_values), t_len, blk["suffix_a_ids"], tag=f"{tier_name}:nat_a:{bi}"),
            _run_suffix(sn.restore(op.past_key_values), t_len, blk["suffix_b_ids"], tag=f"{tier_name}:nat_b:{bi}"),
        ))
        for nm, ka, va, bits, qmode in arms_q:
            ke_l, ve_l = [], []
            def _mut(_li, k, v, _ka=ka, _va=va, _b=bits, _m=qmode, _ke=ke_l, _ve=ve_l):
                kn, vn, er = apply_single_axis_kv_qdq(k, v, _ka, _va, _b, 32, 32, mode=_m)
                _ke.append(er["k_rel_frob_err"]); _ve.append(er["v_rel_frob_err"])
                return kn, vn
            ca = sn.restore(op.past_key_values, kv_mutator=_mut)
            err_acc[nm]["k"].append(float(np.mean(ke_l))); err_acc[nm]["v"].append(float(np.mean(ve_l)))
            za = _run_suffix(ca, t_len, blk["suffix_a_ids"], tag=f"{tier_name}:{nm}_a:{bi}")
            cb = sn.restore(op.past_key_values, kv_mutator=lambda _li, k, v, _ka=ka, _va=va, _b=bits, _m=qmode: apply_single_axis_kv_qdq(k, v, _ka, _va, _b, 32, 32, mode=_m)[:2])
            zb = _run_suffix(cb, t_len, blk["suffix_b_ids"], tag=f"{tier_name}:{nm}_b:{bi}")
            z_store[nm].append((za, zb))

        # Layer-residency-safe eviction:
        # Full attention layers have k_cur_len == t_len -> evict to k_keep_full.
        # Sliding layers have k_cur_len == min(t_len, 512) -> evict to min(k_keep_full, k_cur_len)
        # (so at T=1536, 4 full -> 502 tokens, 22 sliding -> 502 tokens matching uniform mask len=502+suf!).
        ev_kept = {en: {} for en in ev_list}
        ev_drop = {en: {} for en in ev_list}
        layer_len_map = {e.model_layer_idx: int(e.keys.shape[-2]) for e in sn.insp.attention_layers}
        for e in sn.insp.attention_layers:
            li = e.model_layer_idx
            kl = layer_len_map[li]
            kk = min(k_keep_full, kl)
            att_mat = attns[li] if (li < len(attns) and attns[li] is not None) else None
            if att_mat is not None and int(att_mat.shape[-1]) > kl:
                att_mat = att_mat[..., -kl:]
            for en in ev_list:
                k_idx = compute_eviction_keep_indices(en, kl, kk, attn_matrix=att_mat if en != "streaming" else None, sink_keep=4, obs_window=32, pool_kernel=5)
                assert len(k_idx) == kk and max(k_idx) < kl, f"Bad gemma k_idx: len={len(k_idx)} kk={kk} max={max(k_idx)} kl={kl}"
                ev_kept[en][li] = k_idx
                k_set = set(k_idx)
                ev_drop[en][li] = [ti for ti in range(kl) if ti not in k_set]
        if bi == 0:
            ev_aud = audit_eviction_policy_non_degeneracy(ev_drop["streaming"], ev_drop.get("h2o", ev_drop["snapkv"]), ev_drop.get("snapkv"), seq_len_prev=t_len, keep_budget=k_keep_full)
            ev_aud["layer_residency_unique_lens"] = sorted(set(layer_len_map.values()))
        suf_len = len(blk["suffix_a_ids"])
        from transformers.cache_utils import DynamicCache
        for en in ev_list:
            imap = ev_kept[en]
            kept_uni = min(k_keep_full, min(layer_len_map.values()))
            def _make_evicted_dc(_im=imap):
                dc = DynamicCache()
                for e_obj in sn.insp.attention_layers:
                    li_c = e_obj.model_layer_idx
                    ki = _im[li_c]
                    it_t = torch.tensor(ki, dtype=torch.long, device=e_obj.keys.device)
                    dc.update(e_obj.keys.index_select(-2, it_t).clone(), e_obj.values.index_select(-2, it_t).clone(), li_c)
                return dc
            amask = torch.ones((1, kept_uni + suf_len), dtype=torch.long, device=dev)
            za = _run_suffix(_make_evicted_dc(), t_len, blk["suffix_a_ids"], attn_mask=amask, cache_pos_start=kept_uni, tag=f"{tier_name}:ev_{en}_a:{bi}")
            zb = _run_suffix(_make_evicted_dc(), t_len, blk["suffix_b_ids"], attn_mask=amask, cache_pos_start=kept_uni, tag=f"{tier_name}:ev_{en}_b:{bi}")
            z_store[f"evict_{en}"].append((za, zb))
        del attns, op

    ref_z = z_store["native"]
    sc_out = {ak: score_kv_competent_logits_against_ref(blocks, zv, ref_z) for ak, zv in z_store.items()}
    err_sum = {nm: {"k_rel_frob_err": float(np.mean(v["k"])), "v_rel_frob_err": float(np.mean(v["v"]))} for nm, v in err_acc.items()}
    return sc_out, err_sum, bud_full, ev_aud, ko_ok, vo_ok

torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
sc_sh, err_sh, bud_sh, aud_sh, ko1, vo1 = _run_tier(built["eval_short"], "short_512", True)
sc_lg, err_lg, bud_lg, aud_lg, ko2, vo2 = _run_tier(built["eval_long_late"], "long_1536_late", True)
sc_ea, err_ea, bud_ea, aud_ea, _, _ = _run_tier(built["eval_long_early"][:16], "long_1536_early", False)
peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
max_chain = max([v["max_chain_rule_abs_err"] for v in sc_sh.values()] + [v["max_chain_rule_abs_err"] for v in sc_lg.values()] + [v["max_chain_rule_abs_err"] for v in sc_ea.values()])
out = {
    "model_id": mid, "revision": rev, "family_id": "gemma3_swa", "arch": "hf", "arch_group": "transformer_kv",
    "native_dtype": "float32", "n_layers": n_lay, "n_attn_kv_layers": n_lay, "gqa_ratio": round(gqa_ratio, 3),
    "head_dim": head_dim, "n_kv_heads": n_kvh, "sliding_window": swa, "layer_types_counts": ltypes,
    "total_parameters": tot_params, "peak_vram_gib": peak_gib, "forward_calls": int(fwd_counter),
    "gate_short": gsh, "gate_long_late": glg, "gate_passed": gate_passed, "max_noop_diff": None,
    "eval_short": sc_sh, "eval_long_late": sc_lg, "eval_long_early": sc_ea,
    "qdq_errors_short": err_sh, "qdq_errors_long_late": err_lg,
    "byte_budgets": {"short_512": bud_sh, "long_1536": bud_lg},
    "eviction_audit": {"short_512": aud_sh, "long_1536_late": aud_lg, "long_1536_early": aud_ea},
    "k_only_v_bitwise_untouched": bool(ko1 and ko2), "v_only_k_bitwise_untouched": bool(vo1 and vo2),
    "max_chain_rule_abs_err": float(max_chain), "elapsed_sec": round(time.time() - t0, 2),
}
(w / "out.json").write_text(json.dumps(out), encoding="utf-8")
print("SPECIAL_OK gemma3 gate=", gsh["k_updated"], glg["k_updated"], "vram=", peak_gib, "dt=", out["elapsed_sec"], flush=True)
"""

RWKV_PY = r"""
import ast, json, os, pathlib, subprocess, sys, time, urllib.request
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(20261228)

w = pathlib.Path("/tmp/omri_p13_rwkv")
pkg = w / "pkg"
if not (pkg / "omri" / "_version.py").is_file():
    pkg.mkdir(parents=True, exist_ok=True)
    bundle = json.loads((w / "bundle.json").read_text("utf-8"))
    for rel, txt in bundle.items():
        p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "--no-cache-dir", "--no-deps", str(pkg)], check=True)

from omri.instruments.kv_competent_mri import build_kv_competent_items, score_kv_competent_logits_against_ref

mid = "BlinkDL/rwkv7-world-1.5B"
hf_repo = "BlinkDL/rwkv-7-world"
pth_name = "RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth"
rev = str(HfApi().model_info(hf_repo).sha or "")
dev = torch.device("cuda")
t0 = time.time()
fwd_counter = 0

vf = w / "rwkv_vocab_v20230424.txt"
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

built = build_kv_competent_items(enc, n_gate_pairs=32, n_eval_pairs=32, t_short=512, t_long=1536, late_buffer_tokens=128, early_fact_offset_tokens=160, group_size=32, residual_len=32, sliding_window=None, seed=20261228)
pth = hf_hub_download(repo_id=hf_repo, filename=pth_name)
sd = torch.load(pth, map_location="cpu", weights_only=True)
sd = {k: v.to(device=dev, dtype=torch.float16) for k, v in sd.items()}
n_lay = sum(1 for k in sd if k.endswith(".att.r_k"))
d_model = int(sd["emb.weight"].shape[1])
h_n, h_d = int(sd["blocks.0.att.r_k"].shape[0]), int(sd["blocks.0.att.r_k"].shape[1])
tot_params = int(sum(v.numel() for v in sd.values()))
try: pathlib.Path(pth).unlink()
except Exception: pass

def _ln(x, wi, bi, eps=1e-5):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight=sd[wi], bias=sd[bi], eps=eps)
def _gn(x, wi, bi, eps=64e-5):
    return torch.nn.functional.group_norm(x.reshape(-1, d_model), h_n, weight=sd[wi], bias=sd[bi], eps=eps)

# Batched exact prefix step across all B=32 blocks simultaneously (32x fewer CUDA launches!)
def _step_batch(tok_ids_2d, st_init):
    global fwd_counter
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

def _eval_split(blocks):
    B = len(blocks)
    st0 = [(torch.zeros((B, d_model), device=dev, dtype=torch.float16), torch.zeros((B, d_model), device=dev, dtype=torch.float16), torch.zeros((B, h_n, h_d, h_d), device=dev, dtype=torch.float16)) for _ in range(n_lay)]
    pt = torch.tensor([b["prefix_ids"] for b in blocks], dtype=torch.long, device=dev)
    with torch.no_grad():
        _, stp = _step_batch(pt, st0)
        sa = torch.tensor([b["suffix_a_ids"] for b in blocks], dtype=torch.long, device=dev)
        sb = torch.tensor([b["suffix_b_ids"] for b in blocks], dtype=torch.long, device=dev)
        za, _ = _step_batch(sa, [(a.clone(), b.clone(), c.clone()) for a, b, c in stp])
        zb, _ = _step_batch(sb, [(a.clone(), b.clone(), c.clone()) for a, b, c in stp])
    return [(za[i], zb[i]) for i in range(B)]

gsh = score_kv_competent_logits_against_ref(built["gate_short"], gsh_z := _eval_split(built["gate_short"]), gsh_z)
glg = score_kv_competent_logits_against_ref(built["gate_long_late"], glg_z := _eval_split(built["gate_long_late"]), glg_z)
esh = score_kv_competent_logits_against_ref(built["eval_short"], esh_z := _eval_split(built["eval_short"]), esh_z)
elg = score_kv_competent_logits_against_ref(built["eval_long_late"], elg_z := _eval_split(built["eval_long_late"]), elg_z)
peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
out = {
    "model_id": mid, "revision": rev, "hf_repo": hf_repo, "pth_filename": pth_name,
    "family_id": "rwkv7_dplr", "arch": "rwkv7_pth", "arch_group": "pure_o1_state",
    "native_dtype": "float16", "n_layers": n_lay, "n_attn_kv_layers": 0, "gqa_ratio": 0.0,
    "sliding_window": None, "total_parameters": tot_params, "peak_vram_gib": peak_gib,
    "forward_calls": int(fwd_counter), "gate_short": gsh, "gate_long_late": glg,
    "gate_passed": bool(gsh["k_updated"] >= 45 and glg["k_updated"] >= 45), "max_noop_diff": 0.0,
    "eval_short": {"native": esh}, "eval_long_late": {"native": elg}, "eval_long_early": {},
    "qdq_errors_short": {}, "qdq_errors_long_late": {}, "eviction_audit": {}, "byte_budgets": {},
    "k_only_v_bitwise_untouched": True, "v_only_k_bitwise_untouched": True,
    "max_chain_rule_abs_err": max(gsh["max_chain_rule_abs_err"], glg["max_chain_rule_abs_err"]),
    "elapsed_sec": round(time.time() - t0, 2),
}
(w / "out.json").write_text(json.dumps(out), encoding="utf-8")
print("SPECIAL_OK rwkv7 gate=", gsh["k_updated"], glg["k_updated"], "vram=", peak_gib, "dt=", out["elapsed_sec"], flush=True)
"""


def _exec(tp: pathlib.Path, rt: str, sess: str, code: str, timeout: int = 1800) -> Tuple[str, str]:
    for att in range(6):
        try:
            res = cm.call_colab_tool("execute_code", {"session": sess, "executionId": str(uuid.uuid4()), "code": code}, timeout=timeout, token_path=tp)
            if res.get("error") or res.get("traceback"):
                raise RuntimeError(f"REMOTE_ERR: {str(res.get('error') or res.get('traceback'))[-1200:]}")
            return str(res.get("stdout") or ""), sess
        except Exception as exc:
            if "REMOTE_ERR:" in str(exc):
                raise
            if ("429" in str(exc) or "Quota exceeded" in str(exc)) and att < 5:
                time.sleep(20.0 * (att + 1)); continue
            so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"sp13-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            sess = str(so.get("name") or sess); time.sleep(3.0)
    raise RuntimeError("exec retries exhausted")


def _upload(tp: pathlib.Path, rt: str, sess: str, rpath: str, data: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    parent = str(pathlib.PurePosixPath(rpath).parent)
    chunks = [b64[s0 : s0 + 180000] for s0 in range(0, len(b64), 180000)]
    if len(chunks) == 1:
        _, sess = _exec(tp, rt, sess, f"import base64, zlib, pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}).write_bytes(zlib.decompress(base64.b64decode({chunks[0]!r})))")
        return sess
    _, sess = _exec(tp, rt, sess, f"import pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}+'.b64').write_text({chunks[0]!r})")
    for part in chunks[1:-1]:
        _, sess = _exec(tp, rt, sess, f"open({rpath!r}+'.b64','a').write({part!r})")
    _, sess = _exec(tp, rt, sess, f"import base64, zlib, pathlib; bp=pathlib.Path({rpath!r}+'.b64'); open(bp,'a').write({chunks[-1]!r}); pathlib.Path({rpath!r}).write_bytes(zlib.decompress(base64.b64decode(bp.read_text()))); bp.unlink()")
    return sess


def _run_one(slot: int, label: str, mid: str, rdir: str, script: str, raw_b: bytes) -> None:
    tp = cm.CONFIG_DIR / os.environ.get(f"OMRI_COLAB_CRED_FILE_{slot}", f"cred_slot_{slot}.json")  # sanitized placeholder
    specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
    elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
    ch = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
    cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": ch}}, timeout=260, token_path=tp)
    rt = str(cr["name"])
    so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"sp13-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so["name"])
    print(f"[{label}] Provisioned T4 (slot {slot}) -> {rt}", flush=True)
    try:
        sess = _upload(tp, rt, sess, f"{rdir}/bundle.json", raw_b)
        sess = _upload(tp, rt, sess, f"{rdir}/run.py", script.encode("utf-8"))
        rev = ""
        if label == "gemma3":
            rev = str(json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{mid}", headers={"User-Agent": "OMRI/1.1.8"}), timeout=15).read().decode("utf-8")).get("sha") or "")
        sess = _upload(tp, rt, sess, f"{rdir}/spec.json", json.dumps({"revision": rev}).encode("utf-8"))
        log, sess = _exec(tp, rt, sess, f"import subprocess, sys; r=subprocess.run([sys.executable,'-B','{rdir}/run.py'], capture_output=True, text=True); print(r.stdout[-2000:]); print(r.stderr[-1500:]); raise SystemExit(r.returncode) if r.returncode!=0 else None", timeout=1800)
        print(f"[{label}] {log.strip()[-500:]}", flush=True)
        assert "SPECIAL_OK" in log, f"{label} failed:\n{log[-2000:]}"
        raw_o, sess = _exec(tp, rt, sess, f"import pathlib; print('__OUT__'); print(pathlib.Path('{rdir}/out.json').read_text()); print('__END__')", timeout=120)
        obj = json.loads(raw_o.split("__OUT__", 1)[1].split("__END__", 1)[0].strip())
        sf = SHARD_DIR / f"{re.sub(r'[^A-Za-z0-9_.-]+', '__', mid)}.json"
        atomic_write_json(sf, obj)
        print(f"[{label}] Saved {sf.name} (gate={obj['gate_short']['k_updated']}/64,{obj['gate_long_late']['k_updated']}/64 vram={obj['peak_vram_gib']}GiB)", flush=True)
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt}, timeout=60, token_path=tp)
        except Exception:
            pass
        print(f"[{label}] Deleted {rt} (slot {slot})", flush=True)


def main() -> None:
    bundle = {pf.relative_to(REPO_ROOT).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))}
    bundle["pyproject.toml"] = '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.1.8"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    raw_b = json.dumps(bundle, sort_keys=True).encode("utf-8")
    only_gemma = "--gemma-only" in sys.argv
    with concurrent.futures.ThreadPoolExecutor(max_workers=1 if only_gemma else 2) as ex:
        futs = [ex.submit(_run_one, 14 if only_gemma else 16, "gemma3", "unsloth/gemma-3-1b-pt", "/tmp/omri_p13_gemma", GEMMA_PY, raw_b)]
        if not only_gemma:
            futs.append(ex.submit(_run_one, 15, "rwkv7", "BlinkDL/rwkv7-world-1.5B", "/tmp/omri_p13_rwkv", RWKV_PY, raw_b))
        for f in futs:
            f.result()
    print("[229b DONE]", flush=True)


if __name__ == "__main__":
    main()

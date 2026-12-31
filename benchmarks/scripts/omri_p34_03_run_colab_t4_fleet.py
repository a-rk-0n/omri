#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p34_03_run_colab_t4_fleet.py`

100% Homogeneous Single-Provider Headless Free Google Colab `1x Tesla T4 (sm_75)`
Parallel Fleet Runner for **OMRI Preprint #34 (`OMRI-INT4-GQA-FUSED-8K`, target `v1.3.4`)**:
  - Strictly enforces external CERN Zenodo Pre-Registration DOI (`10.5281/zenodo.25832031`)
    timestamp gate (`shard_launch_utc > prereg_published_utc`, `0` violations).
  - Verifies BOTH frozen `#33` `ragged_int4_splitk_mri.py` (`d1f67206...`) AND pre-registered
    `#34` `int4_gqa_fused_decode_mri.py` SHA-256 on-device inside every shard.
  - Zero touches to unrelated busy Colab VMs; deletes ONLY owned runtimes in `finally:`.
  - `transformers==5.20.2`, `0 B` CPU offload, verbatim LF-only `pip_freeze.txt`, GPU UUID logged.

Three Blocks per model:
  - Block A: `2x2x2` Factorial (`{V00, V10, V01, V11} x {eager, graph}`) + `Q10` + `FP16_SplitK`
             under matched CUDA-Graph harness at `K=8192, S=32` (plus secondary `K=2048, 4096`),
             `tol=0` byte & `uint16` inverse-transpose parity, separate-pass `torch.profiler` +
             `n_regs`/`n_spills` inspection. -> `H1` & `H3`.
  - Block B: `2026-v3` `bank4k` Equal-Byte `K=2048` `KL_full` fidelity re-verification (`V11` vs `V00`
             vs `FP16_bm_2048`, `24` prompts = `8/genre`, `FP64 KL_full` zero-eps, `tol=0` bytes).
  - Block C: Full-model `E2E-16 K=2048` matched CUDA-Graph decode (`V11`, `V00`, `Q10`, `FP16_SplitK`,
             all captured over the full 16-step unrolled continuation loop with static device ptrs,
             plus matched eager fallback & `eager vs graph` launch-overhead ablation!). -> `H2`.
"""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import hashlib
import json
import os
import pathlib
import queue
import re
import sys
import threading
import time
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

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper34_shards"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper34_prespec.json"
PREREG_RECEIPT_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper34_prereg_zenodo_receipt.json"
CORPUS_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper32_corpus_2026_v3.json"
P33_MOD_PATH = REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
P34_MOD_PATH = REPO_ROOT / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"
PB28_PY = REPO_ROOT / "scripts" / "omri_p28_prompt_bank.py"
PB29_PY = REPO_ROOT / "scripts" / "omri_p29_prompt_bank.py"
PB30_PY = REPO_ROOT / "scripts" / "omri_p30_prompt_bank.py"
PB31_PY = REPO_ROOT / "scripts" / "omri_p31_prompt_bank.py"
PB32_PY = REPO_ROOT / "scripts" / "omri_p32_prompt_bank.py"

LOCK = threading.Lock()
_CREATE_LOCK = threading.Lock()
_LAST_CREATE_TS = [0.0]

SKIP_TOKENS = {
    "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
    "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
}
PIN_TRANSFORMERS = "5.20.2"


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", mid)


REMOTE_RUNNER_PY = r'''
import gc, hashlib, inspect, json, math, os, pathlib, random as _rnd_ord, re, subprocess, sys, time, traceback
import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

sys.path.insert(0, "/tmp")
import omri_p28_prompt_bank as pb28
import omri_p29_prompt_bank as pb29
import omri_p30_prompt_bank as pb30
import omri_p31_prompt_bank as pb31
import omri_p32_prompt_bank as pb32

# Install exact pre-reg #33 + #34 modules into omri.instruments package
import omri.instruments.ragged_int4_splitk_mri as rint4
from omri.instruments.ragged_int4_splitk_suite import build_fast_ragged_int4_cache
import omri.instruments.int4_gqa_fused_decode_mri as gqa34

from omri.core.cache_call import call_model_with_cache
from omri.instruments.isolated_recent_mri import compute_fp64_full_kl_no_eps
from omri.instruments.splitk_rollout_ragged_mri import SplitKRaggedKVCache

try:
    from transformers.models.llama.configuration_llama import LlamaConfig as _LlamaCfg
    _orig_lval = inspect.getattr_static(_LlamaCfg, "validate", None)
    if _orig_lval is not None and isinstance(_orig_lval, classmethod):
        _orig_lfn = _orig_lval.__func__
        def _pv_cm(cls, self_c):
            try: return _orig_lfn(cls, self_c)
            except Exception as ve:
                if "not a multiple of the number of attention heads" in str(ve) and getattr(self_c, "head_dim", None):
                    return None
                raise
        _LlamaCfg.validate = classmethod(_pv_cm)
except Exception:
    pass

os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUT_DIR = pathlib.Path("/tmp/paper34_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPEC = json.loads(pathlib.Path("/tmp/omri_p34_spec.json").read_text("utf-8"))

CORPUS_V3_SHA_EXP = "be27e15837238e39c69f5c893a610d837574462d8a7680ae7ed87b41271a6bf9"
SEED_GATE_4K = 20330033  # identical bank4k to #33 for direct KL comparability!
SEED_EVAL_4K = 20330133
T_CTX_4K = 3968
N_GATE_PER_GENRE = 8
N_EVAL_PER_GENRE = 8
PRIMARY_S = 32

def _paired_boot_ratio(a_list, b_list, n_boot=2000, seed=20270534):
    a = np.asarray(a_list, dtype=np.float64)
    b = np.asarray(b_list, dtype=np.float64)
    lr = np.log(a / b)
    r = a / b
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    ml_b = np.mean(lr[idx], axis=1)
    md_b = np.median(r[idx], axis=1)
    return {
        "n_pairs": int(len(a)),
        "median_ratio": float(np.median(r)),
        "median_ratio_ci95": [float(np.quantile(md_b, 0.025)), float(np.quantile(md_b, 0.975))],
        "mean_log_ratio": float(np.mean(lr)),
        "mean_log_ratio_ci95": [float(np.quantile(ml_b, 0.025)), float(np.quantile(ml_b, 0.975))],
    }

def _build_adakv_keep_sets(w32_scores_kvh, k_mean, sink_keep=4, alpha=0.25):
    T = int(w32_scores_kvh[0].shape[1])
    k_mean = max(sink_keep + 8, min(T, int(k_mean)))
    if k_mean >= T:
        return [[list(range(T)) for _ in range(int(s.shape[0]))] for s in w32_scores_kvh], {"k_mean": T, "gini_mean": 0.0}
    r_keep = min(500, max(16, (k_mean - sink_keep) // 2))
    a_mean = k_mean - sink_keep - r_keep
    if a_mean <= 0:
        r_keep = max(0, k_mean - sink_keep); a_mean = 0
    pool_lo = sink_keep; pool_hi = T - r_keep
    all_layers = []; ginis = []
    for s in w32_scores_kvh:
        h_kv = int(s.shape[0])
        if a_mean <= 0 or pool_hi <= pool_lo:
            all_layers.append([list(range(sink_keep)) + list(range(pool_hi, T)) for _ in range(h_kv)])
            ginis.append(0.0); continue
        mid = s[:, pool_lo:pool_hi].astype(np.float32)
        if mid.shape[1] >= 5:
            pad = np.pad(mid, ((0, 0), (2, 2)), mode="constant", constant_values=0.0)
            sc_p = sum(pad[:, k : k + mid.shape[1]] for k in range(5)) * 0.2
        else:
            sc_p = mid
        a_min = min(a_mean, int(math.floor(alpha * a_mean)))
        chosen = [[] for _ in range(h_kv)]
        taken_mask = np.zeros((h_kv, sc_p.shape[1]), dtype=bool)
        for m in range(h_kv):
            if a_min > 0:
                order = np.lexsort((np.arange(sc_p.shape[1]), -sc_p[m]))
                pick = order[:a_min]
                chosen[m].extend(int(pool_lo + u) for u in pick)
                taken_mask[m, pick] = True
        rem = h_kv * a_mean - sum(len(x) for x in chosen)
        if rem > 0:
            left_m, left_u = np.where(~taken_mask)
            ord_g = np.lexsort((left_u, left_m, -sc_p[left_m, left_u]))[:rem]
            for gi in ord_g:
                chosen[int(left_m[gi])].append(int(pool_lo + int(left_u[gi])))
        rec_idx = list(range(pool_hi, T)); sink_idx = list(range(sink_keep))
        keep_l = [sorted(set(sink_idx + chosen[m] + rec_idx)) for m in range(h_kv)]
        all_layers.append(keep_l)
        arr = np.asarray([len(x) for x in keep_l], dtype=np.float64)
        if arr.sum() > 0 and len(arr) > 1:
            sa = np.sort(arr); n = len(sa)
            ginis.append(float((2.0 * np.sum(np.arange(1, n + 1) * sa) / (n * sa.sum())) - (n + 1.0) / n))
        else:
            ginis.append(0.0)
    return all_layers, {"k_mean": k_mean, "r_keep": r_keep, "a_mean": a_mean, "gini_mean": float(np.mean(ginis))}

def _extract_k_matched_fp16_budget(k_target_int4, h_kv, hd, slack_per_head=0):
    b_int4 = rint4.compute_ragged_int4_layer_bytes([k_target_int4] * h_kv, hd, axis_k="per_channel", slack_per_head=slack_per_head, h_q=h_kv)
    int4_bytes = int(b_int4["int4_backing_kv_bytes"])
    g = int(rint4.GROUP_SIZE_INT4); g_d = (hd + g - 1) // g
    one_blk_kv = (hd * (g // 2) + 4 * hd) + g * (g_d * (g // 2) + 4 * g_d)
    int4_bytes += int(h_kv) * int(one_blk_kv)
    k_tot = int(math.ceil(int4_bytes / float(2 * h_kv * hd * 2)))
    return max(20, k_tot - int(slack_per_head))

def _build_kv_lists_from_lc(lc, keeps_by_layer):
    layers_kv = []
    for si, (_li, k_t, v_t) in enumerate(lc):
        ks, vs = [], []
        for m, idxs in enumerate(keeps_by_layer[si]):
            idx_t = torch.tensor(idxs, dtype=torch.long, device=k_t.device)
            ks.append(k_t[0, m].index_select(0, idx_t).contiguous())
            vs.append(v_t[0, m].index_select(0, idx_t).contiguous())
        layers_kv.append((ks, vs))
    return layers_kv

def _build_fp16_flat_buffers(lens, ks, vs):
    cu = [0]
    for ln in lens: cu.append(cu[-1] + int(ln))
    k_flat = torch.cat(ks, dim=0).contiguous()
    v_flat = torch.cat(vs, dim=0).contiguous()
    cu_t = torch.tensor(cu, dtype=torch.int32, device=k_flat.device)
    len_t = torch.tensor(lens, dtype=torch.int32, device=k_flat.device)
    return k_flat, v_flat, cu_t, len_t

def _launch_fp16_sk(bundle, q_2d, out_2d, kf, vf, cu_t, len_t, ws_m, ws_l, ws_acc, g, hd, ns, sm_scale=None):
    hq = int(q_2d.shape[0]); bd = 1 << (hd - 1).bit_length()
    tn = 16 if bd >= 256 else 32; nw = 8 if bd >= 256 else 4
    sc = float(sm_scale if sm_scale is not None else (hd ** -0.5))
    bundle["stage1_fp16_splitk"][(hq, ns)](
        q_2d, kf, vf, cu_t, len_t, ws_m, ws_l, ws_acc, sc,
        q_2d.stride(0), q_2d.stride(1), kf.stride(0), kf.stride(1), vf.stride(0), vf.stride(1),
        ws_m.stride(0), ws_m.stride(1), ws_l.stride(0), ws_l.stride(1),
        ws_acc.stride(0), ws_acc.stride(1), ws_acc.stride(2),
        GROUP_SIZE=g, HEAD_DIM=hd, BLOCK_D=bd, TILE_N=tn, NUM_SPLITS=ns, num_warps=nw,
    )
    bundle["stage2_combine"][(hq,)](
        ws_m, ws_l, ws_acc, out_2d,
        ws_m.stride(0), ws_m.stride(1), ws_l.stride(0), ws_l.stride(1),
        ws_acc.stride(0), ws_acc.stride(1), ws_acc.stride(2),
        out_2d.stride(0), out_2d.stride(1),
        HEAD_DIM=hd, BLOCK_D=bd, NUM_SPLITS=ns, num_warps=2 if bd <= 128 else 4,
    )

def _launch_q10_static(bundle, c_q10, layer_idx, q_2d, out_2d, ns, sm_scale=None):
    lyr = c_q10.layers[layer_idx]
    hq = int(q_2d.shape[0]); hkv = int(lyr["h_kv"]); g = hq // hkv; hd = int(lyr["head_dim"])
    bd = 1 << (hd - 1).bit_length(); tn = 16 if bd >= 256 else 32; nw = 8 if bd >= 256 else 4
    sc = float(sm_scale if sm_scale is not None else (hd ** -0.5))
    bundle["stage1_q10"][(hq, ns)](
        q_2d, lyr["k_q_pk"], lyr["k_q_sc"], lyr["k_q_mn"], lyr["v_q_pk"], lyr["v_q_sc"], lyr["v_q_mn"],
        lyr["res_k"], lyr["res_v"], lyr["cu_q_blocks"], lyr["cur_q_blocks"], lyr["res_head"], lyr["res_len"],
        c_q10.ws_m, c_q10.ws_l, c_q10.ws_acc, sc,
        q_2d.stride(0), q_2d.stride(1),
        lyr["k_q_pk"].stride(0), lyr["k_q_pk"].stride(1), lyr["k_q_sc"].stride(0), lyr["k_q_sc"].stride(1),
        lyr["v_q_pk"].stride(0), lyr["v_q_pk"].stride(1), lyr["v_q_sc"].stride(0), lyr["v_q_sc"].stride(1),
        lyr["res_k"].stride(0), lyr["res_k"].stride(1), lyr["res_v"].stride(0), lyr["res_v"].stride(1),
        c_q10.ws_m.stride(0), c_q10.ws_m.stride(1), c_q10.ws_l.stride(0), c_q10.ws_l.stride(1),
        c_q10.ws_acc.stride(0), c_q10.ws_acc.stride(1), c_q10.ws_acc.stride(2),
        GROUP_SIZE=g, HEAD_DIM=hd, BLOCK_D=bd, TILE_N=tn, NUM_SPLITS=ns, RES_CAP=int(lyr["res_cap"]), num_warps=nw,
    )
    bundle["stage2_combine"][(hq,)](
        c_q10.ws_m, c_q10.ws_l, c_q10.ws_acc, out_2d,
        c_q10.ws_m.stride(0), c_q10.ws_m.stride(1), c_q10.ws_l.stride(0), c_q10.ws_l.stride(1),
        c_q10.ws_acc.stride(0), c_q10.ws_acc.stride(1), c_q10.ws_acc.stride(2),
        out_2d.stride(0), out_2d.stride(1),
        HEAD_DIM=hd, BLOCK_D=bd, NUM_SPLITS=ns, num_warps=2 if bd <= 128 else 4,
    )

def _find_attn_modules(model):
    for cand in (
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
    ):
        if cand is not None and len(cand) > 0:
            out = []
            for li, lyr in enumerate(cand):
                att = getattr(lyr, "self_attn", None) or getattr(lyr, "self_attention", None) or getattr(lyr, "attn", None) or getattr(lyr, "attention", None)
                if att is not None: out.append((li, att))
            return out
    raise RuntimeError("Could not locate decoder layers")

_P34 = {
    "mode": "native",  # native | observe_w32 | custom_decode
    "w32_by_li": {},
    "wrap_obj": None,
    "base_obj": None,
    "arm": "V11",      # V11 | V00 | q10 | fp16_splitk
    "bundle": None,
    "out_bufs": [],
    "use_splits": PRIMARY_S,
    "li_map": {},
    "seq_cursor": 0,
    "abs_pos": 0,
    "do_append": True,
    "obs_tail_q": 32,
}

def _p34_custom_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    if _P34["mode"] == "custom_decode":
        li_m = int(getattr(module, "layer_idx", -1))
        si = _P34["li_map"].get(li_m)
        if si is None:
            si = int(_P34["seq_cursor"]); _P34["seq_cursor"] = si + 1
        arm = _P34["arm"]; b = _P34["bundle"]; ns = int(_P34["use_splits"])
        q2d = query[0, :, 0, :].contiguous()
        out2d = _P34["out_bufs"][si]
        if arm in ("V11", "V00"):
            w = _P34["wrap_obj"]
            if _P34["do_append"]:
                w.launch_append_one_step_graph_safe(si, key[0, :, 0, :].contiguous(), value[0, :, 0, :].contiguous(), int(_P34["abs_pos"]), b)
            w.launch_decode_attention_static(si, q2d, out2d, arm=arm, num_splits=ns, bundle=b, sm_scale=sc)
            return out2d.reshape(1, int(q2d.shape[0]), 1, int(q2d.shape[1])), None
        elif arm == "q10":
            c = _P34["base_obj"]
            if _P34["do_append"]:
                lyr = c.layers[si]; hkv = int(lyr["h_kv"]); hd = int(lyr["head_dim"]); bd = 1 << (hd - 1).bit_length()
                k2d = key[0, :, 0, :].contiguous(); v2d = value[0, :, 0, :].contiguous()
                b["ring_append"][(hkv,)](k2d, v2d, lyr["res_k"], lyr["res_v"], lyr["res_head"], lyr["res_len"], lyr["res_pos"], int(_P34["abs_pos"]),
                    k2d.stride(0), k2d.stride(1), v2d.stride(0), v2d.stride(1), lyr["res_k"].stride(0), lyr["res_k"].stride(1),
                    lyr["res_v"].stride(0), lyr["res_v"].stride(1), lyr["res_pos"].stride(0), lyr["res_pos"].stride(1),
                    HEAD_DIM=hd, BLOCK_D=bd, RES_CAP=int(lyr["res_cap"]), num_warps=2 if bd <= 128 else 4)
                b["conditional_flush_q10"][(hkv,)](lyr["res_k"], lyr["res_v"], lyr["res_head"], lyr["res_len"], lyr["cu_q_blocks"], lyr["cur_q_blocks"], lyr["cap_q_blocks"],
                    lyr["k_q_pk"], lyr["k_q_sc"], lyr["k_q_mn"], lyr["v_q_pk"], lyr["v_q_sc"], lyr["v_q_mn"],
                    lyr["res_k"].stride(0), lyr["res_k"].stride(1), lyr["res_v"].stride(0), lyr["res_v"].stride(1),
                    lyr["k_q_pk"].stride(0), lyr["k_q_pk"].stride(1), lyr["k_q_sc"].stride(0), lyr["k_q_sc"].stride(1),
                    lyr["v_q_pk"].stride(0), lyr["v_q_pk"].stride(1), lyr["v_q_sc"].stride(0), lyr["v_q_sc"].stride(1),
                    HEAD_DIM=hd, G_D=int(lyr["g_d"]), RES_CAP=int(lyr["res_cap"]), FLUSH_THRESH=c.flush_thresh, num_warps=4)
            _launch_q10_static(b, c, si, q2d, out2d, ns, sm_scale=sc)
            return out2d.reshape(1, int(q2d.shape[0]), 1, int(q2d.shape[1])), None
        else:
            pc = _P34["base_obj"]; lyr = pc.layers[si]
            if _P34["do_append"]:
                pc.append_one_step(si, key[0, :, 0, :].contiguous(), value[0, :, 0, :].contiguous(), abs_pos=int(_P34["abs_pos"]), use_triton_append=True)
            hd = int(lyr["head_dim"]); hkv = int(lyr["h_kv"]); g = int(q2d.shape[0]) // hkv
            _launch_fp16_sk(b, q2d, out2d, lyr["k_flat"], lyr["v_flat"], lyr["cu_seqlens_k"], lyr["cur_lens"], pc.ws_m, pc.ws_l, pc.ws_acc, g, hd, ns, sm_scale=sc)
            return out2d.reshape(1, int(q2d.shape[0]), 1, hd), None

    if _P34["mode"] == "observe_w32":
        li_m = int(getattr(module, "layer_idx", -1))
        h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
        tq = int(query.shape[-2]); tk = int(key.shape[-2]); tail = min(int(_P34["obs_tail_q"]), tq)
        qt = query[:, :, -tail:, :].float()
        ke_t = key.repeat_interleave(nr, dim=1) if nr > 1 else key
        ve_t = value.repeat_interleave(nr, dim=1) if nr > 1 else value
        scores = torch.matmul(qt, ke_t.float().transpose(-1, -2)) * sc
        if tail > 1:
            pos_q = torch.arange(tk - tail, tk, device=scores.device)[:, None]
            pos_k = torch.arange(0, tk, device=scores.device)[None, :]
            scores = scores.masked_fill(pos_k > pos_q, float("-inf"))
        w_sum = torch.nan_to_num(torch.softmax(scores, dim=-1), 0.0, 0.0, 0.0).sum(dim=2)[0]
        w_kvh = w_sum.reshape(h_kv, nr, tk).sum(dim=1) if nr > 1 else w_sum
        if li_m not in _P34["w32_by_li"]:
            _P34["w32_by_li"][li_m] = w_kvh.detach().cpu().numpy().astype(np.float32)
        del qt, scores, w_sum, w_kvh
        attn_out = torch.nn.functional.scaled_dot_product_attention(query, ke_t, ve_t, attn_mask=attention_mask, is_causal=(attention_mask is None and tq > 1), scale=sc)
        return attn_out.transpose(1, 2).contiguous(), None

    h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
    ke_t = key.repeat_interleave(nr, dim=1) if nr > 1 else key
    ve_t = value.repeat_interleave(nr, dim=1) if nr > 1 else value
    attn_out = torch.nn.functional.scaled_dot_product_attention(query, ke_t, ve_t, attn_mask=attention_mask, is_causal=(attention_mask is None and int(query.shape[-2]) > 1), scale=sc)
    return attn_out.transpose(1, 2).contiguous(), None

def _register_p34():
    try: ALL_ATTENTION_FUNCTIONS.register("omri_p34", _p34_custom_attn)
    except Exception: ALL_ATTENTION_FUNCTIONS["omri_p34"] = _p34_custom_attn

def _set_attn_impl(model, impl_name):
    if hasattr(model, "set_attn_implementation"):
        try: model.set_attn_implementation(impl_name); return
        except Exception: pass
    if hasattr(model, "config"): model.config._attn_implementation = impl_name
    for _, m in _find_attn_modules(model):
        if hasattr(m, "config"): m.config._attn_implementation = impl_name

def _prefill_sdpa_chunked(model, input_ids, want_w32=False, chunk_size=1024):
    T = int(input_ids.shape[1]); dc = DynamicCache()
    _P34["w32_by_li"] = {}; _P34["mode"] = "native"; _set_attn_impl(model, "sdpa")
    pos = 0
    while pos < T:
        end = min(T, pos + chunk_size)
        if end == T and want_w32:
            _P34["mode"] = "observe_w32"; _set_attn_impl(model, "omri_p34")
        inp = input_ids[:, pos:end]
        try: out = call_model_with_cache(model, input_ids=inp, cache_obj=dc, use_cache=True, logits_to_keep=1)
        except TypeError: out = call_model_with_cache(model, input_ids=inp, cache_obj=dc, use_cache=True)
        pkv_out = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
        if pkv_out is not None: dc = pkv_out
        logits_last = out.logits[0, -1].detach()
        del out; pos = end
    _P34["mode"] = "native"; _set_attn_impl(model, "sdpa")
    lc = []
    if hasattr(dc, "layers") and dc.layers:
        for li, lobj in enumerate(dc.layers):
            lc.append((li, lobj.keys.detach().contiguous(), lobj.values.detach().contiguous()))
    elif hasattr(dc, "key_cache") and len(dc.key_cache) > 0:
        for li in range(len(dc.key_cache)):
            lc.append((li, dc.key_cache[li].detach().contiguous(), dc.value_cache[li].detach().contiguous()))
    else:
        for li, kv in enumerate(dc):
            lc.append((li, kv[0].detach().contiguous(), kv[1].detach().contiguous()))
    w32_list = [_P34["w32_by_li"].get(li) for (li, _, _) in lc]
    if want_w32: assert all(w is not None for w in w32_list)
    return logits_last, lc, w32_list

def _run_shard():
    t_start = time.time()
    launch_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prereg_utc = str(SPEC["prereg_published_utc"])
    assert launch_utc > prereg_utc, f"PREREG_TIMESTAMP_VIOLATION: {launch_utc} <= {prereg_utc}"

    # Verify BOTH module hashes on-device!
    p33_sha = hashlib.sha256(pathlib.Path(rint4.__file__).read_bytes()).hexdigest()
    p34_sha = hashlib.sha256(pathlib.Path(gqa34.__file__).read_bytes()).hexdigest()
    assert p33_sha == SPEC["expected_p33_sha256"], f"P33_SHA_MISMATCH {p33_sha}"
    assert p34_sha == SPEC["expected_p34_sha256"], f"P34_SHA_MISMATCH {p34_sha}"

    corpus_bytes = pathlib.Path("/tmp/omri_paper32_corpus_2026_v3.json").read_bytes()
    assert hashlib.sha256(corpus_bytes).hexdigest() == CORPUS_V3_SHA_EXP
    pip_raw = subprocess.check_output([sys.executable, "-m", "pip", "freeze"]).decode("utf-8", errors="replace").replace("\r\n", "\n")
    pip_lines_sha = hashlib.sha256("\n".join(sorted(x for x in pip_raw.splitlines() if x.strip())).encode("utf-8")).hexdigest()
    gpu_uuid = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]).decode("utf-8").strip().splitlines()[0]
    gpu_name = torch.cuda.get_device_name(0)
    cap = list(torch.cuda.get_device_capability(0))

    mid = SPEC["model_id"]; fid = SPEC["family_id"]; rev = SPEC.get("revision") or SPEC.get("revision_pinned")
    hq = int(SPEC["hq"]); hkv = int(SPEC["hkv"]); hd = int(SPEC["hd"]); nl = int(SPEC["nl"])
    g_ratio = hq // hkv
    cfg_qt = gqa34.select_q_tile_config(hd, g_ratio)
    perm_seed = rint4.derive_per_model_perm_seed(fid, mid)
    rng_perm = np.random.default_rng(perm_seed)
    bundle = gqa34.get_triton_gqa_fused_kernels()
    assert bundle is not None

    result = {
        "family_id": fid, "model_id": mid, "canonical_org": SPEC["canonical_org"], "attn_group": SPEC["attn_group"],
        "revision": rev, "hq": hq, "hkv": hkv, "hd": hd, "nl": nl, "group_size": g_ratio,
        "q_tile_cfg": cfg_qt, "primary_num_splits": PRIMARY_S,
        "shard_launch_utc": launch_utc, "prereg_published_utc": prereg_utc, "prereg_doi": SPEC["prereg_doi"],
        "frozen_p33_sha256": p33_sha, "prereg_p34_sha256": p34_sha, "perm_seed": int(perm_seed),
        "gpu_name": gpu_name, "gpu_uuid": gpu_uuid, "gpu_cap": cap,
        "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "pip_freeze_lines_sha256": pip_lines_sha, "pip_freeze_lf": pip_raw, "status": "RUNNING",
    }

    # ============================================================
    # BLOCK A: 2x2x2 Factorial + Q10 + FP16_SplitK (matched S=32!)
    # ============================================================
    ratios_8 = [0.40, 0.60, 0.80, 1.00, 1.15, 1.35, 1.45, 1.25]
    head_fracs = [ratios_8[i % len(ratios_8)] for i in range(hkv)]
    mean_f = sum(head_fracs) / len(head_fracs)
    head_fracs = [x / mean_f for x in head_fracs]

    iso_grid = {}
    kernel_regs = {}
    q_iso = torch.randn((hq, hd), dtype=torch.float16, device="cuda")
    out_iso = torch.empty((hq, hd), dtype=torch.float16, device="cuda")

    for K in (2048, 4096, 8192):
        lens = [max(32, int(round(K * f))) for f in head_fracs]
        ks = [torch.randn((ln, hd), dtype=torch.float16, device="cuda") for ln in lens]
        vs = [torch.randn((ln, hd), dtype=torch.float16, device="cuda") for ln in lens]
        c_base = build_fast_ragged_int4_cache([(ks, vs)], axis_k="per_channel", slack_per_head=32, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
        wrap = gqa34.CoalescedRaggedInt4KVCache(c_base, coal_k=True, drop_orig_k=False)
        c_q10 = build_fast_ragged_int4_cache([(ks, vs)], axis_k="per_token", slack_per_head=32, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
        kf, vf, cu_t, len_t = _build_fp16_flat_buffers(lens, ks, vs)

        # Bit-exact transpose & tol=0 byte check (drop_orig equivalent)
        k_back = gqa34.transpose_k_pk_coal_to_orig(wrap.k_q_pk_c[0])
        tx_bitexact = bool(torch.equal(c_base.layers[0]["k_q_pk"], k_back))
        assert tx_bitexact
        sa_v00 = c_base.storage_audit()
        ab_k = rint4.compute_ragged_int4_layer_bytes(lens, hd, axis_k="per_channel", slack_per_head=32, h_q=hq)
        assert int(sa_v00["kv_backing_storage_bytes"]) == int(ab_k["int4_backing_kv_bytes"])
        assert int(wrap.k_q_pk_c[0].nbytes) == int(c_base.layers[0]["k_q_pk"].nbytes)

        arms_call = {
            "V00": lambda: wrap.launch_decode_attention_static(0, q_iso, out_iso, arm="V00", num_splits=PRIMARY_S, bundle=bundle),
            "V10": lambda: wrap.launch_decode_attention_static(0, q_iso, out_iso, arm="V10", num_splits=PRIMARY_S, bundle=bundle),
            "V01": lambda: wrap.launch_decode_attention_static(0, q_iso, out_iso, arm="V01", num_splits=PRIMARY_S, bundle=bundle),
            "V11": lambda: wrap.launch_decode_attention_static(0, q_iso, out_iso, arm="V11", num_splits=PRIMARY_S, bundle=bundle),
            "Q10": lambda: _launch_q10_static(bundle, c_q10, 0, q_iso, out_iso, PRIMARY_S),
            "FP16_SplitK": lambda: _launch_fp16_sk(bundle, q_iso, out_iso, kf, vf, cu_t, len_t, c_base.ws_m, c_base.ws_l, c_base.ws_acc, g_ratio, hd, PRIMARY_S),
        }
        arm_list = list(arms_call.keys())
        # Warmup & capture CUDA graphs for all 6 arms (private mempool per K!)
        graphs = {}
        mpool = torch.cuda.graph_pool_handle()
        for an in arm_list:
            for _ in range(6): arms_call[an]()
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, pool=mpool):
                arms_call[an]()
            for _ in range(4): cg.replay()
            torch.cuda.synchronize()
            graphs[an] = cg

        # Collect n_regs / n_spills once at K=8192 directly from CompiledKernel return
        if K == 8192:
            for an in ("V00", "V10", "V01", "V11"):
                _, ck = arms_call[an]()
                kernel_regs[an] = {"n_regs": int(ck.n_regs) if hasattr(ck, "n_regs") else None, "n_spills": int(ck.n_spills) if hasattr(ck, "n_spills") else None}
                assert int(getattr(ck, "n_spills", 0) or 0) == 0, f"SPILL DETECTED {fid} {an}: {ck.n_spills}"

        # Interleaved 24 reps: BOTH graph & eager CUDA Event timing + single-shot wall clock!
        s_graph = {a: [] for a in arm_list}
        s_eager = {a: [] for a in arm_list}
        s_wall_eager = {a: [] for a in arm_list}
        s_wall_graph = {a: [] for a in arm_list}
        for _ in range(24):
            for ai in rng_perm.permutation(len(arm_list)):
                an = arm_list[int(ai)]
                # Graph replay (event + wall)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); graphs[an].replay(); e1.record(); torch.cuda.synchronize()
                s_wall_graph[an].append((time.perf_counter() - t0) * 1e3)
                s_graph[an].append(float(e0.elapsed_time(e1)))
                # Eager launch (event + wall)
                t0 = time.perf_counter()
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); arms_call[an](); e1.record(); torch.cuda.synchronize()
                s_wall_eager[an].append((time.perf_counter() - t0) * 1e3)
                s_eager[an].append(float(e0.elapsed_time(e1)))

        entry = {
            "lens": lens, "k_mean_actual": float(np.mean(lens)),
            "k_transpose_bitexact": tx_bitexact,
            "bytes_tol0_verified": True,
            "kv_backing_int4_bytes": int(sa_v00["kv_backing_storage_bytes"]),
            "kv_backing_fp16_rect_bytes": int(ab_k["fp16_rect_padded_backing_bytes"]),
            "median_event_ms_graph": {a: round(float(np.median(v)), 5) for a, v in s_graph.items()},
            "median_event_ms_eager": {a: round(float(np.median(v)), 5) for a, v in s_eager.items()},
            "median_wall_ms_graph": {a: round(float(np.median(v)), 5) for a, v in s_wall_graph.items()},
            "median_wall_ms_eager": {a: round(float(np.median(v)), 5) for a, v in s_wall_eager.items()},
            "graph_V11_over_FP16": _paired_boot_ratio(s_graph["V11"], s_graph["FP16_SplitK"], seed=perm_seed + K),
            "graph_V11_over_V00": _paired_boot_ratio(s_graph["V11"], s_graph["V00"], seed=perm_seed + K + 1),
            "graph_V10_over_V00": _paired_boot_ratio(s_graph["V10"], s_graph["V00"], seed=perm_seed + K + 2),
            "graph_V01_over_V00": _paired_boot_ratio(s_graph["V01"], s_graph["V00"], seed=perm_seed + K + 3),
            "graph_V11_over_Q10": _paired_boot_ratio(s_graph["V11"], s_graph["Q10"], seed=perm_seed + K + 4),
            "eager_V11_over_FP16": _paired_boot_ratio(s_eager["V11"], s_eager["FP16_SplitK"], seed=perm_seed + K + 5),
            "wall_graph_V11_over_FP16": _paired_boot_ratio(s_wall_graph["V11"], s_wall_graph["FP16_SplitK"], seed=perm_seed + K + 6),
            "wall_V11_graph_over_eager": _paired_boot_ratio(s_wall_graph["V11"], s_wall_eager["V11"], seed=perm_seed + K + 7),
        }
        if K == 8192:
            prof_k = {}
            for an in ("V00", "V11", "Q10", "FP16_SplitK"):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as pr:
                    for _ in range(5): graphs[an].replay()
                    torch.cuda.synchronize()
                tot_us = sum(float(getattr(ev, "device_time_total", 0.0) or getattr(ev, "cuda_time_total", 0.0) or 0.0) for ev in pr.key_averages())
                prof_k[an] = {"cuda_total_us_5reps": round(tot_us, 2), "mean_us_per_rep": round(tot_us / 5.0, 2)}
            entry["profiler_separate_pass_graph"] = prof_k
        iso_grid[str(K)] = entry
        del graphs, c_base, wrap, c_q10, ks, vs, kf, vf, cu_t, len_t
        gc.collect(); torch.cuda.empty_cache()

    result["iso_grid"] = iso_grid
    result["triton_kernel_regs_spills"] = kernel_regs
    result["H1_iso_k8192_graph_log_lat_v11_over_fp16_splitk"] = iso_grid["8192"]["graph_V11_over_FP16"]["mean_log_ratio"]
    result["H3_iso_k8192_graph_log_lat_v11_over_v00"] = iso_grid["8192"]["graph_V11_over_V00"]["mean_log_ratio"]
    print(f"[BLOCK A OK] {fid} H1={result['H1_iso_k8192_graph_log_lat_v11_over_fp16_splitk']:+.4f} "
          f"H3={result['H3_iso_k8192_graph_log_lat_v11_over_v00']:+.4f} "
          f"V11/V00/FP16(8K,g)={iso_grid['8192']['median_event_ms_graph']['V11']:.4f}/"
          f"{iso_grid['8192']['median_event_ms_graph']['V00']:.4f}/"
          f"{iso_grid['8192']['median_event_ms_graph']['FP16_SplitK']:.4f}ms", flush=True)

    # ============================================================
    # LOAD MODEL (1x T4 FP16, 0 B CPU offload!)
    # ============================================================
    _register_p34()
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, torch_dtype=torch.float16, attn_implementation="sdpa", trust_remote_code=False).cuda().eval()
    assert all(p.device.type == "cuda" for p in model.parameters()), "CPU_OFFLOAD_DETECTED"

    GENRES_3 = ("PROSE", "CODE", "JSONLOG")
    corpus_v3 = pb32.load_p32_corpus_2026_v3("/tmp/omri_paper32_corpus_2026_v3.json", CORPUS_V3_SHA_EXP)
    enc, dec, tok_backend, pool_obj = None, None, "unknown", None
    for tn, loader in (
        ("AutoTokenizer(fast)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False)),
        ("tokenizers.Tokenizer", lambda: __import__("tokenizers").Tokenizer.from_file(hf_hub_download(repo_id=mid, filename="tokenizer.json", revision=rev))),
        ("AutoTokenizer(slow)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False, use_fast=False)),
    ):
        try:
            tk = loader()
            if tn == "tokenizers.Tokenizer":
                e_f = lambda s, _t=tk: list(_t.encode(str(s), add_special_tokens=False).ids)
                d_f = lambda ids, _t=tk: str(_t.decode([int(x) for x in ids], skip_special_tokens=False))
            else:
                e_f = lambda s, _t=tk: list(_t.encode(str(s), add_special_tokens=False))
                d_f = lambda ids, _t=tk: str(_t.decode([int(x) for x in ids], skip_special_tokens=False))
            po = pb29.verify_single_token_ascii_pool(e_f, d_f, min_tokens=40)
            if po["eligible"]:
                enc, dec, tok_backend, pool_obj = e_f, d_f, tn, po; break
        except Exception:
            continue
    if enc is None:
        import sentencepiece as _spm
        sp = _spm.SentencePieceProcessor(model_file=hf_hub_download(repo_id=mid, filename="tokenizer.model", revision=rev))
        e_f = lambda s, _s=sp: [int(x) for x in _s.EncodeAsIds(str(s))]
        d_f = lambda ids, _s=sp: str(_s.DecodeIds([int(x) for x in ids]))
        po = pb29.verify_single_token_ascii_pool(e_f, d_f, min_tokens=40)
        if po["eligible"]: enc, dec, tok_backend, pool_obj = e_f, d_f, "SentencePieceProcessor", po
    assert pool_obj is not None and pool_obj["eligible"]
    result["tok_backend"] = tok_backend

    _sh_ord = {g: list(range(len(corpus_v3[g]))) for g in GENRES_3}
    _r0 = _rnd_ord.Random(SEED_GATE_4K)
    for _g in GENRES_3: _r0.shuffle(_sh_ord[_g])
    _sh_cur = {g: 0 for g in GENRES_3}
    gate_4k = pb32.build_p32_zero_wrap_items(enc, dec, pool_obj["pool"], corpus_v3, n_per_genre=N_GATE_PER_GENRE, n_distractors=15, target_len=T_CTX_4K, recent_keep=500, seed=SEED_GATE_4K, shared_genre_cursors=_sh_cur, shared_genre_orders=_sh_ord)
    eval_4k = pb32.build_p32_zero_wrap_items(enc, dec, pool_obj["pool"], corpus_v3, n_per_genre=N_EVAL_PER_GENRE, n_distractors=15, target_len=T_CTX_4K, recent_keep=500, seed=SEED_EVAL_4K, shared_genre_cursors=_sh_cur, shared_genre_orders=_sh_ord)
    bank_gate = [dict(it, genre=g) for g in GENRES_3 for it in gate_4k[g]]
    bank_eval = [dict(it, genre=g) for g in GENRES_3 for it in eval_4k[g]]
    result["bank4k_p34_sha256"] = pb32.compute_bank4k_sha256(bank_gate, bank_eval)
    result["bank4k_matches_p33"] = (result["bank4k_p34_sha256"] == SPEC.get("bank4k_sha256_pre_doi", ""))

    # ============================================================
    # BLOCK B: Fidelity Gate — Equal-Byte K=2048 KL_full (V11 vs V00 vs FP16_bm!)
    # ============================================================
    q_sl_max = max(len(it["query_ids"]) for it in bank_eval) + 2
    k_bm_2048 = _extract_k_matched_fp16_budget(2048, hkv, hd, slack_per_head=q_sl_max)
    kl_by_arm = {"v11_2048": [], "v00_2048": [], "fp16_bm_2048": []}
    bytes_p0 = {}
    saved_p0 = None

    def _run_l1_seq(arm_name, wrap_or_base, q_ids_seq, p_len_0, li_map):
        out_bufs = [torch.empty((hq, hd), dtype=torch.float16, device="cuda") for _ in range(nl)]
        _P34["mode"] = "custom_decode"; _P34["arm"] = arm_name; _P34["bundle"] = bundle
        _P34["out_bufs"] = out_bufs; _P34["use_splits"] = PRIMARY_S; _P34["li_map"] = li_map
        _P34["do_append"] = True
        if arm_name in ("V11", "V00"):
            _P34["wrap_obj"] = wrap_or_base; _P34["base_obj"] = wrap_or_base.base
        else:
            _P34["wrap_obj"] = None; _P34["base_obj"] = wrap_or_base
        _set_attn_impl(model, "omri_p34")
        lg = None
        for qi, qtok in enumerate(q_ids_seq):
            _P34["seq_cursor"] = 0; _P34["abs_pos"] = p_len_0 + qi
            inp = torch.tensor([[int(qtok)]], dtype=torch.long, device="cuda")
            pos_ids = torch.tensor([[p_len_0 + qi]], dtype=torch.long, device="cuda")
            try: out = model(input_ids=inp, position_ids=pos_ids, use_cache=False)
            except Exception: out = model(input_ids=inp, use_cache=False)
            lg = out.logits[0, -1].detach()
        _P34["mode"] = "native"; _set_attn_impl(model, "sdpa")
        return lg

    with torch.no_grad():
        for idx_p, it in enumerate(bank_eval):
            p_ids = list(it["prefix_ids"]); q_ids = list(it["query_ids"]); p_len = len(p_ids)
            ids_pref = torch.tensor([p_ids], dtype=torch.long, device="cuda")
            _, lc_pref, w32_pref = _prefill_sdpa_chunked(model, ids_pref, want_w32=True, chunk_size=1024)
            dc_ref = DynamicCache()
            for si, (li, kt, vt) in enumerate(lc_pref): dc_ref.update(kt.clone(), vt.clone(), li)
            _P34["mode"] = "native"; _set_attn_impl(model, "sdpa")
            out_ref = call_model_with_cache(model, input_ids=torch.tensor([q_ids], dtype=torch.long, device="cuda"), cache_obj=dc_ref, use_cache=True)
            z_ref = out_ref.logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
            del out_ref, dc_ref

            li_map = {int(li): si for si, (li, _, _) in enumerate(lc_pref)}
            keeps_2048, _ = _build_adakv_keep_sets(w32_pref, k_mean=2048, sink_keep=4, alpha=0.25)
            keeps_bm2048, _ = _build_adakv_keep_sets(w32_pref, k_mean=k_bm_2048, sink_keep=4, alpha=0.25)
            if idx_p == 0:
                saved_p0 = (p_ids, q_ids, [(li, kt.cpu(), vt.cpu()) for (li, kt, vt) in lc_pref], w32_pref, keeps_2048)

            # V11 & V00 share identical quantized cache (drop_orig_k=False strictly for dual-arm eval; bytes checked via storage_audit_exact!)
            kv_2k = _build_kv_lists_from_lc(lc_pref, keeps_2048)
            c_int4_a = build_fast_ragged_int4_cache(kv_2k, axis_k="per_channel", slack_per_head=q_sl_max, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
            w_a = gqa34.CoalescedRaggedInt4KVCache(c_int4_a, coal_k=True, drop_orig_k=False)
            c_int4_b = build_fast_ragged_int4_cache(kv_2k, axis_k="per_channel", slack_per_head=q_sl_max, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
            w_b = gqa34.CoalescedRaggedInt4KVCache(c_int4_b, coal_k=False, drop_orig_k=False)
            b_v11 = int(w_a.storage_audit_exact()["kv_backing_storage_bytes"])
            b_v00 = int(c_int4_b.storage_audit()["kv_backing_storage_bytes"])
            assert b_v11 == b_v00, f"TOL0_FAIL v11={b_v11} v00={b_v00}"
            lg_v11 = _run_l1_seq("V11", w_a, q_ids, p_len, li_map)
            lg_v00 = _run_l1_seq("V00", w_b, q_ids, p_len, li_map)
            kl_by_arm["v11_2048"].append(float(compute_fp64_full_kl_no_eps(z_ref, lg_v11.float().cpu().numpy().astype(np.float64))["kl_full_nats"]))
            kl_by_arm["v00_2048"].append(float(compute_fp64_full_kl_no_eps(z_ref, lg_v00.float().cpu().numpy().astype(np.float64))["kl_full_nats"]))
            del c_int4_a, w_a, c_int4_b, w_b, kv_2k

            kv_bm = _build_kv_lists_from_lc(lc_pref, keeps_bm2048)
            c_fp16 = SplitKRaggedKVCache(kv_bm, slack_per_head=q_sl_max, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
            b_fp = int(c_fp16.storage_audit()["kv_backing_storage_bytes"])
            assert b_fp >= b_v11
            lg_fp = _run_l1_seq("fp16_splitk", c_fp16, q_ids, p_len, li_map)
            kl_by_arm["fp16_bm_2048"].append(float(compute_fp64_full_kl_no_eps(z_ref, lg_fp.float().cpu().numpy().astype(np.float64))["kl_full_nats"]))
            if idx_p == 0:
                bytes_p0 = {"v11_2048": b_v11, "v00_2048": b_v00, "fp16_bm_2048": b_fp}
            del c_fp16, kv_bm, lc_pref
            if (idx_p + 1) % 6 == 0:
                gc.collect(); torch.cuda.empty_cache()

    kl_m = {k: float(np.mean(v)) for k, v in kl_by_arm.items()}
    result["fidelity_gate_k2048"] = {
        "kl_means": {k: round(v, 6) for k, v in kl_m.items()},
        "eqbyte_v11_minus_fp16bm": round(kl_m["v11_2048"] - kl_m["fp16_bm_2048"], 6),
        "eqbyte_v00_minus_fp16bm": round(kl_m["v00_2048"] - kl_m["fp16_bm_2048"], 6),
        "dkl_v11_minus_v00": round(kl_m["v11_2048"] - kl_m["v00_2048"], 6),
        "bytes_p0": bytes_p0,
        "bytes_tol0_v11_eq_v00": (bytes_p0["v11_2048"] == bytes_p0["v00_2048"]),
        "k_bytes_matched_2048": int(k_bm_2048),
    }
    print(f"[BLOCK B OK] {fid}: V11-FP16bm={kl_m['v11_2048']-kl_m['fp16_bm_2048']:+.4f} "
          f"V11-V00={kl_m['v11_2048']-kl_m['v00_2048']:+.6f} tol0=True", flush=True)

    # ============================================================
    # BLOCK C: Full-Model E2E-16 K=2048 Matched CUDA-Graph Harness (H2!)
    # ============================================================
    p0_ids, p0_q_ids, p0_lc_cpu, p0_w32, keeps_e2e = saved_p0
    p0_lc = [(li, kt.cuda(), vt.cuda()) for (li, kt, vt) in p0_lc_cpu]
    del saved_p0, p0_lc_cpu
    li_map = {int(li): si for si, (li, _, _) in enumerate(p0_lc)}
    kv_e2e = _build_kv_lists_from_lc(p0_lc, keeps_e2e)
    del p0_lc; torch.cuda.empty_cache()

    # Fixed forced 16-token continuation (identical token IDs across ALL arms -> zero argmax divergence!)
    seed_tok = int(p0_q_ids[0])
    forced_ids = [int(p0_q_ids[i % len(p0_q_ids)]) for i in range(16)]
    abs_start = len(p0_ids)
    inps_static = [torch.tensor([[t]], dtype=torch.long, device="cuda") for t in forced_ids]
    poss_static = [torch.tensor([[abs_start + i]], dtype=torch.long, device="cuda") for i in range(16)]
    out_bufs_e2e = [torch.empty((hq, hd), dtype=torch.float16, device="cuda") for _ in range(nl)]

    # Build one reusable cache per arm (V11 uses drop_orig_k=True for true memory footprint!)
    c_v11_b = build_fast_ragged_int4_cache(kv_e2e, axis_k="per_channel", slack_per_head=18, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
    w_v11 = gqa34.CoalescedRaggedInt4KVCache(c_v11_b, coal_k=True, drop_orig_k=True)
    c_v00_b = build_fast_ragged_int4_cache(kv_e2e, axis_k="per_channel", slack_per_head=18, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
    w_v00 = gqa34.CoalescedRaggedInt4KVCache(c_v00_b, coal_k=False, drop_orig_k=False)
    c_q10_e = build_fast_ragged_int4_cache(kv_e2e, axis_k="per_token", slack_per_head=18, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
    c_fp16_e = SplitKRaggedKVCache(kv_e2e, slack_per_head=18, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
    del kv_e2e; torch.cuda.empty_cache()

    # Snapshots of mutable KV ring/pointer tensors so every replay starts from exact identical K=2048 state!
    def _snap_int4(c_obj):
        return [{k: l[k].clone() for k in ("cur_q_blocks", "res_head", "res_len", "res_k", "res_v", "res_pos")} for l in c_obj.layers]
    def _rest_int4(c_obj, snap):
        for l, s in zip(c_obj.layers, snap):
            for k, v in s.items(): l[k].copy_(v)
    def _snap_fp16(c_obj):
        return [(l["cur_lens"].clone(), list(l["cur_lens_py"]), int(l["steps_appended"])) for l in c_obj.layers]
    def _rest_fp16(c_obj, snap):
        for l, (tl, lp, sa) in zip(c_obj.layers, snap):
            l["cur_lens"].copy_(tl)
            l["cur_lens_py"] = list(lp)
            l["steps_appended"] = sa

    sn_v11 = _snap_int4(c_v11_b); sn_v00 = _snap_int4(c_v00_b); sn_q10 = _snap_int4(c_q10_e); sn_fp16 = _snap_fp16(c_fp16_e)

    def _reset_arm(an):
        if an == "V11": _rest_int4(c_v11_b, sn_v11)
        elif an == "V00": _rest_int4(c_v00_b, sn_v00)
        elif an == "q10": _rest_int4(c_q10_e, sn_q10)
        else: _rest_fp16(c_fp16_e, sn_fp16)

    def _run_16_eager(an):
        _P34["mode"] = "custom_decode"; _P34["arm"] = an; _P34["bundle"] = bundle
        _P34["out_bufs"] = out_bufs_e2e; _P34["use_splits"] = PRIMARY_S; _P34["li_map"] = li_map; _P34["do_append"] = True
        if an == "V11": _P34["wrap_obj"] = w_v11; _P34["base_obj"] = c_v11_b
        elif an == "V00": _P34["wrap_obj"] = w_v00; _P34["base_obj"] = c_v00_b
        elif an == "q10": _P34["wrap_obj"] = None; _P34["base_obj"] = c_q10_e
        else: _P34["wrap_obj"] = None; _P34["base_obj"] = c_fp16_e
        _set_attn_impl(model, "omri_p34")
        with torch.no_grad():
            for st in range(16):
                _P34["seq_cursor"] = 0; _P34["abs_pos"] = abs_start + st
                model(input_ids=inps_static[st], position_ids=poss_static[st], use_cache=False)

    e2e_arms = ["V11", "V00", "q10", "fp16_splitk"]
    # Warmup eager once on all 4 arms
    for an in e2e_arms:
        _reset_arm(an); _run_16_eager(an); torch.cuda.synchronize()

    # Attempt matched CUDA-Graph capture for ALL 4 arms (all-or-nothing -> zero asymmetric compare!)
    e2e_graphs = {}
    graph_ok = True; graph_err = ""
    mpool_e2e = torch.cuda.graph_pool_handle()
    try:
        for an in e2e_arms:
            _reset_arm(an); _run_16_eager(an); torch.cuda.synchronize()
            _reset_arm(an); torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, pool=mpool_e2e):
                _run_16_eager(an)
            torch.cuda.synchronize()
            e2e_graphs[an] = cg
    except Exception as ge:
        graph_ok = False; graph_err = f"{type(ge).__name__}: {str(ge)[:220]}"
        e2e_graphs = {}
        print(f"  [E2E GRAPH FALLBACK] {fid}: {graph_err}", flush=True)

    _P34["mode"] = "native"; _set_attn_impl(model, "sdpa")
    s_e2e_graph = {a: [] for a in e2e_arms}
    s_e2e_eager = {a: [] for a in e2e_arms}
    for _ in range(10):
        for ai in rng_perm.permutation(len(e2e_arms)):
            an = e2e_arms[int(ai)]
            if graph_ok:
                _reset_arm(an); torch.cuda.synchronize()
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); e2e_graphs[an].replay(); e1.record(); torch.cuda.synchronize()
                s_e2e_graph[an].append(float(e0.elapsed_time(e1)))
            _reset_arm(an); torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(); _run_16_eager(an); e1.record(); torch.cuda.synchronize()
            s_e2e_eager[an].append(float(e0.elapsed_time(e1)))

    _P34["mode"] = "native"; _set_attn_impl(model, "sdpa")
    prim_s = s_e2e_graph if graph_ok else s_e2e_eager
    result["e2e_2048"] = {
        "graph_capture_ok": graph_ok,
        "graph_error": graph_err,
        "median_ms_16tok_graph": {a: round(float(np.median(v)), 3) for a, v in s_e2e_graph.items()} if graph_ok else {},
        "median_ms_16tok_eager": {a: round(float(np.median(v)), 3) for a, v in s_e2e_eager.items()},
        "matched_V11_over_FP16": _paired_boot_ratio(prim_s["V11"], prim_s["fp16_splitk"], seed=perm_seed + 2048),
        "matched_V11_over_V00": _paired_boot_ratio(prim_s["V11"], prim_s["V00"], seed=perm_seed + 2049),
        "eager_V11_over_FP16": _paired_boot_ratio(s_e2e_eager["V11"], s_e2e_eager["fp16_splitk"], seed=perm_seed + 2050),
        "eager_V11_over_V00": _paired_boot_ratio(s_e2e_eager["V11"], s_e2e_eager["V00"], seed=perm_seed + 2051),
        "V11_graph_over_eager": _paired_boot_ratio(s_e2e_graph["V11"], s_e2e_eager["V11"], seed=perm_seed + 2052) if graph_ok else {},
        "kv_backing_v11_bytes": int(w_v11.storage_audit_exact()["kv_backing_storage_bytes"]),
        "kv_backing_v00_bytes": int(c_v00_b.storage_audit()["kv_backing_storage_bytes"]),
        "kv_backing_fp16_bytes": int(c_fp16_e.storage_audit()["kv_backing_storage_bytes"]),
    }
    result["H2_e2e16_k2048_graph_log_lat_v11_over_fp16_splitk"] = result["e2e_2048"]["matched_V11_over_FP16"]["mean_log_ratio"]
    result["peak_vram_gib"] = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 3)
    result["elapsed_sec"] = round(time.time() - t_start, 2)
    result["status"] = "OK"

    out_p = OUT_DIR / f"{re.sub(r'[^A-Za-z0-9._-]+', '__', mid)}.json"
    out_p.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"SHARD DONE {mid} status=OK g={graph_ok} H1={result['H1_iso_k8192_graph_log_lat_v11_over_fp16_splitk']:+.4f} "
          f"H2={result['H2_e2e16_k2048_graph_log_lat_v11_over_fp16_splitk']:+.4f} "
          f"H3={result['H3_iso_k8192_graph_log_lat_v11_over_v00']:+.4f} "
          f"vram={result['peak_vram_gib']:.2f}GiB {result['elapsed_sec']:.1f}s", flush=True)

try:
    _run_shard()
except Exception as exc:
    mid = SPEC["model_id"]
    err_obj = {
        "family_id": SPEC["family_id"], "model_id": mid,
        "status": "EXCL-OOM" if "out of memory" in str(exc).lower() else "ERROR",
        "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}",
        "shard_launch_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_p = OUT_DIR / f"{re.sub(r'[^A-Za-z0-9._-]+', '__', mid)}.json"
    out_p.write_text(json.dumps(err_obj, ensure_ascii=False), encoding="utf-8")
    print(f"SHARD DONE {mid} status={err_obj['status']} err={str(exc)[:220]}", flush=True)
'''


def _build_omri_bundle_b64() -> str:
    files: Dict[str, str] = {}
    for p in sorted((REPO_ROOT / "omri").rglob("*.py")):
        if p.name == "int4_gqa_fused_decode_mri.py":
            continue
        files[p.relative_to(REPO_ROOT).as_posix()] = p.read_text("utf-8")
    files["pyproject.toml"] = (
        "[build-system]\nrequires = ['setuptools']\nbuild-backend = 'setuptools.build_meta'\n"
        "[project]\nname = 'omri'\nversion = '1.3.3'\n"
        "[tool.setuptools.packages.find]\ninclude = ['omri*']\n"
    )
    return base64.b64encode(zlib.compress(json.dumps(files).encode("utf-8"), 9)).decode("ascii")


def _extract_text(res: Dict[str, Any]) -> str:
    parts: List[str] = []
    def _walk(x: Any) -> None:
        if isinstance(x, str): parts.append(x)
        elif isinstance(x, dict):
            for k, v in x.items():
                if k in ("text", "stdout", "output", "stderr", "value", "data", "content", "outputs"): _walk(v)
        elif isinstance(x, list):
            for it in x: _walk(it)
    _walk(res)
    return "\n".join(parts)


def _exec(tp: pathlib.Path, rt_name: str, sess: str, code: str, timeout: int = 180) -> Tuple[str, str]:
    last = ""
    for att in range(6):
        try:
            res = cm.call_colab_tool("execute_code", {"session": sess, "executionId": str(uuid.uuid4()), "code": code}, timeout=timeout, token_path=tp)
            txt = _extract_text(res)
            if res.get("error") or res.get("traceback"):
                raise RuntimeError(f"REMOTE_EXEC_ERR: {res.get('error')} {str(res.get('traceback'))[:400]}")
            return txt, sess
        except Exception as exc:
            last = str(exc)
            if "not found" in last.lower() or "expired" in last.lower():
                sess = str(cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip34-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)["name"])
            time.sleep(3.0 * (att + 1))
    raise RuntimeError(f"_exec failed: {last[:300]}")


def _upload_b64(tp: pathlib.Path, rt_name: str, sess: str, remote_path: str, raw: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    tmp_z = "/tmp/_up34.zlib.b64"
    _, sess = _exec(tp, rt_name, sess, f"import pathlib; pathlib.Path({tmp_z!r}).write_text('')", timeout=60)
    for i in range(0, len(b64), 240_000):
        _, sess = _exec(tp, rt_name, sess, f"open({tmp_z!r}, 'a').write({b64[i:i+240_000]!r})", timeout=90)
    _, sess = _exec(tp, rt_name, sess, f"import base64, pathlib, zlib; pathlib.Path({remote_path!r}).write_bytes(zlib.decompress(base64.b64decode(pathlib.Path({tmp_z!r}).read_text())))", timeout=90)
    return sess


def _download_b64(tp: pathlib.Path, rt_name: str, sess: str, remote_path: str) -> Tuple[bytes, str]:
    ln_txt, sess = _exec(tp, rt_name, sess, f"import base64, pathlib; d=base64.b64encode(pathlib.Path({remote_path!r}).read_bytes()).decode('ascii'); print('LEN='+str(len(d))); open('/tmp/_dl34.b64','w').write(d)", timeout=90)
    m = re.search(r"LEN=(\d+)", ln_txt); assert m
    tot = int(m.group(1)); chunks: List[str] = []
    for i in range(0, tot, 180_000):
        ct, sess = _exec(tp, rt_name, sess, f"s=open('/tmp/_dl34.b64').read()[{i}:{i+180_000}]; print('__B__'+s+'__E__')", timeout=90)
        mc = re.search(r"__B__([A-Za-z0-9+/=]+)__E__", ct); assert mc
        chunks.append(mc.group(1))
    return base64.b64decode("".join(chunks)), sess


def _discover_idle_gpu_tokens() -> List[pathlib.Path]:
    out: List[pathlib.Path] = []
    for tp in sorted(cm.CONFIG_DIR.glob("colab_cred*.json"), key=lambda p: p.name):
        if tp.name in SKIP_TOKENS:
            continue
        try:
            if cm.call_colab_tool("list_runtimes", {}, timeout=15, token_path=tp).get("runtimes"):
                continue
            specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=15, token_path=tp).get("runtimeSpecs") or []
            if any(s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU" for s in specs):
                out.append(tp)
        except Exception:
            continue
    return out


def _run_one_model(spec: Dict[str, Any], tok_q: "queue.Queue[pathlib.Path]", bundle_b64: str, files_map: Dict[str, bytes]) -> Dict[str, Any]:
    mid = spec["model_id"]; fid = spec["family_id"]
    out_file = SHARD_DIR / f"{_safe_name(mid)}.json"
    if out_file.is_file():
        old = json.loads(out_file.read_text("utf-8"))
        if old.get("status") == "OK":
            print(f"[SKIP DONE] {fid}", flush=True)
            return old

    tp = None; rt_name = ""; tried_tps: List[pathlib.Path] = []
    try:
        cr = None
        for _ in range(min(32, max(1, tok_q.qsize() + 2))):
            cand_tp = tok_q.get()
            try:
                specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=cand_tp).get("runtimeSpecs") or []
                elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
                if not elig:
                    tried_tps.append(cand_tp); continue
                chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
                with _CREATE_LOCK:
                    wait = 3.5 - (time.time() - _LAST_CREATE_TS[0])
                    if wait > 0: time.sleep(wait)
                    _LAST_CREATE_TS[0] = time.time()
                cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=cand_tp)
                tp = cand_tp; break
            except Exception as ce:
                print(f"  [SLOT SKIP] {cand_tp.name} for {fid}: {str(ce)[:90]}", flush=True)
                tried_tps.append(cand_tp)
        for back_tp in tried_tps: tok_q.put(back_tp)
        tried_tps.clear()
        assert tp is not None and cr is not None
        rt_name = str(cr["name"])
        sess = ""
        for _sa in range(8):
            try:
                if _sa > 0: time.sleep(min(20.0, 4.0 * _sa))
                sess = str(cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip34-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)["name"])
                break
            except Exception:
                pass
        assert sess
        fr_txt, sess = _exec(tp, rt_name, sess, "import torch; f,t=torch.cuda.mem_get_info(); print(f'FREE_GIB={f/1024**3:.2f}')", timeout=60)
        m_fr = re.search(r"FREE_GIB=([\d.]+)", fr_txt)
        free_gib = float(m_fr.group(1)) if m_fr else 0.0
        if free_gib < 12.5:
            raise RuntimeError(f"DIRTY_T4 free={free_gib:.2f}GiB")
        print(f"[LAUNCH] {fid} ({mid}) -> {tp.name} (free={free_gib:.2f}GiB)", flush=True)

        setup_code = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            f"pkg_b64 = {bundle_b64!r}",
            "pkg = pathlib.Path('/tmp/omri_p34_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
            "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('P34_SETUP_OK', flush=True)",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
        assert "P34_SETUP_OK" in out_s, out_s[-300:]

        for rpath, raw in files_map.items():
            sess = _upload_b64(tp, rt_name, sess, rpath, raw)
        # Copy pre-registered int4_gqa_fused_decode_mri.py into installed omri.instruments site-packages!
        _, sess = _exec(tp, rt_name, sess, "import pathlib, shutil, omri.instruments as oi; shutil.copyfile('/tmp/int4_gqa_fused_decode_mri.py', str(pathlib.Path(oi.__file__).parent / 'int4_gqa_fused_decode_mri.py')); print('COPIED_P34')", timeout=60)
        sess = _upload_b64(tp, rt_name, sess, "/tmp/omri_p34_spec.json", json.dumps(spec).encode("utf-8"))
        sess = _upload_b64(tp, rt_name, sess, "/tmp/run_p34_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))

        _, sess = _exec(tp, rt_name, sess, "import subprocess, sys, pathlib\nlog=open('/tmp/p34.log','w')\np=subprocess.Popen([sys.executable,'-B','-u','/tmp/run_p34_colab.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\npathlib.Path('/tmp/p34.pid').write_text(str(p.pid))\n", timeout=60)
        done = False; t0 = time.time()
        for pi in range(180):
            time.sleep(15.0)
            st_out, sess = _exec(tp, rt_name, sess, "import os, pathlib\npid=int(pathlib.Path('/tmp/p34.pid').read_text().strip())\nalive=False\ntry:\n os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\nexcept Exception: alive=False\nprint('ALIVE='+str(alive))\nprint('__T__')\nprint(pathlib.Path('/tmp/p34.log').read_text('utf-8',errors='replace')[-700:] if pathlib.Path('/tmp/p34.log').is_file() else '')\n", timeout=60)
            if "ALIVE=True" not in st_out or "SHARD DONE" in st_out:
                done = True; break
            if pi % 4 == 0:
                lns = [x for x in st_out.split("__T__")[-1].splitlines() if x.strip()]
                print(f"  [POLL {pi+1}] {fid} ({time.time()-t0:.0f}s): {lns[-1][:105] if lns else '...'}", flush=True)
        assert done, f"Timeout waiting for {fid}"

        raw_b, sess = _download_b64(tp, rt_name, sess, f"/tmp/paper34_shards/{_safe_name(mid)}.json")
        obj = json.loads(raw_b.decode("utf-8"))
        with LOCK:
            atomic_write_json(out_file, obj)
        if obj.get("status") == "OK":
            print(
                f"[DONE OK] {fid}: g={obj['e2e_2048']['graph_capture_ok']} "
                f"H1={obj['H1_iso_k8192_graph_log_lat_v11_over_fp16_splitk']:+.4f} "
                f"H2={obj['H2_e2e16_k2048_graph_log_lat_v11_over_fp16_splitk']:+.4f} "
                f"H3={obj['H3_iso_k8192_graph_log_lat_v11_over_v00']:+.4f} "
                f"dKL={obj['fidelity_gate_k2048']['dkl_v11_minus_v00']:+.5f} {obj['elapsed_sec']}s",
                flush=True,
            )
        else:
            print(f"[DONE {obj.get('status')}] {fid}: {str(obj.get('error',''))[:240]}", flush=True)
        return obj
    except Exception as exc:
        err = {"family_id": fid, "model_id": mid, "status": "INFRA_ERROR", "error": repr(exc)[:300]}
        print(f"[INFRA_ERR] {fid}: {err['error']}", flush=True)
        return err
    finally:
        for back_tp in tried_tps: tok_q.put(back_tp)
        if rt_name and tp is not None:
            try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
            except Exception: pass
        if tp is not None: tok_q.put(tp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="Comma-separated family_ids subset (empty = all 24)")
    ap.add_argument("--max-workers", type=int, default=10)
    args = ap.parse_args()

    ast.parse(REMOTE_RUNNER_PY)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    rc = json.loads(PREREG_RECEIPT_PATH.read_text("utf-8"))
    assert str(rc.get("doi") or "").startswith("10.5281/zenodo.") and rc.get("public_http") == 200
    p33_sha = hashlib.sha256(P33_MOD_PATH.read_bytes()).hexdigest()
    p34_sha = hashlib.sha256(P34_MOD_PATH.read_bytes()).hexdigest()
    assert p33_sha == rc["frozen_p33_sha256"] and p34_sha == rc["module_sha256"]

    cohort = list(prespec["cohort"])
    if args.models.strip():
        want = {x.strip() for x in args.models.split(",") if x.strip()}
        cohort = [c for c in cohort if c["family_id"] in want]
    assert cohort

    specs = [{**c, "prereg_published_utc": str(rc["published_utc"]), "prereg_doi": str(rc["doi"]), "expected_p33_sha256": p33_sha, "expected_p34_sha256": p34_sha} for c in cohort]
    idle_tps = _discover_idle_gpu_tokens()
    print(f"[P34 FLEET START] models={len(specs)} idle_gpu_tokens={len(idle_tps)} prereg={rc['doi']} ({rc['published_utc']})", flush=True)
    assert idle_tps

    tok_q: "queue.Queue[pathlib.Path]" = queue.Queue()
    for tp in idle_tps: tok_q.put(tp)

    bundle_b64 = _build_omri_bundle_b64()
    files_map = {
        "/tmp/int4_gqa_fused_decode_mri.py": P34_MOD_PATH.read_bytes(),
        "/tmp/omri_p28_prompt_bank.py": PB28_PY.read_bytes(),
        "/tmp/omri_p29_prompt_bank.py": PB29_PY.read_bytes(),
        "/tmp/omri_p30_prompt_bank.py": PB30_PY.read_bytes(),
        "/tmp/omri_p31_prompt_bank.py": PB31_PY.read_bytes(),
        "/tmp/omri_p32_prompt_bank.py": PB32_PY.read_bytes(),
        "/tmp/omri_paper32_corpus_2026_v3.json": CORPUS_PATH.read_bytes(),
    }

    workers = min(args.max_workers, len(idle_tps), len(specs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one_model, sp, tok_q, bundle_b64, files_map) for sp in specs]
        results = [f.result() for f in futs]

    ok = sum(1 for r in results if r.get("status") == "OK")
    print(f"[P34 FLEET FINISHED] ok={ok}/{len(results)}", flush=True)


if __name__ == "__main__":
    main()

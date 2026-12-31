#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p33_02_run_colab_t4_fleet.py`

100% Homogeneous Single-Provider Headless Free Google Colab `1x Tesla T4 (sm_75)`
Parallel Fleet Runner for **OMRI Preprint #33 (`OMRI-RAGGED-INT4-SPLITK-8K`, target `v1.3.3`)**:
  - Strictly enforces external CERN Zenodo Pre-Registration DOI (`10.5281/zenodo.25809392`)
    timestamp gate (`shard_launch_utc > prereg_published_utc`, `0` violations).
  - Strictly skips busy Colab runtimes belonging to other jobs (`NEVER` deletes pre-existing VMs)
    and deletes ONLY the `rt_name` created by each worker in `finally:`.
  - Frozen `OMRI v1.3.2` (`omri/`) + exact pre-registered `ragged_int4_splitk_mri.py`
    (verified SHA-256 on-device inside every shard!).
  - `transformers==5.20.2`, `0 B` CPU offload, verbatim LF-only `pip_freeze.txt`, GPU UUID logged.

Three Blocks per model:
  - Block A: Isolated single-layer 2D crossover `K in {512, 1024, 2048, 4096, 8192} x S in {1, 2, 4, 8, 16}`
             on exact `(H_q, H_kv, head_dim)` FP16 CUDA geometry (`KIVI_Q00`, `Q10`, `FP16 Split-K`,
             `FP16 1-CTA fused`, `native SDPA rect`), disjoint warm-up `S*` selection, 30 interleaved reps
             (per-model permutation seed), paired block bootstrap 95% CIs, separate-pass `torch.profiler`
             traces (`K=4096, 8192`), Triton `n_regs/n_spills`, tail-skew disclosure (`K=512` vs `K=8192`).
             -> Primary `H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS`.
  - Block B: `2026-v3` corpus (`0` wraparound, `bank4k_sha256` & `G1_llr4k` gate) + static `T_ctx=3968`
             Equal-Byte Pareto quality (`24` eval prompts = `8/genre`, `FP64 KL_full` zero-eps, scored
             DIRECTLY through live Triton `PackedRaggedInt4KVCache` / `SplitKRaggedKVCache` kernels!):
               * `K_mean=2048` real Ada-KV (`alpha=0.25`): `KIVI_Q00`, `Q10`, `FP16_ragged`,
                 and **exact byte-matched `FP16_AdaKV(K_bm)`** (measured `FP16 bytes >= KIVI bytes`).
               * Full-cache `K=3968`: `KIVI_Q00(3968)`, `Q10(3968)`, `FP16_AdaKV(K_bm_full)` (secondary).
             -> Primary `H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes`.
  - Block C: Full-model E2E `16`-token interleaved autoregressive decode (`torch.cuda.Event`, 3 warm-up +
             8 interleaved shuffled rounds, 4 modes: `KIVI_Q00`, `Q10`, `FP16 ragged Split-K`, `SDPA rect`):
               * All 24 models: `K_mean=2048` (primary `H1`) & `K_mean=1024` (secondary) real Ada-KV at `T=3968`.
               * Pre-declared 17 native-8K `swa=None` models: chunked `SDPA` prefill at `T=8128` ->
                 `K_mean=4096` & `K=8128` E2E (`OOM` logged cleanly if FP16 exceeds 14.56 GiB while INT4 fits!).
             -> Primary `H1_e2e16_k2048_log_lat_kivi_over_fp16_ragged_splitk`.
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
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import colab_cloud_mcp as cm  # noqa: E402
from omri.config import atomic_write_json  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper33_shards"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper33_prespec.json"
PREREG_RECEIPT_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper33_prereg_zenodo_receipt.json"
CORPUS_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper32_corpus_2026_v3.json"
RAG_MOD_PATH = REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
PB28_PY = REPO_ROOT / "scripts" / "omri_p28_prompt_bank.py"
PB29_PY = REPO_ROOT / "scripts" / "omri_p29_prompt_bank.py"
PB30_PY = REPO_ROOT / "scripts" / "omri_p30_prompt_bank.py"
PB31_PY = REPO_ROOT / "scripts" / "omri_p31_prompt_bank.py"
PB32_PY = REPO_ROOT / "scripts" / "omri_p32_prompt_bank.py"

LOCK = threading.Lock()
_CREATE_LOCK = threading.Lock()
_LAST_CREATE_TS = [0.0]

# Never touch accounts flagged as broken/reserved or with unrelated active runtimes!
SKIP_TOKENS = {
    "reserved_colab_cred.json",
    "reserved_colab_cred.json",
    "reserved_colab_cred.json",
    "reserved_colab_cred.json",
    "reserved_colab_cred.json",
    "reserved_colab_cred.json",
}
PIN_TRANSFORMERS = "5.20.2"


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", mid)


REMOTE_RUNNER_PY = r'''
import gc, hashlib, inspect, json, math, os, pathlib, re, subprocess, sys, time, traceback
import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

sys.path.insert(0, "/tmp")
import omri_p28_prompt_bank as pb28
import omri_p29_prompt_bank as pb29
import omri_p30_prompt_bank as pb30
import omri_p31_prompt_bank as pb31
import omri_p32_prompt_bank as pb32
import ragged_int4_splitk_mri as rint4

try:
    from transformers.models.llama.configuration_llama import LlamaConfig as _LlamaCfg
    _orig_lval = inspect.getattr_static(_LlamaCfg, "validate", None)
    if _orig_lval is not None:
        if isinstance(_orig_lval, classmethod):
            _orig_lfn = _orig_lval.__func__
            def _pv_cm(cls, self_c):
                try: return _orig_lfn(cls, self_c)
                except Exception as ve:
                    if "not a multiple of the number of attention heads" in str(ve) and getattr(self_c, "head_dim", None) is not None and int(self_c.head_dim) > 0:
                        return None
                    raise
            _LlamaCfg.validate = classmethod(_pv_cm)
        else:
            def _pv_fn(self_c):
                try: return _orig_lval(self_c)
                except Exception as ve:
                    if "not a multiple of the number of attention heads" in str(ve) and getattr(self_c, "head_dim", None) is not None and int(self_c.head_dim) > 0:
                        return None
                    raise
            _LlamaCfg.validate = _pv_fn
except Exception:
    pass

from omri.core.cache_adapter import inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.instruments.isolated_recent_mri import compute_fp64_full_kl_no_eps
from omri.instruments.splitk_rollout_ragged_mri import SplitKRaggedKVCache

os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUT_DIR = pathlib.Path("/tmp/paper33_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPEC = json.loads(pathlib.Path("/tmp/omri_p33_spec.json").read_text("utf-8"))

CORPUS_V3_SHA_EXP = "be27e15837238e39c69f5c893a610d837574462d8a7680ae7ed87b41271a6bf9"
SEED_GATE_4K = 20330033
SEED_EVAL_4K = 20330133
T_CTX_4K = 3968
T_CTX_8K = 8128
N_GATE_PER_GENRE = 8
N_EVAL_PER_GENRE = 8  # 24 eval prompts total (8/genre) -> balanced & fast across 24 models

def _paired_boot_ratio(a_list, b_list, n_boot=2000, seed=20270533):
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
    # w32_scores_kvh: list of [H_kv, T] float32 numpy arrays per layer
    # Adaptive R_keep so small byte-matched K (e.g. K=660) keeps fair attention pool!
    n_l = len(w32_scores_kvh)
    T = int(w32_scores_kvh[0].shape[1])
    k_mean = max(sink_keep + 8, min(T, int(k_mean)))
    if k_mean >= T:
        out_all = []
        for s in w32_scores_kvh:
            h_kv = int(s.shape[0])
            out_all.append([list(range(T)) for _ in range(h_kv)])
        return out_all, {"k_mean": T, "r_keep": T - sink_keep, "a_mean": 0, "gini_mean": 0.0}

    r_keep = min(500, max(16, (k_mean - sink_keep) // 2))
    a_mean = k_mean - sink_keep - r_keep
    if a_mean <= 0:
        r_keep = max(0, k_mean - sink_keep)
        a_mean = 0
    pool_lo = sink_keep
    pool_hi = T - r_keep
    all_layers = []
    ginis = []
    for s in w32_scores_kvh:
        h_kv = int(s.shape[0])
        if a_mean <= 0 or pool_hi <= pool_lo:
            all_layers.append([list(range(sink_keep)) + list(range(pool_hi, T)) for _ in range(h_kv)])
            ginis.append(0.0)
            continue
        # AvgPool1D k=5 zero-pad matching OMRI Ada-KV
        mid = s[:, pool_lo:pool_hi].astype(np.float32)
        if mid.shape[1] >= 5:
            pad = np.pad(mid, ((0, 0), (2, 2)), mode="constant", constant_values=0.0)
            sc_p = np.zeros_like(mid)
            for k in range(5):
                sc_p += pad[:, k : k + mid.shape[1]]
            sc_p *= 0.2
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
            vals = sc_p[left_m, left_u]
            ord_g = np.lexsort((left_u, left_m, -vals))[:rem]
            for gi in ord_g:
                chosen[int(left_m[gi])].append(int(pool_lo + int(left_u[gi])))
        lens_l = []
        keep_l = []
        rec_idx = list(range(pool_hi, T))
        sink_idx = list(range(sink_keep))
        for m in range(h_kv):
            idx_m = sorted(set(sink_idx + chosen[m] + rec_idx))
            keep_l.append(idx_m)
            lens_l.append(len(idx_m))
        all_layers.append(keep_l)
        arr = np.asarray(lens_l, dtype=np.float64)
        if arr.sum() > 0 and len(arr) > 1:
            sa = np.sort(arr)
            n = len(sa)
            ginis.append(float((2.0 * np.sum(np.arange(1, n + 1) * sa) / (n * sa.sum())) - (n + 1.0) / n))
        else:
            ginis.append(0.0)
    return all_layers, {"k_mean": k_mean, "r_keep": r_keep, "a_mean": a_mean, "gini_mean": float(np.mean(ginis))}

def _extract_k_matched_fp16_budget(k_target_int4, h_kv, hd, slack_per_head=0, axis_k="per_channel", is_ragged=True):
    b_int4 = rint4.compute_ragged_int4_layer_bytes(
        [k_target_int4] * h_kv, hd, axis_k=axis_k, slack_per_head=slack_per_head, h_q=h_kv
    )
    int4_bytes = int(b_int4["int4_backing_kv_bytes"])
    if is_ragged:
        # Worst-case per-head 32-token block-ceil rounding across h_kv uneven heads
        g = int(rint4.GROUP_SIZE_INT4)
        g_d = (hd + g - 1) // g
        one_blk_kv = (hd * (g // 2) + 4 * hd) + g * (g_d * (g // 2) + 4 * g_d)
        int4_bytes += int(h_kv) * int(one_blk_kv)
    bytes_per_tok = 2 * h_kv * hd * 2
    k_tot = int(math.ceil(int4_bytes / float(bytes_per_tok)))
    # SplitKRaggedKVCache backs (k_bm + slack_per_head) tokens per head when slack > 0
    return max(20, k_tot - int(slack_per_head))

def _build_fast_ragged_int4_cache(layers_kv, axis_k="per_channel", slack_per_head=32, residual_min=32, num_splits=8, max_h_q=32, poison_slack_nan=False):
    """
    100% bit-exact vectorized bulk initializer for `rint4.PackedRaggedInt4KVCache`
    (replaces the 1-block-at-a-time Python loop inside `__init__`, giving ~100-300x faster
    cache construction with ZERO changes to pre-registered `ragged_int4_splitk_mri.py`!).
    """
    g = int(rint4.GROUP_SIZE_INT4)
    r_min = int(residual_min)
    flush_thresh = r_min + g
    ns = int(num_splits)
    obj = rint4.PackedRaggedInt4KVCache.__new__(rint4.PackedRaggedInt4KVCache)
    obj.axis_k = axis_k
    obj.axis_v = "per_token"
    obj.group_size = g
    obj.residual_min = r_min
    obj.flush_thresh = flush_thresh
    obj.slack_per_head = int(slack_per_head)
    obj.num_splits = ns
    obj.poison_slack_nan = bool(poison_slack_nan)
    obj.n_layers = len(layers_kv)
    obj.layers = []

    max_hd = 0
    max_hkv = 0
    ref_dev = None
    for l_idx, (k_heads, v_heads) in enumerate(layers_kv):
        h_kv = len(k_heads)
        ref_k = k_heads[0]
        dev = ref_k.device
        if ref_dev is None:
            ref_dev = dev
        dt = ref_k.dtype
        hd = int(ref_k.shape[-1])
        g_d = (hd + g - 1) // g
        pad_n = (g - (hd % g)) % g
        v_row_bytes = g_d * (g // 2)
        max_hd = max(max_hd, hd)
        max_hkv = max(max_hkv, h_kv)

        live_lens = [int(kh.shape[-2]) for kh in k_heads]
        t_q_live, r_live, b_live, b_cap = [], [], [], []
        cu_blks = [0]
        off_b = 0
        for ln in live_lens:
            tq, rq = rint4.kivi_quantized_prefix_len(ln, g, r_min)
            tqm, _ = rint4.kivi_quantized_prefix_len(ln + obj.slack_per_head, g, r_min)
            nbl, nbc = tq // g, tqm // g
            t_q_live.append(tq); r_live.append(rq); b_live.append(nbl); b_cap.append(nbc)
            off_b += nbc
            cu_blks.append(off_b)

        total_blk_cap = max(1, off_b)
        total_tok_cap = total_blk_cap * g
        res_cap = flush_thresh if obj.slack_per_head > 0 else max(1, max(r_live))

        if axis_k == "per_channel":
            k_q_pk = torch.zeros((total_blk_cap, hd, g // 2), dtype=torch.uint8, device=dev)
            k_q_sc = torch.ones((total_blk_cap, hd), dtype=dt, device=dev)
            k_q_mn = torch.zeros((total_blk_cap, hd), dtype=dt, device=dev)
        else:
            k_q_pk = torch.zeros((total_tok_cap, v_row_bytes), dtype=torch.uint8, device=dev)
            k_q_sc = torch.ones((total_tok_cap, g_d), dtype=dt, device=dev)
            k_q_mn = torch.zeros((total_tok_cap, g_d), dtype=dt, device=dev)
        v_q_pk = torch.zeros((total_tok_cap, v_row_bytes), dtype=torch.uint8, device=dev)
        v_q_sc = torch.ones((total_tok_cap, g_d), dtype=dt, device=dev)
        v_q_mn = torch.zeros((total_tok_cap, g_d), dtype=dt, device=dev)

        res_k = torch.empty((h_kv * res_cap, hd), dtype=dt, device=dev)
        res_v = torch.empty((h_kv * res_cap, hd), dtype=dt, device=dev)
        if obj.poison_slack_nan and dt.is_floating_point:
            res_k.fill_(float("nan")); res_v.fill_(float("nan"))
        res_pos = torch.full((h_kv, res_cap), -1, dtype=torch.int32, device=dev)

        for m in range(h_kv):
            km = k_heads[m].reshape(live_lens[m], hd)
            vm = v_heads[m].reshape(live_lens[m], hd)
            nbl = b_live[m]
            if nbl > 0:
                base_b = cu_blks[m]
                tq = t_q_live[m]
                tb = base_b * g
                if axis_k == "per_channel":
                    # Vectorized [nbl, hd, 32] K per-channel pack (1 launch instead of nbl!)
                    kt = km[:tq].reshape(nbl, g, hd).transpose(1, 2).float()
                    k_min = kt.amin(dim=-1, keepdim=True)
                    k_max = kt.amax(dim=-1, keepdim=True)
                    k_sc = ((k_max - k_min).clamp(min=1e-8) / 15.0).to(dtype=dt)
                    k_mn = k_min.to(dtype=dt)
                    k_q = torch.round((kt - k_mn.float()) / k_sc.float().clamp(min=1e-12)).clamp(0.0, 15.0).to(torch.uint8)
                    k_q_pk[base_b : base_b + nbl].copy_((k_q[..., 0::2] | (k_q[..., 1::2] << 4)).contiguous())
                    k_q_sc[base_b : base_b + nbl].copy_(k_sc.squeeze(-1))
                    k_q_mn[base_b : base_b + nbl].copy_(k_mn.squeeze(-1))
                else:
                    kp = torch.nn.functional.pad(km[:tq], (0, pad_n), value=0.0) if pad_n > 0 else km[:tq]
                    kg = kp.reshape(tq, g_d, g).float()
                    k_min = kg.amin(dim=-1, keepdim=True)
                    k_max = kg.amax(dim=-1, keepdim=True)
                    k_sc = ((k_max - k_min).clamp(min=1e-8) / 15.0).to(dtype=dt)
                    k_mn = k_min.to(dtype=dt)
                    k_q = torch.round((kg - k_mn.float()) / k_sc.float().clamp(min=1e-12)).clamp(0.0, 15.0).to(torch.uint8)
                    k_q_pk[tb : tb + tq].copy_((k_q[..., 0::2] | (k_q[..., 1::2] << 4)).reshape(tq, v_row_bytes))
                    k_q_sc[tb : tb + tq].copy_(k_sc.squeeze(-1))
                    k_q_mn[tb : tb + tq].copy_(k_mn.squeeze(-1))

                # Vectorized V per-token pack (1 launch!)
                vp = torch.nn.functional.pad(vm[:tq], (0, pad_n), value=0.0) if pad_n > 0 else vm[:tq]
                vg = vp.reshape(tq, g_d, g).float()
                v_min = vg.amin(dim=-1, keepdim=True)
                v_max = vg.amax(dim=-1, keepdim=True)
                v_sc = ((v_max - v_min).clamp(min=1e-8) / 15.0).to(dtype=dt)
                v_mn = v_min.to(dtype=dt)
                v_q = torch.round((vg - v_mn.float()) / v_sc.float().clamp(min=1e-12)).clamp(0.0, 15.0).to(torch.uint8)
                v_q_pk[tb : tb + tq].copy_((v_q[..., 0::2] | (v_q[..., 1::2] << 4)).reshape(tq, v_row_bytes))
                v_q_sc[tb : tb + tq].copy_(v_sc.squeeze(-1))
                v_q_mn[tb : tb + tq].copy_(v_mn.squeeze(-1))

            rq = r_live[m]
            if rq > 0:
                tq = t_q_live[m]
                rb = m * res_cap
                res_k[rb : rb + rq].copy_(km[tq : tq + rq])
                res_v[rb : rb + rq].copy_(vm[tq : tq + rq])
                res_pos[m, :rq].copy_(torch.arange(tq, tq + rq, dtype=torch.int32, device=dev))

        obj.layers.append({
            "h_kv": h_kv, "head_dim": hd, "g_d": g_d, "v_row_bytes": v_row_bytes,
            "res_cap": res_cap, "dtype": dt, "device": dev,
            "k_q_pk": k_q_pk, "k_q_sc": k_q_sc, "k_q_mn": k_q_mn,
            "v_q_pk": v_q_pk, "v_q_sc": v_q_sc, "v_q_mn": v_q_mn,
            "res_k": res_k, "res_v": res_v, "res_pos": res_pos,
            "cu_q_blocks": torch.tensor(cu_blks, dtype=torch.int32, device=dev),
            "cur_q_blocks": torch.tensor(b_live, dtype=torch.int32, device=dev),
            "cap_q_blocks": torch.tensor(b_cap, dtype=torch.int32, device=dev),
            "res_head": torch.zeros((h_kv,), dtype=torch.int32, device=dev),
            "res_len": torch.tensor(r_live, dtype=torch.int32, device=dev),
            "cur_lens_py": list(live_lens), "b_live_py": list(b_live), "b_cap_py": list(b_cap),
            "r_live_py": list(r_live), "res_head_py": [0] * h_kv, "cu_blks_py": cu_blks,
            "steps_appended": 0,
        })

    ws_hq = max(int(max_h_q), max_hkv)
    obj._ws_hq_cap = ws_hq
    obj._ws_splits_cap = ns
    obj._ws_hd_cap = max(1, max_hd)
    obj.ws_m = torch.empty((ws_hq, ns), dtype=torch.float32, device=ref_dev)
    obj.ws_l = torch.empty((ws_hq, ns), dtype=torch.float32, device=ref_dev)
    obj.ws_acc = torch.empty((ws_hq, ns, obj._ws_hd_cap), dtype=torch.float32, device=ref_dev)
    return obj


def _verify_fast_packer_bit_exact():
    torch.manual_seed(20261230)
    for ak in ("per_channel", "per_token"):
        for hd_t in (80, 128):
            ks = [torch.randn((ln, hd_t), dtype=torch.float16, device="cuda") for ln in (0, 31, 64, 130)]
            vs = [torch.randn((ln, hd_t), dtype=torch.float16, device="cuda") for ln in (0, 31, 64, 130)]
            c_ref = rint4.PackedRaggedInt4KVCache([(ks, vs)], axis_k=ak, slack_per_head=16, num_splits=4, max_h_q=8, poison_slack_nan=False)
            c_fast = _build_fast_ragged_int4_cache([(ks, vs)], axis_k=ak, slack_per_head=16, num_splits=4, max_h_q=8, poison_slack_nan=False)
            for kn in ("k_q_pk", "k_q_sc", "k_q_mn", "v_q_pk", "v_q_sc", "v_q_mn"):
                a = c_ref.layers[0][kn]; b = c_fast.layers[0][kn]
                if a.dtype == torch.uint8:
                    assert torch.equal(a, b), f"FAST_PACK_MISMATCH {ak} hd={hd_t} {kn}"
                else:
                    assert torch.equal(a.view(torch.uint16), b.view(torch.uint16)), f"FAST_PACK_MISMATCH {ak} hd={hd_t} {kn}"
    print("[FAST PACKER] bit-exact uint8/uint16 parity VERIFIED (4/4)", flush=True)


def _build_kv_lists_from_lc(lc, keeps_by_layer):
    layers_kv = []
    for si, (_li, k_t, v_t) in enumerate(lc):
        ks, vs = [], []
        keeps = keeps_by_layer[si]
        for m, idxs in enumerate(keeps):
            idx_t = torch.tensor(idxs, dtype=torch.long, device=k_t.device)
            ks.append(k_t[0, m].index_select(0, idx_t).contiguous())
            vs.append(v_t[0, m].index_select(0, idx_t).contiguous())
        layers_kv.append((ks, vs))
    return layers_kv

def _find_decoder_layers(model):
    for cand in (
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
    ):
        if cand is not None and len(cand) > 0:
            return cand
    raise RuntimeError("Could not locate decoder layers")

def _find_attn_modules(model):
    out = []
    for li, lyr in enumerate(_find_decoder_layers(model)):
        att = getattr(lyr, "self_attn", None) or getattr(lyr, "self_attention", None) or getattr(lyr, "attn", None) or getattr(lyr, "attention", None)
        if att is not None:
            out.append((li, att))
    return out

def _infer_module_kvh(mod, h_q):
    for nm in ("num_key_value_heads", "num_kv_heads", "n_kv_heads"):
        v = getattr(mod, nm, None)
        if v is not None and int(v) > 0:
            return int(v)
    return int(h_q)

_P33 = {
    "mode": "native",  # native | observe_w32 | custom_decode
    "w32_by_li": {},
    "cache_obj": None,
    "cache_kind": None,  # kivi | q10 | fp16_splitk
    "use_splits": 8,
    "li_map": {},
    "seq_cursor": 0,
    "abs_pos": 0,
    "obs_tail_q": 32,
}

def _p33_custom_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    if _P33["mode"] == "custom_decode":
        pc = _P33["cache_obj"]
        li_m = int(getattr(module, "layer_idx", -1))
        si = _P33["li_map"].get(li_m)
        if si is None:
            si = int(_P33["seq_cursor"]); _P33["seq_cursor"] = si + 1
        kind = _P33["cache_kind"]
        if kind in ("kivi", "q10"):
            pc.append_one_step(si, key[0, :, 0, :], value[0, :, 0, :], abs_pos=int(_P33["abs_pos"]), use_triton=True)
            out_4d, _ = pc.decode_attention(si, query[0, :, 0, :], sm_scale=sc, use_triton=True, num_splits=int(_P33["use_splits"]))
        else:
            pc.append_one_step(si, key[0, :, 0, :], value[0, :, 0, :], abs_pos=int(_P33["abs_pos"]), use_triton_append=True)
            out_4d, _ = pc.decode_attention(si, query[0, :, 0, :], sm_scale=sc, use_triton=True, use_splitk=True, num_splits=int(_P33["use_splits"]))
        return out_4d.transpose(1, 2).contiguous(), None

    if _P33["mode"] == "observe_w32":
        # Memory-safe! Run SDPA for the forward output, and compute ONLY the last-32-query attention weights
        # for w32 Ada-KV scoring -> [1, H_q, 32, T] is only ~8-16 MiB even at T=8128! (Zero O(T^2) OOM!)
        li_m = int(getattr(module, "layer_idx", -1))
        h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
        tq = int(query.shape[-2]); tk = int(key.shape[-2])
        tail = min(int(_P33["obs_tail_q"]), tq)
        qt = query[:, :, -tail:, :].float()
        if nr > 1:
            ke_t = key.repeat_interleave(nr, dim=1)
            ve_t = value.repeat_interleave(nr, dim=1)
        else:
            ke_t, ve_t = key, value
        # Compute w32 scores strictly causal over [tk - tail .. tk - 1]
        scores = torch.matmul(qt, ke_t.float().transpose(-1, -2)) * sc  # [1, H_q, tail, tk]
        if tail > 1:
            pos_q = torch.arange(tk - tail, tk, device=scores.device)[:, None]
            pos_k = torch.arange(0, tk, device=scores.device)[None, :]
            scores = scores.masked_fill(pos_k > pos_q, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        w_sum = torch.nan_to_num(probs, 0.0, 0.0, 0.0).sum(dim=2)[0]  # [H_q, tk]
        if nr > 1:
            w_kvh = w_sum.reshape(h_kv, nr, tk).sum(dim=1)
        else:
            w_kvh = w_sum
        prev = _P33["w32_by_li"].get(li_m)
        if prev is None:
            _P33["w32_by_li"][li_m] = w_kvh.detach().cpu().numpy().astype(np.float32)
        del qt, scores, probs, w_sum, w_kvh
        is_c = (attention_mask is None) and (tq > 1)
        attn_out = torch.nn.functional.scaled_dot_product_attention(query, ke_t, ve_t, attn_mask=attention_mask, is_causal=is_c, scale=sc)
        return attn_out.transpose(1, 2).contiguous(), None

    # Standard SDPA fallback
    h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
    ke_t = key.repeat_interleave(nr, dim=1) if nr > 1 else key
    ve_t = value.repeat_interleave(nr, dim=1) if nr > 1 else value
    is_c = (attention_mask is None) and (int(query.shape[-2]) > 1)
    attn_out = torch.nn.functional.scaled_dot_product_attention(query, ke_t, ve_t, attn_mask=attention_mask, is_causal=is_c, scale=sc)
    return attn_out.transpose(1, 2).contiguous(), None

def _register_p33():
    try: ALL_ATTENTION_FUNCTIONS.register("omri_p33", _p33_custom_attn)
    except Exception: ALL_ATTENTION_FUNCTIONS["omri_p33"] = _p33_custom_attn

def _set_attn_impl(model, impl_name):
    if hasattr(model, "set_attn_implementation"):
        try: model.set_attn_implementation(impl_name); return
        except Exception: pass
    if hasattr(model, "config"):
        model.config._attn_implementation = impl_name
    for _, m in _find_attn_modules(model):
        if hasattr(m, "config"): m.config._attn_implementation = impl_name

def _prefill_sdpa_chunked(model, input_ids, want_w32=False, chunk_size=1024):
    T = int(input_ids.shape[1])
    dc = DynamicCache()
    _P33["w32_by_li"] = {}
    _P33["mode"] = "native"
    _set_attn_impl(model, "sdpa")
    pos = 0
    while pos < T:
        end = min(T, pos + chunk_size)
        is_last = (end == T)
        if is_last and want_w32:
            _P33["mode"] = "observe_w32"
            _set_attn_impl(model, "omri_p33")
        inp = input_ids[:, pos:end]
        if is_last:
            try:
                out = call_model_with_cache(model, input_ids=inp, cache_obj=dc, use_cache=True, logits_to_keep=1)
            except TypeError:
                out = call_model_with_cache(model, input_ids=inp, cache_obj=dc, use_cache=True)
        else:
            try:
                out = call_model_with_cache(model, input_ids=inp, cache_obj=dc, use_cache=True, logits_to_keep=1)
            except TypeError:
                out = call_model_with_cache(model, input_ids=inp, cache_obj=dc, use_cache=True)
        pkv_out = getattr(out, "past_key_values", None)
        if pkv_out is None:
            pkv_out = getattr(out, "cache", None)
        if pkv_out is not None:
            dc = pkv_out
        logits_last = out.logits[0, -1].detach()
        del out
        pos = end
    _P33["mode"] = "native"
    _set_attn_impl(model, "sdpa")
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
    assert len(lc) > 0, f"EMPTY_DYNAMIC_CACHE after prefill (type={type(dc).__name__})"
    w32_list = [_P33["w32_by_li"].get(li) for (li, _, _) in lc]
    if want_w32:
        assert all(w is not None for w in w32_list), f"MISSING_W32_SCORES got {sum(w is not None for w in w32_list)}/{len(lc)}"
    return logits_last, lc, w32_list

def _score_l1_via_custom(model, cache_obj, cache_kind, tok_id, abs_pos, li_map, use_splits=8, append_step=False):
    _P33["mode"] = "custom_decode"
    _P33["cache_obj"] = cache_obj
    _P33["cache_kind"] = cache_kind
    _P33["use_splits"] = int(use_splits)
    _P33["li_map"] = li_map
    _P33["seq_cursor"] = 0
    _P33["abs_pos"] = int(abs_pos)
    _set_attn_impl(model, "omri_p33")
    inp = torch.tensor([[int(tok_id)]], dtype=torch.long, device="cuda")
    pos_ids = torch.tensor([[int(abs_pos)]], dtype=torch.long, device="cuda")
    # Pass a tiny dummy cache_position so HF decoder doesn't reject cache=None; cache=None avoids DynamicCache!
    try:
        out = model(input_ids=inp, position_ids=pos_ids, use_cache=False)
    except Exception:
        out = model(input_ids=inp, use_cache=False)
    logits = out.logits[0, -1].detach()
    _P33["mode"] = "native"
    _set_attn_impl(model, "sdpa")
    return logits

def _score_l1_static_no_append(model, cache_obj, cache_kind, tok_id, abs_pos, li_map, use_splits=8):
    # Static scoring WITHOUT mutating cache lengths (used for multi-prompt or single query eval)
    orig_append = cache_obj.append_one_step
    def _noop_append(*a, **kw):
        return "noop"
    cache_obj.append_one_step = _noop_append
    try:
        return _score_l1_via_custom(model, cache_obj, cache_kind, tok_id, abs_pos, li_map, use_splits=use_splits)
    finally:
        cache_obj.append_one_step = orig_append

def _build_dynamic_cache_from_lc(lc, keeps_by_layer=None):
    dc = DynamicCache()
    for si, (li, k_t, v_t) in enumerate(lc):
        if keeps_by_layer is not None:
            idxs = keeps_by_layer[si][0]
            idx_t = torch.tensor(idxs, dtype=torch.long, device=k_t.device)
            ku = k_t.index_select(2, idx_t).contiguous()
            vu = v_t.index_select(2, idx_t).contiguous()
        else:
            ku, vu = k_t.clone(), v_t.clone()
        dc.update(ku, vu, li)
    return dc

def _time_cuda_ms(fn, warmup=5, reps=30):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(float(s.elapsed_time(e)))
    return ts

def _run_shard():
    t_start = time.time()
    launch_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prereg_utc = str(SPEC["prereg_published_utc"])
    assert launch_utc > prereg_utc, f"PREREG_TIMESTAMP_VIOLATION: {launch_utc} <= {prereg_utc}"

    # Verify exact pre-registered module SHA-256
    mod_sha = hashlib.sha256(pathlib.Path("/tmp/ragged_int4_splitk_mri.py").read_bytes()).hexdigest()
    assert mod_sha == SPEC["expected_mod_sha256"], f"MOD_SHA_MISMATCH {mod_sha} != {SPEC['expected_mod_sha256']}"

    corpus_bytes = pathlib.Path("/tmp/omri_paper32_corpus_2026_v3.json").read_bytes()
    assert hashlib.sha256(corpus_bytes).hexdigest() == CORPUS_V3_SHA_EXP
    corpus = json.loads(corpus_bytes.decode("utf-8"))

    pip_raw = subprocess.check_output([sys.executable, "-m", "pip", "freeze"]).decode("utf-8", errors="replace").replace("\r\n", "\n")
    pip_lines_sha = hashlib.sha256("\n".join(sorted(x for x in pip_raw.splitlines() if x.strip())).encode("utf-8")).hexdigest()
    gpu_uuid = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]).decode("utf-8").strip().splitlines()[0]
    gpu_name = torch.cuda.get_device_name(0)
    cap = list(torch.cuda.get_device_capability(0))

    # Remove unused `tok` load line & use `revision_pinned` cleanly
    mid = SPEC["model_id"]
    fid = SPEC["family_id"]
    rev = SPEC.get("revision") or SPEC.get("revision_pinned")
    hq = int(SPEC["hq"]); hkv = int(SPEC["hkv"]); hd = int(SPEC["hd"]); nl = int(SPEC["nl"])
    perm_seed = rint4.derive_per_model_perm_seed(fid, mid)
    rng_perm = np.random.default_rng(perm_seed)

    result = {
        "family_id": fid,
        "model_id": mid,
        "canonical_org": SPEC["canonical_org"],
        "attn_group": SPEC["attn_group"],
        "revision": rev,
        "hq": hq, "hkv": hkv, "hd": hd, "nl": nl,
        "max_pos": int(SPEC.get("max_pos") or 0),
        "sliding_window": SPEC.get("sliding_window"),
        "e2e_8k_eligible": bool(SPEC.get("e2e_8k_eligible")),
        "shard_launch_utc": launch_utc,
        "prereg_published_utc": prereg_utc,
        "prereg_doi": SPEC["prereg_doi"],
        "mod_sha256": mod_sha,
        "perm_seed": int(perm_seed),
        "gpu_name": gpu_name,
        "gpu_uuid": gpu_uuid,
        "gpu_cap": cap,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "pip_freeze_lines_sha256": pip_lines_sha,
        "pip_freeze_lf": pip_raw,
        "status": "RUNNING",
    }

    # Verify bit-exact parity of vectorized bulk packer vs pre-registered __init__
    _verify_fast_packer_bit_exact()

    # ============================================================
    # BLOCK A: Isolated 2D Crossover K in {512..8192} x S in {1..16}
    # ============================================================
    ratios_8 = [0.40, 0.60, 0.80, 1.00, 1.15, 1.35, 1.45, 1.25]
    head_fracs = [ratios_8[i % len(ratios_8)] for i in range(hkv)]
    mean_f = sum(head_fracs) / len(head_fracs)
    head_fracs = [x / mean_f for x in head_fracs]

    iso_grid = {}
    kernel_regs = {}
    q_iso = torch.randn((hq, hd), dtype=torch.float16, device="cuda")
    for K in (512, 1024, 2048, 4096, 8192):
        lens = [max(32, int(round(K * f))) for f in head_fracs]
        ks = [torch.randn((ln, hd), dtype=torch.float16, device="cuda") for ln in lens]
        vs = [torch.randn((ln, hd), dtype=torch.float16, device="cuda") for ln in lens]
        c_kivi = _build_fast_ragged_int4_cache([(ks, vs)], axis_k="per_channel", slack_per_head=32, num_splits=16, max_h_q=hq, poison_slack_nan=False)
        c_q10 = _build_fast_ragged_int4_cache([(ks, vs)], axis_k="per_token", slack_per_head=32, num_splits=16, max_h_q=hq, poison_slack_nan=False)
        c_fp16 = SplitKRaggedKVCache([(ks, vs)], slack_per_head=32, num_splits=16, max_h_q=hq, poison_slack_nan=False)
        k_pad = torch.zeros((1, hkv, max(lens), hd), dtype=torch.float16, device="cuda")
        v_pad = torch.zeros((1, hkv, max(lens), hd), dtype=torch.float16, device="cuda")
        k_exp = k_pad.repeat_interleave(hq // hkv, dim=1)
        v_exp = v_pad.repeat_interleave(hq // hkv, dim=1)
        q_sdpa = q_iso.reshape(1, hq, 1, hd)

        # Disjoint warm-up sweep to pick best_S per arm (zero selection bias!)
        warm_s = {"kivi": {}, "q10": {}, "fp16_splitk": {}}
        for S in (1, 2, 4, 8, 16):
            warm_s["kivi"][S] = float(np.median(_time_cuda_ms(lambda S=S: c_kivi.decode_attention(0, q_iso, use_triton=True, num_splits=S), warmup=4, reps=7)))
            warm_s["q10"][S] = float(np.median(_time_cuda_ms(lambda S=S: c_q10.decode_attention(0, q_iso, use_triton=True, num_splits=S), warmup=4, reps=7)))
            warm_s["fp16_splitk"][S] = float(np.median(_time_cuda_ms(lambda S=S: c_fp16.decode_attention(0, q_iso, use_triton=True, use_splitk=True, num_splits=S), warmup=4, reps=7)))
        best_s = {arm: min(d.items(), key=lambda kv: kv[1])[0] for arm, d in warm_s.items()}

        # Interleaved 30 reps in per-model shuffled order for fair drift-free comparison!
        arms_fn = {
            "kivi": lambda: c_kivi.decode_attention(0, q_iso, use_triton=True, num_splits=best_s["kivi"]),
            "q10": lambda: c_q10.decode_attention(0, q_iso, use_triton=True, num_splits=best_s["q10"]),
            "fp16_splitk": lambda: c_fp16.decode_attention(0, q_iso, use_triton=True, use_splitk=True, num_splits=best_s["fp16_splitk"]),
            "fp16_1cta": lambda: c_fp16.decode_attention(0, q_iso, use_triton=True, use_splitk=False),
            "sdpa_rect": lambda: torch.nn.functional.scaled_dot_product_attention(q_sdpa, k_exp, v_exp),
        }
        arm_names = list(arms_fn.keys())
        for fn in arms_fn.values():
            for _ in range(5): fn()
        torch.cuda.synchronize()
        samples = {a: [] for a in arm_names}
        for _ in range(30):
            for ai in rng_perm.permutation(len(arm_names)):
                an = arm_names[int(ai)]
                s_ev = torch.cuda.Event(enable_timing=True); e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record(); arms_fn[an](); e_ev.record(); torch.cuda.synchronize()
                samples[an].append(float(s_ev.elapsed_time(e_ev)))

        sa_k = c_kivi.storage_audit()
        sa_q = c_q10.storage_audit()
        sa_f = c_fp16.storage_audit()
        ab_k = rint4.compute_ragged_int4_layer_bytes(lens, hd, axis_k="per_channel", slack_per_head=32, h_q=hq)
        ab_q = rint4.compute_ragged_int4_layer_bytes(lens, hd, axis_k="per_token", slack_per_head=32, h_q=hq)
        # Tail skew disclosure (ring tail avg ~47 tok vs mean K)
        tail_frac = float(np.mean([r / float(ln) for r, ln in zip(c_kivi.layers[0]["r_live_py"], lens)]))

        iso_grid[str(K)] = {
            "lens": lens,
            "k_mean_actual": float(np.mean(lens)),
            "tail_fraction_mean": round(tail_frac, 6),
            "best_S_warmup": best_s,
            "warmup_S_grid_ms": warm_s,
            "interleaved_median_ms": {a: round(float(np.median(v)), 5) for a, v in samples.items()},
            "kivi_over_fp16_splitk": _paired_boot_ratio(samples["kivi"], samples["fp16_splitk"], seed=perm_seed + K),
            "q10_over_fp16_splitk": _paired_boot_ratio(samples["q10"], samples["fp16_splitk"], seed=perm_seed + K + 1),
            "kivi_over_sdpa_rect": _paired_boot_ratio(samples["kivi"], samples["sdpa_rect"], seed=perm_seed + K + 2),
            "kivi_over_q10": _paired_boot_ratio(samples["kivi"], samples["q10"], seed=perm_seed + K + 3),
            "bytes_audit": {
                "kivi_measured_kv": int(sa_k["kv_backing_storage_bytes"]),
                "kivi_predicted_kv": int(ab_k["int4_backing_kv_bytes"]),
                "kivi_diff": int(sa_k["kv_backing_storage_bytes"] - ab_k["int4_backing_kv_bytes"]),
                "q10_measured_kv": int(sa_q["kv_backing_storage_bytes"]),
                "q10_predicted_kv": int(ab_q["int4_backing_kv_bytes"]),
                "q10_diff": int(sa_q["kv_backing_storage_bytes"] - ab_q["int4_backing_kv_bytes"]),
                "fp16_ragged_measured_kv": int(sa_f["kv_backing_storage_bytes"]),
                "fp16_rect_kv": int(ab_k["fp16_rect_padded_backing_bytes"]),
            },
        }

        # Separate-pass torch.profiler summary at K=4096 & K=8192 (0 overhead in timed latencies!)
        if K in (4096, 8192):
            prof_k = {}
            for an in ("kivi", "q10", "fp16_splitk"):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as pr:
                    for _ in range(5): arms_fn[an]()
                    torch.cuda.synchronize()
                tot_us = sum(float(getattr(ev, "device_time_total", 0.0) or getattr(ev, "cuda_time_total", 0.0) or 0.0) for ev in pr.key_averages())
                top_evs = sorted(pr.key_averages(), key=lambda e: -(float(getattr(e, "device_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0) or 0.0)))[:4]
                prof_k[an] = {
                    "cuda_total_us_5reps": round(tot_us, 2),
                    "top_kernels": [{"name": str(e.key)[:80], "us": round(float(getattr(e, "device_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0) or 0.0), 2), "calls": int(e.count)} for e in top_evs],
                }
            iso_grid[str(K)]["profiler_separate_pass"] = prof_k

        # Collect Triton register/spill metadata once at K=8192 (supports Triton 3.x device_caches & cache)
        if K == 8192:
            for kname in ("stage1_kivi", "stage1_q10"):
                try:
                    b = rint4.get_triton_ragged_int4_kernels()
                    kobj = b[kname]
                    regs_info = []
                    dc = getattr(kobj, "device_caches", None)
                    if isinstance(dc, dict):
                        for _dev_i, dev_val in dc.items():
                            c_map = dev_val[0] if isinstance(dev_val, (tuple, list)) and len(dev_val) > 0 else dev_val
                            if isinstance(c_map, dict):
                                for _ck, cv in c_map.items():
                                    regs_info.append({
                                        "n_regs": getattr(cv, "n_regs", None),
                                        "n_spills": getattr(cv, "n_spills", None),
                                        "num_warps": getattr(getattr(cv, "metadata", None), "num_warps", None),
                                    })
                    if not regs_info:
                        cache_d = getattr(kobj, "cache", {})
                        if isinstance(cache_d, dict):
                            for _dk, dv in cache_d.items():
                                if isinstance(dv, dict):
                                    for _ck, cv in dv.items():
                                        regs_info.append({"n_regs": getattr(cv, "n_regs", None), "n_spills": getattr(cv, "n_spills", None)})
                    kernel_regs[kname] = regs_info[:4]
                except Exception:
                    kernel_regs[kname] = []

        del c_kivi, c_q10, c_fp16, ks, vs, k_pad, v_pad, k_exp, v_exp
        gc.collect()
        torch.cuda.empty_cache()

    result["iso_grid"] = iso_grid
    result["triton_kernel_regs_spills"] = kernel_regs
    result["H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS"] = iso_grid["8192"]["kivi_over_fp16_splitk"]["mean_log_ratio"]
    result["iso_k4096_bytes_tol0_ok"] = (
        iso_grid["4096"]["bytes_audit"]["kivi_diff"] == 0 and iso_grid["4096"]["bytes_audit"]["q10_diff"] == 0
    )
    print(f"[BLOCK A OK] {fid} H2={result['H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS']:+.4f} "
          f"kivi8k={iso_grid['8192']['interleaved_median_ms']['kivi']:.4f}ms "
          f"q10_8k={iso_grid['8192']['interleaved_median_ms']['q10']:.4f}ms "
          f"fp16sk8k={iso_grid['8192']['interleaved_median_ms']['fp16_splitk']:.4f}ms", flush=True)

    # ============================================================
    # LOAD MODEL (1x T4 FP16, 0 B CPU offload!)
    # ============================================================
    # Remove redundant AutoTokenizer load (handled by P32 fallback chain below)
    cfg = AutoConfig.from_pretrained(mid, revision=rev, trust_remote_code=False)
    _register_p33()
    model = AutoModelForCausalLM.from_pretrained(
        mid, revision=rev, torch_dtype=torch.float16, attn_implementation="sdpa",
        trust_remote_code=False,
    ).cuda().eval()
    assert all(p.device.type == "cuda" for p in model.parameters()), "CPU_OFFLOAD_DETECTED"

    # Build 2026-v3 bank4k prompts using exact P32 tokenizer fallback chain & prompt bank API
    from huggingface_hub import hf_hub_download
    import tokenizers as _rt
    import random as _rnd_ord
    GENRES_3 = ("PROSE", "CODE", "JSONLOG")
    corpus_v3 = pb32.load_p32_corpus_2026_v3("/tmp/omri_paper32_corpus_2026_v3.json", CORPUS_V3_SHA_EXP)
    enc, dec, tok_backend, pool_obj = None, None, "unknown", None
    for tn, loader in (
        ("AutoTokenizer(fast)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False)),
        ("tokenizers.Tokenizer", lambda: _rt.Tokenizer.from_file(hf_hub_download(repo_id=mid, filename="tokenizer.json", revision=rev))),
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
                enc, dec, tok_backend, pool_obj = e_f, d_f, tn, po
                break
        except Exception:
            continue
    if enc is None:
        import sentencepiece as _spm
        sp = _spm.SentencePieceProcessor(model_file=hf_hub_download(repo_id=mid, filename="tokenizer.model", revision=rev))
        e_f = lambda s, _s=sp: [int(x) for x in _s.EncodeAsIds(str(s))]
        d_f = lambda ids, _s=sp: str(_s.DecodeIds([int(x) for x in ids]))
        po = pb29.verify_single_token_ascii_pool(e_f, d_f, min_tokens=40)
        if po["eligible"]:
            enc, dec, tok_backend, pool_obj = e_f, d_f, "SentencePieceProcessor", po
    assert pool_obj is not None and pool_obj["eligible"], f"Tokenizer pool ineligible for {mid}"
    result["tok_backend"] = tok_backend
    result["tokenizer_sha256"] = SPEC.get("tokenizer_sha256", "")

    _sh_ord = {g: list(range(len(corpus_v3[g]))) for g in GENRES_3}
    _r0 = _rnd_ord.Random(SEED_GATE_4K)
    for _g in GENRES_3:
        _r0.shuffle(_sh_ord[_g])
    _sh_cur = {g: 0 for g in GENRES_3}
    gate_4k = pb32.build_p32_zero_wrap_items(enc, dec, pool_obj["pool"], corpus_v3, n_per_genre=N_GATE_PER_GENRE, n_distractors=15, target_len=T_CTX_4K, recent_keep=500, seed=SEED_GATE_4K, shared_genre_cursors=_sh_cur, shared_genre_orders=_sh_ord)
    eval_4k = pb32.build_p32_zero_wrap_items(enc, dec, pool_obj["pool"], corpus_v3, n_per_genre=N_EVAL_PER_GENRE, n_distractors=15, target_len=T_CTX_4K, recent_keep=500, seed=SEED_EVAL_4K, shared_genre_cursors=_sh_cur, shared_genre_orders=_sh_ord)
    bank_gate = [dict(it, genre=g) for g in GENRES_3 for it in gate_4k[g]]
    bank_eval = [dict(it, genre=g) for g in GENRES_3 for it in eval_4k[g]]
    result["bank4k_p33_sha256"] = pb32.compute_bank4k_sha256(bank_gate, bank_eval)
    result["bank4k_pre_doi_p32_sha256"] = SPEC.get("bank4k_sha256_pre_doi", "")

    # Gate G1_llr4k check (unchanged #29/#32 rule: >=18/24, >=5/genre, mean LLR_lse >= +2.0)
    gate_hits = 0
    gate_by_g = {"PROSE": 0, "CODE": 0, "JSONLOG": 0}
    llrs = []
    with torch.no_grad():
        for it in bank_gate:
            full_ids = list(it["prefix_ids"]) + list(it["query_ids"])
            ids = torch.tensor([full_ids], dtype=torch.long, device="cuda")
            logits_g, lc_g, _ = _prefill_sdpa_chunked(model, ids, want_w32=False, chunk_size=1024)
            dg = pb29.score_llr_and_diagnostics(logits_g.float().cpu().numpy().astype(np.float64), it["gold_tid"], it["distractor_tids"], dec, top_k=5)
            llrs.append(float(dg["llr_vs_lse_distractors"]))
            if int(dg["hit_16way_post_gt_050"]):
                gate_hits += 1
                gate_by_g[it["genre"]] += 1
            del lc_g, ids
    mean_llr = float(np.mean(llrs))
    g1_pass = bool(gate_hits >= 18 and all(v >= 5 for v in gate_by_g.values()) and mean_llr >= 2.0)
    result["gate_G1_llr4k"] = {
        "total_16way_gt_050": int(gate_hits),
        "by_genre": gate_by_g,
        "mean_llr_lse": round(mean_llr, 6),
        "pass_primary": g1_pass,
    }
    print(f"[GATE] {fid}: {gate_hits}/24 {gate_by_g} LLR={mean_llr:+.2f} pass={g1_pass}", flush=True)

    # ============================================================
    # BLOCK B: Static T_ctx=3968 Equal-Byte Pareto Quality (H3)
    # ============================================================
    q_sl_max = max(len(it["query_ids"]) for it in bank_eval) + 2
    k_bm_2048 = _extract_k_matched_fp16_budget(2048, hkv, hd, slack_per_head=q_sl_max, axis_k="per_channel", is_ragged=True)
    k_bm_full = _extract_k_matched_fp16_budget(T_CTX_4K, hkv, hd, slack_per_head=q_sl_max, axis_k="per_channel", is_ragged=False)
    result["k_bytes_matched_2048"] = int(k_bm_2048)
    result["k_bytes_matched_3968"] = int(k_bm_full)
    result["static_4k_q_sl_max"] = int(q_sl_max)

    kl_arms = ("kivi_2048", "q10_2048", "fp16_2048", "fp16_bm_2048", "kivi_3968", "q10_3968", "fp16_bm_3968")
    kl_by_arm = {a: [] for a in kl_arms}
    p16_hits_by_arm = {a: 0 for a in kl_arms}
    full_p16_hits = 0
    byte_chk_p0 = {}
    saved_p0_e2e = None

    with torch.no_grad():
        for idx_p, it in enumerate(bank_eval):
            p_ids = list(it["prefix_ids"])
            q_ids = list(it["query_ids"])
            p_len = len(p_ids)
            q_len = len(q_ids)
            assert p_len == T_CTX_4K and q_len >= 1
            ids_pref = torch.tensor([p_ids], dtype=torch.long, device="cuda")

            # Prefill prefix (3968) with w32 scores, then extend full-cache reference through query_ids
            _, lc_pref, w32_pref = _prefill_sdpa_chunked(model, ids_pref, want_w32=True, chunk_size=1024)
            dc_ref = DynamicCache()
            for si, (li, kt, vt) in enumerate(lc_pref):
                dc_ref.update(kt.clone(), vt.clone(), li)
            _P33["mode"] = "native"; _set_attn_impl(model, "sdpa")
            out_ref = call_model_with_cache(model, input_ids=torch.tensor([q_ids], dtype=torch.long, device="cuda"), cache_obj=dc_ref, use_cache=True)
            z_ref = out_ref.logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
            dg_f = pb29.score_llr_and_diagnostics(z_ref, it["gold_tid"], it["distractor_tids"], dec, top_k=2)
            full_p16_hits += int(dg_f["hit_16way_post_gt_050"])
            del out_ref, dc_ref

            li_map = {int(li): si for si, (li, _, _) in enumerate(lc_pref)}
            keeps_2048, meta_2048 = _build_adakv_keep_sets(w32_pref, k_mean=2048, sink_keep=4, alpha=0.25)
            keeps_bm2048, _ = _build_adakv_keep_sets(w32_pref, k_mean=k_bm_2048, sink_keep=4, alpha=0.25)
            keeps_bmfull, _ = _build_adakv_keep_sets(w32_pref, k_mean=k_bm_full, sink_keep=4, alpha=0.25)
            keeps_full = [[list(range(p_len)) for _ in range(hkv)] for _ in lc_pref]

            if idx_p == 0:
                saved_p0_e2e = (p_ids, q_ids, [(li, kt.cpu(), vt.cpu()) for (li, kt, vt) in lc_pref], w32_pref, keeps_2048, meta_2048)

            # Evaluate each arm ONE AT A TIME (zero math change, cuts Block B peak VRAM by ~3-4 GiB!)
            q_sl = q_sl_max
            arm_plan = [
                ("kivi_2048", keeps_2048, "int4", "per_channel", "kivi"),
                ("q10_2048", keeps_2048, "int4", "per_token", "q10"),
                ("fp16_2048", keeps_2048, "fp16", "", "fp16_splitk"),
                ("fp16_bm_2048", keeps_bm2048, "fp16", "", "fp16_splitk"),
                ("kivi_3968", keeps_full, "int4", "per_channel", "kivi"),
                ("q10_3968", keeps_full, "int4", "per_token", "q10"),
                ("fp16_bm_3968", keeps_bmfull, "fp16", "", "fp16_splitk"),
            ]
            b_cur = {}
            for an, k_sets, fam_k, ak_mode, ckind in arm_plan:
                kv_one = _build_kv_lists_from_lc(lc_pref, k_sets)
                if fam_k == "int4":
                    cobj = _build_fast_ragged_int4_cache(kv_one, axis_k=ak_mode, slack_per_head=q_sl, num_splits=8, max_h_q=hq, poison_slack_nan=False)
                else:
                    cobj = SplitKRaggedKVCache(kv_one, slack_per_head=q_sl, num_splits=8, max_h_q=hq, poison_slack_nan=False)
                del kv_one
                b_cur[an] = int(cobj.storage_audit()["kv_backing_storage_bytes"])
                if idx_p == 0:
                    byte_chk_p0[an] = b_cur[an]
                lg = None
                for qi, qtok in enumerate(q_ids):
                    lg = _score_l1_via_custom(model, cobj, ckind, qtok, p_len + qi, li_map, use_splits=8, append_step=True)
                z_a = lg.float().cpu().numpy().astype(np.float64)
                kl_r = compute_fp64_full_kl_no_eps(z_ref, z_a)
                kl_by_arm[an].append(float(kl_r["kl_full_nats"]))
                dg_a = pb29.score_llr_and_diagnostics(z_a, it["gold_tid"], it["distractor_tids"], dec, top_k=2)
                p16_hits_by_arm[an] += int(dg_a["hit_16way_post_gt_050"])
                del cobj
            assert b_cur["fp16_bm_2048"] >= b_cur["kivi_2048"], f"EQBYTE_2048_VIOL {b_cur['fp16_bm_2048']} < {b_cur['kivi_2048']}"
            assert b_cur["fp16_bm_3968"] >= b_cur["kivi_3968"], f"EQBYTE_3968_VIOL {b_cur['fp16_bm_3968']} < {b_cur['kivi_3968']}"
            if (idx_p + 1) % 6 == 0:
                print(f"  [BLOCK B {idx_p+1}/{len(bank_eval)}] {fid} elapsed={time.time()-t_start:.0f}s", flush=True)
            del lc_pref
            if (idx_p + 1) % 4 == 0:
                gc.collect()
            torch.cuda.empty_cache()

    kl_means = {a: float(np.mean(v)) for a, v in kl_by_arm.items()}
    result["static_4k_kl_means"] = {a: round(v, 6) for a, v in kl_means.items()}
    result["static_4k_p16_hits_of_24"] = dict(p16_hits_by_arm, full_fp16=int(full_p16_hits))
    result["static_4k_bytes_p0_measured"] = byte_chk_p0
    result["equal_byte_conservative_verified_2048"] = bool(byte_chk_p0["fp16_bm_2048"] >= byte_chk_p0["kivi_2048"])
    result["equal_byte_conservative_verified_3968"] = bool(byte_chk_p0["fp16_bm_3968"] >= byte_chk_p0["kivi_3968"])
    result["H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes"] = float(kl_means["kivi_2048"] - kl_means["fp16_bm_2048"])
    result["H3_secondary_eqbyte_3968"] = float(kl_means["kivi_3968"] - kl_means["fp16_bm_3968"])
    result["H3_secondary_same_tok_kivi_minus_fp16_2048"] = float(kl_means["kivi_2048"] - kl_means["fp16_2048"])
    result["H3_secondary_kivi_minus_q10_2048"] = float(kl_means["kivi_2048"] - kl_means["q10_2048"])
    print(f"[BLOCK B OK] {fid}: H3={result['H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes']:+.4f} "
          f"(kivi2k={kl_means['kivi_2048']:.3f} vs fp16bm={kl_means['fp16_bm_2048']:.3f} | "
          f"kivi4k={kl_means['kivi_3968']:.3f} vs fp16bm4k={kl_means['fp16_bm_3968']:.3f})", flush=True)

    # ============================================================
    # BLOCK C: Full-Model E2E 16-Tok Interleaved Decode (H1 + 8K)
    # ============================================================
    def _bench_e2e16(lc_src, w32_src, k_mean_val, abs_pos_start, seed_tok, tag_label):
        keeps, km_meta = _build_adakv_keep_sets(w32_src, k_mean=k_mean_val, sink_keep=4, alpha=0.25)
        kv_l = _build_kv_lists_from_lc(lc_src, keeps)
        li_map = {int(li): si for si, (li, _, _) in enumerate(lc_src)}
        max_len_r = max(len(x) for kl in keeps for x in kl)
        use_s = iso_grid[str(min((512, 1024, 2048, 4096, 8192), key=lambda x: abs(x - k_mean_val)))]["best_S_warmup"]

        def _run_16(mode_name):
            if mode_name == "sdpa_rect":
                # Build padded rectangular DynamicCache to max_len_r
                dc = DynamicCache()
                for si, (li, kt, vt) in enumerate(lc_src):
                    dc.update(kt[:, :, -max_len_r:, :].clone(), vt[:, :, -max_len_r:, :].clone(), li)
                _P33["mode"] = "native"; _set_attn_impl(model, "sdpa")
                t_id = seed_tok
                s_ev = torch.cuda.Event(enable_timing=True); e_ev = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(); s_ev.record()
                with torch.no_grad():
                    for st in range(16):
                        inp = torch.tensor([[t_id]], dtype=torch.long, device="cuda")
                        out = call_model_with_cache(model, input_ids=inp, cache_obj=dc, use_cache=True)
                        t_id = int(out.logits[0, -1].argmax().item())
                e_ev.record(); torch.cuda.synchronize()
                ms = float(s_ev.elapsed_time(e_ev))
                del dc
                return ms
            if mode_name == "kivi":
                cobj = _build_fast_ragged_int4_cache(kv_l, axis_k="per_channel", slack_per_head=18, num_splits=use_s["kivi"], max_h_q=hq, poison_slack_nan=False)
                ck = "kivi"; ns_v = use_s["kivi"]
            elif mode_name == "q10":
                cobj = _build_fast_ragged_int4_cache(kv_l, axis_k="per_token", slack_per_head=18, num_splits=use_s["q10"], max_h_q=hq, poison_slack_nan=False)
                ck = "q10"; ns_v = use_s["q10"]
            else:
                cobj = SplitKRaggedKVCache(kv_l, slack_per_head=18, num_splits=use_s["fp16_splitk"], max_h_q=hq, poison_slack_nan=False)
                ck = "fp16_splitk"; ns_v = use_s["fp16_splitk"]
            t_id = seed_tok
            s_ev = torch.cuda.Event(enable_timing=True); e_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); s_ev.record()
            with torch.no_grad():
                for st in range(16):
                    lg = _score_l1_via_custom(model, cobj, ck, t_id, abs_pos_start + st, li_map, use_splits=ns_v, append_step=True)
                    t_id = int(lg.argmax().item())
            e_ev.record(); torch.cuda.synchronize()
            ms = float(s_ev.elapsed_time(e_ev))
            del cobj
            return ms

        modes = ["kivi", "q10", "fp16_splitk", "sdpa_rect"]
        # 2 warmup rounds (disjoint)
        for _ in range(2):
            for mn in modes: _run_16(mn)
        # 8 interleaved shuffled rounds
        samps = {mn: [] for mn in modes}
        for _ in range(8):
            for mi in rng_perm.permutation(len(modes)):
                mn = modes[int(mi)]
                samps[mn].append(_run_16(mn))

        # Byte snapshot for this E2E config
        ck_m = _build_fast_ragged_int4_cache(kv_l, axis_k="per_channel", slack_per_head=18, num_splits=use_s["kivi"], max_h_q=hq, poison_slack_nan=False).storage_audit()["kv_backing_storage_bytes"]
        cf_m = SplitKRaggedKVCache(kv_l, slack_per_head=18, num_splits=use_s["fp16_splitk"], max_h_q=hq, poison_slack_nan=False).storage_audit()["kv_backing_storage_bytes"]
        del kv_l
        torch.cuda.empty_cache()
        return {
            "label": tag_label,
            "k_meta": km_meta,
            "best_S_used": use_s,
            "median_ms_16tok": {m: round(float(np.median(v)), 3) for m, v in samps.items()},
            "kivi_over_fp16_splitk": _paired_boot_ratio(samps["kivi"], samps["fp16_splitk"], seed=perm_seed + k_mean_val),
            "q10_over_fp16_splitk": _paired_boot_ratio(samps["q10"], samps["fp16_splitk"], seed=perm_seed + k_mean_val + 1),
            "kivi_over_sdpa_rect": _paired_boot_ratio(samps["kivi"], samps["sdpa_rect"], seed=perm_seed + k_mean_val + 2),
            "kv_backing_kivi_total_bytes": int(ck_m),
            "kv_backing_fp16_ragged_total_bytes": int(cf_m),
        }

    p0_ids, p0_q_ids, p0_lc_m1_cpu, p0_w32_m1, _, _ = saved_p0_e2e
    p0_lc_m1 = [(li, kt.cuda(), vt.cuda()) for (li, kt, vt) in p0_lc_m1_cpu]
    del p0_lc_m1_cpu
    torch.cuda.empty_cache()
    e2e_1024 = _bench_e2e16(p0_lc_m1, p0_w32_m1, 1024, len(p0_ids), int(p0_q_ids[0]), "e2e_4k_k1024")
    e2e_2048 = _bench_e2e16(p0_lc_m1, p0_w32_m1, 2048, len(p0_ids), int(p0_q_ids[0]), "e2e_4k_k2048")
    del saved_p0_e2e, p0_lc_m1
    gc.collect()
    torch.cuda.empty_cache()

    result["e2e_1024"] = e2e_1024
    result["e2e_2048"] = e2e_2048
    result["H1_e2e16_k2048_log_lat_kivi_over_fp16_ragged_splitk"] = e2e_2048["kivi_over_fp16_splitk"]["mean_log_ratio"]

    # Secondary pre-declared 17-model native-8K E2E (chunked SDPA prefill -> T=8128 + 16 tok!)
    e2e_8k_res = {"eligible": bool(SPEC.get("e2e_8k_eligible")), "ran": False}
    if SPEC.get("e2e_8k_eligible"):
        try:
            tok_stream = list(p0_ids)
            while len(tok_stream) < T_CTX_8K:
                tok_stream.extend(p0_ids[4:])
            tok_8k = torch.tensor([tok_stream[:T_CTX_8K]], dtype=torch.long, device="cuda")
            with torch.no_grad():
                _, lc_8k, w32_8k = _prefill_sdpa_chunked(model, tok_8k, want_w32=True, chunk_size=1024)
            e2e_8k_res["ran"] = True
            e2e_8k_res["k4096"] = _bench_e2e16(lc_8k, w32_8k, 4096, T_CTX_8K, int(tok_stream[T_CTX_8K - 1]), "e2e_8k_k4096")
            e2e_8k_res["k8128"] = _bench_e2e16(lc_8k, w32_8k, T_CTX_8K, T_CTX_8K, int(tok_stream[T_CTX_8K - 1]), "e2e_8k_k8128")
            del lc_8k, w32_8k, tok_8k
            torch.cuda.empty_cache()
        except Exception as e8:
            e2e_8k_res["error"] = repr(e8)[:300]
            torch.cuda.empty_cache()
    result["e2e_8k_secondary"] = e2e_8k_res
    result["peak_vram_gib"] = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 3)
    result["elapsed_sec"] = round(time.time() - t_start, 2)
    result["status"] = "OK"

    out_p = OUT_DIR / f"{re.sub(r'[^A-Za-z0-9._-]+', '__', mid)}.json"
    out_p.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"SHARD DONE {mid} status=OK H1={result['H1_e2e16_k2048_log_lat_kivi_over_fp16_ragged_splitk']:+.4f} "
          f"H2={result['H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS']:+.4f} "
          f"H3={result['H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes']:+.4f} "
          f"vram={result['peak_vram_gib']:.2f}GiB elapsed={result['elapsed_sec']:.1f}s", flush=True)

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
    print(f"SHARD DONE {mid} status={err_obj['status']} err={str(exc)[:200]}", flush=True)
'''


def _build_omri_bundle_b64() -> str:
    files: Dict[str, str] = {}
    for p in sorted((REPO_ROOT / "omri").rglob("*.py")):
        if "ragged_int4_splitk_mri.py" in p.name:
            continue
        files[p.relative_to(REPO_ROOT).as_posix()] = p.read_text("utf-8")
    # Minimal pyproject.toml for pip install --no-deps
    files["pyproject.toml"] = (
        "[build-system]\nrequires = ['setuptools']\nbuild-backend = 'setuptools.build_meta'\n"
        "[project]\nname = 'omri'\nversion = '1.3.2'\n"
        "[tool.setuptools.packages.find]\ninclude = ['omri*']\n"
    )
    return base64.b64encode(zlib.compress(json.dumps(files).encode("utf-8"), 9)).decode("ascii")


def _extract_text(res: Dict[str, Any]) -> str:
    parts: List[str] = []
    def _walk(x: Any) -> None:
        if isinstance(x, str):
            parts.append(x)
        elif isinstance(x, dict):
            for k, v in x.items():
                if k in ("text", "stdout", "output", "stderr", "value", "data", "content", "outputs"):
                    _walk(v)
        elif isinstance(x, list):
            for it in x:
                _walk(it)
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
                sess = str(cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip33-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)["name"])
            time.sleep(3.0 * (att + 1))
    raise RuntimeError(f"_exec failed: {last[:300]}")


def _upload_b64(tp: pathlib.Path, rt_name: str, sess: str, remote_path: str, raw: bytes) -> str:
    comp = zlib.compress(raw, level=9)
    b64 = base64.b64encode(comp).decode("ascii")
    chunk_sz = 240_000
    tmp_z = "/tmp/_up.zlib.b64"
    _, sess = _exec(tp, rt_name, sess, f"import pathlib; pathlib.Path({tmp_z!r}).write_text('')", timeout=60)
    for i in range(0, len(b64), chunk_sz):
        ch = b64[i : i + chunk_sz]
        _, sess = _exec(
            tp, rt_name, sess,
            f"open({tmp_z!r}, 'a').write({ch!r})",
            timeout=90,
        )
    _, sess = _exec(
        tp, rt_name, sess,
        f"import base64, pathlib, zlib; pathlib.Path({remote_path!r}).write_bytes(zlib.decompress(base64.b64decode(pathlib.Path({tmp_z!r}).read_text())))",
        timeout=90,
    )
    return sess


def _download_b64(tp: pathlib.Path, rt_name: str, sess: str, remote_path: str) -> Tuple[bytes, str]:
    ln_txt, sess = _exec(tp, rt_name, sess, f"import base64, pathlib; d=base64.b64encode(pathlib.Path({remote_path!r}).read_bytes()).decode('ascii'); print('LEN='+str(len(d))); open('/tmp/_dl.b64','w').write(d)", timeout=90)
    m = re.search(r"LEN=(\d+)", ln_txt)
    assert m, f"Missing LEN in {ln_txt[:200]}"
    tot = int(m.group(1))
    chunks: List[str] = []
    step = 180_000
    for i in range(0, tot, step):
        ct, sess = _exec(tp, rt_name, sess, f"s=open('/tmp/_dl.b64').read()[{i}:{i+step}]; print('__B__'+s+'__E__')", timeout=90)
        mc = re.search(r"__B__([A-Za-z0-9+/=]+)__E__", ct)
        assert mc, f"Missing chunk at {i}"
        chunks.append(mc.group(1))
    return base64.b64decode("".join(chunks)), sess


def _discover_idle_gpu_tokens() -> List[pathlib.Path]:
    out: List[pathlib.Path] = []
    for tp in sorted(cm.CONFIG_DIR.glob("colab_cred*.json"), key=lambda p: p.name):
        if tp.name in SKIP_TOKENS:
            continue
        try:
            rts = cm.call_colab_tool("list_runtimes", {}, timeout=15, token_path=tp).get("runtimes") or []
            if rts:
                continue  # NEVER touch busy runtimes belonging to other jobs!
            specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=15, token_path=tp).get("runtimeSpecs") or []
            if any(s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU" for s in specs):
                out.append(tp)
        except Exception:
            continue
    return out


def _run_one_model(spec: Dict[str, Any], tok_q: "queue.Queue[pathlib.Path]", bundle_b64: str, files_map: Dict[str, bytes]) -> Dict[str, Any]:
    mid = spec["model_id"]
    fid = spec["family_id"]
    out_file = SHARD_DIR / f"{_safe_name(mid)}.json"
    if out_file.is_file():
        old = json.loads(out_file.read_text("utf-8"))
        if old.get("status") == "OK":
            print(f"[SKIP DONE] {fid}", flush=True)
            return old

    tp = None
    rt_name = ""
    tried_tps: List[pathlib.Path] = []
    try:
        cr = None
        for _att in range(min(32, max(1, tok_q.qsize() + 2))):
            cand_tp = tok_q.get()
            try:
                specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=cand_tp).get("runtimeSpecs") or []
                elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
                if not elig:
                    tried_tps.append(cand_tp)
                    continue
                chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
                with _CREATE_LOCK:
                    wait = 3.5 - (time.time() - _LAST_CREATE_TS[0])
                    if wait > 0:
                        time.sleep(wait)
                    _LAST_CREATE_TS[0] = time.time()
                cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=cand_tp)
                tp = cand_tp
                break
            except Exception as ce:
                print(f"  [SLOT SKIP] {cand_tp.name} for {fid}: {str(ce)[:100]}", flush=True)
                tried_tps.append(cand_tp)
                continue
        for back_tp in tried_tps:
            tok_q.put(back_tp)
        tried_tps.clear()
        assert tp is not None and cr is not None, f"All attempted Colab GPU slots failed for {fid}"
        rt_name = str(cr["name"])
        sess = ""
        last_sess_err = ""
        for _sa in range(8):
            try:
                if _sa > 0:
                    time.sleep(min(20.0, 4.0 * _sa))
                sess = str(cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip33-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)["name"])
                break
            except Exception as se:
                last_sess_err = str(se)
        assert sess, f"create_session failed after retries on {tp.name}: {last_sess_err[:180]}"
        fr_txt, sess = _exec(tp, rt_name, sess, "import torch; f,t=torch.cuda.mem_get_info(); print(f'FREE_GIB={f/1024**3:.2f}')", timeout=60)
        m_fr = re.search(r"FREE_GIB=([\d.]+)", fr_txt)
        free_gib = float(m_fr.group(1)) if m_fr else 0.0
        if free_gib < 12.5:
            raise RuntimeError(f"DIRTY_T4_NEIGHBOR free={free_gib:.2f}GiB (<12.5)")
        print(f"[LAUNCH] {fid} ({mid}) -> {tp.name} (free={free_gib:.2f}GiB)", flush=True)

        setup_code = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            f"pkg_b64 = {bundle_b64!r}",
            "pkg = pathlib.Path('/tmp/omri_p33_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
            "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('P33_SETUP_OK', flush=True)",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
        assert "P33_SETUP_OK" in out_s, out_s[-300:]

        for rpath, raw in files_map.items():
            sess = _upload_b64(tp, rt_name, sess, rpath, raw)
        sess = _upload_b64(tp, rt_name, sess, "/tmp/omri_p33_spec.json", json.dumps(spec).encode("utf-8"))
        sess = _upload_b64(tp, rt_name, sess, "/tmp/run_p33_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))

        _, sess = _exec(tp, rt_name, sess, "import subprocess, sys, pathlib\nlog=open('/tmp/p33.log','w')\np=subprocess.Popen([sys.executable,'-B','-u','/tmp/run_p33_colab.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\npathlib.Path('/tmp/p33.pid').write_text(str(p.pid))\n", timeout=60)
        done = False
        t0 = time.time()
        for pi in range(200):
            time.sleep(15.0)
            st_out, sess = _exec(
                tp, rt_name, sess,
                "import os, pathlib\npid=int(pathlib.Path('/tmp/p33.pid').read_text().strip())\nalive=False\ntry:\n os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\nexcept Exception: alive=False\nprint('ALIVE='+str(alive))\nprint('__T__')\nprint(pathlib.Path('/tmp/p33.log').read_text('utf-8',errors='replace')[-600:] if pathlib.Path('/tmp/p33.log').is_file() else '')\n",
                timeout=60,
            )
            if "ALIVE=True" not in st_out or "SHARD DONE" in st_out:
                done = True
                break
            if pi % 4 == 0:
                lns = [x for x in st_out.split("__T__")[-1].splitlines() if x.strip()]
                print(f"  [POLL {pi+1}] {fid} ({time.time()-t0:.0f}s): {lns[-1][:105] if lns else '...'}", flush=True)
        assert done, f"Timeout waiting for {fid}"

        raw_b, sess = _download_b64(tp, rt_name, sess, f"/tmp/paper33_shards/{_safe_name(mid)}.json")
        obj = json.loads(raw_b.decode("utf-8"))
        with LOCK:
            atomic_write_json(out_file, obj)
        if obj.get("status") == "OK":
            print(
                f"[DONE OK] {fid}: H1={obj['H1_e2e16_k2048_log_lat_kivi_over_fp16_ragged_splitk']:+.4f} "
                f"H2={obj['H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS']:+.4f} "
                f"H3={obj['H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes']:+.4f} "
                f"G1={obj['gate_G1_llr4k']['total_16way_gt_050']}/24({obj['gate_G1_llr4k']['pass_primary']}) "
                f"vram={obj['peak_vram_gib']:.2f}GiB {obj['elapsed_sec']}s",
                flush=True,
            )
        else:
            print(f"[DONE {obj.get('status')}] {fid}: {str(obj.get('error',''))[:220]}", flush=True)
        return obj
    except Exception as exc:
        err = {"family_id": fid, "model_id": mid, "status": "INFRA_ERROR", "error": repr(exc)[:300]}
        print(f"[INFRA_ERR] {fid} ({tp.name if tp is not None else 'none'}): {err['error']}", flush=True)
        return err
    finally:
        for back_tp in tried_tps:
            tok_q.put(back_tp)
        if rt_name and tp is not None:
            try:
                cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
            except Exception:
                pass
        if tp is not None:
            tok_q.put(tp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="Comma-separated family_ids subset (empty = all 24)")
    ap.add_argument("--max-workers", type=int, default=8)
    args = ap.parse_args()

    ast.parse(REMOTE_RUNNER_PY)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    assert PRESPEC_PATH.is_file() and PREREG_RECEIPT_PATH.is_file(), "Missing prespec or prereg receipt!"
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    rc = json.loads(PREREG_RECEIPT_PATH.read_text("utf-8"))
    assert str(rc.get("doi") or "").startswith("10.5281/zenodo.") and rc.get("public_http") == 200
    prereg_utc = str(rc["published_utc"])
    prereg_doi = str(rc["doi"])
    mod_sha = hashlib.sha256(RAG_MOD_PATH.read_bytes()).hexdigest()
    e2e_8k_set = set(prespec["pre_declared_e2e_8k_native_subset_17"])

    cohort = list(prespec["cohort"])
    if args.models.strip():
        want = {x.strip() for x in args.models.split(",") if x.strip()}
        cohort = [c for c in cohort if c["family_id"] in want]
    assert cohort, "Empty model selection!"

    specs = []
    for c in cohort:
        sc = dict(c)
        sc["prereg_published_utc"] = prereg_utc
        sc["prereg_doi"] = prereg_doi
        sc["expected_mod_sha256"] = mod_sha
        sc["e2e_8k_eligible"] = (c["family_id"] in e2e_8k_set)
        specs.append(sc)

    idle_tps = _discover_idle_gpu_tokens()
    proven_t4 = {
        "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json", "reserved_colab_cred.json",
    }
    idle_tps.sort(key=lambda p: (0 if p.name in proven_t4 else 1, p.name))
    print(f"[FLEET START] models={len(specs)} idle_gpu_tokens={len(idle_tps)} prereg={prereg_doi} ({prereg_utc})", flush=True)
    assert idle_tps, "No idle Colab GPU tokens!"

    tok_q: "queue.Queue[pathlib.Path]" = queue.Queue()
    for tp in idle_tps:
        tok_q.put(tp)

    bundle_b64 = _build_omri_bundle_b64()
    files_map = {
        "/tmp/ragged_int4_splitk_mri.py": RAG_MOD_PATH.read_bytes(),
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
    print(f"[FLEET FINISHED] ok={ok}/{len(results)}", flush=True)


if __name__ == "__main__":
    main()

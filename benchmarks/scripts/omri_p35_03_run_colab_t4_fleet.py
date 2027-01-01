#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p35_03_run_colab_t4_fleet.py`

24-model homogeneous free-tier Google Colab **`Tesla T4 (sm_75, 14.56 GiB, 0 B CPU offload)`**
fleet runner for **OMRI Preprint #35 (`OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL`, target `OMRI v1.3.5`)**.

Strictly enforces:
  - external CERN Zenodo Pre-Reg DOI (`public_http == 200`, `launch_utc > prereg_published_utc`),
  - untouched frozen `#33` (`d1f67206...`) & frozen `#34` (`d27e818e...`) SHAs verified on-device,
  - deterministic 0-spill eligible `num_warps` sets from pre-DOI synthetic census,
  - never touches busy unrelated Colab VMs, deletes every spawned VM in `finally:`.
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

S3 = REPO_ROOT / "results" / "sprint3_live"
PRESPEC_PATH = S3 / "omri_paper35_prespec.json"
PREREG_RC_PATH = S3 / "omri_paper35_prereg_zenodo_receipt.json"
SHARD_DIR = S3 / "_paper35_shards"
CORPUS_PATH = S3 / "omri_paper32_corpus_2026_v3.json"
P33_MOD = REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
P34_MOD = REPO_ROOT / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"
P35_MOD = REPO_ROOT / "omri" / "instruments" / "int4_gqa_warpsweep_orderctrl_mri.py"
PB28_PY = REPO_ROOT / "scripts" / "omri_p28_prompt_bank.py"
PB29_PY = REPO_ROOT / "scripts" / "omri_p29_prompt_bank.py"
PB30_PY = REPO_ROOT / "scripts" / "omri_p30_prompt_bank.py"
PB31_PY = REPO_ROOT / "scripts" / "omri_p31_prompt_bank.py"
PB32_PY = REPO_ROOT / "scripts" / "omri_p32_prompt_bank.py"

PIN_TRANSFORMERS = "5.20.2"
SKIP_TOKENS = {"reserved_colab_cred.json", "reserved_colab_cred.json"}
LOCK = threading.Lock()
_CREATE_LOCK = threading.Lock()
_ACTIVE_RT_NAMES: set[str] = set()
_DEAD_TOKENS: Dict[str, float] = {}
_LAST_CREATE_TS = [0.0]


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", mid)


def _build_omri_bundle_b64() -> str:
    files = {}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        files[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text("utf-8")
    files["pyproject.toml"] = (
        '[build-system]\nrequires = ["setuptools>=68"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "omri"\nversion = "1.3.4"\ndependencies = ["numpy>=1.24"]\n'
        '[tool.setuptools.packages.find]\ninclude = ["omri*"]\n'
    )
    return base64.b64encode(zlib.compress(json.dumps(files).encode("utf-8"), level=9)).decode("ascii")


REMOTE_RUNNER_PY = r'''
import gc, hashlib, json, math, os, pathlib, random as _rnd_ord, re, subprocess, sys, time, traceback
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
import inspect
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

sys.path.insert(0, "/tmp")
import omri_p29_prompt_bank as pb29
import omri_p32_prompt_bank as pb32
from omri.core.cache_call import call_model_with_cache
from omri.instruments import ragged_int4_splitk_mri as rint4
from omri.instruments import int4_gqa_fused_decode_mri as gqa34
from omri.instruments import int4_gqa_warpsweep_orderctrl_mri as ws35
from omri.instruments.splitk_rollout_ragged_mri import SplitKRaggedKVCache
from omri.instruments.ragged_int4_splitk_suite import build_fast_ragged_int4_cache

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
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

SPEC = json.loads(pathlib.Path("/tmp/omri_p35_spec.json").read_text("utf-8"))
OUT_DIR = pathlib.Path("/tmp/paper35_shards"); OUT_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_V3_SHA_EXP = str(SPEC["corpus_v3_sha256"])
PRIMARY_S = 32
N_BLOCKS = 16
DIAG_FAMS = {"danube3_4b_b", "pleias_3b_prev", "apertus11_1p5b_it", "kanana2_3b_it", "olmo2_1b_it"}

def _query_nvsmi():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active", "--format=csv,noheader,nounits"],
            timeout=10,
        ).decode("utf-8", errors="replace").strip().splitlines()[0]
        ps = [x.strip() for x in out.split(",")]
        return {
            "clock_sm_mhz": float(ps[0]) if ps[0] not in ("N/A", "[N/A]", "") else None,
            "clock_mem_mhz": float(ps[1]) if ps[1] not in ("N/A", "[N/A]", "") else None,
            "temp_c": float(ps[2]) if ps[2] not in ("N/A", "[N/A]", "") else None,
            "power_w": float(ps[3]) if ps[3] not in ("N/A", "[N/A]", "") else None,
            "throttle_hex": ps[4] if len(ps) > 4 else "0x0",
            "throttled": (len(ps) > 4 and ps[4] not in ("0x0000000000000000", "0x0", "0", "[N/A]", "N/A")),
        }
    except Exception as e:
        return {"err": str(e)[:80], "throttled": False}

def _build_fp16_flat_buffers(lens, ks, vs):
    cu = [0]
    for ln in lens: cu.append(cu[-1] + int(ln))
    k_flat = torch.cat(ks, dim=0).contiguous()
    v_flat = torch.cat(vs, dim=0).contiguous()
    return k_flat, v_flat, torch.tensor(cu, dtype=torch.int32, device=k_flat.device), torch.tensor(lens, dtype=torch.int32, device=k_flat.device)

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

_P35 = {
    "mode": "native", "wrap_obj": None, "base_obj": None, "arm": "V11",
    "bundle": None, "out_bufs": [], "use_splits": PRIMARY_S, "use_nw": 2,
    "use_qt": 2, "use_tn": 32, "li_map": {}, "seq_cursor": 0, "abs_pos": 0,
}

def _p35_custom_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    if _P35["mode"] == "custom_decode":
        li_m = int(getattr(module, "layer_idx", -1))
        si = _P35["li_map"].get(li_m)
        if si is None:
            si = int(_P35["seq_cursor"]); _P35["seq_cursor"] = si + 1
        b = _P35["bundle"]; ns = int(_P35["use_splits"]); nw = int(_P35["use_nw"])
        q2d = query[0, :, 0, :].contiguous()
        out2d = _P35["out_bufs"][si]
        if _P35["arm"] == "V11":
            w = _P35["wrap_obj"]
            w.launch_append_one_step_graph_safe(si, key[0, :, 0, :].contiguous(), value[0, :, 0, :].contiguous(), int(_P35["abs_pos"]), b)
            ws35.launch_coal_with_cfg(b, w, si, q2d, out2d, ns, int(_P35["use_qt"]), int(_P35["use_tn"]), nw, sm_scale=sc)
            return out2d.reshape(1, int(q2d.shape[0]), 1, int(q2d.shape[1])), None
        else:
            pc = _P35["base_obj"]; lyr = pc.layers[si]
            pc.append_one_step(si, key[0, :, 0, :].contiguous(), value[0, :, 0, :].contiguous(), abs_pos=int(_P35["abs_pos"]), use_triton_append=True)
            hd_l = int(lyr["head_dim"]); hkv_l = int(lyr["h_kv"]); g_l = int(q2d.shape[0]) // hkv_l
            ws35.launch_fp16_splitk_with_nw(b, q2d, out2d, lyr["k_flat"], lyr["v_flat"], lyr["cu_seqlens_k"], lyr["cur_lens"], pc.ws_m, pc.ws_l, pc.ws_acc, g_l, hd_l, ns, nw, tile_n=int(_P35["use_tn"]), sm_scale=sc)
            return out2d.reshape(1, int(q2d.shape[0]), 1, hd_l), None
    h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
    ke_t = key.repeat_interleave(nr, dim=1) if nr > 1 else key
    ve_t = value.repeat_interleave(nr, dim=1) if nr > 1 else value
    attn_out = torch.nn.functional.scaled_dot_product_attention(query, ke_t, ve_t, attn_mask=attention_mask, is_causal=(attention_mask is None and int(query.shape[-2]) > 1), scale=sc)
    return attn_out.transpose(1, 2).contiguous(), None

def _register_p35():
    try: ALL_ATTENTION_FUNCTIONS.register("omri_p35", _p35_custom_attn)
    except Exception: ALL_ATTENTION_FUNCTIONS["omri_p35"] = _p35_custom_attn

def _set_attn_impl(model, impl_name):
    if hasattr(model, "set_attn_implementation"):
        try: model.set_attn_implementation(impl_name); return
        except Exception: pass
    if hasattr(model, "config"): model.config._attn_implementation = impl_name
    for _, m in _find_attn_modules(model):
        if hasattr(m, "config"): m.config._attn_implementation = impl_name

def _prefill_sdpa_chunked(model, input_ids, chunk_size=256):
    T = int(input_ids.shape[1]); dc = DynamicCache()
    _P35["mode"] = "native"; _set_attn_impl(model, "sdpa")
    pos = 0
    with torch.no_grad():
        while pos < T:
            end = min(T, pos + chunk_size)
            inp = input_ids[:, pos:end]
            try: out = call_model_with_cache(model, input_ids=inp, cache_obj=dc, use_cache=True, logits_to_keep=1)
            except TypeError: out = call_model_with_cache(model, input_ids=inp, cache_obj=dc, use_cache=True)
            pkv_out = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
            if pkv_out is not None: dc = pkv_out
            del out; pos = end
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
    return lc

def _time_graph_once(cg):
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record(); cg.replay(); e1.record(); torch.cuda.synchronize()
    return float(e0.elapsed_time(e1))

def _time_graph_n(cg, n_rep):
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n_rep):
        cg.replay()
    e1.record(); torch.cuda.synchronize()
    return float(e0.elapsed_time(e1))

def _run_shard():
    t_start = time.time()
    launch_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prereg_utc = str(SPEC["prereg_published_utc"])
    assert launch_utc > prereg_utc, f"PREREG_VIOLATION {launch_utc} <= {prereg_utc}"

    p33_sha = hashlib.sha256(pathlib.Path(rint4.__file__).read_bytes()).hexdigest()
    p34_sha = hashlib.sha256(pathlib.Path(gqa34.__file__).read_bytes()).hexdigest()
    p35_sha = hashlib.sha256(pathlib.Path(ws35.__file__).read_bytes()).hexdigest()
    assert p33_sha == SPEC["expected_p33_sha256"], p33_sha
    assert p34_sha == SPEC["expected_p34_sha256"], p34_sha
    assert p35_sha == SPEC["expected_p35_sha256"], p35_sha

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
    bd = 1 << (hd - 1).bit_length()
    def_tn = 16 if bd >= 256 else 32
    p34_cfg = gqa34.select_q_tile_config(hd, g_ratio)
    p34_qt = int(p34_cfg["q_tile"]); p34_nw = int(p34_cfg["num_warps"])
    p33_fp16_nw = ws35.historical_fp16_nw_p33(hd)
    elig_key = f"hd{hd}_G{g_ratio}"
    elig_map = SPEC["eligible_0spill_nw_by_hd_G"][elig_key]

    perm_seed = int(hashlib.sha256(f"{fid}::{mid}".encode("utf-8")).hexdigest()[:16], 16) ^ ws35.WARPSWEEP_BASE_SEED
    rng = np.random.default_rng(perm_seed)
    sel_iso, ev_iso = ws35.make_randomized_block_split(N_BLOCKS, perm_seed + 35)
    sel_e2e, ev_e2e = ws35.make_randomized_block_split(N_BLOCKS, perm_seed + 2035)
    bundle = gqa34.get_triton_gqa_fused_kernels()
    assert bundle is not None

    result = {
        "family_id": fid, "model_id": mid, "canonical_org": SPEC["canonical_org"], "attn_group": SPEC["attn_group"],
        "revision": rev, "hq": hq, "hkv": hkv, "hd": hd, "nl": nl, "group_size": g_ratio,
        "default_tile_n": def_tn, "p34_q_tile": p34_qt, "p34_v11_nw": p34_nw, "p33_fp16_nw": p33_fp16_nw,
        "eligible_nws": elig_map,
        "shard_launch_utc": launch_utc, "prereg_published_utc": prereg_utc, "prereg_doi": SPEC["prereg_doi"],
        "frozen_p33_sha256": p33_sha, "frozen_p34_sha256": p34_sha, "prereg_p35_sha256": p35_sha,
        "perm_seed": int(perm_seed % (2**53)),
        "select_idx_iso": sel_iso, "eval_idx_iso": ev_iso,
        "select_idx_e2e": sel_e2e, "eval_idx_e2e": ev_e2e,
        "gpu_name": gpu_name, "gpu_uuid": gpu_uuid, "gpu_cap": cap,
        "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "pip_freeze_lines_sha256": pip_lines_sha, "pip_freeze_lf": pip_raw,
        "status": "RUNNING",
    }

    # ============================================================
    # BLOCK A: Iso K=8192 Symmetric Warp Sweep + Held-Out Selection + 1x vs 10x Replay Gap
    # ============================================================
    ratios_8 = [0.40, 0.60, 0.80, 1.00, 1.15, 1.35, 1.45, 1.25]
    head_fracs = [ratios_8[i % len(ratios_8)] for i in range(hkv)]
    mean_f = sum(head_fracs) / len(head_fracs)
    head_fracs = [x / mean_f for x in head_fracs]
    lens = [max(32, int(round(8192 * f))) for f in head_fracs]
    q_iso = torch.randn((hq, hd), dtype=torch.float16, device="cuda")
    out_iso = torch.empty((hq, hd), dtype=torch.float16, device="cuda")
    ks = [torch.randn((ln, hd), dtype=torch.float16, device="cuda") for ln in lens]
    vs = [torch.randn((ln, hd), dtype=torch.float16, device="cuda") for ln in lens]
    c_base = build_fast_ragged_int4_cache([(ks, vs)], axis_k="per_channel", slack_per_head=32, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
    wrap = gqa34.CoalescedRaggedInt4KVCache(c_base, coal_k=True, drop_orig_k=False)
    kf, vf, cu_t, len_t = _build_fp16_flat_buffers(lens, ks, vs)
    ref_fp32 = rint4.ragged_int4_splitk_eager_ref(q_iso, c_base, 0)

    tx_ok = bool(torch.equal(c_base.layers[0]["k_q_pk"], gqa34.transpose_k_pk_coal_to_orig(wrap.k_q_pk_c[0])))
    assert tx_ok
    sa_v00 = c_base.storage_audit()
    ab_k = rint4.compute_ragged_int4_layer_bytes(lens, hd, axis_k="per_channel", slack_per_head=32, h_q=hq)
    assert int(sa_v00["kv_backing_storage_bytes"]) == int(ab_k["int4_backing_kv_bytes"])
    assert int(wrap.k_q_pk_c[0].nbytes) == int(c_base.layers[0]["k_q_pk"].nbytes)

    arm_fns = {}
    kernel_meta = {}
    def _mk_fp(nw_): return lambda: ws35.launch_fp16_splitk_with_nw(bundle, q_iso, out_iso, kf, vf, cu_t, len_t, c_base.ws_m, c_base.ws_l, c_base.ws_acc, g_ratio, hd, PRIMARY_S, nw_, tile_n=def_tn)
    def _mk_co(qt_, nw_): return lambda: ws35.launch_coal_with_cfg(bundle, wrap, 0, q_iso, out_iso, PRIMARY_S, qt_, def_tn, nw_)

    for nw in elig_map["FP16_SplitK"]:
        an = f"FP16_nw{nw}"; arm_fns[an] = _mk_fp(nw)
        ck = arm_fns[an](); kernel_meta[an] = ws35.extract_compiled_kernel_ptx_sha(ck)
        assert int(kernel_meta[an]["n_spills"] or 0) == 0
    for nw in elig_map["V11"]:
        an = f"V11_nw{nw}"; arm_fns[an] = _mk_co(p34_qt, nw)
        ck = arm_fns[an](); kernel_meta[an] = ws35.extract_compiled_kernel_ptx_sha(ck)
        err = float((out_iso.float() - ref_fp32.float()).abs().max().item())
        assert err <= 2.5e-2 and int(kernel_meta[an]["n_spills"] or 0) == 0, f"{fid} {an} err={err}"
    for nw in elig_map["V01"]:
        an = f"V01_nw{nw}"; arm_fns[an] = _mk_co(1, nw)
        ck = arm_fns[an](); kernel_meta[an] = ws35.extract_compiled_kernel_ptx_sha(ck)
        assert int(kernel_meta[an]["n_spills"] or 0) == 0
    arm_fns["V00"] = lambda: wrap.launch_decode_attention_static(0, q_iso, out_iso, arm="V00", num_splits=PRIMARY_S, bundle=bundle)
    _, ck0 = arm_fns["V00"](); kernel_meta["V00"] = ws35.extract_compiled_kernel_ptx_sha(ck0)
    assert int(kernel_meta["V00"]["n_spills"] or 0) == 0

    mpool_a = torch.cuda.graph_pool_handle()
    graphs_a = {}
    for an, fn in arm_fns.items():
        for _ in range(5): fn()
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, pool=mpool_a): fn()
        for _ in range(3): cg.replay()
        torch.cuda.synchronize()
        graphs_a[an] = cg

    # Empty graph control
    cg_empty = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_empty, pool=mpool_a): pass
    for _ in range(4): cg_empty.replay()
    torch.cuda.synchronize()

    # 16 randomized superblocks over all arms
    arm_keys = list(graphs_a.keys())
    lat_a = {an: [] for an in arm_keys}
    for _ in range(N_BLOCKS):
        for ai in rng.permutation(len(arm_keys)):
            an = arm_keys[int(ai)]
            lat_a[an].append(_time_graph_once(graphs_a[an]))

    v11_by_nw = {nw: lat_a[f"V11_nw{nw}"] for nw in elig_map["V11"]}
    v01_by_nw = {nw: lat_a[f"V01_nw{nw}"] for nw in elig_map["V01"]}
    fp_by_nw = {nw: lat_a[f"FP16_nw{nw}"] for nw in elig_map["FP16_SplitK"]}

    # Primary held-out (select -> eval) AND reverse-fold (eval -> select)
    s_v11 = ws35.select_best_nw_heldout(v11_by_nw, sel_iso, ev_iso, elig_map["V11"])
    s_v01 = ws35.select_best_nw_heldout(v01_by_nw, sel_iso, ev_iso, elig_map["V01"])
    s_fp = ws35.select_best_nw_heldout(fp_by_nw, sel_iso, ev_iso, elig_map["FP16_SplitK"])
    r_v11 = ws35.select_best_nw_heldout(v11_by_nw, ev_iso, sel_iso, elig_map["V11"])
    r_fp = ws35.select_best_nw_heldout(fp_by_nw, ev_iso, sel_iso, elig_map["FP16_SplitK"])

    h1_log = math.log(s_v11["eval_median"] / s_fp["eval_median"])
    h1_rev_log = math.log(r_v11["eval_median"] / r_fp["eval_median"])
    h3_log = math.log(float(np.median(lat_a[f"V11_nw{p34_nw}"])) / float(np.median(lat_a[f"FP16_nw{p33_fp16_nw}"])))
    v11_v01_ho_log = math.log(s_v11["eval_median"] / s_v01["eval_median"])

    # 1x vs 10x back-to-back graph replay gap decomposition
    gap_arms = {"V11": f"V11_nw{p34_nw}", "V01": f"V01_nw{p34_nw}", "V00": "V00", "FP16_p33": f"FP16_nw{p33_fp16_nw}", "EMPTY": None}
    rep1 = {k: [] for k in gap_arms}; rep10 = {k: [] for k in gap_arms}
    gkeys = list(gap_arms.keys())
    for _ in range(16):
        for gi in rng.permutation(len(gkeys)):
            gk = gkeys[int(gi)]
            cg_u = cg_empty if gap_arms[gk] is None else graphs_a[gap_arms[gk]]
            if rng.integers(0, 2) == 0:
                rep1[gk].append(_time_graph_once(cg_u)); rep10[gk].append(_time_graph_n(cg_u, 10))
            else:
                rep10[gk].append(_time_graph_n(cg_u, 10)); rep1[gk].append(_time_graph_once(cg_u))
    replay_gap = {}
    for gk in gkeys:
        t1 = float(np.median(rep1[gk])) * 1000.0
        t10 = float(np.median(rep10[gk])) * 1000.0
        replay_gap[gk] = {
            "t1_med_us": round(t1, 2),
            "t10_med_us": round(t10, 2),
            "steady_state_us": round((t10 - t1) / 9.0, 2),
            "intercept_us": round((10.0 * t1 - t10) / 9.0, 2),
        }

    # Separate-pass torch.profiler on K=8192 graph
    prof_a = {}
    for gk, ak in (("V11", f"V11_nw{p34_nw}"), ("V00", "V00"), ("FP16_p33", f"FP16_nw{p33_fp16_nw}"), ("FP16_best", f"FP16_nw{s_fp['best_nw']}"), ("V11_best", f"V11_nw{s_v11['best_nw']}")):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as pr:
            for _ in range(5): graphs_a[ak].replay()
            torch.cuda.synchronize()
        tot_us = sum(float(getattr(ev, "device_time_total", 0.0) or getattr(ev, "cuda_time_total", 0.0) or 0.0) for ev in pr.key_averages())
        prof_a[gk] = {"arm": ak, "mean_device_us": round(tot_us / 5.0, 2)}

    result["block_a_iso_k8192"] = {
        "lens": lens, "k_transpose_bitexact": tx_ok, "bytes_tol0_verified": True,
        "kv_backing_int4_bytes": int(sa_v00["kv_backing_storage_bytes"]),
        "median_ms_all_blocks": {k: round(float(np.median(v)), 5) for k, v in lat_a.items()},
        "kernel_meta": kernel_meta,
        "heldout_v11": {k: v for k, v in s_v11.items() if k != "eval_values"},
        "heldout_v01": {k: v for k, v in s_v01.items() if k != "eval_values"},
        "heldout_fp16": {k: v for k, v in s_fp.items() if k != "eval_values"},
        "revfold_v11_best_nw": r_v11["best_nw"], "revfold_fp16_best_nw": r_fp["best_nw"],
        "H1_log": round(h1_log, 6), "H1_revfold_log": round(h1_rev_log, 6),
        "H3_p34v11_over_p33fp16_log": round(h3_log, 6),
        "V11_over_V01_heldout_log": round(v11_v01_ho_log, 6),
        "replay_gap_1x_vs_10x_us": replay_gap,
        "profiler_separate_pass_us": prof_a,
    }
    result[ws35.WARPSWEEP_HOLM3_KEYS[0]] = round(h1_log, 6)
    result[ws35.WARPSWEEP_HOLM3_KEYS[2]] = round(h3_log, 6)

    # ============================================================
    # BLOCK B: MHA Counterbalanced AB/BA Equivalence Gate (all 8 MHA models!)
    # ============================================================
    if SPEC["attn_group"] == "MHA":
        g_v11 = graphs_a[f"V11_nw{p34_nw}"]
        # Build a separate V01 graph with its own output buffer to emulate #34's distinct allocations
        out_v01_sep = torch.empty((hq, hd), dtype=torch.float16, device="cuda")
        cg_v01_sep = torch.cuda.CUDAGraph()
        ws35.launch_coal_with_cfg(bundle, wrap, 0, q_iso, out_v01_sep, PRIMARY_S, 1, def_tn, p34_nw)
        torch.cuda.synchronize()
        with torch.cuda.graph(cg_v01_sep, pool=mpool_a):
            ws35.launch_coal_with_cfg(bundle, wrap, 0, q_iso, out_v01_sep, PRIMARY_S, 1, def_tn, p34_nw)
        for _ in range(4): cg_v01_sep.replay()
        torch.cuda.synchronize()

        ptx_v11 = kernel_meta[f"V11_nw{p34_nw}"]["ptx_sha256"]
        ptx_v01 = kernel_meta[f"V01_nw{p34_nw}"]["ptx_sha256"]
        d_ab_null, d_ba_null, d_ab_cross, d_ba_cross = [], [], [], []
        nvsmi_blocks = []
        n_throttled = 0
        # 16 randomized superblocks with telemetry!
        for _ in range(16):
            tm0 = _query_nvsmi()
            tasks = ["null_ab", "null_ba", "cross_ab", "cross_ba"]
            for ti in rng.permutation(4):
                tk = tasks[int(ti)]
                if tk == "null_ab":
                    ta = _time_graph_once(g_v11); tb = _time_graph_once(g_v11)
                    d_ab_null.append(math.log(ta / tb))
                elif tk == "null_ba":
                    tb = _time_graph_once(g_v11); ta = _time_graph_once(g_v11)
                    d_ba_null.append(math.log(ta / tb))
                elif tk == "cross_ab":
                    ta = _time_graph_once(g_v11); tb = _time_graph_once(cg_v01_sep)
                    d_ab_cross.append(math.log(ta / tb))
                else:
                    tb = _time_graph_once(cg_v01_sep); ta = _time_graph_once(g_v11)
                    d_ba_cross.append(math.log(ta / tb))
            tm1 = _query_nvsmi()
            thr = bool(tm0.get("throttled") or tm1.get("throttled"))
            if thr: n_throttled += 1
            nvsmi_blocks.append({"pre": tm0, "post": tm1, "throttled": thr})
        result["block_b_mha_abba"] = {
            "ptx_v11_sha256": ptx_v11,
            "ptx_v01_sha256": ptx_v01,
            "ptx_identical_v11_eq_v01": (ptx_v11 == ptx_v01),
            "n_throttled_blocks": n_throttled,
            "nvsmi_first_last": [nvsmi_blocks[0], nvsmi_blocks[-1]],
            "null_V11a_vs_V11b": ws35.compute_abba_pair_stats(d_ab_null, d_ba_null),
            "cross_V11_vs_V01": ws35.compute_abba_pair_stats(d_ab_cross, d_ba_cross),
        }
        del cg_v01_sep, out_v01_sep

    # ============================================================
    # BLOCK D (for 5 diagnostic models): TILE_N x nw x Q_TILE x S factorial
    # ============================================================
    if fid in DIAG_FAMS:
        diag_rows = []
        tn_list = [16, 32] if bd <= 128 else [16]
        qt_list = [1] if g_ratio == 1 else [1, 2]
        for tn in tn_list:
            for nw in (2, 4, 8):
                for s_val in (16, 32):
                    # FP16_SplitK
                    try:
                        c_fp_t = SplitKRaggedKVCache([(ks, vs)], slack_per_head=32, num_splits=s_val, max_h_q=hq, poison_slack_nan=False)
                        ck_fp = ws35.launch_fp16_splitk_with_nw(bundle, q_iso, out_iso, kf, vf, cu_t, len_t, c_fp_t.ws_m, c_fp_t.ws_l, c_fp_t.ws_acc, g_ratio, hd, s_val, nw, tile_n=tn)
                        mt_fp = ws35.extract_compiled_kernel_ptx_sha(ck_fp)
                        if int(mt_fp["n_spills"] or 0) == 0:
                            cg_d = torch.cuda.CUDAGraph()
                            torch.cuda.synchronize()
                            with torch.cuda.graph(cg_d, pool=mpool_a):
                                ws35.launch_fp16_splitk_with_nw(bundle, q_iso, out_iso, kf, vf, cu_t, len_t, c_fp_t.ws_m, c_fp_t.ws_l, c_fp_t.ws_acc, g_ratio, hd, s_val, nw, tile_n=tn)
                            for _ in range(3): cg_d.replay()
                            med_ms = float(np.median([_time_graph_once(cg_d) for _ in range(8)]))
                            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as pr:
                                for _ in range(4): cg_d.replay()
                                torch.cuda.synchronize()
                            dev_us = sum(float(getattr(ev, "device_time_total", 0.0) or getattr(ev, "cuda_time_total", 0.0) or 0.0) for ev in pr.key_averages()) / 4.0
                            del cg_d
                        else:
                            med_ms = None; dev_us = None
                        diag_rows.append({"arm": "FP16_SplitK", "q_tile": 1, "tile_n": tn, "nw": nw, "S": s_val, "grid_ctas": hq * s_val, "waves_40sm": round((hq * s_val) / 40.0, 2), "med_ms": round(med_ms, 5) if med_ms is not None else None, "dev_us": round(dev_us, 2) if dev_us is not None else None, **mt_fp})
                        del c_fp_t
                    except Exception as e:
                        diag_rows.append({"arm": "FP16_SplitK", "q_tile": 1, "tile_n": tn, "nw": nw, "S": s_val, "err": str(e)[:100]})

                    # Coalesced V01/V11
                    for qt in qt_list:
                        albl = "V01" if qt == 1 else "V11"
                        try:
                            c_i_t = build_fast_ragged_int4_cache([(ks, vs)], axis_k="per_channel", slack_per_head=32, num_splits=s_val, max_h_q=hq, poison_slack_nan=False)
                            w_i_t = gqa34.CoalescedRaggedInt4KVCache(c_i_t, coal_k=True, drop_orig_k=False)
                            ck_i = ws35.launch_coal_with_cfg(bundle, w_i_t, 0, q_iso, out_iso, s_val, qt, tn, nw)
                            mt_i = ws35.extract_compiled_kernel_ptx_sha(ck_i)
                            q_ch = (g_ratio + qt - 1) // qt
                            ctas = hkv * q_ch * s_val
                            if int(mt_i["n_spills"] or 0) == 0:
                                cg_d = torch.cuda.CUDAGraph()
                                torch.cuda.synchronize()
                                with torch.cuda.graph(cg_d, pool=mpool_a):
                                    ws35.launch_coal_with_cfg(bundle, w_i_t, 0, q_iso, out_iso, s_val, qt, tn, nw)
                                for _ in range(3): cg_d.replay()
                                med_ms = float(np.median([_time_graph_once(cg_d) for _ in range(8)]))
                                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as pr:
                                    for _ in range(4): cg_d.replay()
                                    torch.cuda.synchronize()
                                dev_us = sum(float(getattr(ev, "device_time_total", 0.0) or getattr(ev, "cuda_time_total", 0.0) or 0.0) for ev in pr.key_averages()) / 4.0
                                del cg_d
                            else:
                                med_ms = None; dev_us = None
                            diag_rows.append({"arm": albl, "q_tile": qt, "tile_n": tn, "nw": nw, "S": s_val, "grid_ctas": ctas, "waves_40sm": round(ctas / 40.0, 2), "med_ms": round(med_ms, 5) if med_ms is not None else None, "dev_us": round(dev_us, 2) if dev_us is not None else None, **mt_i})
                            del w_i_t, c_i_t
                        except Exception as e:
                            diag_rows.append({"arm": albl, "q_tile": qt, "tile_n": tn, "nw": nw, "S": s_val, "err": str(e)[:100]})
        result["block_d_hd_diagnostic"] = diag_rows

    del graphs_a, cg_empty, mpool_a, c_base, wrap, ks, vs, kf, vf, cu_t, len_t, ref_fp32, q_iso, out_iso
    gc.collect(); torch.cuda.empty_cache()

    print(f"[BLOCK A OK] {fid} H1={h1_log:+.4f} (V11_nw{s_v11['best_nw']}/FP16_nw{s_fp['best_nw']}) H3={h3_log:+.4f} (p34nw={p34_nw}/p33nw={p33_fp16_nw})", flush=True)

    # ============================================================
    # BLOCK C: Full-Model E2E-16 K=2048 Held-Out Symmetric Warp Sweep (H2!)
    # ============================================================
    _register_p35()
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, torch_dtype=torch.float16, attn_implementation="sdpa", low_cpu_mem_usage=True, trust_remote_code=False).cuda().eval()
    assert all(p.device.type == "cuda" for p in model.parameters()), "CPU_OFFLOAD_DETECTED"

    # Build deterministic 2048-token prompt from corpus_v3 (exact match to #34 context length)
    corpus_v3 = pb32.load_p32_corpus_2026_v3("/tmp/omri_paper32_corpus_2026_v3.json", CORPUS_V3_SHA_EXP)
    enc = None
    for tn, loader in (
        ("AutoTokenizer(fast)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False)),
        ("tokenizers.Tokenizer", lambda: __import__("tokenizers").Tokenizer.from_file(hf_hub_download(repo_id=mid, filename="tokenizer.json", revision=rev))),
        ("AutoTokenizer(slow)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False, use_fast=False)),
    ):
        try:
            tk = loader()
            enc = (lambda s, _t=tk: list(_t.encode(str(s), add_special_tokens=False).ids)) if tn == "tokenizers.Tokenizer" else (lambda s, _t=tk: list(_t.encode(str(s), add_special_tokens=False)))
            break
        except Exception:
            continue
    if enc is None:
        import sentencepiece as _spm
        sp = _spm.SentencePieceProcessor(model_file=hf_hub_download(repo_id=mid, filename="tokenizer.model", revision=rev))
        enc = lambda s, _s=sp: [int(x) for x in _s.EncodeAsIds(str(s))]
    raw_txt = " ".join(corpus_v3["PROSE"][:25])
    p_ids = enc(raw_txt)
    while len(p_ids) < 2064:
        p_ids = p_ids + p_ids
    pref_ids = p_ids[:2048]
    cont_ids = p_ids[2048:2064]

    lc = _prefill_sdpa_chunked(model, torch.tensor([pref_ids], dtype=torch.long, device="cuda"))
    li_map = {int(li): si for si, (li, _, _) in enumerate(lc)}
    kv_e2e = [([k[0, m].contiguous() for m in range(hkv)], [v[0, m].contiguous() for m in range(hkv)]) for (_, k, v) in lc]
    del lc; gc.collect(); torch.cuda.empty_cache()

    c_v11_b = build_fast_ragged_int4_cache(kv_e2e, axis_k="per_channel", slack_per_head=18, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
    w_v11 = gqa34.CoalescedRaggedInt4KVCache(c_v11_b, coal_k=True, drop_orig_k=True)
    c_fp16_e = SplitKRaggedKVCache(kv_e2e, slack_per_head=18, num_splits=PRIMARY_S, max_h_q=hq, poison_slack_nan=False)
    del kv_e2e; gc.collect(); torch.cuda.empty_cache()

    sn_v11 = [{k: l[k].clone() for k in ("cur_q_blocks", "res_head", "res_len", "res_k", "res_v", "res_pos")} for l in c_v11_b.layers]
    sn_fp16 = [(l["cur_lens"].clone(), list(l["cur_lens_py"]), int(l["steps_appended"])) for l in c_fp16_e.layers]
    inps_st = [torch.tensor([[int(t)]], dtype=torch.long, device="cuda") for t in cont_ids]
    poss_st = [torch.tensor([[2048 + i]], dtype=torch.long, device="cuda") for i in range(16)]
    out_bufs_e = [torch.empty((hq, hd), dtype=torch.float16, device="cuda") for _ in range(nl)]

    def _reset_e(arm_t):
        if arm_t == "V11":
            for l, s in zip(c_v11_b.layers, sn_v11):
                for k, v in s.items(): l[k].copy_(v)
        else:
            for l, (tl, lp, sa) in zip(c_fp16_e.layers, sn_fp16):
                l["cur_lens"].copy_(tl); l["cur_lens_py"] = list(lp); l["steps_appended"] = sa

    def _run16(arm_t, nw_t):
        _P35["mode"] = "custom_decode"; _P35["arm"] = arm_t; _P35["bundle"] = bundle
        _P35["out_bufs"] = out_bufs_e; _P35["use_splits"] = PRIMARY_S; _P35["use_nw"] = int(nw_t)
        _P35["use_qt"] = p34_qt; _P35["use_tn"] = def_tn; _P35["li_map"] = li_map
        _P35["wrap_obj"] = w_v11 if arm_t == "V11" else None
        _P35["base_obj"] = c_v11_b if arm_t == "V11" else c_fp16_e
        _set_attn_impl(model, "omri_p35")
        # Remember to also clear Block C per-step logits immediately via logits_to_keep=1 if supported
        with torch.no_grad():
            for st in range(16):
                _P35["seq_cursor"] = 0; _P35["abs_pos"] = 2048 + st
                try:
                    model(input_ids=inps_st[st], position_ids=poss_st[st], use_cache=False, logits_to_keep=1)
                except TypeError:
                    model(input_ids=inps_st[st], position_ids=poss_st[st], use_cache=False)

    e2e_specs = [(f"V11_nw{nw}", "V11", nw) for nw in elig_map["V11"]] + [(f"FP16_nw{nw}", "FP16", nw) for nw in elig_map["FP16_SplitK"]]
    # Warmup & capture CUDA Graphs for all eligible (arm, nw) pairs!
    mpool_c = torch.cuda.graph_pool_handle()
    graphs_c = {}
    graph_ok = True; graph_err = ""
    try:
        for nm, at, nw in e2e_specs:
            _reset_e(at); _run16(at, nw); torch.cuda.synchronize()
            _reset_e(at); torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, pool=mpool_c):
                _run16(at, nw)
            torch.cuda.synchronize()
            graphs_c[nm] = (cg, at)
    except Exception as ge:
        graph_ok = False; graph_err = f"{type(ge).__name__}: {str(ge)[:200]}"
        graphs_c = {}

    lat_c = {nm: [] for nm, _, _ in e2e_specs}
    for _ in range(N_BLOCKS):
        for ai in rng.permutation(len(e2e_specs)):
            nm, at, nw = e2e_specs[int(ai)]
            _reset_e(at); torch.cuda.synchronize()
            if graph_ok:
                lat_c[nm].append(_time_graph_once(graphs_c[nm][0]))
            else:
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); _run16(at, nw); e1.record(); torch.cuda.synchronize()
                lat_c[nm].append(float(e0.elapsed_time(e1)))

    _P35["mode"] = "native"; _set_attn_impl(model, "sdpa")
    e_v11_by_nw = {nw: lat_c[f"V11_nw{nw}"] for nw in elig_map["V11"]}
    e_fp_by_nw = {nw: lat_c[f"FP16_nw{nw}"] for nw in elig_map["FP16_SplitK"]}
    es_v11 = ws35.select_best_nw_heldout(e_v11_by_nw, sel_e2e, ev_e2e, elig_map["V11"])
    es_fp = ws35.select_best_nw_heldout(e_fp_by_nw, sel_e2e, ev_e2e, elig_map["FP16_SplitK"])
    er_v11 = ws35.select_best_nw_heldout(e_v11_by_nw, ev_e2e, sel_e2e, elig_map["V11"])
    er_fp = ws35.select_best_nw_heldout(e_fp_by_nw, ev_e2e, sel_e2e, elig_map["FP16_SplitK"])
    h2_log = math.log(es_v11["eval_median"] / es_fp["eval_median"])
    h2_rev_log = math.log(er_v11["eval_median"] / er_fp["eval_median"])

    result["block_c_e2e16_k2048"] = {
        "graph_capture_ok": graph_ok, "graph_error": graph_err,
        "median_ms_all_blocks": {k: round(float(np.median(v)), 4) for k, v in lat_c.items()},
        "heldout_v11": {k: v for k, v in es_v11.items() if k != "eval_values"},
        "heldout_fp16": {k: v for k, v in es_fp.items() if k != "eval_values"},
        "revfold_v11_best_nw": er_v11["best_nw"], "revfold_fp16_best_nw": er_fp["best_nw"],
        "H2_log": round(h2_log, 6), "H2_revfold_log": round(h2_rev_log, 6),
        "p34_v11_vs_fp16_by_nw_log": {str(nw): round(math.log(float(np.median(lat_c[f"V11_nw{p34_nw}"])) / float(np.median(lat_c[f"FP16_nw{nw}"]))), 6) for nw in elig_map["FP16_SplitK"]},
    }
    result[ws35.WARPSWEEP_HOLM3_KEYS[1]] = round(h2_log, 6)
    result["peak_vram_gib"] = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 3)
    result["elapsed_sec"] = round(time.time() - t_start, 2)
    result["status"] = "OK"

    out_p = OUT_DIR / f"{re.sub(r'[^A-Za-z0-9._-]+', '__', mid)}.json"
    out_p.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"SHARD DONE {mid} status=OK g={graph_ok} H1={h1_log:+.4f} H2={h2_log:+.4f} H3={h3_log:+.4f} vram={result['peak_vram_gib']:.2f}GiB {result['elapsed_sec']:.1f}s", flush=True)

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
                sess = str(cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip35-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)["name"])
            time.sleep(3.0 * (att + 1))
    raise RuntimeError(f"_exec failed: {last[:300]}")


def _upload_b64(tp: pathlib.Path, rt_name: str, sess: str, remote_path: str, raw: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    tmp_z = "/tmp/_up35.zlib.b64"
    _, sess = _exec(tp, rt_name, sess, f"import pathlib; pathlib.Path({tmp_z!r}).write_text('')", timeout=60)
    for i in range(0, len(b64), 240_000):
        _, sess = _exec(tp, rt_name, sess, f"open({tmp_z!r}, 'a').write({b64[i:i+240_000]!r})", timeout=90)
    _, sess = _exec(tp, rt_name, sess, f"import base64, pathlib, zlib; pathlib.Path({remote_path!r}).write_bytes(zlib.decompress(base64.b64decode(pathlib.Path({tmp_z!r}).read_text())))", timeout=90)
    return sess


def _download_b64(tp: pathlib.Path, rt_name: str, sess: str, remote_path: str) -> Tuple[bytes, str]:
    ln_txt, sess = _exec(tp, rt_name, sess, f"import base64, pathlib; d=base64.b64encode(pathlib.Path({remote_path!r}).read_bytes()).decode('ascii'); print('LEN='+str(len(d))); open('/tmp/_dl35.b64','w').write(d)", timeout=90)
    m = re.search(r"LEN=(\d+)", ln_txt); assert m
    tot = int(m.group(1)); chunks: List[str] = []
    for i in range(0, tot, 180_000):
        ct, sess = _exec(tp, rt_name, sess, f"s=open('/tmp/_dl35.b64').read()[{i}:{i+180_000}]; print('__B__'+s+'__E__')", timeout=90)
        mc = re.search(r"__B__([A-Za-z0-9+/=]+)__E__", ct); assert mc
        chunks.append(mc.group(1))
    return base64.b64decode("".join(chunks)), sess


def _discover_idle_gpu_tokens() -> List[pathlib.Path]:
    preferred = [
        "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
        "colab_cred_sirgey_net.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json",
    ]
    out: List[pathlib.Path] = []
    for tp in sorted(cm.CONFIG_DIR.glob("colab_cred*.json"), key=lambda p: (preferred.index(p.name) if p.name in preferred else 999, p.name)):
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
        deadline_t = time.time() + 1800.0
        seen_cool = 0
        while time.time() < deadline_t:
            try:
                cand_tp = tok_q.get(timeout=45)
            except queue.Empty:
                continue
            now_t = time.time()
            with _CREATE_LOCK:
                dead_until = _DEAD_TOKENS.get(cand_tp.name, 0.0)
            if dead_until > now_t:
                tok_q.put(cand_tp)
                seen_cool += 1
                if seen_cool >= max(1, tok_q.qsize()):
                    time.sleep(min(20.0, max(2.0, dead_until - now_t)))
                    seen_cool = 0
                continue
            try:
                specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=cand_tp).get("runtimeSpecs") or []
                elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
                if not elig:
                    with _CREATE_LOCK:
                        _DEAD_TOKENS[cand_tp.name] = time.time() + 90.0
                    tok_q.put(cand_tp); continue
                chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
                with _CREATE_LOCK:
                    wait = 15.0 - (time.time() - _LAST_CREATE_TS[0])
                    if wait > 0: time.sleep(wait)
                    _LAST_CREATE_TS[0] = time.time()
                cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=cand_tp)
                with _CREATE_LOCK:
                    _DEAD_TOKENS.pop(cand_tp.name, None)
                tp = cand_tp; seen_cool = 0; break
            except Exception as ce:
                emsg = str(ce)
                cd = 180.0 if ("quota" in emsg.lower() or "precondition" in emsg.lower()) else 60.0
                print(f"  [SLOT SKIP cd={int(cd)}s] {cand_tp.name} for {fid}: {emsg[:90]}", flush=True)
                with _CREATE_LOCK:
                    _DEAD_TOKENS[cand_tp.name] = time.time() + cd
                tok_q.put(cand_tp)
                time.sleep(2.0)
        assert tp is not None and cr is not None, f"NO_HEALTHY_T4_SLOT for {fid}"
        rt_name = str(cr["name"])
        sess = ""
        for _sa in range(8):
            try:
                if _sa > 0: time.sleep(min(20.0, 4.0 * _sa))
                sess = str(cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip35-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)["name"])
                break
            except Exception:
                pass
        assert sess
        fr_txt, sess = _exec(tp, rt_name, sess, "import torch; f,t=torch.cuda.mem_get_info(); print(f'FREE_GIB={f/1024**3:.2f}')", timeout=60)
        m_fr = re.search(r"FREE_GIB=([\d.]+)", fr_txt)
        free_gib = float(m_fr.group(1)) if m_fr else 0.0
        if free_gib < 13.5:
            raise RuntimeError(f"DIRTY_T4 free={free_gib:.2f}GiB")
        with _CREATE_LOCK:
            if rt_name in _ACTIVE_RT_NAMES:
                raise RuntimeError(f"RT_COLLISION {rt_name}")
            _ACTIVE_RT_NAMES.add(rt_name)
        print(f"[LAUNCH] {fid} ({mid}) -> {tp.name} (free={free_gib:.2f}GiB)", flush=True)

        setup_code = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            f"pkg_b64 = {bundle_b64!r}",
            "pkg = pathlib.Path('/tmp/omri_p35_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
            "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('P35_SETUP_OK', flush=True)",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
        assert "P35_SETUP_OK" in out_s, out_s[-300:]

        for rpath, raw in files_map.items():
            sess = _upload_b64(tp, rt_name, sess, rpath, raw)
        sess = _upload_b64(tp, rt_name, sess, "/tmp/omri_p35_spec.json", json.dumps(spec).encode("utf-8"))
        sess = _upload_b64(tp, rt_name, sess, "/tmp/run_p35_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))

        _, sess = _exec(tp, rt_name, sess, "import subprocess, sys, pathlib\nlog=open('/tmp/p35.log','w')\np=subprocess.Popen([sys.executable,'-B','-u','/tmp/run_p35_colab.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\npathlib.Path('/tmp/p35.pid').write_text(str(p.pid))\n", timeout=60)
        done = False; t0 = time.time()
        for pi in range(180):
            time.sleep(15.0)
            st_out, sess = _exec(tp, rt_name, sess, "import os, pathlib\npid=int(pathlib.Path('/tmp/p35.pid').read_text().strip())\nalive=False\ntry:\n os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\nexcept Exception: alive=False\nprint('ALIVE='+str(alive))\nprint('__T__')\nprint(pathlib.Path('/tmp/p35.log').read_text('utf-8',errors='replace')[-700:] if pathlib.Path('/tmp/p35.log').is_file() else '')\n", timeout=60)
            if "ALIVE=True" not in st_out or "SHARD DONE" in st_out:
                tail_s = st_out.split("__T__")[-1].strip()
                if "SHARD DONE" not in st_out:
                    print(f"  [REMOTE CRASH] {fid}: {tail_s[-500:]}", flush=True)
                done = True; break
            if pi % 4 == 0:
                lns = [x for x in st_out.split("__T__")[-1].splitlines() if x.strip()]
                print(f"  [POLL {pi+1}] {fid} ({time.time()-t0:.0f}s): {lns[-1][:105] if lns else '...'}", flush=True)
        assert done, f"Timeout waiting for {fid}"

        try:
            raw_b, sess = _download_b64(tp, rt_name, sess, f"/tmp/paper35_shards/{_safe_name(mid)}.json")
        except Exception:
            log_txt, sess = _exec(tp, rt_name, sess, "import pathlib; print(pathlib.Path('/tmp/p35.log').read_text('utf-8',errors='replace')[-1500:] if pathlib.Path('/tmp/p35.log').is_file() else 'NO_LOG')", timeout=60)
            raise RuntimeError(f"NO_SHARD_JSON {fid}: {log_txt[-800:]}")
        obj = json.loads(raw_b.decode("utf-8"))
        with LOCK:
            atomic_write_json(out_file, obj)
        if obj.get("status") == "OK":
            ba = obj["block_a_iso_k8192"]; bc = obj["block_c_e2e16_k2048"]
            print(
                f"[DONE OK] {fid}: g={bc['graph_capture_ok']} "
                f"H1={ba['H1_log']:+.4f} (V11nw{ba['heldout_v11']['best_nw']}/FPnw{ba['heldout_fp16']['best_nw']}) "
                f"H2={bc['H2_log']:+.4f} H3={ba['H3_p34v11_over_p33fp16_log']:+.4f} {obj['elapsed_sec']}s",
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
        if rt_name:
            with _CREATE_LOCK:
                _ACTIVE_RT_NAMES.discard(rt_name)
        if rt_name and tp is not None:
            try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
            except Exception: pass
            time.sleep(15.0)
        if tp is not None: tok_q.put(tp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="Comma-separated family_ids subset (empty = all 24)")
    ap.add_argument("--tokens", default="", help="Optional comma-separated colab_cred*.json filenames")
    ap.add_argument("--max-workers", type=int, default=10)
    args = ap.parse_args()

    ast.parse(REMOTE_RUNNER_PY)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    rc = json.loads(PREREG_RC_PATH.read_text("utf-8"))
    assert str(rc.get("doi") or "").startswith("10.5281/zenodo.") and rc.get("public_http") == 200
    p33_sha = hashlib.sha256(P33_MOD.read_bytes()).hexdigest()
    p34_sha = hashlib.sha256(P34_MOD.read_bytes()).hexdigest()
    p35_sha = hashlib.sha256(P35_MOD.read_bytes()).hexdigest()
    assert p33_sha == rc["frozen_p33_sha256"] and p34_sha == rc["frozen_p34_sha256"] and p35_sha == rc["module_sha256"]

    cohort = list(prespec["cohort"])
    if args.models.strip():
        want = {x.strip() for x in args.models.split(",") if x.strip()}
        cohort = [c for c in cohort if c["family_id"] in want]
    assert cohort

    specs = [{
        **c,
        "corpus_v3_sha256": prespec["corpus_v3_sha256"],
        "eligible_0spill_nw_by_hd_G": prespec["eligible_0spill_nw_by_hd_G"],
        "prereg_published_utc": str(rc["published_utc"]),
        "prereg_doi": str(rc["doi"]),
        "expected_p33_sha256": p33_sha,
        "expected_p34_sha256": p34_sha,
        "expected_p35_sha256": p35_sha,
    } for c in cohort]

    if args.tokens.strip():
        want_t = {x.strip() for x in args.tokens.split(",") if x.strip()}
        idle_tps = [cm.CONFIG_DIR / n for n in sorted(want_t) if (cm.CONFIG_DIR / n).is_file()]
    else:
        idle_tps = _discover_idle_gpu_tokens()
    print(f"[P35 FLEET START] models={len(specs)} idle_gpu_tokens={len(idle_tps)} prereg={rc['doi']} ({rc['published_utc']})", flush=True)
    assert idle_tps

    tok_q: "queue.Queue[pathlib.Path]" = queue.Queue()
    for tp in idle_tps: tok_q.put(tp)

    bundle_b64 = _build_omri_bundle_b64()
    files_map = {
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
    print(f"[P35 FLEET FINISHED] ok={ok}/{len(results)}", flush=True)


if __name__ == "__main__":
    main()

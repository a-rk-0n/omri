#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p37_03_run_colab_t4_fleet.py`

24-model homogeneous free-tier Google Colab **`Tesla T4 (sm_75, 14.56 GiB, 0 B CPU offload)`**
**hardware-locked `nvidia-smi -pm 1 -lgc <f>,<f>`** fleet runner for **OMRI Preprint #37
(`OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER`, target `OMRI v1.3.8`)**.

Strictly enforces:
  - External CERN Zenodo Pre-Reg DOI (`public_http == 200`, `launch_utc > prereg_published_utc`)
  - All 5 prior locked SHA-256s (`#33–#36` + `verify_paper36_numbers.py`) + pre-reg `#37` module SHA
  - `--max-workers 1` sequential execution (zero token-alias collision)
  - Counterbalanced `12 asc (585→900→1200)` / `12 desc (1200→900→585)` clock schedule
  - Pre + post + 10 Hz background poller checking `|sm - target| <= 15 MHz`, `4990 <= mem <= 5010`,
    `throttle_hex == 0x0`, `valid_blocks >= 6/8` (retries failed block up to 2x after 2s settle)
  - Guaranteed `nvidia-smi -rgc` in `finally:` + `atexit` handler (logs `rgc_rc`) + restores persistence
  - Never touches busy/excluded Colab tokens (`6, 12, 13, 19, shortshownet`); deletes every spawned VM
"""

from __future__ import annotations

import argparse
import ast
import base64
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
PRESPEC_PATH = S3 / "omri_paper37_prespec.json"
PREREG_RC_PATH = S3 / "omri_paper37_prereg_zenodo_receipt.json"
SHARD_DIR = S3 / "_paper37_shards"
CORPUS_PATH = S3 / "omri_paper32_corpus_2026_v3.json"
P33_MOD = REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
P34_MOD = REPO_ROOT / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"
P35_MOD = REPO_ROOT / "omri" / "instruments" / "int4_gqa_warpsweep_orderctrl_mri.py"
P36_MOD = REPO_ROOT / "omri" / "instruments" / "int4_tilen_splitk_g2rev_mri.py"
P36_VER = REPO_ROOT / "scripts" / "verify_paper36_numbers.py"
P37_MOD = REPO_ROOT / "omri" / "instruments" / "int4_lgc_clocklock_causal_mri.py"
PB28_PY = REPO_ROOT / "scripts" / "omri_p28_prompt_bank.py"
PB29_PY = REPO_ROOT / "scripts" / "omri_p29_prompt_bank.py"
PB30_PY = REPO_ROOT / "scripts" / "omri_p30_prompt_bank.py"
PB31_PY = REPO_ROOT / "scripts" / "omri_p31_prompt_bank.py"
PB32_PY = REPO_ROOT / "scripts" / "omri_p32_prompt_bank.py"

PIN_TRANSFORMERS = "5.20.2"
SKIP_TOKENS = {
    "reserved_colab_cred.json",
    "reserved_colab_cred.json",
    "reserved_colab_cred.json",
    "reserved_colab_cred.json",
    "reserved_colab_cred.json",
}
LOCK = threading.Lock()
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
        '[project]\nname = "omri"\nversion = "1.3.7"\ndependencies = ["numpy>=1.24"]\n'
        '[tool.setuptools.packages.find]\ninclude = ["omri*"]\n'
    )
    return base64.b64encode(zlib.compress(json.dumps(files).encode("utf-8"), level=9)).decode("ascii")


REMOTE_RUNNER_PY = r'''
import atexit, gc, hashlib, inspect, json, math, os, pathlib, re, subprocess, sys, threading, time, traceback
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

sys.path.insert(0, "/tmp")
import omri_p32_prompt_bank as pb32
from omri.core.cache_call import call_model_with_cache
from omri.instruments import ragged_int4_splitk_mri as rint4
from omri.instruments import int4_gqa_fused_decode_mri as gqa34
from omri.instruments import int4_gqa_warpsweep_orderctrl_mri as ws35
from omri.instruments import int4_tilen_splitk_g2rev_mri as t36
from omri.instruments import int4_lgc_clocklock_causal_mri as lc37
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

SPEC = json.loads(pathlib.Path("/tmp/omri_p37_spec.json").read_text("utf-8"))
OUT_DIR = pathlib.Path("/tmp/paper37_shards"); OUT_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_V3_SHA_EXP = str(SPEC["corpus_v3_sha256"])
N_BLOCKS = 8
N_REP_ISO = 20
WATCHDOG_SEC = 600.0

_CLEANED_UP = [False]
_ORIG_PM = ["Disabled"]

def _safe_rgc():
    try:
        r = subprocess.run(["nvidia-smi", "-rgc"], capture_output=True, text=True, timeout=15)
        return int(r.returncode)
    except Exception:
        return -1

def _atexit_cleanup():
    if not _CLEANED_UP[0]:
        _safe_rgc()
        if _ORIG_PM[0].lower().startswith("dis"):
            try: subprocess.run(["nvidia-smi", "-pm", "0"], capture_output=True, timeout=10)
            except Exception: pass
        _CLEANED_UP[0] = True

atexit.register(_atexit_cleanup)

def _query_nvsmi():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active", "--format=csv,noheader,nounits"],
            timeout=10,
        ).decode("utf-8", errors="replace").strip().splitlines()[0]
        ps = [x.strip() for x in out.split(",")]
        return {
            "clock_sm_mhz": float(ps[0]) if ps[0] not in ("N/A", "[N/A]", "") else None,
            "clock_mem_mhz": float(ps[1]) if ps[1] not in ("N/A", "[N/A]", "") else None,
            "temp_c": float(ps[2]) if ps[2] not in ("N/A", "[N/A]", "") else None,
            "power_w": float(ps[3]) if ps[3] not in ("N/A", "[N/A]", "") else None,
            "pstate": ps[4] if len(ps) > 4 else None,
            "throttle_hex": ps[5] if len(ps) > 5 else "0x0",
            "throttled": not lc37.is_zero_throttle_hex(ps[5] if len(ps) > 5 else "0x0"),
        }
    except Exception as e:
        return {"clock_sm_mhz": None, "clock_mem_mhz": None, "throttle_hex": "ERR", "err": str(e)[:80], "throttled": True}

def _lock_sm_clock(freq_mhz, spin_sec=2.0, warmup_fn=None):
    r = subprocess.run(["nvidia-smi", "-lgc", f"{int(freq_mhz)},{int(freq_mhz)}"], capture_output=True, text=True, timeout=15)
    assert r.returncode == 0, f"-lgc {freq_mhz} rc={r.returncode} stderr={r.stderr[:200]}"
    if warmup_fn is not None:
        warmup_fn()
        torch.cuda.synchronize()
        time.sleep(0.5)
    else:
        _warm_spin(spin_sec)
        time.sleep(0.5)
    return _query_nvsmi()

def _warm_spin(sec=2.0):
    a = torch.randn((2048, 2048), dtype=torch.float16, device="cuda")
    b = torch.randn((2048, 2048), dtype=torch.float16, device="cuda")
    t_end = time.time() + float(sec)
    while time.time() < t_end:
        _ = torch.matmul(a, b)
    torch.cuda.synchronize()
    del a, b

class _ClockPoller:
    def __init__(self, target_sm_mhz):
        self.target = int(target_sm_mhz)
        self.stop_ev = threading.Event()
        self.n_samples = 0
        self.n_bad = 0
        self.bad_examples = []
        self.th = threading.Thread(target=self._loop, daemon=True)
    def _loop(self):
        while not self.stop_ev.is_set():
            sn = _query_nvsmi()
            chk = lc37.validate_clock_lock_snapshot(sn, self.target)
            self.n_samples += 1
            if not chk["valid"]:
                self.n_bad += 1
                if len(self.bad_examples) < 5:
                    self.bad_examples.append({"sm": sn.get("clock_sm_mhz"), "mem": sn.get("clock_mem_mhz"), "th": sn.get("throttle_hex"), "r": chk["reasons"]})
            self.stop_ev.wait(0.10)
    def start(self):
        self.th.start()
    def stop(self):
        self.stop_ev.set()
        self.th.join(timeout=3.0)
        return {"n_samples": self.n_samples, "n_bad": self.n_bad, "bad_examples": self.bad_examples}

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

_P37 = {
    "mode": "native", "wrap_obj": None, "base_obj": None, "arm": "V11",
    "bundle": None, "out_bufs": [], "use_splits": 32, "use_nw": 2,
    "use_qt": 2, "use_tn": 32, "li_map": {}, "seq_cursor": 0, "abs_pos": 0,
}

def _p37_custom_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    if _P37["mode"] == "custom_decode":
        li_m = int(getattr(module, "layer_idx", -1))
        si = _P37["li_map"].get(li_m)
        if si is None:
            si = int(_P37["seq_cursor"]); _P37["seq_cursor"] = si + 1
        b = _P37["bundle"]; ns = int(_P37["use_splits"]); nw = int(_P37["use_nw"])
        q2d = query[0, :, 0, :].contiguous()
        out2d = _P37["out_bufs"][si]
        if _P37["arm"] == "V11":
            w = _P37["wrap_obj"]
            w.launch_append_one_step_graph_safe(si, key[0, :, 0, :].contiguous(), value[0, :, 0, :].contiguous(), int(_P37["abs_pos"]), b)
            ws35.launch_coal_with_cfg(b, w, si, q2d, out2d, ns, int(_P37["use_qt"]), int(_P37["use_tn"]), nw, sm_scale=sc)
            return out2d.reshape(1, int(q2d.shape[0]), 1, int(q2d.shape[1])), None
        else:
            pc = _P37["base_obj"]; lyr = pc.layers[si]
            pc.append_one_step(si, key[0, :, 0, :].contiguous(), value[0, :, 0, :].contiguous(), abs_pos=int(_P37["abs_pos"]), use_triton_append=True)
            hd_l = int(lyr["head_dim"]); hkv_l = int(lyr["h_kv"]); g_l = int(q2d.shape[0]) // hkv_l
            ws35.launch_fp16_splitk_with_nw(b, q2d, out2d, lyr["k_flat"], lyr["v_flat"], lyr["cu_seqlens_k"], lyr["cur_lens"], pc.ws_m, pc.ws_l, pc.ws_acc, g_l, hd_l, ns, nw, tile_n=int(_P37["use_tn"]), sm_scale=sc)
            return out2d.reshape(1, int(q2d.shape[0]), 1, hd_l), None
    h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
    ke_t = key.repeat_interleave(nr, dim=1) if nr > 1 else key
    ve_t = value.repeat_interleave(nr, dim=1) if nr > 1 else value
    attn_out = torch.nn.functional.scaled_dot_product_attention(query, ke_t, ve_t, attn_mask=attention_mask, is_causal=(attention_mask is None and int(query.shape[-2]) > 1), scale=sc)
    return attn_out.transpose(1, 2).contiguous(), None

def _register_p37():
    try: ALL_ATTENTION_FUNCTIONS.register("omri_p37", _p37_custom_attn)
    except Exception: ALL_ATTENTION_FUNCTIONS["omri_p37"] = _p37_custom_attn

def _set_attn_impl(model, impl_name):
    if hasattr(model, "set_attn_implementation"):
        try: model.set_attn_implementation(impl_name); return
        except Exception: pass
    if hasattr(model, "config"): model.config._attn_implementation = impl_name
    for _, m in _find_attn_modules(model):
        if hasattr(m, "config"): m.config._attn_implementation = impl_name

def _prefill_sdpa_chunked(model, input_ids, chunk_size=256):
    T = int(input_ids.shape[1]); dc = DynamicCache()
    _P37["mode"] = "native"; _set_attn_impl(model, "sdpa")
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

def _time_graph_n(cg, n_rep=1):
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n_rep):
        cg.replay()
    e1.record(); torch.cuda.synchronize()
    return float(e0.elapsed_time(e1))

def _profile_leaf_once(cg, n_rep):
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as pr:
        torch.cuda.synchronize()
        e0.record()
        for _ in range(n_rep):
            cg.replay()
        e1.record(); torch.cuda.synchronize()
    ev_on_us = (e0.elapsed_time(e1) * 1000.0) / float(n_rep)
    tr_p = "/tmp/p37_prof.json"
    pr.export_chrome_trace(tr_p)
    cj = json.loads(pathlib.Path(tr_p).read_text("utf-8"))
    leaf = []
    for x in cj.get("traceEvents") or []:
        cat = str(x.get("cat") or "").lower()
        if x.get("ph") == "X" and cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            st = float(x["ts"]); dr = float(x["dur"])
            leaf.append({"name": str(x["name"]), "cat": cat, "start_us": st, "end_us": st + dr, "dur_us": dr})
    return round(ev_on_us, 3), t36.summarize_leaf_cuda_profiler_events(leaf, n_replays=n_rep)

def _run_shard():
    t_start = time.time()
    launch_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prereg_utc = str(SPEC["prereg_published_utc"])
    assert launch_utc > prereg_utc, f"PREREG_VIOLATION {launch_utc} <= {prereg_utc}"

    p33_sha = hashlib.sha256(pathlib.Path(rint4.__file__).read_bytes()).hexdigest()
    p34_sha = hashlib.sha256(pathlib.Path(gqa34.__file__).read_bytes()).hexdigest()
    p35_sha = hashlib.sha256(pathlib.Path(ws35.__file__).read_bytes()).hexdigest()
    p36_sha = hashlib.sha256(pathlib.Path(t36.__file__).read_bytes()).hexdigest()
    p37_sha = hashlib.sha256(pathlib.Path(lc37.__file__).read_bytes()).hexdigest()
    assert p33_sha == SPEC["expected_p33_sha256"]
    assert p34_sha == SPEC["expected_p34_sha256"]
    assert p35_sha == SPEC["expected_p35_sha256"]
    assert p36_sha == SPEC["expected_p36_sha256"]
    assert p37_sha == SPEC["expected_p37_sha256"]
    assert hashlib.sha256(pathlib.Path("/tmp/omri_paper32_corpus_2026_v3.json").read_bytes()).hexdigest() == CORPUS_V3_SHA_EXP

    pip_raw = subprocess.check_output([sys.executable, "-m", "pip", "freeze"]).decode("utf-8", errors="replace").replace("\r\n", "\n")
    pip_lines_sha = hashlib.sha256("\n".join(sorted(x for x in pip_raw.splitlines() if x.strip())).encode("utf-8")).hexdigest()
    gpu_uuid = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]).decode("utf-8").strip().splitlines()[0]
    drv_ver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).decode("utf-8").strip().splitlines()[0]
    _ORIG_PM[0] = subprocess.check_output(["nvidia-smi", "--query-gpu=persistence_mode", "--format=csv,noheader"]).decode("utf-8").strip().splitlines()[0]
    gpu_name = torch.cuda.get_device_name(0)
    cap = list(torch.cuda.get_device_capability(0))

    pm_rc = subprocess.run(["nvidia-smi", "-pm", "1"], capture_output=True, text=True, timeout=15).returncode
    assert pm_rc == 0, f"nvidia-smi -pm 1 failed rc={pm_rc}"

    mid = SPEC["model_id"]; fid = SPEC["family_id"]; rev = SPEC.get("revision") or SPEC.get("revision_pinned")
    hq = int(SPEC["hq"]); hkv = int(SPEC["hkv"]); hd = int(SPEC["hd"]); nl = int(SPEC["nl"])
    g_ratio = hq // hkv
    p34_qt = int(SPEC["p34_q_tile"])
    v11_best_ck = str(SPEC["v11_best_cfg"])
    fp16_best_ck = str(SPEC["fp16_best_cfg"])
    p34_ck = str(SPEC["p34_cfg_key"])
    p33_ck = str(SPEC["p33_cfg_key"])
    clock_order = str(SPEC["clock_order"])
    iso_clocks = [585, 900, 1200] if clock_order == "asc" else [1200, 900, 585]
    e2e_clocks = [585, 900] if clock_order == "asc" else [900, 585]

    perm_seed = int(hashlib.sha256(f"{fid}::{mid}".encode("utf-8")).hexdigest()[:16], 16) ^ lc37.LGC_CLOCKLOCK_BASE_SEED
    rng = np.random.default_rng(perm_seed)
    bundle = gqa34.get_triton_gqa_fused_kernels()
    assert bundle is not None

    result = {
        "family_id": fid, "model_id": mid, "canonical_org": SPEC["canonical_org"], "attn_group": SPEC["attn_group"],
        "revision": rev, "hq": hq, "hkv": hkv, "hd": hd, "nl": nl, "group_size": g_ratio,
        "v11_best_cfg": v11_best_ck, "fp16_best_cfg": fp16_best_ck, "p34_cfg_key": p34_ck, "p33_cfg_key": p33_ck,
        "p34_q_tile": p34_qt, "clock_order": clock_order, "iso_clock_schedule": iso_clocks, "e2e_clock_schedule": e2e_clocks,
        "shard_launch_utc": launch_utc, "prereg_published_utc": prereg_utc, "prereg_doi": SPEC["prereg_doi"],
        "frozen_p33_sha256": p33_sha, "frozen_p34_sha256": p34_sha, "frozen_p35_sha256": p35_sha,
        "frozen_p36_sha256": p36_sha, "prereg_p37_sha256": p37_sha,
        "perm_seed": int(perm_seed % (2**53)),
        "gpu_name": gpu_name, "gpu_uuid": gpu_uuid, "gpu_cap": cap, "driver_version": drv_ver,
        "initial_persistence_mode": _ORIG_PM[0], "pm_enable_rc": int(pm_rc),
        "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "pip_freeze_lines_sha256": pip_lines_sha, "pip_freeze_lf": pip_raw,
        "status": "RUNNING",
    }

    try:
        # ============================================================
        # BLOCK A: Hardware-Locked {585, 900, 1200} MHz Iso K=8192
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
        c_base = build_fast_ragged_int4_cache([(ks, vs)], axis_k="per_channel", slack_per_head=32, num_splits=32, max_h_q=hq, poison_slack_nan=False)
        wrap = gqa34.CoalescedRaggedInt4KVCache(c_base, coal_k=True, drop_orig_k=False)
        kf, vf, cu_t, len_t = _build_fp16_flat_buffers(lens, ks, vs)
        ref_fp32 = rint4.ragged_int4_splitk_eager_ref(q_iso, c_base, 0)

        tx_ok = bool(torch.equal(c_base.layers[0]["k_q_pk"], gqa34.transpose_k_pk_coal_to_orig(wrap.k_q_pk_c[0])))
        assert tx_ok
        sa_v00 = c_base.storage_audit()
        ab_k = rint4.compute_ragged_int4_layer_bytes(lens, hd, axis_k="per_channel", slack_per_head=32, h_q=hq)
        assert int(sa_v00["kv_backing_storage_bytes"]) == int(ab_k["int4_backing_kv_bytes"])
        assert int(wrap.k_q_pk_c[0].nbytes) == int(c_base.layers[0]["k_q_pk"].nbytes)

        arm_specs = [("V11_best", "V11", v11_best_ck), ("FP16_best", "FP16", fp16_best_ck)]
        if p34_ck != v11_best_ck:
            arm_specs.append(("V11_p34", "V11", p34_ck))
        if p33_ck != fp16_best_ck:
            arm_specs.append(("FP16_p33", "FP16", p33_ck))

        arm_fns = {}; kernel_meta = {}
        def _mk_fp(tn_, sv_, nw_): return lambda: ws35.launch_fp16_splitk_with_nw(bundle, q_iso, out_iso, kf, vf, cu_t, len_t, c_base.ws_m, c_base.ws_l, c_base.ws_acc, g_ratio, hd, sv_, nw_, tile_n=tn_)
        def _mk_v11(tn_, sv_, nw_): return lambda: ws35.launch_coal_with_cfg(bundle, wrap, 0, q_iso, out_iso, sv_, p34_qt, tn_, nw_)

        for an, atype, cks in arm_specs:
            tn, sv, nw = t36.parse_cfg_key(cks)
            arm_fns[an] = _mk_v11(tn, sv, nw) if atype == "V11" else _mk_fp(tn, sv, nw)
            ck = arm_fns[an](); mt = ws35.extract_compiled_kernel_ptx_sha(ck)
            assert int(mt["n_spills"] or 0) == 0, f"SPILL {fid} {an}: {mt}"
            if atype == "V11":
                err = float((out_iso.float() - ref_fp32.float()).abs().max().item())
                assert err <= 2.5e-2, f"V11_ERR {fid} {an}: {err}"
            kernel_meta[an] = mt

        mpool_a = torch.cuda.graph_pool_handle()
        graphs_a = {}
        for an, fn in arm_fns.items():
            for _ in range(4): fn()
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, pool=mpool_a): fn()
            for _ in range(2): cg.replay()
            torch.cuda.synchronize()
            graphs_a[an] = cg

        # Keep strong refs alive!
        _refs_a = (q_iso, out_iso, ks, vs, kf, vf, cu_t, len_t, c_base, wrap, ref_fp32)
        arm_names = [a[0] for a in arm_specs]
        by_clock = {}

        for freq in iso_clocks:
            smi_settle = _lock_sm_clock(freq, warmup_fn=lambda: [graphs_a["V11_best"].replay() for _ in range(100)])
            poller = _ClockPoller(freq); poller.start()
            valid_recs = []; rejected_recs = []; n_retries = 0
            try:
                for b_idx in range(N_BLOCKS):
                    ok_blk = False
                    for att in range(3):
                        if att > 0:
                            n_retries += 1
                            time.sleep(2.0)
                            _lock_sm_clock(freq, warmup_fn=lambda: [graphs_a["V11_best"].replay() for _ in range(30)])
                        smi_pre = _query_nvsmi()
                        perm = [int(i) for i in rng.permutation(len(arm_names))]
                        order_b = [arm_names[i] for i in perm]
                        t_us = {}
                        for an in order_b:
                            t_us[an] = round(_time_graph_n(graphs_a[an], N_REP_ISO) * 1000.0 / float(N_REP_ISO), 4)
                        smi_post = _query_nvsmi()
                        c_pre = lc37.validate_clock_lock_snapshot(smi_pre, freq)
                        c_post = lc37.validate_clock_lock_snapshot(smi_post, freq)
                        if c_pre["valid"] and c_post["valid"]:
                            valid_recs.append({
                                "block_idx": b_idx, "attempt": att, "order": order_b,
                                "v11_best_us": t_us["V11_best"], "fp16_best_us": t_us["FP16_best"],
                                "v11_p34_us": t_us.get("V11_p34", t_us["V11_best"]),
                                "fp16_p33_us": t_us.get("FP16_p33", t_us["FP16_best"]),
                                "smi_pre": smi_pre, "smi_post": smi_post,
                            })
                            ok_blk = True
                            break
                        rejected_recs.append({"block_idx": b_idx, "attempt": att, "pre_reasons": c_pre["reasons"], "post_reasons": c_post["reasons"], "smi_pre": smi_pre, "smi_post": smi_post})
                    if not ok_blk:
                        print(f"  [BLK DROP] {fid} {freq}MHz blk={b_idx}", flush=True)
            finally:
                poll_stat = poller.stop()
            assert len(valid_recs) >= lc37.MIN_VALID_BLOCKS_OF_8, f"CLOCK_LOCK_FAIL {fid} {freq}MHz valid={len(valid_recs)}/8"
            vm = float(np.median([r["v11_best_us"] for r in valid_recs]))
            fm = float(np.median([r["fp16_best_us"] for r in valid_recs]))
            vp = float(np.median([r["v11_p34_us"] for r in valid_recs]))
            fp = float(np.median([r["fp16_p33_us"] for r in valid_recs]))
            by_clock[str(freq)] = {
                "target_sm_mhz": freq, "smi_post_settle": smi_settle,
                "n_valid_blocks": len(valid_recs), "n_retries": n_retries,
                "poller": poll_stat, "rejected_block_records": rejected_recs,
                "valid_block_records": valid_recs,
                "v11_best_med_us": round(vm, 4), "fp16_best_med_us": round(fm, 4),
                "v11_p34_med_us": round(vp, 4), "fp16_p33_med_us": round(fp, 4),
                "log_ratio_best": round(math.log(vm / fm), 8),
                "log_ratio_p34_p33": round(math.log(vp / fp), 8),
            }

        rf_v11 = lc37.fit_inverse_clock_roofline([585, 900, 1200], [by_clock[str(f)]["v11_best_med_us"] for f in (585, 900, 1200)])
        rf_fp16 = lc37.fit_inverse_clock_roofline([585, 900, 1200], [by_clock[str(f)]["fp16_best_med_us"] for f in (585, 900, 1200)])
        rf_v11_p34 = lc37.fit_inverse_clock_roofline([585, 900, 1200], [by_clock[str(f)]["v11_p34_med_us"] for f in (585, 900, 1200)])
        rf_fp16_p33 = lc37.fit_inverse_clock_roofline([585, 900, 1200], [by_clock[str(f)]["fp16_p33_med_us"] for f in (585, 900, 1200)])

        iso_r_best = {f: by_clock[str(f)]["log_ratio_best"] for f in (585, 900, 1200)}
        iso_r_par = {f: by_clock[str(f)]["log_ratio_p34_p33"] for f in (585, 900, 1200)}
        est_iso = lc37.compute_clocklock_estimands(iso_r_best)
        est_par = lc37.compute_clocklock_estimands(iso_r_par)

        result["block_a_lgc_iso_k8192"] = {
            "lens": lens, "k_transpose_bitexact": tx_ok, "bytes_tol0_verified": True,
            "kv_backing_int4_bytes": int(sa_v00["kv_backing_storage_bytes"]),
            "kernel_meta": kernel_meta, "by_clock_mhz": by_clock,
            "roofline_v11_best": rf_v11, "roofline_fp16_best": rf_fp16,
            "roofline_v11_p34": rf_v11_p34, "roofline_fp16_p33": rf_fp16_p33,
            "parity_p34_p33_estimands": est_par,
            "arithmetic_intensity": lc37.compute_theoretical_arithmetic_intensity_int4_vs_fp16(g_ratio, hd),
        }
        result[lc37.LGC_CLOCKLOCK_HOLM3_KEYS[0]] = est_iso[lc37.LGC_CLOCKLOCK_HOLM3_KEYS[0]]
        result[lc37.LGC_CLOCKLOCK_HOLM3_KEYS[1]] = est_iso[lc37.LGC_CLOCKLOCK_HOLM3_KEYS[1]]

        # ============================================================
        # BLOCK B: Locked 1200 MHz Profiler Amortization + Affine + 1590 Anchor
        # ============================================================
        _lock_sm_clock(1200, warmup_fn=lambda: [graphs_a["V11_best"].replay() for _ in range(60)])
        b_by_arm = {}
        for an in arm_names:
            cg = graphs_a[an]
            ev_off_by_n = {}; ev_on_by_n = {}; leaf_by_n = {}
            for nr in lc37.PROFILER_AMORT_N_REPS:
                offs, ons = [], []
                for _ in range(3):
                    for _w in range(2): cg.replay()
                    torch.cuda.synchronize()
                    offs.append(_time_graph_n(cg, nr) * 1000.0 / float(nr))
                    e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False):
                        torch.cuda.synchronize()
                        e0.record()
                        for _ in range(nr): cg.replay()
                        e1.record(); torch.cuda.synchronize()
                    ons.append(e0.elapsed_time(e1) * 1000.0 / float(nr))
                ev_off_by_n[str(nr)] = round(float(np.median(offs)), 4)
                ev_on_by_n[str(nr)] = round(float(np.median(ons)), 4)
                if nr in (5, 20):
                    _, ls = _profile_leaf_once(cg, nr)
                    leaf_by_n[str(nr)] = ls
            am_fit = lc37.fit_profiler_amortization_curve(
                lc37.PROFILER_AMORT_N_REPS,
                [ev_on_by_n[str(n)] for n in lc37.PROFILER_AMORT_N_REPS],
                [ev_off_by_n[str(n)] for n in lc37.PROFILER_AMORT_N_REPS],
            )
            # Locked 1200 MHz 1/2/5/10/20x affine linearity curve (directly tests danube3 R^2=0.941!)
            rep_map = {n: [] for n in lc37.AFFINE_REPLAY_COUNTS}
            for _ in range(3):
                for ni in rng.permutation(len(lc37.AFFINE_REPLAY_COUNTS)):
                    n_r = lc37.AFFINE_REPLAY_COUNTS[int(ni)]
                    rep_map[n_r].append(_time_graph_n(cg, n_r) * 1000.0)
            meds_tot = [float(np.median(rep_map[n])) for n in lc37.AFFINE_REPLAY_COUNTS]
            aff_1200 = t36.fit_affine_replay_curve(lc37.AFFINE_REPLAY_COUNTS, meds_tot)
            b_by_arm[an] = {
                "amortization_n_reps": list(lc37.PROFILER_AMORT_N_REPS),
                "ev_off_med_us_by_n": ev_off_by_n,
                "ev_on_med_us_by_n": ev_on_by_n,
                "leaf_breakdown_by_n": leaf_by_n,
                "amort_fit": am_fit,
                "affine_1200": aff_1200,
                "smi_post": _query_nvsmi(),
            }

        # Descriptive 1590 MHz requested max-boost anchor (expected 0x04 SwPowerCap — NEVER confirmatory!)
        smi_1590_pre = _lock_sm_clock(lc37.DESCRIPTIVE_BOOST_MHZ, warmup_fn=lambda: [graphs_a["V11_best"].replay() for _ in range(60)])
        v1590, f1590, smi_1590_obs = [], [], []
        for _ in range(N_BLOCKS):
            v1590.append(_time_graph_n(graphs_a["V11_best"], N_REP_ISO) * 1000.0 / float(N_REP_ISO))
            smi_1590_obs.append(_query_nvsmi())
            f1590.append(_time_graph_n(graphs_a["FP16_best"], N_REP_ISO) * 1000.0 / float(N_REP_ISO))
        desc_1590 = {
            "target_requested_mhz": lc37.DESCRIPTIVE_BOOST_MHZ,
            "excluded_from_confirmatory": True,
            "smi_post_settle": smi_1590_pre,
            "achieved_sm_mhz_med": round(float(np.median([s["clock_sm_mhz"] for s in smi_1590_obs if s.get("clock_sm_mhz") is not None])), 2),
            "throttle_hexes": sorted({str(s.get("throttle_hex")) for s in smi_1590_obs}),
            "any_throttled": any(bool(s.get("throttled")) for s in smi_1590_obs),
            "v11_best_med_us": round(float(np.median(v1590)), 4),
            "fp16_best_med_us": round(float(np.median(f1590)), 4),
            "ratio_v11_over_fp16": round(float(np.median(v1590)) / float(np.median(f1590)), 5),
        }
        result["block_b_locked1200_profiler_lab"] = {
            "locked_sm_mhz": 1200,
            "by_arm_key": b_by_arm,
            "descriptive_1590_anchor": desc_1590,
        }
        del graphs_a, mpool_a, _refs_a, c_base, wrap, ks, vs, kf, vf, cu_t, len_t, ref_fp32, q_iso, out_iso
        gc.collect(); torch.cuda.empty_cache()

        print(
            f"[BLOCK A+B OK] {fid} ({clock_order}) H1={result[lc37.LGC_CLOCKLOCK_HOLM3_KEYS[0]]:+.4f} "
            f"H2={result[lc37.LGC_CLOCKLOCK_HOLM3_KEYS[1]]:+.4f} "
            f"r585={math.exp(iso_r_best[585]):.3f}x->r1200={math.exp(iso_r_best[1200]):.3f}x "
            f"affR2={b_by_arm['V11_best']['affine_1200']['r2']:.4f}",
            flush=True,
        )

        # ============================================================
        # BLOCK C: Locked {585, 1200} MHz Real-Weight E2E-16 K=2048
        # ============================================================
        _register_p37()
        model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, torch_dtype=torch.float16, attn_implementation="sdpa", low_cpu_mem_usage=True, trust_remote_code=False).cuda().eval()
        assert all(p.device.type == "cuda" for p in model.parameters()), "CPU_OFFLOAD_DETECTED"
        corpus_v3 = pb32.load_p32_corpus_2026_v3("/tmp/omri_paper32_corpus_2026_v3.json", CORPUS_V3_SHA_EXP)
        enc = None
        for tn_tok, loader in (
            ("AutoTokenizer(fast)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False)),
            ("tokenizers.Tokenizer", lambda: __import__("tokenizers").Tokenizer.from_file(hf_hub_download(repo_id=mid, filename="tokenizer.json", revision=rev))),
            ("AutoTokenizer(slow)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False, use_fast=False)),
        ):
            try:
                tk = loader()
                enc = (lambda s, _t=tk: list(_t.encode(str(s), add_special_tokens=False).ids)) if tn_tok == "tokenizers.Tokenizer" else (lambda s, _t=tk: list(_t.encode(str(s), add_special_tokens=False)))
                break
            except Exception:
                continue
        if enc is None:
            import sentencepiece as _spm
            sp = _spm.SentencePieceProcessor(model_file=hf_hub_download(repo_id=mid, filename="tokenizer.model", revision=rev))
            enc = lambda s, _s=sp: [int(x) for x in _s.EncodeAsIds(str(s))]
        raw_txt = " ".join(corpus_v3["PROSE"][:25])
        p_ids = enc(raw_txt)
        while len(p_ids) < 2064: p_ids = p_ids + p_ids
        pref_ids, cont_ids = p_ids[:2048], p_ids[2048:2064]
        lc = _prefill_sdpa_chunked(model, torch.tensor([pref_ids], dtype=torch.long, device="cuda"))
        li_map = {int(li): si for si, (li, _, _) in enumerate(lc)}
        kv_e2e = [([k[0, m].contiguous() for m in range(hkv)], [v[0, m].contiguous() for m in range(hkv)]) for (_, k, v) in lc]
        del lc; gc.collect(); torch.cuda.empty_cache()

        c_v11_b = build_fast_ragged_int4_cache(kv_e2e, axis_k="per_channel", slack_per_head=18, num_splits=32, max_h_q=hq, poison_slack_nan=False)
        w_v11 = gqa34.CoalescedRaggedInt4KVCache(c_v11_b, coal_k=True, drop_orig_k=True)
        c_fp16_e = SplitKRaggedKVCache(kv_e2e, slack_per_head=18, num_splits=32, max_h_q=hq, poison_slack_nan=False)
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

        def _run16(arm_t, ck_str):
            tn_, sv_, nw_ = t36.parse_cfg_key(ck_str)
            _P37["mode"] = "custom_decode"; _P37["arm"] = arm_t; _P37["bundle"] = bundle
            _P37["out_bufs"] = out_bufs_e; _P37["use_splits"] = sv_; _P37["use_nw"] = nw_
            _P37["use_qt"] = p34_qt; _P37["use_tn"] = tn_; _P37["li_map"] = li_map
            _P37["wrap_obj"] = w_v11 if arm_t == "V11" else None
            _P37["base_obj"] = c_v11_b if arm_t == "V11" else c_fp16_e
            _set_attn_impl(model, "omri_p37")
            with torch.no_grad():
                for st in range(16):
                    _P37["seq_cursor"] = 0; _P37["abs_pos"] = 2048 + st
                    try: model(input_ids=inps_st[st], position_ids=poss_st[st], use_cache=False, logits_to_keep=1)
                    except TypeError: model(input_ids=inps_st[st], position_ids=poss_st[st], use_cache=False)

        e2e_specs = [("V11_best", "V11", v11_best_ck), ("FP16_best", "FP16", fp16_best_ck)]
        mpool_c = torch.cuda.graph_pool_handle()
        graphs_c = {}; graph_ok = True; graph_err = ""
        try:
            for nm, at, cks in e2e_specs:
                _reset_e(at); _run16(at, cks); torch.cuda.synchronize()
                _reset_e(at); torch.cuda.synchronize()
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg, pool=mpool_c): _run16(at, cks)
                torch.cuda.synchronize(); graphs_c[nm] = (cg, at)
        except Exception as ge:
            graph_ok = False; graph_err = f"{type(ge).__name__}: {str(ge)[:200]}"; graphs_c = {}

        e2e_by_clock = {}
        def _e2e_warm():
            _reset_e("V11"); torch.cuda.synchronize()
            if graph_ok:
                for _w in range(2): graphs_c["V11_best"][0].replay()
            else:
                _run16("V11", v11_best_ck)
        for freq in e2e_clocks:
            smi_s = _lock_sm_clock(freq, warmup_fn=_e2e_warm)
            poller = _ClockPoller(freq); poller.start()
            valid_c = []; rej_c = []; ret_c = 0
            try:
                for b_idx in range(N_BLOCKS):
                    ok_b = False
                    for att in range(3):
                        if att > 0:
                            ret_c += 1; time.sleep(2.0); _lock_sm_clock(freq, warmup_fn=_e2e_warm)
                        smi_pre = _query_nvsmi()
                        order_c = [e2e_specs[int(i)][0] for i in rng.permutation(len(e2e_specs))]
                        t_ms = {}
                        for nm in order_c:
                            at = "V11" if nm == "V11_best" else "FP16"
                            cks = v11_best_ck if at == "V11" else fp16_best_ck
                            _reset_e(at); torch.cuda.synchronize()
                            if graph_ok:
                                t_ms[nm] = round(_time_graph_n(graphs_c[nm][0], 1), 5)
                            else:
                                e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
                                e0.record(); _run16(at, cks); e1.record(); torch.cuda.synchronize()
                                t_ms[nm] = round(float(e0.elapsed_time(e1)), 5)
                        smi_post = _query_nvsmi()
                        cp = lc37.validate_clock_lock_snapshot(smi_pre, freq)
                        cq = lc37.validate_clock_lock_snapshot(smi_post, freq)
                        if cp["valid"] and cq["valid"]:
                            valid_c.append({"block_idx": b_idx, "attempt": att, "order": order_c, "v11_best_ms": t_ms["V11_best"], "fp16_best_ms": t_ms["FP16_best"], "smi_pre": smi_pre, "smi_post": smi_post})
                            ok_b = True; break
                        rej_c.append({"block_idx": b_idx, "attempt": att, "pre_reasons": cp["reasons"], "post_reasons": cq["reasons"]})
                    if not ok_b:
                        print(f"  [E2E BLK DROP] {fid} {freq}MHz blk={b_idx}", flush=True)
            finally:
                pstat_c = poller.stop()
            assert len(valid_c) >= lc37.MIN_VALID_BLOCKS_OF_8, f"E2E_CLOCK_LOCK_FAIL {fid} {freq}MHz valid={len(valid_c)}/8"
            vm = float(np.median([r["v11_best_ms"] for r in valid_c]))
            fm = float(np.median([r["fp16_best_ms"] for r in valid_c]))
            e2e_by_clock[str(freq)] = {
                "target_sm_mhz": freq, "smi_post_settle": smi_s,
                "n_valid_blocks": len(valid_c), "n_retries": ret_c, "poller": pstat_c,
                "rejected_block_records": rej_c, "valid_block_records": valid_c,
                "v11_best_med_ms": round(vm, 5), "fp16_best_med_ms": round(fm, 5),
                "log_ratio_best": round(math.log(vm / fm), 8),
            }
        # Descriptive 1200 MHz E2E-16 anchor (documents 70W T4 SwPowerCap wall; EXCLUDED from H3!)
        smi_1200_e_pre = _lock_sm_clock(1200, warmup_fn=_e2e_warm)
        v12_e, f12_e, smi_12_obs = [], [], []
        for _ in range(4):
            _reset_e("V11"); torch.cuda.synchronize()
            v12_e.append(_time_graph_n(graphs_c["V11_best"][0], 1) if graph_ok else 0.0)
            smi_12_obs.append(_query_nvsmi())
            _reset_e("FP16"); torch.cuda.synchronize()
            f12_e.append(_time_graph_n(graphs_c["FP16_best"][0], 1) if graph_ok else 0.0)
        desc_e2e_1200 = {
            "target_requested_mhz": 1200,
            "excluded_from_confirmatory": True,
            "smi_post_settle": smi_1200_e_pre,
            "achieved_sm_mhz_med": round(float(np.median([s["clock_sm_mhz"] for s in smi_12_obs if s.get("clock_sm_mhz") is not None])), 2),
            "power_w_med": round(float(np.median([s["power_w"] for s in smi_12_obs if s.get("power_w") is not None])), 2),
            "throttle_hexes": sorted({str(s.get("throttle_hex")) for s in smi_12_obs}),
            "any_throttled": any(bool(s.get("throttled")) for s in smi_12_obs),
            "v11_best_med_ms": round(float(np.median(v12_e)), 5) if all(x > 0 for x in v12_e) else None,
            "fp16_best_med_ms": round(float(np.median(f12_e)), 5) if all(x > 0 for x in f12_e) else None,
        }
        _P37["mode"] = "native"; _set_attn_impl(model, "sdpa")
        e2e_did = round(e2e_by_clock["900"]["log_ratio_best"] - e2e_by_clock["585"]["log_ratio_best"], 8)
        result["block_c_e2e16_k2048"] = {
            "completed": True, "graph_capture_ok": graph_ok, "graph_error": graph_err,
            "by_clock_mhz": e2e_by_clock, "e2e_did_585_900": e2e_did,
            "descriptive_1200_anchor": desc_e2e_1200,
        }
        result[lc37.LGC_CLOCKLOCK_HOLM3_KEYS[2]] = e2e_did
        result["peak_vram_gib"] = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 3)
        result["status"] = "OK"
    finally:
        rgc_rc = _safe_rgc()
        if _ORIG_PM[0].lower().startswith("dis"):
            try: subprocess.run(["nvidia-smi", "-pm", "0"], capture_output=True, timeout=10)
            except Exception: pass
        _CLEANED_UP[0] = True
        result["rgc_rc"] = int(rgc_rc)
        result["shard_end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        result["elapsed_sec"] = round(time.time() - t_start, 2)

    out_p = OUT_DIR / f"{re.sub(r'[^A-Za-z0-9._-]+', '__', mid)}.json"
    out_p.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"SHARD DONE {mid} status=OK rgc_rc={result['rgc_rc']} H1={result[lc37.LGC_CLOCKLOCK_HOLM3_KEYS[0]]:+.4f} H2={result[lc37.LGC_CLOCKLOCK_HOLM3_KEYS[1]]:+.4f} H3={result[lc37.LGC_CLOCKLOCK_HOLM3_KEYS[2]]:+.4f} vram={result['peak_vram_gib']:.2f}G {result['elapsed_sec']:.1f}s", flush=True)

try:
    _run_shard()
except Exception as exc:
    mid = SPEC["model_id"]
    rgc_rc = _safe_rgc()
    err_obj = {
        "family_id": SPEC["family_id"], "model_id": mid, "rgc_rc": int(rgc_rc),
        "status": "EXCL-OOM" if "out of memory" in str(exc).lower() else "ERROR",
        "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}",
        "shard_launch_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_p = OUT_DIR / f"{re.sub(r'[^A-Za-z0-9._-]+', '__', mid)}.json"
    out_p.write_text(json.dumps(err_obj, ensure_ascii=False), encoding="utf-8")
    print(f"SHARD DONE {mid} status={err_obj['status']} rgc_rc={rgc_rc} err={str(exc)[:220]}", flush=True)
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
                sess = str(cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip37-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)["name"])
            time.sleep(3.0 * (att + 1))
    raise RuntimeError(f"_exec failed: {last[:300]}")


def _upload_b64(tp: pathlib.Path, rt_name: str, sess: str, remote_path: str, raw: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    tmp_z = "/tmp/_up37.zlib.b64"
    _, sess = _exec(tp, rt_name, sess, f"import pathlib; pathlib.Path({tmp_z!r}).write_text('')", timeout=60)
    for i in range(0, len(b64), 240_000):
        _, sess = _exec(tp, rt_name, sess, f"open({tmp_z!r}, 'a').write({b64[i:i+240_000]!r})", timeout=90)
    _, sess = _exec(tp, rt_name, sess, f"import base64, pathlib, zlib; pathlib.Path({remote_path!r}).write_bytes(zlib.decompress(base64.b64decode(pathlib.Path({tmp_z!r}).read_text())))", timeout=90)
    return sess


def _download_b64(tp: pathlib.Path, rt_name: str, sess: str, remote_path: str) -> Tuple[bytes, str]:
    ln_txt, sess = _exec(tp, rt_name, sess, f"import base64, pathlib; d=base64.b64encode(pathlib.Path({remote_path!r}).read_bytes()).decode('ascii'); print('LEN='+str(len(d))); open('/tmp/_dl37.b64','w').write(d)", timeout=90)
    m = re.search(r"LEN=(\d+)", ln_txt); assert m
    tot = int(m.group(1)); chunks: List[str] = []
    for i in range(0, tot, 180_000):
        ct, sess = _exec(tp, rt_name, sess, f"s=open('/tmp/_dl37.b64').read()[{i}:{i+180_000}]; print('__B__'+s+'__E__')", timeout=90)
        mc = re.search(r"__B__([A-Za-z0-9+/=]+)__E__", ct); assert mc
        chunks.append(mc.group(1))
    return base64.b64decode("".join(chunks)), sess


def _discover_idle_gpu_tokens() -> List[pathlib.Path]:
    preferred = [
        "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json",
        "reserved_colab_cred.json", "reserved_colab_cred.json",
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

    tp = None; rt_name = ""
    try:
        cr = None
        deadline_t = time.time() + 7200.0
        seen_cool = 0
        while time.time() < deadline_t:
            try:
                cand_tp = tok_q.get(timeout=45)
            except queue.Empty:
                continue
            now_t = time.time()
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
                    _DEAD_TOKENS[cand_tp.name] = time.time() + 90.0
                    tok_q.put(cand_tp); continue
                chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
                wait = 4.0 - (time.time() - _LAST_CREATE_TS[0])
                if wait > 0: time.sleep(wait)
                _LAST_CREATE_TS[0] = time.time()
                cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=cand_tp)
                _DEAD_TOKENS.pop(cand_tp.name, None)
                tp = cand_tp; break
            except Exception as ce:
                emsg = str(ce)
                cd = 1200.0 if ("quota" in emsg.lower() or "precondition" in emsg.lower()) else 90.0
                print(f"  [SLOT SKIP cd={int(cd)}s] {cand_tp.name} for {fid}: {emsg[:90]}", flush=True)
                _DEAD_TOKENS[cand_tp.name] = time.time() + cd
                tok_q.put(cand_tp)
                time.sleep(0.5)
        assert tp is not None and cr is not None, f"NO_HEALTHY_T4_SLOT for {fid}"
        rt_name = str(cr["name"])
        sess = ""
        for _sa in range(8):
            try:
                if _sa > 0: time.sleep(min(20.0, 4.0 * _sa))
                sess = str(cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip37-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)["name"])
                break
            except Exception:
                pass
        assert sess
        fr_txt, sess = _exec(tp, rt_name, sess, "import torch; f,t=torch.cuda.mem_get_info(); print(f'FREE_GIB={f/1024**3:.2f}')", timeout=60)
        m_fr = re.search(r"FREE_GIB=([\d.]+)", fr_txt)
        free_gib = float(m_fr.group(1)) if m_fr else 0.0
        if free_gib < 13.5:
            raise RuntimeError(f"DIRTY_T4 free={free_gib:.2f}GiB")
        print(f"[LAUNCH] {fid} ({mid}, ord={spec['clock_order']}) -> {tp.name} (free={free_gib:.2f}GiB)", flush=True)

        setup_code = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            f"pkg_b64 = {bundle_b64!r}",
            "pkg = pathlib.Path('/tmp/omri_p37_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
            "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('P37_SETUP_OK', flush=True)",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
        assert "P37_SETUP_OK" in out_s, out_s[-300:]

        for rpath, raw in files_map.items():
            sess = _upload_b64(tp, rt_name, sess, rpath, raw)
        sess = _upload_b64(tp, rt_name, sess, "/tmp/omri_p37_spec.json", json.dumps(spec).encode("utf-8"))
        sess = _upload_b64(tp, rt_name, sess, "/tmp/run_p37_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))

        _, sess = _exec(tp, rt_name, sess, "import subprocess, sys, pathlib\nlog=open('/tmp/p37.log','w')\np=subprocess.Popen([sys.executable,'-B','-u','/tmp/run_p37_colab.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\npathlib.Path('/tmp/p37.pid').write_text(str(p.pid))\n", timeout=60)
        done = False; t0 = time.time()
        for pi in range(90):
            time.sleep(15.0)
            st_out, sess = _exec(tp, rt_name, sess, "import os, pathlib\npid=int(pathlib.Path('/tmp/p37.pid').read_text().strip())\nalive=False\ntry:\n os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\nexcept Exception: alive=False\nprint('ALIVE='+str(alive))\nprint('__T__')\nprint(pathlib.Path('/tmp/p37.log').read_text('utf-8',errors='replace')[-700:] if pathlib.Path('/tmp/p37.log').is_file() else '')\n", timeout=60)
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
            raw_b, sess = _download_b64(tp, rt_name, sess, f"/tmp/paper37_shards/{_safe_name(mid)}.json")
        except Exception:
            log_txt, sess = _exec(tp, rt_name, sess, "import pathlib; print(pathlib.Path('/tmp/p37.log').read_text('utf-8',errors='replace')[-1500:] if pathlib.Path('/tmp/p37.log').is_file() else 'NO_LOG')", timeout=60)
            raise RuntimeError(f"NO_SHARD_JSON {fid}: {log_txt[-800:]}")
        obj = json.loads(raw_b.decode("utf-8"))
        with LOCK:
            atomic_write_json(out_file, obj)
        if obj.get("status") == "OK":
            print(
                f"[DONE OK] {fid} ({obj['clock_order']}): "
                f"H1={obj['H1_iso_k8192_diff_sm_elasticity_585_1200']:+.4f} "
                f"H2={obj['H2_iso_k8192_logfreq_curvature_kappa_900']:+.4f} "
                f"H3={obj['H3_e2e16_k2048_causal_clock_did_585_900']:+.4f} "
                f"rgc={obj['rgc_rc']} vram={obj['peak_vram_gib']}G {obj['elapsed_sec']}s",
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
        if rt_name and tp is not None:
            try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
            except Exception: pass
            time.sleep(10.0)
        if tp is not None: tok_q.put(tp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="Comma-separated family_ids subset (empty = all 24)")
    ap.add_argument("--tokens", default="", help="Optional comma-separated colab_cred*.json filenames")
    ap.add_argument("--max-retries", type=int, default=3)
    args = ap.parse_args()

    ast.parse(REMOTE_RUNNER_PY)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    prespec = json.loads(PRESPEC_PATH.read_text("utf-8"))
    rc = json.loads(PREREG_RC_PATH.read_text("utf-8"))
    assert str(rc.get("doi") or "").startswith("10.5281/zenodo.") and rc.get("public_http") == 200
    p33_sha = hashlib.sha256(P33_MOD.read_bytes()).hexdigest()
    p34_sha = hashlib.sha256(P34_MOD.read_bytes()).hexdigest()
    p35_sha = hashlib.sha256(P35_MOD.read_bytes()).hexdigest()
    p36_sha = hashlib.sha256(P36_MOD.read_bytes()).hexdigest()
    p36v_sha = hashlib.sha256(P36_VER.read_bytes()).hexdigest()
    p37_sha = hashlib.sha256(P37_MOD.read_bytes()).hexdigest()
    assert p33_sha == rc["frozen_p33_sha256"] and p34_sha == rc["frozen_p34_sha256"]
    assert p35_sha == rc["frozen_p35_sha256"] and p36_sha == rc["frozen_p36_sha256"]
    assert p36v_sha == rc["frozen_p36_verifier_sha256"] and p37_sha == rc["module_sha256"]

    cohort = list(prespec["cohort"])
    if args.models.strip():
        want = {x.strip() for x in args.models.split(",") if x.strip()}
        cohort = [c for c in cohort if c["family_id"] in want]
    assert cohort

    orders = prespec["clock_order_assignment"]
    specs = [{
        **c,
        "clock_order": orders[c["family_id"]],
        "corpus_v3_sha256": prespec["corpus_v3_sha256"],
        "prereg_published_utc": str(rc["published_utc"]),
        "prereg_doi": str(rc["doi"]),
        "expected_p33_sha256": p33_sha,
        "expected_p34_sha256": p34_sha,
        "expected_p35_sha256": p35_sha,
        "expected_p36_sha256": p36_sha,
        "expected_p37_sha256": p37_sha,
    } for c in cohort]

    if args.tokens.strip():
        want_t = {x.strip() for x in args.tokens.split(",") if x.strip()}
        idle_tps = [cm.CONFIG_DIR / n for n in sorted(want_t) if (cm.CONFIG_DIR / n).is_file() and n not in SKIP_TOKENS]
    else:
        idle_tps = _discover_idle_gpu_tokens()
    print(f"[P37 FLEET START max_workers=1] models={len(specs)} idle_gpu_tokens={len(idle_tps)} prereg={rc['doi']} ({rc['published_utc']})", flush=True)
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

    results = []
    for sp in specs:
        res = None
        for att in range(1, args.max_retries + 1):
            res = _run_one_model(sp, tok_q, bundle_b64, files_map)
            if res.get("status") in ("OK", "EXCL-OOM"):
                break
            print(f"  [RETRY {att}/{args.max_retries}] {sp['family_id']} after {res.get('status')}", flush=True)
            time.sleep(10.0)
        results.append(res)

    ok = sum(1 for r in results if r and r.get("status") == "OK")
    print(f"[P37 FLEET FINISHED] ok={ok}/{len(results)}", flush=True)


if __name__ == "__main__":
    main()

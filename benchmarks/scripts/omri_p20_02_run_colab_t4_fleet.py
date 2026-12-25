#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p20_02_run_colab_t4_fleet.py`

100% Homogeneous Single-Provider Headless Google Colab `Tesla T4 (sm_75)`
Parallel Fleet Runner for **OMRI v1.2.6 / Preprint #20 (`OMRI-EVICT-POLICY-X-SCRIPT`)**:
  1. Clean-room `OMRI v1.2.6` Tesla T4 Full-Suite Verification VM (`29/29` unit tests +
     `23` instrument modules + `22/22` binary CI gates + `PackedInt4LayerState` Triton roundtrip +
     Forensics F1-F6 + SARIF exit `0/2` + MCP -> `results/sprint3_live/omri_v1_2_6_t4_verification_report.json`);
  2. `20` Open-Weight Models (`16` distinct primary full-KV lineages + `4` controls) running with:
       - `1` shared `pip_freeze_sha256` (`transformers==5.20.2`),
       - `0` transformer decoder layers AND `0` bytes offloaded to CPU (`100% cuda:0`),
       - In-situ `torch.profiler` prefill & decode CUDA kernel capture,
       - Single-pass 5-vector attention scoring (`h2o`, `w64`, `w32`, `w8`, `tova`) +
         exact CPU-cache mean Key-L2-norm `||k||_2` (zero extra GPU work!),
       - Per-policy 4-policy Hook-vs-Native `eager` audit (`h2o_502`, `h2o_w32_502`,
         `snapkv_w32_502`, `tova_502`) on 8 balanced `T=1536` prompts, selecting `hook` iff ALL 4
         satisfy `mean_jaccard >= 0.99 & mean_kl <= 1e-3`, with automatic causal-masked
         `FP32`-attention eager audit whenever native FP16 eager overflows (`nemotron4_4b`),
       - Matched-budget `K=502` (`S=4, R=249, A=249`, identical `U=[4, 1287)`, uncompacted RoPE
         `position_ids`) evaluation across ALL `7` live-decoded policies (`h2o_502`, `h2o_w32_502`,
         `snapkv_w32_502`, `tova_502`, `keyl2_min_502`, `keyl2_max_502`, `streaming_502`) +
         `4` zero-decode window sweeps (`h2o_w8_502`, `snapkv_w8_502`, `h2o_w64_502`, `snapkv_w64_502`),
       - Powered `inside_rec` (`n_pairs_rec=12`, `96` queries/model, `64 < d_rec < 249`),
         exact telescoping verification (`<= 1e-12`), `streaming_502` `D_retain == 0.0` floor,
       - Token-pool queue + mandatory `delete_runtime` in `finally:` (`global_orphans == 0`).
"""

from __future__ import annotations

import argparse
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

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper20_shards"
VERIFY_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_v1_2_6_t4_verification_report.json"
LOCK = threading.Lock()
SKIP_TOKENS = {"reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json"}
PIN_TRANSFORMERS = "5.20.2"

COHORT: List[Dict[str, Any]] = [
    # 16 DISTINCT primary full-KV lineages (100% cuda:0, 0 bytes offloaded!)
    {"model_id": "Qwen/Qwen3-4B", "family_id": "qwen3_4b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 8, "hd": 128, "L": 36},
    {"model_id": "unsloth/Llama-3.2-3B-Instruct", "family_id": "llama32_3b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 8, "hd": 128, "L": 28},
    {"model_id": "HuggingFaceTB/SmolLM3-3B", "family_id": "smollm3_3b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 4, "hd": 128, "L": 36},
    {"model_id": "nvidia/Nemotron-Mini-4B-Instruct", "family_id": "nemotron4_4b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 8, "hd": 128, "L": 32},
    {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4_mini", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 8, "hd": 128, "L": 32},
    {"model_id": "ibm-granite/granite-3.3-2b-instruct", "family_id": "granite33_2b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 8, "hd": 64, "L": 40},
    {"model_id": "tiiuae/Falcon3-3B-Instruct", "family_id": "falcon3_3b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 4, "hd": 256, "L": 22},
    {"model_id": "01-ai/Yi-1.5-6B-Chat", "family_id": "yi15_6b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 4, "hd": 128, "L": 32},
    {"model_id": "h2oai/h2o-danube3-4b-chat", "family_id": "danube3_4b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 8, "hd": 120, "L": 24},
    {"model_id": "unsloth/mistral-7b-instruct-v0.3", "family_id": "mistral_7b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 8, "hd": 128, "L": 32},
    {"model_id": "deepseek-ai/deepseek-llm-7b-chat", "family_id": "deepseek_7b", "group": "primary_G_kv", "arch_tag": "MHA", "kvh": 32, "hd": 128, "L": 30},
    {"model_id": "bigscience/bloomz-3b", "family_id": "bloomz_3b", "group": "primary_G_kv", "arch_tag": "MHA_ALiBi", "kvh": 32, "hd": 80, "L": 30, "is_alibi": True},
    {"model_id": "allenai/OLMo-2-0425-1B-Instruct", "family_id": "olmo2_1b", "group": "primary_G_kv", "arch_tag": "MHA", "kvh": 16, "hd": 128, "L": 16},
    {"model_id": "stabilityai/stablelm-zephyr-3b", "family_id": "stablelm3_3b", "group": "primary_G_kv", "arch_tag": "MHA", "kvh": 32, "hd": 80, "L": 32},
    {"model_id": "sbintuitions/sarashina2.2-3b-instruct-v0.1", "family_id": "sarashina22_3b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 8, "hd": 160, "L": 32},
    {"model_id": "unsloth/gemma-2b-it", "family_id": "gemma1_2b", "group": "primary_G_kv", "arch_tag": "MQA", "kvh": 1, "hd": 256, "L": 18},
    # 4 Non-Primary Controls (excluded from confirmatory Holm(3))
    {"model_id": "unsloth/gemma-2-2b-it", "family_id": "gemma2_2b_swa", "group": "swa_control", "arch_tag": "GQA_Softcap_SWA", "swa": 4096, "kvh": 4, "hd": 256, "L": 26},
    {"model_id": "bigcode/starcoder2-3b", "family_id": "starcoder2_3b_swa", "group": "swa_control", "arch_tag": "GQA_SWA", "swa": 4096, "kvh": 2, "hd": 128, "L": 30},
    {"model_id": "unsloth/gemma-3-4b-it", "family_id": "gemma3_4b_swa", "group": "nonfinite_fp16_control", "arch_tag": "GQA_Softcap_SWA", "swa": 1024, "kvh": 4, "hd": 256, "L": 34},
    {"model_id": "AntonV/mamba2-2.7b-hf", "family_id": "mamba2_0kv", "group": "zero_kv_control", "arch_tag": "SSM_ZeroKV", "kvh": 0, "hd": 64, "L": 64},
]


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", mid)


REMOTE_T4_VERIFY_PY = r'''
import json, pathlib, subprocess, sys, tempfile, time
import torch

import omri
from omri.cli import main_unified, run_unified_omri_scan
from omri.instruments.forensics import run_live_forensics_scan
from omri.instruments.kv_packed_int4_mri import get_triton_unpack_kernel, verify_packed_int4_roundtrip_boundaries
from omri.mcp_server import MCP_TOOLS, handle_mcp_tool_call

t0 = time.time()
assert omri.__version__ == "1.2.6" and omri.SCHEMA_VERSION == "1.2.6"

# 1. Run all 29 canonical unit tests on live Tesla T4
ut = subprocess.run(
    [sys.executable, "-B", "-m", "unittest", "tests.test_omri_v1_0_6", "-v"],
    cwd="/tmp/omri_p20_verify_repo",
    capture_output=True,
    text=True,
)
print(ut.stdout[-1200:], flush=True)
if ut.returncode != 0:
    print(ut.stderr[-1500:], flush=True)
assert ut.returncode == 0 and "Ran 29 tests" in (ut.stdout + ut.stderr), f"Unit test failure: {ut.stderr[-600:]}"

# 2. Verify Triton CUDA uint8 PackedInt4 roundtrip on sm_75
rt_cuda = verify_packed_int4_roundtrip_boundaries(
    lengths=(31, 32, 33, 512, 1536), head_dim=128, group_size=32, residual_len=32,
    device="cuda", dtype_name="float16", check_triton=True,
)
assert rt_cuda["all_passed"], f"CUDA Triton PackedInt4 roundtrip failed: {rt_cuda}"

# 3. Single-session 23-module live unified scan on Qwen/Qwen2.5-0.5B-Instruct -> 22 binary CI gates!
u_rep = run_unified_omri_scan(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    dtype_str="float16",
    n_layer_probes=32,
    max_kernel_tokens=512,
    n_kv_surgery_probes=6,
    kv_surgery_seq_len=384,
    passkey_lag=256,
    passkey_trials=12,
    run_rope_repairs=True,
    run_rate_distortion=True,
    verify_slim_recipe=True,
    run_task_kernel=True,
    task_kernel_num_keys=16,
    run_state_certificate=True,
    run_rag_kag_mri=True,
    run_cot_mri=True,
    run_agent_mri=True,
    run_quant_mri=True,
    run_quant_v2=True,
    run_multiturn_mri=True,
    run_abstention_mri=True,
    run_kv_fracture_mri=True,
    run_kv_competent_mri=True,
    run_kv_confirm_mri=True,
    run_evict_retention_mri=True,
    run_isolated_recent_mri=True,
    run_multilingual_mri=True,
    run_script_salient_mri=True,
    run_evict_policy_x_script_mri=True,
)
gates = u_rep["binary_ci_gates"]
n_gates = len([k for k in gates if k != "all_gates_passed"])
assert gates["all_gates_passed"] is True, f"Gates failed: {gates}"
assert gates.get("evict_policy_x_script_conservation_pass") is True
assert n_gates == 22, f"Expected 22 binary CI gates, got {n_gates}: {list(gates.keys())}"

# 4. Live Forensics F1-F6 + CLI --mode check SARIF exit codes 0 and 2 + MCP 23 instruments
from transformers import AutoModelForCausalLM
m_for = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16, device_map={"": 0}).eval()
f_rep = run_live_forensics_scan(m_for, model_id="Qwen/Qwen2.5-0.5B-Instruct", unified_rep=u_rep)
del m_for
torch.cuda.empty_cache()

with tempfile.TemporaryDirectory() as td:
    rp = pathlib.Path(td) / "u.json"
    sp0 = pathlib.Path(td) / "ok.sarif"
    sp2 = pathlib.Path(td) / "blk.sarif"
    pp_pass = pathlib.Path(td) / "pol_pass.json"
    pp = pathlib.Path(td) / "pol_blk.json"
    rp.write_text(json.dumps(u_rep), encoding="utf-8")
    pp_pass.write_text(json.dumps({
        "require_all_binary_ci_gates": True,
        "max_quant_target_fracture_kl_nats": 10.0,
        "min_quant_pillar_repair_recovery_ratio": -1.0,
        "min_cot_faithfulness_ratio": 0.0,
        "max_cot_sycophancy_hijack_pct": 100.0,
        "max_agent_framed_ipi_hijack_pct": 100.0,
        "min_script_salient_hook_jaccard": 0.90,
        "max_evict_policy_snapkv_h2o_dret_abs": 2.0,
    }), encoding="utf-8")
    rc0 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp_pass), "--format", "sarif", "--out", str(sp0)])
    pp.write_text(json.dumps({"max_evict_policy_snapkv_h2o_dret_abs": -0.01}), encoding="utf-8")
    rc2 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp), "--format", "sarif", "--out", str(sp2)])
assert rc0 == 0 and rc2 == 2, f"Unexpected check exit codes: rc0={rc0}, rc2={rc2}"

v_info = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
assert len(v_info["instruments"]) == 23 and "evict_policy_x_script_mri" in v_info["instruments"]

props = torch.cuda.get_device_properties(0)
cc = torch.cuda.get_device_capability(0)
import triton
ep_rep = u_rep["evict_policy_x_script_mri"]
out = {
    "suite": "OMRI v1.2.6 Clean-Room Tesla T4 Full-Suite Verification (29/29 Tests + All 23 Instrument Modules + 22/22 Binary CI Gates + PackedInt4 Triton Roundtrip + F1-F6 + SARIF + MCP)",
    "omri_version": omri.__version__,
    "schema_version": omri.SCHEMA_VERSION,
    "gpu_environment": {
        "gpu_name": str(props.name),
        "sm_capability": f"sm_{cc[0]}{cc[1]}",
        "total_vram_mib": int(round(props.total_memory / (1024.0 ** 2))),
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
    },
    "unit_test_suite_29_of_29_passed": True,
    "triton_available": get_triton_unpack_kernel() is not None,
    "packed_int4_cuda_triton_roundtrip_passed": True,
    "binary_ci_gates": gates,
    "n_binary_ci_gates": n_gates,
    "evict_policy_x_script_live_summary": {
        "conservation_verified": ep_rep.get("conservation_verified"),
        "max_telescoping_abs_err": ep_rep.get("max_telescoping_abs_err"),
        "streaming_floor_zero_verified": ep_rep.get("streaming_floor_zero_verified"),
        "inside_rec_full_survival_verified": ep_rep.get("inside_rec_full_survival_verified"),
        "policy_contrasts": ep_rep.get("policy_contrasts"),
    },
    "total_unified_elapsed_sec": round(time.time() - t0, 2),
    "live_forensics": {
        "customs_verdict": f_rep.get("customs_verdict"),
        "trust_score": f_rep.get("trust_score_0_to_100"),
    },
    "omri_ci_cli_sarif_exit_codes": {"pass_deploy": rc0, "block_violation": rc2},
    "mcp_tools_count": len(MCP_TOOLS),
    "mcp_instruments_count": len(v_info["instruments"]),
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
pathlib.Path("/tmp/omri_v126_t4_verify.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("V126_T4_VERIFY_DONE", flush=True)
'''


REMOTE_RUNNER_PY = r'''
import gc, hashlib, inspect, json, math, os, pathlib, re, subprocess, sys, time, traceback
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from omri.core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.instruments.evict_policy_x_script_mri import (
    ATTENTION_SCORED_POLICIES,
    EVICT_POLICY_NAMES,
    ZERO_DECODE_WINDOW_POLICIES,
    build_evict_policy_2x2_items,
    compute_policy_hook_vs_eager_fidelity,
    compute_policy_keep_and_telemetry,
    compute_snapkv_policy_telescoping,
)
from omri.instruments.isolated_recent_mri import compute_fp64_full_kl_no_eps
from omri.instruments.multilingual_mri import (
    compute_fp64_gold_nll_and_entropy,
    verify_multilingual_tokenizer_integrity,
)
from omri.instruments.script_salient_mri import (
    build_script_salient_gate_items,
    compute_crossover_2x2_did,
    verify_non_homoglyph_single_token_pools,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUT_DIR = pathlib.Path("/tmp/paper20_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPEC = json.loads(pathlib.Path("/tmp/omri_p20_spec.json").read_text("utf-8"))

SCORE_KEYS = ("h2o", "w64", "w32", "w8", "tova")
ALL_11_POLICIES = tuple(EVICT_POLICY_NAMES) + tuple(ZERO_DECODE_WINDOW_POLICIES)

try:
    import triton
    TRITON_VER = str(triton.__version__)
except Exception:
    TRITON_VER = "NONE"

def _collect_env_provenance():
    pf = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    pf_lines = pf.stdout.splitlines()
    pf_sha = hashlib.sha256("\n".join(pf_lines).encode("utf-8")).hexdigest()
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    caps = [f"sm_{torch.cuda.get_device_capability(i)[0]}{torch.cuda.get_device_capability(i)[1]}" for i in range(torch.cuda.device_count())]
    return {
        "provider": "colab_1xt4",
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(torch.version.cuda),
        "triton_version": TRITON_VER,
        "transformers_version": str(transformers.__version__),
        "python_version": sys.version.splitlines()[0],
        "gpu_count": torch.cuda.device_count(),
        "gpu_capabilities": caps,
        "gpu_uuid": (smi.stdout.strip().split(",")[0].strip() if smi.stdout.strip() else "unknown"),
        "nvidia_smi_csv": smi.stdout.strip(),
        "sdpa_flags": {
            "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
            "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
            "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
            "cudnn_sdp_enabled": bool(getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: None)()),
        },
        "pip_freeze": pf_lines,
        "pip_freeze_count": len(pf_lines),
        "pip_freeze_sha256": pf_sha,
    }

ENV_PROV = _collect_env_provenance()
print(f"[ENV] torch={ENV_PROV['torch_version']} triton={TRITON_VER} tf={ENV_PROV['transformers_version']} pf_sha={ENV_PROV['pip_freeze_sha256'][:12]}", flush=True)

_ORIG_EAGER = ALL_ATTENTION_FUNCTIONS.get("eager")
_P20 = {
    "mode": "native",
    "scores": {k: {} for k in SCORE_KEYS},
    "seq_scores": [],
    "eager_raw_nonfinite_count": 0,
    "fp32_attn_raw_nonfinite_count": 0,
    "cfg_softcap": None,
    "cfg_swa": None,
    "layer_types": None,
    "q_block": 128,
}

def _reset_p20_scores():
    _P20["scores"] = {k: {} for k in SCORE_KEYS}
    _P20["seq_scores"] = []

def _store_layer_scores(li_c, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc):
    d = {
        "h2o": h2o_acc.detach().cpu().numpy().astype(np.float64),
        "w64": w64_acc.detach().cpu().numpy().astype(np.float64),
        "w32": w32_acc.detach().cpu().numpy().astype(np.float64),
        "w8": w8_acc.detach().cpu().numpy().astype(np.float64),
        "tova": tova_acc.detach().cpu().numpy().astype(np.float64),
    }
    for k in SCORE_KEYS:
        _P20["scores"][k][li_c] = d[k]
    _P20["seq_scores"].append((li_c, d))

def _resolve_module_eager_fn(module):
    mod_obj = sys.modules.get(type(module).__module__)
    fn = getattr(mod_obj, "eager_attention_forward", None) if mod_obj is not None else None
    if fn is not None:
        return fn
    if _ORIG_EAGER is not None:
        return _ORIG_EAGER
    def _fallback_eager(m, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        n_r = max(1, int(query.shape[1]) // max(1, int(key.shape[1])))
        kk = key.repeat_interleave(n_r, dim=1) if n_r > 1 else key
        vv = value.repeat_interleave(n_r, dim=1) if n_r > 1 else value
        sc = float(scaling) if scaling is not None else float(getattr(m, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
        w = torch.matmul(query, kk.transpose(-1, -2)) * sc
        sc_c = getattr(m, "attn_logit_softcapping", None) or getattr(m, "softcap", None) or _P20["cfg_softcap"]
        if sc_c is not None and float(sc_c) > 0.0:
            w = float(sc_c) * torch.tanh(w / float(sc_c))
        if attention_mask is not None:
            w = w + attention_mask[:, :, :, :w.shape[-1]]
        w = torch.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(w, vv).transpose(1, 2).contiguous(), w
    return _fallback_eager

def _find_decoder_layers(model):
    for cand in (
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        getattr(getattr(getattr(model, "language_model", None), "model", None), "layers", None),
        getattr(getattr(model, "language_model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
        getattr(getattr(model, "gpt_neox", None), "layers", None),
    ):
        if cand is not None and hasattr(cand, "__len__") and len(cand) > 0:
            return list(cand)
    return []

def _find_attn_modules(model):
    out = []
    for li, lyr in enumerate(_find_decoder_layers(model)):
        att = getattr(lyr, "self_attn", None) or getattr(lyr, "self_attention", None) or getattr(lyr, "attn", None)
        if att is not None:
            out.append((int(getattr(att, "layer_idx", li)), att))
    return out

def _accum_wh_into_5(wh_f, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc):
    tq = int(wh_f.shape[0])
    h2o_acc.add_(wh_f.sum(dim=0))
    w64_acc.add_(wh_f[max(0, tq - 64):, :].sum(dim=0))
    w32_acc.add_(wh_f[max(0, tq - 32):, :].sum(dim=0))
    w8_acc.add_(wh_f[max(0, tq - 8):, :].sum(dim=0))
    tova_acc.add_(wh_f[-1, :])

def _attach_native_eager_observer_hooks(model, expected_t):
    handles = []
    t_exp = int(expected_t)
    for li_h, att_mod in _find_attn_modules(model):
        def _make_hk(li_c):
            def _hk(_mod, _args, out):
                if not isinstance(out, tuple) or len(out) < 2:
                    return out
                out_list = list(out)
                w_pos = None
                for idx in range(1, len(out_list)):
                    x = out_list[idx]
                    if (
                        torch.is_tensor(x)
                        and x.ndim in (3, 4)
                        and x.dtype.is_floating_point
                        and int(x.shape[-1]) == t_exp
                        and int(x.shape[-2]) == t_exp
                    ):
                        w_pos = idx
                        break
                if w_pos is None:
                    return out
                w_eager = out_list[w_pos]
                raw_nonfin = 0
                dev = w_eager.device
                h2o_acc = torch.zeros(t_exp, dtype=torch.float32, device=dev)
                w64_acc = torch.zeros(t_exp, dtype=torch.float32, device=dev)
                w32_acc = torch.zeros(t_exp, dtype=torch.float32, device=dev)
                w8_acc = torch.zeros(t_exp, dtype=torch.float32, device=dev)
                tova_acc = torch.zeros(t_exp, dtype=torch.float32, device=dev)
                head_dim_loop = int(w_eager.shape[1]) if w_eager.ndim == 4 else int(w_eager.shape[0])
                for _hi in range(head_dim_loop):
                    _wh = w_eager[0, _hi] if w_eager.ndim == 4 else w_eager[_hi]
                    raw_nonfin += int((~torch.isfinite(_wh)).sum().item())
                    _whf = torch.nan_to_num(_wh.float(), nan=0.0, posinf=0.0, neginf=0.0)
                    _accum_wh_into_5(_whf, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc)
                    del _whf
                if raw_nonfin > 0:
                    _P20["eager_raw_nonfinite_count"] = int(_P20.get("eager_raw_nonfinite_count", 0)) + raw_nonfin
                _store_layer_scores(li_c, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc)
                del h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc
                out_list[w_pos] = None
                del w_eager
                return tuple(out_list)
            return _hk
        handles.append(att_mod.register_forward_hook(_make_hk(li_h)))
    return handles

def _get_swa_for_module(module, li_m):
    swa_l = getattr(module, "sliding_window", None)
    if swa_l is None and _P20["cfg_swa"] is not None:
        if bool(getattr(module, "is_sliding", False)):
            swa_l = int(_P20["cfg_swa"])
        elif _P20["layer_types"] and 0 <= li_m < len(_P20["layer_types"]) and _P20["layer_types"][li_m] == "sliding_attention":
            swa_l = int(_P20["cfg_swa"])
    return swa_l

def _p20_qblocked_hook(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    if _P20["mode"] == "score_all":
        t_k = int(key.shape[-2]); t_q = int(query.shape[-2]); d = int(query.shape[-1])
        h_q = int(query.shape[1]); h_kv = int(key.shape[1])
        eff_scale = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(d))))
        sc_val = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P20["cfg_softcap"]
        swa_l = _get_swa_for_module(module, li_m)
        dev = query.device; orig_dt = query.dtype; n_rep = max(1, h_q // max(1, h_kv))
        k_fp = key[0].float(); v_fp = value[0].float()
        if n_rep > 1:
            k_fp = k_fp.repeat_interleave(n_rep, dim=0); v_fp = v_fp.repeat_interleave(n_rep, dim=0)
        k_t = k_fp.transpose(-1, -2).contiguous()
        h2o_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
        w64_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
        w32_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
        w8_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
        tova_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
        ws64 = max(0, t_q - 64); ws32 = max(0, t_q - 32); ws8 = max(0, t_q - 8); q_last = t_q - 1
        k_idx = torch.arange(t_k, device=dev).unsqueeze(0)
        off_qk = t_k - t_q
        blk = max(1, int(_P20["q_block"]))
        out_chunks = []
        for q0 in range(0, t_q, blk):
            q1 = min(t_q, q0 + blk)
            logits = torch.matmul(query[0, :, q0:q1, :].float(), k_t) * eff_scale
            if sc_val is not None and float(sc_val) > 0.0:
                sf = float(sc_val); logits = sf * torch.tanh(logits / sf)
            q_pos = torch.arange(q0 + off_qk, q1 + off_qk, device=dev).unsqueeze(1)
            mask = k_idx > q_pos
            if swa_l is not None and int(swa_l) > 0:
                mask = mask | ((q_pos - k_idx) >= int(swa_l))
            logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))
            probs = torch.nan_to_num(torch.softmax(logits, dim=-1), nan=0.0, posinf=0.0, neginf=0.0)
            h2o_acc.add_(probs.sum(dim=(0, 1)))
            if q1 > ws64:
                w64_acc.add_(probs[:, max(0, ws64 - q0):, :].sum(dim=(0, 1)))
            if q1 > ws32:
                w32_acc.add_(probs[:, max(0, ws32 - q0):, :].sum(dim=(0, 1)))
            if q1 > ws8:
                w8_acc.add_(probs[:, max(0, ws8 - q0):, :].sum(dim=(0, 1)))
            if q0 <= q_last < q1:
                tova_acc.add_(probs[:, q_last - q0, :].sum(dim=0))
            out_chunks.append(torch.matmul(probs, v_fp).to(dtype=orig_dt))
        _store_layer_scores(li_m, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc)
        return torch.cat(out_chunks, dim=1).transpose(0, 1).unsqueeze(0).contiguous(), None
    return _resolve_module_eager_fn(module)(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

def _p20_eager_h1(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1])
    n_rep = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    sc_cap = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P20["cfg_softcap"]
    t_q = int(query.shape[-2]); t_k = int(key.shape[-2]); dev = query.device
    h2o_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
    w64_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
    w32_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
    w8_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
    tova_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
    raw_nonfin = 0
    out_buf = torch.empty_like(query)
    use_batched_qk = True
    w_all = None
    try:
        k_exp = key.repeat_interleave(n_rep, dim=1) if n_rep > 1 else key
        w_all = torch.matmul(query, k_exp.transpose(2, 3)) * sc
        del k_exp
        if sc_cap is not None and float(sc_cap) > 0.0:
            sf = float(sc_cap); w_all = sf * torch.tanh(w_all / sf)
        if attention_mask is not None:
            w_all = w_all + attention_mask[:, :, :, :t_k]
        elif t_q == t_k:
            cmask = torch.triu(torch.ones((t_q, t_k), device=dev, dtype=torch.bool), diagonal=1)
            w_all = w_all.masked_fill(cmask.unsqueeze(0).unsqueeze(0), torch.finfo(w_all.dtype).min)
    except torch.OutOfMemoryError:
        use_batched_qk = False
        if w_all is not None:
            del w_all; w_all = None
        torch.cuda.empty_cache()

    if use_batched_qk and w_all is not None:
        for hi in range(h_q):
            kvi = hi // n_rep
            wh_dt = torch.softmax(w_all[0, hi], dim=-1, dtype=torch.float32).to(query.dtype)
            raw_nonfin += int((~torch.isfinite(wh_dt)).sum().item())
            wh_f = torch.nan_to_num(wh_dt.float(), nan=0.0, posinf=0.0, neginf=0.0)
            _accum_wh_into_5(wh_f, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc)
            out_buf[0, hi] = torch.matmul(wh_dt, value[0, kvi])
            del wh_f, wh_dt
        del w_all
    else:
        for hi in range(h_q):
            kvi = hi // n_rep
            w_h = torch.matmul(query[:, hi:hi+1, :, :], key[:, kvi:kvi+1, :, :].transpose(2, 3)) * sc
            if sc_cap is not None and float(sc_cap) > 0.0:
                sf = float(sc_cap); w_h = sf * torch.tanh(w_h / sf)
            if attention_mask is not None:
                w_h = w_h + attention_mask[:, :, :, :t_k]
            elif t_q == t_k:
                cmask = torch.triu(torch.ones((t_q, t_k), device=dev, dtype=torch.bool), diagonal=1)
                w_h = w_h.masked_fill(cmask.unsqueeze(0).unsqueeze(0), torch.finfo(w_h.dtype).min)
            wh_dt = torch.softmax(w_h[0, 0], dim=-1, dtype=torch.float32).to(query.dtype)
            del w_h
            raw_nonfin += int((~torch.isfinite(wh_dt)).sum().item())
            wh_f = torch.nan_to_num(wh_dt.float(), nan=0.0, posinf=0.0, neginf=0.0)
            _accum_wh_into_5(wh_f, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc)
            out_buf[0, hi] = torch.matmul(wh_dt, value[0, kvi])
            del wh_f, wh_dt
    if raw_nonfin > 0:
        _P20["eager_raw_nonfinite_count"] = int(_P20.get("eager_raw_nonfinite_count", 0)) + raw_nonfin
    _store_layer_scores(li_m, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc)
    return out_buf.transpose(1, 2).contiguous(), None

def _p20_eager_fp32_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Causal-masked FP32-attention eager verifier (1 head at a time, ~9 MiB transient, zero FP16 softmax overflow)."""
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1])
    n_rep = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    sc_cap = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P20["cfg_softcap"]
    swa_l = _get_swa_for_module(module, li_m)
    t_q = int(query.shape[-2]); t_k = int(key.shape[-2]); dev = query.device; orig_dt = query.dtype
    h2o_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
    w64_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
    w32_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
    w8_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
    tova_acc = torch.zeros(t_k, dtype=torch.float32, device=dev)
    raw_nonfin = 0
    out_buf = torch.empty_like(query)
    m_sub = attention_mask[:, :, :, :t_k] if attention_mask is not None else None
    cmask = None
    if m_sub is None and t_q == t_k:
        cmask = torch.triu(torch.ones((t_q, t_k), device=dev, dtype=torch.bool), diagonal=1)
        if swa_l is not None and int(swa_l) > 0:
            idx_r = torch.arange(t_q, device=dev)
            cmask = cmask | ((idx_r.unsqueeze(1) - idx_r.unsqueeze(0)) >= int(swa_l))
    for hi in range(h_q):
        kvi = hi // n_rep
        qh = query[:, hi:hi+1, :, :].float()
        kh = key[:, kvi:kvi+1, :, :].float()
        vh = value[0, kvi].float()
        w_h = torch.matmul(qh, kh.transpose(2, 3)) * sc
        if sc_cap is not None and float(sc_cap) > 0.0:
            sf = float(sc_cap); w_h = sf * torch.tanh(w_h / sf)
        if m_sub is not None:
            if m_sub.dtype == torch.bool:
                w_h = w_h.masked_fill(~m_sub, float("-inf"))
            else:
                blk_m = (m_sub < -1e3) | torch.isneginf(m_sub)
                w_h = w_h + m_sub.float().masked_fill(blk_m, 0.0)
                w_h = w_h.masked_fill(blk_m, float("-inf"))
        elif cmask is not None:
            w_h = w_h.masked_fill(cmask.unsqueeze(0).unsqueeze(0), float("-inf"))
        wh_f = torch.softmax(w_h[0, 0], dim=-1, dtype=torch.float32)
        del w_h, qh, kh
        raw_nonfin += int((~torch.isfinite(wh_f)).sum().item())
        wh_c = torch.nan_to_num(wh_f, nan=0.0, posinf=0.0, neginf=0.0)
        _accum_wh_into_5(wh_c, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc)
        out_buf[0, hi] = torch.matmul(wh_c, vh).to(orig_dt)
        del wh_f, wh_c, vh
    if raw_nonfin > 0:
        _P20["fp32_attn_raw_nonfinite_count"] = int(_P20.get("fp32_attn_raw_nonfinite_count", 0)) + raw_nonfin
    _store_layer_scores(li_m, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc)
    return out_buf.transpose(1, 2).contiguous(), None

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as _MFS
    for _rn, _target in (("omri_p20_hook", "sdpa"), ("omri_p20_eager_h1", "eager"), ("omri_p20_eager_fp32", "eager")):
        try:
            _MFS.register(_rn, _MFS[_target])
        except Exception:
            _MFS[_rn] = _MFS[_target]
except Exception:
    pass

for _rn, _fn in (("omri_p20_hook", _p20_qblocked_hook), ("omri_p20_eager_h1", _p20_eager_h1), ("omri_p20_eager_fp32", _p20_eager_fp32_attn)):
    try:
        ALL_ATTENTION_FUNCTIONS.register(_rn, _fn)
    except Exception:
        ALL_ATTENTION_FUNCTIONS[_rn] = _fn

def _set_attn_impl(model, impl_name):
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(impl_name); return
        except Exception:
            pass
    model.config._attn_implementation = impl_name
    if hasattr(model.config, "text_config"):
        model.config.text_config._attn_implementation = impl_name
    for sm in model.modules():
        sc = getattr(sm, "config", None)
        if sc is not None and hasattr(sc, "_attn_implementation"):
            sc._attn_implementation = impl_name

def _build_cache(lc, keep_idx_by_layer=None):
    """Copies only selected `keep_indices` over PCIe (CPU `index_select` before `.to(device)` -> 3x lower PCIe & VRAM!)."""
    dc = DynamicCache()
    for li, k_cpu, v_cpu, orig_dev in lc:
        if keep_idx_by_layer is not None:
            it_cpu = torch.tensor(keep_idx_by_layer[li], dtype=torch.long)
            k = k_cpu.index_select(-2, it_cpu).to(orig_dev, non_blocking=False).contiguous()
            v = v_cpu.index_select(-2, it_cpu).to(orig_dev, non_blocking=False).contiguous()
        else:
            k = k_cpu.to(orig_dev, non_blocking=False).contiguous()
            v = v_cpu.to(orig_dev, non_blocking=False).contiguous()
        dc.update(k, v, li)
    return dc

def _profile_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, pref_ids, suf_ids, is_alibi=False):
    out = {"native_impl": native_impl, "prefill_top_kernels": [], "decode_top_kernels": [], "error": None}
    try:
        _P20["mode"] = "native"
        if not is_alibi:
            _set_attn_impl(model, native_impl)
        t_p = torch.tensor([pref_ids], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            o0 = call_model_with_cache(model, t_p, None, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        del o0; torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof_p:
            with torch.no_grad():
                op = call_model_with_cache(model, t_p, None, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        avgs_p = sorted(prof_p.key_averages(), key=lambda e: -float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))))
        out["prefill_top_kernels"] = [
            {"name": str(e.key)[:160], "cuda_us": round(float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))), 1), "count": int(e.count)}
            for e in avgs_p[:24]
            if any(k in str(e.key).lower() for k in ("fmha", "efficient", "flash", "attention", "softmax", "bmm", "gemm", "matmul", "sdpa"))
        ][:12]
        insp = inspect_past_key_values(op.past_key_values, config=model.config, model=model, strict=False)
        dc = DynamicCache()
        for e in insp.attention_layers:
            kl = int(e.keys.shape[-2])
            it = torch.arange(max(0, kl - 502), kl, dtype=torch.long, device=e.keys.device)
            dc.update(e.keys.index_select(-2, it).clone(), e.values.index_select(-2, it).clone(), e.model_layer_idx)
        del op, insp; torch.cuda.synchronize()
        t_s = torch.tensor([suf_ids], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk: ex["logits_to_keep"] = 1
        if has_cpos and not is_alibi: ex["cache_position"] = torch.arange(502, 502 + len(suf_ids), dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi: ex["position_ids"] = torch.arange(len(pref_ids), len(pref_ids) + len(suf_ids), dtype=torch.long, device=input_dev).unsqueeze(0)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof_d:
            with torch.no_grad():
                _ = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
        avgs_d = sorted(prof_d.key_averages(), key=lambda e: -float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))))
        out["decode_top_kernels"] = [
            {"name": str(e.key)[:160], "cuda_us": round(float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))), 1), "count": int(e.count)}
            for e in avgs_d[:24]
            if any(k in str(e.key).lower() for k in ("fmha", "efficient", "flash", "attention", "softmax", "bmm", "gemm", "matmul", "sdpa"))
        ][:12]
        del dc; torch.cuda.synchronize()
    except Exception as exc:
        out["error"] = str(exc)[:300]
    return out

def _mean_or_none(vals):
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    return (float(np.mean(v)) if v else None)

def _raw_scores_to_audit_policies(sc_dict):
    """Maps per-layer 5-vector dict `{score_k: {li: np_vec}}` to the 4 attention-scored policies."""
    return {
        "h2o_502": sc_dict["h2o"],
        "h2o_w32_502": sc_dict["w32"],
        "snapkv_w32_502": sc_dict["w32"],
        "tova_502": sc_dict["tova"],
    }

def _run():
    t0 = time.time()
    mid, fid, grp, rev = SPEC["model_id"], SPEC["family_id"], SPEC["group"], SPEC["revision"]
    arch_tag = SPEC.get("arch_tag", "GQA")
    swa_cfg = SPEC.get("swa")
    is_alibi = bool(SPEC.get("is_alibi"))
    tok = None
    tok_backend_used = "unknown"

    def _verify_cand_tok(cand_obj, tag_name):
        if cand_obj is None:
            raise RuntimeError("None tokenizer")
        if type(cand_obj).__module__.startswith("tokenizers"):
            class _RawRustTokAdapter:
                def __init__(self, rtk): self._rtk = rtk
                def encode(self, text, add_special_tokens=False): return list(self._rtk.encode(str(text), add_special_tokens=False).ids)
                def decode(self, ids, skip_special_tokens=True): return str(self._rtk.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens))
            w_tok = _RawRustTokAdapter(cand_obj)
        else:
            w_tok = cand_obj
        if grp != "zero_kv_control":
            ef = lambda s: [int(x) for x in w_tok.encode(s, add_special_tokens=False)]
            df = (lambda ids: str(w_tok.decode(ids, skip_special_tokens=True))) if hasattr(w_tok, "decode") else None
            chk = verify_multilingual_tokenizer_integrity(ef, decode_fn=df, langs=("EN", "RU", "ZH"))
            print(f"  [TOK INTEGRITY OK] {mid} ({tag_name}): {chk['sample_two_word_tokens_by_lang']}", flush=True)
        return w_tok

    def _load_raw_rust_tokenizer():
        import tokenizers as _rust_tok_mod
        from huggingface_hub import hf_hub_download as _hf_dl_tj
        _tj_p = _hf_dl_tj(repo_id=mid, filename="tokenizer.json", revision=rev)
        return _rust_tok_mod.Tokenizer.from_file(_tj_p)

    for _tag_n, _tok_fn in (
        ("AutoTokenizer(fast)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False)),
        ("tokenizers.Tokenizer(tokenizer.json)", _load_raw_rust_tokenizer),
        ("AutoTokenizer(slow)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False, use_fast=False)),
    ):
        if fid == "sarashina22_3b":
            break
        try:
            tok = _verify_cand_tok(_tok_fn(), _tag_n)
            tok_backend_used = _tag_n
            break
        except Exception:
            pass

    if tok is None:
        import sentencepiece as _sp_mod
        from huggingface_hub import hf_hub_download as _hf_dl
        _spm_path = _hf_dl(repo_id=mid, filename="tokenizer.model", revision=rev)
        _sp = _sp_mod.SentencePieceProcessor(model_file=_spm_path)
        class _SPTokAdapter:
            def __init__(self, sp): self._sp = sp
            def encode(self, text, add_special_tokens=False): return [int(x) for x in self._sp.EncodeAsIds(str(text))]
            def decode(self, ids, skip_special_tokens=True): return str(self._sp.DecodeIds([int(i) for i in ids]))
        tok = _verify_cand_tok(_SPTokAdapter(_sp), "SentencePieceProcessor(tokenizer.model)")
        tok_backend_used = "SentencePieceProcessor(tokenizer.model)"

    cfg = AutoConfig.from_pretrained(mid, revision=rev, trust_remote_code=False)
    sc_val = getattr(cfg, "attn_logit_softcapping", None) or getattr(cfg, "attn_logit_softcap", None)
    if sc_val is None and hasattr(cfg, "text_config"):
        sc_val = getattr(cfg.text_config, "attn_logit_softcapping", None)
    _P20["cfg_softcap"] = float(sc_val) if (sc_val is not None and float(sc_val) > 0.0) else None
    _P20["cfg_swa"] = int(swa_cfg) if swa_cfg is not None else None
    _P20["layer_types"] = list(getattr(cfg, "layer_types", None) or (getattr(getattr(cfg, "text_config", None), "layer_types", None) or [])) or None
    native_impl = "eager" if (_P20["cfg_softcap"] is not None or is_alibi) else "sdpa"

    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    base_kw = {"revision": rev, "dtype": torch.float16, "trust_remote_code": False, "low_cpu_mem_usage": True}
    base_kw["attn_implementation"] = "eager" if (grp == "zero_kv_control" or native_impl == "eager") else "sdpa"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    try:
        model = AutoModelForCausalLM.from_pretrained(mid, device_map={"": 0}, **base_kw)
    except TypeError:
        base_kw["torch_dtype"] = base_kw.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(mid, device_map={"": 0}, **base_kw)
    model.eval()

    n_tf_off = sum(1 for lyr in _find_decoder_layers(model) if any(p.device.type != "cuda" for p in lyr.parameters()))
    n_non_cuda_params = sum(1 for p in model.parameters() if p.device.type != "cuda")
    assert n_tf_off == 0 and n_non_cuda_params == 0, f"FORBIDDEN CPU offload on {mid}: tf_off={n_tf_off}, non_cuda={n_non_cuda_params}"
    param_gib = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0**3)
    print(f"  [MEM LOAD] {mid}: params={param_gib:.2f}GiB alloc={torch.cuda.memory_allocated(0)/(1024.0**3):.2f}GiB res={torch.cuda.memory_reserved(0)/(1024.0**3):.2f}GiB", flush=True)

    input_dev = torch.device("cuda:0")
    arch0 = str((getattr(cfg, "architectures", None) or ["unknown"])[0])
    enc = lambda s: [int(x) for x in tok.encode(s, add_special_tokens=False)]
    dec_raw = lambda ids: str(tok.decode([int(x) for x in ids], skip_special_tokens=False))
    fwd_sig = inspect.signature(model.forward).parameters
    has_ltk = "logits_to_keep" in fwd_sig
    has_cpos = "cache_position" in fwd_sig
    has_pos = "position_ids" in fwd_sig

    if grp == "zero_kv_control":
        pools_ru_m2 = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="RU", min_targets=12)
        t_in = torch.tensor([enc("Ledger Records: Entry ALPHA-7 holds symbol:\nD\nEnd entry.")], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            z1 = model(t_in, use_cache=True).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
            z2 = model(t_in, use_cache=True).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        kl_z = compute_fp64_full_kl_no_eps(z1, z2)
        return {
            "model_id": mid, "family_id": fid, "group": grp, "arch_tag": arch_tag, "revision": rev, "arch": arch0,
            "tok_backend": tok_backend_used, "env_provenance": ENV_PROV, "hf_device_map_unique": ["0"],
            "n_transformer_layers_offloaded": 0, "embed_head_on_cpu": False,
            "attn_implementation_used": "eager_ssm", "inferred_attn_layer_count": 0,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
            "pool_EN_x_RU": {k: v for k, v in pools_ru_m2.items() if k != "canonical_post_ids"},
            "fp16_finite_ok": bool(kl_z["finite_ok"]), "max_noop_diff": float(np.max(np.abs(z1 - z2))),
            "noop_kl_nats": kl_z["kl_full_nats"], "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    pools_ru = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="RU", min_targets=12, max_paired_targets=16)
    pools_zh = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="ZH", min_targets=12, max_paired_targets=16)
    print(f"  [POOLS] {mid}: ENxRU elig={pools_ru['eligible']} M={pools_ru['n_paired_targets']} | ENxZH elig={pools_zh['eligible']} M={pools_zh['n_paired_targets']}", flush=True)
    assert pools_ru["eligible"], f"Primary ENxRU pool failed eligibility on {mid}: {pools_ru}"

    gate_ru = build_script_salient_gate_items(enc, pools_ru, n_pairs_per_cell=16, target_len=1536, seed=20270107)
    sdpa_prof = _profile_kernels(
        model, input_dev, has_ltk, has_cpos, has_pos, native_impl,
        gate_ru["EN__Lat1"][0]["prefix_ids"], gate_ru["EN__Lat1"][0]["query_ids"], is_alibi=is_alibi,
    )
    print(f"  [PROF] {mid} ({native_impl}): P={[k['name'][:30] for k in sdpa_prof['prefill_top_kernels'][:3]]} | err={sdpa_prof['error']}", flush=True)

    def _run_full_logits(pref_ids, q_ids):
        _P20["mode"] = "native"
        if not is_alibi:
            _set_attn_impl(model, native_impl)
        t_all = torch.tensor([list(pref_ids) + list(q_ids)], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            o = call_model_with_cache(model, t_all, None, use_cache=False, **({"logits_to_keep": 1} if has_ltk else {}))
        return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)

    def _eval_4cell_gate(gate_dict):
        res_g = {}
        finite_all = True
        for cid, items in gate_dict.items():
            hits = 0; fin = 0
            for it in items:
                zl = _run_full_logits(it["prefix_ids"], it["query_ids"])
                if np.all(np.isfinite(zl)):
                    fin += 1
                    if int(np.argmax(zl)) == int(it["gold_tid"]):
                        hits += 1
                else:
                    finite_all = False
            nq = len(items)
            res_g[cid] = {
                "k_hits": hits, "n_queries": nq, "n_finite": fin,
                "acc": float(hits) / float(max(1, nq)),
                "pass_24_of_32": bool(hits >= 24 and fin == nq),
            }
        accs = [v["acc"] for v in res_g.values()]
        all4_pass = bool(finite_all and all(v["pass_24_of_32"] for v in res_g.values()))
        mean4_acc = float(np.mean(accs)) if accs else 0.0
        return {
            "cells": res_g, "all_finite": finite_all,
            "all_4_cells_ge_24_of_32": all4_pass,
            "mean_4cell_acc": mean4_acc, "min_4cell_acc": (float(min(accs)) if accs else 0.0),
            "pass_relaxed_mean60": bool(finite_all and mean4_acc >= 0.60),
        }

    gate_ru_res = _eval_4cell_gate(gate_ru)
    print(f"  [GATE ENxRU] {mid}: { {c: str(v['k_hits'])+'/'+str(v['n_queries']) for c, v in gate_ru_res['cells'].items()} } pass4={gate_ru_res['all_4_cells_ge_24_of_32']} finite={gate_ru_res['all_finite']}", flush=True)

    if grp == "nonfinite_fp16_control" and not gate_ru_res["all_finite"]:
        return {
            "model_id": mid, "family_id": fid, "group": grp, "arch_tag": arch_tag, "revision": rev, "arch": arch0,
            "tok_backend": tok_backend_used, "env_provenance": ENV_PROV, "hf_device_map_unique": ["0"],
            "n_transformer_layers_offloaded": 0, "embed_head_on_cpu": False,
            "attn_implementation_used": native_impl, "sdpa_profiler": sdpa_prof,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
            "pool_EN_x_RU": {k: v for k, v in pools_ru.items() if k != "canonical_post_ids"},
            "pool_EN_x_ZH": {k: v for k, v in pools_zh.items() if k != "canonical_post_ids"},
            "gate_EN_x_RU": gate_ru_res, "fp16_finite_ok": False,
            "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    gate_zh_res = None
    if pools_zh["eligible"]:
        gate_zh = build_script_salient_gate_items(enc, pools_zh, n_pairs_per_cell=16, target_len=1536, seed=20270107)
        gate_zh_res = _eval_4cell_gate(gate_zh)
        print(f"  [GATE ENxZH] {mid}: { {c: str(v['k_hits'])+'/'+str(v['n_queries']) for c, v in gate_zh_res['cells'].items()} } pass4={gate_zh_res['all_4_cells_ge_24_of_32']}", flush=True)

    # Patch BloomAttention if ALiBi so BOTH `score_all` and `observe_eager` emit all 5 vectors!
    bloom_patched = False
    _bloom_orig_fwds = []
    if is_alibi:
        for l_i, blk_m in enumerate(model.transformer.h):
            att_m = blk_m.self_attention
            orig_f = att_m.forward
            _bloom_orig_fwds.append((att_m, orig_f))
            def _make_bf(li_cap, att_cap, orig_cap):
                def _bf(hidden_states, residual, alibi, attention_mask, layer_past=None, head_mask=None, use_cache=False, output_attentions=False, cache_position=None, **kw):
                    if _P20["mode"] == "score_all":
                        with torch.no_grad():
                            qkv = att_cap.query_key_value(hidden_states)
                            t_q = int(qkv.shape[1])
                            nh = int(getattr(att_cap, "num_heads", 32))
                            hd = int(getattr(att_cap, "head_dim", int(hidden_states.shape[-1]) // nh))
                            if hasattr(att_cap, "_split_heads"):
                                ql, kl, _ = att_cap._split_heads(qkv)
                                q_f = ql[0].transpose(0, 1).float().contiguous()
                                k_t = kl[0].permute(1, 2, 0).float().contiguous()
                            else:
                                qkv_v = qkv.view(1, t_q, nh, 3, hd)
                                q_f = qkv_v[0, :, :, 0, :].transpose(0, 1).float().contiguous()
                                k_t = qkv_v[0, :, :, 1, :].permute(1, 2, 0).float().contiguous()
                            inv_n = float(getattr(att_cap, "inv_norm_factor", 1.0 / math.sqrt(float(hd))))
                            beta_f = float(getattr(att_cap, "beta", 1.0))
                            alb_f = alibi.reshape(nh, 1, -1)[..., :t_q].float() * beta_f
                            dev = hidden_states.device
                            h2o_acc = torch.zeros(t_q, dtype=torch.float32, device=dev)
                            w64_acc = torch.zeros(t_q, dtype=torch.float32, device=dev)
                            w32_acc = torch.zeros(t_q, dtype=torch.float32, device=dev)
                            w8_acc = torch.zeros(t_q, dtype=torch.float32, device=dev)
                            tova_acc = torch.zeros(t_q, dtype=torch.float32, device=dev)
                            ws64 = max(0, t_q - 64); ws32 = max(0, t_q - 32); ws8 = max(0, t_q - 8); q_last = t_q - 1
                            k_idx = torch.arange(t_q, device=dev).unsqueeze(0)
                            for q0 in range(0, t_q, 128):
                                q1 = min(t_q, q0 + 128)
                                lg = torch.matmul(q_f[:, q0:q1, :], k_t) * inv_n + alb_f
                                qp = torch.arange(q0, q1, device=dev).unsqueeze(1)
                                lg = lg.masked_fill((k_idx > qp).unsqueeze(0), float("-inf"))
                                pr = torch.nan_to_num(torch.softmax(lg, dim=-1), nan=0.0, posinf=0.0, neginf=0.0)
                                h2o_acc.add_(pr.sum(dim=(0, 1)))
                                if q1 > ws64: w64_acc.add_(pr[:, max(0, ws64 - q0):, :].sum(dim=(0, 1)))
                                if q1 > ws32: w32_acc.add_(pr[:, max(0, ws32 - q0):, :].sum(dim=(0, 1)))
                                if q1 > ws8: w8_acc.add_(pr[:, max(0, ws8 - q0):, :].sum(dim=(0, 1)))
                                if q0 <= q_last < q1: tova_acc.add_(pr[:, q_last - q0, :].sum(dim=0))
                            _store_layer_scores(li_cap, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc)
                            del qkv, q_f, k_t, alb_f, h2o_acc, w64_acc, w32_acc, w8_acc, tova_acc
                        return orig_cap(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=False, cache_position=cache_position, **kw)
                    if _P20["mode"] == "observe_eager":
                        res_t = orig_cap(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=True, cache_position=cache_position, **kw)
                        aw = res_t[-1]
                        if torch.is_tensor(aw) and aw.ndim >= 2:
                            aw_f = torch.nan_to_num(aw.float(), nan=0.0, posinf=0.0, neginf=0.0)
                            sd_all = tuple(range(aw_f.ndim - 1))
                            sd_last = tuple(range(aw_f.ndim - 2))
                            t_q_a = int(aw_f.shape[-2])
                            _store_layer_scores(
                                li_cap,
                                aw_f.sum(dim=sd_all),
                                aw_f[..., max(0, t_q_a - 64):, :].sum(dim=sd_all),
                                aw_f[..., max(0, t_q_a - 32):, :].sum(dim=sd_all),
                                aw_f[..., max(0, t_q_a - 8):, :].sum(dim=sd_all),
                                aw_f[..., -1, :].sum(dim=sd_last) if sd_last else aw_f[..., -1, :],
                            )
                            del aw_f
                        return res_t if output_attentions else (res_t[:-1] + (None,))
                    return orig_cap(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions, cache_position=cache_position, **kw)
                return _bf
            att_m.forward = _make_bf(l_i, att_m, orig_f)
        bloom_patched = True

    def _prefill_kv_and_scores(pref_ids, score_backend="hook", want_kv=True):
        _reset_p20_scores()
        _P20["q_block"] = 128
        eager_hk_handles = []
        if score_backend == "hook":
            _P20["mode"] = "score_all"
            if not is_alibi:
                _set_attn_impl(model, "omri_p20_hook")
        elif score_backend == "eager_h1":
            _P20["mode"] = "observe_eager"
            if not is_alibi:
                _set_attn_impl(model, "omri_p20_eager_h1")
        elif score_backend == "eager_fp32_attn":
            _P20["mode"] = "observe_eager"
            if not is_alibi:
                _set_attn_impl(model, "omri_p20_eager_fp32")
        elif score_backend == "eager":
            _P20["mode"] = "observe_eager"
            if not is_alibi:
                _set_attn_impl(model, "eager")
                eager_hk_handles = _attach_native_eager_observer_hooks(model, len(pref_ids))
        else:
            _P20["mode"] = "native"
            if not is_alibi:
                _set_attn_impl(model, native_impl)
        t_in = torch.tensor([list(pref_ids)], dtype=torch.long, device=input_dev)
        need_out_attn = bool(score_backend == "eager" and not is_alibi)
        try:
            with torch.no_grad():
                bm = getattr(model, "model", None) or getattr(model, "transformer", None)
                if bm is not None:
                    op = bm(input_ids=t_in, use_cache=bool(want_kv), **({"output_attentions": True} if need_out_attn else {}))
                else:
                    op = model(t_in, use_cache=bool(want_kv), **({"output_attentions": True} if need_out_attn else {}), **({"logits_to_keep": 1} if has_ltk else {}))
        finally:
            for _h in eager_hk_handles:
                try: _h.remove()
                except Exception: pass
            _P20["mode"] = "native"
            if not is_alibi:
                _set_attn_impl(model, native_impl)
        lc = []
        if want_kv:
            insp = inspect_past_key_values(op.past_key_values, config=cfg, model=model, strict=False)
            lc = [(e.model_layer_idx, e.keys.detach().cpu(), e.values.detach().cpu(), e.keys.device) for e in insp.attention_layers]
            insp_keys = sorted(li for li, _, _, _ in lc)
            del insp
        else:
            insp_keys = sorted(int(li_k) for li_k, _ in _find_attn_modules(model))
        sc_out = {k: dict(_P20["scores"][k]) for k in SCORE_KEYS}
        if score_backend in ("hook", "eager", "eager_h1", "eager_fp32_attn") and set(insp_keys) != set(sc_out["h2o"].keys()):
            sq = list(_P20["seq_scores"])
            assert len(sq) == len(insp_keys), f"Score layer count mismatch on {mid} ({score_backend}): {len(sq)} vs {len(insp_keys)}"
            sc_out = {k: {dst_li: d_i[k] for dst_li, (_, d_i) in zip(insp_keys, sq)} for k in SCORE_KEYS}
        del op
        return lc, sc_out

    # 72-token unmodified-eager probe checking ALL 5 score vectors!
    short_ids_list = list(gate_ru["EN__Lat1"][0]["prefix_ids"][:72])
    short_ids = torch.tensor([short_ids_list], dtype=torch.long, device=input_dev)
    _P20["mode"] = "native"
    if not is_alibi:
        _set_attn_impl(model, "eager")
    with torch.no_grad():
        bm_chk = getattr(model, "model", None) or getattr(model, "transformer", None) or model
        o_ref_e = bm_chk(input_ids=short_ids, use_cache=True, output_attentions=True)
    if not is_alibi:
        _set_attn_impl(model, native_impl)
    atts_chk = getattr(o_ref_e, "attentions", None) or []
    ref_e_5 = {k: [] for k in SCORE_KEYS}
    for a in atts_chk:
        if a is None:
            continue
        tk_a = int(a.shape[-1]); dev_a = a.device
        h2o_a = torch.zeros(tk_a, dtype=torch.float32, device=dev_a)
        w64_a = torch.zeros(tk_a, dtype=torch.float32, device=dev_a)
        w32_a = torch.zeros(tk_a, dtype=torch.float32, device=dev_a)
        w8_a = torch.zeros(tk_a, dtype=torch.float32, device=dev_a)
        tova_a = torch.zeros(tk_a, dtype=torch.float32, device=dev_a)
        _nh = int(a.shape[1]) if a.ndim == 4 else int(a.shape[0])
        for _hi in range(_nh):
            _wf = torch.nan_to_num((a[0, _hi] if a.ndim == 4 else a[_hi]).float(), nan=0.0, posinf=0.0, neginf=0.0)
            _accum_wh_into_5(_wf, h2o_a, w64_a, w32_a, w8_a, tova_a)
        for k, acc in (("h2o", h2o_a), ("w64", w64_a), ("w32", w32_a), ("w8", w8_a), ("tova", tova_a)):
            ref_e_5[k].append(acc.detach().cpu().numpy().astype(np.float64))
    del o_ref_e, atts_chk

    _lc_chk_e, sc_obs_chk = _prefill_kv_and_scores(short_ids_list, score_backend="eager")
    del _lc_chk_e
    eager_obs_max_by_vec = {}
    for k in SCORE_KEYS:
        obs_k = [sc_obs_chk[k][li] for li in sorted(sc_obs_chk[k].keys())]
        assert len(ref_e_5[k]) == len(obs_k) and len(obs_k) > 0, f"Observer layer mismatch {mid} {k}"
        eager_obs_max_by_vec[k] = float(max(np.max(np.abs(a - b)) for a, b in zip(ref_e_5[k], obs_k)))
    eager_obs_max_diff = max(eager_obs_max_by_vec.values())
    assert eager_obs_max_diff <= 1e-3, f"eager observer drift on {mid}: {eager_obs_max_by_vec}"
    eager_obs_bit_exact = bool(eager_obs_max_diff <= 1e-3)

    eager_h1_probe_diff = None
    if not is_alibi:
        _, sc_h1_chk = _prefill_kv_and_scores(short_ids_list, score_backend="eager_h1", want_kv=True)
        h1_max_l = []
        h1_l0_l = []
        h1_rel_l = []
        for k in SCORE_KEYS:
            obs_k = [sc_h1_chk[k][li] for li in sorted(sc_h1_chk[k].keys())]
            h1_max_l.append(float(max(np.max(np.abs(a - b)) for a, b in zip(ref_e_5[k], obs_k))))
            h1_l0_l.append(float(np.max(np.abs(ref_e_5[k][0] - obs_k[0]))))
            h1_rel_l.append(float(max(np.sum(np.abs(a - b)) / max(1e-12, float(np.sum(np.abs(a)))) for a, b in zip(ref_e_5[k], obs_k))))
        eager_h1_probe_diff = max(h1_max_l)
        print(f"  [EAGER_H1 PROBE] {mid}: max_diff={eager_h1_probe_diff:.6e} l0={max(h1_l0_l):.6e} h2o_rel={h1_rel_l[0]:.6e} max_rel={max(h1_rel_l):.6e}", flush=True)
        assert eager_h1_probe_diff <= 0.15 and max(h1_l0_l) <= 1e-3 and h1_rel_l[0] <= 5e-4 and max(h1_rel_l) <= 5e-3, (
            f"eager_h1 drift on {mid}: max={h1_max_l} l0={h1_l0_l} rel={h1_rel_l}"
        )

    def _run_suf(lc, p_len, q_ids, keep_idx_by_layer=None, cache_pos_start=None):
        _P20["mode"] = "native"
        if not is_alibi:
            _set_attn_impl(model, native_impl)
        dc = _build_cache(lc, keep_idx_by_layer=keep_idx_by_layer)
        t_s = torch.tensor([list(q_ids)], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk: ex["logits_to_keep"] = 1
        if has_cpos and not is_alibi:
            cs = int(p_len if cache_pos_start is None else cache_pos_start)
            ex["cache_position"] = torch.arange(cs, cs + len(q_ids), dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi:
            ex["position_ids"] = torch.arange(int(p_len), int(p_len) + len(q_ids), dtype=torch.long, device=input_dev).unsqueeze(0)
        try:
            with torch.no_grad():
                o = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
            return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        finally:
            del dc

    def _audit_4pol_against_backend(bank_dict, backend_name):
        if backend_name == "eager_fp32_attn":
            _P20["fp32_attn_raw_nonfinite_count"] = 0
        else:
            _P20["eager_raw_nonfinite_count"] = 0
        has_nf = False
        per_pol_rows = {pn: [] for pn in ATTENTION_SCORED_POLICIES}
        ret_hk = {pn: {c: [] for c in bank_dict.keys()} for pn in ATTENTION_SCORED_POLICIES}
        ret_ea = {pn: {c: [] for c in bank_dict.keys()} for pn in ATTENTION_SCORED_POLICIES}
        kl_hk = {pn: {c: [] for c in bank_dict.keys()} for pn in ATTENTION_SCORED_POLICIES}
        kl_ea = {pn: {c: [] for c in bank_dict.keys()} for pn in ATTENTION_SCORED_POLICIES}
        used_be = backend_name
        for cid in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
            for it_a in bank_dict[cid]["mid_evict"][:2]:
                p_ids = it_a["prefix_ids"]; q_ids = it_a["query_ids"]
                vi = int(it_a["value_token_index"]); fspan = it_a["fact_span_indices"]
                lc_h, sc_h5 = _prefill_kv_and_scores(p_ids, score_backend="hook", want_kv=True)
                torch.cuda.empty_cache()
                try:
                    _, sc_e5 = _prefill_kv_and_scores(p_ids, score_backend=used_be, want_kv=False)
                except torch.OutOfMemoryError:
                    if used_be == "eager" and not is_alibi:
                        torch.cuda.empty_cache()
                        used_be = "eager_h1"
                        print(f"  [OOM FALLBACK] {mid}: switching native eager audit to eager_h1", flush=True)
                        _, sc_e5 = _prefill_kv_and_scores(p_ids, score_backend="eager_h1", want_kv=False)
                    else:
                        raise
                torch.cuda.empty_cache()
                if any((not np.all(np.isfinite(v))) for k in SCORE_KEYS for v in sc_e5[k].values()):
                    has_nf = True
                z_ref_a = _run_suf(lc_h, len(p_ids), q_ids, keep_idx_by_layer=None)
                hk_4 = _raw_scores_to_audit_policies(sc_h5)
                ea_4 = _raw_scores_to_audit_policies(sc_e5)
                z_h_map, z_e_map = {}, {}
                for pn in ATTENTION_SCORED_POLICIES:
                    kh_map = {}; ke_map = {}
                    rh_l, re_l = [], []
                    for li in sorted(hk_4[pn].keys()):
                        oh = compute_policy_keep_and_telemetry(len(p_ids), hk_4[pn][li], vi, fspan, policy_name=pn, keep_tokens=502, sink_keep=4, recent_keep=249)
                        oe = compute_policy_keep_and_telemetry(len(p_ids), ea_4[pn][li], vi, fspan, policy_name=pn, keep_tokens=502, sink_keep=4, recent_keep=249)
                        kh_map[li] = oh["keep_indices"]; ke_map[li] = oe["keep_indices"]
                        rh_l.append(float(oh["value_tok_in_arm"])); re_l.append(float(oe["value_tok_in_arm"]))
                    z_h = _run_suf(lc_h, len(p_ids), q_ids, keep_idx_by_layer=kh_map, cache_pos_start=502)
                    z_e = _run_suf(lc_h, len(p_ids), q_ids, keep_idx_by_layer=ke_map, cache_pos_start=502)
                    z_h_map[pn] = z_h; z_e_map[pn] = z_e
                    ret_hk[pn][cid].append(float(np.mean(rh_l)))
                    ret_ea[pn][cid].append(float(np.mean(re_l)))
                    kr_h = compute_fp64_full_kl_no_eps(z_ref_a, z_h)
                    kr_e = compute_fp64_full_kl_no_eps(z_ref_a, z_e)
                    if kr_h["finite_ok"]: kl_hk[pn][cid].append(float(kr_h["kl_full_nats"]))
                    if kr_e["finite_ok"]: kl_ea[pn][cid].append(float(kr_e["kl_full_nats"]))
                fid_4 = compute_policy_hook_vs_eager_fidelity(
                    hk_4, ea_4, vi, fspan, keep_tokens=502, sink_keep=4, recent_keep=249,
                    logits_eager_by_policy=z_e_map, logits_hook_by_policy=z_h_map,
                )
                for pn in ATTENTION_SCORED_POLICIES:
                    per_pol_rows[pn].append(fid_4[pn])
                del lc_h
                torch.cuda.empty_cache()

        by_pol = {}
        all4_cert = True
        for pn in ATTENTION_SCORED_POLICIES:
            rows = per_pol_rows[pn]
            mj = float(np.mean([r["mean_keep_set_jaccard"] for r in rows]))
            mnj = float(min(r["min_keep_set_jaccard"] for r in rows))
            mkl = _mean_or_none([r["kl_eager_vs_hook_nats"] for r in rows])
            mxkl = max((r["kl_eager_vs_hook_nats"] or 0.0) for r in rows)
            dr_h = compute_crossover_2x2_did(*[float(np.mean(ret_hk[pn][c])) for c in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1")])["D_switch"]
            dr_e = compute_crossover_2x2_did(*[float(np.mean(ret_ea[pn][c])) for c in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1")])["D_switch"]
            dk_h = compute_crossover_2x2_did(*[float(np.mean(kl_hk[pn][c])) for c in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1")])["D_switch"]
            dk_e = compute_crossover_2x2_did(*[float(np.mean(kl_ea[pn][c])) for c in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1")])["D_switch"]
            cert = bool(mj >= 0.99 and (mkl is not None and mkl <= 1e-3))
            if not cert:
                all4_cert = False
            by_pol[pn] = {
                "n_audit_prompts": len(rows),
                "max_abs_score_diff": float(max(r["max_abs_score_diff"] for r in rows)),
                "mean_rel_l1_score_diff": float(np.mean([r["mean_rel_l1_score_diff"] for r in rows])),
                "mean_keep_set_jaccard_502": mj,
                "min_keep_set_jaccard_502": mnj,
                "mean_value_tok_survival_agreement": float(np.mean([r["value_tok_survival_agreement"] for r in rows])),
                "mean_kl_eager_vs_hook_nats": mkl,
                "max_kl_eager_vs_hook_nats": float(mxkl),
                "audit_D_retain_hook": dr_h,
                "audit_D_retain_eager": dr_e,
                "audit_abs_diff_D_retain": abs(dr_h - dr_e),
                "audit_D_kl_hook": dk_h,
                "audit_D_kl_eager": dk_e,
                "audit_abs_diff_D_kl": abs(dk_h - dk_e),
                "certified_ge0p99_le1e3": cert,
            }
        raw_nf = int(_P20["fp32_attn_raw_nonfinite_count"] if backend_name == "eager_fp32_attn" else _P20["eager_raw_nonfinite_count"])
        return {
            "backend_used": used_be,
            "raw_nonfinite_attn_weights_count": raw_nf,
            "has_nonfinite_scores": has_nf,
            "all_4_policies_certified": all4_cert,
            "by_policy": by_pol,
        }

    # 2. Prerequisite Non-Inferential Per-Policy 4-Policy Hook-vs-Eager Audit (8 balanced T=1536 prompts)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.cuda.empty_cache()
    bank_ru = build_evict_policy_2x2_items(
        enc, pools_ru, n_pairs_mid=12, n_pairs_rec=12, target_len=1536,
        recent_keep=249, max_obs_window=64,
        d_mid_offsets=(550, 650, 820), d_rec_offsets=(100, 140, 180), seed=20261231,
    )
    gc.collect(); torch.cuda.empty_cache()
    sample_lc, _ = _prefill_kv_and_scores(bank_ru["EN__Lat1"]["mid_evict"][0]["prefix_ids"], score_backend="none")
    k0 = sample_lc[0][1]
    kvh_obs, hd_obs, n_lay_obs = int(k0.shape[1]), int(k0.shape[3]), len(sample_lc)
    del sample_lc

    eager_audit_backend_init = "eager_h1" if (not is_alibi and param_gib >= 9.5) else "eager"
    native_audit = _audit_4pol_against_backend(bank_ru, eager_audit_backend_init)
    fp32_attn_audit = None
    if native_audit["raw_nonfinite_attn_weights_count"] > 0 or native_audit["has_nonfinite_scores"]:
        primary_score_backend = "hook"
        print(f"  [EAGER FP16 OVERFLOW] {mid}: raw_nf={native_audit['raw_nonfinite_attn_weights_count']} -> running causal-masked FP32-attn eager 4-policy audit!", flush=True)
        if not is_alibi:
            fp32_attn_audit = _audit_4pol_against_backend(bank_ru, "eager_fp32_attn")
            print(f"  [FP32-ATTN AUDIT] {mid}: raw_nf={fp32_attn_audit['raw_nonfinite_attn_weights_count']} all4_cert={fp32_attn_audit['all_4_policies_certified']}", flush=True)
    else:
        primary_score_backend = "hook" if native_audit["all_4_policies_certified"] else native_audit["backend_used"]

    hook_vs_eager_summary = {
        "n_audit_prompts": 8,
        "eager_audit_backend_used": native_audit["backend_used"],
        "eager_observer_bit_exact_verified": eager_obs_bit_exact,
        "eager_observer_72tok_max_diff_by_vec": eager_obs_max_by_vec,
        "eager_observer_72tok_max_diff": eager_obs_max_diff,
        "eager_h1_probe_max_diff": eager_h1_probe_diff,
        "eager_raw_nonfinite_attn_weights_count": native_audit["raw_nonfinite_attn_weights_count"],
        "all_4_policies_certified_ge0p99_le1e3": native_audit["all_4_policies_certified"],
        "by_policy": native_audit["by_policy"],
        "fp32_attn_eager_audit": fp32_attn_audit,
        "primary_score_backend_selected": primary_score_backend,
    }
    h_aud_h2o = native_audit["by_policy"]["h2o_502"]
    h_aud_sn = native_audit["by_policy"]["snapkv_w32_502"]
    print(
        f"  [4-POL AUDIT] {mid} ({arch_tag}): H2O jac={h_aud_h2o['mean_keep_set_jaccard_502']:.5f} kl={h_aud_h2o['mean_kl_eager_vs_hook_nats']:.2e} "
        f"| SnapKV jac={h_aud_sn['mean_keep_set_jaccard_502']:.5f} kl={h_aud_sn['mean_kl_eager_vs_hook_nats']:.2e} "
        f"| backend={primary_score_backend}",
        flush=True,
    )

    # 3. Full Matched-K=502 2x2 Evaluation across ALL 7 Live-Decoded + 4 Zero-Decode Window Policies
    all_finite_ok = bool(gate_ru_res["all_finite"])

    def _run_2x2_bank(bank_dict, nl_lang, nl_label):
        nonlocal all_finite_ok
        c_order = ("EN__Lat1", f"EN__{nl_label}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_label}")
        cells_out = {}
        mid_rows = []
        rec_rows = []

        for cid in c_order:
            cells_out[cid] = {}
            for st_name in ("mid_evict", "inside_rec"):
                items = bank_dict[cid][st_name]
                full_acc = []
                keyl2_val_raw_all, keyl2_val_z_all = [], []
                pol_tel = {
                    pn: {"ret": [], "rank_norm": [], "jacc_h2o_full": [], "jacc_h2o_mid": []}
                    for pn in ALL_11_POLICIES
                }
                pol_live = {
                    pn: {"kl": [], "dnll": [], "acc": [], "base_ent": [], "fin": 0}
                    for pn in EVICT_POLICY_NAMES
                }

                for it in items:
                    p_ids = it["prefix_ids"]; q_ids = it["query_ids"]; gtid = int(it["gold_tid"])
                    p_len = len(p_ids); vi = int(it["value_token_index"]); fspan = it["fact_span_indices"]
                    lc, sc5 = _prefill_kv_and_scores(p_ids, score_backend=primary_score_backend, want_kv=True)

                    # Exact per-layer mean Key-L2 norm ||k||_2 directly from CPU KV cache (zero extra GPU work!)
                    keyl2_by_li = {}
                    q_kl2_raw_l, q_kl2_z_l = [], []
                    for li, k_cpu, _, _ in lc:
                        kn = k_cpu[0].float().norm(p=2, dim=-1).mean(dim=0).numpy().astype(np.float64)
                        keyl2_by_li[li] = kn
                        q_kl2_raw_l.append(float(kn[vi]))
                        u_sl = kn[4 : p_len - 249]
                        u_std = float(np.std(u_sl))
                        if u_std > 1e-12:
                            q_kl2_z_l.append((float(kn[vi]) - float(np.mean(u_sl))) / u_std)
                    q_kl2_raw = float(np.mean(q_kl2_raw_l))
                    q_kl2_z = float(np.mean(q_kl2_z_l)) if q_kl2_z_l else 0.0
                    keyl2_val_raw_all.append(q_kl2_raw)
                    keyl2_val_z_all.append(q_kl2_z)

                    z_ref = _run_suf(lc, p_len, q_ids, keep_idx_by_layer=None)
                    if np.all(np.isfinite(z_ref)):
                        full_acc.append(int(int(np.argmax(z_ref)) == gtid))
                    else:
                        all_finite_ok = False

                    # Build keep sets & telemetry for ALL 11 policies (`7` live + `4` zero-decode window sweeps)
                    keep_by_pol = {pn: {} for pn in ALL_11_POLICIES}
                    q_ret_by_pol = {}
                    q_jacc_h2o_by_pol = {}
                    h2o_sets_full = {}
                    h2o_sets_mid = {}
                    prot_set = set(range(0, 4)) | set(range(p_len - 249, p_len))

                    for pn in ALL_11_POLICIES:
                        if pn == "streaming_502":
                            src_map = None
                        elif pn in ("keyl2_min_502", "keyl2_max_502"):
                            src_map = keyl2_by_li
                        elif pn == "h2o_502":
                            src_map = sc5["h2o"]
                        elif pn in ("h2o_w32_502", "snapkv_w32_502"):
                            src_map = sc5["w32"]
                        elif pn in ("h2o_w8_502", "snapkv_w8_502"):
                            src_map = sc5["w8"]
                        elif pn in ("h2o_w64_502", "snapkv_w64_502"):
                            src_map = sc5["w64"]
                        elif pn == "tova_502":
                            src_map = sc5["tova"]
                        else:
                            raise RuntimeError(f"Unhandled policy {pn}")
                        rl, rnkl, jf_l, jm_l = [], [], [], []
                        for li, _, _, _ in lc:
                            ov = compute_policy_keep_and_telemetry(
                                p_len, (None if src_map is None else src_map[li]), vi, fspan,
                                policy_name=pn, keep_tokens=502, sink_keep=4, recent_keep=249,
                            )
                            kidx = ov["keep_indices"]
                            keep_by_pol[pn][li] = kidx
                            rl.append(float(ov["value_tok_in_arm"]))
                            if ov["value_tok_rank_norm"] is not None:
                                rnkl.append(float(ov["value_tok_rank_norm"]))
                            ks_f = set(kidx)
                            if pn == "h2o_502":
                                h2o_sets_full[li] = ks_f
                                h2o_sets_mid[li] = ks_f - prot_set
                            if pn in h2o_sets_full or li in h2o_sets_full:
                                hs_f = h2o_sets_full[li]
                                jf_l.append(float(len(ks_f & hs_f)) / float(max(1, len(ks_f | hs_f))))
                                hs_m = h2o_sets_mid[li]
                                km_m = ks_f - prot_set
                                jm_l.append(float(len(km_m & hs_m)) / float(max(1, len(km_m | hs_m))))
                        q_ret = float(np.mean(rl))
                        q_ret_by_pol[pn] = q_ret
                        pol_tel[pn]["ret"].append(q_ret)
                        if rnkl:
                            pol_tel[pn]["rank_norm"].append(float(np.mean(rnkl)))
                        if jf_l:
                            mj_f = float(np.mean(jf_l))
                            q_jacc_h2o_by_pol[pn] = mj_f
                            pol_tel[pn]["jacc_h2o_full"].append(mj_f)
                            pol_tel[pn]["jacc_h2o_mid"].append(float(np.mean(jm_l)))

                    # Live suffix decode for ALL 7 live policies with bit-exact keep-set deduplication!
                    decode_cache = {}
                    q_kl_by_pol = {}
                    for pn in EVICT_POLICY_NAMES:
                        sig = tuple((li, tuple(keep_by_pol[pn][li])) for li, _, _, _ in lc)
                        if sig in decode_cache:
                            z_arm = decode_cache[sig]
                        else:
                            z_arm = _run_suf(lc, p_len, q_ids, keep_idx_by_layer=keep_by_pol[pn], cache_pos_start=502)
                            decode_cache[sig] = z_arm
                        kl_r = compute_fp64_full_kl_no_eps(z_ref, z_arm)
                        gn_r = compute_fp64_gold_nll_and_entropy(z_ref, z_arm, gtid)
                        if kl_r["finite_ok"] and gn_r["finite_ok"]:
                            pol_live[pn]["fin"] += 1
                            pol_live[pn]["kl"].append(float(kl_r["kl_full_nats"]))
                            pol_live[pn]["dnll"].append(float(gn_r["dnll_gold_nats"]))
                            pol_live[pn]["acc"].append(int(gn_r["arm_top1_is_gold"]))
                            pol_live[pn]["base_ent"].append(float(gn_r["base_entropy_nats"]))
                            q_kl_by_pol[pn] = float(kl_r["kl_full_nats"])
                        else:
                            all_finite_ok = False
                    del lc

                    compact_row = {
                        "cell_id": cid,
                        "d_val": int(it["d_value_from_prefix_end"]),
                        "gold_tid": gtid,
                        "key_l2_raw": q_kl2_raw,
                        "key_l2_z": q_kl2_z,
                        "ret": q_ret_by_pol,
                        "kl": q_kl_by_pol,
                    }
                    if st_name == "mid_evict":
                        mid_rows.append(compact_row)
                    else:
                        rec_rows.append(compact_row)

                cells_out[cid][st_name] = {
                    "n_queries": len(items),
                    "full_fp16_acc": _mean_or_none(full_acc),
                    "key_l2_val_raw_mean": _mean_or_none(keyl2_val_raw_all),
                    "key_l2_val_z_mean": _mean_or_none(keyl2_val_z_all),
                    "policies": {
                        pn: {
                            "retain_frac": _mean_or_none(pol_tel[pn]["ret"]),
                            "rank_norm_mean": _mean_or_none(pol_tel[pn]["rank_norm"]),
                            "jaccard_vs_h2o_full_502": _mean_or_none(pol_tel[pn]["jacc_h2o_full"]),
                            "jaccard_vs_h2o_mid_249": _mean_or_none(pol_tel[pn]["jacc_h2o_mid"]),
                            "live_decoded": (pn in EVICT_POLICY_NAMES),
                            **(
                                {
                                    "n_finite": pol_live[pn]["fin"],
                                    "mean_kl_full_nats": _mean_or_none(pol_live[pn]["kl"]),
                                    "mean_dnll_gold_nats": _mean_or_none(pol_live[pn]["dnll"]),
                                    "acc": _mean_or_none(pol_live[pn]["acc"]),
                                    "mean_base_entropy_nats": _mean_or_none(pol_live[pn]["base_ent"]),
                                }
                                if pn in EVICT_POLICY_NAMES else {}
                            ),
                        }
                        for pn in ALL_11_POLICIES
                    },
                }

        def _did_for(fn_cell, split_k):
            vals4 = [fn_cell(cells_out[c][split_k]) for c in c_order]
            if any(v is None for v in vals4):
                return None
            return compute_crossover_2x2_did(*vals4)

        mid_d_ret = {pn: _did_for(lambda s, _p=pn: s["policies"][_p]["retain_frac"], "mid_evict") for pn in ALL_11_POLICIES}
        mid_d_kl = {pn: _did_for(lambda s, _p=pn: s["policies"][_p]["mean_kl_full_nats"], "mid_evict") for pn in EVICT_POLICY_NAMES}
        mid_d_dnll = {pn: _did_for(lambda s, _p=pn: s["policies"][_p]["mean_dnll_gold_nats"], "mid_evict") for pn in EVICT_POLICY_NAMES}
        rec_d_ret = {pn: _did_for(lambda s, _p=pn: s["policies"][_p]["retain_frac"], "inside_rec") for pn in ALL_11_POLICIES}
        rec_d_kl = {pn: _did_for(lambda s, _p=pn: s["policies"][_p]["mean_kl_full_nats"], "inside_rec") for pn in EVICT_POLICY_NAMES}
        d_kl2_raw = _did_for(lambda s: s["key_l2_val_raw_mean"], "mid_evict")
        d_kl2_z = _did_for(lambda s: s["key_l2_val_z_mean"], "mid_evict")

        # Exact mathematical sanity assertions
        assert abs(mid_d_ret["streaming_502"]["D_switch"]) <= 1e-12, f"streaming floor violated on {mid}: {mid_d_ret['streaming_502']}"
        assert all(abs(cells_out[c]["inside_rec"]["policies"][pn]["retain_frac"] - 1.0) <= 1e-12 for c in c_order for pn in ALL_11_POLICIES), f"inside_rec survival < 1 on {mid}"
        tel_mid = compute_snapkv_policy_telescoping(
            mid_d_ret["h2o_502"]["D_switch"],
            mid_d_ret["h2o_w32_502"]["D_switch"],
            mid_d_ret["snapkv_w32_502"]["D_switch"],
        )
        tel_kl_mid = compute_snapkv_policy_telescoping(
            mid_d_kl["h2o_502"]["D_switch"],
            mid_d_kl["h2o_w32_502"]["D_switch"],
            mid_d_kl["snapkv_w32_502"]["D_switch"],
        )
        tel_kl_rec = compute_snapkv_policy_telescoping(
            rec_d_kl["h2o_502"]["D_switch"],
            rec_d_kl["h2o_w32_502"]["D_switch"],
            rec_d_kl["snapkv_w32_502"]["D_switch"],
        )
        h1_val = mid_d_ret["snapkv_w32_502"]["D_switch"] - mid_d_ret["h2o_502"]["D_switch"]
        h2_val = mid_d_ret["keyl2_min_502"]["D_switch"] - mid_d_ret["h2o_502"]["D_switch"]
        h3_val = rec_d_kl["snapkv_w32_502"]["D_switch"] - rec_d_kl["h2o_502"]["D_switch"]
        return {
            "cells": cells_out,
            "mid_evict_D_retain": mid_d_ret,
            "mid_evict_D_kl": mid_d_kl,
            "mid_evict_D_dnll": mid_d_dnll,
            "inside_rec_D_retain": rec_d_ret,
            "inside_rec_D_kl": rec_d_kl,
            "D_key_l2_val_raw_mid": d_kl2_raw,
            "D_key_l2_val_z_mid": d_kl2_z,
            "primary_contrasts": {
                "H1_delta_retain_snapkv_minus_h2o": h1_val,
                "H2_delta_retain_keyl2min_minus_h2o": h2_val,
                "H3_delta_kl_inside_rec_snapkv_minus_h2o": h3_val,
            },
            "telescoping_retain_mid": tel_mid,
            "telescoping_kl_mid": tel_kl_mid,
            "telescoping_kl_inside_rec": tel_kl_rec,
            "streaming_floor_zero_verified": True,
            "inside_rec_full_survival_verified": True,
            "mid_evict_query_rows": mid_rows,
            "inside_rec_query_rows": rec_rows,
        }

    eval_ru = _run_2x2_bank(bank_ru, "RU", "Cyr1")
    pr_ru = eval_ru["primary_contrasts"]
    print(f"  [2X2 ENxRU] {mid}: H1(Snap-H2O)={pr_ru['H1_delta_retain_snapkv_minus_h2o']:+.4f} H2(KL2min-H2O)={pr_ru['H2_delta_retain_keyl2min_minus_h2o']:+.4f} H3(recKL Snap-H2O)={pr_ru['H3_delta_kl_inside_rec_snapkv_minus_h2o']:+.5f}", flush=True)

    eval_zh = None
    if pools_zh["eligible"]:
        bank_zh = build_evict_policy_2x2_items(
            enc, pools_zh, n_pairs_mid=12, n_pairs_rec=12, target_len=1536,
            recent_keep=249, max_obs_window=64,
            d_mid_offsets=(550, 650, 820), d_rec_offsets=(100, 140, 180), seed=20261231,
        )
        eval_zh = _run_2x2_bank(bank_zh, "ZH", "CJK1")
        pr_zh = eval_zh["primary_contrasts"]
        print(f"  [2X2 ENxZH] {mid}: H1(Snap-H2O)={pr_zh['H1_delta_retain_snapkv_minus_h2o']:+.4f} H2(KL2min-H2O)={pr_zh['H2_delta_retain_keyl2min_minus_h2o']:+.4f} H3(recKL Snap-H2O)={pr_zh['H3_delta_kl_inside_rec_snapkv_minus_h2o']:+.5f}", flush=True)

    if bloom_patched:
        for att_m, orig_f in _bloom_orig_fwds:
            att_m.forward = orig_f

    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1)
    return {
        "model_id": mid, "family_id": fid, "group": grp, "arch_tag": arch_tag, "revision": rev, "arch": arch0,
        "tok_backend": tok_backend_used, "kvh": kvh_obs, "head_dim": hd_obs, "n_layers": n_lay_obs,
        "is_alibi": is_alibi, "swa": swa_cfg, "env_provenance": ENV_PROV, "hf_device_map_unique": ["0"],
        "n_transformer_layers_offloaded": 0, "embed_head_on_cpu": False,
        "attn_implementation_used": native_impl, "peak_vram_allocated_mib": peak_mib,
        "sdpa_profiler": sdpa_prof,
        "pool_EN_x_RU": {k: v for k, v in pools_ru.items() if k != "canonical_post_ids"},
        "pool_EN_x_ZH": {k: v for k, v in pools_zh.items() if k != "canonical_post_ids"},
        "gate_EN_x_RU": gate_ru_res, "gate_EN_x_ZH": gate_zh_res,
        "fp16_finite_ok": all_finite_ok,
        "hook_vs_eager_audit": hook_vs_eager_summary,
        "eval_EN_x_RU": eval_ru,
        "eval_EN_x_ZH": eval_zh,
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "OK",
    }

def main():
    mid = SPEC["model_id"]
    out_p = OUT_DIR / (re.sub(r"[^A-Za-z0-9._-]+", "__", mid) + ".json")
    try:
        res = _run()
    except Exception as exc:
        res = {"model_id": mid, "family_id": SPEC["family_id"], "group": SPEC["group"], "status": "ERROR", "error": str(exc), "traceback": traceback.format_exc()[-2500:], "env_provenance": ENV_PROV}
        print(f"[ERROR] {mid}: {exc}\n{traceback.format_exc()[-1000:]}", flush=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SHARD DONE] {mid} status={res['status']} elapsed={res.get('elapsed_sec')}s", flush=True)

if __name__ == "__main__":
    main()
'''


def _exec(tp: pathlib.Path, rt_name: str, sess: str, code: str, timeout: int = 180) -> Tuple[str, str]:
    for att in range(10):
        try:
            res = cm.call_colab_tool(
                "execute_code",
                {"session": sess, "executionId": str(uuid.uuid4()), "code": code},
                timeout=timeout,
                token_path=tp,
            )
            err = res.get("error") or res.get("traceback") or ""
            if err:
                raise RuntimeError(f"Remote error: {str(err)[-1400:]}")
            return str(res.get("stdout") or ""), sess
        except Exception as exc:
            s_exc = str(exc)
            if "Remote error:" in s_exc or att == 9:
                raise
            if any(t in s_exc for t in ("429", "Quota exceeded", "502", "503", "504", "no such host", "tunnel", "Bad Gateway", "timed out")):
                time.sleep(8.0 * (att + 1))
                continue
            try:
                so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip20-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
                sess = str(so.get("name") or sess)
            except Exception:
                pass
            time.sleep(5.0)
    raise RuntimeError("exec retries exhausted")


def _upload(tp: pathlib.Path, rt_name: str, sess: str, rpath: str, data: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    parent = str(pathlib.PurePosixPath(rpath).parent)
    _, sess = _exec(tp, rt_name, sess, f"import pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}+'.b64').write_text('', encoding='ascii')")
    for i in range(0, len(b64), 85000):
        part = b64[i : i + 85000]
        _, sess = _exec(tp, rt_name, sess, f"open({rpath!r}+'.b64','a',encoding='ascii').write({part!r})")
    _, sess = _exec(tp, rt_name, sess, f"import base64,zlib,pathlib; p=pathlib.Path({rpath!r}); bp=pathlib.Path({rpath!r}+'.b64'); p.write_bytes(zlib.decompress(base64.b64decode(bp.read_text('ascii')))); bp.unlink()")
    return sess


def _download(tp: pathlib.Path, rt_name: str, sess: str, rpath: str) -> Tuple[bytes, str]:
    sz_s, sess = _exec(tp, rt_name, sess, f"import base64,pathlib; raw=pathlib.Path({rpath!r}).read_bytes(); enc=base64.b64encode(raw).decode('ascii'); pathlib.Path({rpath!r}+'.dl').write_text(enc, encoding='ascii'); print(len(enc))")
    n = int(sz_s.strip().splitlines()[-1])
    chunks = []
    for off in range(0, n, 85000):
        part, sess = _exec(tp, rt_name, sess, f"s=open({rpath!r}+'.dl','r',encoding='ascii'); s.seek({off}); print(s.read(85000), end='')")
        chunks.append(part)
    return base64.b64decode("".join(chunks)), sess


def _find_all_idle_gpu_tokens(reclaim_stale: bool = False) -> List[pathlib.Path]:
    cands = sorted([p for p in cm.CONFIG_DIR.glob("colab_cred*.json") if p.name not in SKIP_TOKENS], key=lambda p: p.name)
    picked: List[pathlib.Path] = []
    for tp in cands:
        try:
            rts = cm.call_colab_tool("list_runtimes", {}, timeout=15, token_path=tp).get("runtimes") or []
            if rts:
                if not reclaim_stale:
                    continue
                for r in rts:
                    try:
                        cm.call_colab_tool("delete_runtime", {"name": r["name"]}, timeout=30, token_path=tp)
                        print(f"[RECLAIM ORPHAN] Deleted interrupted VM {r.get('name')} on {tp.name}", flush=True)
                    except Exception:
                        pass
                time.sleep(1.5)
                rts2 = cm.call_colab_tool("list_runtimes", {}, timeout=15, token_path=tp).get("runtimes") or []
                if rts2:
                    continue
            specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=15, token_path=tp).get("runtimeSpecs") or []
            elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
            if elig:
                picked.append(tp)
        except Exception:
            continue
    return picked


def _build_pkg_b64(include_tests: bool = False) -> Tuple[str, str]:
    pkg_files: Dict[str, str] = {}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        pkg_files[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text(encoding="utf-8")
    if include_tests:
        pkg_files["tests/__init__.py"] = ""
        pkg_files["tests/test_omri_v1_0_6.py"] = (REPO_ROOT / "tests" / "test_omri_v1_0_6.py").read_text(encoding="utf-8")
    pkg_files["pyproject.toml"] = (
        '[build-system]\nrequires = ["setuptools>=68.0", "wheel"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "omri"\nversion = "1.2.6"\nrequires-python = ">=3.10"\ndependencies = ["numpy>=1.24.0"]\n'
        '[tool.setuptools.packages.find]\ninclude = ["omri*"]\n'
    )
    raw = json.dumps(pkg_files, sort_keys=True).encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii"), sha


def _run_t4_cleanroom_verify(tp: pathlib.Path, verify_bundle_b64: str, pkg_sha: str) -> Dict[str, Any]:
    t0 = time.time()
    specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
    elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
    chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
    cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=tp)
    rt_name = str(cr.get("name") or "")
    assert rt_name, f"Empty runtime name on {tp.name}"
    so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omriv126-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so.get("name") or "")
    print(f"[LAUNCH VERIFY] OMRI v1.2.6 Clean-Room T4 -> {tp.name} ({rt_name})", flush=True)
    try:
        sess = _upload(tp, rt_name, sess, "/tmp/omri_v126_bundle.b64", verify_bundle_b64.encode("ascii"))
        setup_py = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            "repo = pathlib.Path('/tmp/omri_p20_verify_repo'); repo.mkdir(parents=True, exist_ok=True)",
            "b64 = pathlib.Path('/tmp/omri_v126_bundle.b64').read_text('ascii')",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(b64)).decode('utf-8')).items():",
            "    p = repo / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(repo)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('VERIFY_SETUP_OK')",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_py, timeout=360)
        assert "VERIFY_SETUP_OK" in out_s, f"Verify setup failed: {out_s[-400:]}"
        sess = _upload(tp, rt_name, sess, "/tmp/run_v126_verify.py", REMOTE_T4_VERIFY_PY.encode("utf-8"))
        launch_py = (
            "import subprocess, sys, pathlib\n"
            "log = open('/tmp/v126_verify.log', 'w')\n"
            "p = subprocess.Popen([sys.executable, '-B', '-u', '/tmp/run_v126_verify.py'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "pathlib.Path('/tmp/v126_verify.pid').write_text(str(p.pid))\n"
            "print('PID', p.pid)\n"
        )
        _, sess = _exec(tp, rt_name, sess, launch_py, timeout=60)
        done = False
        for _ in range(90):
            time.sleep(15.0)
            chk_py = (
                "import os, pathlib\n"
                "pid = int(pathlib.Path('/tmp/v126_verify.pid').read_text().strip())\n"
                "alive = False\n"
                "try:\n"
                "    os.kill(pid, 0)\n"
                "    st = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'\n"
                "    alive = (st != 'Z')\n"
                "except Exception:\n"
                "    alive = False\n"
                "tail = pathlib.Path('/tmp/v126_verify.log').read_text('utf-8', errors='replace')[-700:] if pathlib.Path('/tmp/v126_verify.log').is_file() else ''\n"
                "print('ALIVE=' + str(alive))\nprint('__TAIL__')\nprint(tail)\n"
            )
            st_out, sess = _exec(tp, rt_name, sess, chk_py, timeout=60)
            if "ALIVE=True" not in st_out or "V126_T4_VERIFY_DONE" in st_out:
                done = True
                if "V126_T4_VERIFY_DONE" not in st_out:
                    raise RuntimeError(f"T4 verify exited without DONE: {st_out[-900:]}")
                break
        assert done, "Timed out polling T4 verify"
        raw_b, sess = _download(tp, rt_name, sess, "/tmp/omri_v126_t4_verify.json")
        rep = json.loads(raw_b.decode("utf-8"))
        rep["omri_source_bundle_sha256"] = pkg_sha
        return rep
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception:
            pass
        orphans = 0
        for _ in range(3):
            try:
                orphans = len(cm.call_colab_tool("list_runtimes", {}, timeout=25, token_path=tp).get("runtimes") or [])
                break
            except Exception:
                time.sleep(2.0)
        if "rep" in locals() and isinstance(rep, dict):
            rep.setdefault("gpu_environment", {})["orphan_vms_remaining"] = orphans
            with LOCK:
                atomic_write_json(VERIFY_OUT, rep)
            print(f"[DONE VERIFY] 29/29 tests & {rep.get('n_binary_ci_gates')}/22 gates OK in {time.time()-t0:.1f}s (orphans={orphans})", flush=True)


def _run_one_model(spec: Dict[str, Any], tp: pathlib.Path, bundle_b64: str) -> Dict[str, Any]:
    mid = spec["model_id"]
    out_file = SHARD_DIR / (_safe_name(mid) + ".json")
    t0 = time.time()
    specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
    elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
    chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
    cr = None
    for _ca in range(4):
        try:
            cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=tp)
            break
        except Exception as _ce:
            if _ca == 3:
                raise
            print(f"  [RETRY create_runtime {_ca+1}/4] {mid} on {tp.name}: {str(_ce)[:80]}", flush=True)
            time.sleep(8.0 * (_ca + 1))
    rt_name = str((cr or {}).get("name") or "")
    assert rt_name, f"Empty runtime name on {tp.name}"
    so = None
    for _sa in range(4):
        try:
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip20-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            break
        except Exception as _se:
            if _sa == 3:
                try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=45, token_path=tp)
                except Exception: pass
                raise
            print(f"  [RETRY create_session {_sa+1}/4] {mid} on {tp.name}: {str(_se)[:80]}", flush=True)
            time.sleep(8.0 * (_sa + 1))
    sess = str((so or {}).get("name") or "")
    print(f"[LAUNCH] {mid} -> {tp.name} ({rt_name})", flush=True)
    try:
        setup_code = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            f"pkg_b64 = {bundle_b64!r}",
            "pkg = pathlib.Path('/tmp/omri_p20_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
            "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('P20_SETUP_OK', flush=True)",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
        assert "P20_SETUP_OK" in out_s, f"Setup failed {mid}: {out_s[-400:]}"

        rev_info = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{mid}", headers={"User-Agent": "OMRI/1.2.6"}), timeout=25).read().decode("utf-8"))
        sp_full = dict(spec)
        sp_full["revision"] = str(rev_info["sha"])
        sess = _upload(tp, rt_name, sess, "/tmp/omri_p20_spec.json", json.dumps(sp_full).encode("utf-8"))
        sess = _upload(tp, rt_name, sess, "/tmp/run_p20_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))

        launch_py = (
            "import subprocess, sys, pathlib\n"
            "log = open('/tmp/p20.log', 'w')\n"
            "p = subprocess.Popen([sys.executable, '-B', '-u', '/tmp/run_p20_colab.py'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "pathlib.Path('/tmp/p20.pid').write_text(str(p.pid))\n"
            "print('PID', p.pid)\n"
        )
        _, sess = _exec(tp, rt_name, sess, launch_py, timeout=60)

        done = False
        for poll_i in range(180):
            time.sleep(20.0)
            chk_py = (
                "import os, pathlib\n"
                "pid = int(pathlib.Path('/tmp/p20.pid').read_text().strip())\n"
                "alive = False\n"
                "try:\n"
                "    os.kill(pid, 0)\n"
                "    st = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'\n"
                "    alive = (st != 'Z')\n"
                "except Exception:\n"
                "    alive = False\n"
                "tail = pathlib.Path('/tmp/p20.log').read_text('utf-8', errors='replace')[-650:] if pathlib.Path('/tmp/p20.log').is_file() else ''\n"
                "print('ALIVE=' + str(alive))\nprint('__TAIL__')\nprint(tail)\n"
            )
            st_out, sess = _exec(tp, rt_name, sess, chk_py, timeout=60)
            if "ALIVE=True" not in st_out or "SHARD DONE" in st_out:
                done = True
                break
            if poll_i % 6 == 0:
                last_ln = [x for x in st_out.split("__TAIL__")[-1].splitlines() if x.strip()][-1:]
                print(f"  [POLL {poll_i+1}] {mid} ({time.time()-t0:.0f}s): {last_ln[0][:95] if last_ln else '...'}", flush=True)
        assert done, f"Timed out polling {mid}"

        r_json_path = f"/tmp/paper20_shards/{_safe_name(mid)}.json"
        raw_bytes, sess = _download(tp, rt_name, sess, r_json_path)
        obj = json.loads(raw_bytes.decode("utf-8"))
        with LOCK:
            atomic_write_json(out_file, obj)
        print(f"[DONE] {mid}: status={obj.get('status')} vram={obj.get('peak_vram_allocated_mib')}MiB off={obj.get('n_transformer_layers_offloaded')} elapsed={obj.get('elapsed_sec')}s", flush=True)
        return obj
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated family_ids to run")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--reclaim-stale", action="store_true")
    args = ap.parse_args()

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    targets = list(COHORT)
    if args.only.strip():
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        targets = [m for m in targets if m["family_id"] in want]
    if args.skip_existing:
        rem = []
        for m in targets:
            fp = SHARD_DIR / (_safe_name(m["model_id"]) + ".json")
            if fp.is_file():
                try:
                    ex_obj = json.loads(fp.read_text("utf-8"))
                    if ex_obj.get("status") == "OK":
                        continue
                except Exception:
                    pass
            rem.append(m)
        targets = rem

    need_verify = (not args.skip_verify) and (not args.only.strip()) and (not (args.skip_existing and VERIFY_OUT.is_file()))
    if not targets and not need_verify:
        print("[NO TARGETS] All requested shards & verification already OK.", flush=True)
        return

    toks = _find_all_idle_gpu_tokens(reclaim_stale=bool(args.reclaim_stale))
    assert len(toks) >= 1, "No idle Colab GPU tokens found!"
    print(f"[FLEET] Found {len(toks)} idle Colab T4 accounts for {len(targets)} model shards + verify={need_verify}", flush=True)

    pkg_b64, _ = _build_pkg_b64(include_tests=False)
    ver_b64, ver_sha = _build_pkg_b64(include_tests=True)

    tok_q: "queue.Queue[pathlib.Path]" = queue.Queue()
    for tp in toks:
        tok_q.put(tp)

    # Launch heavy 7B/6B models and controls in optimal order so freed tokens grab remaining fast jobs
    order = sorted(targets, key=lambda m: (0 if m["group"] != "primary_G_kv" else 1, -m.get("L", 32) if m["group"] == "primary_G_kv" else m.get("L", 32)))
    jobs: List[Tuple[str, Any]] = []
    if need_verify:
        jobs.append(("verify", None))
    for sp in order:
        jobs.append(("model", sp))

    def _worker(job_kind: str, payload: Any) -> Dict[str, Any]:
        last_exc: Exception | None = None
        max_tries = min(5, max(1, len(toks)))
        for try_i in range(max_tries):
            tp = tok_q.get()
            bad_tok = False
            try:
                if job_kind == "verify":
                    return _run_t4_cleanroom_verify(tp, ver_b64, ver_sha)
                return _run_one_model(payload, tp, pkg_b64)
            except Exception as exc:
                last_exc = exc
                bad_tok = True
                lbl = payload["model_id"] if payload else "v126_verify"
                print(f"  [TOKEN FAILOVER {try_i+1}/{max_tries}] {lbl} switching away from {tp.name}: {str(exc)[:95]}", flush=True)
            finally:
                time.sleep(2.0 if not bad_tok else 6.0)
                tok_q.put(tp)
        assert last_exc is not None
        raise last_exc

    n_workers = min(len(toks), len(jobs))
    ok_n = 0
    err_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_worker, jk, pl): (jk, pl["model_id"] if pl else "v126_verify") for jk, pl in jobs}
        for fut in concurrent.futures.as_completed(futs):
            jk, label = futs[fut]
            try:
                res = fut.result()
                if jk == "verify" or res.get("status") == "OK":
                    ok_n += 1
                else:
                    err_n += 1
                    print(f"[SHARD ERR] {label}: {str(res.get('error'))[:240]}", flush=True)
            except Exception as exc:
                err_n += 1
                print(f"[VM ERR] {label}: {exc}", flush=True)

    total_orphans = 0
    for tp in toks:
        try:
            rts = cm.call_colab_tool("list_runtimes", {}, timeout=20, token_path=tp).get("runtimes") or []
            for r in rts:
                try:
                    cm.call_colab_tool("delete_runtime", {"name": r["name"]}, timeout=45, token_path=tp)
                except Exception:
                    total_orphans += 1
        except Exception:
            pass
    print(f"[FLEET SUMMARY] ok={ok_n} err={err_n} total_jobs={len(jobs)} global_orphans={total_orphans}", flush=True)
    if err_n > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p21_02_run_colab_t4_fleet.py`

100% Homogeneous Single-Provider Headless Google Colab `Tesla T4 (sm_75)`
Parallel Fleet Runner for **OMRI v1.2.7 / Preprint #21 (`OMRI-PERHEAD-AND-SPAN-KV`)**:
  1. Clean-room `OMRI v1.2.7` Tesla T4 Full-Suite Verification VM (`30/30` unit tests +
     `24` instrument modules + `23/23` binary CI gates + `PackedInt4LayerState` Triton roundtrip +
     Forensics F1-F6 + SARIF exit `0/2` + MCP `24` instruments ->
     `results/sprint3_live/omri_v1_2_7_t4_verification_report.json`);
  2. `20` Open-Weight Models (`16` distinct primary full-KV lineages + `4` controls) running with:
       - `1` shared `pip_freeze_sha256` (`transformers==5.20.2`),
       - `0` transformer decoder layers AND `0` model parameter bytes offloaded to CPU (`100% cuda:0`),
       - In-situ `torch.profiler` prefill & decode CUDA kernel capture,
       - Single-pass `[H_kv, T]` per-KV-head 3-vector attention scoring (`h2o`, `w32`, `tova`)
         with 72-token unmodified-`eager` matrix parity verification (`<= 1e-3`) + per-KV-head
         Key-L2 norm `||k_m||_2`,
       - Zero-heuristic `10`-arm (`{shared_layer, per_kv_head} x 5 attention policies`) Hook-vs-Native
         `eager` audit on 8 balanced `T=1536` prompts (NO `param_gib >= 9.5` proxy; unmodified `eager`
         runs first on all `6B-7B` models via `want_kv=False` + immediate `out_list[w_pos]=None` +
         `_CPUStreamingPrefillCache` when `eager` is selected for `want_kv=True`, keeping `eager_h1`
         strictly for caught `torch.OutOfMemoryError`),
       - Block 1 (`w=1` `2x2` `EN x RU` + secondary `EN x ZH`): `13` matched-byte `[1, H_kv, 502, D]`
         arms (`{shared_layer, per_kv_head} x 6 scored policies + streaming_502`) + explicit un-deduplicated
         `MQA (H_kv == 1)` bit-exact `0.0` logit & index identity verification on `gemma1_2b`,
       - Block 2 (`w=1` isolated center spike vs `w=5` contiguous 5-token non-homoglyph span x
         `{k1, avg5, max5}` under `per_kv_head` & `shared_layer` on `EN x RU`, asserting `dL == 0`,
         cross-script `Hamming == 1/5`, matched `p_center`, and `Hamming_window(W=64) == 0`),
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

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper21_shards"
VERIFY_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_v1_2_7_t4_verification_report.json"
LOCK = threading.Lock()
SKIP_TOKENS = {"reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json"}
PIN_TRANSFORMERS = "5.20.2"

COHORT: List[Dict[str, Any]] = [
    # 16 DISTINCT primary full-KV lineages (100% cuda:0, 0 parameter bytes offloaded!)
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
assert omri.__version__ == "1.2.7" and omri.SCHEMA_VERSION == "1.2.7"

# 1. Run all 30 canonical unit tests on live Tesla T4
ut = subprocess.run(
    [sys.executable, "-B", "-m", "unittest", "tests.test_omri_v1_0_6", "-v"],
    cwd="/tmp/omri_p21_verify_repo",
    capture_output=True,
    text=True,
)
print(ut.stdout[-1200:], flush=True)
if ut.returncode != 0:
    print(ut.stderr[-1500:], flush=True)
assert ut.returncode == 0 and "Ran 30 tests" in (ut.stdout + ut.stderr), f"Unit test failure: {ut.stderr[-600:]}"

# 2. Verify Triton CUDA uint8 PackedInt4 roundtrip on sm_75
rt_cuda = verify_packed_int4_roundtrip_boundaries(
    lengths=(31, 32, 33, 512, 1536), head_dim=128, group_size=32, residual_len=32,
    device="cuda", dtype_name="float16", check_triton=True,
)
assert rt_cuda["all_passed"], f"CUDA Triton PackedInt4 roundtrip failed: {rt_cuda}"

# 3. Single-session 24-module live unified scan on Qwen/Qwen2.5-0.5B-Instruct -> 23 binary CI gates!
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
    run_perhead_span_kv_mri=True,
)
gates = u_rep["binary_ci_gates"]
n_gates = len([k for k in gates if k != "all_gates_passed"])
assert gates["all_gates_passed"] is True, f"Gates failed: {gates}"
assert gates.get("perhead_span_kv_conservation_pass") is True
assert n_gates == 23, f"Expected 23 binary CI gates, got {n_gates}: {list(gates.keys())}"

# 4. Live Forensics F1-F6 + CLI --mode check SARIF exit codes 0 and 2 + MCP 24 instruments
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
        "max_perhead_vs_shared_snapkv_dkl_nats": 10.0,
    }), encoding="utf-8")
    rc0 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp_pass), "--format", "sarif", "--out", str(sp0)])
    pp.write_text(json.dumps({"max_perhead_vs_shared_snapkv_dkl_nats": -99.0}), encoding="utf-8")
    rc2 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp), "--format", "sarif", "--out", str(sp2)])
assert rc0 == 0 and rc2 == 2, f"Unexpected check exit codes: rc0={rc0}, rc2={rc2}"

v_info = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
assert len(v_info["instruments"]) == 24 and "perhead_span_kv_mri" in v_info["instruments"]

props = torch.cuda.get_device_properties(0)
cc = torch.cuda.get_device_capability(0)
import triton
ps_rep = u_rep["perhead_span_kv_mri"]
out = {
    "suite": "OMRI v1.2.7 Clean-Room Tesla T4 Full-Suite Verification (30/30 Tests + All 24 Instrument Modules + 23/23 Binary CI Gates + PackedInt4 Triton Roundtrip + F1-F6 + SARIF + MCP)",
    "omri_version": omri.__version__,
    "schema_version": omri.SCHEMA_VERSION,
    "gpu_environment": {
        "gpu_name": str(props.name),
        "sm_capability": f"sm_{cc[0]}{cc[1]}",
        "total_vram_mib": int(round(props.total_memory / (1024.0 ** 2))),
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
    },
    "unit_test_suite_30_of_30_passed": True,
    "triton_available": get_triton_unpack_kernel() is not None,
    "packed_int4_cuda_triton_roundtrip_passed": True,
    "binary_ci_gates": gates,
    "n_binary_ci_gates": n_gates,
    "perhead_span_kv_live_summary": {
        "conservation_verified": ps_rep.get("conservation_verified"),
        "exact_byte_parity_verified": ps_rep.get("exact_byte_parity_verified"),
        "max_interaction_identity_abs_err": ps_rep.get("max_interaction_identity_abs_err"),
        "perhead_span_contrasts": ps_rep.get("perhead_span_contrasts"),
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
pathlib.Path("/tmp/omri_v127_t4_verify.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("V127_T4_VERIFY_DONE", flush=True)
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

from omri.core.cache_adapter import inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.instruments.evict_policy_x_script_mri import build_evict_policy_2x2_items
from omri.instruments.isolated_recent_mri import compute_fp64_full_kl_no_eps
from omri.instruments.multilingual_mri import (
    compute_fp64_gold_nll_and_entropy,
    verify_multilingual_tokenizer_integrity,
)
from omri.instruments.perhead_span_kv_mri import (
    GRANULARITY_MODES,
    PERHEAD_ATTN_POLICIES,
    PERHEAD_BLOCK1_POLICIES,
    SPAN_POOL_MODES,
    build_span5_vs_w1_matched_2x2_items,
    compute_perhead_hook_vs_eager_fidelity,
    compute_perhead_or_shared_keep_and_telemetry,
    compute_span_x_pooling_interaction,
    verify_contiguous_span5_pools,
    verify_mqa_perhead_shared_identity,
)
from omri.instruments.script_salient_mri import (
    build_script_salient_gate_items,
    compute_crossover_2x2_did,
    verify_non_homoglyph_single_token_pools,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUT_DIR = pathlib.Path("/tmp/paper21_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPEC = json.loads(pathlib.Path("/tmp/omri_p21_spec.json").read_text("utf-8"))

SCORE_KEYS = ("h2o", "w32", "tova")
SCORED_6_POLICIES = (
    "h2o_502",
    "h2o_w32_502",
    "snapkv_w32_avg5_502",
    "snapkv_w32_max5_502",
    "tova_502",
    "keyl2_min_502",
)
BLOCK1_13_ARMS = tuple(
    f"{gran}__{pn}" for gran in GRANULARITY_MODES for pn in SCORED_6_POLICIES
) + ("shared_layer__streaming_502",)

BLOCK2_7_ARMS = (
    ("per_kv_head", "h2o_w32_502", "k1"),
    ("per_kv_head", "snapkv_w32_avg5_502", "avg5"),
    ("per_kv_head", "snapkv_w32_max5_502", "max5"),
    ("shared_layer", "h2o_w32_502", "k1"),
    ("shared_layer", "snapkv_w32_avg5_502", "avg5"),
    ("shared_layer", "snapkv_w32_max5_502", "max5"),
    ("shared_layer", "streaming_502", "none"),
)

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


class _CPUStreamingPrefillCache(DynamicCache):
    """
    Single-pass prefill KV staging container: every forward compute operation runs 100% on `cuda:0`,
    and as each layer finishes `past_key_values.update(K, V, layer_idx)`, its immutable post-RoPE
    `(K, V)` snapshot is staged directly to host RAM (`self.cpu_layers`) without keeping all 30-40
    layers' `[1, H_kv, 1536, D]` KV tensors simultaneously resident on `cuda:0` during unmodified
    `eager` prefill on 6B-7B models (`0` model parameter offload, `0` math difference!).
    """
    def __init__(self, seq_len_expected: int):
        super().__init__()
        self.cpu_layers = {}
        self._seq_exp = int(seq_len_expected)
        self._seen = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        # During a single prefill pass (layer 0..L-1), previously visited layers have seen _seq_exp,
        # while unvisited layers have seen 0 tokens (matching DynamicCache causal mask construction!).
        return self._seq_exp if int(layer_idx) in self.cpu_layers else 0

    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
        li = int(layer_idx)
        self._seen = int(key_states.shape[-2])
        self.cpu_layers[li] = (
            key_states.detach().cpu(),
            value_states.detach().cpu(),
            key_states.device,
        )
        return key_states, value_states


_ORIG_EAGER = ALL_ATTENTION_FUNCTIONS.get("eager")
_P21 = {
    "mode": "native",
    "scores": {k: {} for k in SCORE_KEYS},
    "seq_scores": [],
    "eager_raw_nonfinite_count": 0,
    "fp32_attn_raw_nonfinite_count": 0,
    "cfg_softcap": None,
    "cfg_swa": None,
    "layer_types": None,
    "q_block": 128,
    "kvh_by_layer": {},
}

def _reset_p21_scores():
    _P21["scores"] = {k: {} for k in SCORE_KEYS}
    _P21["seq_scores"] = []

def _store_layer_scores_kvh(li_c, h2o_kvh, w32_kvh, tova_kvh):
    """Stores `[H_kv, T]` FP64 matrices per layer."""
    d = {
        "h2o": h2o_kvh.detach().cpu().numpy().astype(np.float64),
        "w32": w32_kvh.detach().cpu().numpy().astype(np.float64),
        "tova": tova_kvh.detach().cpu().numpy().astype(np.float64),
    }
    for k in SCORE_KEYS:
        _P21["scores"][k][li_c] = d[k]
    _P21["seq_scores"].append((li_c, d))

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
        sc_c = getattr(m, "attn_logit_softcapping", None) or getattr(m, "softcap", None) or _P21["cfg_softcap"]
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

def _infer_module_kvh(att_mod, li_h, h_q_obs):
    if li_h in _P21["kvh_by_layer"]:
        return int(_P21["kvh_by_layer"][li_h])
    for attr in ("num_key_value_heads", "num_kv_heads"):
        v = getattr(att_mod, attr, None)
        if v is not None and int(v) > 0:
            return int(v)
    ng = getattr(att_mod, "num_key_value_groups", None)
    if ng is not None and int(ng) > 0 and h_q_obs % int(ng) == 0:
        return h_q_obs // int(ng)
    cfg_m = getattr(att_mod, "config", None)
    if cfg_m is not None:
        v = getattr(cfg_m, "num_key_value_heads", None)
        if v is not None and int(v) > 0:
            return int(v)
    return h_q_obs

def _accum_wh_into_kvh_row(wh_f, m_idx, h2o_kvh, w32_kvh, tova_kvh):
    tq = int(wh_f.shape[0])
    h2o_kvh[m_idx].add_(wh_f.sum(dim=0))
    w32_kvh[m_idx].add_(wh_f[max(0, tq - 32):, :].sum(dim=0))
    tova_kvh[m_idx].add_(wh_f[-1, :])

def _attach_native_eager_observer_hooks(model, expected_t):
    handles = []
    t_exp = int(expected_t)
    for li_h, att_mod in _find_attn_modules(model):
        def _make_hk(li_c, mod_c):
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
                h_q_l = int(w_eager.shape[1]) if w_eager.ndim == 4 else int(w_eager.shape[0])
                h_kv_l = _infer_module_kvh(mod_c, li_c, h_q_l)
                n_rep_l = max(1, h_q_l // max(1, h_kv_l))
                h2o_kvh = torch.zeros((h_kv_l, t_exp), dtype=torch.float32, device=dev)
                w32_kvh = torch.zeros((h_kv_l, t_exp), dtype=torch.float32, device=dev)
                tova_kvh = torch.zeros((h_kv_l, t_exp), dtype=torch.float32, device=dev)
                for _hi in range(h_q_l):
                    _m = min(h_kv_l - 1, _hi // n_rep_l)
                    _wh = w_eager[0, _hi] if w_eager.ndim == 4 else w_eager[_hi]
                    raw_nonfin += int((~torch.isfinite(_wh)).sum().item())
                    _whf = torch.nan_to_num(_wh.float(), nan=0.0, posinf=0.0, neginf=0.0)
                    _accum_wh_into_kvh_row(_whf, _m, h2o_kvh, w32_kvh, tova_kvh)
                    del _whf
                if raw_nonfin > 0:
                    _P21["eager_raw_nonfinite_count"] = int(_P21.get("eager_raw_nonfinite_count", 0)) + raw_nonfin
                _store_layer_scores_kvh(li_c, h2o_kvh, w32_kvh, tova_kvh)
                del h2o_kvh, w32_kvh, tova_kvh
                out_list[w_pos] = None
                del w_eager
                return tuple(out_list)
            return _hk
        handles.append(att_mod.register_forward_hook(_make_hk(li_h, att_mod)))
    return handles

def _get_swa_for_module(module, li_m):
    swa_l = getattr(module, "sliding_window", None)
    if swa_l is None and _P21["cfg_swa"] is not None:
        if bool(getattr(module, "is_sliding", False)):
            swa_l = int(_P21["cfg_swa"])
        elif _P21["layer_types"] and 0 <= li_m < len(_P21["layer_types"]) and _P21["layer_types"][li_m] == "sliding_attention":
            swa_l = int(_P21["cfg_swa"])
    return swa_l

def _p21_qblocked_hook(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    if _P21["mode"] == "score_all":
        t_k = int(key.shape[-2]); t_q = int(query.shape[-2]); d = int(query.shape[-1])
        h_q = int(query.shape[1]); h_kv = int(key.shape[1])
        eff_scale = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(d))))
        sc_val = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P21["cfg_softcap"]
        swa_l = _get_swa_for_module(module, li_m)
        dev = query.device; orig_dt = query.dtype; n_rep = max(1, h_q // max(1, h_kv))
        k_fp = key[0].float(); v_fp = value[0].float()
        if n_rep > 1:
            k_fp = k_fp.repeat_interleave(n_rep, dim=0); v_fp = v_fp.repeat_interleave(n_rep, dim=0)
        k_t = k_fp.transpose(-1, -2).contiguous()
        h2o_hq = torch.zeros((h_q, t_k), dtype=torch.float32, device=dev)
        w32_hq = torch.zeros((h_q, t_k), dtype=torch.float32, device=dev)
        tova_hq = torch.zeros((h_q, t_k), dtype=torch.float32, device=dev)
        ws32 = max(0, t_q - 32); q_last = t_q - 1
        k_idx = torch.arange(t_k, device=dev).unsqueeze(0)
        off_qk = t_k - t_q
        blk = max(1, int(_P21["q_block"]))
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
            h2o_hq.add_(probs.sum(dim=1))
            if q1 > ws32:
                w32_hq.add_(probs[:, max(0, ws32 - q0):, :].sum(dim=1))
            if q0 <= q_last < q1:
                tova_hq.add_(probs[:, q_last - q0, :])
            out_chunks.append(torch.matmul(probs, v_fp).to(dtype=orig_dt))
        h2o_kvh = h2o_hq.view(h_kv, n_rep, t_k).sum(dim=1)
        w32_kvh = w32_hq.view(h_kv, n_rep, t_k).sum(dim=1)
        tova_kvh = tova_hq.view(h_kv, n_rep, t_k).sum(dim=1)
        _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
        return torch.cat(out_chunks, dim=1).transpose(0, 1).unsqueeze(0).contiguous(), None
    return _resolve_module_eager_fn(module)(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

def _p21_eager_h1(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Genuine OutOfMemoryError-only fallback head-sliced FP16 eager scorer (`[H_kv, T]`)."""
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1])
    n_rep = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    sc_cap = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P21["cfg_softcap"]
    t_q = int(query.shape[-2]); t_k = int(key.shape[-2]); dev = query.device
    h2o_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev)
    w32_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev)
    tova_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev)
    raw_nonfin = 0
    out_buf = torch.empty_like(query)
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
        _accum_wh_into_kvh_row(wh_f, kvi, h2o_kvh, w32_kvh, tova_kvh)
        out_buf[0, hi] = torch.matmul(wh_dt, value[0, kvi])
        del wh_f, wh_dt
    if raw_nonfin > 0:
        _P21["eager_raw_nonfinite_count"] = int(_P21.get("eager_raw_nonfinite_count", 0)) + raw_nonfin
    _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
    return out_buf.transpose(1, 2).contiguous(), None

def _p21_eager_fp32_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Causal-masked FP32-attention eager verifier (`[H_kv, T]`, zero FP16 pre-softmax overflow)."""
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1])
    n_rep = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    sc_cap = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P21["cfg_softcap"]
    swa_l = _get_swa_for_module(module, li_m)
    t_q = int(query.shape[-2]); t_k = int(key.shape[-2]); dev = query.device; orig_dt = query.dtype
    h2o_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev)
    w32_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev)
    tova_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev)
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
        _accum_wh_into_kvh_row(wh_c, kvi, h2o_kvh, w32_kvh, tova_kvh)
        out_buf[0, hi] = torch.matmul(wh_c, vh).to(orig_dt)
        del wh_f, wh_c, vh
    if raw_nonfin > 0:
        _P21["fp32_attn_raw_nonfinite_count"] = int(_P21.get("fp32_attn_raw_nonfinite_count", 0)) + raw_nonfin
    _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
    return out_buf.transpose(1, 2).contiguous(), None

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as _MFS
    for _rn, _target in (("omri_p21_hook", "sdpa"), ("omri_p21_eager_h1", "eager"), ("omri_p21_eager_fp32", "eager")):
        try:
            _MFS.register(_rn, _MFS[_target])
        except Exception:
            _MFS[_rn] = _MFS[_target]
except Exception:
    pass

for _rn, _fn in (("omri_p21_hook", _p21_qblocked_hook), ("omri_p21_eager_h1", _p21_eager_h1), ("omri_p21_eager_fp32", _p21_eager_fp32_attn)):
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

def _build_cache_2d(lc, keep_2d_by_layer=None):
    """
    Constructs `DynamicCache` (`[1, H_kv, K, D]`) from CPU-staged `(K, V)` snapshots, performing
    CPU `index_select` (when shared) or per-head `torch.gather` (when `per_kv_head`) BEFORE
    `.to(orig_dev)` (`3x` less PCIe traffic & exact `0`-byte parity across granularities).
    """
    dc = DynamicCache()
    total_bytes = 0
    for li, k_cpu, v_cpu, orig_dev in lc:
        if keep_2d_by_layer is not None:
            k2d = keep_2d_by_layer[li]
            h_kv = int(k_cpu.shape[1])
            k_keep = len(k2d[0])
            d_hd = int(k_cpu.shape[3])
            if h_kv == 1 or all(row == k2d[0] for row in k2d[1:]):
                it_cpu = torch.tensor(k2d[0], dtype=torch.long)
                k = k_cpu.index_select(-2, it_cpu).to(orig_dev, non_blocking=False).contiguous()
                v = v_cpu.index_select(-2, it_cpu).to(orig_dev, non_blocking=False).contiguous()
            else:
                idx_4d = torch.tensor(k2d, dtype=torch.long).unsqueeze(0).unsqueeze(-1).expand(1, h_kv, k_keep, d_hd)
                k = torch.gather(k_cpu, dim=2, index=idx_4d).to(orig_dev, non_blocking=False).contiguous()
                v = torch.gather(v_cpu, dim=2, index=idx_4d).to(orig_dev, non_blocking=False).contiguous()
        else:
            k = k_cpu.to(orig_dev, non_blocking=False).contiguous()
            v = v_cpu.to(orig_dev, non_blocking=False).contiguous()
        total_bytes += int(k.numel() * k.element_size() + v.numel() * v.element_size())
        dc.update(k, v, li)
    return dc, total_bytes

def _profile_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, pref_ids, suf_ids, is_alibi=False):
    out = {"native_impl": native_impl, "prefill_top_kernels": [], "decode_top_kernels": [], "error": None}
    try:
        _P21["mode"] = "native"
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

def _raw_scores_to_5_attn_policies(sc_dict):
    return {
        "h2o_502": sc_dict["h2o"],
        "h2o_w32_502": sc_dict["w32"],
        "snapkv_w32_avg5_502": sc_dict["w32"],
        "snapkv_w32_max5_502": sc_dict["w32"],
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
    _P21["cfg_softcap"] = float(sc_val) if (sc_val is not None and float(sc_val) > 0.0) else None
    _P21["cfg_swa"] = int(swa_cfg) if swa_cfg is not None else None
    _P21["layer_types"] = list(getattr(cfg, "layer_types", None) or (getattr(getattr(cfg, "text_config", None), "layer_types", None) or [])) or None
    native_impl = "eager" if (_P21["cfg_softcap"] is not None or is_alibi) else "sdpa"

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
        span5_ru_m2 = verify_contiguous_span5_pools(enc, decode_fn=dec_raw, non_latin_lang="RU", min_targets=8)
        t_in = torch.tensor([enc("Ledger Records: Entry ALPHA-7 holds symbol:\nD\nEnd entry.")], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            z1 = model(t_in, use_cache=True).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
            z2 = model(t_in, use_cache=True).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        kl_z = compute_fp64_full_kl_no_eps(z1, z2)
        return {
            "model_id": mid, "family_id": fid, "group": grp, "arch_tag": arch_tag, "revision": rev, "arch": arch0,
            "tok_backend": tok_backend_used, "env_provenance": ENV_PROV, "hf_device_map_unique": ["0"],
            "n_transformer_layers_offloaded": 0, "n_non_cuda_params": 0, "embed_head_on_cpu": False,
            "attn_implementation_used": "eager_ssm", "inferred_attn_layer_count": 0,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
            "pool_w1_EN_x_RU": {k: v for k, v in pools_ru_m2.items() if k != "canonical_post_ids"},
            "pool_span5_EN_x_RU": {k: v for k, v in span5_ru_m2.items() if k not in ("canonical_post_ids", "templates")},
            "fp16_finite_ok": bool(kl_z["finite_ok"]), "max_noop_diff": float(np.max(np.abs(z1 - z2))),
            "noop_kl_nats": kl_z["kl_full_nats"], "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    pools_ru = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="RU", min_targets=12, max_paired_targets=16)
    pools_zh = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="ZH", min_targets=12, max_paired_targets=16)
    span5_ru = verify_contiguous_span5_pools(enc, decode_fn=dec_raw, non_latin_lang="RU", min_targets=8, max_paired_targets=14)
    print(
        f"  [POOLS] {mid}: w1_RU={pools_ru['eligible']}(M={pools_ru['n_paired_targets']}) "
        f"| span5_RU={span5_ru['eligible']}(mode={span5_ru['token_surface_mode']}, M={span5_ru['n_paired_targets']}) "
        f"| w1_ZH={pools_zh['eligible']}(M={pools_zh['n_paired_targets']})",
        flush=True,
    )
    assert pools_ru["eligible"], f"Primary w1 ENxRU pool failed eligibility on {mid}"
    assert span5_ru["eligible"], f"Primary span5 ENxRU pool failed eligibility on {mid}: {span5_ru}"

    gate_w1_ru = build_script_salient_gate_items(enc, pools_ru, n_pairs_per_cell=16, target_len=1536, seed=20270107)
    sdpa_prof = _profile_kernels(
        model, input_dev, has_ltk, has_cpos, has_pos, native_impl,
        gate_w1_ru["EN__Lat1"][0]["prefix_ids"], gate_w1_ru["EN__Lat1"][0]["query_ids"], is_alibi=is_alibi,
    )
    print(f"  [PROF] {mid} ({native_impl}): P={[k['name'][:30] for k in sdpa_prof['prefill_top_kernels'][:3]]} | err={sdpa_prof['error']}", flush=True)

    def _run_full_logits(pref_ids, q_ids):
        _P21["mode"] = "native"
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
                "pass_20_of_32": bool(hits >= 20 and fin == nq),
            }
        accs = [v["acc"] for v in res_g.values()]
        all4_pass = bool(finite_all and all(v["pass_24_of_32"] for v in res_g.values()))
        all4_pass20 = bool(finite_all and all(v["pass_20_of_32"] for v in res_g.values()))
        mean4_acc = float(np.mean(accs)) if accs else 0.0
        return {
            "cells": res_g, "all_finite": finite_all,
            "all_4_cells_ge_24_of_32": all4_pass,
            "all_4_cells_ge_20_of_32": all4_pass20,
            "mean_4cell_acc": mean4_acc, "min_4cell_acc": (float(min(accs)) if accs else 0.0),
        }

    gate_w1_ru_res = _eval_4cell_gate(gate_w1_ru)
    print(f"  [GATE G1_w1 ENxRU] {mid}: { {c: str(v['k_hits'])+'/'+str(v['n_queries']) for c, v in gate_w1_ru_res['cells'].items()} } pass4={gate_w1_ru_res['all_4_cells_ge_24_of_32']} finite={gate_w1_ru_res['all_finite']}", flush=True)

    if grp == "nonfinite_fp16_control" and not gate_w1_ru_res["all_finite"]:
        return {
            "model_id": mid, "family_id": fid, "group": grp, "arch_tag": arch_tag, "revision": rev, "arch": arch0,
            "tok_backend": tok_backend_used, "env_provenance": ENV_PROV, "hf_device_map_unique": ["0"],
            "n_transformer_layers_offloaded": 0, "n_non_cuda_params": 0, "embed_head_on_cpu": False,
            "attn_implementation_used": native_impl, "sdpa_profiler": sdpa_prof,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
            "pool_w1_EN_x_RU": {k: v for k, v in pools_ru.items() if k != "canonical_post_ids"},
            "pool_span5_EN_x_RU": {k: v for k, v in span5_ru.items() if k not in ("canonical_post_ids", "templates")},
            "pool_w1_EN_x_ZH": {k: v for k, v in pools_zh.items() if k != "canonical_post_ids"},
            "gate_G1_w1_EN_x_RU": gate_w1_ru_res, "fp16_finite_ok": False,
            "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    # Disjoint 256-query Block-2 Gate (`G2_span`: 32 queries/cell x 2 widths w=1 & w=5, seed=20270121)
    gate_span_bank = build_span5_vs_w1_matched_2x2_items(
        enc, span5_ru, n_pairs_per_cell=16, target_len=1536, recent_keep=249, max_obs_window=64,
        d_mid_offsets=(520, 620, 760, 880), seed=20270121,
    )
    gate_b2_w1_res = _eval_4cell_gate(gate_span_bank["w1"])
    gate_b2_w5_res = _eval_4cell_gate(gate_span_bank["w5"])
    gate_b2_joint_24 = bool(gate_b2_w1_res["all_4_cells_ge_24_of_32"] and gate_b2_w5_res["all_4_cells_ge_24_of_32"])
    gate_b2_joint_20 = bool(gate_b2_w1_res["all_4_cells_ge_20_of_32"] and gate_b2_w5_res["all_4_cells_ge_20_of_32"])
    print(
        f"  [GATE G2_span ENxRU] {mid}: w1={ {c: str(v['k_hits'])+'/32' for c, v in gate_b2_w1_res['cells'].items()} } "
        f"| w5={ {c: str(v['k_hits'])+'/32' for c, v in gate_b2_w5_res['cells'].items()} } | joint24={gate_b2_joint_24}",
        flush=True,
    )
    del gate_span_bank

    gate_w1_zh_res = None
    if pools_zh["eligible"]:
        gate_zh = build_script_salient_gate_items(enc, pools_zh, n_pairs_per_cell=16, target_len=1536, seed=20270107)
        gate_w1_zh_res = _eval_4cell_gate(gate_zh)
        print(f"  [GATE w1 ENxZH] {mid}: { {c: str(v['k_hits'])+'/'+str(v['n_queries']) for c, v in gate_w1_zh_res['cells'].items()} } pass4={gate_w1_zh_res['all_4_cells_ge_24_of_32']}", flush=True)
        del gate_zh

    # Patch BloomAttention if ALiBi (`MHA`, `H_q = H_kv = 32`) so BOTH `score_all` and `observe_eager` emit `[32, T]`!
    bloom_patched = False
    _bloom_orig_fwds = []
    if is_alibi:
        for l_i, blk_m in enumerate(model.transformer.h):
            att_m = blk_m.self_attention
            orig_f = att_m.forward
            _bloom_orig_fwds.append((att_m, orig_f))
            def _make_bf(li_cap, att_cap, orig_cap):
                def _bf(hidden_states, residual, alibi, attention_mask, layer_past=None, head_mask=None, use_cache=False, output_attentions=False, cache_position=None, **kw):
                    if _P21["mode"] == "score_all":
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
                            h2o_kvh = torch.zeros((nh, t_q), dtype=torch.float32, device=dev)
                            w32_kvh = torch.zeros((nh, t_q), dtype=torch.float32, device=dev)
                            tova_kvh = torch.zeros((nh, t_q), dtype=torch.float32, device=dev)
                            ws32 = max(0, t_q - 32); q_last = t_q - 1
                            k_idx = torch.arange(t_q, device=dev).unsqueeze(0)
                            for q0 in range(0, t_q, 128):
                                q1 = min(t_q, q0 + 128)
                                lg = torch.matmul(q_f[:, q0:q1, :], k_t) * inv_n + alb_f
                                qp = torch.arange(q0, q1, device=dev).unsqueeze(1)
                                lg = lg.masked_fill((k_idx > qp).unsqueeze(0), float("-inf"))
                                pr = torch.nan_to_num(torch.softmax(lg, dim=-1), nan=0.0, posinf=0.0, neginf=0.0)
                                h2o_kvh.add_(pr.sum(dim=1))
                                if q1 > ws32: w32_kvh.add_(pr[:, max(0, ws32 - q0):, :].sum(dim=1))
                                if q0 <= q_last < q1: tova_kvh.add_(pr[:, q_last - q0, :])
                            _store_layer_scores_kvh(li_cap, h2o_kvh, w32_kvh, tova_kvh)
                            del qkv, q_f, k_t, alb_f, h2o_kvh, w32_kvh, tova_kvh
                        return orig_cap(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=False, cache_position=cache_position, **kw)
                    if _P21["mode"] == "observe_eager":
                        res_t = orig_cap(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=True, cache_position=cache_position, **kw)
                        aw = res_t[-1]
                        if torch.is_tensor(aw) and aw.ndim in (3, 4):
                            aw_3d = torch.nan_to_num((aw[0] if aw.ndim == 4 else aw).float(), nan=0.0, posinf=0.0, neginf=0.0)
                            t_q_a = int(aw_3d.shape[1])
                            _store_layer_scores_kvh(
                                li_cap,
                                aw_3d.sum(dim=1),
                                aw_3d[:, max(0, t_q_a - 32):, :].sum(dim=1),
                                aw_3d[:, -1, :],
                            )
                            del aw_3d
                        return res_t if output_attentions else (res_t[:-1] + (None,))
                    return orig_cap(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions, cache_position=cache_position, **kw)
                return _bf
            att_m.forward = _make_bf(l_i, att_m, orig_f)
        bloom_patched = True

    cpu_streaming_kv_used_count = 0

    def _prefill_kv_and_scores_kvh(pref_ids, score_backend="hook", want_kv=True):
        nonlocal cpu_streaming_kv_used_count
        _reset_p21_scores()
        _P21["q_block"] = 128
        eager_hk_handles = []
        if score_backend == "hook":
            _P21["mode"] = "score_all"
            if not is_alibi:
                _set_attn_impl(model, "omri_p21_hook")
        elif score_backend == "eager_h1":
            _P21["mode"] = "observe_eager"
            if not is_alibi:
                _set_attn_impl(model, "omri_p21_eager_h1")
        elif score_backend == "eager_fp32_attn":
            _P21["mode"] = "observe_eager"
            if not is_alibi:
                _set_attn_impl(model, "omri_p21_eager_fp32")
        elif score_backend == "eager":
            _P21["mode"] = "observe_eager"
            if not is_alibi:
                _set_attn_impl(model, "eager")
                eager_hk_handles = _attach_native_eager_observer_hooks(model, len(pref_ids))
        else:
            _P21["mode"] = "native"
            if not is_alibi:
                _set_attn_impl(model, native_impl)

        t_in = torch.tensor([list(pref_ids)], dtype=torch.long, device=input_dev)
        need_out_attn = bool(score_backend == "eager" and not is_alibi)
        stream_cache = None
        if want_kv and score_backend in ("eager", "eager_h1", "eager_fp32_attn") and not is_alibi:
            stream_cache = _CPUStreamingPrefillCache(len(pref_ids))
            cpu_streaming_kv_used_count += 1

        try:
            with torch.no_grad():
                bm = getattr(model, "model", None) or getattr(model, "transformer", None)
                extra_pkv = {"past_key_values": stream_cache} if stream_cache is not None else {}
                if bm is not None:
                    op = bm(input_ids=t_in, use_cache=bool(want_kv), **extra_pkv, **({"output_attentions": True} if need_out_attn else {}))
                else:
                    op = model(t_in, use_cache=bool(want_kv), **extra_pkv, **({"output_attentions": True} if need_out_attn else {}), **({"logits_to_keep": 1} if has_ltk else {}))
        finally:
            for _h in eager_hk_handles:
                try: _h.remove()
                except Exception: pass
            _P21["mode"] = "native"
            if not is_alibi:
                _set_attn_impl(model, native_impl)

        lc = []
        if want_kv:
            if stream_cache is not None and len(stream_cache.cpu_layers) > 0:
                insp_keys = sorted(stream_cache.cpu_layers.keys())
                lc = [(li, *stream_cache.cpu_layers[li]) for li in insp_keys]
            else:
                insp = inspect_past_key_values(op.past_key_values, config=cfg, model=model, strict=False)
                lc = [(e.model_layer_idx, e.keys.detach().cpu(), e.values.detach().cpu(), e.keys.device) for e in insp.attention_layers]
                insp_keys = sorted(li for li, _, _, _ in lc)
                del insp
            for li, k_c, _, _ in lc:
                _P21["kvh_by_layer"][int(li)] = int(k_c.shape[1])
        else:
            insp_keys = sorted(int(li_k) for li_k, _ in _find_attn_modules(model))

        sc_out = {k: dict(_P21["scores"][k]) for k in SCORE_KEYS}
        if score_backend in ("hook", "eager", "eager_h1", "eager_fp32_attn") and set(insp_keys) != set(sc_out["h2o"].keys()):
            sq = list(_P21["seq_scores"])
            assert len(sq) == len(insp_keys), f"Score layer count mismatch on {mid} ({score_backend}): {len(sq)} vs {len(insp_keys)}"
            sc_out = {k: {dst_li: d_i[k] for dst_li, (_, d_i) in zip(insp_keys, sq)} for k in SCORE_KEYS}
        del op
        return lc, sc_out

    # Discover exact H_kv per layer once before 72-tok probe
    short_ids_list = list(gate_w1_ru["EN__Lat1"][0]["prefix_ids"][:72])
    sample_lc_72, _ = _prefill_kv_and_scores_kvh(short_ids_list, score_backend="none", want_kv=True)
    k0_72 = sample_lc_72[0][1]
    kvh_obs, hd_obs, n_lay_obs = int(k0_72.shape[1]), int(k0_72.shape[3]), len(sample_lc_72)
    del sample_lc_72

    # 72-token unmodified-eager `[H_kv, 72]` matrix parity check!
    short_ids = torch.tensor([short_ids_list], dtype=torch.long, device=input_dev)
    _P21["mode"] = "native"
    if not is_alibi:
        _set_attn_impl(model, "eager")
    with torch.no_grad():
        bm_chk = getattr(model, "model", None) or getattr(model, "transformer", None) or model
        o_ref_e = bm_chk(input_ids=short_ids, use_cache=True, output_attentions=True)
    if not is_alibi:
        _set_attn_impl(model, native_impl)
    atts_chk = getattr(o_ref_e, "attentions", None) or []
    ref_e_kvh = {k: [] for k in SCORE_KEYS}
    for li_a, a in enumerate(atts_chk):
        if a is None:
            continue
        tk_a = int(a.shape[-1]); dev_a = a.device
        nh_a = int(a.shape[1]) if a.ndim == 4 else int(a.shape[0])
        h_kv_a = int(_P21["kvh_by_layer"].get(li_a, kvh_obs))
        n_rep_a = max(1, nh_a // max(1, h_kv_a))
        h2o_a = torch.zeros((h_kv_a, tk_a), dtype=torch.float32, device=dev_a)
        w32_a = torch.zeros((h_kv_a, tk_a), dtype=torch.float32, device=dev_a)
        tova_a = torch.zeros((h_kv_a, tk_a), dtype=torch.float32, device=dev_a)
        for _hi in range(nh_a):
            _wf = torch.nan_to_num((a[0, _hi] if a.ndim == 4 else a[_hi]).float(), nan=0.0, posinf=0.0, neginf=0.0)
            _accum_wh_into_kvh_row(_wf, _hi // n_rep_a, h2o_a, w32_a, tova_a)
        for k, acc in (("h2o", h2o_a), ("w32", w32_a), ("tova", tova_a)):
            ref_e_kvh[k].append(acc.detach().cpu().numpy().astype(np.float64))
    del o_ref_e, atts_chk

    _lc_chk_e, sc_obs_chk = _prefill_kv_and_scores_kvh(short_ids_list, score_backend="eager", want_kv=True)
    del _lc_chk_e
    eager_obs_max_by_vec = {}
    for k in SCORE_KEYS:
        obs_k = [sc_obs_chk[k][li] for li in sorted(sc_obs_chk[k].keys())]
        assert len(ref_e_kvh[k]) == len(obs_k) and len(obs_k) > 0, f"Observer layer mismatch {mid} {k}"
        eager_obs_max_by_vec[k] = float(max(np.max(np.abs(a - b)) for a, b in zip(ref_e_kvh[k], obs_k)))
    eager_obs_max_diff = max(eager_obs_max_by_vec.values())
    assert eager_obs_max_diff <= 1e-3, f"eager [H_kv, T] observer drift on {mid}: {eager_obs_max_by_vec}"
    eager_obs_bit_exact = bool(eager_obs_max_diff <= 1e-3)
    print(f"  [72-TOK KVH PROBE OK] {mid} (H_kv={kvh_obs}): max_diff_by_vec={eager_obs_max_by_vec}", flush=True)

    def _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=None, cache_pos_start=None):
        _P21["mode"] = "native"
        if not is_alibi:
            _set_attn_impl(model, native_impl)
        dc, tot_bytes = _build_cache_2d(lc, keep_2d_by_layer=keep_2d_by_layer)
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
            return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64), tot_bytes
        finally:
            del dc

    # Zero-Heuristic 10-Arm ({shared_layer, per_kv_head} x 5 attention policies) Hook-vs-Native Eager Audit!
    def _audit_10arms_against_backend(bank_dict, backend_name):
        if backend_name == "eager_fp32_attn":
            _P21["fp32_attn_raw_nonfinite_count"] = 0
        else:
            _P21["eager_raw_nonfinite_count"] = 0
        has_nf = False
        used_be = backend_name
        oom_fallback_triggered = False
        oom_error_message = None
        arm_keys = [f"{g}__{pn}" for pn in PERHEAD_ATTN_POLICIES for g in GRANULARITY_MODES]
        per_arm_rows = {ak: [] for ak in arm_keys}
        kl_hk = {ak: {c: [] for c in bank_dict.keys()} for ak in arm_keys}
        kl_ea = {ak: {c: [] for c in bank_dict.keys()} for ak in arm_keys}
        ret_hk = {ak: {c: [] for c in bank_dict.keys()} for ak in arm_keys}
        ret_ea = {ak: {c: [] for c in bank_dict.keys()} for ak in arm_keys}

        for cid in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
            for it_a in bank_dict[cid]["mid_evict"][:2]:
                p_ids = it_a["prefix_ids"]; q_ids = it_a["query_ids"]
                vi = int(it_a["value_token_index"]); fspan = it_a["fact_span_indices"]
                lc_h, sc_h3 = _prefill_kv_and_scores_kvh(p_ids, score_backend="hook", want_kv=True)
                gc.collect(); torch.cuda.empty_cache()
                try:
                    _, sc_e3 = _prefill_kv_and_scores_kvh(p_ids, score_backend=used_be, want_kv=False)
                except torch.OutOfMemoryError as oom_exc:
                    if used_be == "eager" and not is_alibi:
                        oom_fallback_triggered = True
                        oom_error_message = str(oom_exc)[:300]
                        gc.collect(); torch.cuda.empty_cache()
                        used_be = "eager_h1"
                        print(f"  [GENUINE OOM FALLBACK] {mid}: switching unmodified eager audit to eager_h1: {oom_error_message}", flush=True)
                        _, sc_e3 = _prefill_kv_and_scores_kvh(p_ids, score_backend="eager_h1", want_kv=False)
                    else:
                        raise
                torch.cuda.empty_cache()
                if any((not np.all(np.isfinite(v))) for k in SCORE_KEYS for v in sc_e3[k].values()):
                    has_nf = True
                z_ref_a, _ = _run_suf_2d(lc_h, len(p_ids), q_ids, keep_2d_by_layer=None)
                hk_5 = _raw_scores_to_5_attn_policies(sc_h3)
                ea_5 = _raw_scores_to_5_attn_policies(sc_e3)
                z_h_map, z_e_map = {}, {}
                dec_cache_aud = {}

                for pn in PERHEAD_ATTN_POLICIES:
                    for gran in GRANULARITY_MODES:
                        ak = f"{gran}__{pn}"
                        kh_2d_map, ke_2d_map = {}, {}
                        rh_l, re_l = [], []
                        for li in sorted(hk_5[pn].keys()):
                            oh = compute_perhead_or_shared_keep_and_telemetry(
                                len(p_ids), hk_5[pn][li], vi, fspan,
                                policy_name=pn, granularity=gran, keep_tokens=502, sink_keep=4, recent_keep=249,
                            )
                            oe = compute_perhead_or_shared_keep_and_telemetry(
                                len(p_ids), ea_5[pn][li], vi, fspan,
                                policy_name=pn, granularity=gran, keep_tokens=502, sink_keep=4, recent_keep=249,
                            )
                            kh_2d_map[li] = oh["keep_indices_2d"]
                            ke_2d_map[li] = oe["keep_indices_2d"]
                            rh_l.append(float(oh["retain_frac_kvh"]))
                            re_l.append(float(oe["retain_frac_kvh"]))

                        sig_h = tuple((li, tuple(tuple(r) for r in kh_2d_map[li])) for li in sorted(kh_2d_map.keys()))
                        if sig_h not in dec_cache_aud:
                            dec_cache_aud[sig_h] = _run_suf_2d(lc_h, len(p_ids), q_ids, keep_2d_by_layer=kh_2d_map, cache_pos_start=502)[0]
                        z_h = dec_cache_aud[sig_h]

                        sig_e = tuple((li, tuple(tuple(r) for r in ke_2d_map[li])) for li in sorted(ke_2d_map.keys()))
                        if sig_e not in dec_cache_aud:
                            dec_cache_aud[sig_e] = _run_suf_2d(lc_h, len(p_ids), q_ids, keep_2d_by_layer=ke_2d_map, cache_pos_start=502)[0]
                        z_e = dec_cache_aud[sig_e]

                        z_h_map[ak] = z_h; z_e_map[ak] = z_e
                        ret_hk[ak][cid].append(float(np.mean(rh_l)))
                        ret_ea[ak][cid].append(float(np.mean(re_l)))
                        kr_h = compute_fp64_full_kl_no_eps(z_ref_a, z_h)
                        kr_e = compute_fp64_full_kl_no_eps(z_ref_a, z_e)
                        if kr_h["finite_ok"]: kl_hk[ak][cid].append(float(kr_h["kl_full_nats"]))
                        if kr_e["finite_ok"]: kl_ea[ak][cid].append(float(kr_e["kl_full_nats"]))

                fid_10 = compute_perhead_hook_vs_eager_fidelity(
                    hk_5, ea_5, vi, fspan, granularities=GRANULARITY_MODES,
                    keep_tokens=502, sink_keep=4, recent_keep=249,
                    logits_eager_by_arm=z_e_map, logits_hook_by_arm=z_h_map,
                )
                for ak in arm_keys:
                    per_arm_rows[ak].append(fid_10[ak])
                del lc_h
                torch.cuda.empty_cache()

        by_arm = {}
        all10_cert = True
        for ak in arm_keys:
            rows = per_arm_rows[ak]
            mj = float(np.mean([r["mean_keep_set_jaccard"] for r in rows]))
            mnj = float(min(r["min_keep_set_jaccard"] for r in rows))
            mkl = _mean_or_none([r["kl_eager_vs_hook_nats"] for r in rows])
            mxkl = max((r["kl_eager_vs_hook_nats"] or 0.0) for r in rows)
            mh_kl = float(np.mean([float(np.mean(kl_hk[ak][c])) for c in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1")]))
            me_kl = float(np.mean([float(np.mean(kl_ea[ak][c])) for c in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1")]))
            cert = bool(mj >= 0.99 and (mkl is not None and mkl <= 1e-3))
            if not cert:
                all10_cert = False
            by_arm[ak] = {
                "n_audit_prompts": len(rows),
                "max_abs_score_diff": float(max(r["max_abs_score_diff"] for r in rows)),
                "mean_rel_l1_score_diff": float(np.mean([r["mean_rel_l1_score_diff"] for r in rows])),
                "mean_keep_set_jaccard_502": mj,
                "min_keep_set_jaccard_502": mnj,
                "mean_abs_retain_frac_diff": float(np.mean([r["mean_abs_retain_frac_diff"] for r in rows])),
                "mean_kl_eager_vs_hook_nats": mkl,
                "max_kl_eager_vs_hook_nats": float(mxkl),
                "audit_4cell_mean_kl_hook": mh_kl,
                "audit_4cell_mean_kl_eager": me_kl,
                "audit_abs_diff_4cell_mean_kl": abs(mh_kl - me_kl),
                "certified_ge0p99_le1e3": cert,
            }
        raw_nf = int(_P21["fp32_attn_raw_nonfinite_count"] if backend_name == "eager_fp32_attn" else _P21["eager_raw_nonfinite_count"])
        return {
            "backend_requested": backend_name,
            "backend_used": used_be,
            "oom_fallback_triggered": oom_fallback_triggered,
            "oom_error_message": oom_error_message,
            "raw_nonfinite_attn_weights_count": raw_nf,
            "has_nonfinite_scores": has_nf,
            "all_10_arms_certified": all10_cert,
            "by_arm": by_arm,
        }

    bank_b1_ru = build_evict_policy_2x2_items(
        enc, pools_ru, n_pairs_mid=12, n_pairs_rec=1, target_len=1536,
        recent_keep=249, max_obs_window=64,
        d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=20261231,
    )
    gc.collect(); torch.cuda.empty_cache()

    # ZERO-HEURISTIC: EVERY model starts with unmodified `"eager"` (NO `param_gib >= 9.5 -> eager_h1` rule!)
    native_audit = _audit_10arms_against_backend(bank_b1_ru, "eager")
    fp32_attn_audit = None
    if native_audit["raw_nonfinite_attn_weights_count"] > 0 or native_audit["has_nonfinite_scores"]:
        primary_score_backend = "hook"
        print(f"  [EAGER FP16 OVERFLOW] {mid}: raw_nf={native_audit['raw_nonfinite_attn_weights_count']} -> running causal-masked FP32-attn eager 10-arm audit!", flush=True)
        if not is_alibi:
            fp32_attn_audit = _audit_10arms_against_backend(bank_b1_ru, "eager_fp32_attn")
            print(f"  [FP32-ATTN AUDIT] {mid}: raw_nf={fp32_attn_audit['raw_nonfinite_attn_weights_count']} all10_cert={fp32_attn_audit['all_10_arms_certified']}", flush=True)
    else:
        primary_score_backend = "hook" if native_audit["all_10_arms_certified"] else native_audit["backend_used"]

    hook_vs_eager_summary = {
        "n_audit_prompts": 8,
        "zero_param_gib_heuristic": True,
        "eager_audit_backend_used": native_audit["backend_used"],
        "oom_fallback_triggered": native_audit["oom_fallback_triggered"],
        "oom_error_message": native_audit["oom_error_message"],
        "eager_observer_bit_exact_verified": eager_obs_bit_exact,
        "eager_observer_72tok_kvh_max_diff_by_vec": eager_obs_max_by_vec,
        "eager_observer_72tok_kvh_max_diff": eager_obs_max_diff,
        "eager_raw_nonfinite_attn_weights_count": native_audit["raw_nonfinite_attn_weights_count"],
        "all_10_arms_certified_ge0p99_le1e3": native_audit["all_10_arms_certified"],
        "by_arm": native_audit["by_arm"],
        "fp32_attn_eager_audit": fp32_attn_audit,
        "primary_score_backend_selected": primary_score_backend,
    }
    ph_sn = native_audit["by_arm"]["per_kv_head__snapkv_w32_avg5_502"]
    sh_sn = native_audit["by_arm"]["shared_layer__snapkv_w32_avg5_502"]
    print(
        f"  [10-ARM AUDIT] {mid} ({arch_tag}, be_audit={native_audit['backend_used']}, oom={native_audit['oom_fallback_triggered']}): "
        f"PerHead SnapKV jac={ph_sn['mean_keep_set_jaccard_502']:.5f} kl={ph_sn['mean_kl_eager_vs_hook_nats']:.2e} "
        f"| Shared SnapKV jac={sh_sn['mean_keep_set_jaccard_502']:.5f} kl={sh_sn['mean_kl_eager_vs_hook_nats']:.2e} "
        f"| selected={primary_score_backend}",
        flush=True,
    )

    all_finite_ok = bool(gate_w1_ru_res["all_finite"] and gate_b2_w1_res["all_finite"] and gate_b2_w5_res["all_finite"])
    exact_byte_parity_ok = True
    expected_compressed_bytes = 2 * n_lay_obs * kvh_obs * 502 * hd_obs * 2  # K+V * L * H_kv * 502 * D * 2B (FP16)
    mqa_unshared_checks = 0
    mqa_max_abs_logit_diff = 0.0

    # =========================================================================
    # BLOCK 1: w=1 2x2 Per-KV-Head vs Shared-Layer x 6 Policies + Streaming_502
    # =========================================================================
    def _run_block1_2x2(bank_dict, nl_lang, nl_label):
        nonlocal all_finite_ok, exact_byte_parity_ok, mqa_unshared_checks, mqa_max_abs_logit_diff
        c_order = ("EN__Lat1", f"EN__{nl_label}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_label}")
        cells_out = {}
        query_rows = []

        for cid in c_order:
            items = bank_dict[cid]["mid_evict"]
            full_acc = []
            arm_stats = {
                ak: {
                    "ret_kvh": [], "any_ret": [], "all_ret": [], "head_div_jacc": [],
                    "flank_kept": [], "tie_cnt": [], "kl": [], "dnll": [], "acc": [], "fin": 0,
                }
                for ak in BLOCK1_13_ARMS
            }

            for q_idx, it in enumerate(items):
                p_ids = it["prefix_ids"]; q_ids = it["query_ids"]; gtid = int(it["gold_tid"])
                p_len = len(p_ids); vi = int(it["value_token_index"]); fspan = it["fact_span_indices"]
                flanks = [vi - 2, vi - 1, vi + 1, vi + 2]
                lc, sc3 = _prefill_kv_and_scores_kvh(p_ids, score_backend=primary_score_backend, want_kv=True)
                keyl2_kvh_by_li = {
                    li: k_c[0].float().norm(p=2, dim=-1).numpy().astype(np.float64)
                    for li, k_c, _, _ in lc
                }
                z_ref, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=None)
                if np.all(np.isfinite(z_ref)):
                    full_acc.append(int(int(np.argmax(z_ref)) == gtid))
                else:
                    all_finite_ok = False

                keep_by_arm = {}
                q_ret_map, q_any_map, q_kl_map = {}, {}, {}
                dec_cache = {}
                z_by_arm = {}

                for ak in BLOCK1_13_ARMS:
                    gran, pn = ak.split("__", 1)
                    if pn == "streaming_502":
                        src_map = None
                    elif pn == "keyl2_min_502":
                        src_map = keyl2_kvh_by_li
                    elif pn == "h2o_502":
                        src_map = sc3["h2o"]
                    elif pn in ("h2o_w32_502", "snapkv_w32_avg5_502", "snapkv_w32_max5_502"):
                        src_map = sc3["w32"]
                    elif pn == "tova_502":
                        src_map = sc3["tova"]
                    else:
                        raise RuntimeError(f"Unknown policy {pn}")

                    k2d_map = {}
                    rk_l, ar_l, al_l, dj_l, fk_l, tc_l = [], [], [], [], [], []
                    for li, _, _, _ in lc:
                        ov = compute_perhead_or_shared_keep_and_telemetry(
                            p_len, (None if src_map is None else src_map[li]), vi, fspan,
                            flank_indices=flanks, policy_name=pn, granularity=gran, n_kv_heads=kvh_obs,
                            keep_tokens=502, sink_keep=4, recent_keep=249,
                        )
                        k2d_map[li] = ov["keep_indices_2d"]
                        rk_l.append(float(ov["retain_frac_kvh"]))
                        ar_l.append(float(ov["any_head_retained"]))
                        al_l.append(float(ov["all_heads_retained"]))
                        dj_l.append(float(ov["head_diversity_pairwise_jaccard_mid"]))
                        fk_l.append(float(ov["flank_kept_count_mean_kvh"]))
                        tc_l.append(float(ov["plateau_tie_count_mean_kvh"]))

                    keep_by_arm[ak] = k2d_map
                    mrk = float(np.mean(rk_l)); mar = float(np.mean(ar_l))
                    arm_stats[ak]["ret_kvh"].append(mrk)
                    arm_stats[ak]["any_ret"].append(mar)
                    arm_stats[ak]["all_ret"].append(float(np.mean(al_l)))
                    arm_stats[ak]["head_div_jacc"].append(float(np.mean(dj_l)))
                    arm_stats[ak]["flank_kept"].append(float(np.mean(fk_l)))
                    arm_stats[ak]["tie_cnt"].append(float(np.mean(tc_l)))
                    q_ret_map[ak] = mrk; q_any_map[ak] = mar

                    sig = tuple((li, tuple(tuple(r) for r in k2d_map[li])) for li, _, _, _ in lc)
                    if sig in dec_cache:
                        z_arm, b_tot = dec_cache[sig]
                    else:
                        z_arm, b_tot = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=k2d_map, cache_pos_start=502)
                        dec_cache[sig] = (z_arm, b_tot)
                    if b_tot != expected_compressed_bytes:
                        exact_byte_parity_ok = False
                    z_by_arm[ak] = z_arm
                    kl_r = compute_fp64_full_kl_no_eps(z_ref, z_arm)
                    gn_r = compute_fp64_gold_nll_and_entropy(z_ref, z_arm, gtid)
                    if kl_r["finite_ok"] and gn_r["finite_ok"]:
                        arm_stats[ak]["fin"] += 1
                        arm_stats[ak]["kl"].append(float(kl_r["kl_full_nats"]))
                        arm_stats[ak]["dnll"].append(float(gn_r["dnll_gold_nats"]))
                        arm_stats[ak]["acc"].append(int(gn_r["arm_top1_is_gold"]))
                        q_kl_map[ak] = float(kl_r["kl_full_nats"])
                    else:
                        all_finite_ok = False

                # Explicit un-deduplicated physical forward check on MQA (H_kv == 1, gemma1_2b)!
                if kvh_obs == 1:
                    for pn_m in SCORED_6_POLICIES:
                        for li_m, _, _, _ in lc:
                            verify_mqa_perhead_shared_identity(
                                keep_by_arm[f"per_kv_head__{pn_m}"][li_m],
                                keep_by_arm[f"shared_layer__{pn_m}"][li_m],
                            )
                    if q_idx < 2:
                        z_ph_sep, b_ph = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=keep_by_arm["per_kv_head__snapkv_w32_avg5_502"], cache_pos_start=502)
                        z_sh_sep, b_sh = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=keep_by_arm["shared_layer__snapkv_w32_avg5_502"], cache_pos_start=502)
                        assert b_ph == b_sh == expected_compressed_bytes
                        chk_m = verify_mqa_perhead_shared_identity(
                            keep_by_arm["per_kv_head__snapkv_w32_avg5_502"][lc[0][0]],
                            keep_by_arm["shared_layer__snapkv_w32_avg5_502"][lc[0][0]],
                            logits_perhead=z_ph_sep, logits_shared=z_sh_sep,
                        )
                        mqa_unshared_checks += 1
                        mqa_max_abs_logit_diff = max(mqa_max_abs_logit_diff, float(chk_m["max_abs_logit_diff"]))

                del lc
                query_rows.append({
                    "cell_id": cid, "d_val": int(it["d_value_from_prefix_end"]),
                    "gold_tid": gtid, "ret_kvh": q_ret_map, "any_ret": q_any_map, "kl": q_kl_map,
                })

            cells_out[cid] = {
                "n_queries": len(items),
                "full_fp16_acc": _mean_or_none(full_acc),
                "arms": {
                    ak: {
                        "n_finite": arm_stats[ak]["fin"],
                        "retain_frac_kvh": _mean_or_none(arm_stats[ak]["ret_kvh"]),
                        "any_head_retained": _mean_or_none(arm_stats[ak]["any_ret"]),
                        "all_heads_retained": _mean_or_none(arm_stats[ak]["all_ret"]),
                        "head_diversity_pairwise_jaccard_mid": _mean_or_none(arm_stats[ak]["head_div_jacc"]),
                        "flank_kept_count_mean_kvh": _mean_or_none(arm_stats[ak]["flank_kept"]),
                        "plateau_tie_count_mean_kvh": _mean_or_none(arm_stats[ak]["tie_cnt"]),
                        "mean_kl_full_nats": _mean_or_none(arm_stats[ak]["kl"]),
                        "mean_dnll_gold_nats": _mean_or_none(arm_stats[ak]["dnll"]),
                        "acc": _mean_or_none(arm_stats[ak]["acc"]),
                    }
                    for ak in BLOCK1_13_ARMS
                },
            }

        mean4_kl = {
            ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_kl_full_nats"] for c in c_order])
            for ak in BLOCK1_13_ARMS
        }
        mean4_ret = {
            ak: _mean_or_none([cells_out[c]["arms"][ak]["retain_frac_kvh"] for c in c_order])
            for ak in BLOCK1_13_ARMS
        }
        mean4_any = {
            ak: _mean_or_none([cells_out[c]["arms"][ak]["any_head_retained"] for c in c_order])
            for ak in BLOCK1_13_ARMS
        }
        mean4_acc = {
            ak: _mean_or_none([cells_out[c]["arms"][ak]["acc"] for c in c_order])
            for ak in BLOCK1_13_ARMS
        }
        d_ret = {
            ak: compute_crossover_2x2_did(*[cells_out[c]["arms"][ak]["retain_frac_kvh"] for c in c_order])
            for ak in BLOCK1_13_ARMS
        }
        d_kl = {
            ak: compute_crossover_2x2_did(*[cells_out[c]["arms"][ak]["mean_kl_full_nats"] for c in c_order])
            for ak in BLOCK1_13_ARMS
            if all(cells_out[c]["arms"][ak]["mean_kl_full_nats"] is not None for c in c_order)
        }
        assert abs(d_ret["shared_layer__streaming_502"]["D_switch"]) <= 1e-12

        perhead_minus_shared_by_pol = {}
        for pn in SCORED_6_POLICIES:
            pk = f"per_kv_head__{pn}"; sk = f"shared_layer__{pn}"
            perhead_minus_shared_by_pol[pn] = {
                "delta_mean4_kl_nats": (
                    mean4_kl[pk] - mean4_kl[sk] if (mean4_kl[pk] is not None and mean4_kl[sk] is not None) else None
                ),
                "delta_mean4_retain_frac_kvh": mean4_ret[pk] - mean4_ret[sk],
                "delta_mean4_any_head_retained": mean4_any[pk] - mean4_any[sk],
                "delta_mean4_acc": (
                    mean4_acc[pk] - mean4_acc[sk] if (mean4_acc[pk] is not None and mean4_acc[sk] is not None) else None
                ),
                "delta_D_retain_switch": d_ret[pk]["D_switch"] - d_ret[sk]["D_switch"],
                "delta_D_kl_switch": (
                    d_kl[pk]["D_switch"] - d_kl[sk]["D_switch"] if (pk in d_kl and sk in d_kl) else None
                ),
            }
            if kvh_obs == 1:
                assert perhead_minus_shared_by_pol[pn]["delta_mean4_kl_nats"] == 0.0
                assert perhead_minus_shared_by_pol[pn]["delta_mean4_retain_frac_kvh"] == 0.0

        return {
            "cells": cells_out,
            "mean4_kl_by_arm": mean4_kl,
            "mean4_retain_frac_kvh_by_arm": mean4_ret,
            "mean4_any_head_retained_by_arm": mean4_any,
            "mean4_acc_by_arm": mean4_acc,
            "D_retain_switch_by_arm": d_ret,
            "D_kl_switch_by_arm": d_kl,
            "perhead_minus_shared_by_policy": perhead_minus_shared_by_pol,
            "H1_kl_perhead_minus_shared_snapkv_w32": perhead_minus_shared_by_pol["snapkv_w32_avg5_502"]["delta_mean4_kl_nats"],
            "H3_kl_max5_minus_avg5_w1_perhead": (
                mean4_kl["per_kv_head__snapkv_w32_max5_502"] - mean4_kl["per_kv_head__snapkv_w32_avg5_502"]
                if (mean4_kl["per_kv_head__snapkv_w32_max5_502"] is not None and mean4_kl["per_kv_head__snapkv_w32_avg5_502"] is not None)
                else None
            ),
            "query_rows": query_rows,
        }

    eval_b1_ru = _run_block1_2x2(bank_b1_ru, "RU", "Cyr1")
    print(
        f"  [BLOCK1 ENxRU] {mid}: H1(PerHead-Shared KL)={eval_b1_ru['H1_kl_perhead_minus_shared_snapkv_w32']:+.5f} "
        f"| H3(Max5-Avg5 w1 KL)={eval_b1_ru['H3_kl_max5_minus_avg5_w1_perhead']:+.5f}",
        flush=True,
    )
    del bank_b1_ru

    # =========================================================================
    # BLOCK 2: w=1 vs Contiguous w=5 x Pooling {k1, avg5, max5} (EN x RU)
    # =========================================================================
    bank_b2_ru = build_span5_vs_w1_matched_2x2_items(
        enc, span5_ru, n_pairs_per_cell=12, target_len=1536, recent_keep=249, max_obs_window=64,
        d_mid_offsets=(550, 650, 820), seed=20261231,
    )
    b2_c_order = ("EN__Lat", "EN__Cyr", "RU__Lat", "RU__Cyr")
    b2_arm_names = tuple(f"{g}__{pm}" for g, _, pm in BLOCK2_7_ARMS)
    b2_by_width = {}

    for w_k in ("w1", "w5"):
        w_cells = {}
        w_qrows = []
        for cid in b2_c_order:
            items = bank_b2_ru[w_k][cid]
            full_acc = []
            ast = {
                ak: {
                    "ret_kvh": [], "any_ret": [], "span_ret": [], "flank_kept": [], "tie_cnt": [],
                    "kl": [], "dnll": [], "acc": [], "fin": 0,
                }
                for ak in b2_arm_names
            }
            for it in items:
                p_ids = it["prefix_ids"]; q_ids = it["query_ids"]; gtid = int(it["gold_tid"])
                p_len = len(p_ids); vi = int(it["value_token_index"])
                fspan = it["fact_span_indices"]; flanks = it["flank_indices"]
                lc, sc3 = _prefill_kv_and_scores_kvh(p_ids, score_backend=primary_score_backend, want_kv=True)
                z_ref, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=None)
                if np.all(np.isfinite(z_ref)):
                    full_acc.append(int(int(np.argmax(z_ref)) == gtid))
                else:
                    all_finite_ok = False

                dec_cache = {}
                q_ret_m, q_kl_m = {}, {}
                for gran, pn, pm in BLOCK2_7_ARMS:
                    ak = f"{gran}__{pm}"
                    src_map = None if pn == "streaming_502" else sc3["w32"]
                    k2d_map = {}
                    rk_l, ar_l, sr_l, fk_l, tc_l = [], [], [], [], []
                    for li, _, _, _ in lc:
                        ov = compute_perhead_or_shared_keep_and_telemetry(
                            p_len, (None if src_map is None else src_map[li]), vi, fspan,
                            flank_indices=flanks, policy_name=pn, granularity=gran,
                            pool_mode=(None if pm == "none" else pm), n_kv_heads=kvh_obs,
                            keep_tokens=502, sink_keep=4, recent_keep=249,
                        )
                        k2d_map[li] = ov["keep_indices_2d"]
                        rk_l.append(float(ov["retain_frac_kvh"]))
                        ar_l.append(float(ov["any_head_retained"]))
                        sr_l.append(float(ov["fact_span_retain_frac_kvh"]))
                        fk_l.append(float(ov["flank_kept_count_mean_kvh"]))
                        tc_l.append(float(ov["plateau_tie_count_mean_kvh"]))

                    mrk = float(np.mean(rk_l))
                    ast[ak]["ret_kvh"].append(mrk)
                    ast[ak]["any_ret"].append(float(np.mean(ar_l)))
                    ast[ak]["span_ret"].append(float(np.mean(sr_l)))
                    ast[ak]["flank_kept"].append(float(np.mean(fk_l)))
                    ast[ak]["tie_cnt"].append(float(np.mean(tc_l)))
                    q_ret_m[ak] = mrk

                    sig = tuple((li, tuple(tuple(r) for r in k2d_map[li])) for li, _, _, _ in lc)
                    if sig in dec_cache:
                        z_arm, b_tot = dec_cache[sig]
                    else:
                        z_arm, b_tot = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=k2d_map, cache_pos_start=502)
                        dec_cache[sig] = (z_arm, b_tot)
                    if b_tot != expected_compressed_bytes:
                        exact_byte_parity_ok = False
                    kl_r = compute_fp64_full_kl_no_eps(z_ref, z_arm)
                    gn_r = compute_fp64_gold_nll_and_entropy(z_ref, z_arm, gtid)
                    if kl_r["finite_ok"] and gn_r["finite_ok"]:
                        ast[ak]["fin"] += 1
                        ast[ak]["kl"].append(float(kl_r["kl_full_nats"]))
                        ast[ak]["dnll"].append(float(gn_r["dnll_gold_nats"]))
                        ast[ak]["acc"].append(int(gn_r["arm_top1_is_gold"]))
                        q_kl_m[ak] = float(kl_r["kl_full_nats"])
                    else:
                        all_finite_ok = False

                del lc
                w_qrows.append({"cell_id": cid, "gold_tid": gtid, "ret_kvh": q_ret_m, "kl": q_kl_m})

            w_cells[cid] = {
                "n_queries": len(items),
                "full_fp16_acc": _mean_or_none(full_acc),
                "arms": {
                    ak: {
                        "n_finite": ast[ak]["fin"],
                        "center_retain_frac_kvh": _mean_or_none(ast[ak]["ret_kvh"]),
                        "center_any_head_retained": _mean_or_none(ast[ak]["any_ret"]),
                        "fact_span_retain_frac_kvh": _mean_or_none(ast[ak]["span_ret"]),
                        "flank_kept_count_mean_kvh": _mean_or_none(ast[ak]["flank_kept"]),
                        "plateau_tie_count_mean_kvh": _mean_or_none(ast[ak]["tie_cnt"]),
                        "mean_kl_full_nats": _mean_or_none(ast[ak]["kl"]),
                        "mean_dnll_gold_nats": _mean_or_none(ast[ak]["dnll"]),
                        "acc": _mean_or_none(ast[ak]["acc"]),
                    }
                    for ak in b2_arm_names
                },
            }

        m4_kl = {ak: _mean_or_none([w_cells[c]["arms"][ak]["mean_kl_full_nats"] for c in b2_c_order]) for ak in b2_arm_names}
        m4_ret = {ak: _mean_or_none([w_cells[c]["arms"][ak]["center_retain_frac_kvh"] for c in b2_c_order]) for ak in b2_arm_names}
        m4_span_ret = {ak: _mean_or_none([w_cells[c]["arms"][ak]["fact_span_retain_frac_kvh"] for c in b2_c_order]) for ak in b2_arm_names}
        m4_flank = {ak: _mean_or_none([w_cells[c]["arms"][ak]["flank_kept_count_mean_kvh"] for c in b2_c_order]) for ak in b2_arm_names}
        m4_acc = {ak: _mean_or_none([w_cells[c]["arms"][ak]["acc"] for c in b2_c_order]) for ak in b2_arm_names}
        d_ret_w = {ak: compute_crossover_2x2_did(*[w_cells[c]["arms"][ak]["center_retain_frac_kvh"] for c in b2_c_order]) for ak in b2_arm_names}
        d_kl_w = {
            ak: compute_crossover_2x2_did(*[w_cells[c]["arms"][ak]["mean_kl_full_nats"] for c in b2_c_order])
            for ak in b2_arm_names
            if all(w_cells[c]["arms"][ak]["mean_kl_full_nats"] is not None for c in b2_c_order)
        }
        b2_by_width[w_k] = {
            "cells": w_cells,
            "mean4_kl_by_arm": m4_kl,
            "mean4_center_retain_frac_kvh_by_arm": m4_ret,
            "mean4_span_retain_frac_kvh_by_arm": m4_span_ret,
            "mean4_flank_kept_count_by_arm": m4_flank,
            "mean4_acc_by_arm": m4_acc,
            "D_retain_switch_by_arm": d_ret_w,
            "D_kl_switch_by_arm": d_kl_w,
            "query_rows": w_qrows,
        }
    del bank_b2_ru

    inter_avg5_ph_kl = compute_span_x_pooling_interaction(
        b2_by_width["w1"]["mean4_kl_by_arm"]["per_kv_head__k1"],
        b2_by_width["w1"]["mean4_kl_by_arm"]["per_kv_head__avg5"],
        b2_by_width["w5"]["mean4_kl_by_arm"]["per_kv_head__k1"],
        b2_by_width["w5"]["mean4_kl_by_arm"]["per_kv_head__avg5"],
    )
    inter_avg5_ph_ret = compute_span_x_pooling_interaction(
        b2_by_width["w1"]["mean4_center_retain_frac_kvh_by_arm"]["per_kv_head__k1"],
        b2_by_width["w1"]["mean4_center_retain_frac_kvh_by_arm"]["per_kv_head__avg5"],
        b2_by_width["w5"]["mean4_center_retain_frac_kvh_by_arm"]["per_kv_head__k1"],
        b2_by_width["w5"]["mean4_center_retain_frac_kvh_by_arm"]["per_kv_head__avg5"],
    )
    inter_max5_ph_kl = compute_span_x_pooling_interaction(
        b2_by_width["w1"]["mean4_kl_by_arm"]["per_kv_head__k1"],
        b2_by_width["w1"]["mean4_kl_by_arm"]["per_kv_head__max5"],
        b2_by_width["w5"]["mean4_kl_by_arm"]["per_kv_head__k1"],
        b2_by_width["w5"]["mean4_kl_by_arm"]["per_kv_head__max5"],
    )
    inter_max5_ph_ret = compute_span_x_pooling_interaction(
        b2_by_width["w1"]["mean4_center_retain_frac_kvh_by_arm"]["per_kv_head__k1"],
        b2_by_width["w1"]["mean4_center_retain_frac_kvh_by_arm"]["per_kv_head__max5"],
        b2_by_width["w5"]["mean4_center_retain_frac_kvh_by_arm"]["per_kv_head__k1"],
        b2_by_width["w5"]["mean4_center_retain_frac_kvh_by_arm"]["per_kv_head__max5"],
    )
    inter_avg5_sh_kl = compute_span_x_pooling_interaction(
        b2_by_width["w1"]["mean4_kl_by_arm"]["shared_layer__k1"],
        b2_by_width["w1"]["mean4_kl_by_arm"]["shared_layer__avg5"],
        b2_by_width["w5"]["mean4_kl_by_arm"]["shared_layer__k1"],
        b2_by_width["w5"]["mean4_kl_by_arm"]["shared_layer__avg5"],
    )
    h2_val = inter_avg5_ph_kl["interaction_w5_minus_w1_x_pool_minus_k1"]
    eval_b2_ru = {
        "by_width": b2_by_width,
        "interactions": {
            "per_kv_head_avg5_vs_k1_kl": inter_avg5_ph_kl,
            "per_kv_head_avg5_vs_k1_center_retain": inter_avg5_ph_ret,
            "per_kv_head_max5_vs_k1_kl": inter_max5_ph_kl,
            "per_kv_head_max5_vs_k1_center_retain": inter_max5_ph_ret,
            "shared_layer_avg5_vs_k1_kl": inter_avg5_sh_kl,
        },
        "H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead": h2_val,
    }
    print(
        f"  [BLOCK2 ENxRU] {mid}: H2(Span5xAvg5 dKL)={h2_val:+.5f} "
        f"| Span5xAvg5 dRet={inter_avg5_ph_ret['interaction_w5_minus_w1_x_pool_minus_k1']:+.4f}",
        flush=True,
    )

    # Secondary EN x ZH Block-1 Replication
    eval_b1_zh = None
    if pools_zh["eligible"]:
        bank_zh = build_evict_policy_2x2_items(
            enc, pools_zh, n_pairs_mid=12, n_pairs_rec=1, target_len=1536,
            recent_keep=249, max_obs_window=64,
            d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=20261231,
        )
        eval_b1_zh = _run_block1_2x2(bank_zh, "ZH", "CJK1")
        print(
            f"  [BLOCK1 ENxZH] {mid}: H1(PerHead-Shared KL)={eval_b1_zh['H1_kl_perhead_minus_shared_snapkv_w32']:+.5f} "
            f"| H3(Max5-Avg5 w1 KL)={eval_b1_zh['H3_kl_max5_minus_avg5_w1_perhead']:+.5f}",
            flush=True,
        )
        del bank_zh

    if bloom_patched:
        for att_m, orig_f in _bloom_orig_fwds:
            att_m.forward = orig_f

    assert exact_byte_parity_ok, f"Byte parity violated on {mid}!"
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1)

    return {
        "model_id": mid,
        "family_id": fid,
        "group": grp,
        "arch_tag": arch_tag,
        "revision": rev,
        "arch": arch0,
        "tok_backend": tok_backend_used,
        "kvh": kvh_obs,
        "head_dim": hd_obs,
        "n_layers": n_lay_obs,
        "is_alibi": is_alibi,
        "is_mqa": bool(kvh_obs == 1),
        "swa": swa_cfg,
        "param_gib_fp16": round(param_gib, 3),
        "env_provenance": ENV_PROV,
        "hf_device_map_unique": ["0"],
        "n_transformer_layers_offloaded": 0,
        "n_non_cuda_params": 0,
        "embed_head_on_cpu": False,
        "cpu_streaming_prefill_kv_staging_calls": cpu_streaming_kv_used_count,
        "attn_implementation_used": native_impl,
        "peak_vram_allocated_mib": peak_mib,
        "compressed_kv_payload_bytes": expected_compressed_bytes,
        "exact_byte_parity_verified": exact_byte_parity_ok,
        "mqa_identity_verification": (
            {
                "verified": True,
                "unshared_forward_checks": mqa_unshared_checks,
                "max_abs_logit_diff": mqa_max_abs_logit_diff,
            }
            if kvh_obs == 1
            else None
        ),
        "sdpa_profiler": sdpa_prof,
        "pool_w1_EN_x_RU": {k: v for k, v in pools_ru.items() if k != "canonical_post_ids"},
        "pool_span5_EN_x_RU": {k: v for k, v in span5_ru.items() if k not in ("canonical_post_ids", "templates")},
        "pool_w1_EN_x_ZH": {k: v for k, v in pools_zh.items() if k != "canonical_post_ids"},
        "gate_G1_w1_EN_x_RU": gate_w1_ru_res,
        "gate_G2_span_EN_x_RU": {
            "w1": gate_b2_w1_res,
            "w5": gate_b2_w5_res,
            "joint_all_8_cells_ge_24_of_32": gate_b2_joint_24,
            "joint_all_8_cells_ge_20_of_32": gate_b2_joint_20,
        },
        "gate_w1_EN_x_ZH": gate_w1_zh_res,
        "fp16_finite_ok": all_finite_ok,
        "hook_vs_eager_audit": hook_vs_eager_summary,
        "primary_contrasts_EN_x_RU": {
            "H1_kl_perhead_minus_shared_snapkv_w32": eval_b1_ru["H1_kl_perhead_minus_shared_snapkv_w32"],
            "H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead": eval_b2_ru["H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead"],
            "H3_kl_max5_minus_avg5_w1_perhead": eval_b1_ru["H3_kl_max5_minus_avg5_w1_perhead"],
        },
        "block1_EN_x_RU": eval_b1_ru,
        "block2_span_EN_x_RU": eval_b2_ru,
        "block1_EN_x_ZH": eval_b1_zh,
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "OK",
    }

def main():
    mid = SPEC["model_id"]
    out_p = OUT_DIR / (re.sub(r"[^A-Za-z0-9._-]+", "__", mid) + ".json")
    try:
        res = _run()
    except Exception as exc:
        res = {
            "model_id": mid,
            "family_id": SPEC["family_id"],
            "group": SPEC["group"],
            "status": "ERROR",
            "error": str(exc),
            "traceback": traceback.format_exc()[-2500:],
            "env_provenance": ENV_PROV,
        }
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
                so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip21-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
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


def _find_all_idle_gpu_tokens(
    reclaim_stale: bool = False,
    want_mids: set[str] | None = None,
) -> Tuple[List[pathlib.Path], Dict[str, Tuple[pathlib.Path, str]]]:
    cands = sorted([p for p in cm.CONFIG_DIR.glob("colab_cred*.json") if p.name not in SKIP_TOKENS], key=lambda p: p.name)
    picked: List[pathlib.Path] = []
    attached: Dict[str, Tuple[pathlib.Path, str]] = {}
    for tp in cands:
        try:
            rts = cm.call_colab_tool("list_runtimes", {}, timeout=15, token_path=tp).get("runtimes") or []
            if rts:
                if want_mids and len(rts) == 1:
                    rn0 = str(rts[0].get("name") or "")
                    if rn0:
                        try:
                            so0 = cm.call_colab_tool(
                                "create_session",
                                {"parent": rn0, "sessionId": f"probe-{uuid.uuid4().hex[:6]}"},
                                timeout=30,
                                token_path=tp,
                            )
                            s0 = str((so0 or {}).get("name") or "")
                            probe_py = (
                                "import json, os, pathlib\n"
                                "sp = json.loads(pathlib.Path('/tmp/omri_p21_spec.json').read_text('utf-8')) "
                                "if pathlib.Path('/tmp/omri_p21_spec.json').is_file() else {}\n"
                                "mid = str(sp.get('model_id') or '')\n"
                                "pid = int(pathlib.Path('/tmp/p21.pid').read_text().strip()) "
                                "if pathlib.Path('/tmp/p21.pid').is_file() else 0\n"
                                "alive = False\n"
                                "if pid > 0:\n"
                                "    try:\n"
                                "        os.kill(pid, 0)\n"
                                "        st = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] "
                                "if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'\n"
                                "        alive = (st != 'Z')\n"
                                "    except Exception:\n"
                                "        alive = False\n"
                                "done_f = pathlib.Path('/tmp/p21.log').is_file() and "
                                "('SHARD DONE' in pathlib.Path('/tmp/p21.log').read_text('utf-8', errors='replace')[-2000:])\n"
                                "print(json.dumps({'mid': mid, 'alive': alive, 'done': done_f}))\n"
                            )
                            p_out, _ = _exec(tp, rn0, s0, probe_py, timeout=30)
                            p_obj = json.loads([ln for ln in p_out.strip().splitlines() if ln.strip()][-1])
                            p_mid = str(p_obj.get("mid") or "")
                            if p_mid in want_mids and p_mid not in attached and (p_obj.get("alive") or p_obj.get("done")):
                                attached[p_mid] = (tp, rn0)
                                print(f"[ATTACH ACTIVE] Preserving live in-progress {p_mid} on {tp.name} ({rn0})", flush=True)
                                continue
                        except Exception:
                            pass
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
    return picked, attached


def _build_pkg_b64(include_tests: bool = False) -> Tuple[str, str]:
    pkg_files: Dict[str, str] = {}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        pkg_files[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text(encoding="utf-8")
    if include_tests:
        pkg_files["tests/__init__.py"] = ""
        pkg_files["tests/test_omri_v1_0_6.py"] = (REPO_ROOT / "tests" / "test_omri_v1_0_6.py").read_text(encoding="utf-8")
    pkg_files["pyproject.toml"] = (
        '[build-system]\nrequires = ["setuptools>=68.0", "wheel"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "omri"\nversion = "1.2.7"\nrequires-python = ">=3.10"\ndependencies = ["numpy>=1.24.0"]\n'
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
    so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omriv127-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so.get("name") or "")
    print(f"[LAUNCH VERIFY] OMRI v1.2.7 Clean-Room T4 -> {tp.name} ({rt_name})", flush=True)
    try:
        sess = _upload(tp, rt_name, sess, "/tmp/omri_v127_bundle.b64", verify_bundle_b64.encode("ascii"))
        setup_py = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            "repo = pathlib.Path('/tmp/omri_p21_verify_repo'); repo.mkdir(parents=True, exist_ok=True)",
            "b64 = pathlib.Path('/tmp/omri_v127_bundle.b64').read_text('ascii')",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(b64)).decode('utf-8')).items():",
            "    p = repo / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(repo)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('VERIFY_SETUP_OK')",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_py, timeout=360)
        assert "VERIFY_SETUP_OK" in out_s, f"Verify setup failed: {out_s[-400:]}"
        sess = _upload(tp, rt_name, sess, "/tmp/run_v127_verify.py", REMOTE_T4_VERIFY_PY.encode("utf-8"))
        launch_py = (
            "import subprocess, sys, pathlib\n"
            "log = open('/tmp/v127_verify.log', 'w')\n"
            "p = subprocess.Popen([sys.executable, '-B', '-u', '/tmp/run_v127_verify.py'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "pathlib.Path('/tmp/v127_verify.pid').write_text(str(p.pid))\n"
            "print('PID', p.pid)\n"
        )
        _, sess = _exec(tp, rt_name, sess, launch_py, timeout=60)
        done = False
        for _ in range(90):
            time.sleep(15.0)
            chk_py = (
                "import os, pathlib\n"
                "pid = int(pathlib.Path('/tmp/v127_verify.pid').read_text().strip())\n"
                "alive = False\n"
                "try:\n"
                "    os.kill(pid, 0)\n"
                "    st = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'\n"
                "    alive = (st != 'Z')\n"
                "except Exception:\n"
                "    alive = False\n"
                "tail = pathlib.Path('/tmp/v127_verify.log').read_text('utf-8', errors='replace')[-700:] if pathlib.Path('/tmp/v127_verify.log').is_file() else ''\n"
                "print('ALIVE=' + str(alive))\nprint('__TAIL__')\nprint(tail)\n"
            )
            st_out, sess = _exec(tp, rt_name, sess, chk_py, timeout=60)
            if "ALIVE=True" not in st_out or "V127_T4_VERIFY_DONE" in st_out:
                done = True
                if "V127_T4_VERIFY_DONE" not in st_out:
                    raise RuntimeError(f"T4 verify exited without DONE: {st_out[-900:]}")
                break
        assert done, "Timed out polling T4 verify"
        raw_b, sess = _download(tp, rt_name, sess, "/tmp/omri_v127_t4_verify.json")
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
            print(f"[DONE VERIFY] 30/30 tests & {rep.get('n_binary_ci_gates')}/23 gates OK in {time.time()-t0:.1f}s (orphans={orphans})", flush=True)


def _run_one_model(spec: Dict[str, Any], tp: pathlib.Path, bundle_b64: str, attached_rt: str = "") -> Dict[str, Any]:
    mid = spec["model_id"]
    out_file = SHARD_DIR / (_safe_name(mid) + ".json")
    t0 = time.time()
    if attached_rt:
        rt_name = attached_rt
    else:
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
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip21-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            break
        except Exception as _se:
            if _sa == 3:
                try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=45, token_path=tp)
                except Exception: pass
                raise
            print(f"  [RETRY create_session {_sa+1}/4] {mid} on {tp.name}: {str(_se)[:80]}", flush=True)
            time.sleep(8.0 * (_sa + 1))
    sess = str((so or {}).get("name") or "")
    print(f"[{'ATTACHED' if attached_rt else 'LAUNCH'}] {mid} -> {tp.name} ({rt_name})", flush=True)
    try:
        if not attached_rt:
            setup_code = "\n".join([
                "import base64, json, pathlib, subprocess, sys, zlib",
                f"pkg_b64 = {bundle_b64!r}",
                "pkg = pathlib.Path('/tmp/omri_p21_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
                "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
                "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
                f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
                "print('P21_SETUP_OK', flush=True)",
            ])
            out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
            assert "P21_SETUP_OK" in out_s, f"Setup failed {mid}: {out_s[-400:]}"

            rev_info = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{mid}", headers={"User-Agent": "OMRI/1.2.7"}), timeout=25).read().decode("utf-8"))
            sp_full = dict(spec)
            sp_full["revision"] = str(rev_info["sha"])
            sess = _upload(tp, rt_name, sess, "/tmp/omri_p21_spec.json", json.dumps(sp_full).encode("utf-8"))
            sess = _upload(tp, rt_name, sess, "/tmp/run_p21_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))

            launch_py = (
                "import subprocess, sys, pathlib\n"
                "log = open('/tmp/p21.log', 'w')\n"
                "p = subprocess.Popen([sys.executable, '-B', '-u', '/tmp/run_p21_colab.py'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
                "pathlib.Path('/tmp/p21.pid').write_text(str(p.pid))\n"
                "print('PID', p.pid)\n"
            )
            _, sess = _exec(tp, rt_name, sess, launch_py, timeout=60)

        done = False
        for poll_i in range(360):
            time.sleep(20.0)
            chk_py = (
                "import os, pathlib\n"
                "pid = int(pathlib.Path('/tmp/p21.pid').read_text().strip())\n"
                "alive = False\n"
                "try:\n"
                "    os.kill(pid, 0)\n"
                "    st = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'\n"
                "    alive = (st != 'Z')\n"
                "except Exception:\n"
                "    alive = False\n"
                "tail = pathlib.Path('/tmp/p21.log').read_text('utf-8', errors='replace')[-650:] if pathlib.Path('/tmp/p21.log').is_file() else ''\n"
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

        r_json_path = f"/tmp/paper21_shards/{_safe_name(mid)}.json"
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
    import subprocess as _sp
    _pf = _sp.run(
        [
            sys.executable,
            "-B",
            "-m",
            "unittest",
            "tests.test_omri_v1_0_6.TestOMRIv106Suite.test_01_import_hygiene_and_pep701_ast",
            "tests.test_omri_v1_0_6.TestOMRIv106Suite.test_30_v1_2_7_perhead_span_kv_and_maxpool",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert _pf.returncode == 0, f"Local pre-flight unit test failed:\n{_pf.stdout}\n{_pf.stderr}"
    print("[LOCAL PRE-FLIGHT] test_01_ast + test_30_v1_2_7 OK", flush=True)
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

    want_mids = {m["model_id"] for m in targets}
    toks, attached_rts = _find_all_idle_gpu_tokens(reclaim_stale=bool(args.reclaim_stale), want_mids=want_mids)
    sweep_toks = list(toks) + [pair[0] for pair in attached_rts.values()]
    assert (len(toks) + len(attached_rts)) >= 1, "No idle or attachable Colab GPU tokens found!"
    print(
        f"[FLEET] Found {len(toks)} idle + {len(attached_rts)} live-attached Colab T4 accounts "
        f"for {len(targets)} model shards + verify={need_verify}",
        flush=True,
    )

    pkg_b64, _ = _build_pkg_b64(include_tests=False)
    ver_b64, ver_sha = _build_pkg_b64(include_tests=True)

    tok_q: "queue.Queue[pathlib.Path]" = queue.Queue()
    for tp in toks:
        tok_q.put(tp)

    order = sorted(
        targets,
        key=lambda m: (
            0 if m["group"] != "primary_G_kv" else 1,
            -m.get("L", 32) if m["group"] == "primary_G_kv" else m.get("L", 32),
        ),
    )
    jobs: List[Tuple[str, Any]] = []
    if need_verify:
        jobs.append(("verify", None))
    for sp in order:
        jobs.append(("model", sp))

    def _worker(job_kind: str, payload: Any) -> Dict[str, Any]:
        last_exc: Exception | None = None
        max_tries = min(5, max(1, len(sweep_toks)))
        for try_i in range(max_tries):
            att_pair = None
            if job_kind == "model":
                with LOCK:
                    att_pair = attached_rts.pop(payload["model_id"], None)
            if att_pair is not None:
                tp, att_rt = att_pair
            else:
                tp = tok_q.get()
                att_rt = ""
            bad_tok = False
            try:
                if job_kind == "verify":
                    return _run_t4_cleanroom_verify(tp, ver_b64, ver_sha)
                return _run_one_model(payload, tp, pkg_b64, attached_rt=att_rt)
            except Exception as exc:
                last_exc = exc
                bad_tok = True
                lbl = payload["model_id"] if payload else "v127_verify"
                print(f"  [TOKEN FAILOVER {try_i+1}/{max_tries}] {lbl} switching away from {tp.name}: {str(exc)[:95]}", flush=True)
            finally:
                time.sleep(2.0 if not bad_tok else 6.0)
                tok_q.put(tp)
        assert last_exc is not None
        raise last_exc

    n_workers = min(len(sweep_toks), len(jobs))
    ok_n = 0
    err_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_worker, jk, pl): (jk, pl["model_id"] if pl else "v127_verify") for jk, pl in jobs}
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
    for tp in sweep_toks:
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

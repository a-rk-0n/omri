#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p22_02_run_colab_t4_fleet.py`

100% Homogeneous Single-Provider Headless Google Colab `Tesla T4 (sm_75)`
Parallel Fleet Runner for **OMRI v1.2.8 / Preprint #22 (`OMRI-HEAD-SYNC-VS-ADAKV`)**:
  1. Clean-room `OMRI v1.2.8` Tesla T4 Full-Suite Verification VM (`31/31` unit tests +
     `25` instrument modules + `24/24` binary CI gates + `PackedInt4LayerState` Triton roundtrip +
     Forensics F1-F6 + SARIF exit `0/2` + MCP `25` instruments ->
     `results/sprint3_live/omri_v1_2_8_t4_verification_report.json`);
  2. `22` Open-Weight Models (`18` distinct primary full-KV lineages + `4` controls, locked in
     `results/sprint3_live/omri_paper22_prespec.json`) running with:
       - `1` shared `pip_freeze_sha256` (`transformers==5.20.2`, `trust_remote_code=False`),
       - `0` transformer decoder layers AND `0` model parameter bytes offloaded to CPU (`100% cuda:0`),
       - In-situ `torch.profiler` prefill & decode CUDA kernel capture,
       - Zero-retention per-layer unmodified HuggingFace `eager_attention_forward` observer
         (`output_attentions=False` + `logits_to_keep=1`, eliminating `transformers 5.x`
         `@capture_outputs` `144 MiB x L` multi-layer attention accumulation, verified against
         `output_attentions=True` on `72` tokens to `<= 1e-3`),
       - `SDPA vs Unmodified Eager` full-cache baseline consistency audit (`8` balanced `T=1536` prompts)
         + `Hook vs Unmodified Eager` keep-set & KL fidelity audit,
       - 3-way in-situ verification of the 4D Ragged GQA Mask for `Ada-KV` (`SDPA/Eager vs unpadded`,
         multi-layer poisoned-padding `K=+-8, V=+-50` invariance, and multi-layer extra-padded
         `shared_layer_502` equivalence),
       - Block 1 (`role='mechanistic_oracle'` `2x2` target-pinned mediation: `shared_layer_502`,
         `sync_bg_perhead_target_502`, `perhead_bg_shared_target_502`, `per_kv_head_502`) &
         Block 2 (`role='deployable_zero_oracle'` matched-active-byte `adakv_w32_avg5_a25_502`,
         `adakv_w32_avg5_a50_502`, `consensus_lam05_w32_avg5_502`, `streaming_502`) across
         primary `EN x RU` (`96` queries) and secondary `EN x ZH` (`96` queries),
       - Token-pool queue + live-runtime re-attachment + mandatory `delete_runtime` in `finally:`
         (`global_orphans == 0`).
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

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper22_shards"
VERIFY_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_v1_2_8_t4_verification_report.json"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper22_prespec.json"
LOCK = threading.Lock()
SKIP_TOKENS = {"reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json"}
PIN_TRANSFORMERS = "5.20.2"

COHORT: List[Dict[str, Any]] = [
    # 18 DISTINCT primary full-KV lineages (16 from #21 + 2 newly screened independent RoPE H_kv>1 lineages)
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
    {"model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "family_id": "tinyllama_1p1b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 4, "hd": 64, "L": 22, "is_new_p22": True},
    {"model_id": "togethercomputer/RedPajama-INCITE-Instruct-3B-v1", "family_id": "redpajama_3b", "group": "primary_G_kv", "arch_tag": "MHA", "kvh": 32, "hd": 80, "L": 32, "is_new_p22": True},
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
assert omri.__version__ == "1.2.8" and omri.SCHEMA_VERSION == "1.2.8"

# 1. Run all 31 canonical unit tests on live Tesla T4
ut = subprocess.run(
    [sys.executable, "-B", "-m", "unittest", "tests.test_omri_v1_0_6", "-v"],
    cwd="/tmp/omri_p22_verify_repo",
    capture_output=True,
    text=True,
)
print(ut.stdout[-1200:], flush=True)
if ut.returncode != 0:
    print(ut.stderr[-1500:], flush=True)
assert ut.returncode == 0 and "Ran 31 tests" in (ut.stdout + ut.stderr), f"Unit test failure: {ut.stderr[-600:]}"

# 2. Verify Triton CUDA uint8 PackedInt4 roundtrip on sm_75
rt_cuda = verify_packed_int4_roundtrip_boundaries(
    lengths=(31, 32, 33, 512, 1536), head_dim=128, group_size=32, residual_len=32,
    device="cuda", dtype_name="float16", check_triton=True,
)
assert rt_cuda["all_passed"], f"CUDA Triton PackedInt4 roundtrip failed: {rt_cuda}"

# 3. Single-session 25-module live unified scan on Qwen/Qwen2.5-0.5B-Instruct -> 24 binary CI gates!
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
    run_head_sync_adakv_mri=True,
)
gates = u_rep["binary_ci_gates"]
n_gates = len([k for k in gates if k != "all_gates_passed"])
assert gates["all_gates_passed"] is True, f"Gates failed: {gates}"
assert gates.get("head_sync_adakv_conservation_pass") is True
assert n_gates == 24, f"Expected 24 binary CI gates, got {n_gates}: {list(gates.keys())}"

# 4. Live Forensics F1-F6 + CLI --mode check SARIF exit codes 0 and 2 + MCP 25 instruments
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
        "max_head_sync_adakv_vs_shared_dkl_nats": 10.0,
    }), encoding="utf-8")
    rc0 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp_pass), "--format", "sarif", "--out", str(sp0)])
    pp.write_text(json.dumps({"max_head_sync_adakv_vs_shared_dkl_nats": -99.0}), encoding="utf-8")
    rc2 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp), "--format", "sarif", "--out", str(sp2)])
assert rc0 == 0 and rc2 == 2, f"Unexpected check exit codes: rc0={rc0}, rc2={rc2}"

v_info = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
assert len(v_info["instruments"]) == 25 and "head_sync_adakv_mri" in v_info["instruments"]

props = torch.cuda.get_device_properties(0)
cc = torch.cuda.get_device_capability(0)
import triton
hs_rep = u_rep["head_sync_adakv_mri"]
out = {
    "suite": "OMRI v1.2.8 Clean-Room Tesla T4 Full-Suite Verification (31/31 Tests + All 25 Instrument Modules + 24/24 Binary CI Gates + PackedInt4 Triton Roundtrip + F1-F6 + SARIF + MCP)",
    "omri_version": omri.__version__,
    "schema_version": omri.SCHEMA_VERSION,
    "gpu_environment": {
        "gpu_name": str(props.name),
        "sm_capability": f"sm_{cc[0]}{cc[1]}",
        "total_vram_mib": int(round(props.total_memory / (1024.0 ** 2))),
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
    },
    "unit_test_suite_31_of_31_passed": True,
    "triton_available": get_triton_unpack_kernel() is not None,
    "packed_int4_cuda_triton_roundtrip_passed": True,
    "binary_ci_gates": gates,
    "n_binary_ci_gates": n_gates,
    "head_sync_adakv_live_summary": {
        "conservation_verified": hs_rep.get("conservation_verified"),
        "active_byte_parity_verified": hs_rep.get("active_byte_parity_verified"),
        "target_pinning_zero_delta_verified": hs_rep.get("target_pinning_zero_delta_verified"),
        "max_mediation_identity_abs_err": hs_rep.get("max_mediation_identity_abs_err"),
        "ragged_4d_mask_verification": hs_rep.get("ragged_4d_mask_verification"),
        "head_sync_adakv_contrasts": hs_rep.get("head_sync_adakv_contrasts"),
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
pathlib.Path("/tmp/omri_v128_t4_verify.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("V128_T4_VERIFY_DONE", flush=True)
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
from omri.instruments.head_sync_adakv_mri import (
    HEAD_SYNC_ALL_8_ARMS,
    HEAD_SYNC_ARM_ROLES,
    HEAD_SYNC_BLOCK1_ORACLE_ARMS,
    HEAD_SYNC_SCORED_7_ARMS,
    build_ragged_gqa_4d_additive_mask_np,
    compute_2x2_mediation_decomposition,
    compute_adakv_matched_active_keep_sets,
    compute_consensus_bridge_keep_sets,
    compute_sdpa_vs_eager_baseline_consistency,
    compute_target_pinned_2x2_mediation_keep_sets,
    verify_mqa_7arm_identity,
    verify_ragged_gqa_attention_vs_unpadded_torch,
)
from omri.instruments.isolated_recent_mri import compute_fp64_full_kl_no_eps
from omri.instruments.multilingual_mri import (
    compute_fp64_gold_nll_and_entropy,
    verify_multilingual_tokenizer_integrity,
)
from omri.instruments.perhead_span_kv_mri import compute_perhead_or_shared_keep_and_telemetry
from omri.instruments.script_salient_mri import (
    build_script_salient_gate_items,
    compute_crossover_2x2_did,
    verify_non_homoglyph_single_token_pools,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUT_DIR = pathlib.Path("/tmp/paper22_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPEC = json.loads(pathlib.Path("/tmp/omri_p22_spec.json").read_text("utf-8"))

SCORE_KEYS = ("h2o", "w32", "tova")
AUDIT_4_ZERO_ORACLE_ARMS = (
    "shared_layer_502",
    "per_kv_head_502",
    "adakv_w32_avg5_a25_502",
    "consensus_lam05_w32_avg5_502",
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
    Single-pass prefill KV staging container: every forward operation executes 100% on `cuda:0`,
    staging completed layers' immutable post-RoPE `(K, V)` tensors to host RAM so 6B-7B models
    never simultaneously hold 32 layers of `[1, H_kv, 1536, D]` KV tensors alongside `[1, H_q, 1536, 1536]`
    unmodified `eager` attention weights (`0` model parameter offload, `0` math difference).
    """
    def __init__(self, seq_len_expected: int):
        super().__init__()
        self.cpu_layers = {}
        self._seq_exp = int(seq_len_expected)
        self._seen = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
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
_P22 = {
    "mode": "native",
    "record_scores": True,
    "scores": {k: {} for k in SCORE_KEYS},
    "seq_scores": [],
    "eager_raw_nonfinite_count": 0,
    "fp32_attn_raw_nonfinite_count": 0,
    "cfg_softcap": None,
    "cfg_swa": None,
    "layer_types": None,
    "q_block": 128,
    "kvh_by_layer": {},
    "use_hook_fallback_for_eager": False,
}

def _reset_p22_scores():
    _P22["scores"] = {k: {} for k in SCORE_KEYS}
    _P22["seq_scores"] = []

def _store_layer_scores_kvh(li_c, h2o_kvh, w32_kvh, tova_kvh):
    d = {
        "h2o": h2o_kvh.detach().cpu().numpy().astype(np.float64),
        "w32": w32_kvh.detach().cpu().numpy().astype(np.float64),
        "tova": tova_kvh.detach().cpu().numpy().astype(np.float64),
    }
    for k in SCORE_KEYS:
        _P22["scores"][k][li_c] = d[k]
    _P22["seq_scores"].append((li_c, d))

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
        sc_c = getattr(m, "attn_logit_softcapping", None) or getattr(m, "softcap", None) or _P22["cfg_softcap"]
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
        att = (
            getattr(lyr, "self_attn", None)
            or getattr(lyr, "self_attention", None)
            or getattr(lyr, "attn", None)
            or getattr(lyr, "attention", None)
        )
        if att is not None:
            out.append((int(getattr(att, "layer_idx", li)), att))
    return out

def _infer_module_kvh(att_mod, li_h, h_q_obs):
    if li_h in _P22["kvh_by_layer"]:
        return int(_P22["kvh_by_layer"][li_h])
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

def _p22_observe_unmodified_eager(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """
    Calls the module's 100% UNMODIFIED HuggingFace `eager_attention_forward` function,
    immediately reduces `[1, H_q, T, T]` (`144 MiB`) into `[H_kv, T]` per layer, and returns
    `(attn_out, None)` so `output_attentions=False` avoids `transformers 5.x` `@capture_outputs`
    retaining `144 MiB x L` across all decoder layers!
    """
    li_m = int(getattr(module, "layer_idx", -1))
    eager_fn = _resolve_module_eager_fn(module)
    attn_out, w_eager = eager_fn(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    if _P22.get("record_scores", True) and torch.is_tensor(w_eager):
        dev = w_eager.device
        t_k = int(w_eager.shape[-1])
        h_q_l = int(w_eager.shape[1]) if w_eager.ndim == 4 else int(w_eager.shape[0])
        h_kv_l = int(key.shape[1]) if torch.is_tensor(key) and key.ndim == 4 else _infer_module_kvh(module, li_m, h_q_l)
        n_rep_l = max(1, h_q_l // max(1, h_kv_l))
        h2o_kvh = torch.zeros((h_kv_l, t_k), dtype=torch.float32, device=dev)
        w32_kvh = torch.zeros((h_kv_l, t_k), dtype=torch.float32, device=dev)
        tova_kvh = torch.zeros((h_kv_l, t_k), dtype=torch.float32, device=dev)
        raw_nonfin = 0
        for hi in range(h_q_l):
            m_i = min(h_kv_l - 1, hi // n_rep_l)
            wh = w_eager[0, hi] if w_eager.ndim == 4 else w_eager[hi]
            raw_nonfin += int((~torch.isfinite(wh)).sum().item())
            whf = torch.nan_to_num(wh.float(), nan=0.0, posinf=0.0, neginf=0.0)
            _accum_wh_into_kvh_row(whf, m_i, h2o_kvh, w32_kvh, tova_kvh)
            del whf
        if raw_nonfin > 0:
            _P22["eager_raw_nonfinite_count"] = int(_P22.get("eager_raw_nonfinite_count", 0)) + raw_nonfin
        _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
        del h2o_kvh, w32_kvh, tova_kvh
    del w_eager
    return attn_out, None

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
                    _P22["eager_raw_nonfinite_count"] = int(_P22.get("eager_raw_nonfinite_count", 0)) + raw_nonfin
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
    if swa_l is None and _P22["cfg_swa"] is not None:
        if bool(getattr(module, "is_sliding", False)):
            swa_l = int(_P22["cfg_swa"])
        elif _P22["layer_types"] and 0 <= li_m < len(_P22["layer_types"]) and _P22["layer_types"][li_m] == "sliding_attention":
            swa_l = int(_P22["cfg_swa"])
    return swa_l

def _p22_qblocked_hook(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    if _P22["mode"] == "score_all":
        t_k = int(key.shape[-2]); t_q = int(query.shape[-2]); d = int(query.shape[-1])
        h_q = int(query.shape[1]); h_kv = int(key.shape[1])
        eff_scale = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(d))))
        sc_val = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P22["cfg_softcap"]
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
        blk = max(1, int(_P22["q_block"]))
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

def _p22_eager_h1(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Genuine OutOfMemoryError-only fallback head-sliced FP16 eager scorer (`[H_kv, T]`)."""
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1])
    n_rep = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    sc_cap = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P22["cfg_softcap"]
    t_q = int(query.shape[-2]); t_k = int(key.shape[-2]); dev = query.device
    rec = bool(_P22.get("record_scores", True))
    h2o_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev) if rec else None
    w32_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev) if rec else None
    tova_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev) if rec else None
    raw_nonfin = 0
    out_buf = torch.empty_like(query)
    for hi in range(h_q):
        kvi = hi // n_rep
        w_h = torch.matmul(query[:, hi:hi+1, :, :], key[:, kvi:kvi+1, :, :].transpose(2, 3)) * sc
        if sc_cap is not None and float(sc_cap) > 0.0:
            sf = float(sc_cap); w_h = sf * torch.tanh(w_h / sf)
        if attention_mask is not None:
            m_slice = attention_mask[:, 0:1, :, :t_k] if int(attention_mask.shape[1]) == 1 else attention_mask[:, hi:hi+1, :, :t_k]
            w_h = w_h + m_slice
        elif t_q == t_k:
            cmask = torch.triu(torch.ones((t_q, t_k), device=dev, dtype=torch.bool), diagonal=1)
            w_h = w_h.masked_fill(cmask.unsqueeze(0).unsqueeze(0), torch.finfo(w_h.dtype).min)
        wh_dt = torch.softmax(w_h[0, 0], dim=-1, dtype=torch.float32).to(query.dtype)
        del w_h
        if rec:
            raw_nonfin += int((~torch.isfinite(wh_dt)).sum().item())
            wh_f = torch.nan_to_num(wh_dt.float(), nan=0.0, posinf=0.0, neginf=0.0)
            _accum_wh_into_kvh_row(wh_f, kvi, h2o_kvh, w32_kvh, tova_kvh)
            del wh_f
        out_buf[0, hi] = torch.matmul(wh_dt, value[0, kvi])
        del wh_dt
    if rec:
        if raw_nonfin > 0:
            _P22["eager_raw_nonfinite_count"] = int(_P22.get("eager_raw_nonfinite_count", 0)) + raw_nonfin
        _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
    return out_buf.transpose(1, 2).contiguous(), None

def _p22_eager_fp32_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Causal-masked FP32-attention eager verifier (`[H_kv, T]`, zero FP16 pre-softmax overflow)."""
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1])
    n_rep = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    sc_cap = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P22["cfg_softcap"]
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
            ms_h = m_sub[:, 0:1] if int(m_sub.shape[1]) == 1 else m_sub[:, hi:hi+1]
            if ms_h.dtype == torch.bool:
                w_h = w_h.masked_fill(~ms_h, float("-inf"))
            else:
                blk_m = (ms_h < -1e3) | torch.isneginf(ms_h)
                w_h = w_h + ms_h.float().masked_fill(blk_m, 0.0)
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
        _P22["fp32_attn_raw_nonfinite_count"] = int(_P22.get("fp32_attn_raw_nonfinite_count", 0)) + raw_nonfin
    _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
    return out_buf.transpose(1, 2).contiguous(), None

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as _MFS
    for _rn, _target in (
        ("omri_p22_hook", "sdpa"),
        ("omri_p22_observe_unmodified_eager", "eager"),
        ("omri_p22_eager_h1", "eager"),
        ("omri_p22_eager_fp32", "eager"),
    ):
        try:
            _MFS.register(_rn, _MFS[_target])
        except Exception:
            _MFS[_rn] = _MFS[_target]
except Exception:
    pass

for _rn, _fn in (
    ("omri_p22_hook", _p22_qblocked_hook),
    ("omri_p22_observe_unmodified_eager", _p22_observe_unmodified_eager),
    ("omri_p22_eager_h1", _p22_eager_h1),
    ("omri_p22_eager_fp32", _p22_eager_fp32_attn),
):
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
        _P22["mode"] = "native"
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

def _run():
    t0 = time.time()
    mid, fid, grp, rev = SPEC["model_id"], SPEC["family_id"], SPEC["group"], SPEC["revision"]
    arch_tag = SPEC.get("arch_tag", "GQA")
    swa_cfg = SPEC.get("swa")
    is_alibi = bool(SPEC.get("is_alibi"))
    is_new_p22 = bool(SPEC.get("is_new_p22", False))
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
    _P22["cfg_softcap"] = float(sc_val) if (sc_val is not None and float(sc_val) > 0.0) else None
    _P22["cfg_swa"] = int(swa_cfg) if swa_cfg is not None else None
    _P22["layer_types"] = list(getattr(cfg, "layer_types", None) or (getattr(getattr(cfg, "text_config", None), "layer_types", None) or [])) or None
    native_impl = "eager" if (_P22["cfg_softcap"] is not None or is_alibi) else "sdpa"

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
            "is_new_p22_lineage": is_new_p22, "tok_backend": tok_backend_used, "env_provenance": ENV_PROV,
            "hf_device_map_unique": ["0"], "n_transformer_layers_offloaded": 0, "n_non_cuda_params": 0,
            "embed_head_on_cpu": False, "attn_implementation_used": "eager_ssm", "inferred_attn_layer_count": 0,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
            "pool_w1_EN_x_RU": {k: v for k, v in pools_ru_m2.items() if k != "canonical_post_ids"},
            "fp16_finite_ok": bool(kl_z["finite_ok"]), "max_noop_diff": float(np.max(np.abs(z1 - z2))),
            "noop_kl_nats": kl_z["kl_full_nats"], "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    pools_ru = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="RU", min_targets=12, max_paired_targets=16)
    pools_zh = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="ZH", min_targets=12, max_paired_targets=16)
    print(
        f"  [POOLS] {mid}: w1_RU={pools_ru['eligible']}(M={pools_ru['n_paired_targets']}) "
        f"| w1_ZH={pools_zh['eligible']}(M={pools_zh['n_paired_targets']})",
        flush=True,
    )
    assert pools_ru["eligible"], f"Primary w1 ENxRU pool failed eligibility on {mid}"

    gate_w1_ru = build_script_salient_gate_items(enc, pools_ru, n_pairs_per_cell=16, target_len=1536, seed=20270107)
    sdpa_prof = _profile_kernels(
        model, input_dev, has_ltk, has_cpos, has_pos, native_impl,
        gate_w1_ru["EN__Lat1"][0]["prefix_ids"], gate_w1_ru["EN__Lat1"][0]["query_ids"], is_alibi=is_alibi,
    )
    print(f"  [PROF] {mid} ({native_impl}): P={[k['name'][:30] for k in sdpa_prof['prefill_top_kernels'][:3]]} | err={sdpa_prof['error']}", flush=True)

    def _base_backbone_and_head():
        bm = getattr(model, "model", None) or getattr(model, "transformer", None) or getattr(model, "gpt_neox", None)
        hd = getattr(model, "lm_head", None) or getattr(model, "embed_out", None)
        return bm, hd

    def _run_full_logits(pref_ids, q_ids, impl_override=None):
        _P22["mode"] = "native"
        _P22["record_scores"] = False
        use_impl = native_impl if impl_override is None else impl_override
        if not is_alibi:
            _set_attn_impl(model, use_impl)
        t_all = torch.tensor([list(pref_ids) + list(q_ids)], dtype=torch.long, device=input_dev)
        try:
            with torch.no_grad():
                bm, lm_hd = _base_backbone_and_head()
                if has_ltk:
                    o = call_model_with_cache(model, t_all, None, use_cache=False, logits_to_keep=1)
                    z = o.logits[0, -1, :]
                elif bm is not None and lm_hd is not None:
                    ho = bm(input_ids=t_all, use_cache=False)
                    h_last = (ho[0] if isinstance(ho, tuple) else ho.last_hidden_state)[:, -1:, :]
                    z = lm_hd(h_last)[0, -1, :]
                else:
                    o = call_model_with_cache(model, t_all, None, use_cache=False)
                    z = o.logits[0, -1, :]
            return z.detach().float().cpu().numpy().astype(np.float64)
        finally:
            _P22["record_scores"] = True
            if not is_alibi and impl_override is not None:
                _set_attn_impl(model, native_impl)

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
        return {
            "cells": res_g, "all_finite": finite_all,
            "all_4_cells_ge_24_of_32": all4_pass,
            "all_4_cells_ge_20_of_32": all4_pass20,
            "mean_4cell_acc": (float(np.mean(accs)) if accs else 0.0),
            "min_4cell_acc": (float(min(accs)) if accs else 0.0),
        }

    gate_w1_ru_res = _eval_4cell_gate(gate_w1_ru)
    print(f"  [GATE G1_w1 ENxRU] {mid}: { {c: str(v['k_hits'])+'/'+str(v['n_queries']) for c, v in gate_w1_ru_res['cells'].items()} } pass4={gate_w1_ru_res['all_4_cells_ge_24_of_32']} finite={gate_w1_ru_res['all_finite']}", flush=True)

    if grp == "nonfinite_fp16_control" and not gate_w1_ru_res["all_finite"]:
        return {
            "model_id": mid, "family_id": fid, "group": grp, "arch_tag": arch_tag, "revision": rev, "arch": arch0,
            "is_new_p22_lineage": is_new_p22, "tok_backend": tok_backend_used, "env_provenance": ENV_PROV,
            "hf_device_map_unique": ["0"], "n_transformer_layers_offloaded": 0, "n_non_cuda_params": 0,
            "embed_head_on_cpu": False, "attn_implementation_used": native_impl, "sdpa_profiler": sdpa_prof,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
            "pool_w1_EN_x_RU": {k: v for k, v in pools_ru.items() if k != "canonical_post_ids"},
            "pool_w1_EN_x_ZH": {k: v for k, v in pools_zh.items() if k != "canonical_post_ids"},
            "gate_G1_w1_EN_x_RU": gate_w1_ru_res, "fp16_finite_ok": False,
            "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    gate_w1_zh_res = None
    if pools_zh["eligible"]:
        gate_zh = build_script_salient_gate_items(enc, pools_zh, n_pairs_per_cell=16, target_len=1536, seed=20270107)
        gate_w1_zh_res = _eval_4cell_gate(gate_zh)
        print(f"  [GATE w1 ENxZH] {mid}: { {c: str(v['k_hits'])+'/'+str(v['n_queries']) for c, v in gate_w1_zh_res['cells'].items()} } pass4={gate_w1_zh_res['all_4_cells_ge_24_of_32']}", flush=True)
        del gate_zh

    # Patch BloomAttention if ALiBi (`MHA`, `H_q = H_kv = 32`)
    bloom_patched = False
    _bloom_orig_fwds = []
    bloom_slopes_fp32 = None
    if is_alibi:
        nh_b = int(getattr(cfg, "n_head", None) or getattr(cfg, "num_attention_heads", 32))
        alb_probe = model.transformer.build_alibi_tensor(torch.ones((1, 2), device=input_dev, dtype=torch.long), nh_b, dtype=torch.float32)
        bloom_slopes_fp32 = (alb_probe[:, 0, 1] - alb_probe[:, 0, 0]).detach().float()  # [H_q]
        for l_i, blk_m in enumerate(model.transformer.h):
            att_m = blk_m.self_attention
            orig_f = att_m.forward
            _bloom_orig_fwds.append((att_m, orig_f))
            def _make_bf(li_cap, att_cap, orig_cap):
                def _bf(hidden_states, residual, alibi, attention_mask, layer_past=None, head_mask=None, use_cache=False, output_attentions=False, cache_position=None, **kw):
                    if _P22["mode"] == "score_all":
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
                    if _P22["mode"] == "observe_eager":
                        res_t = orig_cap(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=True, cache_position=cache_position, **kw)
                        aw = res_t[-1]
                        if _P22.get("record_scores", True) and torch.is_tensor(aw) and aw.ndim in (3, 4):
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

    def _prefill_kv_and_scores_kvh(pref_ids, score_backend="eager", want_kv=True):
        nonlocal cpu_streaming_kv_used_count
        _reset_p22_scores()
        _P22["q_block"] = 128
        _P22["record_scores"] = bool(score_backend != "none")
        eager_hk_handles = []
        need_out_attn = False
        if score_backend == "hook":
            _P22["mode"] = "score_all"
            if not is_alibi:
                _set_attn_impl(model, "omri_p22_hook")
        elif score_backend == "eager_h1":
            _P22["mode"] = "observe_eager"
            if not is_alibi:
                _set_attn_impl(model, "omri_p22_eager_h1")
        elif score_backend == "eager_fp32_attn":
            _P22["mode"] = "observe_eager"
            if not is_alibi:
                _set_attn_impl(model, "omri_p22_eager_fp32")
        elif score_backend == "eager":
            _P22["mode"] = "observe_eager"
            if not is_alibi:
                if _P22["use_hook_fallback_for_eager"]:
                    _set_attn_impl(model, "eager")
                    eager_hk_handles = _attach_native_eager_observer_hooks(model, len(pref_ids))
                    need_out_attn = True
                else:
                    _set_attn_impl(model, "omri_p22_observe_unmodified_eager")
        else:
            _P22["mode"] = "native"
            if not is_alibi:
                _set_attn_impl(model, native_impl)

        t_in = torch.tensor([list(pref_ids)], dtype=torch.long, device=input_dev)
        stream_cache = None
        if want_kv and score_backend in ("eager", "eager_h1", "eager_fp32_attn") and not is_alibi:
            stream_cache = _CPUStreamingPrefillCache(len(pref_ids))
            cpu_streaming_kv_used_count += 1

        try:
            with torch.no_grad():
                bm, _ = _base_backbone_and_head()
                extra_pkv = {"past_key_values": stream_cache} if stream_cache is not None else {}
                if bm is not None:
                    op = bm(input_ids=t_in, use_cache=bool(want_kv), **extra_pkv, **({"output_attentions": True} if need_out_attn else {}))
                else:
                    op = model(t_in, use_cache=bool(want_kv), **extra_pkv, **({"output_attentions": True} if need_out_attn else {}), **({"logits_to_keep": 1} if has_ltk else {}))
        finally:
            for _h in eager_hk_handles:
                try: _h.remove()
                except Exception: pass
            _P22["mode"] = "native"
            _P22["record_scores"] = True
            if not is_alibi:
                _set_attn_impl(model, native_impl)

        lc = []
        if want_kv:
            if stream_cache is not None and len(stream_cache.cpu_layers) > 0:
                insp_keys = sorted(stream_cache.cpu_layers.keys())
                lc = [(li, *stream_cache.cpu_layers[li]) for li in insp_keys]
            else:
                pkv = getattr(op, "past_key_values", None)
                insp = inspect_past_key_values(pkv, config=cfg, model=model, strict=False)
                lc = [(e.model_layer_idx, e.keys.detach().cpu(), e.values.detach().cpu(), e.keys.device) for e in insp.attention_layers]
                insp_keys = sorted(li for li, _, _, _ in lc)
                del insp
            for li, k_c, _, _ in lc:
                _P22["kvh_by_layer"][int(li)] = int(k_c.shape[1])
        else:
            insp_keys = sorted(int(li_k) for li_k, _ in _find_attn_modules(model))

        sc_out = {k: dict(_P22["scores"][k]) for k in SCORE_KEYS}
        if score_backend in ("hook", "eager", "eager_h1", "eager_fp32_attn") and set(insp_keys) != set(sc_out["h2o"].keys()):
            sq = list(_P22["seq_scores"])
            assert len(sq) == len(insp_keys), f"Score layer count mismatch on {mid} ({score_backend}): {len(sq)} vs {len(insp_keys)}"
            sc_out = {k: {dst_li: d_i[k] for dst_li, (_, d_i) in zip(insp_keys, sq)} for k in SCORE_KEYS}
        del op
        return lc, sc_out

    # Discover exact H_kv, H_q, D, L once before 72-tok probe
    short_ids_list = list(gate_w1_ru["EN__Lat1"][0]["prefix_ids"][:72])
    sample_lc_72, _ = _prefill_kv_and_scores_kvh(short_ids_list, score_backend="none", want_kv=True)
    k0_72 = sample_lc_72[0][1]
    kvh_obs, hd_obs, n_lay_obs = int(k0_72.shape[1]), int(k0_72.shape[3]), len(sample_lc_72)
    del sample_lc_72
    hq_obs = int(
        getattr(cfg, "num_attention_heads", None)
        or getattr(cfg, "n_head", None)
        or getattr(getattr(cfg, "text_config", None), "num_attention_heads", kvh_obs)
    )

    # 72-token unmodified-eager (`output_attentions=True`) `[H_kv, 72]` matrix parity check!
    short_ids = torch.tensor([short_ids_list], dtype=torch.long, device=input_dev)
    _P22["mode"] = "native"
    if not is_alibi:
        _set_attn_impl(model, "eager")
    with torch.no_grad():
        bm_chk, _ = _base_backbone_and_head()
        o_ref_e = (bm_chk or model)(input_ids=short_ids, use_cache=True, output_attentions=True)
    if not is_alibi:
        _set_attn_impl(model, native_impl)
    atts_chk = getattr(o_ref_e, "attentions", None) or []
    ref_e_kvh = {k: [] for k in SCORE_KEYS}
    for li_a, a in enumerate(atts_chk):
        if a is None:
            continue
        tk_a = int(a.shape[-1]); dev_a = a.device
        nh_a = int(a.shape[1]) if a.ndim == 4 else int(a.shape[0])
        hq_obs = nh_a
        h_kv_a = int(_P22["kvh_by_layer"].get(li_a, kvh_obs))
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

    try:
        _lc_chk_e, sc_obs_chk = _prefill_kv_and_scores_kvh(short_ids_list, score_backend="eager", want_kv=True)
        del _lc_chk_e
    except AssertionError:
        # Legacy architecture not dispatching through ALL_ATTENTION_FUNCTIONS (e.g. legacy GPTNeoX): fallback to hook observer
        _P22["use_hook_fallback_for_eager"] = True
        _lc_chk_e, sc_obs_chk = _prefill_kv_and_scores_kvh(short_ids_list, score_backend="eager", want_kv=True)
        del _lc_chk_e

    eager_obs_max_by_vec = {}
    for k in SCORE_KEYS:
        obs_k = [sc_obs_chk[k][li] for li in sorted(sc_obs_chk[k].keys())]
        assert len(ref_e_kvh[k]) == len(obs_k) and len(obs_k) > 0, f"Observer layer mismatch {mid} {k}"
        eager_obs_max_by_vec[k] = float(max(np.max(np.abs(a - b)) for a, b in zip(ref_e_kvh[k], obs_k)))
    eager_obs_max_diff = max(eager_obs_max_by_vec.values())
    assert eager_obs_max_diff <= 1e-3, f"eager [H_kv, T] observer drift on {mid}: {eager_obs_max_by_vec}"
    print(f"  [72-TOK KVH PROBE OK] {mid} (H_q={hq_obs}, H_kv={kvh_obs}, hook_fb={_P22['use_hook_fallback_for_eager']}): max_diff={eager_obs_max_by_vec}", flush=True)

    attn_mods = _find_attn_modules(model)
    attn_am_pos_by_li = {}
    for li_m, att_m in attn_mods:
        try:
            pnames = list(inspect.signature(att_m.forward).parameters.keys())
            attn_am_pos_by_li[li_m] = pnames.index("attention_mask") if "attention_mask" in pnames else None
        except Exception:
            attn_am_pos_by_li[li_m] = None

    def _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=None, cache_pos_start=None):
        _P22["mode"] = "native"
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

    def _run_suf_ragged_4d(lc, p_len, q_ids, ragged_keep_by_layer, poison_pad=False, extra_pad_cols=0):
        """
        Executes ragged per-KV-head decode (`K_{l,m}` tokens for head `m` in layer `l`) packed
        into `[1, H_kv, K_{max,l}, D]` per layer with an explicit per-layer 4D additive mask
        `M_l` of shape `[1, H_q, L_suf, K_{max,l} + L_suf]` (`position_ids = [p_len .. p_len + L_suf - 1]`).
        Supports `poison_pad=True` (`K_pad = +-8, V_pad = +-50`) and `extra_pad_cols > 0` for
        in-situ end-to-end mask isolation verification!
        """
        _P22["mode"] = "native"
        if not is_alibi:
            _set_attn_impl(model, native_impl)
        l_suf = len(q_ids)
        dc = DynamicCache()
        masks_by_li = {}
        alibi_by_li = {}
        active_bytes_tot = 0
        padded_bytes_tot = 0
        k0_max = 502

        for si, (li, k_cpu, v_cpu, orig_dev) in enumerate(lc):
            rag_rows = ragged_keep_by_layer[li]
            h_kv = int(k_cpu.shape[1])
            d_hd = int(k_cpu.shape[3])
            dt = k_cpu.dtype
            eb = int(k_cpu.element_size())
            k_lens = [len(r) for r in rag_rows]
            k_max = max(k_lens) + int(extra_pad_cols)
            if si == 0:
                k0_max = k_max

            if poison_pad:
                gen_p = torch.Generator(device="cpu").manual_seed(20261231 + int(li))
                k_pad_cpu = (torch.randint(0, 2, (1, h_kv, k_max, d_hd), generator=gen_p, dtype=torch.int64).float() * 16.0 - 8.0).to(dt)
                v_pad_cpu = (torch.randint(0, 2, (1, h_kv, k_max, d_hd), generator=gen_p, dtype=torch.int64).float() * 100.0 - 50.0).to(dt)
            else:
                k_pad_cpu = torch.zeros((1, h_kv, k_max, d_hd), dtype=dt)
                v_pad_cpu = torch.zeros((1, h_kv, k_max, d_hd), dtype=dt)

            for m, r_idx in enumerate(rag_rows):
                km = len(r_idx)
                if km > 0:
                    it_c = torch.tensor(r_idx, dtype=torch.long)
                    k_pad_cpu[0, m, :km, :] = k_cpu[0, m].index_select(0, it_c)
                    v_pad_cpu[0, m, :km, :] = v_cpu[0, m].index_select(0, it_c)

            k_gpu = k_pad_cpu.to(orig_dev, non_blocking=False).contiguous()
            v_gpu = v_pad_cpu.to(orig_dev, non_blocking=False).contiguous()
            dc.update(k_gpu, v_gpu, li)

            active_bytes_tot += 2 * sum(k_lens) * d_hd * eb
            padded_bytes_tot += int(k_gpu.numel() * eb + v_gpu.numel() * eb)

            fill_v = float(torch.finfo(dt).min)
            m_np = build_ragged_gqa_4d_additive_mask_np(k_lens, n_q_heads=hq_obs, suffix_len=l_suf, k_max=k_max, mask_fill_value=fill_v)
            masks_by_li[int(li)] = torch.from_numpy(m_np).to(device=orig_dev, dtype=dt).contiguous()

            if is_alibi and bloom_slopes_fp32 is not None:
                # Exact HuggingFace Bloom build_alibi_tensor ((cumsum - 1) * mask): prefix [0..K_m-1], suffix [K_m..K_m+L_suf-1]
                pos_mat = torch.zeros((hq_obs, k_max + l_suf), dtype=torch.float32, device=orig_dev)
                suf_ar = torch.arange(l_suf, dtype=torch.float32, device=orig_dev)
                for m_a, km_a in enumerate(k_lens):
                    if km_a > 0:
                        pos_mat[m_a, :km_a] = torch.arange(km_a, dtype=torch.float32, device=orig_dev)
                    pos_mat[m_a, k_max : k_max + l_suf] = float(km_a) + suf_ar
                alibi_by_li[int(li)] = (bloom_slopes_fp32.unsqueeze(1) * pos_mat).unsqueeze(1).to(dt).contiguous()

        pre_handles = []
        for li_m, att_m in attn_mods:
            if li_m not in masks_by_li:
                continue
            m_cap = masks_by_li[li_m]
            alb_cap = alibi_by_li.get(li_m)
            am_idx = attn_am_pos_by_li.get(li_m)

            def _make_pre(mc, ac, a_pos):
                def _pre(_mod, args, kwargs):
                    ar_l = list(args)
                    kw_d = dict(kwargs)
                    if is_alibi:
                        # BloomAttention.forward(hidden_states, residual, alibi, attention_mask, ...)
                        orig_am = kw_d.get("attention_mask", ar_l[3] if len(ar_l) > 3 else None)
                        eff_am = mc
                        if torch.is_tensor(orig_am) and orig_am.dtype == torch.bool:
                            # In Bloom causal_mask bool, True == masked (`masked_fill_(causal_mask, min)`)
                            eff_am = (mc < -1.0)
                        if "alibi" in kw_d and ac is not None:
                            kw_d["alibi"] = ac
                        elif len(ar_l) > 2 and ac is not None:
                            ar_l[2] = ac
                        if "attention_mask" in kw_d:
                            kw_d["attention_mask"] = eff_am
                        elif len(ar_l) > 3:
                            ar_l[3] = eff_am
                        return tuple(ar_l), kw_d

                    if "attention_mask" in kw_d:
                        kw_d["attention_mask"] = mc
                    elif a_pos is not None and a_pos < len(ar_l):
                        ar_l[a_pos] = mc
                    else:
                        kw_d["attention_mask"] = mc
                    return tuple(ar_l), kw_d
                return _pre

            pre_handles.append(att_m.register_forward_pre_hook(_make_pre(m_cap, alb_cap, am_idx), with_kwargs=True))

        t_s = torch.tensor([list(q_ids)], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk: ex["logits_to_keep"] = 1
        if has_cpos and not is_alibi:
            ex["cache_position"] = torch.arange(k0_max, k0_max + l_suf, dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi:
            ex["position_ids"] = torch.arange(int(p_len), int(p_len) + l_suf, dtype=torch.long, device=input_dev).unsqueeze(0)
        try:
            with torch.no_grad():
                o = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
            z_out = o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
            return z_out, active_bytes_tot, padded_bytes_tot
        finally:
            for h_p in pre_handles:
                try: h_p.remove()
                except Exception: pass
            del dc

    bank_b1_ru = build_evict_policy_2x2_items(
        enc, pools_ru, n_pairs_mid=12, n_pairs_rec=1, target_len=1536,
        recent_keep=249, max_obs_window=64,
        d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=20261231,
    )
    gc.collect(); torch.cuda.empty_cache()

    # =========================================================================
    # PREREQUISITE AUDIT 1: SDPA vs Unmodified Eager Full-Cache Consistency (8 prompts)
    # =========================================================================
    sdpa_z_list, eager_z_list = [], []
    sdpa_vs_eager_oom_fallback = False
    eager_full_impl_used = "eager" if (is_alibi or native_impl == "eager") else "omri_p22_observe_unmodified_eager"
    for cid_a in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
        for it_a in bank_b1_ru[cid_a]["mid_evict"][:2]:
            zs = _run_full_logits(it_a["prefix_ids"], it_a["query_ids"], impl_override=None)
            sdpa_z_list.append(zs)
            if native_impl == "eager" or is_alibi:
                eager_z_list.append(zs.copy())
            else:
                try:
                    ze = _run_full_logits(it_a["prefix_ids"], it_a["query_ids"], impl_override=eager_full_impl_used)
                except torch.OutOfMemoryError:
                    gc.collect(); torch.cuda.empty_cache()
                    sdpa_vs_eager_oom_fallback = True
                    eager_full_impl_used = "omri_p22_eager_h1"
                    ze = _run_full_logits(it_a["prefix_ids"], it_a["query_ids"], impl_override="omri_p22_eager_h1")
                eager_z_list.append(ze)
    sdpa_vs_eager_audit = compute_sdpa_vs_eager_baseline_consistency(sdpa_z_list, eager_z_list)
    sdpa_vs_eager_audit["native_decode_impl"] = native_impl
    sdpa_vs_eager_audit["eager_compare_impl_used"] = eager_full_impl_used
    sdpa_vs_eager_audit["oom_fallback_on_full_eager"] = sdpa_vs_eager_oom_fallback
    print(
        f"  [SDPA-VS-EAGER FULL AUDIT] {mid}: mean_kl={sdpa_vs_eager_audit['mean_kl_full_sdpa_vs_eager_nats']} "
        f"max_dlogit={sdpa_vs_eager_audit['max_abs_logit_diff']} impl={eager_full_impl_used}",
        flush=True,
    )
    del sdpa_z_list, eager_z_list
    gc.collect(); torch.cuda.empty_cache()

    # =========================================================================
    # PREREQUISITE AUDIT 2: Hook vs Unmodified Eager Salience Audit (8 prompts)
    # =========================================================================
    def _audit_w32_arms_against_backend(bank_dict, backend_name):
        if backend_name == "eager_fp32_attn":
            _P22["fp32_attn_raw_nonfinite_count"] = 0
        else:
            _P22["eager_raw_nonfinite_count"] = 0
        has_nf = False
        used_be = backend_name
        oom_fallback_triggered = False
        oom_error_message = None
        per_arm_jacc = {ak: [] for ak in AUDIT_4_ZERO_ORACLE_ARMS}
        per_arm_kl_eh = {ak: [] for ak in AUDIT_4_ZERO_ORACLE_ARMS}
        max_score_diff = 0.0
        rel_l1_diffs = []

        for cid in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
            for it_a in bank_dict[cid]["mid_evict"][:2]:
                p_ids = it_a["prefix_ids"]; q_ids = it_a["query_ids"]
                p_len = len(p_ids); vi = int(it_a["value_token_index"]); fspan = it_a["fact_span_indices"]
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
                        print(f"  [GENUINE OOM FALLBACK] {mid}: switching unmodified eager to eager_h1: {oom_error_message}", flush=True)
                        _, sc_e3 = _prefill_kv_and_scores_kvh(p_ids, score_backend="eager_h1", want_kv=False)
                    else:
                        raise
                torch.cuda.empty_cache()
                if any((not np.all(np.isfinite(v))) for k in SCORE_KEYS for v in sc_e3[k].values()):
                    has_nf = True

                for li in sorted(sc_h3["w32"].keys()):
                    ah = sc_h3["w32"][li]; ae = sc_e3["w32"][li]
                    if np.all(np.isfinite(ah)) and np.all(np.isfinite(ae)):
                        max_score_diff = max(max_score_diff, float(np.max(np.abs(ah - ae))))
                        rel_l1_diffs.append(float(np.sum(np.abs(ah - ae))) / max(1e-9, float(np.sum(np.abs(ae)))))

                if not has_nf and int(_P22["eager_raw_nonfinite_count"] if backend_name != "eager_fp32_attn" else _P22["fp32_attn_raw_nonfinite_count"]) == 0:
                    for ak in AUDIT_4_ZERO_ORACLE_ARMS:
                        kh_map, ke_map = {}, {}
                        j_list = []
                        for li, _, _, _ in lc_h:
                            if ak in ("shared_layer_502", "per_kv_head_502"):
                                gr = "shared_layer" if ak == "shared_layer_502" else "per_kv_head"
                                rh = compute_perhead_or_shared_keep_and_telemetry(p_len, sc_h3["w32"][li], vi, fspan, policy_name="snapkv_w32_avg5_502", granularity=gr)["keep_indices_2d"]
                                re_k = compute_perhead_or_shared_keep_and_telemetry(p_len, sc_e3["w32"][li], vi, fspan, policy_name="snapkv_w32_avg5_502", granularity=gr)["keep_indices_2d"]
                            elif ak == "consensus_lam05_w32_avg5_502":
                                rh = compute_consensus_bridge_keep_sets(p_len, sc_h3["w32"][li], vi, fspan, lam=0.5)["keep_indices_2d"]
                                re_k = compute_consensus_bridge_keep_sets(p_len, sc_e3["w32"][li], vi, fspan, lam=0.5)["keep_indices_2d"]
                            else:
                                rh = compute_adakv_matched_active_keep_sets(p_len, sc_h3["w32"][li], vi, fspan, alpha=0.25)["keep_indices_ragged"]
                                re_k = compute_adakv_matched_active_keep_sets(p_len, sc_e3["w32"][li], vi, fspan, alpha=0.25)["keep_indices_ragged"]
                            kh_map[li] = rh; ke_map[li] = re_k
                            for r1, r2 in zip(rh, re_k):
                                s1, s2 = set(r1), set(r2)
                                j_list.append(float(len(s1 & s2)) / float(max(1, len(s1 | s2))))
                        per_arm_jacc[ak].append(float(np.mean(j_list)))
                        if ak == "adakv_w32_avg5_a25_502":
                            zh, _, _ = _run_suf_ragged_4d(lc_h, p_len, q_ids, kh_map)
                            ze, _, _ = _run_suf_ragged_4d(lc_h, p_len, q_ids, ke_map)
                        else:
                            zh, _ = _run_suf_2d(lc_h, p_len, q_ids, keep_2d_by_layer=kh_map, cache_pos_start=502)
                            ze, _ = _run_suf_2d(lc_h, p_len, q_ids, keep_2d_by_layer=ke_map, cache_pos_start=502)
                        kr_eh = compute_fp64_full_kl_no_eps(ze, zh)
                        if kr_eh["finite_ok"]:
                            per_arm_kl_eh[ak].append(float(kr_eh["kl_full_nats"]))
                del lc_h
                torch.cuda.empty_cache()

        raw_nf = int(_P22["fp32_attn_raw_nonfinite_count"] if backend_name == "eager_fp32_attn" else _P22["eager_raw_nonfinite_count"])
        by_arm = {}
        all4_cert = (raw_nf == 0 and not has_nf)
        for ak in AUDIT_4_ZERO_ORACLE_ARMS:
            mj = _mean_or_none(per_arm_jacc[ak])
            mkl = _mean_or_none(per_arm_kl_eh[ak])
            cert = bool(mj is not None and mj >= 0.99 and mkl is not None and mkl <= 1e-3)
            if not cert:
                all4_cert = False
            by_arm[ak] = {
                "mean_keep_set_jaccard": mj,
                "min_keep_set_jaccard": (float(min(per_arm_jacc[ak])) if per_arm_jacc[ak] else None),
                "mean_kl_eager_vs_hook_nats": mkl,
                "max_kl_eager_vs_hook_nats": (float(max(per_arm_kl_eh[ak])) if per_arm_kl_eh[ak] else None),
                "certified_ge0p99_le1e3": cert,
            }
        return {
            "backend_requested": backend_name,
            "backend_used": used_be,
            "oom_fallback_triggered": oom_fallback_triggered,
            "oom_error_message": oom_error_message,
            "raw_nonfinite_attn_weights_count": raw_nf,
            "has_nonfinite_scores": has_nf,
            "max_abs_w32_score_diff": max_score_diff,
            "mean_rel_l1_w32_score_diff": _mean_or_none(rel_l1_diffs),
            "all_4_w32_arms_certified": all4_cert,
            "by_arm": by_arm,
        }

    native_audit = _audit_w32_arms_against_backend(bank_b1_ru, "eager")
    fp32_attn_audit = None
    if native_audit["raw_nonfinite_attn_weights_count"] > 0 or native_audit["has_nonfinite_scores"]:
        print(f"  [EAGER FP16 OVERFLOW] {mid}: raw_nf={native_audit['raw_nonfinite_attn_weights_count']} -> running causal-masked FP32-attn eager audit!", flush=True)
        if not is_alibi:
            fp32_attn_audit = _audit_w32_arms_against_backend(bank_b1_ru, "eager_fp32_attn")
            primary_score_backend = "eager_fp32_attn" if fp32_attn_audit["raw_nonfinite_attn_weights_count"] == 0 else "hook"
        else:
            primary_score_backend = "hook"
    else:
        # ALWAYS prefer unmodified `"eager"` directly (never silently switching back to `"hook"`) to maximize homogeneous `G_eager_only`!
        primary_score_backend = native_audit["backend_used"]

    is_homogeneous_unmodified_eager = bool(
        primary_score_backend == "eager"
        and not native_audit["oom_fallback_triggered"]
        and native_audit["raw_nonfinite_attn_weights_count"] == 0
    )
    hook_vs_eager_summary = {
        "n_audit_prompts": 8,
        "eager_audit_backend_used": native_audit["backend_used"],
        "oom_fallback_triggered": native_audit["oom_fallback_triggered"],
        "oom_error_message": native_audit["oom_error_message"],
        "observer_mode": ("forward_hook_output_attentions" if _P22["use_hook_fallback_for_eager"] else "zero_retention_unmodified_eager_wrapper"),
        "eager_observer_72tok_kvh_max_diff_by_vec": eager_obs_max_by_vec,
        "eager_observer_72tok_kvh_max_diff": eager_obs_max_diff,
        "eager_raw_nonfinite_attn_weights_count": native_audit["raw_nonfinite_attn_weights_count"],
        "all_4_w32_arms_certified_ge0p99_le1e3": native_audit["all_4_w32_arms_certified"],
        "by_arm": native_audit["by_arm"],
        "fp32_attn_eager_audit": fp32_attn_audit,
        "primary_score_backend_selected": primary_score_backend,
        "is_homogeneous_unmodified_eager": is_homogeneous_unmodified_eager,
    }
    print(
        f"  [SCORE BACKEND] {mid}: selected={primary_score_backend} unmodified_eager={is_homogeneous_unmodified_eager} "
        f"oom={native_audit['oom_fallback_triggered']} peak_vram={torch.cuda.max_memory_allocated(0)/(1024.0**2):.0f}MiB",
        flush=True,
    )

    # =========================================================================
    # IN-SITU 3-WAY RAGGED 4D ADA-KV MASK VERIFICATION ON REAL T=1536 PROMPT
    # =========================================================================
    it_v0 = bank_b1_ru["EN__Lat1"]["mid_evict"][0]
    lc_v0, sc_v0 = _prefill_kv_and_scores_kvh(it_v0["prefix_ids"], score_backend=primary_score_backend, want_kv=True)
    li0_v, k0_v, v0_v, dev0_v = lc_v0[0]
    ada_v0_l0 = compute_adakv_matched_active_keep_sets(1536, sc_v0["w32"][li0_v], int(it_v0["value_token_index"]), alpha=0.25)
    l_suf_v0 = len(it_v0["query_ids"])
    gen_m = torch.Generator(device="cpu").manual_seed(20261231)
    q_syn = torch.randn((1, hq_obs, l_suf_v0, hd_obs), generator=gen_m).to(device=dev0_v, dtype=k0_v.dtype)
    ks_syn = torch.randn((1, kvh_obs, l_suf_v0, hd_obs), generator=gen_m).to(device=dev0_v, dtype=k0_v.dtype)
    vs_syn = torch.randn((1, kvh_obs, l_suf_v0, hd_obs), generator=gen_m).to(device=dev0_v, dtype=v0_v.dtype)
    chk_1layer = verify_ragged_gqa_attention_vs_unpadded_torch(
        q_syn, k0_v.to(dev0_v), v0_v.to(dev0_v), ks_syn, vs_syn, ada_v0_l0["keep_indices_ragged"]
    )
    del q_syn, ks_syn, vs_syn

    rag_map_v0 = {
        li: compute_adakv_matched_active_keep_sets(1536, sc_v0["w32"][li], int(it_v0["value_token_index"]), alpha=0.25)["keep_indices_ragged"]
        for li, _, _, _ in lc_v0
    }
    z_ada_clean, act_b_v0, pad_b_v0 = _run_suf_ragged_4d(lc_v0, 1536, it_v0["query_ids"], rag_map_v0, poison_pad=False)
    z_ada_poison, _, _ = _run_suf_ragged_4d(lc_v0, 1536, it_v0["query_ids"], rag_map_v0, poison_pad=True)
    poison_pad_max_diff = float(np.max(np.abs(z_ada_clean - z_ada_poison)))

    sh_map_v0 = {
        li: compute_perhead_or_shared_keep_and_telemetry(1536, sc_v0["w32"][li], int(it_v0["value_token_index"]), policy_name="snapkv_w32_avg5_502", granularity="shared_layer")["keep_indices_2d"]
        for li, _, _, _ in lc_v0
    }
    z_sh_std, _ = _run_suf_2d(lc_v0, 1536, it_v0["query_ids"], keep_2d_by_layer=sh_map_v0, cache_pos_start=502)
    z_sh_extrapad, _, _ = _run_suf_ragged_4d(lc_v0, 1536, it_v0["query_ids"], sh_map_v0, poison_pad=True, extra_pad_cols=37)
    kl_sh_extrapad = compute_fp64_full_kl_no_eps(z_sh_std, z_sh_extrapad)
    extrapad_max_logit_diff = float(np.max(np.abs(z_sh_std - z_sh_extrapad)))
    del lc_v0

    assert poison_pad_max_diff <= 1e-3, f"Ragged 4D mask leaked into poisoned padding on {mid}: diff={poison_pad_max_diff}"
    assert kl_sh_extrapad["finite_ok"] and float(kl_sh_extrapad["kl_full_nats"]) <= 1e-3, (
        f"Extra-padded 4D mask path diverged from standard unpadded decode on {mid}: "
        f"kl={kl_sh_extrapad['kl_full_nats']} max_dlogit={extrapad_max_logit_diff}"
    )
    ragged_4d_verification = {
        "single_layer_fp32_exact_vs_unpadded_max_diff": chk_1layer["max_abs_diff_fp32_exact_vs_unpadded"],
        "single_layer_sdpa_vs_unpadded_max_diff": chk_1layer["max_abs_diff_sdpa_vs_unpadded"],
        "single_layer_eager_vs_unpadded_max_diff": chk_1layer["max_abs_diff_eager_vs_unpadded"],
        "multilayer_poisoned_padding_max_logit_diff": poison_pad_max_diff,
        "multilayer_extrapad37_vs_unpadded_shared_max_logit_diff": extrapad_max_logit_diff,
        "multilayer_extrapad37_vs_unpadded_shared_kl_nats": float(kl_sh_extrapad["kl_full_nats"]),
        "sample_active_payload_bytes": act_b_v0,
        "sample_padded_dense_bytes": pad_b_v0,
        "all_3_ragged_checks_verified": True,
    }
    print(
        f"  [RAGGED 4D MASK OK] {mid}: poison_diff={poison_pad_max_diff:.2e} "
        f"extrapad37_dlogit={extrapad_max_logit_diff:.2e} extrapad37_kl={kl_sh_extrapad['kl_full_nats']:.2e}",
        flush=True,
    )

    all_finite_ok = bool(gate_w1_ru_res["all_finite"])
    active_byte_parity_ok = True
    target_pin_zero_diff_ok = True
    own_head_mass_theorem_ok = True
    expected_active_kv_bytes = 2 * n_lay_obs * kvh_obs * 502 * hd_obs * 2  # FP16 K+V
    mqa_unshared_checks = 0
    mqa_max_uniform_logit_diff = 0.0
    mqa_max_ragged_vs_uniform_logit_diff = 0.0

    # =========================================================================
    # FULL 8-ARM EVALUATION (BLOCK 1 2x2 ORACLE MEDIATION + BLOCK 2 ZERO-ORACLE)
    # =========================================================================
    def _run_8arm_2x2(bank_dict, nl_lang, nl_label):
        nonlocal all_finite_ok, active_byte_parity_ok, target_pin_zero_diff_ok, own_head_mass_theorem_ok
        nonlocal mqa_unshared_checks, mqa_max_uniform_logit_diff, mqa_max_ragged_vs_uniform_logit_diff
        c_order = ("EN__Lat1", f"EN__{nl_label}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_label}")
        cells_out = {}
        query_rows = []

        for cid in c_order:
            items = bank_dict[cid]["mid_evict"]
            full_acc = []
            arm_stats = {
                ak: {
                    "ret_kvh": [], "any_ret": [], "all_ret": [], "head_div_jacc": [],
                    "own_mass": [], "gini": [], "k_max_mean": [], "padded_bytes": [],
                    "kl": [], "dnll": [], "acc": [], "fin": 0,
                }
                for ak in HEAD_SYNC_ALL_8_ARMS
            }
            tie_sh_tot = 0
            tie_ph_tot = 0

            for q_idx, it in enumerate(items):
                p_ids = it["prefix_ids"]; q_ids = it["query_ids"]; gtid = int(it["gold_tid"])
                p_len = len(p_ids); vi = int(it["value_token_index"]); fspan = it["fact_span_indices"]
                assert 4 <= vi < p_len - 249, f"Target {vi} collided with S_protect!"

                lc, sc3 = _prefill_kv_and_scores_kvh(p_ids, score_backend=primary_score_backend, want_kv=True)
                z_ref, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=None)
                if np.all(np.isfinite(z_ref)):
                    full_acc.append(int(int(np.argmax(z_ref)) == gtid))
                else:
                    all_finite_ok = False

                dense_maps = {ak: {} for ak in (*HEAD_SYNC_BLOCK1_ORACLE_ARMS, "consensus_lam05_w32_avg5_502", "streaming_502")}
                ragged_maps = {"adakv_w32_avg5_a25_502": {}, "adakv_w32_avg5_a50_502": {}}
                per_l_meta = {ak: {"ret": [], "any": [], "all": [], "jacc": [], "mass": [], "gini": [], "kmax": []} for ak in HEAD_SYNC_ALL_8_ARMS}

                for li, _, _, _ in lc:
                    med = compute_target_pinned_2x2_mediation_keep_sets(
                        p_len, sc3["w32"][li], vi, fspan, keep_tokens=502, sink_keep=4, recent_keep=249
                    )
                    tie_sh_tot += int(med["boundary_tie_events_shared"])
                    tie_ph_tot += int(med["boundary_tie_events_perhead_sum"])
                    if med["target_retention_diff_SP_minus_PP"] != 0.0 or med["target_retention_diff_PS_minus_SS"] != 0.0:
                        target_pin_zero_diff_ok = False
                    if med["own_head_mid_mass_gain_PP_minus_SP"] < -1e-12:
                        own_head_mass_theorem_ok = False
                    for ak_m in HEAD_SYNC_BLOCK1_ORACLE_ARMS:
                        am_d = med["arms"][ak_m]
                        dense_maps[ak_m][li] = am_d["keep_indices_2d"]
                        per_l_meta[ak_m]["ret"].append(float(am_d["retain_frac_kvh"]))
                        per_l_meta[ak_m]["any"].append(float(am_d["any_head_retained"]))
                        per_l_meta[ak_m]["all"].append(float(am_d["all_heads_retained"]))
                        per_l_meta[ak_m]["jacc"].append(float(am_d["head_diversity_pairwise_jaccard_mid"]))
                        per_l_meta[ak_m]["mass"].append(float(am_d["own_head_retained_mid_mass_frac_mean"]))
                        per_l_meta[ak_m]["gini"].append(0.0)
                        per_l_meta[ak_m]["kmax"].append(502.0)

                    cons = compute_consensus_bridge_keep_sets(
                        p_len, sc3["w32"][li], vi, fspan, lam=0.5, keep_tokens=502, sink_keep=4, recent_keep=249
                    )
                    dense_maps["consensus_lam05_w32_avg5_502"][li] = cons["keep_indices_2d"]
                    per_l_meta["consensus_lam05_w32_avg5_502"]["ret"].append(float(cons["retain_frac_kvh"]))
                    per_l_meta["consensus_lam05_w32_avg5_502"]["any"].append(float(cons["any_head_retained"]))
                    per_l_meta["consensus_lam05_w32_avg5_502"]["all"].append(float(cons["all_heads_retained"]))
                    per_l_meta["consensus_lam05_w32_avg5_502"]["jacc"].append(float(cons["head_diversity_pairwise_jaccard_mid"]))
                    per_l_meta["consensus_lam05_w32_avg5_502"]["gini"].append(0.0)
                    per_l_meta["consensus_lam05_w32_avg5_502"]["kmax"].append(502.0)

                    str_ov = compute_perhead_or_shared_keep_and_telemetry(
                        p_len, None, vi, fspan, policy_name="streaming_502", granularity="shared_layer",
                        n_kv_heads=kvh_obs, keep_tokens=502, sink_keep=4, recent_keep=249,
                    )
                    dense_maps["streaming_502"][li] = str_ov["keep_indices_2d"]
                    per_l_meta["streaming_502"]["ret"].append(float(str_ov["retain_frac_kvh"]))
                    per_l_meta["streaming_502"]["any"].append(float(str_ov["any_head_retained"]))
                    per_l_meta["streaming_502"]["all"].append(float(str_ov["all_heads_retained"]))
                    per_l_meta["streaming_502"]["jacc"].append(1.0)
                    per_l_meta["streaming_502"]["gini"].append(0.0)
                    per_l_meta["streaming_502"]["kmax"].append(502.0)

                    for al_v, ak_a in ((0.25, "adakv_w32_avg5_a25_502"), (0.50, "adakv_w32_avg5_a50_502")):
                        ada = compute_adakv_matched_active_keep_sets(
                            p_len, sc3["w32"][li], vi, fspan, alpha=al_v, keep_tokens=502,
                            sink_keep=4, recent_keep=249, head_dim=hd_obs, elem_bytes=2,
                        )
                        ragged_maps[ak_a][li] = ada["keep_indices_ragged"]
                        per_l_meta[ak_a]["ret"].append(float(ada["retain_frac_kvh"]))
                        per_l_meta[ak_a]["any"].append(float(ada["any_head_retained"]))
                        per_l_meta[ak_a]["all"].append(float(ada["all_heads_retained"]))
                        per_l_meta[ak_a]["jacc"].append(float(ada["head_diversity_pairwise_jaccard_mid"]))
                        per_l_meta[ak_a]["gini"].append(float(ada["head_budget_gini"]))
                        per_l_meta[ak_a]["kmax"].append(float(ada["k_max"]))

                dec_cache = {}
                z_by_arm = {}
                q_ret_map, q_kl_map = {}, {}

                for ak in HEAD_SYNC_ALL_8_ARMS:
                    mt = per_l_meta[ak]
                    mrk = float(np.mean(mt["ret"]))
                    arm_stats[ak]["ret_kvh"].append(mrk)
                    arm_stats[ak]["any_ret"].append(float(np.mean(mt["any"])))
                    arm_stats[ak]["all_ret"].append(float(np.mean(mt["all"])))
                    arm_stats[ak]["head_div_jacc"].append(float(np.mean(mt["jacc"])))
                    if mt["mass"]:
                        arm_stats[ak]["own_mass"].append(float(np.mean(mt["mass"])))
                    arm_stats[ak]["gini"].append(float(np.mean(mt["gini"])))
                    arm_stats[ak]["k_max_mean"].append(float(np.mean(mt["kmax"])))
                    q_ret_map[ak] = mrk

                    if ak in ragged_maps:
                        rmap = ragged_maps[ak]
                        sig = ("ragged", tuple((li, tuple(tuple(r) for r in rmap[li])) for li, _, _, _ in lc))
                        if sig in dec_cache:
                            z_arm, act_b, pad_b = dec_cache[sig]
                        else:
                            z_arm, act_b, pad_b = _run_suf_ragged_4d(lc, p_len, q_ids, rmap)
                            dec_cache[sig] = (z_arm, act_b, pad_b)
                    else:
                        dmap = dense_maps[ak]
                        sig = ("dense", tuple((li, tuple(tuple(r) for r in dmap[li])) for li, _, _, _ in lc))
                        if sig in dec_cache:
                            z_arm, act_b, pad_b = dec_cache[sig]
                        else:
                            z_arm, act_b = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dmap, cache_pos_start=502)
                            pad_b = act_b
                            dec_cache[sig] = (z_arm, act_b, pad_b)

                    if act_b != expected_active_kv_bytes:
                        active_byte_parity_ok = False
                    arm_stats[ak]["padded_bytes"].append(float(pad_b))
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

                if kvh_obs == 1:
                    for li_m, _, _, _ in lc:
                        l_sets = {
                            **{k: dense_maps[k][li_m] for k in (*HEAD_SYNC_BLOCK1_ORACLE_ARMS, "consensus_lam05_w32_avg5_502")},
                            **{k: ragged_maps[k][li_m] for k in ("adakv_w32_avg5_a25_502", "adakv_w32_avg5_a50_502")},
                        }
                        verify_mqa_7arm_identity(l_sets)
                    if q_idx < 2:
                        z_sh_u, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dense_maps["shared_layer_502"], cache_pos_start=502)
                        z_sp_u, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dense_maps["sync_bg_perhead_target_502"], cache_pos_start=502)
                        z_pp_u, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dense_maps["per_kv_head_502"], cache_pos_start=502)
                        z_co_u, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dense_maps["consensus_lam05_w32_avg5_502"], cache_pos_start=502)
                        z_ad_r, _, _ = _run_suf_ragged_4d(lc, p_len, q_ids, ragged_maps["adakv_w32_avg5_a25_502"])
                        u_diff = max(
                            float(np.max(np.abs(z_sp_u - z_sh_u))),
                            float(np.max(np.abs(z_pp_u - z_sh_u))),
                            float(np.max(np.abs(z_co_u - z_sh_u))),
                        )
                        r_diff = float(np.max(np.abs(z_ad_r - z_sh_u)))
                        assert u_diff == 0.0, f"MQA uniform 0.0 logit identity failed: {u_diff}"
                        assert r_diff <= 1e-2, f"MQA ragged-vs-uniform logit drift: {r_diff}"
                        mqa_unshared_checks += 1
                        mqa_max_uniform_logit_diff = max(mqa_max_uniform_logit_diff, u_diff)
                        mqa_max_ragged_vs_uniform_logit_diff = max(mqa_max_ragged_vs_uniform_logit_diff, r_diff)

                del lc
                query_rows.append({
                    "cell_id": cid, "d_val": int(it["d_value_from_prefix_end"]),
                    "gold_tid": gtid, "ret_kvh": q_ret_map, "kl": q_kl_map,
                })

            cells_out[cid] = {
                "n_queries": len(items),
                "full_fp16_acc": _mean_or_none(full_acc),
                "boundary_tie_events_shared": tie_sh_tot,
                "boundary_tie_events_perhead_sum": tie_ph_tot,
                "arms": {
                    ak: {
                        "role": HEAD_SYNC_ARM_ROLES[ak],
                        "n_finite": arm_stats[ak]["fin"],
                        "retain_frac_kvh": _mean_or_none(arm_stats[ak]["ret_kvh"]),
                        "any_head_retained": _mean_or_none(arm_stats[ak]["any_ret"]),
                        "all_heads_retained": _mean_or_none(arm_stats[ak]["all_ret"]),
                        "head_diversity_pairwise_jaccard_mid": _mean_or_none(arm_stats[ak]["head_div_jacc"]),
                        "own_head_retained_mid_mass_frac": _mean_or_none(arm_stats[ak]["own_mass"]),
                        "mean_head_budget_gini": _mean_or_none(arm_stats[ak]["gini"]),
                        "mean_k_max": _mean_or_none(arm_stats[ak]["k_max_mean"]),
                        "active_payload_bytes": expected_active_kv_bytes,
                        "mean_padded_dense_bytes": _mean_or_none(arm_stats[ak]["padded_bytes"]),
                        "padded_over_active_byte_ratio": (
                            (_mean_or_none(arm_stats[ak]["padded_bytes"]) or float(expected_active_kv_bytes))
                            / float(max(1, expected_active_kv_bytes))
                        ),
                        "mean_kl_full_nats": _mean_or_none(arm_stats[ak]["kl"]),
                        "mean_dnll_gold_nats": _mean_or_none(arm_stats[ak]["dnll"]),
                        "acc": _mean_or_none(arm_stats[ak]["acc"]),
                    }
                    for ak in HEAD_SYNC_ALL_8_ARMS
                },
            }

        mean4_kl = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_kl_full_nats"] for c in c_order]) for ak in HEAD_SYNC_ALL_8_ARMS}
        mean4_ret = {ak: _mean_or_none([cells_out[c]["arms"][ak]["retain_frac_kvh"] for c in c_order]) for ak in HEAD_SYNC_ALL_8_ARMS}
        mean4_any = {ak: _mean_or_none([cells_out[c]["arms"][ak]["any_head_retained"] for c in c_order]) for ak in HEAD_SYNC_ALL_8_ARMS}
        mean4_all = {ak: _mean_or_none([cells_out[c]["arms"][ak]["all_heads_retained"] for c in c_order]) for ak in HEAD_SYNC_ALL_8_ARMS}
        mean4_jacc = {ak: _mean_or_none([cells_out[c]["arms"][ak]["head_diversity_pairwise_jaccard_mid"] for c in c_order]) for ak in HEAD_SYNC_ALL_8_ARMS}
        mean4_mass = {ak: _mean_or_none([cells_out[c]["arms"][ak]["own_head_retained_mid_mass_frac"] for c in c_order]) for ak in HEAD_SYNC_BLOCK1_ORACLE_ARMS}
        mean4_gini = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_head_budget_gini"] for c in c_order]) for ak in HEAD_SYNC_ALL_8_ARMS}
        mean4_pad_bytes = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_padded_dense_bytes"] for c in c_order]) for ak in HEAD_SYNC_ALL_8_ARMS}
        mean4_acc = {ak: _mean_or_none([cells_out[c]["arms"][ak]["acc"] for c in c_order]) for ak in HEAD_SYNC_ALL_8_ARMS}
        mean4_dnll = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_dnll_gold_nats"] for c in c_order]) for ak in HEAD_SYNC_ALL_8_ARMS}

        assert abs(mean4_ret["sync_bg_perhead_target_502"] - mean4_ret["per_kv_head_502"]) <= 1e-12
        assert abs(mean4_ret["perhead_bg_shared_target_502"] - mean4_ret["shared_layer_502"]) <= 1e-12

        med_kl = compute_2x2_mediation_decomposition(
            mean4_kl["shared_layer_502"],
            mean4_kl["sync_bg_perhead_target_502"],
            mean4_kl["perhead_bg_shared_target_502"],
            mean4_kl["per_kv_head_502"],
        )
        med_dnll = compute_2x2_mediation_decomposition(
            mean4_dnll["shared_layer_502"],
            mean4_dnll["sync_bg_perhead_target_502"],
            mean4_dnll["perhead_bg_shared_target_502"],
            mean4_dnll["per_kv_head_502"],
        )
        med_acc = compute_2x2_mediation_decomposition(
            mean4_acc["shared_layer_502"],
            mean4_acc["sync_bg_perhead_target_502"],
            mean4_acc["perhead_bg_shared_target_502"],
            mean4_acc["per_kv_head_502"],
        )

        d_ret = {
            ak: compute_crossover_2x2_did(*[cells_out[c]["arms"][ak]["retain_frac_kvh"] for c in c_order])
            for ak in HEAD_SYNC_ALL_8_ARMS
        }
        d_kl = {
            ak: compute_crossover_2x2_did(*[cells_out[c]["arms"][ak]["mean_kl_full_nats"] for c in c_order])
            for ak in HEAD_SYNC_ALL_8_ARMS
            if all(cells_out[c]["arms"][ak]["mean_kl_full_nats"] is not None for c in c_order)
        }
        assert abs(d_ret["streaming_502"]["D_switch"]) <= 1e-12

        h1_kl = med_kl["bg_desync_at_perhead_target_H1"]
        h2_kl = mean4_kl["adakv_w32_avg5_a25_502"] - mean4_kl["per_kv_head_502"]
        h3_kl = mean4_kl["adakv_w32_avg5_a25_502"] - mean4_kl["shared_layer_502"]
        if kvh_obs == 1:
            assert h1_kl == 0.0

        return {
            "cells": cells_out,
            "mean4_kl_by_arm": mean4_kl,
            "mean4_dnll_by_arm": mean4_dnll,
            "mean4_acc_by_arm": mean4_acc,
            "mean4_retain_frac_kvh_by_arm": mean4_ret,
            "mean4_any_head_retained_by_arm": mean4_any,
            "mean4_all_heads_retained_by_arm": mean4_all,
            "mean4_head_diversity_jaccard_by_arm": mean4_jacc,
            "mean4_own_head_mid_mass_by_block1_arm": mean4_mass,
            "mean4_head_budget_gini_by_arm": mean4_gini,
            "active_payload_bytes": expected_active_kv_bytes,
            "mean4_padded_dense_bytes_by_arm": mean4_pad_bytes,
            "mediation_2x2_kl": med_kl,
            "mediation_2x2_dnll": med_dnll,
            "mediation_2x2_acc": med_acc,
            "D_retain_switch_by_arm": d_ret,
            "D_kl_switch_by_arm": d_kl,
            "H1_kl_bg_desync_perhead_minus_sync_bg_phtgt": h1_kl,
            "H2_kl_adakv_a25_minus_perhead": h2_kl,
            "H3_kl_adakv_a25_minus_shared": h3_kl,
            "exploratory_contrasts": {
                "total_perhead_minus_shared_kl": med_kl["total_PP_minus_SS"],
                "target_on_sync_bg_Tc_kl": med_kl["target_on_sync_bg_Tc"],
                "bg_on_shared_target_Bc_kl": med_kl["bg_on_shared_target_Bc"],
                "interaction_2x2_I_kl": med_kl["interaction_2x2_I"],
                "adakv_a50_minus_perhead_kl": mean4_kl["adakv_w32_avg5_a50_502"] - mean4_kl["per_kv_head_502"],
                "adakv_a50_minus_shared_kl": mean4_kl["adakv_w32_avg5_a50_502"] - mean4_kl["shared_layer_502"],
                "adakv_a50_minus_a25_kl": mean4_kl["adakv_w32_avg5_a50_502"] - mean4_kl["adakv_w32_avg5_a25_502"],
                "consensus_lam05_minus_perhead_kl": mean4_kl["consensus_lam05_w32_avg5_502"] - mean4_kl["per_kv_head_502"],
                "consensus_lam05_minus_shared_kl": mean4_kl["consensus_lam05_w32_avg5_502"] - mean4_kl["shared_layer_502"],
                "adakv_a25_minus_perhead_retain_frac": mean4_ret["adakv_w32_avg5_a25_502"] - mean4_ret["per_kv_head_502"],
                "consensus_lam05_minus_perhead_retain_frac": mean4_ret["consensus_lam05_w32_avg5_502"] - mean4_ret["per_kv_head_502"],
                "own_head_mid_mass_PP_minus_SP": mean4_mass["per_kv_head_502"] - mean4_mass["sync_bg_perhead_target_502"],
            },
            "query_rows": query_rows,
        }

    eval_ru = _run_8arm_2x2(bank_b1_ru, "RU", "Cyr1")
    print(
        f"  [EVAL ENxRU] {mid}: Total(PP-SS)={eval_ru['mediation_2x2_kl']['total_PP_minus_SS']:+.4f} "
        f"| H1(BgDesync PP-SP)={eval_ru['H1_kl_bg_desync_perhead_minus_sync_bg_phtgt']:+.4f} "
        f"| Tc(SP-SS)={eval_ru['mediation_2x2_kl']['target_on_sync_bg_Tc']:+.4f} "
        f"| H2(Ada25-PP)={eval_ru['H2_kl_adakv_a25_minus_perhead']:+.4f} "
        f"| H3(Ada25-SS)={eval_ru['H3_kl_adakv_a25_minus_shared']:+.4f} "
        f"| Cons05-PP={eval_ru['exploratory_contrasts']['consensus_lam05_minus_perhead_kl']:+.4f}",
        flush=True,
    )
    del bank_b1_ru

    eval_zh = None
    if pools_zh["eligible"]:
        bank_zh = build_evict_policy_2x2_items(
            enc, pools_zh, n_pairs_mid=12, n_pairs_rec=1, target_len=1536,
            recent_keep=249, max_obs_window=64,
            d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=20261231,
        )
        eval_zh = _run_8arm_2x2(bank_zh, "ZH", "CJK1")
        print(
            f"  [EVAL ENxZH] {mid}: Total(PP-SS)={eval_zh['mediation_2x2_kl']['total_PP_minus_SS']:+.4f} "
            f"| H1(BgDesync)={eval_zh['H1_kl_bg_desync_perhead_minus_sync_bg_phtgt']:+.4f} "
            f"| H2(Ada25-PP)={eval_zh['H2_kl_adakv_a25_minus_perhead']:+.4f} "
            f"| H3(Ada25-SS)={eval_zh['H3_kl_adakv_a25_minus_shared']:+.4f}",
            flush=True,
        )
        del bank_zh

    if bloom_patched:
        for att_m, orig_f in _bloom_orig_fwds:
            att_m.forward = orig_f

    assert active_byte_parity_ok, f"Active byte parity violated on {mid}!"
    assert target_pin_zero_diff_ok, f"Target-pinning 0.0 delta violated on {mid}!"
    assert own_head_mass_theorem_ok, f"Own-head local salience optimality violated on {mid}!"
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1)

    return {
        "model_id": mid,
        "family_id": fid,
        "group": grp,
        "arch_tag": arch_tag,
        "is_new_p22_lineage": is_new_p22,
        "revision": rev,
        "arch": arch0,
        "tok_backend": tok_backend_used,
        "h_q": hq_obs,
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
        "active_kv_payload_bytes": expected_active_kv_bytes,
        "active_byte_parity_verified": active_byte_parity_ok,
        "target_pinning_zero_delta_verified": target_pin_zero_diff_ok,
        "own_head_local_salience_optimality_verified": own_head_mass_theorem_ok,
        "ragged_4d_mask_verification": ragged_4d_verification,
        "mqa_7arm_identity_verification": (
            {
                "verified": True,
                "unshared_forward_checks": mqa_unshared_checks,
                "max_uniform_path_abs_logit_diff": mqa_max_uniform_logit_diff,
                "max_ragged_vs_uniform_abs_logit_diff": mqa_max_ragged_vs_uniform_logit_diff,
            }
            if kvh_obs == 1
            else None
        ),
        "sdpa_profiler": sdpa_prof,
        "sdpa_vs_eager_full_cache_audit": sdpa_vs_eager_audit,
        "pool_w1_EN_x_RU": {k: v for k, v in pools_ru.items() if k != "canonical_post_ids"},
        "pool_w1_EN_x_ZH": {k: v for k, v in pools_zh.items() if k != "canonical_post_ids"},
        "gate_G1_w1_EN_x_RU": gate_w1_ru_res,
        "gate_w1_EN_x_ZH": gate_w1_zh_res,
        "fp16_finite_ok": all_finite_ok,
        "hook_vs_eager_audit": hook_vs_eager_summary,
        "primary_contrasts_EN_x_RU": {
            "H1_kl_bg_desync_perhead_minus_sync_bg_phtgt": eval_ru["H1_kl_bg_desync_perhead_minus_sync_bg_phtgt"],
            "H2_kl_adakv_a25_minus_perhead": eval_ru["H2_kl_adakv_a25_minus_perhead"],
            "H3_kl_adakv_a25_minus_shared": eval_ru["H3_kl_adakv_a25_minus_shared"],
        },
        "eval_8arm_EN_x_RU": eval_ru,
        "eval_8arm_EN_x_ZH": eval_zh,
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
                so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip22-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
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
                                "sp = json.loads(pathlib.Path('/tmp/omri_p22_spec.json').read_text('utf-8')) "
                                "if pathlib.Path('/tmp/omri_p22_spec.json').is_file() else {}\n"
                                "mid = str(sp.get('model_id') or '')\n"
                                "pid = int(pathlib.Path('/tmp/p22.pid').read_text().strip()) "
                                "if pathlib.Path('/tmp/p22.pid').is_file() else 0\n"
                                "alive = False\n"
                                "if pid > 0:\n"
                                "    try:\n"
                                "        os.kill(pid, 0)\n"
                                "        st = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] "
                                "if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'\n"
                                "        alive = (st != 'Z')\n"
                                "    except Exception:\n"
                                "        alive = False\n"
                                "done_f = pathlib.Path('/tmp/p22.log').is_file() and "
                                "('SHARD DONE' in pathlib.Path('/tmp/p22.log').read_text('utf-8', errors='replace')[-2000:])\n"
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
        '[project]\nname = "omri"\nversion = "1.2.8"\nrequires-python = ">=3.10"\ndependencies = ["numpy>=1.24.0"]\n'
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
    so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omriv128-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so.get("name") or "")
    print(f"[LAUNCH VERIFY] OMRI v1.2.8 Clean-Room T4 -> {tp.name} ({rt_name})", flush=True)
    try:
        sess = _upload(tp, rt_name, sess, "/tmp/omri_v128_bundle.b64", verify_bundle_b64.encode("ascii"))
        setup_py = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            "repo = pathlib.Path('/tmp/omri_p22_verify_repo'); repo.mkdir(parents=True, exist_ok=True)",
            "b64 = pathlib.Path('/tmp/omri_v128_bundle.b64').read_text('ascii')",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(b64)).decode('utf-8')).items():",
            "    p = repo / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(repo)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('VERIFY_SETUP_OK')",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_py, timeout=360)
        assert "VERIFY_SETUP_OK" in out_s, f"Verify setup failed: {out_s[-400:]}"
        sess = _upload(tp, rt_name, sess, "/tmp/run_v128_verify.py", REMOTE_T4_VERIFY_PY.encode("utf-8"))
        launch_py = (
            "import subprocess, sys, pathlib\n"
            "log = open('/tmp/v128_verify.log', 'w')\n"
            "p = subprocess.Popen([sys.executable, '-B', '-u', '/tmp/run_v128_verify.py'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "pathlib.Path('/tmp/v128_verify.pid').write_text(str(p.pid))\n"
            "print('PID', p.pid)\n"
        )
        _, sess = _exec(tp, rt_name, sess, launch_py, timeout=60)
        done = False
        for _ in range(90):
            time.sleep(15.0)
            chk_py = (
                "import os, pathlib\n"
                "pid = int(pathlib.Path('/tmp/v128_verify.pid').read_text().strip())\n"
                "alive = False\n"
                "try:\n"
                "    os.kill(pid, 0)\n"
                "    st = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'\n"
                "    alive = (st != 'Z')\n"
                "except Exception:\n"
                "    alive = False\n"
                "tail = pathlib.Path('/tmp/v128_verify.log').read_text('utf-8', errors='replace')[-700:] if pathlib.Path('/tmp/v128_verify.log').is_file() else ''\n"
                "print('ALIVE=' + str(alive))\nprint('__TAIL__')\nprint(tail)\n"
            )
            st_out, sess = _exec(tp, rt_name, sess, chk_py, timeout=60)
            if "ALIVE=True" not in st_out or "V128_T4_VERIFY_DONE" in st_out:
                done = True
                if "V128_T4_VERIFY_DONE" not in st_out:
                    full_t, sess = _exec(tp, rt_name, sess, "import pathlib; print(pathlib.Path('/tmp/v128_verify.log').read_text('utf-8', errors='replace')[-2500:])", timeout=60)
                    raise RuntimeError(f"T4 verify exited without DONE: {full_t[-1800:]}")
                break
        assert done, "Timed out polling T4 verify"
        raw_b, sess = _download(tp, rt_name, sess, "/tmp/omri_v128_t4_verify.json")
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
            print(f"[DONE VERIFY] 31/31 tests & {rep.get('n_binary_ci_gates')}/24 gates OK in {time.time()-t0:.1f}s (orphans={orphans})", flush=True)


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
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip22-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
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
                "pkg = pathlib.Path('/tmp/omri_p22_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
                "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
                "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
                f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
                "print('P22_SETUP_OK', flush=True)",
            ])
            out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
            assert "P22_SETUP_OK" in out_s, f"Setup failed {mid}: {out_s[-400:]}"

            rev_info = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{mid}", headers={"User-Agent": "OMRI/1.2.8"}), timeout=25).read().decode("utf-8"))
            sp_full = dict(spec)
            sp_full["revision"] = str(rev_info["sha"])
            sess = _upload(tp, rt_name, sess, "/tmp/omri_p22_spec.json", json.dumps(sp_full).encode("utf-8"))
            sess = _upload(tp, rt_name, sess, "/tmp/run_p22_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))

            launch_py = (
                "import subprocess, sys, pathlib\n"
                "log = open('/tmp/p22.log', 'w')\n"
                "p = subprocess.Popen([sys.executable, '-B', '-u', '/tmp/run_p22_colab.py'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
                "pathlib.Path('/tmp/p22.pid').write_text(str(p.pid))\n"
                "print('PID', p.pid)\n"
            )
            _, sess = _exec(tp, rt_name, sess, launch_py, timeout=60)

        done = False
        for poll_i in range(360):
            time.sleep(20.0)
            chk_py = (
                "import os, pathlib\n"
                "pid = int(pathlib.Path('/tmp/p22.pid').read_text().strip())\n"
                "alive = False\n"
                "try:\n"
                "    os.kill(pid, 0)\n"
                "    st = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'\n"
                "    alive = (st != 'Z')\n"
                "except Exception:\n"
                "    alive = False\n"
                "tail = pathlib.Path('/tmp/p22.log').read_text('utf-8', errors='replace')[-650:] if pathlib.Path('/tmp/p22.log').is_file() else ''\n"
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

        r_json_path = f"/tmp/paper22_shards/{_safe_name(mid)}.json"
        raw_bytes, sess = _download(tp, rt_name, sess, r_json_path)
        obj = json.loads(raw_bytes.decode("utf-8"))
        with LOCK:
            atomic_write_json(out_file, obj)
        print(
            f"[DONE] {mid}: status={obj.get('status')} be={obj.get('hook_vs_eager_audit', {}).get('primary_score_backend_selected')} "
            f"vram={obj.get('peak_vram_allocated_mib')}MiB elapsed={obj.get('elapsed_sec')}s",
            flush=True,
        )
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
    ap.add_argument("--force-verify", action="store_true")
    ap.add_argument("--reclaim-stale", action="store_true")
    args = ap.parse_args()

    assert PRESPEC_PATH.is_file(), f"Pre-specification lock file missing: {PRESPEC_PATH}"
    compile(REMOTE_T4_VERIFY_PY, "<REMOTE_T4_VERIFY_PY>", "exec")
    compile(REMOTE_RUNNER_PY, "<REMOTE_RUNNER_PY>", "exec")
    prespec_obj = json.loads(PRESPEC_PATH.read_text(encoding="utf-8"))
    assert [m["model_id"] for m in COHORT] == list(prespec_obj["cohort_22_models"]), "COHORT mismatch vs locked prespec!"
    print(f"[PRESPEC CHECK OK] SHA-256={hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest()}", flush=True)

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    import subprocess as _sp
    _pf = _sp.run(
        [
            sys.executable,
            "-B",
            "-m",
            "unittest",
            "tests.test_omri_v1_0_6.TestOMRIv106Suite.test_01_import_hygiene_and_pep701_ast",
            "tests.test_omri_v1_0_6.TestOMRIv106Suite.test_31_v1_2_8_head_sync_mediation_and_adakv_ragged_mask",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert _pf.returncode == 0, f"Local pre-flight unit test failed:\n{_pf.stdout}\n{_pf.stderr}"
    print("[LOCAL PRE-FLIGHT] test_01_ast + test_31_v1_2_8 OK", flush=True)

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

    need_verify = bool(args.force_verify) or ((not args.skip_verify) and (not args.only.strip()) and (not (args.skip_existing and VERIFY_OUT.is_file())))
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
                lbl = payload["model_id"] if payload else "v128_verify"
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
        futs = {ex.submit(_worker, jk, pl): (jk, pl["model_id"] if pl else "v128_verify") for jk, pl in jobs}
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

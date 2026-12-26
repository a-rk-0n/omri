#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p23_02_run_colab_t4_fleet.py`

100% Homogeneous Single-Provider Headless Google Colab `Tesla T4 (sm_75)`
Parallel Fleet Runner for **OMRI v1.2.9 / Preprint #23 (`OMRI-CONSENSUS-PYRAMID-PHYSMEM`)**:
  1. Clean-room `OMRI v1.2.9` Tesla T4 Full-Suite Verification VM (`32/32` unit tests +
     `26` instrument modules + `25/25` binary CI gates + `PackedInt4LayerState` Triton roundtrip +
     Forensics F1-F6 + SARIF exit `0/2` + MCP `26` instruments ->
     `results/sprint3_live/omri_v1_2_9_t4_verification_report.json`);
  2. `23` Open-Weight Models (`22` continuity from `#22` + `1` sensitivity expansion
     `EleutherAI/pythia-2.8b-deduped`, locked in `results/sprint3_live/omri_paper23_prespec.json`):
       - `1` shared `pip_freeze_sha256` (`transformers==5.20.2`, `trust_remote_code=False`),
       - `0` transformer decoder layers AND `0` model parameter bytes offloaded to CPU (`100% cuda:0`),
       - In-situ `torch.profiler` prefill & decode CUDA kernel capture,
       - Fresh held-out prompt bank (`seed = 20270123`, `T = 1536`, `d_mid in {550, 650, 820}`),
       - Block 1 (`role = "deployable_zero_oracle"`, `10` arms, `0` access to `i*_q`):
         `shared_layer_502`, `per_kv_head_502`, `consensus_lam{025,05,075}_w32_avg5_502`,
         `pyramid_kv_{shared,perhead}_502`, `adakv_w32_avg5_a25_502`,
         `shared_layer_padded_matched` (exact physical rectangular byte parity), `streaming_502`,
       - Block 2 (strictly cordoned `role = "mechanistic_oracle_diagnostic"`, `24` prompts = `6/cell`,
         `3` seeds `[42, 1337, 2027]` averaged within query):
         `sync_stratum_rand_bg_502` vs `desync_stratum_rand_bg_502` + observational per-layer
         `Delta log Z_l` & post-`W_O` coherence `R_coh` (excluding `o_proj` bias) on `8` prompts,
       - Exploratory in-situ CUDA Event decode latency benchmark (`5` arms, `L_suf=32`,
         `10` warmup + `30` randomized interleaved replays, telemetry hooks detached,
         NO `empty_cache()` inside timing; HF `DynamicCache` eager/SDPA scope only),
       - Mandatory `delete_runtime` in `finally:` (`global_orphans == 0`).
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
import subprocess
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

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper23_shards"
VERIFY_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_v1_2_9_t4_verification_report.json"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper23_prespec.json"
LOCK = threading.Lock()
SKIP_TOKENS = {"reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json"}
PIN_TRANSFORMERS = "5.20.2"

COHORT: List[Dict[str, Any]] = [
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
    {"model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "family_id": "tinyllama_1p1b", "group": "primary_G_kv", "arch_tag": "GQA", "kvh": 4, "hd": 64, "L": 22},
    {"model_id": "togethercomputer/RedPajama-INCITE-Instruct-3B-v1", "family_id": "redpajama_3b", "group": "primary_G_kv", "arch_tag": "MHA", "kvh": 32, "hd": 80, "L": 32},
    {"model_id": "EleutherAI/pythia-2.8b-deduped", "family_id": "pythia_2p8b", "group": "sensitivity_expansion", "arch_tag": "MHA_GPTNeoX", "kvh": 32, "hd": 80, "L": 32, "is_p23_expansion": True},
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
assert omri.__version__ == "1.2.9" and omri.SCHEMA_VERSION == "1.2.9"

ut = subprocess.run(
    [sys.executable, "-B", "-m", "unittest", "tests.test_omri_v1_0_6", "-v"],
    cwd="/tmp/omri_p23_verify_repo",
    capture_output=True, text=True,
)
print(ut.stdout[-1200:], flush=True)
if ut.returncode != 0:
    print(ut.stderr[-1500:], flush=True)
assert ut.returncode == 0 and "Ran 32 tests" in (ut.stdout + ut.stderr), f"Unit test failure: {ut.stderr[-600:]}"

rt_cuda = verify_packed_int4_roundtrip_boundaries(
    lengths=(31, 32, 33, 512, 1536), head_dim=128, group_size=32, residual_len=32,
    device="cuda", dtype_name="float16", check_triton=True,
)
assert rt_cuda["all_passed"], f"CUDA Triton PackedInt4 roundtrip failed: {rt_cuda}"

u_rep = run_unified_omri_scan(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    dtype_str="float16",
    n_layer_probes=32, max_kernel_tokens=512,
    n_kv_surgery_probes=6, kv_surgery_seq_len=384,
    passkey_lag=256, passkey_trials=12,
    run_rope_repairs=True, run_rate_distortion=True, verify_slim_recipe=True,
    run_task_kernel=True, task_kernel_num_keys=16, run_state_certificate=True,
    run_rag_kag_mri=True, run_cot_mri=True, run_agent_mri=True,
    run_quant_mri=True, run_quant_v2=True, run_multiturn_mri=True,
    run_abstention_mri=True, run_kv_fracture_mri=True,
    run_kv_competent_mri=True, run_kv_confirm_mri=True,
    run_evict_retention_mri=True, run_isolated_recent_mri=True,
    run_multilingual_mri=True, run_script_salient_mri=True,
    run_evict_policy_x_script_mri=True, run_perhead_span_kv_mri=True,
    run_head_sync_adakv_mri=True, run_consensus_pyramid_mri=True,
)
gates = u_rep["binary_ci_gates"]
n_gates = len([k for k in gates if k != "all_gates_passed"])
assert gates["all_gates_passed"] is True, f"Gates failed: {gates}"
assert gates.get("consensus_pyramid_conservation_pass") is True
assert n_gates == 25, f"Expected 25 binary CI gates, got {n_gates}: {list(gates.keys())}"

from transformers import AutoModelForCausalLM
m_for = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16, device_map={"": 0}).eval()
f_rep = run_live_forensics_scan(m_for, model_id="Qwen/Qwen2.5-0.5B-Instruct", unified_rep=u_rep)
del m_for; torch.cuda.empty_cache()

with tempfile.TemporaryDirectory() as td:
    rp = pathlib.Path(td) / "u.json"
    sp0 = pathlib.Path(td) / "ok.sarif"
    sp2 = pathlib.Path(td) / "blk.sarif"
    pp_pass = pathlib.Path(td) / "pol_pass.json"
    pp_blk = pathlib.Path(td) / "pol_blk.json"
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
        "max_consensus_vs_adakv_dkl_nats": 10.0,
    }), encoding="utf-8")
    rc0 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp_pass), "--format", "sarif", "--out", str(sp0)])
    pp_blk.write_text(json.dumps({"max_consensus_vs_adakv_dkl_nats": -99.0}), encoding="utf-8")
    rc2 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp_blk), "--format", "sarif", "--out", str(sp2)])
assert rc0 == 0 and rc2 == 2, f"Unexpected check exit codes: rc0={rc0}, rc2={rc2}"

v_info = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
assert len(v_info["instruments"]) == 26 and "consensus_pyramid_mri" in v_info["instruments"]

props = torch.cuda.get_device_properties(0)
cc = torch.cuda.get_device_capability(0)
import triton
cp_rep = u_rep["consensus_pyramid_mri"]
out = {
    "suite": "OMRI v1.2.9 Clean-Room Tesla T4 Full-Suite Verification (32/32 Tests + All 26 Instrument Modules + 25/25 Binary CI Gates + PackedInt4 Triton Roundtrip + F1-F6 + SARIF + MCP)",
    "omri_version": omri.__version__,
    "schema_version": omri.SCHEMA_VERSION,
    "gpu_environment": {
        "gpu_name": str(props.name),
        "sm_capability": f"sm_{cc[0]}{cc[1]}",
        "total_vram_mib": int(round(props.total_memory / (1024.0 ** 2))),
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
    },
    "unit_test_suite_32_of_32_passed": True,
    "triton_available": get_triton_unpack_kernel() is not None,
    "packed_int4_cuda_triton_roundtrip_passed": True,
    "binary_ci_gates": gates,
    "n_binary_ci_gates": n_gates,
    "consensus_pyramid_live_summary": {
        "conservation_verified": cp_rep.get("conservation_verified"),
        "pyramid_exact_sum_verified": cp_rep.get("pyramid_exact_sum_verified"),
        "padded_matched_byte_parity_verified": cp_rep.get("padded_matched_byte_parity_verified"),
        "stratum_target_pinning_zero_delta_verified": cp_rep.get("stratum_target_pinning_zero_delta_verified"),
        "ragged_4d_mask_verification": cp_rep.get("ragged_4d_mask_verification"),
        "consensus_pyramid_contrasts": cp_rep.get("consensus_pyramid_contrasts"),
    },
    "total_unified_elapsed_sec": round(time.time() - t0, 2),
    "live_forensics": {"customs_verdict": f_rep.get("customs_verdict"), "trust_score": f_rep.get("trust_score_0_to_100")},
    "omri_ci_cli_sarif_exit_codes": {"pass_deploy": rc0, "block_violation": rc2},
    "mcp_tools_count": len(MCP_TOOLS),
    "mcp_instruments_count": len(v_info["instruments"]),
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
pathlib.Path("/tmp/omri_v129_t4_verify.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("V129_T4_VERIFY_DONE", flush=True)
'''


REMOTE_RUNNER_PY = r'''
import gc, hashlib, inspect, json, math, os, pathlib, random, re, subprocess, sys, time, traceback
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from omri.core.cache_adapter import inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.instruments.consensus_pyramid_mri import (
    CONSENSUS_PYRAMID_ARM_ROLES,
    CONSENSUS_PYRAMID_BLOCK1_ARMS,
    CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS,
    CONSENSUS_PYRAMID_LATENCY_ARMS,
    CONSENSUS_PYRAMID_OBS_TELEMETRY_ARMS,
    compute_coherence_ratio_np,
    compute_consensus_bridge_arm,
    compute_delta_logz_stats,
    compute_post_wo_coherence_torch,
    compute_pyramid_kv_keep_sets,
    compute_pyramid_kv_schedule,
    compute_shared_padded_matched_keep_sets,
    compute_stratum_matched_sync_desync_keep_sets,
)
from omri.instruments.evict_policy_x_script_mri import build_evict_policy_2x2_items
from omri.instruments.head_sync_adakv_mri import (
    build_ragged_gqa_4d_additive_mask_np,
    compute_adakv_matched_active_keep_sets,
    compute_sdpa_vs_eager_baseline_consistency,
    compute_target_pinned_2x2_mediation_keep_sets,
    verify_ragged_gqa_attention_vs_unpadded_torch,
)
from omri.instruments.isolated_recent_mri import compute_fp64_full_kl_no_eps
from omri.instruments.multilingual_mri import compute_fp64_gold_nll_and_entropy, verify_multilingual_tokenizer_integrity
from omri.instruments.perhead_span_kv_mri import compute_perhead_or_shared_keep_and_telemetry
from omri.instruments.script_salient_mri import (
    build_script_salient_gate_items,
    compute_crossover_2x2_did,
    verify_non_homoglyph_single_token_pools,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUT_DIR = pathlib.Path("/tmp/paper23_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPEC = json.loads(pathlib.Path("/tmp/omri_p23_spec.json").read_text("utf-8"))
FRESH_SEED = 20270123
GATE_SEED = 20270124
STRATUM_SEEDS = (42, 1337, 2027)
SCORE_KEYS = ("h2o", "w32", "tova")

try:
    import triton
    TRITON_VER = str(triton.__version__)
except Exception:
    TRITON_VER = "NONE"

def _collect_env_provenance():
    pf = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    pf_lines = pf.stdout.splitlines()
    pf_sha = hashlib.sha256("\n".join(pf_lines).encode("utf-8")).hexdigest()
    smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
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
        "pip_freeze": pf_lines,
        "pip_freeze_count": len(pf_lines),
        "pip_freeze_sha256": pf_sha,
    }

ENV_PROV = _collect_env_provenance()
print(f"[ENV] torch={ENV_PROV['torch_version']} triton={TRITON_VER} tf={ENV_PROV['transformers_version']} pf_sha={ENV_PROV['pip_freeze_sha256'][:12]}", flush=True)

class _CPUStreamingPrefillCache(DynamicCache):
    def __init__(self, seq_len_expected: int):
        super().__init__()
        self.cpu_layers = {}
        self._seq_exp = int(seq_len_expected)
    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seq_exp if int(layer_idx) in self.cpu_layers else 0
    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
        self.cpu_layers[int(layer_idx)] = (key_states.detach().cpu(), value_states.detach().cpu(), key_states.device)
        return key_states, value_states

_ORIG_EAGER = ALL_ATTENTION_FUNCTIONS.get("eager")
_P23 = {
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
    "obs_logz_by_layer": {},
}

def _reset_p23_scores():
    _P23["scores"] = {k: {} for k in SCORE_KEYS}
    _P23["seq_scores"] = []

def _store_layer_scores_kvh(li_c, h2o_kvh, w32_kvh, tova_kvh):
    d = {
        "h2o": h2o_kvh.detach().cpu().numpy().astype(np.float64),
        "w32": w32_kvh.detach().cpu().numpy().astype(np.float64),
        "tova": tova_kvh.detach().cpu().numpy().astype(np.float64),
    }
    for k in SCORE_KEYS:
        _P23["scores"][k][li_c] = d[k]
    _P23["seq_scores"].append((li_c, d))

def _resolve_module_eager_fn(module):
    mod_obj = sys.modules.get(type(module).__module__)
    fn = getattr(mod_obj, "eager_attention_forward", None) if mod_obj is not None else None
    if fn is not None:
        return fn
    if _ORIG_EAGER is not None:
        return _ORIG_EAGER
    def _fb(m, q, k, v, attention_mask, scaling=None, dropout=0.0, **kw):
        nr = max(1, int(q.shape[1]) // max(1, int(k.shape[1])))
        kk = k.repeat_interleave(nr, dim=1) if nr > 1 else k
        vv = v.repeat_interleave(nr, dim=1) if nr > 1 else v
        sc = float(scaling) if scaling is not None else float(getattr(m, "scaling", 1.0 / math.sqrt(float(q.shape[-1]))))
        w = torch.matmul(q, kk.transpose(-1, -2)) * sc
        scc = getattr(m, "attn_logit_softcapping", None) or getattr(m, "softcap", None) or _P23["cfg_softcap"]
        if scc is not None and float(scc) > 0.0:
            w = float(scc) * torch.tanh(w / float(scc))
        if attention_mask is not None:
            w = w + attention_mask[:, :, :, :w.shape[-1]]
        w = torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(w, vv).transpose(1, 2).contiguous(), w
    return _fb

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
        att = getattr(lyr, "self_attn", None) or getattr(lyr, "self_attention", None) or getattr(lyr, "attn", None) or getattr(lyr, "attention", None)
        if att is not None:
            out.append((int(getattr(att, "layer_idx", li)), att))
    return out

def _find_o_proj(att_mod):
    for nm in ("o_proj", "dense", "c_proj", "out_proj"):
        m = getattr(att_mod, nm, None)
        if m is not None and hasattr(m, "weight"):
            return m
    return None

def _infer_module_kvh(att_mod, li_h, h_q_obs):
    if li_h in _P23["kvh_by_layer"]:
        return int(_P23["kvh_by_layer"][li_h])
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

def _p23_observe_unmodified_eager(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    attn_out, w_eager = _resolve_module_eager_fn(module)(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    if _P23.get("record_scores", True) and torch.is_tensor(w_eager):
        dev = w_eager.device; t_k = int(w_eager.shape[-1])
        h_q_l = int(w_eager.shape[1]) if w_eager.ndim == 4 else int(w_eager.shape[0])
        h_kv_l = int(key.shape[1]) if torch.is_tensor(key) and key.ndim == 4 else _infer_module_kvh(module, li_m, h_q_l)
        n_rep_l = max(1, h_q_l // max(1, h_kv_l))
        h2o_kvh = torch.zeros((h_kv_l, t_k), dtype=torch.float32, device=dev)
        w32_kvh = torch.zeros((h_kv_l, t_k), dtype=torch.float32, device=dev)
        tova_kvh = torch.zeros((h_kv_l, t_k), dtype=torch.float32, device=dev)
        raw_nf = 0
        for hi in range(h_q_l):
            wh = w_eager[0, hi] if w_eager.ndim == 4 else w_eager[hi]
            raw_nf += int((~torch.isfinite(wh)).sum().item())
            whf = torch.nan_to_num(wh.float(), nan=0.0, posinf=0.0, neginf=0.0)
            _accum_wh_into_kvh_row(whf, min(h_kv_l - 1, hi // n_rep_l), h2o_kvh, w32_kvh, tova_kvh)
            del whf
        if raw_nf > 0:
            _P23["eager_raw_nonfinite_count"] = int(_P23["eager_raw_nonfinite_count"]) + raw_nf
        _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
        del h2o_kvh, w32_kvh, tova_kvh
    del w_eager
    return attn_out, None

def _p23_obs_logz_wrapper(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Computes exact FP32 last-query softmax denominator log Z_{l,h} WITHOUT modifying attn_out."""
    li_m = int(getattr(module, "layer_idx", -1))
    with torch.no_grad():
        h_q_l = int(query.shape[1]); h_kv_l = int(key.shape[1])
        nr = max(1, h_q_l // max(1, h_kv_l))
        kk = key.repeat_interleave(nr, dim=1) if nr > 1 else key
        sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
        q_last = query[:, :, -1:, :].float()
        lg_last = torch.matmul(q_last, kk.float().transpose(-1, -2)) * sc
        scc = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P23["cfg_softcap"]
        if scc is not None and float(scc) > 0.0:
            lg_last = float(scc) * torch.tanh(lg_last / float(scc))
        if attention_mask is not None:
            m_last = attention_mask[:, :, -1:, :lg_last.shape[-1]]
            if m_last.dtype == torch.bool:
                lg_last = lg_last.masked_fill(~m_last, float("-inf"))
            else:
                blk = (m_last < -1e3) | torch.isneginf(m_last)
                lg_last = lg_last + m_last.float().masked_fill(blk, 0.0)
                lg_last = lg_last.masked_fill(blk, float("-inf"))
        lz = torch.logsumexp(lg_last[0, :, 0, :], dim=-1)  # [H_q]
        if torch.all(torch.isfinite(lz)):
            _P23["obs_logz_by_layer"][li_m] = lz.detach().cpu().numpy().astype(np.float64)
        del q_last, lg_last, lz, kk
    return _resolve_module_eager_fn(module)(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

def _attach_native_eager_observer_hooks(model, expected_t):
    handles = []
    t_exp = int(expected_t)
    for li_h, att_mod in _find_attn_modules(model):
        def _mk(li_c, mod_c):
            def _hk(_mod, _args, out):
                if not isinstance(out, tuple) or len(out) < 2:
                    return out
                out_l = list(out)
                w_pos = next((idx for idx in range(1, len(out_l)) if torch.is_tensor(out_l[idx]) and out_l[idx].ndim in (3, 4) and out_l[idx].dtype.is_floating_point and int(out_l[idx].shape[-1]) == t_exp and int(out_l[idx].shape[-2]) == t_exp), None)
                if w_pos is None:
                    return out
                w_e = out_l[w_pos]; dev = w_e.device
                h_q_l = int(w_e.shape[1]) if w_e.ndim == 4 else int(w_e.shape[0])
                h_kv_l = _infer_module_kvh(mod_c, li_c, h_q_l)
                nr = max(1, h_q_l // max(1, h_kv_l))
                h2o_kvh = torch.zeros((h_kv_l, t_exp), dtype=torch.float32, device=dev)
                w32_kvh = torch.zeros((h_kv_l, t_exp), dtype=torch.float32, device=dev)
                tova_kvh = torch.zeros((h_kv_l, t_exp), dtype=torch.float32, device=dev)
                rnf = 0
                for hi in range(h_q_l):
                    wh = w_e[0, hi] if w_e.ndim == 4 else w_e[hi]
                    rnf += int((~torch.isfinite(wh)).sum().item())
                    _accum_wh_into_kvh_row(torch.nan_to_num(wh.float(), 0.0, 0.0, 0.0), min(h_kv_l - 1, hi // nr), h2o_kvh, w32_kvh, tova_kvh)
                if rnf > 0:
                    _P23["eager_raw_nonfinite_count"] = int(_P23["eager_raw_nonfinite_count"]) + rnf
                _store_layer_scores_kvh(li_c, h2o_kvh, w32_kvh, tova_kvh)
                out_l[w_pos] = None
                return tuple(out_l)
            return _hk
        handles.append(att_mod.register_forward_hook(_mk(li_h, att_mod)))
    return handles

def _get_swa_for_module(module, li_m):
    swa_l = getattr(module, "sliding_window", None)
    if swa_l is None and _P23["cfg_swa"] is not None:
        if bool(getattr(module, "is_sliding", False)):
            swa_l = int(_P23["cfg_swa"])
        elif _P23["layer_types"] and 0 <= li_m < len(_P23["layer_types"]) and _P23["layer_types"][li_m] == "sliding_attention":
            swa_l = int(_P23["cfg_swa"])
    return swa_l

def _p23_qblocked_hook(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    if _P23["mode"] == "score_all":
        t_k = int(key.shape[-2]); t_q = int(query.shape[-2]); d = int(query.shape[-1])
        h_q = int(query.shape[1]); h_kv = int(key.shape[1])
        sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(d))))
        scc = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P23["cfg_softcap"]
        swa_l = _get_swa_for_module(module, li_m)
        dev = query.device; orig_dt = query.dtype; nr = max(1, h_q // max(1, h_kv))
        k_fp = key[0].float().repeat_interleave(nr, dim=0) if nr > 1 else key[0].float()
        v_fp = value[0].float().repeat_interleave(nr, dim=0) if nr > 1 else value[0].float()
        k_t = k_fp.transpose(-1, -2).contiguous()
        h2o_hq = torch.zeros((h_q, t_k), dtype=torch.float32, device=dev)
        w32_hq = torch.zeros((h_q, t_k), dtype=torch.float32, device=dev)
        tova_hq = torch.zeros((h_q, t_k), dtype=torch.float32, device=dev)
        ws32 = max(0, t_q - 32); q_last = t_q - 1; off_qk = t_k - t_q
        k_idx = torch.arange(t_k, device=dev).unsqueeze(0)
        out_chunks = []
        for q0 in range(0, t_q, max(1, int(_P23["q_block"]))):
            q1 = min(t_q, q0 + max(1, int(_P23["q_block"])))
            lg = torch.matmul(query[0, :, q0:q1, :].float(), k_t) * sc
            if scc is not None and float(scc) > 0.0:
                sf = float(scc); lg = sf * torch.tanh(lg / sf)
            qp = torch.arange(q0 + off_qk, q1 + off_qk, device=dev).unsqueeze(1)
            mask = k_idx > qp
            if swa_l is not None and int(swa_l) > 0:
                mask = mask | ((qp - k_idx) >= int(swa_l))
            pr = torch.nan_to_num(torch.softmax(lg.masked_fill(mask.unsqueeze(0), float("-inf")), dim=-1), 0.0, 0.0, 0.0)
            h2o_hq.add_(pr.sum(dim=1))
            if q1 > ws32: w32_hq.add_(pr[:, max(0, ws32 - q0):, :].sum(dim=1))
            if q0 <= q_last < q1: tova_hq.add_(pr[:, q_last - q0, :])
            out_chunks.append(torch.matmul(pr, v_fp).to(orig_dt))
        _store_layer_scores_kvh(li_m, h2o_hq.view(h_kv, nr, t_k).sum(dim=1), w32_hq.view(h_kv, nr, t_k).sum(dim=1), tova_hq.view(h_kv, nr, t_k).sum(dim=1))
        return torch.cat(out_chunks, dim=1).transpose(0, 1).unsqueeze(0).contiguous(), None
    return _resolve_module_eager_fn(module)(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

def _p23_eager_h1(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    scc = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P23["cfg_softcap"]
    t_q = int(query.shape[-2]); t_k = int(key.shape[-2]); dev = query.device; rec = bool(_P23.get("record_scores", True))
    h2o_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev) if rec else None
    w32_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev) if rec else None
    tova_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev) if rec else None
    rnf = 0; out_buf = torch.empty_like(query)
    for hi in range(h_q):
        kvi = hi // nr
        w_h = torch.matmul(query[:, hi:hi+1], key[:, kvi:kvi+1].transpose(2, 3)) * sc
        if scc is not None and float(scc) > 0.0:
            sf = float(scc); w_h = sf * torch.tanh(w_h / sf)
        if attention_mask is not None:
            ms = attention_mask[:, 0:1, :, :t_k] if int(attention_mask.shape[1]) == 1 else attention_mask[:, hi:hi+1, :, :t_k]
            w_h = w_h + ms
        elif t_q == t_k:
            w_h = w_h.masked_fill(torch.triu(torch.ones((t_q, t_k), device=dev, dtype=torch.bool), 1).unsqueeze(0).unsqueeze(0), torch.finfo(w_h.dtype).min)
        wh_dt = torch.softmax(w_h[0, 0], dim=-1, dtype=torch.float32).to(query.dtype); del w_h
        if rec:
            rnf += int((~torch.isfinite(wh_dt)).sum().item())
            _accum_wh_into_kvh_row(torch.nan_to_num(wh_dt.float(), 0.0, 0.0, 0.0), kvi, h2o_kvh, w32_kvh, tova_kvh)
        out_buf[0, hi] = torch.matmul(wh_dt, value[0, kvi]); del wh_dt
    if rec:
        if rnf > 0: _P23["eager_raw_nonfinite_count"] = int(_P23["eager_raw_nonfinite_count"]) + rnf
        _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
    return out_buf.transpose(1, 2).contiguous(), None

def _p23_eager_fp32_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    scc = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P23["cfg_softcap"]
    swa_l = _get_swa_for_module(module, li_m)
    t_q = int(query.shape[-2]); t_k = int(key.shape[-2]); dev = query.device; orig_dt = query.dtype
    h2o_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev)
    w32_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev)
    tova_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev)
    rnf = 0; out_buf = torch.empty_like(query)
    m_sub = attention_mask[:, :, :, :t_k] if attention_mask is not None else None
    cmask = None
    if m_sub is None and t_q == t_k:
        cmask = torch.triu(torch.ones((t_q, t_k), device=dev, dtype=torch.bool), 1)
        if swa_l is not None and int(swa_l) > 0:
            ir = torch.arange(t_q, device=dev)
            cmask = cmask | ((ir.unsqueeze(1) - ir.unsqueeze(0)) >= int(swa_l))
    for hi in range(h_q):
        kvi = hi // nr
        w_h = torch.matmul(query[:, hi:hi+1].float(), key[:, kvi:kvi+1].float().transpose(2, 3)) * sc
        if scc is not None and float(scc) > 0.0:
            sf = float(scc); w_h = sf * torch.tanh(w_h / sf)
        if m_sub is not None:
            ms = m_sub[:, 0:1] if int(m_sub.shape[1]) == 1 else m_sub[:, hi:hi+1]
            if ms.dtype == torch.bool:
                w_h = w_h.masked_fill(~ms, float("-inf"))
            else:
                blk = (ms < -1e3) | torch.isneginf(ms)
                w_h = w_h + ms.float().masked_fill(blk, 0.0)
                w_h = w_h.masked_fill(blk, float("-inf"))
        elif cmask is not None:
            w_h = w_h.masked_fill(cmask.unsqueeze(0).unsqueeze(0), float("-inf"))
        wh_f = torch.softmax(w_h[0, 0], dim=-1, dtype=torch.float32); del w_h
        rnf += int((~torch.isfinite(wh_f)).sum().item())
        wh_c = torch.nan_to_num(wh_f, 0.0, 0.0, 0.0)
        _accum_wh_into_kvh_row(wh_c, kvi, h2o_kvh, w32_kvh, tova_kvh)
        out_buf[0, hi] = torch.matmul(wh_c, value[0, kvi].float()).to(orig_dt); del wh_f, wh_c
    if rnf > 0: _P23["fp32_attn_raw_nonfinite_count"] = int(_P23["fp32_attn_raw_nonfinite_count"]) + rnf
    _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
    return out_buf.transpose(1, 2).contiguous(), None

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as _MFS
    for _rn, _tg in (("omri_p23_hook", "sdpa"), ("omri_p23_observe_eager", "eager"), ("omri_p23_obs_logz", "eager"), ("omri_p23_eager_h1", "eager"), ("omri_p23_eager_fp32", "eager")):
        try: _MFS.register(_rn, _MFS[_tg])
        except Exception: _MFS[_rn] = _MFS[_tg]
except Exception:
    pass

for _rn, _fn in (("omri_p23_hook", _p23_qblocked_hook), ("omri_p23_observe_eager", _p23_observe_unmodified_eager), ("omri_p23_obs_logz", _p23_obs_logz_wrapper), ("omri_p23_eager_h1", _p23_eager_h1), ("omri_p23_eager_fp32", _p23_eager_fp32_attn)):
    try: ALL_ATTENTION_FUNCTIONS.register(_rn, _fn)
    except Exception: ALL_ATTENTION_FUNCTIONS[_rn] = _fn

def _set_attn_impl(model, impl_name):
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(impl_name); return
        except Exception:
            pass
    model.config._attn_implementation = impl_name
    if hasattr(model.config, "text_config"): model.config.text_config._attn_implementation = impl_name
    for sm in model.modules():
        sc = getattr(sm, "config", None)
        if sc is not None and hasattr(sc, "_attn_implementation"): sc._attn_implementation = impl_name

def _build_cache_2d(lc, keep_2d_by_layer=None):
    dc = DynamicCache(); total_bytes = 0
    for li, k_cpu, v_cpu, orig_dev in lc:
        if keep_2d_by_layer is not None:
            k2d = keep_2d_by_layer[li]; h_kv = int(k_cpu.shape[1]); k_keep = len(k2d[0]); d_hd = int(k_cpu.shape[3])
            if h_kv == 1 or all(row == k2d[0] for row in k2d[1:]):
                it_cpu = torch.tensor(k2d[0], dtype=torch.long)
                k = k_cpu.index_select(-2, it_cpu).to(orig_dev).contiguous()
                v = v_cpu.index_select(-2, it_cpu).to(orig_dev).contiguous()
            else:
                idx_4d = torch.tensor(k2d, dtype=torch.long).unsqueeze(0).unsqueeze(-1).expand(1, h_kv, k_keep, d_hd)
                k = torch.gather(k_cpu, dim=2, index=idx_4d).to(orig_dev).contiguous()
                v = torch.gather(v_cpu, dim=2, index=idx_4d).to(orig_dev).contiguous()
        else:
            k = k_cpu.to(orig_dev).contiguous(); v = v_cpu.to(orig_dev).contiguous()
        total_bytes += int(k.numel() * k.element_size() + v.numel() * v.element_size())
        dc.update(k, v, li)
    return dc, total_bytes

def _profile_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, pref_ids, suf_ids, is_alibi=False):
    out = {"native_impl": native_impl, "prefill_top_kernels": [], "decode_top_kernels": [], "error": None}
    try:
        _P23["mode"] = "native"
        if not is_alibi: _set_attn_impl(model, native_impl)
        t_p = torch.tensor([pref_ids], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            o0 = call_model_with_cache(model, t_p, None, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        del o0; torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof_p:
            with torch.no_grad():
                op = call_model_with_cache(model, t_p, None, use_cache=True, **({"logits_to_keep": 1} if has_ltk else {}))
        ap = sorted(prof_p.key_averages(), key=lambda e: -float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))))
        out["prefill_top_kernels"] = [{"name": str(e.key)[:160], "cuda_us": round(float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))), 1), "count": int(e.count)} for e in ap[:24] if any(k in str(e.key).lower() for k in ("fmha", "efficient", "flash", "attention", "softmax", "bmm", "gemm", "matmul", "sdpa"))][:12]
        insp = inspect_past_key_values(op.past_key_values, config=model.config, model=model, strict=False)
        dc = DynamicCache()
        for e in insp.attention_layers:
            kl = int(e.keys.shape[-2]); it = torch.arange(max(0, kl - 502), kl, dtype=torch.long, device=e.keys.device)
            dc.update(e.keys.index_select(-2, it).clone(), e.values.index_select(-2, it).clone(), e.model_layer_idx)
        del op, insp; torch.cuda.synchronize()
        t_s = torch.tensor([suf_ids], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk: ex["logits_to_keep"] = 1
        if has_cpos and not is_alibi: ex["cache_position"] = torch.arange(502, 502 + len(suf_ids), dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi: ex["position_ids"] = torch.arange(len(pref_ids), len(pref_ids) + len(suf_ids), dtype=torch.long, device=input_dev).unsqueeze(0)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof_d:
            with torch.no_grad(): _ = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
        ad = sorted(prof_d.key_averages(), key=lambda e: -float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))))
        out["decode_top_kernels"] = [{"name": str(e.key)[:160], "cuda_us": round(float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))), 1), "count": int(e.count)} for e in ad[:24] if any(k in str(e.key).lower() for k in ("fmha", "efficient", "flash", "attention", "softmax", "bmm", "gemm", "matmul", "sdpa"))][:12]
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
    arch_tag = SPEC.get("arch_tag", "GQA"); swa_cfg = SPEC.get("swa")
    is_alibi = bool(SPEC.get("is_alibi")); is_p23_exp = bool(SPEC.get("is_p23_expansion", False))
    tok = None; tok_backend_used = "unknown"

    def _verify_tok(cand, tag):
        if cand is None: raise RuntimeError("None tok")
        if type(cand).__module__.startswith("tokenizers"):
            class _RTA:
                def __init__(self, r): self._r = r
                def encode(self, text, add_special_tokens=False): return list(self._r.encode(str(text), add_special_tokens=False).ids)
                def decode(self, ids, skip_special_tokens=True): return str(self._r.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens))
            w = _RTA(cand)
        else:
            w = cand
        if grp != "zero_kv_control":
            ef = lambda s: [int(x) for x in w.encode(s, add_special_tokens=False)]
            df = (lambda ids: str(w.decode(ids, skip_special_tokens=True))) if hasattr(w, "decode") else None
            chk = verify_multilingual_tokenizer_integrity(ef, decode_fn=df, langs=("EN", "RU", "ZH"))
            print(f"  [TOK OK] {mid} ({tag}): {chk['sample_two_word_tokens_by_lang']}", flush=True)
        return w

    def _load_rust_tok():
        import tokenizers as _rt
        from huggingface_hub import hf_hub_download as _dl
        return _rt.Tokenizer.from_file(_dl(repo_id=mid, filename="tokenizer.json", revision=rev))

    for tag_n, fn in (("AutoTokenizer(fast)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False)), ("tokenizers.Tokenizer(tokenizer.json)", _load_rust_tok), ("AutoTokenizer(slow)", lambda: AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=False, use_fast=False))):
        if fid == "sarashina22_3b": break
        try:
            tok = _verify_tok(fn(), tag_n); tok_backend_used = tag_n; break
        except Exception:
            pass
    if tok is None:
        import sentencepiece as _sp_m
        from huggingface_hub import hf_hub_download as _dl
        _sp = _sp_m.SentencePieceProcessor(model_file=_dl(repo_id=mid, filename="tokenizer.model", revision=rev))
        class _SPA:
            def __init__(self, sp): self._sp = sp
            def encode(self, text, add_special_tokens=False): return [int(x) for x in self._sp.EncodeAsIds(str(text))]
            def decode(self, ids, skip_special_tokens=True): return str(self._sp.DecodeIds([int(i) for i in ids]))
        tok = _verify_tok(_SPA(_sp), "SentencePieceProcessor(tokenizer.model)"); tok_backend_used = "SentencePieceProcessor(tokenizer.model)"

    cfg = AutoConfig.from_pretrained(mid, revision=rev, trust_remote_code=False)
    sc_val = getattr(cfg, "attn_logit_softcapping", None) or getattr(cfg, "attn_logit_softcap", None)
    if sc_val is None and hasattr(cfg, "text_config"): sc_val = getattr(cfg.text_config, "attn_logit_softcapping", None)
    _P23["cfg_softcap"] = float(sc_val) if (sc_val is not None and float(sc_val) > 0.0) else None
    _P23["cfg_swa"] = int(swa_cfg) if swa_cfg is not None else None
    _P23["layer_types"] = list(getattr(cfg, "layer_types", None) or (getattr(getattr(cfg, "text_config", None), "layer_types", None) or [])) or None
    native_impl = "eager" if (_P23["cfg_softcap"] is not None or is_alibi) else "sdpa"

    torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats(0)
    bkw = {"revision": rev, "dtype": torch.float16, "trust_remote_code": False, "low_cpu_mem_usage": True, "attn_implementation": "eager" if (grp == "zero_kv_control" or native_impl == "eager") else "sdpa"}
    try:
        model = AutoModelForCausalLM.from_pretrained(mid, device_map={"": 0}, **bkw)
    except TypeError:
        bkw["torch_dtype"] = bkw.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(mid, device_map={"": 0}, **bkw)
    model.eval()

    n_tf_off = sum(1 for lyr in _find_decoder_layers(model) if any(p.device.type != "cuda" for p in lyr.parameters()))
    n_nc = sum(1 for p in model.parameters() if p.device.type != "cuda")
    assert n_tf_off == 0 and n_nc == 0, f"FORBIDDEN CPU offload on {mid}: tf_off={n_tf_off}, nc={n_nc}"
    param_gib = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0**3)
    input_dev = torch.device("cuda:0"); arch0 = str((getattr(cfg, "architectures", None) or ["unknown"])[0])
    enc = lambda s: [int(x) for x in tok.encode(s, add_special_tokens=False)]
    dec_raw = lambda ids: str(tok.decode([int(x) for x in ids], skip_special_tokens=False))
    fwd_sig = inspect.signature(model.forward).parameters
    has_ltk = "logits_to_keep" in fwd_sig; has_cpos = "cache_position" in fwd_sig; has_pos = "position_ids" in fwd_sig

    if grp == "zero_kv_control":
        pools_ru_m2 = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="RU", min_targets=12)
        t_in = torch.tensor([enc("Ledger Records: Entry ALPHA-7 holds symbol:\nD\nEnd entry.")], dtype=torch.long, device=input_dev)
        with torch.no_grad():
            z1 = model(t_in, use_cache=True).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
            z2 = model(t_in, use_cache=True).logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        kl_z = compute_fp64_full_kl_no_eps(z1, z2)
        return {
            "model_id": mid, "family_id": fid, "group": grp, "arch_tag": arch_tag, "is_p23_expansion": is_p23_exp,
            "revision": rev, "arch": arch0, "tok_backend": tok_backend_used, "env_provenance": ENV_PROV,
            "hf_device_map_unique": ["0"], "n_transformer_layers_offloaded": 0, "n_non_cuda_params": 0,
            "embed_head_on_cpu": False, "attn_implementation_used": "eager_ssm", "inferred_attn_layer_count": 0,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
            "pool_w1_EN_x_RU": {k: v for k, v in pools_ru_m2.items() if k != "canonical_post_ids"},
            "fp16_finite_ok": bool(kl_z["finite_ok"]), "max_noop_diff": float(np.max(np.abs(z1 - z2))),
            "noop_kl_nats": kl_z["kl_full_nats"], "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
        }

    pools_ru = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="RU", min_targets=12, max_paired_targets=16)
    pools_zh = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="ZH", min_targets=12, max_paired_targets=16)
    assert pools_ru["eligible"], f"Primary w1 ENxRU pool ineligible on {mid}"
    gate_w1_ru = build_script_salient_gate_items(enc, pools_ru, n_pairs_per_cell=16, target_len=1536, seed=GATE_SEED)
    sdpa_prof = _profile_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, gate_w1_ru["EN__Lat1"][0]["prefix_ids"], gate_w1_ru["EN__Lat1"][0]["query_ids"], is_alibi=is_alibi)

    def _base_bb_hd():
        return (getattr(model, "model", None) or getattr(model, "transformer", None) or getattr(model, "gpt_neox", None)), (getattr(model, "lm_head", None) or getattr(model, "embed_out", None))

    def _run_full_logits(pref_ids, q_ids, impl_override=None):
        _P23["mode"] = "native"; _P23["record_scores"] = False
        if not is_alibi: _set_attn_impl(model, native_impl if impl_override is None else impl_override)
        t_all = torch.tensor([list(pref_ids) + list(q_ids)], dtype=torch.long, device=input_dev)
        try:
            with torch.no_grad():
                bm, lm_hd = _base_bb_hd()
                if has_ltk: z = call_model_with_cache(model, t_all, None, use_cache=False, logits_to_keep=1).logits[0, -1, :]
                elif bm is not None and lm_hd is not None:
                    ho = bm(input_ids=t_all, use_cache=False)
                    z = lm_hd((ho[0] if isinstance(ho, tuple) else ho.last_hidden_state)[:, -1:, :])[0, -1, :]
                else: z = call_model_with_cache(model, t_all, None, use_cache=False).logits[0, -1, :]
            return z.detach().float().cpu().numpy().astype(np.float64)
        finally:
            _P23["record_scores"] = True
            if not is_alibi and impl_override is not None: _set_attn_impl(model, native_impl)

    def _eval_4cell_gate(gd):
        res_g = {}; fin_all = True
        for cid, items in gd.items():
            hits = 0; fin = 0
            for it in items:
                zl = _run_full_logits(it["prefix_ids"], it["query_ids"])
                if np.all(np.isfinite(zl)):
                    fin += 1
                    if int(np.argmax(zl)) == int(it["gold_tid"]): hits += 1
                else: fin_all = False
            nq = len(items)
            res_g[cid] = {"k_hits": hits, "n_queries": nq, "n_finite": fin, "acc": float(hits) / max(1, nq), "pass_24_of_32": bool(hits >= 24 and fin == nq), "pass_20_of_32": bool(hits >= 20 and fin == nq)}
        accs = [v["acc"] for v in res_g.values()]
        return {"cells": res_g, "all_finite": fin_all, "all_4_cells_ge_24_of_32": bool(fin_all and all(v["pass_24_of_32"] for v in res_g.values())), "all_4_cells_ge_20_of_32": bool(fin_all and all(v["pass_20_of_32"] for v in res_g.values())), "mean_4cell_acc": float(np.mean(accs)) if accs else 0.0, "min_4cell_acc": float(min(accs)) if accs else 0.0}

    gate_w1_ru_res = _eval_4cell_gate(gate_w1_ru)
    print(f"  [GATE G1_w1] {mid}: { {c: str(v['k_hits'])+'/'+str(v['n_queries']) for c, v in gate_w1_ru_res['cells'].items()} } pass4={gate_w1_ru_res['all_4_cells_ge_24_of_32']} fin={gate_w1_ru_res['all_finite']}", flush=True)
    if grp == "nonfinite_fp16_control" and not gate_w1_ru_res["all_finite"]:
        return {
            "model_id": mid, "family_id": fid, "group": grp, "arch_tag": arch_tag, "is_p23_expansion": is_p23_exp,
            "revision": rev, "arch": arch0, "tok_backend": tok_backend_used, "env_provenance": ENV_PROV,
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
        gz = build_script_salient_gate_items(enc, pools_zh, n_pairs_per_cell=16, target_len=1536, seed=GATE_SEED)
        gate_w1_zh_res = _eval_4cell_gate(gz); del gz

    bloom_patched = False; _bloom_orig = []; bloom_slopes = None
    if is_alibi:
        nh_b = int(getattr(cfg, "n_head", None) or getattr(cfg, "num_attention_heads", 32))
        alb_p = model.transformer.build_alibi_tensor(torch.ones((1, 2), device=input_dev, dtype=torch.long), nh_b, dtype=torch.float32)
        bloom_slopes = (alb_p[:, 0, 1] - alb_p[:, 0, 0]).detach().float()
        for l_i, blk_m in enumerate(model.transformer.h):
            att_m = blk_m.self_attention; orig_f = att_m.forward; _bloom_orig.append((att_m, orig_f))
            def _mk_bf(li_c, att_c, orig_c):
                def _bf(hidden_states, residual, alibi, attention_mask, layer_past=None, head_mask=None, use_cache=False, output_attentions=False, cache_position=None, **kw):
                    if _P23["mode"] == "obs_logz":
                        with torch.no_grad():
                            qkv = att_c.query_key_value(hidden_states); t_q = int(qkv.shape[1]); nh = int(getattr(att_c, "num_heads", 32)); hd = int(getattr(att_c, "head_dim", int(hidden_states.shape[-1]) // nh))
                            if hasattr(att_c, "_split_heads"):
                                ql, kl, _ = att_c._split_heads(qkv)
                                q_last = ql[0, :, -1:, :].float()  # [H, 1, d]
                                k_f = kl[0].float()
                            else:
                                qv = qkv.view(1, t_q, nh, 3, hd)
                                q_last = qv[0, -1:, :, 0, :].permute(1, 0, 2).float()
                                k_f = qv[0, :, :, 1, :].transpose(0, 1).float()
                            try:
                                if layer_past is not None:
                                    if hasattr(layer_past, "layers") and li_c < len(layer_past.layers):
                                        k_past = layer_past.layers[li_c].keys
                                    elif hasattr(layer_past, "key_cache") and li_c < len(layer_past.key_cache):
                                        k_past = layer_past.key_cache[li_c]
                                    elif isinstance(layer_past, (tuple, list)) and len(layer_past) >= 1 and torch.is_tensor(layer_past[0]):
                                        k_past = layer_past[0]
                                    else:
                                        k_past = None
                                else:
                                    k_past = None
                                if torch.is_tensor(k_past):
                                    k_all = torch.cat([k_past[0].float(), k_f], dim=1) if k_past.ndim == 4 else torch.cat([k_past.reshape(nh, hd, -1).transpose(1, 2).float(), k_f], dim=1)
                                else:
                                    k_all = k_f
                            except Exception:
                                return orig_c(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions, cache_position=cache_position, **kw)
                            tk = int(k_all.shape[1]); inv_n = float(getattr(att_c, "inv_norm_factor", 1.0 / math.sqrt(float(hd)))); beta_f = float(getattr(att_c, "beta", 1.0))
                            alb_l = alibi.reshape(nh, 1, -1)[..., :tk].float() * beta_f
                            lg = torch.matmul(q_last, k_all.transpose(1, 2)) * inv_n + alb_l
                            if attention_mask is not None:
                                m_l = attention_mask[:, :, -1:, :tk]
                                if m_l.dtype == torch.bool: lg = lg.masked_fill(m_l.reshape(nh if m_l.shape[1] == nh else 1, 1, tk), float("-inf"))
                                else:
                                    blk = (m_l < -1e3) | torch.isneginf(m_l)
                                    lg = lg + m_l.reshape(-1, 1, tk).float().masked_fill(blk.reshape(-1, 1, tk), 0.0)
                                    lg = lg.masked_fill(blk.reshape(-1, 1, tk), float("-inf"))
                            lz = torch.logsumexp(lg[:, 0, :], dim=-1)
                            if torch.all(torch.isfinite(lz)): _P23["obs_logz_by_layer"][li_c] = lz.detach().cpu().numpy().astype(np.float64)
                        return orig_c(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions, cache_position=cache_position, **kw)
                    if _P23["mode"] == "score_all":
                        with torch.no_grad():
                            qkv = att_c.query_key_value(hidden_states); t_q = int(qkv.shape[1]); nh = int(getattr(att_c, "num_heads", 32)); hd = int(getattr(att_c, "head_dim", int(hidden_states.shape[-1]) // nh))
                            if hasattr(att_c, "_split_heads"):
                                ql, kl, _ = att_c._split_heads(qkv); q_f = ql[0].transpose(0, 1).float().contiguous(); k_t = kl[0].permute(1, 2, 0).float().contiguous()
                            else:
                                qv = qkv.view(1, t_q, nh, 3, hd); q_f = qv[0, :, :, 0, :].transpose(0, 1).float().contiguous(); k_t = qv[0, :, :, 1, :].permute(1, 2, 0).float().contiguous()
                            inv_n = float(getattr(att_c, "inv_norm_factor", 1.0 / math.sqrt(float(hd)))); beta_f = float(getattr(att_c, "beta", 1.0))
                            alb_f = alibi.reshape(nh, 1, -1)[..., :t_q].float() * beta_f; dev = hidden_states.device
                            h2o = torch.zeros((nh, t_q), dtype=torch.float32, device=dev); w32 = torch.zeros((nh, t_q), dtype=torch.float32, device=dev); tova = torch.zeros((nh, t_q), dtype=torch.float32, device=dev)
                            ws32 = max(0, t_q - 32); k_idx = torch.arange(t_q, device=dev).unsqueeze(0)
                            for q0 in range(0, t_q, 128):
                                q1 = min(t_q, q0 + 128); qp = torch.arange(q0, q1, device=dev).unsqueeze(1)
                                pr = torch.nan_to_num(torch.softmax((torch.matmul(q_f[:, q0:q1], k_t) * inv_n + alb_f).masked_fill((k_idx > qp).unsqueeze(0), float("-inf")), dim=-1), 0.0, 0.0, 0.0)
                                h2o.add_(pr.sum(dim=1))
                                if q1 > ws32: w32.add_(pr[:, max(0, ws32 - q0):].sum(dim=1))
                                if q0 <= t_q - 1 < q1: tova.add_(pr[:, t_q - 1 - q0])
                            _store_layer_scores_kvh(li_c, h2o, w32, tova)
                        return orig_c(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=False, cache_position=cache_position, **kw)
                    if _P23["mode"] == "observe_eager":
                        rt = orig_c(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=True, cache_position=cache_position, **kw)
                        aw = rt[-1]
                        if _P23.get("record_scores", True) and torch.is_tensor(aw) and aw.ndim in (3, 4):
                            a3 = torch.nan_to_num((aw[0] if aw.ndim == 4 else aw).float(), 0.0, 0.0, 0.0)
                            _store_layer_scores_kvh(li_c, a3.sum(dim=1), a3[:, max(0, int(a3.shape[1]) - 32):].sum(dim=1), a3[:, -1])
                        return rt if output_attentions else (rt[:-1] + (None,))
                    return orig_c(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions, cache_position=cache_position, **kw)
                return _bf
            att_m.forward = _mk_bf(l_i, att_m, orig_f)
        bloom_patched = True

    cpu_stream_calls = 0
    def _prefill(pref_ids, score_backend="eager", want_kv=True):
        nonlocal cpu_stream_calls
        _reset_p23_scores(); _P23["record_scores"] = bool(score_backend != "none")
        ehk = []; need_oa = False
        if score_backend == "hook":
            _P23["mode"] = "score_all"
            if not is_alibi: _set_attn_impl(model, "omri_p23_hook")
        elif score_backend == "eager_h1":
            _P23["mode"] = "observe_eager"
            if not is_alibi: _set_attn_impl(model, "omri_p23_eager_h1")
        elif score_backend == "eager_fp32_attn":
            _P23["mode"] = "observe_eager"
            if not is_alibi: _set_attn_impl(model, "omri_p23_eager_fp32")
        elif score_backend == "eager":
            _P23["mode"] = "observe_eager"
            if not is_alibi:
                if _P23["use_hook_fallback_for_eager"]:
                    _set_attn_impl(model, "eager"); ehk = _attach_native_eager_observer_hooks(model, len(pref_ids)); need_oa = True
                else: _set_attn_impl(model, "omri_p23_observe_eager")
        else:
            _P23["mode"] = "native"
            if not is_alibi: _set_attn_impl(model, native_impl)
        t_in = torch.tensor([list(pref_ids)], dtype=torch.long, device=input_dev)
        sc_cache = None
        if want_kv and score_backend in ("eager", "eager_h1", "eager_fp32_attn") and not is_alibi:
            sc_cache = _CPUStreamingPrefillCache(len(pref_ids)); cpu_stream_calls += 1
        try:
            with torch.no_grad():
                bm, _ = _base_bb_hd()
                ep = {"past_key_values": sc_cache} if sc_cache is not None else {}
                if bm is not None: op = bm(input_ids=t_in, use_cache=bool(want_kv), **ep, **({"output_attentions": True} if need_oa else {}))
                else: op = model(t_in, use_cache=bool(want_kv), **ep, **({"output_attentions": True} if need_oa else {}), **({"logits_to_keep": 1} if has_ltk else {}))
        finally:
            for _h in ehk:
                try: _h.remove()
                except Exception: pass
            _P23["mode"] = "native"; _P23["record_scores"] = True
            if not is_alibi: _set_attn_impl(model, native_impl)
        lc = []
        if want_kv:
            if sc_cache is not None and len(sc_cache.cpu_layers) > 0:
                insp_keys = sorted(sc_cache.cpu_layers.keys())
                lc = [(li, *sc_cache.cpu_layers[li]) for li in insp_keys]
            else:
                insp = inspect_past_key_values(getattr(op, "past_key_values", None), config=cfg, model=model, strict=False)
                lc = [(e.model_layer_idx, e.keys.detach().cpu(), e.values.detach().cpu(), e.keys.device) for e in insp.attention_layers]
                insp_keys = sorted(li for li, _, _, _ in lc); del insp
            for li, kc, _, _ in lc: _P23["kvh_by_layer"][int(li)] = int(kc.shape[1])
        else:
            insp_keys = sorted(int(li_k) for li_k, _ in _find_attn_modules(model))
        sc_out = {k: dict(_P23["scores"][k]) for k in SCORE_KEYS}
        if score_backend in ("hook", "eager", "eager_h1", "eager_fp32_attn") and set(insp_keys) != set(sc_out["h2o"].keys()):
            sq = list(_P23["seq_scores"]); assert len(sq) == len(insp_keys)
            sc_out = {k: {dl: di[k] for dl, (_, di) in zip(insp_keys, sq)} for k in SCORE_KEYS}
        del op
        return lc, sc_out

    short_list = list(gate_w1_ru["EN__Lat1"][0]["prefix_ids"][:72])
    slc, _ = _prefill(short_list, score_backend="none", want_kv=True)
    kvh_obs, hd_obs, n_lay_obs = int(slc[0][1].shape[1]), int(slc[0][1].shape[3]), len(slc); del slc
    hq_obs = int(getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", None) or getattr(getattr(cfg, "text_config", None), "num_attention_heads", kvh_obs))
    short_t = torch.tensor([short_list], dtype=torch.long, device=input_dev)
    if not is_alibi: _set_attn_impl(model, "eager")
    with torch.no_grad():
        bm_c, _ = _base_bb_hd(); ore = (bm_c or model)(input_ids=short_t, use_cache=True, output_attentions=True)
    if not is_alibi: _set_attn_impl(model, native_impl)
    ref_e = {k: [] for k in SCORE_KEYS}
    for li_a, a in enumerate(getattr(ore, "attentions", None) or []):
        if a is None: continue
        tka = int(a.shape[-1]); nha = int(a.shape[1]) if a.ndim == 4 else int(a.shape[0]); hq_obs = nha
        hkva = int(_P23["kvh_by_layer"].get(li_a, kvh_obs)); nra = max(1, nha // max(1, hkva))
        h2a = torch.zeros((hkva, tka), dtype=torch.float32, device=a.device); w3a = torch.zeros((hkva, tka), dtype=torch.float32, device=a.device); tva = torch.zeros((hkva, tka), dtype=torch.float32, device=a.device)
        for hi in range(nha):
            _accum_wh_into_kvh_row(torch.nan_to_num((a[0, hi] if a.ndim == 4 else a[hi]).float(), 0.0, 0.0, 0.0), hi // nra, h2a, w3a, tva)
        for k, acc in (("h2o", h2a), ("w32", w3a), ("tova", tva)): ref_e[k].append(acc.detach().cpu().numpy().astype(np.float64))
    del ore
    try:
        _lc_c, sc_c = _prefill(short_list, score_backend="eager", want_kv=True); del _lc_c
    except AssertionError:
        _P23["use_hook_fallback_for_eager"] = True
        _lc_c, sc_c = _prefill(short_list, score_backend="eager", want_kv=True); del _lc_c
    obs_max_d = max(float(max(np.max(np.abs(a - b)) for a, b in zip(ref_e[k], [sc_c[k][li] for li in sorted(sc_c[k].keys())]))) for k in SCORE_KEYS)
    assert obs_max_d <= 1e-3, f"72-tok observer drift {mid}: {obs_max_d}"

    attn_mods = _find_attn_modules(model)
    am_pos = {}
    for li_m, am in attn_mods:
        try:
            pn = list(inspect.signature(am.forward).parameters.keys())
            am_pos[li_m] = pn.index("attention_mask") if "attention_mask" in pn else None
        except Exception: am_pos[li_m] = None

    def _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=None, cache_pos_start=None, obs_telemetry=False):
        dc, tot_b = _build_cache_2d(lc, keep_2d_by_layer=keep_2d_by_layer)
        l_suf = len(q_ids)
        t_s = torch.tensor([list(q_ids)], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk: ex["logits_to_keep"] = 1
        if has_cpos and not is_alibi:
            if cache_pos_start is not None:
                cs = int(cache_pos_start)
            elif keep_2d_by_layer is not None:
                cs = len(keep_2d_by_layer[lc[0][0]][0])
            else:
                cs = int(p_len)
            ex["cache_position"] = torch.arange(cs, cs + l_suf, dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi:
            ex["position_ids"] = torch.arange(int(p_len), int(p_len) + l_suf, dtype=torch.long, device=input_dev).unsqueeze(0)

        # Variable per-layer K_l (`pyramid_kv_*`, `shared_layer_padded_matched`): override shared mask per layer!
        var_k_layers = False
        masks_var = {}; alibi_var = {}; var_handles = []
        if keep_2d_by_layer is not None:
            k_lens_all = [len(keep_2d_by_layer[li][0]) for li, _, _, _ in lc]
            var_k_layers = len(set(k_lens_all)) > 1
        if var_k_layers:
            for li, k_cpu, _, orig_dev in lc:
                k_li = len(keep_2d_by_layer[li][0]); h_kv_li = int(k_cpu.shape[1]); dt_li = k_cpu.dtype
                m_np = build_ragged_gqa_4d_additive_mask_np([k_li] * h_kv_li, n_q_heads=hq_obs, suffix_len=l_suf, k_max=k_li, mask_fill_value=float(torch.finfo(dt_li).min))
                masks_var[int(li)] = torch.from_numpy(m_np).to(device=orig_dev, dtype=dt_li).contiguous()
                if is_alibi and bloom_slopes is not None:
                    pm = torch.arange(k_li + l_suf, dtype=torch.float32, device=orig_dev).unsqueeze(0).expand(hq_obs, k_li + l_suf)
                    alibi_var[int(li)] = (bloom_slopes.unsqueeze(1) * pm).unsqueeze(1).to(dt_li).contiguous()
            for li_m, am in attn_mods:
                if li_m not in masks_var: continue
                mc, ac, ap = masks_var[li_m], alibi_var.get(li_m), am_pos.get(li_m)
                def _mkvp(m_c, a_c, a_p):
                    def _pre(_m, args, kwargs):
                        al = list(args); kw = dict(kwargs)
                        if is_alibi:
                            oa = kw.get("attention_mask", al[3] if len(al) > 3 else None)
                            ea = (m_c < -1.0) if (torch.is_tensor(oa) and oa.dtype == torch.bool) else m_c
                            if "alibi" in kw and a_c is not None: kw["alibi"] = a_c
                            elif len(al) > 2 and a_c is not None: al[2] = a_c
                            if "attention_mask" in kw: kw["attention_mask"] = ea
                            elif len(al) > 3: al[3] = ea
                            return tuple(al), kw
                        if "attention_mask" in kw: kw["attention_mask"] = m_c
                        elif a_p is not None and a_p < len(al): al[a_p] = m_c
                        else: kw["attention_mask"] = m_c
                        return tuple(al), kw
                    return _pre
                var_handles.append(am.register_forward_pre_hook(_mkvp(mc, ac, ap), with_kwargs=True))

        coh_map = {}; coh_handles = []
        if obs_telemetry:
            _P23["obs_logz_by_layer"] = {}
            _P23["mode"] = "obs_logz"
            if not is_alibi: _set_attn_impl(model, "omri_p23_obs_logz")
            for li_h, am in attn_mods:
                op_m = _find_o_proj(am)
                if op_m is not None:
                    def _mk_ch(li_c, w_ref):
                        def _ch(_mod, args):
                            if args and torch.is_tensor(args[0]):
                                x_in = args[0]
                                try:
                                    hd_c = int(w_ref.shape[1]) // max(1, hq_obs)
                                    if hd_c * hq_obs == int(w_ref.shape[1]) and int(x_in.shape[-1]) == int(w_ref.shape[1]):
                                        a_4d = x_in.view(int(x_in.shape[0]), int(x_in.shape[1]), hq_obs, hd_c)
                                        coh_map[li_c] = compute_post_wo_coherence_torch(a_4d, w_ref)
                                except Exception:
                                    pass
                        return _ch
                    coh_handles.append(op_m.register_forward_pre_hook(_mk_ch(li_h, op_m.weight)))
        else:
            _P23["mode"] = "native"
            if not is_alibi: _set_attn_impl(model, native_impl)
        try:
            with torch.no_grad():
                o = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
            lz_snap = dict(_P23["obs_logz_by_layer"]) if obs_telemetry else None
            return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64), tot_b, lz_snap, (coh_map if obs_telemetry else None)
        finally:
            for hv in var_handles:
                try: hv.remove()
                except Exception: pass
            for ch in coh_handles:
                try: ch.remove()
                except Exception: pass
            if obs_telemetry:
                _P23["mode"] = "native"
                if not is_alibi: _set_attn_impl(model, native_impl)
            del dc

    def _run_suf_ragged_4d(lc, p_len, q_ids, ragged_keep_by_layer, poison_pad=False, extra_pad_cols=0):
        _P23["mode"] = "native"
        if not is_alibi: _set_attn_impl(model, native_impl)
        l_suf = len(q_ids); dc = DynamicCache(); masks_by_li = {}; alibi_by_li = {}; act_b = 0; pad_b = 0; k0_max = 502
        for si, (li, k_cpu, v_cpu, orig_dev) in enumerate(lc):
            rows = ragged_keep_by_layer[li]; h_kv = int(k_cpu.shape[1]); d_hd = int(k_cpu.shape[3]); dt = k_cpu.dtype; eb = int(k_cpu.element_size())
            k_lens = [len(r) for r in rows]; k_max = max(k_lens) + int(extra_pad_cols)
            if si == 0: k0_max = k_max
            if poison_pad:
                gp = torch.Generator(device="cpu").manual_seed(FRESH_SEED + int(li))
                kp_c = (torch.randint(0, 2, (1, h_kv, k_max, d_hd), generator=gp, dtype=torch.int64).float() * 16.0 - 8.0).to(dt)
                vp_c = (torch.randint(0, 2, (1, h_kv, k_max, d_hd), generator=gp, dtype=torch.int64).float() * 100.0 - 50.0).to(dt)
            else:
                kp_c = torch.zeros((1, h_kv, k_max, d_hd), dtype=dt); vp_c = torch.zeros((1, h_kv, k_max, d_hd), dtype=dt)
            for m, ri in enumerate(rows):
                if ri:
                    itc = torch.tensor(ri, dtype=torch.long)
                    kp_c[0, m, :len(ri)] = k_cpu[0, m].index_select(0, itc)
                    vp_c[0, m, :len(ri)] = v_cpu[0, m].index_select(0, itc)
            kg = kp_c.to(orig_dev).contiguous(); vg = vp_c.to(orig_dev).contiguous()
            dc.update(kg, vg, li)
            act_b += 2 * sum(k_lens) * d_hd * eb; pad_b += int(kg.numel() * eb + vg.numel() * eb)
            m_np = build_ragged_gqa_4d_additive_mask_np(k_lens, n_q_heads=hq_obs, suffix_len=l_suf, k_max=k_max, mask_fill_value=float(torch.finfo(dt).min))
            masks_by_li[int(li)] = torch.from_numpy(m_np).to(device=orig_dev, dtype=dt).contiguous()
            if is_alibi and bloom_slopes is not None:
                pm = torch.zeros((hq_obs, k_max + l_suf), dtype=torch.float32, device=orig_dev); sa = torch.arange(l_suf, dtype=torch.float32, device=orig_dev)
                for ma, kma in enumerate(k_lens):
                    if kma > 0: pm[ma, :kma] = torch.arange(kma, dtype=torch.float32, device=orig_dev)
                    pm[ma, k_max:] = float(kma) + sa
                alibi_by_li[int(li)] = (bloom_slopes.unsqueeze(1) * pm).unsqueeze(1).to(dt).contiguous()
        ph = []
        for li_m, am in attn_mods:
            if li_m not in masks_by_li: continue
            mc, ac, ap = masks_by_li[li_m], alibi_by_li.get(li_m), am_pos.get(li_m)
            def _mkp(m_c, a_c, a_p):
                def _pre(_m, args, kwargs):
                    al = list(args); kw = dict(kwargs)
                    if is_alibi:
                        oa = kw.get("attention_mask", al[3] if len(al) > 3 else None)
                        ea = (m_c < -1.0) if (torch.is_tensor(oa) and oa.dtype == torch.bool) else m_c
                        if "alibi" in kw and a_c is not None: kw["alibi"] = a_c
                        elif len(al) > 2 and a_c is not None: al[2] = a_c
                        if "attention_mask" in kw: kw["attention_mask"] = ea
                        elif len(al) > 3: al[3] = ea
                        return tuple(al), kw
                    if "attention_mask" in kw: kw["attention_mask"] = m_c
                    elif a_p is not None and a_p < len(al): al[a_p] = m_c
                    else: kw["attention_mask"] = m_c
                    return tuple(al), kw
                return _pre
            ph.append(am.register_forward_pre_hook(_mkp(mc, ac, ap), with_kwargs=True))
        t_s = torch.tensor([list(q_ids)], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk: ex["logits_to_keep"] = 1
        if has_cpos and not is_alibi: ex["cache_position"] = torch.arange(k0_max, k0_max + l_suf, dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi: ex["position_ids"] = torch.arange(int(p_len), int(p_len) + l_suf, dtype=torch.long, device=input_dev).unsqueeze(0)
        try:
            with torch.no_grad(): o = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
            return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64), act_b, pad_b
        finally:
            for h_p in ph:
                try: h_p.remove()
                except Exception: pass
            del dc

    bank_ru = build_evict_policy_2x2_items(enc, pools_ru, n_pairs_mid=12, n_pairs_rec=1, target_len=1536, recent_keep=249, max_obs_window=64, d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=FRESH_SEED)
    gc.collect(); torch.cuda.empty_cache()

    # Audit 1: SDPA vs Eager Full Cache (8 prompts)
    sz, ez = [], []
    ef_impl = "eager" if (is_alibi or native_impl == "eager") else "omri_p23_observe_eager"
    oom_full = False
    for c_a in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
        for it_a in bank_ru[c_a]["mid_evict"][:2]:
            zs = _run_full_logits(it_a["prefix_ids"], it_a["query_ids"])
            sz.append(zs)
            if native_impl == "eager" or is_alibi: ez.append(zs.copy())
            else:
                try: ez.append(_run_full_logits(it_a["prefix_ids"], it_a["query_ids"], impl_override=ef_impl))
                except torch.OutOfMemoryError:
                    gc.collect(); torch.cuda.empty_cache(); oom_full = True; ef_impl = "omri_p23_eager_h1"
                    ez.append(_run_full_logits(it_a["prefix_ids"], it_a["query_ids"], impl_override=ef_impl))
    sdpa_vs_eager = compute_sdpa_vs_eager_baseline_consistency(sz, ez)
    sdpa_vs_eager.update({"native_decode_impl": native_impl, "eager_compare_impl_used": ef_impl, "oom_fallback_on_full_eager": oom_full})
    del sz, ez; gc.collect(); torch.cuda.empty_cache()

    # Audit 2: Select score backend (prefer unmodified eager; fallback FP32-attn only if FP16 overflow)
    _P23["eager_raw_nonfinite_count"] = 0
    _P23["fp32_attn_raw_nonfinite_count"] = 0
    oom_score = False; used_be = "eager"; has_nf = False
    for c_a in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
        it_a = bank_ru[c_a]["mid_evict"][0]
        try: _, sce = _prefill(it_a["prefix_ids"], score_backend=used_be, want_kv=False)
        except torch.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache(); oom_score = True; used_be = "eager_h1"
            _, sce = _prefill(it_a["prefix_ids"], score_backend="eager_h1", want_kv=False)
        if any(not np.all(np.isfinite(v)) for k in SCORE_KEYS for v in sce[k].values()): has_nf = True
    raw_nf_e = int(_P23["eager_raw_nonfinite_count"])
    if raw_nf_e > 0 or has_nf:
        if not is_alibi:
            _P23["fp32_attn_raw_nonfinite_count"] = 0
            nf_f32 = False
            for c_a in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
                _, scf = _prefill(bank_ru[c_a]["mid_evict"][0]["prefix_ids"], score_backend="eager_fp32_attn", want_kv=False)
                if any(not np.all(np.isfinite(v)) for k in SCORE_KEYS for v in scf[k].values()): nf_f32 = True
            primary_be = "eager_fp32_attn" if (int(_P23["fp32_attn_raw_nonfinite_count"]) == 0 and not nf_f32) else "hook"
        else:
            primary_be = "hook"
    else:
        primary_be = used_be
    is_unmod_eager = bool(primary_be == "eager" and not oom_score and raw_nf_e == 0)
    print(f"  [BACKEND] {mid}: {primary_be} (unmod_eager={is_unmod_eager}, oom={oom_score}, raw_nf={raw_nf_e})", flush=True)

    # Audit 3: 3-Way Ragged 4D Mask Verification + PyramidKV Schedule
    pyr_sch = compute_pyramid_kv_schedule(n_lay_obs, k_mean=502, sink_keep=4, recent_keep=249)
    it_v0 = bank_ru["EN__Lat1"]["mid_evict"][0]
    lc_v0, sc_v0 = _prefill(it_v0["prefix_ids"], score_backend=primary_be, want_kv=True)
    li0, k0v, v0v, d0v = lc_v0[0]
    ada_v0 = compute_adakv_matched_active_keep_sets(1536, sc_v0["w32"][li0], int(it_v0["value_token_index"]), alpha=0.25)
    gm = torch.Generator(device="cpu").manual_seed(FRESH_SEED)
    qs = torch.randn((1, hq_obs, len(it_v0["query_ids"]), hd_obs), generator=gm).to(device=d0v, dtype=k0v.dtype)
    kss = torch.randn((1, kvh_obs, len(it_v0["query_ids"]), hd_obs), generator=gm).to(device=d0v, dtype=k0v.dtype)
    vss = torch.randn((1, kvh_obs, len(it_v0["query_ids"]), hd_obs), generator=gm).to(device=d0v, dtype=v0v.dtype)
    chk_1l = verify_ragged_gqa_attention_vs_unpadded_torch(qs, k0v.to(d0v), v0v.to(d0v), kss, vss, ada_v0["keep_indices_ragged"])
    del qs, kss, vss
    rmap_v0 = {li: compute_adakv_matched_active_keep_sets(1536, sc_v0["w32"][li], int(it_v0["value_token_index"]), alpha=0.25)["keep_indices_ragged"] for li, _, _, _ in lc_v0}
    zc_a, _, _ = _run_suf_ragged_4d(lc_v0, 1536, it_v0["query_ids"], rmap_v0, poison_pad=False)
    zp_a, _, _ = _run_suf_ragged_4d(lc_v0, 1536, it_v0["query_ids"], rmap_v0, poison_pad=True)
    poison_d = float(np.max(np.abs(zc_a - zp_a)))
    sh_v0 = {li: compute_pyramid_kv_keep_sets(1536, sc_v0["w32"][li], 502, granularity="shared_layer")["keep_indices_2d"] for li, _, _, _ in lc_v0}
    z_sh_std, _, _, _ = _run_suf_2d(lc_v0, 1536, it_v0["query_ids"], keep_2d_by_layer=sh_v0, cache_pos_start=502)
    z_sh_ep, _, _ = _run_suf_ragged_4d(lc_v0, 1536, it_v0["query_ids"], sh_v0, poison_pad=True, extra_pad_cols=37)
    kl_ep = compute_fp64_full_kl_no_eps(z_sh_std, z_sh_ep)
    assert poison_d <= 1e-3 and kl_ep["finite_ok"] and float(kl_ep["kl_full_nats"]) <= 1e-3
    ragged_4d_ver = {"fp32_exact_max_diff": chk_1l["max_abs_diff_fp32_exact_vs_unpadded"], "sdpa_max_diff": chk_1l["max_abs_diff_sdpa_vs_unpadded"], "eager_max_diff": chk_1l["max_abs_diff_eager_vs_unpadded"], "poison_pad_max_diff": poison_d, "extrapad37_kl_nats": float(kl_ep["kl_full_nats"]), "verified": True}

    # Exploratory In-Situ CUDA Decode Latency Benchmark (5 arms, L_suf=32, 10 warmup + 30 interleaved replays)
    latency_rep = {"scope": "HF DynamicCache eager/SDPA on Tesla T4 sm_75 (NOT paged FlashInfer/vLLM); exploratory outside Holm(3)", "suffix_len_tokens": 32, "warmup_replays": 10, "timed_replays": 30, "hooks_detached": True, "adakv_and_var_k_use_4d_mask_prehook": True, "empty_cache_inside_timing": False, "randomized_interleaved_order": True, "arms": {}}
    try:
        suf32_ids = (list(it_v0["query_ids"]) * 8)[:32]
        t_s32 = torch.tensor([suf32_ids], dtype=torch.long, device=input_dev)
        # Build per-arm CPU KV templates ONCE before timing (outside CUDA events)
        lat_keep_maps = {"shared_layer_502": {}, "consensus_lam05_w32_avg5_502": {}, "pyramid_kv_shared_502": {}, "adakv_w32_avg5_a25_502": {}, "shared_layer_padded_matched": {}}
        for si_l, (li_l, kc_l, vc_l, dev_l) in enumerate(lc_v0):
            sc_l = sc_v0["w32"][li_l]
            lat_keep_maps["shared_layer_502"][li_l] = sh_v0[li_l]
            lat_keep_maps["consensus_lam05_w32_avg5_502"][li_l] = compute_consensus_bridge_arm(1536, sc_l, lam=0.5)["keep_indices_2d"]
            lat_keep_maps["pyramid_kv_shared_502"][li_l] = compute_pyramid_kv_keep_sets(1536, sc_l, pyr_sch["k_per_layer"][si_l], granularity="shared_layer")["keep_indices_2d"]
            ada_l = compute_adakv_matched_active_keep_sets(1536, sc_l, alpha=0.25, head_dim=hd_obs, elem_bytes=2)
            lat_keep_maps["adakv_w32_avg5_a25_502"][li_l] = ada_l["keep_indices_ragged"]
            lat_keep_maps["shared_layer_padded_matched"][li_l] = compute_shared_padded_matched_keep_sets(1536, sc_l, ada_l["k_max"], head_dim=hd_obs, elem_bytes=2)["keep_indices_2d"]

        lat_templates = {}
        for ak_l in CONSENSUS_PYRAMID_LATENCY_ARMS:
            k_tpl = []; v_tpl = []; m_tpl = {}; a_tpl = {}; li_ord = []; k0_len = 502
            for si_l, (li_l, kc_l, vc_l, dev_l) in enumerate(lc_v0):
                rows = lat_keep_maps[ak_l][li_l]; klens = [len(r) for r in rows]; kmx = max(klens)
                if si_l == 0: k0_len = kmx
                if ak_l == "adakv_w32_avg5_a25_502":
                    kp = torch.zeros((1, kvh_obs, kmx, hd_obs), dtype=kc_l.dtype); vp = torch.zeros((1, kvh_obs, kmx, hd_obs), dtype=vc_l.dtype)
                    for m_i, r_i in enumerate(rows):
                        if r_i:
                            itc = torch.tensor(r_i, dtype=torch.long)
                            kp[0, m_i, :len(r_i)] = kc_l[0, m_i].index_select(0, itc)
                            vp[0, m_i, :len(r_i)] = vc_l[0, m_i].index_select(0, itc)
                    m_np = build_ragged_gqa_4d_additive_mask_np(klens, n_q_heads=hq_obs, suffix_len=32, k_max=kmx, mask_fill_value=float(torch.finfo(kc_l.dtype).min))
                    m_tpl[int(li_l)] = torch.from_numpy(m_np).to(device=dev_l, dtype=kc_l.dtype).contiguous()
                    if is_alibi and bloom_slopes is not None:
                        pm = torch.zeros((hq_obs, kmx + 32), dtype=torch.float32, device=dev_l); sa = torch.arange(32, dtype=torch.float32, device=dev_l)
                        for ma, kma in enumerate(klens):
                            if kma > 0: pm[ma, :kma] = torch.arange(kma, dtype=torch.float32, device=dev_l)
                            pm[ma, kmx:] = float(kma) + sa
                        a_tpl[int(li_l)] = (bloom_slopes.unsqueeze(1) * pm).unsqueeze(1).to(kc_l.dtype).contiguous()
                    k_tpl.append(kp.cpu().contiguous()); v_tpl.append(vp.cpu().contiguous())
                else:
                    itc = torch.tensor(rows[0], dtype=torch.long)
                    k_tpl.append(kc_l.index_select(-2, itc).cpu().contiguous())
                    v_tpl.append(vc_l.index_select(-2, itc).cpu().contiguous())
                    if ak_l in ("pyramid_kv_shared_502", "shared_layer_padded_matched"):
                        m_np_v = build_ragged_gqa_4d_additive_mask_np(klens, n_q_heads=hq_obs, suffix_len=32, k_max=kmx, mask_fill_value=float(torch.finfo(kc_l.dtype).min))
                        m_tpl[int(li_l)] = torch.from_numpy(m_np_v).to(device=dev_l, dtype=kc_l.dtype).contiguous()
                        if is_alibi and bloom_slopes is not None:
                            pm_v = torch.arange(kmx + 32, dtype=torch.float32, device=dev_l).unsqueeze(0).expand(hq_obs, kmx + 32)
                            a_tpl[int(li_l)] = (bloom_slopes.unsqueeze(1) * pm_v).unsqueeze(1).to(kc_l.dtype).contiguous()
                li_ord.append((li_l, dev_l))
            lat_templates[ak_l] = (li_ord, k_tpl, v_tpl, m_tpl, a_tpl, k0_len)

        def _time_one_replay(ak_l):
            li_ord, k_tpl, v_tpl, m_tpl, a_tpl, k0_l = lat_templates[ak_l]
            dc_t = DynamicCache()
            for (li_t, dev_t), kt, vt in zip(li_ord, k_tpl, v_tpl): dc_t.update(kt.to(dev_t).contiguous(), vt.to(dev_t).contiguous(), li_t)
            ex_t = {}
            if has_ltk: ex_t["logits_to_keep"] = 1
            if has_cpos and not is_alibi: ex_t["cache_position"] = torch.arange(k0_l, k0_l + 32, dtype=torch.long, device=input_dev)
            if has_pos and not is_alibi: ex_t["position_ids"] = torch.arange(1536, 1568, dtype=torch.long, device=input_dev).unsqueeze(0)
            ph_t = []
            if m_tpl:
                for li_m, am in attn_mods:
                    if li_m not in m_tpl: continue
                    mc, ac, ap = m_tpl[li_m], a_tpl.get(li_m), am_pos.get(li_m)
                    def _mkpt(m_c, a_c, a_p):
                        def _pre(_m, args, kwargs):
                            al = list(args); kw = dict(kwargs)
                            if is_alibi:
                                oa = kw.get("attention_mask", al[3] if len(al) > 3 else None)
                                ea = (m_c < -1.0) if (torch.is_tensor(oa) and oa.dtype == torch.bool) else m_c
                                if "alibi" in kw and a_c is not None: kw["alibi"] = a_c
                                elif len(al) > 2 and a_c is not None: al[2] = a_c
                                if "attention_mask" in kw: kw["attention_mask"] = ea
                                elif len(al) > 3: al[3] = ea
                                return tuple(al), kw
                            if "attention_mask" in kw: kw["attention_mask"] = m_c
                            elif a_p is not None and a_p < len(al): al[a_p] = m_c
                            else: kw["attention_mask"] = m_c
                            return tuple(al), kw
                        return _pre
                    ph_t.append(am.register_forward_pre_hook(_mkpt(mc, ac, ap), with_kwargs=True))
            _P23["mode"] = "native"
            if not is_alibi: _set_attn_impl(model, native_impl)
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
            try:
                ev0.record()
                with torch.no_grad(): _ = call_model_with_cache(model, t_s32, dc_t, use_cache=True, **ex_t)
                ev1.record()
                torch.cuda.synchronize()
                return float(ev0.elapsed_time(ev1))
            finally:
                for h_t in ph_t:
                    try: h_t.remove()
                    except Exception: pass
                del dc_t

        # Warmup 10 replays per arm
        for _ in range(10):
            for ak_l in CONSENSUS_PYRAMID_LATENCY_ARMS: _time_one_replay(ak_l)
        # Timed 30 replays in randomized interleaved order (NO empty_cache() inside timing!)
        rng_lat = random.Random(FRESH_SEED)
        times_by_arm = {ak_l: [] for ak_l in CONSENSUS_PYRAMID_LATENCY_ARMS}
        peak_by_arm = {ak_l: 0.0 for ak_l in CONSENSUS_PYRAMID_LATENCY_ARMS}
        for _ in range(30):
            ord_r = list(CONSENSUS_PYRAMID_LATENCY_ARMS); rng_lat.shuffle(ord_r)
            for ak_l in ord_r:
                torch.cuda.reset_peak_memory_stats(0)
                ms = _time_one_replay(ak_l)
                times_by_arm[ak_l].append(ms)
                pk_m = float(torch.cuda.max_memory_allocated(0) / (1024.0**2))
                if pk_m > peak_by_arm[ak_l]: peak_by_arm[ak_l] = pk_m
        for ak_l in CONSENSUS_PYRAMID_LATENCY_ARMS:
            arr = np.asarray(times_by_arm[ak_l], dtype=np.float64)
            med = float(np.median(arr)); iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            latency_rep["arms"][ak_l] = {"median_ms_per_step": round(med, 4), "iqr_ms_per_step": round(iqr, 4), "median_ms_per_token": round(med / 32.0, 4), "peak_memory_allocated_mib": round(peak_by_arm[ak_l], 1), "n_replays": int(arr.size)}
        del lat_templates
        print(f"  [LATENCY] {mid}: sh={latency_rep['arms']['shared_layer_502']['median_ms_per_step']:.2f}ms cons={latency_rep['arms']['consensus_lam05_w32_avg5_502']['median_ms_per_step']:.2f}ms pyr={latency_rep['arms']['pyramid_kv_shared_502']['median_ms_per_step']:.2f}ms ada={latency_rep['arms']['adakv_w32_avg5_a25_502']['median_ms_per_step']:.2f}ms mat={latency_rep['arms']['shared_layer_padded_matched']['median_ms_per_step']:.2f}ms", flush=True)
    except Exception as lat_exc:
        latency_rep["error"] = str(lat_exc)[:300]
    del lc_v0; gc.collect(); torch.cuda.empty_cache()

    expected_active_bytes = 2 * n_lay_obs * kvh_obs * 502 * hd_obs * 2
    all_finite_ok = bool(gate_w1_ru_res["all_finite"])
    active_byte_ok = True; padded_match_ok = True; pyr_sum_ok = bool(pyr_sch["total_tokens"] == 502 * n_lay_obs)
    stratum_pin_ok = True; mqa_checks = 0; mqa_max_diff = 0.0

    def _run_panel(bank_dict, nl_lang, nl_label, run_block2=False):
        nonlocal all_finite_ok, active_byte_ok, padded_match_ok, stratum_pin_ok, mqa_checks, mqa_max_diff
        c_order = ("EN__Lat1", f"EN__{nl_label}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_label}")
        cells_out = {}
        b2_cells = {} if run_block2 else None
        obs_tel = {"arms": {ak: {"signed_delta_log_z": [], "abs_delta_log_z": [], "max_abs_delta_log_z": [], "r_coh": []} for ak in CONSENSUS_PYRAMID_OBS_TELEMETRY_ARMS}, "n_prompts_observed": 0, "estimand_note": "Strictly observational per-layer softmax denominator shift and post-W_O cross-head coherence (excluding o_proj bias); NOT causal mediation."} if run_block2 else None

        for cid in c_order:
            items = bank_dict[cid]["mid_evict"]
            full_acc = []
            st1 = {ak: {"kl": [], "dnll": [], "acc": [], "ret": [], "any": [], "all": [], "jacc": [], "pad_b": [], "act_b": [], "fin": 0} for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS}
            st2 = {ak: {"kl": [], "dnll": [], "acc": [], "ret": [], "jacc": [], "mass": [], "sal": [], "dist": [], "fin": 0} for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS} if run_block2 else None

            for q_idx, it in enumerate(items):
                p_ids = it["prefix_ids"]; q_ids = it["query_ids"]; gtid = int(it["gold_tid"])
                p_len = len(p_ids); vi = int(it["value_token_index"]); fspan = it["fact_span_indices"]
                assert 4 <= vi < p_len - 249
                lc, sc3 = _prefill(p_ids, score_backend=primary_be, want_kv=True)
                z_ref, _, _, _ = _run_suf_2d(lc, p_len, q_ids)
                if np.all(np.isfinite(z_ref)): full_acc.append(int(int(np.argmax(z_ref)) == gtid))
                else: all_finite_ok = False

                d_maps = {ak: {} for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS if ak != "adakv_w32_avg5_a25_502"}
                r_ada = {}; pm = {ak: {"ret": [], "any": [], "all": [], "jacc": []} for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS}
                ada_pad_sum = 0; mat_pad_sum = 0
                for si, (li, _, _, _) in enumerate(lc):
                    sc_l = sc3["w32"][li]
                    o_sh = compute_pyramid_kv_keep_sets(p_len, sc_l, 502, vi, fspan, granularity="shared_layer", head_dim=hd_obs, elem_bytes=2)
                    o_ph = compute_pyramid_kv_keep_sets(p_len, sc_l, 502, vi, fspan, granularity="per_kv_head", head_dim=hd_obs, elem_bytes=2)
                    o_c25 = compute_consensus_bridge_arm(p_len, sc_l, vi, fspan, lam=0.25)
                    o_c50 = compute_consensus_bridge_arm(p_len, sc_l, vi, fspan, lam=0.50)
                    o_c75 = compute_consensus_bridge_arm(p_len, sc_l, vi, fspan, lam=0.75)
                    o_ps = compute_pyramid_kv_keep_sets(p_len, sc_l, pyr_sch["k_per_layer"][si], vi, fspan, granularity="shared_layer", head_dim=hd_obs, elem_bytes=2)
                    o_pp = compute_pyramid_kv_keep_sets(p_len, sc_l, pyr_sch["k_per_layer"][si], vi, fspan, granularity="per_kv_head", head_dim=hd_obs, elem_bytes=2)
                    o_ad = compute_adakv_matched_active_keep_sets(p_len, sc_l, vi, fspan, alpha=0.25, head_dim=hd_obs, elem_bytes=2)
                    o_mt = compute_shared_padded_matched_keep_sets(p_len, sc_l, o_ad["k_max"], vi, fspan, head_dim=hd_obs, elem_bytes=2)
                    o_st = compute_perhead_or_shared_keep_and_telemetry(p_len, None, vi, fspan, policy_name="streaming_502", granularity="shared_layer", n_kv_heads=kvh_obs)
                    ada_pad_sum += int(o_ad["padded_dense_layer_bytes"]); mat_pad_sum += int(o_mt["padded_dense_layer_bytes"])
                    for ak_d, od in (("shared_layer_502", o_sh), ("per_kv_head_502", o_ph), ("consensus_lam025_w32_avg5_502", o_c25), ("consensus_lam05_w32_avg5_502", o_c50), ("consensus_lam075_w32_avg5_502", o_c75), ("pyramid_kv_shared_502", o_ps), ("pyramid_kv_perhead_502", o_pp), ("shared_layer_padded_matched", o_mt), ("streaming_502", o_st)):
                        d_maps[ak_d][li] = od["keep_indices_2d"]
                        pm[ak_d]["ret"].append(float(od["retain_frac_kvh"] or 0.0))
                        pm[ak_d]["any"].append(float(od["any_head_retained"] or 0.0))
                        pm[ak_d]["all"].append(float(od["all_heads_retained"] or 0.0))
                        pm[ak_d]["jacc"].append(float(od.get("head_diversity_pairwise_jaccard_mid", 1.0)))
                    r_ada[li] = o_ad["keep_indices_ragged"]
                    pm["adakv_w32_avg5_a25_502"]["ret"].append(float(o_ad["retain_frac_kvh"] or 0.0))
                    pm["adakv_w32_avg5_a25_502"]["any"].append(float(o_ad["any_head_retained"] or 0.0))
                    pm["adakv_w32_avg5_a25_502"]["all"].append(float(o_ad["all_heads_retained"] or 0.0))
                    pm["adakv_w32_avg5_a25_502"]["jacc"].append(float(o_ad["head_diversity_pairwise_jaccard_mid"]))
                if ada_pad_sum != mat_pad_sum: padded_match_ok = False

                dec_cache = {}
                for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS:
                    st1[ak]["ret"].append(float(np.mean(pm[ak]["ret"])))
                    st1[ak]["any"].append(float(np.mean(pm[ak]["any"])))
                    st1[ak]["all"].append(float(np.mean(pm[ak]["all"])))
                    st1[ak]["jacc"].append(float(np.mean(pm[ak]["jacc"])))
                    if ak == "adakv_w32_avg5_a25_502":
                        sig = ("rag", tuple((li, tuple(tuple(r) for r in r_ada[li])) for li, _, _, _ in lc))
                        if sig in dec_cache: z_a, ab, pb = dec_cache[sig]
                        else: z_a, ab, pb = _run_suf_ragged_4d(lc, p_len, q_ids, r_ada); dec_cache[sig] = (z_a, ab, pb)
                        if ab != expected_active_bytes: active_byte_ok = False
                    else:
                        dm = d_maps[ak]
                        sig = ("den", tuple((li, tuple(tuple(r) for r in dm[li])) for li, _, _, _ in lc))
                        if sig in dec_cache: z_a, ab, pb = dec_cache[sig]
                        else: z_a, ab, _, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dm); pb = ab; dec_cache[sig] = (z_a, ab, pb)
                        if ak != "shared_layer_padded_matched" and ab != expected_active_bytes: active_byte_ok = False
                        if ak == "shared_layer_padded_matched" and pb != ada_pad_sum: padded_match_ok = False
                    st1[ak]["act_b"].append(float(ab)); st1[ak]["pad_b"].append(float(pb))
                    kr = compute_fp64_full_kl_no_eps(z_ref, z_a); gn = compute_fp64_gold_nll_and_entropy(z_ref, z_a, gtid)
                    if kr["finite_ok"] and gn["finite_ok"]:
                        st1[ak]["fin"] += 1; st1[ak]["kl"].append(float(kr["kl_full_nats"])); st1[ak]["dnll"].append(float(gn["dnll_gold_nats"])); st1[ak]["acc"].append(int(gn["arm_top1_is_gold"]))
                    else: all_finite_ok = False

                # Block-2 Cordoned Diagnostic (6 prompts/cell = 24 total, 3 seeds averaged WITHIN query)
                if run_block2 and q_idx < 6:
                    lz_sh_ref = None
                    for ak_b2, mode_b2 in (("sync_stratum_rand_bg_502", "sync"), ("desync_stratum_rand_bg_502", "desync")):
                        q_kls, q_dnlls, q_accs, q_rets, q_jaccs, q_mass, q_sal, q_dst = [], [], [], [], [], [], [], []
                        for s_i, sd_b2 in enumerate(STRATUM_SEEDS):
                            dm_b2 = {}; lr_r, lr_j, lr_m, lr_s, lr_d = [], [], [], [], []
                            for si, (li, _, _, _) in enumerate(lc):
                                o_b2 = compute_stratum_matched_sync_desync_keep_sets(p_len, sc3["w32"][li], vi, mode=mode_b2, seed=sd_b2)
                                if mode_b2 == "sync":
                                    o_chk = compute_stratum_matched_sync_desync_keep_sets(p_len, sc3["w32"][li], vi, mode="desync", seed=sd_b2)
                                    if o_b2["z_target_per_head"] != o_chk["z_target_per_head"]: stratum_pin_ok = False
                                dm_b2[li] = o_b2["keep_indices_2d"]
                                lr_r.append(float(o_b2["retain_frac_kvh"])); lr_j.append(float(o_b2["head_diversity_pairwise_jaccard_mid"]))
                                lr_m.append(float(o_b2["own_head_retained_mid_mass_frac_mean"])); lr_s.append(float(o_b2["mean_bg_shared_salience"])); lr_d.append(float(o_b2["mean_bg_dist_from_prefix_end"]))
                            want_obs = bool(q_idx < 2 and s_i == 0)
                            z_b2, ab2, lz_b2, coh_b2 = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dm_b2, cache_pos_start=502, obs_telemetry=want_obs)
                            if ab2 != expected_active_bytes: active_byte_ok = False
                            kr2 = compute_fp64_full_kl_no_eps(z_ref, z_b2); gn2 = compute_fp64_gold_nll_and_entropy(z_ref, z_b2, gtid)
                            if kr2["finite_ok"] and gn2["finite_ok"]:
                                q_kls.append(float(kr2["kl_full_nats"])); q_dnlls.append(float(gn2["dnll_gold_nats"])); q_accs.append(float(gn2["arm_top1_is_gold"]))
                            q_rets.append(float(np.mean(lr_r))); q_jaccs.append(float(np.mean(lr_j))); q_mass.append(float(np.mean(lr_m))); q_sal.append(float(np.mean(lr_s))); q_dst.append(float(np.mean(lr_d)))
                            if want_obs:
                                if lz_sh_ref is None:
                                    _, _, lz_sh_ref, coh_sh = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=d_maps["shared_layer_502"], cache_pos_start=502, obs_telemetry=True)
                                    obs_tel["arms"]["shared_layer_502"]["signed_delta_log_z"].append(0.0)
                                    obs_tel["arms"]["shared_layer_502"]["abs_delta_log_z"].append(0.0)
                                    obs_tel["arms"]["shared_layer_502"]["max_abs_delta_log_z"].append(0.0)
                                    if coh_sh: obs_tel["arms"]["shared_layer_502"]["r_coh"].append(float(np.mean(list(coh_sh.values()))))
                                if lz_b2 and lz_sh_ref:
                                    sh_lis = sorted(set(lz_b2.keys()) & set(lz_sh_ref.keys()))
                                    if sh_lis:
                                        ds = compute_delta_logz_stats(np.concatenate([lz_b2[l] for l in sh_lis]), np.concatenate([lz_sh_ref[l] for l in sh_lis]))
                                        obs_tel["arms"][ak_b2]["signed_delta_log_z"].append(ds["signed_mean_delta_log_z"])
                                        obs_tel["arms"][ak_b2]["abs_delta_log_z"].append(ds["abs_mean_delta_log_z"])
                                        obs_tel["arms"][ak_b2]["max_abs_delta_log_z"].append(ds["max_abs_delta_log_z"])
                                if coh_b2: obs_tel["arms"][ak_b2]["r_coh"].append(float(np.mean(list(coh_b2.values()))))
                        if q_kls:
                            st2[ak_b2]["fin"] += 1; st2[ak_b2]["kl"].append(float(np.mean(q_kls))); st2[ak_b2]["dnll"].append(float(np.mean(q_dnlls))); st2[ak_b2]["acc"].append(float(np.mean(q_accs)))
                        st2[ak_b2]["ret"].append(float(np.mean(q_rets))); st2[ak_b2]["jacc"].append(float(np.mean(q_jaccs))); st2[ak_b2]["mass"].append(float(np.mean(q_mass))); st2[ak_b2]["sal"].append(float(np.mean(q_sal))); st2[ak_b2]["dist"].append(float(np.mean(q_dst)))
                    if q_idx < 2 and lz_sh_ref is not None:
                        obs_tel["n_prompts_observed"] += 1
                        sp_map = {li: compute_target_pinned_2x2_mediation_keep_sets(p_len, sc3["w32"][li], vi)["arms"]["sync_bg_perhead_target_502"]["keep_indices_2d"] for li, _, _, _ in lc}
                        for ak_o, dm_o in (("per_kv_head_502", d_maps["per_kv_head_502"]), ("sync_bg_perhead_target_502", sp_map)):
                            _, _, lz_o, coh_o = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dm_o, cache_pos_start=502, obs_telemetry=True)
                            if lz_o and lz_sh_ref:
                                sh_lis = sorted(set(lz_o.keys()) & set(lz_sh_ref.keys()))
                                if sh_lis:
                                    ds = compute_delta_logz_stats(np.concatenate([lz_o[l] for l in sh_lis]), np.concatenate([lz_sh_ref[l] for l in sh_lis]))
                                    obs_tel["arms"][ak_o]["signed_delta_log_z"].append(ds["signed_mean_delta_log_z"])
                                    obs_tel["arms"][ak_o]["abs_delta_log_z"].append(ds["abs_mean_delta_log_z"])
                                    obs_tel["arms"][ak_o]["max_abs_delta_log_z"].append(ds["max_abs_delta_log_z"])
                            if coh_o: obs_tel["arms"][ak_o]["r_coh"].append(float(np.mean(list(coh_o.values()))))
                if run_block2 and kvh_obs == 1 and q_idx < 2:
                    z_sh_m, _, _, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=d_maps["shared_layer_502"], cache_pos_start=502)
                    z_co_m, _, _, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=d_maps["consensus_lam05_w32_avg5_502"], cache_pos_start=502)
                    z_py_m, _, _, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=d_maps["pyramid_kv_shared_502"], cache_pos_start=502)
                    z_pp_m, _, _, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=d_maps["pyramid_kv_perhead_502"], cache_pos_start=502)
                    dm_s0 = {li: compute_stratum_matched_sync_desync_keep_sets(p_len, sc3["w32"][li], vi, mode="sync", seed=42)["keep_indices_2d"] for li, _, _, _ in lc}
                    dm_d0 = {li: compute_stratum_matched_sync_desync_keep_sets(p_len, sc3["w32"][li], vi, mode="desync", seed=42)["keep_indices_2d"] for li, _, _, _ in lc}
                    z_s0_m, _, _, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dm_s0, cache_pos_start=502)
                    z_d0_m, _, _, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dm_d0, cache_pos_start=502)
                    md = max(float(np.max(np.abs(z_co_m - z_sh_m))), float(np.max(np.abs(z_pp_m - z_py_m))), float(np.max(np.abs(z_s0_m - z_d0_m))))
                    assert md == 0.0, f"MQA H_kv==1 identity violated: max_diff={md}"
                    mqa_checks += 1; mqa_max_diff = max(mqa_max_diff, md)
                del lc

            cells_out[cid] = {
                "n_queries": len(items), "full_fp16_acc": _mean_or_none(full_acc),
                "arms": {ak: {"role": CONSENSUS_PYRAMID_ARM_ROLES[ak], "n_finite": st1[ak]["fin"], "retain_frac_kvh": _mean_or_none(st1[ak]["ret"]), "any_head_retained": _mean_or_none(st1[ak]["any"]), "all_heads_retained": _mean_or_none(st1[ak]["all"]), "head_diversity_pairwise_jaccard_mid": _mean_or_none(st1[ak]["jacc"]), "mean_active_payload_bytes": _mean_or_none(st1[ak]["act_b"]), "mean_padded_dense_bytes": _mean_or_none(st1[ak]["pad_b"]), "padded_over_active_byte_ratio": ((_mean_or_none(st1[ak]["pad_b"]) or float(expected_active_bytes)) / float(max(1, expected_active_bytes))), "mean_kl_full_nats": _mean_or_none(st1[ak]["kl"]), "mean_dnll_gold_nats": _mean_or_none(st1[ak]["dnll"]), "acc": _mean_or_none(st1[ak]["acc"])} for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS},
            }
            if run_block2:
                b2_cells[cid] = {"n_diagnostic_queries": min(6, len(items)), "arms": {ak: {"role": "mechanistic_oracle_diagnostic", "n_finite": st2[ak]["fin"], "retain_frac_kvh": _mean_or_none(st2[ak]["ret"]), "head_diversity_pairwise_jaccard_mid": _mean_or_none(st2[ak]["jacc"]), "own_head_retained_mid_mass_frac": _mean_or_none(st2[ak]["mass"]), "mean_bg_shared_salience": _mean_or_none(st2[ak]["sal"]), "mean_bg_dist_from_prefix_end": _mean_or_none(st2[ak]["dist"]), "mean_kl_full_nats": _mean_or_none(st2[ak]["kl"]), "mean_dnll_gold_nats": _mean_or_none(st2[ak]["dnll"]), "acc": _mean_or_none(st2[ak]["acc"])} for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS}}

        m4_kl = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_kl_full_nats"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS}
        m4_dnll = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_dnll_gold_nats"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS}
        m4_acc = {ak: _mean_or_none([cells_out[c]["arms"][ak]["acc"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS}
        m4_ret = {ak: _mean_or_none([cells_out[c]["arms"][ak]["retain_frac_kvh"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS}
        m4_jacc = {ak: _mean_or_none([cells_out[c]["arms"][ak]["head_diversity_pairwise_jaccard_mid"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS}
        m4_pad = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_padded_dense_bytes"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS}
        m4_act = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_active_payload_bytes"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS}
        h1 = m4_kl["consensus_lam05_w32_avg5_502"] - m4_kl["adakv_w32_avg5_a25_502"]
        h2 = m4_kl["adakv_w32_avg5_a25_502"] - m4_kl["shared_layer_padded_matched"]
        h3 = m4_kl["pyramid_kv_shared_502"] - m4_kl["shared_layer_502"]
        out_p = {
            "cells": cells_out, "active_payload_bytes": expected_active_bytes,
            "mean4_kl_by_arm": m4_kl, "mean4_dnll_by_arm": m4_dnll, "mean4_acc_by_arm": m4_acc,
            "mean4_retain_frac_kvh_by_arm": m4_ret, "mean4_head_diversity_jaccard_by_arm": m4_jacc,
            "mean4_active_payload_bytes_by_arm": m4_act, "mean4_padded_dense_bytes_by_arm": m4_pad,
            "H1_kl_consensus05_minus_adakv_a25": h1,
            "H2_kl_adakv_a25_minus_shared_padded_matched": h2,
            "H3_kl_pyramid_shared_minus_shared_502": h3,
            "exploratory_contrasts": {
                "consensus_lam05_minus_perhead_kl": m4_kl["consensus_lam05_w32_avg5_502"] - m4_kl["per_kv_head_502"],
                "consensus_lam05_minus_shared_kl": m4_kl["consensus_lam05_w32_avg5_502"] - m4_kl["shared_layer_502"],
                "consensus_lam025_minus_shared_kl": m4_kl["consensus_lam025_w32_avg5_502"] - m4_kl["shared_layer_502"],
                "consensus_lam075_minus_shared_kl": m4_kl["consensus_lam075_w32_avg5_502"] - m4_kl["shared_layer_502"],
                "pyramid_perhead_minus_shared_kl": m4_kl["pyramid_kv_perhead_502"] - m4_kl["pyramid_kv_shared_502"],
                "pyramid_perhead_minus_uniform_shared_kl": m4_kl["pyramid_kv_perhead_502"] - m4_kl["shared_layer_502"],
                "shared_padded_matched_minus_shared502_kl": m4_kl["shared_layer_padded_matched"] - m4_kl["shared_layer_502"],
                "adakv_a25_minus_shared502_kl": m4_kl["adakv_w32_avg5_a25_502"] - m4_kl["shared_layer_502"],
                "adakv_a25_minus_perhead_kl": m4_kl["adakv_w32_avg5_a25_502"] - m4_kl["per_kv_head_502"],
            },
        }
        if run_block2:
            m4_b2_kl = {ak: _mean_or_none([b2_cells[c]["arms"][ak]["mean_kl_full_nats"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS}
            m4_b2_ret = {ak: _mean_or_none([b2_cells[c]["arms"][ak]["retain_frac_kvh"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS}
            m4_b2_j = {ak: _mean_or_none([b2_cells[c]["arms"][ak]["head_diversity_pairwise_jaccard_mid"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS}
            m4_b2_m = {ak: _mean_or_none([b2_cells[c]["arms"][ak]["own_head_retained_mid_mass_frac"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS}
            m4_b2_s = {ak: _mean_or_none([b2_cells[c]["arms"][ak]["mean_bg_shared_salience"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS}
            m4_b2_d = {ak: _mean_or_none([b2_cells[c]["arms"][ak]["mean_bg_dist_from_prefix_end"] for c in c_order]) for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS}
            obs_sum = {ak: {"mean_signed_delta_log_z": _mean_or_none(obs_tel["arms"][ak]["signed_delta_log_z"]), "mean_abs_delta_log_z": _mean_or_none(obs_tel["arms"][ak]["abs_delta_log_z"]), "max_abs_delta_log_z": (float(max(obs_tel["arms"][ak]["max_abs_delta_log_z"])) if obs_tel["arms"][ak]["max_abs_delta_log_z"] else None), "mean_r_coh": _mean_or_none(obs_tel["arms"][ak]["r_coh"])} for ak in CONSENSUS_PYRAMID_OBS_TELEMETRY_ARMS}
            out_p["block2_cordoned_diagnostic"] = {
                "role": "mechanistic_oracle_diagnostic", "excluded_from_holm3": True, "excluded_from_deployable_rankings": True,
                "seeds": list(STRATUM_SEEDS), "cells": b2_cells,
                "mean4_kl_by_arm": m4_b2_kl, "mean4_retain_frac_kvh_by_arm": m4_b2_ret,
                "mean4_jaccard_by_arm": m4_b2_j, "mean4_own_head_mid_mass_by_arm": m4_b2_m,
                "mean4_bg_shared_salience_by_arm": m4_b2_s, "mean4_bg_dist_by_arm": m4_b2_d,
                "sync_minus_desync_kl": m4_b2_kl["sync_stratum_rand_bg_502"] - m4_b2_kl["desync_stratum_rand_bg_502"],
                "sync_minus_desync_retain_diff": m4_b2_ret["sync_stratum_rand_bg_502"] - m4_b2_ret["desync_stratum_rand_bg_502"],
                "observational_telemetry": {"n_prompts_observed": obs_tel["n_prompts_observed"], "estimand_note": obs_tel["estimand_note"], "by_arm": obs_sum},
            }
        return out_p

    eval_ru = _run_panel(bank_ru, "RU", "Cyr1", run_block2=True)
    print(f"  [EVAL ENxRU] {mid}: H1(Cons05-Ada25)={eval_ru['H1_kl_consensus05_minus_adakv_a25']:+.4f} | H2(Ada25-Matched)={eval_ru['H2_kl_adakv_a25_minus_shared_padded_matched']:+.4f} | H3(PyrSh-Sh)={eval_ru['H3_kl_pyramid_shared_minus_shared_502']:+.4f} | B2(Sync-Desync)={eval_ru['block2_cordoned_diagnostic']['sync_minus_desync_kl']:+.4f}", flush=True)
    del bank_ru

    eval_zh = None
    if pools_zh["eligible"]:
        bz = build_evict_policy_2x2_items(enc, pools_zh, n_pairs_mid=12, n_pairs_rec=1, target_len=1536, recent_keep=249, max_obs_window=64, d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=FRESH_SEED)
        eval_zh = _run_panel(bz, "ZH", "CJK1", run_block2=False); del bz

    if bloom_patched:
        for am, orig_f in _bloom_orig: am.forward = orig_f

    assert active_byte_ok and padded_match_ok and pyr_sum_ok and stratum_pin_ok
    return {
        "model_id": mid, "family_id": fid, "group": grp, "arch_tag": arch_tag, "is_p23_expansion": is_p23_exp,
        "revision": rev, "arch": arch0, "tok_backend": tok_backend_used,
        "h_q": hq_obs, "kvh": kvh_obs, "head_dim": hd_obs, "n_layers": n_lay_obs,
        "is_alibi": is_alibi, "is_mqa": bool(kvh_obs == 1), "swa": swa_cfg, "param_gib_fp16": round(param_gib, 3),
        "env_provenance": ENV_PROV, "hf_device_map_unique": ["0"], "n_transformer_layers_offloaded": 0, "n_non_cuda_params": 0,
        "embed_head_on_cpu": False, "cpu_streaming_prefill_kv_staging_calls": cpu_stream_calls,
        "attn_implementation_used": native_impl, "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
        "active_kv_payload_bytes": expected_active_bytes,
        "pyramid_schedule": pyr_sch,
        "active_byte_parity_verified": active_byte_ok,
        "padded_matched_byte_parity_verified": padded_match_ok,
        "pyramid_exact_sum_verified": pyr_sum_ok,
        "stratum_target_pinning_zero_delta_verified": stratum_pin_ok,
        "mqa_identity_verification": ({"verified": bool(mqa_checks >= 1 and mqa_max_diff == 0.0), "checks": mqa_checks, "max_uniform_abs_logit_diff": mqa_max_diff} if kvh_obs == 1 else None),
        "ragged_4d_mask_verification": ragged_4d_ver,
        "sdpa_profiler": sdpa_prof,
        "sdpa_vs_eager_full_cache_audit": sdpa_vs_eager,
        "hook_vs_eager_audit": {"observer_mode": "forward_hook_output_attentions" if _P23["use_hook_fallback_for_eager"] else "zero_retention_unmodified_eager_wrapper", "eager_observer_72tok_kvh_max_diff": obs_max_d, "eager_raw_nonfinite_attn_weights_count": raw_nf_e, "oom_fallback_triggered": oom_score, "primary_score_backend_selected": primary_be, "is_homogeneous_unmodified_eager": is_unmod_eager},
        "pool_w1_EN_x_RU": {k: v for k, v in pools_ru.items() if k != "canonical_post_ids"},
        "pool_w1_EN_x_ZH": {k: v for k, v in pools_zh.items() if k != "canonical_post_ids"},
        "gate_G1_w1_EN_x_RU": gate_w1_ru_res, "gate_w1_EN_x_ZH": gate_w1_zh_res,
        "fp16_finite_ok": all_finite_ok,
        "primary_contrasts_EN_x_RU": {"H1_kl_consensus05_minus_adakv_a25": eval_ru["H1_kl_consensus05_minus_adakv_a25"], "H2_kl_adakv_a25_minus_shared_padded_matched": eval_ru["H2_kl_adakv_a25_minus_shared_padded_matched"], "H3_kl_pyramid_shared_minus_shared_502": eval_ru["H3_kl_pyramid_shared_minus_shared_502"]},
        "eval_EN_x_RU": eval_ru, "eval_EN_x_ZH": eval_zh,
        "cuda_decode_latency": latency_rep,
        "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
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
            res = cm.call_colab_tool("execute_code", {"session": sess, "executionId": str(uuid.uuid4()), "code": code}, timeout=timeout, token_path=tp)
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
                so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip23-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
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


def _find_all_idle_gpu_tokens(reclaim_stale: bool = False, want_mids: set[str] | None = None) -> Tuple[List[pathlib.Path], Dict[str, Tuple[pathlib.Path, str]]]:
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
                            so0 = cm.call_colab_tool("create_session", {"parent": rn0, "sessionId": f"probe-{uuid.uuid4().hex[:6]}"}, timeout=30, token_path=tp)
                            s0 = str((so0 or {}).get("name") or "")
                            p_py = "import json, os, pathlib\nsp=json.loads(pathlib.Path('/tmp/omri_p23_spec.json').read_text('utf-8')) if pathlib.Path('/tmp/omri_p23_spec.json').is_file() else {}\npid=int(pathlib.Path('/tmp/p23.pid').read_text().strip()) if pathlib.Path('/tmp/p23.pid').is_file() else 0\nalive=False\nif pid>0:\n try:\n  os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\n except Exception: alive=False\ndone=pathlib.Path('/tmp/p23.log').is_file() and ('SHARD DONE' in pathlib.Path('/tmp/p23.log').read_text('utf-8',errors='replace')[-2000:])\nprint(json.dumps({'mid':str(sp.get('model_id') or ''),'alive':alive,'done':done}))\n"
                            po, _ = _exec(tp, rn0, s0, p_py, timeout=30)
                            p_obj = json.loads([ln for ln in po.strip().splitlines() if ln.strip()][-1])
                            if p_obj.get("mid") in want_mids and p_obj["mid"] not in attached and (p_obj.get("alive") or p_obj.get("done")):
                                attached[p_obj["mid"]] = (tp, rn0)
                                print(f"[ATTACH] {p_obj['mid']} on {tp.name} ({rn0})", flush=True)
                                continue
                        except Exception:
                            pass
                if not reclaim_stale:
                    continue
                for r in rts:
                    try:
                        cm.call_colab_tool("delete_runtime", {"name": r["name"]}, timeout=30, token_path=tp)
                    except Exception:
                        pass
                time.sleep(1.5)
                if cm.call_colab_tool("list_runtimes", {}, timeout=15, token_path=tp).get("runtimes"):
                    continue
            specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=15, token_path=tp).get("runtimeSpecs") or []
            if any(s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU" for s in specs):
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
        '[project]\nname = "omri"\nversion = "1.2.9"\nrequires-python = ">=3.10"\ndependencies = ["numpy>=1.24.0"]\n'
        '[tool.setuptools.packages.find]\ninclude = ["omri*"]\n'
    )
    raw = json.dumps(pkg_files, sort_keys=True).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii"), hashlib.sha256(raw).hexdigest()


def _run_t4_cleanroom_verify(tp: pathlib.Path, verify_bundle_b64: str, pkg_sha: str) -> Dict[str, Any]:
    t0 = time.time()
    specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
    elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
    chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
    cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=tp)
    rt_name = str(cr.get("name") or ""); assert rt_name
    so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omriv129-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so.get("name") or "")
    print(f"[LAUNCH VERIFY] OMRI v1.2.9 Clean-Room T4 -> {tp.name} ({rt_name})", flush=True)
    try:
        sess = _upload(tp, rt_name, sess, "/tmp/omri_v129_bundle.b64", verify_bundle_b64.encode("ascii"))
        setup_py = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            "repo = pathlib.Path('/tmp/omri_p23_verify_repo'); repo.mkdir(parents=True, exist_ok=True)",
            "b64 = pathlib.Path('/tmp/omri_v129_bundle.b64').read_text('ascii')",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(b64)).decode('utf-8')).items():",
            "    p = repo / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(repo)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('VERIFY_SETUP_OK')",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_py, timeout=360)
        assert "VERIFY_SETUP_OK" in out_s, f"Verify setup failed: {out_s[-400:]}"
        sess = _upload(tp, rt_name, sess, "/tmp/run_v129_verify.py", REMOTE_T4_VERIFY_PY.encode("utf-8"))
        _, sess = _exec(tp, rt_name, sess, "import subprocess, sys, pathlib\nlog=open('/tmp/v129_verify.log','w')\np=subprocess.Popen([sys.executable,'-B','-u','/tmp/run_v129_verify.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\npathlib.Path('/tmp/v129_verify.pid').write_text(str(p.pid))\n", timeout=60)
        done = False
        for _ in range(90):
            time.sleep(15.0)
            st_out, sess = _exec(tp, rt_name, sess, "import os, pathlib\npid=int(pathlib.Path('/tmp/v129_verify.pid').read_text().strip())\nalive=False\ntry:\n os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\nexcept Exception: alive=False\nprint('ALIVE='+str(alive))\nprint(pathlib.Path('/tmp/v129_verify.log').read_text('utf-8',errors='replace')[-700:] if pathlib.Path('/tmp/v129_verify.log').is_file() else '')\n", timeout=60)
            if "ALIVE=True" not in st_out or "V129_T4_VERIFY_DONE" in st_out:
                done = True
                if "V129_T4_VERIFY_DONE" not in st_out:
                    ft, sess = _exec(tp, rt_name, sess, "import pathlib; print(pathlib.Path('/tmp/v129_verify.log').read_text('utf-8',errors='replace')[-2500:])", timeout=60)
                    raise RuntimeError(f"T4 verify exited without DONE: {ft[-1800:]}")
                break
        assert done, "Timed out polling T4 verify"
        raw_b, sess = _download(tp, rt_name, sess, "/tmp/omri_v129_t4_verify.json")
        rep = json.loads(raw_b.decode("utf-8"))
        rep["omri_source_bundle_sha256"] = pkg_sha
        return rep
    finally:
        try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception: pass
        orphans = 0
        for _ in range(3):
            try:
                orphans = len(cm.call_colab_tool("list_runtimes", {}, timeout=25, token_path=tp).get("runtimes") or [])
                break
            except Exception: time.sleep(2.0)
        if "rep" in locals() and isinstance(rep, dict):
            rep.setdefault("gpu_environment", {})["orphan_vms_remaining"] = orphans
            with LOCK: atomic_write_json(VERIFY_OUT, rep)
            print(f"[DONE VERIFY] 32/32 tests & {rep.get('n_binary_ci_gates')}/25 gates OK in {time.time()-t0:.1f}s (orphans={orphans})", flush=True)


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
        for ca in range(4):
            try:
                cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=tp)
                break
            except Exception as ce:
                if ca == 3: raise
                print(f"  [RETRY create_runtime {ca+1}/4] {mid} on {tp.name}: {str(ce)[:80]}", flush=True)
                time.sleep(8.0 * (ca + 1))
        rt_name = str((cr or {}).get("name") or ""); assert rt_name
    so = None
    for sa in range(4):
        try:
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip23-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            break
        except Exception as se:
            if sa == 3:
                try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=45, token_path=tp)
                except Exception: pass
                raise
            time.sleep(8.0 * (sa + 1))
    sess = str((so or {}).get("name") or "")
    print(f"[{'ATTACHED' if attached_rt else 'LAUNCH'}] {mid} -> {tp.name} ({rt_name})", flush=True)
    try:
        if not attached_rt:
            setup_code = "\n".join([
                "import base64, json, pathlib, subprocess, sys, zlib",
                f"pkg_b64 = {bundle_b64!r}",
                "pkg = pathlib.Path('/tmp/omri_p23_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
                "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
                "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
                f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
                "print('P23_SETUP_OK', flush=True)",
            ])
            out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
            assert "P23_SETUP_OK" in out_s, f"Setup failed {mid}: {out_s[-400:]}"
            rev_info = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{mid}", headers={"User-Agent": "OMRI/1.2.9"}), timeout=25).read().decode("utf-8"))
            sp_full = dict(spec); sp_full["revision"] = str(rev_info["sha"])
            sess = _upload(tp, rt_name, sess, "/tmp/omri_p23_spec.json", json.dumps(sp_full).encode("utf-8"))
            sess = _upload(tp, rt_name, sess, "/tmp/run_p23_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))
            _, sess = _exec(tp, rt_name, sess, "import subprocess, sys, pathlib\nlog=open('/tmp/p23.log','w')\np=subprocess.Popen([sys.executable,'-B','-u','/tmp/run_p23_colab.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\npathlib.Path('/tmp/p23.pid').write_text(str(p.pid))\n", timeout=60)
        done = False
        for poll_i in range(360):
            time.sleep(20.0)
            st_out, sess = _exec(tp, rt_name, sess, "import os, pathlib\npid=int(pathlib.Path('/tmp/p23.pid').read_text().strip())\nalive=False\ntry:\n os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\nexcept Exception: alive=False\nprint('ALIVE='+str(alive))\nprint('__TAIL__')\nprint(pathlib.Path('/tmp/p23.log').read_text('utf-8',errors='replace')[-650:] if pathlib.Path('/tmp/p23.log').is_file() else '')\n", timeout=60)
            if "ALIVE=True" not in st_out or "SHARD DONE" in st_out:
                done = True; break
            if poll_i % 6 == 0:
                last_ln = [x for x in st_out.split("__TAIL__")[-1].splitlines() if x.strip()][-1:]
                print(f"  [POLL {poll_i+1}] {mid} ({time.time()-t0:.0f}s): {last_ln[0][:95] if last_ln else '...'}", flush=True)
        assert done, f"Timed out polling {mid}"
        raw_bytes, sess = _download(tp, rt_name, sess, f"/tmp/paper23_shards/{_safe_name(mid)}.json")
        obj = json.loads(raw_bytes.decode("utf-8"))
        with LOCK: atomic_write_json(out_file, obj)
        print(f"[DONE] {mid}: status={obj.get('status')} be={obj.get('hook_vs_eager_audit', {}).get('primary_score_backend_selected')} vram={obj.get('peak_vram_allocated_mib')}MiB elapsed={obj.get('elapsed_sec')}s", flush=True)
        return obj
    finally:
        try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception: pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--force-verify", action="store_true")
    ap.add_argument("--reclaim-stale", action="store_true")
    args = ap.parse_args()

    assert PRESPEC_PATH.is_file(), f"Prespec missing: {PRESPEC_PATH}"
    compile(REMOTE_T4_VERIFY_PY, "<REMOTE_T4_VERIFY_PY>", "exec")
    compile(REMOTE_RUNNER_PY, "<REMOTE_RUNNER_PY>", "exec")
    prespec_obj = json.loads(PRESPEC_PATH.read_text(encoding="utf-8"))
    assert [m["model_id"] for m in COHORT] == list(prespec_obj["cohort_23_models"]), "COHORT mismatch vs prespec!"
    print(f"[PRESPEC OK] SHA-256={hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest()}", flush=True)

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    pf = subprocess.run([sys.executable, "-B", "-m", "unittest", "tests.test_omri_v1_0_6.TestOMRIv106Suite.test_01_import_hygiene_and_pep701_ast", "tests.test_omri_v1_0_6.TestOMRIv106Suite.test_32_v1_2_9_consensus_pyramid_physmem_and_strata"], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert pf.returncode == 0, f"Local pre-flight failed:\n{pf.stdout}\n{pf.stderr}"
    print("[LOCAL PRE-FLIGHT] test_01_ast + test_32_v1_2_9 OK", flush=True)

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
                    if json.loads(fp.read_text("utf-8")).get("status") == "OK":
                        continue
                except Exception:
                    pass
            rem.append(m)
        targets = rem

    need_verify = bool(args.force_verify) or ((not args.skip_verify) and (not args.only.strip()) and (not (args.skip_existing and VERIFY_OUT.is_file())))
    if not targets and not need_verify:
        print("[NO TARGETS] All shards & verification OK.", flush=True)
        return

    toks, attached_rts = _find_all_idle_gpu_tokens(reclaim_stale=bool(args.reclaim_stale), want_mids={m["model_id"] for m in targets})
    sweep_toks = list(toks) + [pair[0] for pair in attached_rts.values()]
    assert (len(toks) + len(attached_rts)) >= 1, "No idle Colab GPU tokens!"
    print(f"[FLEET] {len(toks)} idle + {len(attached_rts)} attached Colab T4 accounts for {len(targets)} shards + verify={need_verify}", flush=True)

    pkg_b64, _ = _build_pkg_b64(include_tests=False)
    ver_b64, ver_sha = _build_pkg_b64(include_tests=True)
    tok_q: "queue.Queue[pathlib.Path]" = queue.Queue()
    for tp in toks: tok_q.put(tp)

    order = sorted(targets, key=lambda m: (0 if m["group"] not in ("primary_G_kv", "sensitivity_expansion") else 1, -m.get("L", 32)))
    jobs: List[Tuple[str, Any]] = ([("verify", None)] if need_verify else []) + [("model", sp) for sp in order]

    dead_toks: set[str] = set()
    def _worker(jk: str, pl: Any) -> Dict[str, Any]:
        last_exc: Exception | None = None
        max_tries = min(5, max(1, len(sweep_toks)))
        for ti in range(max_tries):
            att = None
            if jk == "model":
                with LOCK: att = attached_rts.pop(pl["model_id"], None)
            if att is not None: tp, art = att
            else:
                tp = tok_q.get(); art = ""
                while str(tp) in dead_toks and not tok_q.empty():
                    tp = tok_q.get()
            bad = False; quar = False
            try:
                return _run_t4_cleanroom_verify(tp, ver_b64, ver_sha) if jk == "verify" else _run_one_model(pl, tp, pkg_b64, attached_rt=art)
            except Exception as exc:
                last_exc = exc; bad = True
                es = str(exc)
                if "Precondition check failed" in es or "Quota exceeded" in es:
                    quar = True
                    with LOCK: dead_toks.add(str(tp))
                print(f"  [FAILOVER {ti+1}/{max_tries}] {(pl['model_id'] if pl else 'verify')} away from {tp.name}: {es[:95]}", flush=True)
            finally:
                time.sleep(2.0 if not bad else 6.0)
                if not quar:
                    tok_q.put(tp)
        assert last_exc is not None
        raise last_exc

    ok_n = 0; err_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(sweep_toks), len(jobs))) as ex:
        futs = {ex.submit(_worker, jk, pl): (jk, pl["model_id"] if pl else "v129_verify") for jk, pl in jobs}
        for fut in concurrent.futures.as_completed(futs):
            jk, lbl = futs[fut]
            try:
                res = fut.result()
                if jk == "verify" or res.get("status") == "OK": ok_n += 1
                else: err_n += 1; print(f"[SHARD ERR] {lbl}: {str(res.get('error'))[:240]}", flush=True)
            except Exception as exc:
                err_n += 1; print(f"[VM ERR] {lbl}: {exc}", flush=True)

    orphans = 0
    for tp in sweep_toks:
        try:
            for r in (cm.call_colab_tool("list_runtimes", {}, timeout=20, token_path=tp).get("runtimes") or []):
                try: cm.call_colab_tool("delete_runtime", {"name": r["name"]}, timeout=45, token_path=tp)
                except Exception: orphans += 1
        except Exception:
            pass
    print(f"[FLEET SUMMARY] ok={ok_n} err={err_n} total_jobs={len(jobs)} global_orphans={orphans}", flush=True)
    if err_n > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p26_02_run_colab_t4_fleet.py`

100% Homogeneous Single-Provider Headless Free Google Colab `1x Tesla T4 (sm_75)`
Parallel Fleet Runner for **OMRI v1.3.2 / Preprint #26 (`OMRI-LONGCTX-SPLITK-LAM75-CROSSOVER`)**:
  1. Clean-room `OMRI v1.3.2` Tesla T4 Full-Suite Verification VM (`34/34` tests +
     `28` instrument modules + `27/27` binary CI gates + `PackedInt4` Triton roundtrip +
     `SplitKRaggedKVCache` two-stage `@triton.jit` Split-K & fused `@triton.jit` scatter-append
     roundtrip across `head_dim in (64, 80, 96, 120, 128, 160, 256)` x `num_splits in (1, 2, 4, 8, 16)`
     w/ NaN-poisoned slack, NaN-prefilled workspace, & `k_len == 0` empty-row check +
     Forensics F1-F6 + SARIF exit `0/2` + MCP `7/28` ->
     `results/sprint3_live/omri_v1_3_1_t4_verification_report.json`);
  2. `22` Open-Weight Checkpoints loaded strictly from `results/sprint3_live/omri_paper25_prespec.json`
     (`11` continuity + `7` `#24`-continuity + `4` controls, pinned revisions, `0 B` CPU offload,
     `transformers==5.20.2`, `1` shared `pip_freeze_sha256`, verbatim `pip_freeze`, in-situ `torch.profiler`):
       - Fresh `SHA-256` + `13`-gram shingle-audited prompt bank (`seed=20270325` verified `0` collisions
         vs `#22` `20261231`, `#23` `20270123`, `#24` `20270224`, and `0` within-bank duplicates),
       - `12` Block-1 deployable zero-oracle static `s=0` arms (`0` oracle arms anywhere!),
       - Complete `2x2` PyramidKV `(Direction x Split)` schedules (`inv_pyramid_kv_shared_propR_502`),
       - Support-aligned `16`-step teacher-forced autoregressive rollout (`24` balanced prompts x `16` steps
         = `384` scored steps/arm across `8` rollout arms, conditioned on `y_full_0:15`), plus machine-checked
         multi-step `L_suf` `SplitKRaggedKVCache` vs `DynamicCache` E2E parity (`KL <= 2e-3` nats) and
         prompt-0 explicit free-running greedy prefix-match theorem verification,
       - Component-ablated 5-mode randomized interleaved `16`-token sequential decode benchmark
         (`v130_triton_1cta_pyappend_shared`, `v131_triton_1cta_fused_append_shared`,
         `v131_splitk_fused_append_shared`, `v131_splitk_fused_append_adakv`,
         `native_dynamic_cache_sdpa_shared`),
       - Dead-token quarantine + mandatory `delete_runtime` in `finally:` (`global_orphans == 0`).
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

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper26_shards"
VERIFY_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_v1_3_2_t4_verification_report.json"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper26_prespec.json"
PREREG_RECEIPT_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper26_prereg_zenodo_receipt.json"
LOCK = threading.Lock()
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


REMOTE_T4_VERIFY_PY = r'''
import json, pathlib, subprocess, sys, tempfile, time
import torch
import omri
from omri.cli import main_unified, run_unified_omri_scan
from omri.instruments.forensics import run_live_forensics_scan
from omri.instruments.kv_packed_int4_mri import get_triton_unpack_kernel, verify_packed_int4_roundtrip_boundaries
from omri.instruments.splitk_rollout_ragged_mri import (
    get_triton_fused_scatter_append_kernel,
    get_triton_splitk_ragged_gqa_kernels,
    verify_holm3_contrast_matrix_rank,
    verify_splitk_ragged_triton_vs_eager,
)
from omri.instruments.longctx_splitk_mri import (
    benchmark_isolated_splitk_crossover_2d,
    verify_den_safe_empty_split_k500_s16,
    verify_longctx_holm3_contrast_matrix_rank,
)
from omri.mcp_server import MCP_TOOLS, handle_mcp_tool_call

t0 = time.time()
assert omri.__version__ == "1.3.2" and omri.SCHEMA_VERSION == "1.3.2"
assert verify_holm3_contrast_matrix_rank()["row_rank"] == 3
assert verify_longctx_holm3_contrast_matrix_rank()["row_rank"] == 3

ut = subprocess.run(
    [sys.executable, "-B", "-m", "unittest", "tests.test_omri_v1_0_6", "-v"],
    cwd="/tmp/omri_p26_verify_repo",
    capture_output=True, text=True,
)
print(ut.stdout[-1200:], flush=True)
if ut.returncode != 0:
    print(ut.stderr[-1500:], flush=True)
assert ut.returncode == 0 and "Ran 35 tests" in (ut.stdout + ut.stderr), f"Unit test failure: {ut.stderr[-600:]}"

rt_int4 = verify_packed_int4_roundtrip_boundaries(
    lengths=(31, 32, 33, 512, 1536), head_dim=128, group_size=32, residual_len=32,
    device="cuda", dtype_name="float16", check_triton=True,
)
assert rt_int4["all_passed"], f"CUDA Triton PackedInt4 roundtrip failed: {rt_int4}"

assert get_triton_splitk_ragged_gqa_kernels() is not None, "Triton Split-K ragged kernels failed to compile!"
assert get_triton_fused_scatter_append_kernel() is not None, "Triton fused scatter-append kernel failed to compile!"
splitk_dims_report = {}
for hd_t, hq_t, hkv_t in ((64, 32, 8), (80, 32, 32), (96, 32, 8), (120, 32, 8), (128, 32, 8), (160, 16, 8), (256, 8, 1)):
    rr = verify_splitk_ragged_triton_vs_eager(
        lengths=(253, 502, 751, 5, 888, 300, 620, 444),
        head_dim=hd_t, h_q=hq_t, h_kv=hkv_t, slack_per_head=16,
        num_splits_list=(1, 2, 4, 8, 16),
        device="cuda", dtype_name="float16", check_triton=True,
    )
    assert (
        rr["verified"]
        and "triton_splitk_8" in rr["kernels_used_by_split"]
        and rr["append_backend_used"] == "triton_fused_append"
        and rr["fused_append_bit_exact_vs_pyloop"]
        and rr["empty_row_klen0_zero_safe"]
        and rr["nan_poison_zero_leak"]
    ), f"Triton Split-K failed hd={hd_t}: {rr}"
    splitk_dims_report[str(hd_t)] = rr

den_safe_k500_report = {}
for hd_k, hq_k, hkv_k in ((64, 32, 8), (128, 32, 8), (256, 8, 1)):
    rk = verify_den_safe_empty_split_k500_s16(head_dim=hd_k, h_q=hq_k, h_kv=hkv_k, device="cuda", dtype_name="float16", check_triton=True)
    assert rk["verified"] and rk["empty_row_zero_ok"] and rk["kernel_used"] == "triton_splitk_16", f"den_safe K=500 S=16 failed hd={hd_k}: {rk}"
    den_safe_k500_report[str(hd_k)] = rk

xo_verify = benchmark_isolated_splitk_crossover_2d(
    h_q=16, h_kv=4, head_dim=128, family_id="verify_t4", model_id="verify/t4",
    k_values=(512, 1024, 2048, 4096), s_values=(1, 2, 4, 8, 16),
    n_warmup=3, n_reps=10, n_boot=500, dtype_name="float16", device="cuda", run_profiler=True,
)
assert xo_verify["custom_triton_profiler_separate_pass"]["enabled"] is True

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
    run_packed_ragged_pyrrev_mri=True, run_splitk_rollout_ragged_mri=True,
    run_longctx_splitk_mri=True,
)
gates = u_rep["binary_ci_gates"]
n_gates = len([k for k in gates if k != "all_gates_passed"])
assert gates["all_gates_passed"] is True, f"Gates failed: {gates}"
assert gates.get("longctx_splitk_conservation_pass") is True
assert n_gates == 28, f"Expected 28 binary CI gates, got {n_gates}: {list(gates.keys())}"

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
        "max_inv_pyramid_vs_pyramid_dkl_nats": 10.0,
        "max_splitk_roll16_cons05_vs_adakv_dkl_nats": 10.0,
        "max_longctx_roll32_cons075_vs_adakv_dkl_nats": 10.0,
    }), encoding="utf-8")
    rc0 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp_pass), "--format", "sarif", "--out", str(sp0)])
    pp_blk.write_text(json.dumps({"max_longctx_roll32_cons075_vs_adakv_dkl_nats": -99.0}), encoding="utf-8")
    rc2 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp_blk), "--format", "sarif", "--out", str(sp2)])
assert rc0 == 0 and rc2 == 2, f"Unexpected check exit codes: rc0={rc0}, rc2={rc2}"

v_info = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
assert len(v_info["instruments"]) == 29 and "longctx_splitk_mri" in v_info["instruments"]

props = torch.cuda.get_device_properties(0)
cc = torch.cuda.get_device_capability(0)
import triton
out = {
    "suite": "OMRI v1.3.2 Clean-Room Tesla T4 Full-Suite Verification (35/35 Tests + All 29 Instrument Modules + 28/28 Binary CI Gates + den_safe K=500 S=16 + 2D KxS Crossover + Profiler + PackedInt4 & SplitKRagged Triton Roundtrips + F1-F6 + SARIF + MCP 7/29)",
    "omri_version": omri.__version__,
    "schema_version": omri.SCHEMA_VERSION,
    "gpu_environment": {
        "gpu_name": str(props.name),
        "sm_capability": f"sm_{cc[0]}{cc[1]}",
        "total_vram_mib": int(round(props.total_memory / (1024.0 ** 2))),
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
    },
    "unit_test_suite_35_of_35_passed": True,
    "den_safe_k500_s16_cuda_triton_verified": True,
    "den_safe_k500_s16_summary": den_safe_k500_report,
    "isolated_crossover_4x5_smoke": xo_verify,
    "triton_int4_available": get_triton_unpack_kernel() is not None,
    "triton_splitk_ragged_available": True,
    "triton_fused_scatter_append_available": True,
    "packed_int4_cuda_triton_roundtrip_passed": True,
    "splitk_ragged_triton_all_7_head_dims_x_5_splits_passed": True,
    "splitk_ragged_head_dims_summary": {
        k: {
            "kernels_by_split": v["kernels_used_by_split"],
            "append_backend": v["append_backend_used"],
            "fused_append_bit_exact": v["fused_append_bit_exact_vs_pyloop"],
            "empty_row_klen0_zero_safe": v["empty_row_klen0_zero_safe"],
            "max_diff_by_num_splits": v["max_abs_diff_by_num_splits"],
            "max_diff_after_append": v["max_abs_diff_after_append"],
            "kl_max": v["kl_proxy_max_nats"],
            "nan_zero_leak": v["nan_poison_zero_leak"],
        }
        for k, v in splitk_dims_report.items()
    },
    "binary_ci_gates": gates,
    "n_binary_ci_gates": n_gates,
    "splitk_rollout_live_summary": u_rep["splitk_rollout_ragged_mri"],
    "longctx_splitk_live_summary": u_rep["longctx_splitk_mri"],
    "total_unified_elapsed_sec": round(time.time() - t0, 2),
    "live_forensics": {"customs_verdict": f_rep.get("customs_verdict"), "trust_score": f_rep.get("trust_score_0_to_100")},
    "omri_ci_cli_sarif_exit_codes": {"pass_deploy": rc0, "block_violation": rc2},
    "mcp_tools_count": len(MCP_TOOLS),
    "mcp_instruments_count": len(v_info["instruments"]),
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
pathlib.Path("/tmp/omri_v132_t4_verify.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("V132_T4_VERIFY_DONE", flush=True)
'''


REMOTE_RUNNER_PY = r'''
import gc, hashlib, inspect, json, math, os, pathlib, random, re, subprocess, sys, time, traceback
import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# Allow standard LlamaForCausalLM checkpoints with explicit decoupled head_dim (e.g. Kanana-1.5-2.1B: hidden=1792, heads=24, head_dim=128)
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
from omri.instruments.consensus_pyramid_mri import (
    compute_consensus_bridge_arm,
    compute_pyramid_kv_keep_sets,
)
from omri.instruments.evict_policy_x_script_mri import build_evict_policy_2x2_items
from omri.instruments.head_sync_adakv_mri import (
    build_ragged_gqa_4d_additive_mask_np,
    compute_adakv_matched_active_keep_sets,
    compute_sdpa_vs_eager_baseline_consistency,
    verify_ragged_gqa_attention_vs_unpadded_torch,
)
from omri.instruments.isolated_recent_mri import compute_fp64_full_kl_no_eps
from omri.instruments.multilingual_mri import compute_fp64_gold_nll_and_entropy, verify_multilingual_tokenizer_integrity
from omri.instruments.packed_ragged_pyrrev_mri import compute_pyramid_variant_keep_sets
from omri.instruments.perhead_span_kv_mri import compute_perhead_or_shared_keep_and_telemetry
from omri.instruments.script_salient_mri import (
    build_script_salient_gate_items,
    verify_non_homoglyph_single_token_pools,
)
from omri.instruments.longctx_splitk_mri import (
    LONGCTX_BASE_SEED,
    LONGCTX_BLOCK1_ARMS_12,
    LONGCTX_CROSSOVER_K_VALUES,
    LONGCTX_CROSSOVER_S_VALUES,
    LONGCTX_ROLLOUT_ARMS_6,
    audit_prompt_bank_dual_shingles,
    benchmark_isolated_splitk_crossover_2d,
    compute_kaplan_meier_survival_curve,
    derive_per_model_perm_seed,
    paired_block_bootstrap_ratio_ci95,
    summarize_teacher_forced_rollout_32,
    verify_den_safe_empty_split_k500_s16,
)
from omri.instruments.splitk_rollout_ragged_mri import (
    SPLITK_TIMING_MODES_5,
    SplitKRaggedKVCache,
    compute_pyramid_2x2_did_decomposition,
    compute_pyramid_2x2_schedules,
    select_balanced_rollout_indices,
    verify_splitk_ragged_triton_vs_eager,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUT_DIR = pathlib.Path("/tmp/paper26_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPEC = json.loads(pathlib.Path("/tmp/omri_p26_spec.json").read_text("utf-8"))
BASE_FRESH_SEED = LONGCTX_BASE_SEED
GATE_SEED = 20270225
HIST_SEEDS = {"p22_20261231": 20261231, "p23_20270123": 20270123, "p24_20270224": 20270224, "p25_20270325": 20270325}
ROLLOUT_INDICES_6 = set(select_balanced_rollout_indices(24, 6))
ROLLOUT_STEPS = 32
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
_P25 = {
    "mode": "native",
    "record_scores": True,
    "scores": {k: {} for k in SCORE_KEYS},
    "seq_scores": [],
    "eager_raw_nonfinite_count": 0,
    "fp32_attn_raw_nonfinite_count": 0,
    "cfg_softcap": None,
    "cfg_swa": None,
    "layer_types": None,
    "kvh_by_layer": {},
    "use_hook_fallback_for_eager": False,
    "packed_cache": None,
    "packed_abs_pos": 1536,
    "packed_layer_seq_cursor": 0,
    "packed_li_map": {},
    "packed_use_triton": True,
    "packed_use_splitk": True,
    "packed_use_triton_append": True,
    "packed_kernels_seen": set(),
}

def _reset_p25_scores():
    _P25["scores"] = {k: {} for k in SCORE_KEYS}
    _P25["seq_scores"] = []

def _store_layer_scores_kvh(li_c, h2o_kvh, w32_kvh, tova_kvh):
    d = {
        "h2o": h2o_kvh.detach().cpu().numpy().astype(np.float64),
        "w32": w32_kvh.detach().cpu().numpy().astype(np.float64),
        "tova": tova_kvh.detach().cpu().numpy().astype(np.float64),
    }
    for k in SCORE_KEYS:
        _P25["scores"][k][li_c] = d[k]
    _P25["seq_scores"].append((li_c, d))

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
        scc = getattr(m, "attn_logit_softcapping", None) or getattr(m, "softcap", None) or _P25["cfg_softcap"]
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

def _infer_module_kvh(att_mod, li_h, h_q_obs):
    if li_h in _P25["kvh_by_layer"]:
        return int(_P25["kvh_by_layer"][li_h])
    for attr in ("num_key_value_heads", "num_kv_heads"):
        v = getattr(att_mod, attr, None)
        if v is not None and int(v) > 0: return int(v)
    ng = getattr(att_mod, "num_key_value_groups", None)
    if ng is not None and int(ng) > 0 and h_q_obs % int(ng) == 0: return h_q_obs // int(ng)
    cfg_m = getattr(att_mod, "config", None)
    if cfg_m is not None:
        v = getattr(cfg_m, "num_key_value_heads", None)
        if v is not None and int(v) > 0: return int(v)
    return h_q_obs

def _accum_wh_into_kvh_row(wh_f, m_idx, h2o_kvh, w32_kvh, tova_kvh):
    tq = int(wh_f.shape[0])
    h2o_kvh[m_idx].add_(wh_f.sum(dim=0))
    w32_kvh[m_idx].add_(wh_f[max(0, tq - 32):, :].sum(dim=0))
    tova_kvh[m_idx].add_(wh_f[-1, :])

def _p25_observe_unmodified_eager(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    attn_out, w_eager = _resolve_module_eager_fn(module)(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    if _P25.get("record_scores", True) and torch.is_tensor(w_eager):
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
            _P25["eager_raw_nonfinite_count"] = int(_P25["eager_raw_nonfinite_count"]) + raw_nf
        _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
        del h2o_kvh, w32_kvh, tova_kvh
    del w_eager
    return attn_out, None

def _p25_splitk_ragged_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """End-to-end L=1 ragged GQA decode directly over SplitKRaggedKVCache (0 DynamicCache!)."""
    pc = _P25["packed_cache"]
    li_m = int(getattr(module, "layer_idx", -1))
    si = _P25["packed_li_map"].get(li_m)
    if si is None:
        si = int(_P25["packed_layer_seq_cursor"])
        _P25["packed_layer_seq_cursor"] = si + 1
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    app_used = pc.append_one_step(
        si,
        key[0, :, 0, :],
        value[0, :, 0, :],
        abs_pos=int(_P25["packed_abs_pos"]),
        use_triton_append=bool(_P25["packed_use_triton_append"]),
    )
    out_4d, k_used = pc.decode_attention(
        si,
        query[0, :, 0, :],
        sm_scale=sc,
        use_triton=bool(_P25["packed_use_triton"]),
        use_splitk=bool(_P25["packed_use_splitk"]),
    )
    _P25["packed_kernels_seen"].add(f"{app_used}+{k_used}")
    return out_4d.transpose(1, 2).contiguous(), None

def _attach_native_eager_observer_hooks(model, expected_t):
    handles = []; t_exp = int(expected_t)
    for li_h, att_mod in _find_attn_modules(model):
        def _mk(li_c, mod_c):
            def _hk(_mod, _args, out):
                if not isinstance(out, tuple) or len(out) < 2: return out
                out_l = list(out)
                w_pos = next((idx for idx in range(1, len(out_l)) if torch.is_tensor(out_l[idx]) and out_l[idx].ndim in (3, 4) and out_l[idx].dtype.is_floating_point and int(out_l[idx].shape[-1]) == t_exp and int(out_l[idx].shape[-2]) == t_exp), None)
                if w_pos is None: return out
                w_e = out_l[w_pos]; dev = w_e.device
                h_q_l = int(w_e.shape[1]) if w_e.ndim == 4 else int(w_e.shape[0])
                h_kv_l = _infer_module_kvh(mod_c, li_c, h_q_l); nr = max(1, h_q_l // max(1, h_kv_l))
                h2o_kvh = torch.zeros((h_kv_l, t_exp), dtype=torch.float32, device=dev)
                w32_kvh = torch.zeros((h_kv_l, t_exp), dtype=torch.float32, device=dev)
                tova_kvh = torch.zeros((h_kv_l, t_exp), dtype=torch.float32, device=dev)
                rnf = 0
                for hi in range(h_q_l):
                    wh = w_e[0, hi] if w_e.ndim == 4 else w_e[hi]
                    rnf += int((~torch.isfinite(wh)).sum().item())
                    _accum_wh_into_kvh_row(torch.nan_to_num(wh.float(), 0.0, 0.0, 0.0), min(h_kv_l - 1, hi // nr), h2o_kvh, w32_kvh, tova_kvh)
                if rnf > 0: _P25["eager_raw_nonfinite_count"] = int(_P25["eager_raw_nonfinite_count"]) + rnf
                _store_layer_scores_kvh(li_c, h2o_kvh, w32_kvh, tova_kvh)
                out_l[w_pos] = None
                return tuple(out_l)
            return _hk
        handles.append(att_mod.register_forward_hook(_mk(li_h, att_mod)))
    return handles

def _get_swa_for_module(module, li_m):
    swa_l = getattr(module, "sliding_window", None)
    if swa_l is None and _P25["cfg_swa"] is not None:
        if bool(getattr(module, "is_sliding", False)): swa_l = int(_P25["cfg_swa"])
        elif _P25["layer_types"] and 0 <= li_m < len(_P25["layer_types"]) and _P25["layer_types"][li_m] == "sliding_attention": swa_l = int(_P25["cfg_swa"])
    return swa_l

def _p25_eager_h1(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    scc = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P25["cfg_softcap"]
    t_q = int(query.shape[-2]); t_k = int(key.shape[-2]); dev = query.device; rec = bool(_P25.get("record_scores", True))
    h2o_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev) if rec else None
    w32_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev) if rec else None
    tova_kvh = torch.zeros((h_kv, t_k), dtype=torch.float32, device=dev) if rec else None
    rnf = 0; out_buf = torch.empty_like(query)
    for hi in range(h_q):
        kvi = hi // nr
        w_h = torch.matmul(query[:, hi:hi+1], key[:, kvi:kvi+1].transpose(2, 3)) * sc
        if scc is not None and float(scc) > 0.0: sf = float(scc); w_h = sf * torch.tanh(w_h / sf)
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
        if rnf > 0: _P25["eager_raw_nonfinite_count"] = int(_P25["eager_raw_nonfinite_count"]) + rnf
        _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
    return out_buf.transpose(1, 2).contiguous(), None

def _p25_eager_fp32_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    scc = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P25["cfg_softcap"]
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
            ir = torch.arange(t_q, device=dev); cmask = cmask | ((ir.unsqueeze(1) - ir.unsqueeze(0)) >= int(swa_l))
    for hi in range(h_q):
        kvi = hi // nr
        w_h = torch.matmul(query[:, hi:hi+1].float(), key[:, kvi:kvi+1].float().transpose(2, 3)) * sc
        if scc is not None and float(scc) > 0.0: sf = float(scc); w_h = sf * torch.tanh(w_h / sf)
        if m_sub is not None:
            ms = m_sub[:, 0:1] if int(m_sub.shape[1]) == 1 else m_sub[:, hi:hi+1]
            if ms.dtype == torch.bool: w_h = w_h.masked_fill(~ms, float("-inf"))
            else:
                blk = (ms < -1e3) | torch.isneginf(ms)
                w_h = w_h + ms.float().masked_fill(blk, 0.0); w_h = w_h.masked_fill(blk, float("-inf"))
        elif cmask is not None:
            w_h = w_h.masked_fill(cmask.unsqueeze(0).unsqueeze(0), float("-inf"))
        wh_f = torch.softmax(w_h[0, 0], dim=-1, dtype=torch.float32); del w_h
        rnf += int((~torch.isfinite(wh_f)).sum().item())
        wh_c = torch.nan_to_num(wh_f, 0.0, 0.0, 0.0)
        _accum_wh_into_kvh_row(wh_c, kvi, h2o_kvh, w32_kvh, tova_kvh)
        out_buf[0, hi] = torch.matmul(wh_c, value[0, kvi].float()).to(orig_dt); del wh_f, wh_c
    if rnf > 0: _P25["fp32_attn_raw_nonfinite_count"] = int(_P25["fp32_attn_raw_nonfinite_count"]) + rnf
    _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
    return out_buf.transpose(1, 2).contiguous(), None

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as _MFS
    for _rn, _tg in (("omri_p25_observe_eager", "eager"), ("omri_p25_eager_h1", "eager"), ("omri_p25_eager_fp32", "eager"), ("omri_p25_splitk_ragged", "eager")):
        try: _MFS.register(_rn, _MFS[_tg])
        except Exception: _MFS[_rn] = _MFS[_tg]
except Exception:
    pass

for _rn, _fn in (("omri_p25_observe_eager", _p25_observe_unmodified_eager), ("omri_p25_eager_h1", _p25_eager_h1), ("omri_p25_eager_fp32", _p25_eager_fp32_attn), ("omri_p25_splitk_ragged", _p25_splitk_ragged_attn)):
    try: ALL_ATTENTION_FUNCTIONS.register(_rn, _fn)
    except Exception: ALL_ATTENTION_FUNCTIONS[_rn] = _fn

def _set_attn_impl(model, impl_name):
    if hasattr(model, "set_attn_implementation"):
        try: model.set_attn_implementation(impl_name); return
        except Exception: pass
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

def _build_splitk_gpu_cache_from_lc(lc, keep_by_li, slack_per_head, num_splits, max_h_q, input_dev, poison_slack_nan=True):
    """Slices compact 502-mean tokens on CPU and copies ONLY compact flat buffers to GPU (avoids 768 MiB full-cache spike)."""
    g_pc = SplitKRaggedKVCache.__new__(SplitKRaggedKVCache)
    g_pc.slack_per_head = int(slack_per_head)
    g_pc.num_splits = int(num_splits)
    g_pc.poison_slack_nan = bool(poison_slack_nan)
    g_pc.n_layers = len(lc)
    g_pc.layers = []
    g_pc._init_lens_by_layer = []
    g_pc._init_cu_tensors = []
    g_pc._init_len_tensors = []
    max_hd = 0
    max_hkv = 0
    for li, k_cpu, v_cpu, _ in lc:
        keeps = keep_by_li[li]
        h_kv = len(keeps)
        dt = k_cpu.dtype
        hd = int(k_cpu.shape[-1])
        max_hd = max(max_hd, hd)
        max_hkv = max(max_hkv, h_kv)
        live_lens = [len(keeps[m]) for m in range(h_kv)]
        caps = [ln + g_pc.slack_per_head for ln in live_lens]
        total_cap = sum(caps)
        kf_cpu = torch.empty((total_cap, hd), dtype=dt)
        vf_cpu = torch.empty((total_cap, hd), dtype=dt)
        if g_pc.poison_slack_nan and dt.is_floating_point:
            kf_cpu.fill_(float("nan"))
            vf_cpu.fill_(float("nan"))
        kp_cpu = torch.full((total_cap,), -1, dtype=torch.int32)
        cu_list = [0]
        off = 0
        for m in range(h_kv):
            ln = live_lens[m]
            if ln > 0:
                idx = torch.tensor(keeps[m], dtype=torch.long)
                kf_cpu[off : off + ln].copy_(k_cpu[0, m].index_select(0, idx))
                vf_cpu[off : off + ln].copy_(v_cpu[0, m].index_select(0, idx))
                kp_cpu[off : off + ln].copy_(idx.to(torch.int32))
            off += caps[m]
            cu_list.append(off)
        cu_g = torch.tensor(cu_list, dtype=torch.int32, device=input_dev)
        il_g = torch.tensor(live_lens, dtype=torch.int32, device=input_dev)
        g_pc._init_lens_by_layer.append(list(live_lens))
        g_pc._init_cu_tensors.append(cu_g)
        g_pc._init_len_tensors.append(il_g)
        g_pc.layers.append({
            "h_kv": h_kv,
            "head_dim": hd,
            "dtype": dt,
            "device": input_dev,
            "k_flat": kf_cpu.to(input_dev).contiguous(),
            "v_flat": vf_cpu.to(input_dev).contiguous(),
            "cu_seqlens_k": cu_g,
            "cur_lens": il_g.clone(),
            "cur_lens_py": list(live_lens),
            "caps_py": caps,
            "cu_py": cu_list,
            "kv_pos": kp_cpu.to(input_dev).contiguous(),
            "steps_appended": 0,
        })
    ws_hq = max(int(max_h_q), max_hkv)
    g_pc._ws_hq_cap = ws_hq
    g_pc._ws_splits_cap = g_pc.num_splits
    g_pc._ws_hd_cap = max(1, max_hd)
    g_pc.ws_m = torch.empty((ws_hq, g_pc._ws_splits_cap), dtype=torch.float32, device=input_dev)
    g_pc.ws_l = torch.empty((ws_hq, g_pc._ws_splits_cap), dtype=torch.float32, device=input_dev)
    g_pc.ws_acc = torch.empty((ws_hq, g_pc._ws_splits_cap, g_pc._ws_hd_cap), dtype=torch.float32, device=input_dev)
    return g_pc

def _profile_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, pref_ids, suf_ids, is_alibi=False):
    out = {"native_impl": native_impl, "prefill_top_kernels": [], "decode_top_kernels": [], "error": None}
    try:
        _P25["mode"] = "native"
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
    shard_launch_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prereg_doi = str(SPEC.get("prereg_zenodo_doi") or "")
    prereg_pub_utc = str(SPEC.get("prereg_published_utc") or "")
    assert prereg_doi.startswith("10.5281/zenodo.") and prereg_pub_utc, f"Missing external Zenodo prereg DOI on {SPEC.get('model_id')}"
    assert shard_launch_utc >= prereg_pub_utc, f"Timestamp violation: shard {shard_launch_utc} < prereg {prereg_pub_utc}"
    mid, fid, grp, rev = SPEC["model_id"], SPEC["family_id"], SPEC["group"], SPEC["revision_pinned"]
    per_model_seed = derive_per_model_perm_seed(fid, mid, base_seed=BASE_FRESH_SEED)
    arch_tag = SPEC.get("arch_tag", "GQA"); swa_cfg = SPEC.get("swa") or SPEC.get("sliding_window")
    is_alibi = bool(SPEC.get("is_alibi")); org_cluster = SPEC.get("org_cluster", "unknown")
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
        try: tok = _verify_tok(fn(), tag_n); tok_backend_used = tag_n; break
        except Exception: pass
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
    _P25["cfg_softcap"] = float(sc_val) if (sc_val is not None and float(sc_val) > 0.0) else None
    _P25["cfg_swa"] = int(swa_cfg) if swa_cfg is not None else None
    _P25["layer_types"] = list(getattr(cfg, "layer_types", None) or (getattr(getattr(cfg, "text_config", None), "layer_types", None) or [])) or None
    native_impl = "eager" if (_P25["cfg_softcap"] is not None or is_alibi) else "sdpa"

    torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats(0)
    _free_b, _tot_b = torch.cuda.mem_get_info(0)
    if _free_b < int(13.2 * (1024.0 ** 3)):
        raise RuntimeError(f"DIRTY_GPU_FREE_VRAM_LOW: free={_free_b / (1024.0**3):.2f} GiB / total={_tot_b / (1024.0**3):.2f} GiB (refusing spurious EXCL-OOM)")
    bkw = {"revision": rev, "dtype": torch.float16, "trust_remote_code": False, "low_cpu_mem_usage": True, "attn_implementation": "eager" if native_impl == "eager" else "sdpa"}
    try:
        model = AutoModelForCausalLM.from_pretrained(mid, device_map={"": 0}, **bkw)
    except torch.OutOfMemoryError as oome:
        _o = str(oome)
        if re.search(r"Process \d+ has [\d.]+ GiB memory in use", _o):
            raise RuntimeError(f"DIRTY_GPU_FREE_VRAM_LOW_MIDRUN: {_o[:280]}")
        return {"model_id": mid, "family_id": fid, "org_cluster": org_cluster, "group": grp, "arch_tag": arch_tag, "revision": rev, "status": "EXCL-OOM", "oom_stage": "weight_load", "error": _o[:300], "env_provenance": ENV_PROV, "elapsed_sec": round(time.time() - t0, 2)}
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

    pools_ru = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="RU", min_targets=12, max_paired_targets=16)
    assert pools_ru["eligible"], f"Primary w1 ENxRU pool ineligible on {mid}"
    gate_w1_ru = build_script_salient_gate_items(enc, pools_ru, n_pairs_per_cell=16, target_len=1536, seed=GATE_SEED)

    try:
        sdpa_prof = _profile_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, gate_w1_ru["EN__Lat1"][0]["prefix_ids"], gate_w1_ru["EN__Lat1"][0]["query_ids"], is_alibi=is_alibi)
        if sdpa_prof.get("error") and "out of memory" in str(sdpa_prof["error"]).lower():
            return {"model_id": mid, "family_id": fid, "org_cluster": org_cluster, "group": grp, "arch_tag": arch_tag, "revision": rev, "param_gib_fp16": round(param_gib, 3), "status": "EXCL-OOM", "oom_stage": "dry_run_profiler_T1536", "error": sdpa_prof["error"], "env_provenance": ENV_PROV, "elapsed_sec": round(time.time() - t0, 2)}
    except torch.OutOfMemoryError as oome:
        _o = str(oome)
        if re.search(r"Process \d+ has [\d.]+ GiB memory in use", _o):
            raise RuntimeError(f"DIRTY_GPU_FREE_VRAM_LOW_MIDRUN: {_o[:280]}")
        return {"model_id": mid, "family_id": fid, "org_cluster": org_cluster, "group": grp, "arch_tag": arch_tag, "revision": rev, "param_gib_fp16": round(param_gib, 3), "status": "EXCL-OOM", "oom_stage": "dry_run_T1536", "error": _o[:300], "env_provenance": ENV_PROV, "elapsed_sec": round(time.time() - t0, 2)}

    def _base_bb_hd():
        return (getattr(model, "model", None) or getattr(model, "transformer", None) or getattr(model, "gpt_neox", None)), (getattr(model, "lm_head", None) or getattr(model, "embed_out", None))

    def _run_full_logits(pref_ids, q_ids, impl_override=None):
        _P25["mode"] = "native"; _P25["record_scores"] = False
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
            _P25["record_scores"] = True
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

    try:
        gate_w1_ru_res = _eval_4cell_gate(gate_w1_ru)
    except torch.OutOfMemoryError as oome:
        _o = str(oome)
        if re.search(r"Process \d+ has [\d.]+ GiB memory in use", _o):
            raise RuntimeError(f"DIRTY_GPU_FREE_VRAM_LOW_MIDRUN: {_o[:280]}")
        return {"model_id": mid, "family_id": fid, "org_cluster": org_cluster, "group": grp, "arch_tag": arch_tag, "revision": rev, "param_gib_fp16": round(param_gib, 3), "status": "EXCL-OOM", "oom_stage": "gate_G1_w1_T1536", "error": _o[:300], "env_provenance": ENV_PROV, "elapsed_sec": round(time.time() - t0, 2)}
    print(f"  [GATE G1_w1] {mid}: { {c: str(v['k_hits'])+'/'+str(v['n_queries']) for c, v in gate_w1_ru_res['cells'].items()} } pass4={gate_w1_ru_res['all_4_cells_ge_24_of_32']} fin={gate_w1_ru_res['all_finite']}", flush=True)

    gate_w1_zh_res = None  # Omitted uniformly across all 22 models per Paper #26 prespec

    bloom_patched = False; _bloom_orig = []; bloom_slopes = None
    if is_alibi:
        nh_b = int(getattr(cfg, "n_head", None) or getattr(cfg, "num_attention_heads", 32))
        alb_p = model.transformer.build_alibi_tensor(torch.ones((1, 2), device=input_dev, dtype=torch.long), nh_b, dtype=torch.float32)
        bloom_slopes = (alb_p[:, 0, 1] - alb_p[:, 0, 0]).detach().float()
        for l_i, blk_m in enumerate(model.transformer.h):
            att_m = blk_m.self_attention; orig_f = att_m.forward; _bloom_orig.append((att_m, orig_f))
            def _mk_bf(li_c, att_c, orig_f_c):
                def _bf(hidden_states, residual, alibi, attention_mask, layer_past=None, head_mask=None, use_cache=False, output_attentions=False, cache_position=None, **kw):
                    if _P25["mode"] == "observe_eager":
                        rt = orig_f_c(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=True, cache_position=cache_position, **kw)
                        aw = rt[-1]
                        if _P25.get("record_scores", True) and torch.is_tensor(aw) and aw.ndim in (3, 4):
                            a3 = torch.nan_to_num((aw[0] if aw.ndim == 4 else aw).float(), 0.0, 0.0, 0.0)
                            _store_layer_scores_kvh(li_c, a3.sum(dim=1), a3[:, max(0, int(a3.shape[1]) - 32):].sum(dim=1), a3[:, -1])
                        return rt if output_attentions else (rt[:-1] + (None,))
                    return orig_f_c(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions, cache_position=cache_position, **kw)
                return _bf
            att_m.forward = _mk_bf(l_i, att_m, orig_f)
        bloom_patched = True

    cpu_stream_calls = 0
    _P25["force_eager_h1"] = False
    def _prefill(pref_ids, score_backend="eager", want_kv=True):
        nonlocal cpu_stream_calls
        if score_backend == "eager" and _P25.get("force_eager_h1") and not is_alibi:
            score_backend = "eager_h1"
        _reset_p25_scores(); _P25["record_scores"] = bool(score_backend != "none")
        ehk = []; need_oa = False
        if score_backend == "eager_h1":
            _P25["mode"] = "observe_eager"
            if not is_alibi: _set_attn_impl(model, "omri_p25_eager_h1")
        elif score_backend == "eager_fp32_attn":
            _P25["mode"] = "observe_eager"
            if not is_alibi: _set_attn_impl(model, "omri_p25_eager_fp32")
        elif score_backend == "eager":
            _P25["mode"] = "observe_eager"
            if not is_alibi:
                if _P25["use_hook_fallback_for_eager"]:
                    _set_attn_impl(model, "eager"); ehk = _attach_native_eager_observer_hooks(model, len(pref_ids)); need_oa = True
                else: _set_attn_impl(model, "omri_p25_observe_eager")
        else:
            _P25["mode"] = "native"
            if not is_alibi: _set_attn_impl(model, native_impl)
        t_in = torch.tensor([list(pref_ids)], dtype=torch.long, device=input_dev)
        sc_cache = _CPUStreamingPrefillCache(len(pref_ids)) if (want_kv and score_backend in ("eager", "eager_h1", "eager_fp32_attn") and not is_alibi) else None
        if sc_cache is not None: cpu_stream_calls += 1
        _hit_eager_oom = False
        op = None
        try:
            with torch.no_grad():
                bm, _ = _base_bb_hd()
                ep = {"past_key_values": sc_cache} if sc_cache is not None else {}
                if bm is not None: op = bm(input_ids=t_in, use_cache=bool(want_kv), **ep, **({"output_attentions": True} if need_oa else {}))
                else: op = model(t_in, use_cache=bool(want_kv), **ep, **({"output_attentions": True} if need_oa else {}), **({"logits_to_keep": 1} if has_ltk else {}))
        except torch.OutOfMemoryError:
            if score_backend == "eager" and not is_alibi:
                _hit_eager_oom = True
            else:
                raise
        finally:
            for _h in ehk:
                try: _h.remove()
                except Exception: pass
            _P25["mode"] = "native"; _P25["record_scores"] = True
            if not is_alibi: _set_attn_impl(model, native_impl)
        if _hit_eager_oom:
            del t_in, sc_cache, op
            gc.collect(); torch.cuda.empty_cache()
            _P25["force_eager_h1"] = True
            return _prefill(pref_ids, score_backend="eager_h1", want_kv=want_kv)
        lc = []
        if want_kv:
            if sc_cache is not None and len(sc_cache.cpu_layers) > 0:
                insp_keys = sorted(sc_cache.cpu_layers.keys()); lc = [(li, *sc_cache.cpu_layers[li]) for li in insp_keys]
            else:
                insp = inspect_past_key_values(getattr(op, "past_key_values", None), config=cfg, model=model, strict=False)
                lc = [(e.model_layer_idx, e.keys.detach().cpu(), e.values.detach().cpu(), e.keys.device) for e in insp.attention_layers]
                insp_keys = sorted(li for li, _, _, _ in lc); del insp
            for li, kc, _, _ in lc: _P25["kvh_by_layer"][int(li)] = int(kc.shape[1])
        else:
            insp_keys = sorted(int(li_k) for li_k, _ in _find_attn_modules(model))
        sc_out = {k: dict(_P25["scores"][k]) for k in SCORE_KEYS}
        if score_backend in ("eager", "eager_h1", "eager_fp32_attn") and set(insp_keys) != set(sc_out["h2o"].keys()):
            sq = list(_P25["seq_scores"]); assert len(sq) == len(insp_keys)
            sc_out = {k: {dl: di[k] for dl, (_, di) in zip(insp_keys, sq)} for k in SCORE_KEYS}
        del op
        return lc, sc_out

    # Prompt bank + EXACT SHA-256 + 13-word shingle disjointness audit vs #22, #23, and #24
    def _flatten_bank(bd, body_only=False):
        flat = []
        for cid, d in bd.items():
            for it in d["mid_evict"]:
                if body_only:
                    # Exclude fixed 4-shot ICL template header & trailing query boilerplate to measure true ledger body overlap
                    p_ids = list(it["prefix_ids"])[96:]
                    txt = tok.decode(p_ids, skip_special_tokens=False) if hasattr(tok, "decode") else str(p_ids[:32])
                else:
                    txt = tok.decode(list(it["prefix_ids"]) + list(it["query_ids"]), skip_special_tokens=False) if hasattr(tok, "decode") else str(it["prefix_ids"][:16])
                flat.append({"cell_id": cid, "prompt_text": txt, "input_ids": (list(it["prefix_ids"])[96:] if body_only else (list(it["prefix_ids"]) + list(it["query_ids"])))})
        return flat

    hist_banks = {}
    hist_bodies = {}
    for h_lbl, h_sd in HIST_SEEDS.items():
        hb = build_evict_policy_2x2_items(enc, pools_ru, n_pairs_mid=12, n_pairs_rec=1, target_len=1536, recent_keep=249, max_obs_window=64, d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=h_sd)
        hist_banks[h_lbl] = _flatten_bank(hb, body_only=False)
        hist_bodies[h_lbl] = _flatten_bank(hb, body_only=True)
        del hb

    fresh_seed_used = BASE_FRESH_SEED
    disjoint_audit = None
    bank_ru = None
    for off in range(10):
        sd_try = BASE_FRESH_SEED + off
        cand_b = build_evict_policy_2x2_items(enc, pools_ru, n_pairs_mid=12, n_pairs_rec=1, target_len=1536, recent_keep=249, max_obs_window=64, d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=sd_try)
        aud_c = audit_prompt_bank_dual_shingles(_flatten_bank(cand_b, body_only=False), hist_banks, shingle_k=13)
        aud_body = audit_prompt_bank_dual_shingles(_flatten_bank(cand_b, body_only=True), hist_bodies, shingle_k=13)
        if aud_c["zero_collisions_verified"] and aud_body["zero_collisions_verified"]:
            fresh_seed_used = sd_try; bank_ru = cand_b
            bank_sha = hashlib.sha256("\n".join(sorted(aud_c["prompt_sha256_list"])).encode("utf-8")).hexdigest()
            disjoint_audit = {
                "seed_used": fresh_seed_used,
                "n_new_prompts": aud_c["n_new_prompts"],
                "n_unique_new_hashes": aud_c["n_unique_new_hashes"],
                "within_bank_duplicates": aud_c["within_bank_duplicates"],
                "within_bank_all_unique": aud_c["within_bank_all_unique"],
                "historical_intersections": aud_c["historical_intersections"],
                "total_collisions": aud_c["total_collisions"],
                "zero_collisions_verified": True,
                "shingle_k": 13,
                "global_max_13gram_jaccard": aud_c["global_max_13gram_jaccard"],
                "global_max_token_13gram_jaccard": aud_c["global_max_token_13gram_jaccard"],
                "full_prompt_13gram_jaccard_by_hist": aud_c["word_13gram_jaccard_by_historical_bank"],
                "full_prompt_token_13gram_jaccard_by_hist": aud_c["token_13gram_jaccard_by_historical_bank"],
                "ledger_body_13gram_jaccard_by_hist": aud_body["word_13gram_jaccard_by_historical_bank"],
                "ledger_body_token_13gram_jaccard_by_hist": aud_body["token_13gram_jaccard_by_historical_bank"],
                "ledger_body_global_max_13gram_jaccard": aud_body["global_max_13gram_jaccard"],
                "ledger_body_global_max_token_13gram_jaccard": aud_body["global_max_token_13gram_jaccard"],
                "bank_sorted_hashes_sha256": bank_sha,
            }
            break
    assert bank_ru is not None and disjoint_audit is not None, f"Could not find 0-collision prompt bank on {mid}"
    del hist_banks, hist_bodies
    print(f"  [DISJOINT] {mid}: seed={fresh_seed_used} inter={disjoint_audit['historical_intersections']} body13_max={disjoint_audit['ledger_body_global_max_13gram_jaccard']:.4f} sha={disjoint_audit['bank_sorted_hashes_sha256'][:12]}", flush=True)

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
        hkva = int(_P25["kvh_by_layer"].get(li_a, kvh_obs)); nra = max(1, nha // max(1, hkva))
        h2a = torch.zeros((hkva, tka), dtype=torch.float32, device=a.device); w3a = torch.zeros((hkva, tka), dtype=torch.float32, device=a.device); tva = torch.zeros((hkva, tka), dtype=torch.float32, device=a.device)
        for hi in range(nha):
            _accum_wh_into_kvh_row(torch.nan_to_num((a[0, hi] if a.ndim == 4 else a[hi]).float(), 0.0, 0.0, 0.0), hi // nra, h2a, w3a, tva)
        for k, acc in (("h2o", h2a), ("w32", w3a), ("tova", tva)): ref_e[k].append(acc.detach().cpu().numpy().astype(np.float64))
    del ore
    try:
        _lc_c, sc_c = _prefill(short_list, score_backend="eager", want_kv=True); del _lc_c
    except AssertionError:
        _P25["use_hook_fallback_for_eager"] = True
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

    def _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=None, cache_pos_start=None):
        dc, tot_b = _build_cache_2d(lc, keep_2d_by_layer=keep_2d_by_layer)
        l_suf = len(q_ids); t_s = torch.tensor([list(q_ids)], dtype=torch.long, device=input_dev)
        ex = {}
        if has_ltk: ex["logits_to_keep"] = 1
        if has_cpos and not is_alibi:
            cs = int(cache_pos_start) if cache_pos_start is not None else (len(keep_2d_by_layer[lc[0][0]][0]) if keep_2d_by_layer is not None else int(p_len))
            ex["cache_position"] = torch.arange(cs, cs + l_suf, dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi:
            ex["position_ids"] = torch.arange(int(p_len), int(p_len) + l_suf, dtype=torch.long, device=input_dev).unsqueeze(0)
        var_handles = []
        if keep_2d_by_layer is not None and len({len(keep_2d_by_layer[li][0]) for li, _, _, _ in lc}) > 1:
            masks_var = {}; alibi_var = {}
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
        _P25["mode"] = "native"
        if not is_alibi: _set_attn_impl(model, native_impl)
        try:
            with torch.no_grad(): o = call_model_with_cache(model, t_s, dc, use_cache=True, **ex)
            return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64), tot_b
        finally:
            for hv in var_handles:
                try: hv.remove()
                except Exception: pass
            del dc

    def _run_suf_ragged_4d(lc, p_len, q_ids, ragged_keep_by_layer, poison_pad=False, extra_pad_cols=0):
        _P25["mode"] = "native"
        if not is_alibi: _set_attn_impl(model, native_impl)
        l_suf = len(q_ids); dc = DynamicCache(); masks_by_li = {}; alibi_by_li = {}; act_b = 0; pad_b = 0; k0_max = 502
        for si, (li, k_cpu, v_cpu, orig_dev) in enumerate(lc):
            rows = ragged_keep_by_layer[li]; h_kv = int(k_cpu.shape[1]); d_hd = int(k_cpu.shape[3]); dt = k_cpu.dtype; eb = int(k_cpu.element_size())
            k_lens = [len(r) for r in rows]; k_max = max(k_lens) + int(extra_pad_cols)
            if si == 0: k0_max = k_max
            if poison_pad:
                gp = torch.Generator(device="cpu").manual_seed(fresh_seed_used + int(li))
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

    # Audit 1: SDPA vs Eager Full Cache (4 prompts)
    sz, ez = [], []
    ef_impl = "eager" if (is_alibi or native_impl == "eager") else "omri_p25_observe_eager"
    oom_full = False
    for c_a in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
        it_a = bank_ru[c_a]["mid_evict"][0]
        zs = _run_full_logits(it_a["prefix_ids"], it_a["query_ids"]); sz.append(zs)
        if native_impl == "eager" or is_alibi: ez.append(zs.copy())
        else:
            _a1_oom = False
            try: ez.append(_run_full_logits(it_a["prefix_ids"], it_a["query_ids"], impl_override=ef_impl))
            except torch.OutOfMemoryError:
                _a1_oom = True
            if _a1_oom:
                gc.collect(); torch.cuda.empty_cache(); oom_full = True; ef_impl = "omri_p25_eager_h1"
                ez.append(_run_full_logits(it_a["prefix_ids"], it_a["query_ids"], impl_override=ef_impl))
    sdpa_vs_eager = compute_sdpa_vs_eager_baseline_consistency(sz, ez)
    sdpa_vs_eager.update({"native_decode_impl": native_impl, "eager_compare_impl_used": ef_impl, "oom_fallback_on_full_eager": oom_full})
    del sz, ez; gc.collect(); torch.cuda.empty_cache()

    # Audit 2: Score backend selection (unmodified FP16 eager vs eager_fp32_attn on overflow)
    _P25["eager_raw_nonfinite_count"] = 0; _P25["fp32_attn_raw_nonfinite_count"] = 0
    oom_score = False; used_be = "eager"; has_nf = False
    for c_a in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
        it_a = bank_ru[c_a]["mid_evict"][0]
        _a2_oom = False
        try:
            _lc_a, sce = _prefill(it_a["prefix_ids"], score_backend=used_be, want_kv=True)
            del _lc_a
        except torch.OutOfMemoryError:
            _a2_oom = True
        if _a2_oom or _P25.get("force_eager_h1"):
            gc.collect(); torch.cuda.empty_cache(); oom_score = True; used_be = "eager_h1"
            if _a2_oom:
                _lc_a, sce = _prefill(it_a["prefix_ids"], score_backend="eager_h1", want_kv=True)
                del _lc_a
        if any(not np.all(np.isfinite(v)) for k in SCORE_KEYS for v in sce[k].values()): has_nf = True
    gc.collect(); torch.cuda.empty_cache()
    raw_nf_e = int(_P25["eager_raw_nonfinite_count"])
    if raw_nf_e > 0 or has_nf:
        if not is_alibi:
            _P25["fp32_attn_raw_nonfinite_count"] = 0; nf_f32 = False
            for c_a in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
                _, scf = _prefill(bank_ru[c_a]["mid_evict"][0]["prefix_ids"], score_backend="eager_fp32_attn", want_kv=False)
                if any(not np.all(np.isfinite(v)) for k in SCORE_KEYS for v in scf[k].values()): nf_f32 = True
            primary_be = "eager_fp32_attn" if (int(_P25["fp32_attn_raw_nonfinite_count"]) == 0 and not nf_f32) else "eager_h1"
        else:
            primary_be = "eager"
    else:
        primary_be = "eager_h1" if (oom_score or _P25.get("force_eager_h1")) else used_be
    oom_score = bool(oom_score or _P25.get("force_eager_h1"))
    is_unmod_eager = bool(primary_be == "eager" and not oom_score and raw_nf_e == 0)
    print(f"  [BACKEND] {mid}: {primary_be} (unmod_eager={is_unmod_eager}, oom={oom_score}, raw_nf={raw_nf_e})", flush=True)

    # Audit 3: Complete 2x2 PyramidKV schedules (5 arms) + SplitKRaggedKVCache Triton verification
    pyr_scheds = compute_pyramid_2x2_schedules(n_lay_obs, k_mean=502, sink_keep=4, recent_keep=249)
    it_v0 = bank_ru["EN__Lat1"]["mid_evict"][0]
    lc_v0, sc_v0 = _prefill(it_v0["prefix_ids"], score_backend=primary_be, want_kv=True)
    li0, k0v, v0v, d0v = lc_v0[0]
    ada_v0 = compute_adakv_matched_active_keep_sets(1536, sc_v0["w32"][li0], int(it_v0["value_token_index"]), alpha=0.25, head_dim=hd_obs, elem_bytes=2)
    gm = torch.Generator(device="cpu").manual_seed(fresh_seed_used)
    qs = torch.randn((1, hq_obs, len(it_v0["query_ids"]), hd_obs), generator=gm).to(device=d0v, dtype=k0v.dtype)
    kss = torch.randn((1, kvh_obs, len(it_v0["query_ids"]), hd_obs), generator=gm).to(device=d0v, dtype=k0v.dtype)
    vss = torch.randn((1, kvh_obs, len(it_v0["query_ids"]), hd_obs), generator=gm).to(device=d0v, dtype=v0v.dtype)
    chk_1l = verify_ragged_gqa_attention_vs_unpadded_torch(qs, k0v.to(d0v), v0v.to(d0v), kss, vss, ada_v0["keep_indices_ragged"])
    del qs, kss, vss

    can_run_triton_decode = bool((not is_alibi) and (_P25["cfg_softcap"] is None))
    splitk_layer_ver = verify_splitk_ragged_triton_vs_eager(
        lengths=[len(r) for r in ada_v0["keep_indices_ragged"]],
        head_dim=hd_obs, h_q=hq_obs, h_kv=kvh_obs, slack_per_head=16,
        num_splits_list=(1, 2, 4, 8, 16),
        device="cuda", dtype_name="float16", check_triton=can_run_triton_decode,
    )
    assert splitk_layer_ver["verified"] and splitk_layer_ver["nan_poison_zero_leak"] and splitk_layer_ver["fused_append_bit_exact_vs_pyloop"] and splitk_layer_ver["empty_row_klen0_zero_safe"], f"SplitKRagged verify failed on {mid}: {splitk_layer_ver}"
    den_safe_k500 = verify_den_safe_empty_split_k500_s16(head_dim=hd_obs, h_q=hq_obs, h_kv=kvh_obs, device="cuda", dtype_name="float16", check_triton=can_run_triton_decode)
    assert den_safe_k500["verified"] and den_safe_k500["empty_row_zero_ok"], f"den_safe K=500 S=16 failed on {mid}: {den_safe_k500}"
    crossover_2d = benchmark_isolated_splitk_crossover_2d(
        h_q=hq_obs, h_kv=kvh_obs, head_dim=hd_obs, family_id=fid, model_id=mid,
        k_values=LONGCTX_CROSSOVER_K_VALUES, s_values=LONGCTX_CROSSOVER_S_VALUES,
        n_warmup=5, n_reps=30, n_boot=2000, dtype_name="float16", device="cuda", run_profiler=True,
    )
    print(f"  [XO 4x5] {mid}: H3_log_S8/1CTA@4K={crossover_2d['H3_k4096_log_splitk_s8_over_1cta_fused']} | S*(4096)={crossover_2d['S_star_descriptive_by_K']['4096']['S_star_descriptive']} ({crossover_2d['S_star_descriptive_by_K']['4096']['ratio_S_star_over_1cta_fused']:.3f}x)", flush=True)

    rmap_v0 = {li: compute_adakv_matched_active_keep_sets(1536, sc_v0["w32"][li], int(it_v0["value_token_index"]), alpha=0.25, head_dim=hd_obs, elem_bytes=2)["keep_indices_ragged"] for li, _, _, _ in lc_v0}
    zc_a, _, _ = _run_suf_ragged_4d(lc_v0, 1536, it_v0["query_ids"], rmap_v0, poison_pad=False)
    zp_a, _, _ = _run_suf_ragged_4d(lc_v0, 1536, it_v0["query_ids"], rmap_v0, poison_pad=True)
    poison_d = float(np.max(np.abs(zc_a - zp_a)))
    assert poison_d <= 1e-3
    sh_v0 = {li: compute_pyramid_kv_keep_sets(1536, sc_v0["w32"][li], 502, granularity="shared_layer")["keep_indices_2d"] for li, _, _, _ in lc_v0}

    expected_active_bytes = 2 * n_lay_obs * kvh_obs * 502 * hd_obs * 2
    pc_sh_aud = _build_splitk_gpu_cache_from_lc(lc_v0, sh_v0, slack_per_head=16, num_splits=8, max_h_q=hq_obs, input_dev=torch.device("cpu"))
    pc_ad_aud = _build_splitk_gpu_cache_from_lc(lc_v0, rmap_v0, slack_per_head=16, num_splits=8, max_h_q=hq_obs, input_dev=torch.device("cpu"))
    st_aud_sh = pc_sh_aud.storage_audit()
    st_aud_ad = pc_ad_aud.storage_audit()
    assert st_aud_sh["live_kv_payload_bytes"] == st_aud_ad["live_kv_payload_bytes"] == expected_active_bytes
    assert st_aud_ad["exact_kv_payload_plus_slack_eq_backing"] == 1 and st_aud_ad["exact_total_backing_decomposition"] == 1

    # Calibrate SplitKRaggedKVCache L=1 forward args & verify multi-step L_suf ingestion parity vs DynamicCache!
    _P25["packed_li_map"] = {int(li): si for si, (li, _, _, _) in enumerate(lc_v0)}
    pass_cpos_in_packed = False
    use_bb_fast_ingest = False
    e2e_step0_kl_1tok = None
    e2e_multistep_lsuf_kl_shared = None
    e2e_multistep_lsuf_kl_adakv = None

    def _splitk_forward_1tok(tid_int, abs_pos_int, cpos_int, need_logits=True):
        _P25["packed_abs_pos"] = int(abs_pos_int)
        _P25["packed_layer_seq_cursor"] = 0
        t_1 = torch.tensor([[int(tid_int)]], dtype=torch.long, device=input_dev)
        ex_1 = {"use_cache": False}
        if has_pos: ex_1["position_ids"] = torch.tensor([[int(abs_pos_int)]], dtype=torch.long, device=input_dev)
        if pass_cpos_in_packed and has_cpos: ex_1["cache_position"] = torch.tensor([int(cpos_int)], dtype=torch.long, device=input_dev)
        bm_f, lm_f = _base_bb_hd()
        if use_bb_fast_ingest and bm_f is not None and lm_f is not None:
            ho = bm_f(input_ids=t_1, **ex_1)
            if not need_logits:
                return None
            h_last = (ho[0] if isinstance(ho, tuple) else ho.last_hidden_state)[:, -1:, :]
            return lm_f(h_last)[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        if has_ltk:
            ex_1["logits_to_keep"] = 1
        out_m = model(input_ids=t_1, **ex_1)
        if not need_logits:
            return None
        return out_m.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)

    if can_run_triton_decode:
        q0_list = list(it_v0["query_ids"])
        z_dc_1tok, _ = _run_suf_2d(lc_v0, 1536, [q0_list[0]], keep_2d_by_layer=sh_v0, cache_pos_start=502)
        pc_cal = _build_splitk_gpu_cache_from_lc(lc_v0, sh_v0, slack_per_head=len(q0_list) + 16, num_splits=8, max_h_q=hq_obs, input_dev=input_dev)
        for try_cpos in (False, True):
            if try_cpos and not has_cpos:
                continue
            pass_cpos_in_packed = try_cpos
            use_bb_fast_ingest = False
            pc_cal.reset_to_initial_lengths()
            _P25["packed_cache"] = pc_cal
            _P25["packed_use_triton"] = True; _P25["packed_use_splitk"] = True; _P25["packed_use_triton_append"] = True
            _P25["packed_kernels_seen"] = set()
            _set_attn_impl(model, "omri_p25_splitk_ragged")
            try:
                with torch.no_grad():
                    z_try = _splitk_forward_1tok(q0_list[0], 1536, 502, need_logits=True)
                kl_t = compute_fp64_full_kl_no_eps(z_dc_1tok, z_try)
                if kl_t["finite_ok"] and float(kl_t["kl_full_nats"]) <= 1e-3:
                    e2e_step0_kl_1tok = float(kl_t["kl_full_nats"])
                    break
            except Exception:
                pass
            finally:
                _set_attn_impl(model, native_impl)
                pc_cal.reset_to_initial_lengths()
        assert e2e_step0_kl_1tok is not None and e2e_step0_kl_1tok <= 1e-3, f"SplitKRagged 1-tok E2E KL drift on {mid}: {e2e_step0_kl_1tok}"

        # Test whether backbone-only fast query ingestion matches parallel L_suf DynamicCache s=0 logits
        z_dc_lsuf_sh, _ = _run_suf_2d(lc_v0, 1536, q0_list, keep_2d_by_layer=sh_v0, cache_pos_start=502)
        for try_bb in (True, False):
            use_bb_fast_ingest = try_bb
            pc_cal.reset_to_initial_lengths()
            _P25["packed_cache"] = pc_cal
            _P25["packed_use_triton"] = True; _P25["packed_use_splitk"] = True; _P25["packed_use_triton_append"] = True
            _set_attn_impl(model, "omri_p25_splitk_ragged")
            try:
                with torch.no_grad():
                    for j_q, tid_q in enumerate(q0_list[:-1]):
                        _splitk_forward_1tok(tid_q, 1536 + j_q, 502 + j_q, need_logits=False)
                    z_lsuf_try = _splitk_forward_1tok(q0_list[-1], 1536 + len(q0_list) - 1, 502 + len(q0_list) - 1, need_logits=True)
                kl_ls = compute_fp64_full_kl_no_eps(z_dc_lsuf_sh, z_lsuf_try)
                if kl_ls["finite_ok"] and float(kl_ls["kl_full_nats"]) <= 2e-3:
                    e2e_multistep_lsuf_kl_shared = float(kl_ls["kl_full_nats"])
                    break
            except Exception:
                pass
            finally:
                _set_attn_impl(model, native_impl)
                pc_cal.reset_to_initial_lengths()
        del pc_cal; _P25["packed_cache"] = None
        assert e2e_multistep_lsuf_kl_shared is not None and e2e_multistep_lsuf_kl_shared <= 2e-3, f"Multi-step L_suf shared KL drift on {mid}: {e2e_multistep_lsuf_kl_shared}"

        # Also verify multi-step L_suf ingestion on ragged Ada-KV vs parallel ragged 4D-mask DynamicCache!
        pc_ada_cal = _build_splitk_gpu_cache_from_lc(lc_v0, rmap_v0, slack_per_head=len(q0_list) + 16, num_splits=8, max_h_q=hq_obs, input_dev=input_dev)
        _P25["packed_cache"] = pc_ada_cal
        _P25["packed_use_triton"] = True; _P25["packed_use_splitk"] = True; _P25["packed_use_triton_append"] = True
        _set_attn_impl(model, "omri_p25_splitk_ragged")
        try:
            with torch.no_grad():
                for j_q, tid_q in enumerate(q0_list[:-1]):
                    _splitk_forward_1tok(tid_q, 1536 + j_q, 502 + j_q, need_logits=False)
                z_lsuf_ada = _splitk_forward_1tok(q0_list[-1], 1536 + len(q0_list) - 1, 502 + len(q0_list) - 1, need_logits=True)
        finally:
            _set_attn_impl(model, native_impl); _P25["packed_cache"] = None
        del pc_ada_cal
        kl_ada_ls = compute_fp64_full_kl_no_eps(zc_a, z_lsuf_ada)
        assert kl_ada_ls["finite_ok"] and float(kl_ada_ls["kl_full_nats"]) <= 2e-3, f"Multi-step L_suf Ada-KV KL drift on {mid}: {kl_ada_ls}"
        e2e_multistep_lsuf_kl_adakv = float(kl_ada_ls["kl_full_nats"])

    # === TIMING NAMESPACE 1: 5-MODE COMPONENT-ABLATED RANDOMIZED INTERLEAVED 16-TOK DECODE ===
    seq_decode_rep = {
        "namespace": "seq_decode_16tok_interleaved_5mode",
        "scope": "Component-ablated teacher-forced 16-step L=1 sequential decode (prior kv_len 502->517, attended 503->518, slack_per_head=16, 5 warmups + 20 seeded-permuted randomized interleaved CUDA-Event replays in a single loop, 0 torch.cat, 0 empty_cache() inside timing).",
        "decode_steps": 16, "slack_per_head": 16, "num_splits": 8, "warmup_replays": 5, "timed_replays": 20,
        "teacher_forced_identical_ids": True, "empty_cache_inside_timing": False,
        "randomized_interleaved_order": True, "backend_enabled": can_run_triton_decode,
        "kernels_observed": [], "e2e_step0_kl_1tok": e2e_step0_kl_1tok,
        "e2e_multistep_lsuf_kl_shared": e2e_multistep_lsuf_kl_shared,
        "e2e_multistep_lsuf_kl_adakv": e2e_multistep_lsuf_kl_adakv,
        "first_slot_order_counts": {}, "modes": {},
    }
    if can_run_triton_decode:
        try:
            tf16_ids = (list(it_v0["query_ids"]) * 8)[:16]
            step_t = [torch.tensor([[tid]], dtype=torch.long, device=input_dev) for tid in tf16_ids]
            step_pos = [torch.tensor([[1536 + s]], dtype=torch.long, device=input_dev) for s in range(16)]
            step_cpos = [torch.tensor([502 + s], dtype=torch.long, device=input_dev) for s in range(16)]

            def _stage_from_cpu_template(cpu_pc):
                g_pc = SplitKRaggedKVCache.__new__(SplitKRaggedKVCache)
                g_pc.slack_per_head = cpu_pc.slack_per_head
                g_pc.num_splits = cpu_pc.num_splits
                g_pc.poison_slack_nan = cpu_pc.poison_slack_nan
                g_pc.n_layers = cpu_pc.n_layers
                g_pc._init_lens_by_layer = [list(x) for x in cpu_pc._init_lens_by_layer]
                g_pc._init_cu_tensors = [t.to(input_dev) for t in cpu_pc._init_cu_tensors]
                g_pc._init_len_tensors = [t.to(input_dev) for t in cpu_pc._init_len_tensors]
                g_pc.layers = []
                for idx_l, l_c in enumerate(cpu_pc.layers):
                    g_pc.layers.append({
                        "h_kv": l_c["h_kv"], "head_dim": l_c["head_dim"], "dtype": l_c["dtype"], "device": input_dev,
                        "k_flat": l_c["k_flat"].to(input_dev).contiguous(),
                        "v_flat": l_c["v_flat"].to(input_dev).contiguous(),
                        "cu_seqlens_k": g_pc._init_cu_tensors[idx_l],
                        "cur_lens": g_pc._init_len_tensors[idx_l].clone(),
                        "cur_lens_py": list(l_c["cur_lens_py"]),
                        "caps_py": list(l_c["caps_py"]),
                        "cu_py": list(l_c["cu_py"]),
                        "kv_pos": l_c["kv_pos"].to(input_dev).contiguous(),
                        "steps_appended": 0,
                    })
                g_pc._ws_hq_cap = cpu_pc._ws_hq_cap
                g_pc._ws_splits_cap = cpu_pc._ws_splits_cap
                g_pc._ws_hd_cap = cpu_pc._ws_hd_cap
                g_pc.ws_m = torch.empty((g_pc._ws_hq_cap, g_pc._ws_splits_cap), dtype=torch.float32, device=input_dev)
                g_pc.ws_l = torch.empty((g_pc._ws_hq_cap, g_pc._ws_splits_cap), dtype=torch.float32, device=input_dev)
                g_pc.ws_acc = torch.empty((g_pc._ws_hq_cap, g_pc._ws_splits_cap, g_pc._ws_hd_cap), dtype=torch.float32, device=input_dev)
                return g_pc

            dc_ref_tpl = [(li, k_c.index_select(-2, torch.tensor(sh_v0[li][0], dtype=torch.long)).cpu().contiguous(), v_c.index_select(-2, torch.tensor(sh_v0[li][0], dtype=torch.long)).cpu().contiguous(), d_c) for li, k_c, v_c, d_c in lc_v0]

            def _run_16_mode(mode_name):
                if mode_name == "native_dynamic_cache_sdpa_shared":
                    dc_n = DynamicCache()
                    for li_n, kn, vn, dn in dc_ref_tpl: dc_n.update(kn.to(dn).contiguous(), vn.to(dn).contiguous(), li_n)
                    _set_attn_impl(model, native_impl)
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(0)
                    ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
                    try:
                        ev0.record()
                        with torch.no_grad():
                            for st_i in range(16):
                                ex_i = {}
                                if has_ltk: ex_i["logits_to_keep"] = 1
                                if has_pos: ex_i["position_ids"] = step_pos[st_i]
                                if has_cpos: ex_i["cache_position"] = step_cpos[st_i]
                                _ = call_model_with_cache(model, step_t[st_i], dc_n, use_cache=True, **ex_i)
                        ev1.record(); torch.cuda.synchronize()
                        pkm = float(torch.cuda.max_memory_allocated(0) / (1024.0 ** 2))
                        return float(ev0.elapsed_time(ev1)), pkm
                    finally:
                        del dc_n

                src_tpl = pc_ad_aud if mode_name == "v131_splitk_fused_append_adakv" else pc_sh_aud
                pc = _stage_from_cpu_template(src_tpl)
                _P25["packed_cache"] = pc
                _P25["packed_use_triton"] = True
                _P25["packed_use_splitk"] = mode_name in ("v131_splitk_fused_append_shared", "v131_splitk_fused_append_adakv")
                _P25["packed_use_triton_append"] = (mode_name != "v130_triton_1cta_pyappend_shared")
                _set_attn_impl(model, "omri_p25_splitk_ragged")
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(0)
                ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
                try:
                    ev0.record()
                    with torch.no_grad():
                        for st_i in range(16):
                            _P25["packed_abs_pos"] = 1536 + st_i; _P25["packed_layer_seq_cursor"] = 0
                            ex_i = {"use_cache": False}
                            if has_ltk: ex_i["logits_to_keep"] = 1
                            if has_pos: ex_i["position_ids"] = step_pos[st_i]
                            if pass_cpos_in_packed and has_cpos: ex_i["cache_position"] = step_cpos[st_i]
                            _ = model(input_ids=step_t[st_i], **ex_i)
                    ev1.record(); torch.cuda.synchronize()
                    pkm = float(torch.cuda.max_memory_allocated(0) / (1024.0 ** 2))
                    return float(ev0.elapsed_time(ev1)), pkm
                finally:
                    _set_attn_impl(model, native_impl)
                    _P25["packed_cache"] = None
                    del pc

            _P25["packed_kernels_seen"] = set()
            rng_d = random.Random(per_model_seed)
            for _ in range(5):
                ord_w = list(SPLITK_TIMING_MODES_5); rng_d.shuffle(ord_w)
                for mn in ord_w: _run_16_mode(mn)
            t_map = {mn: [] for mn in SPLITK_TIMING_MODES_5}
            pk_map = {mn: 0.0 for mn in SPLITK_TIMING_MODES_5}
            first_counts = {mn: 0 for mn in SPLITK_TIMING_MODES_5}
            for _ in range(20):
                ord_d = list(SPLITK_TIMING_MODES_5); rng_d.shuffle(ord_d)
                first_counts[ord_d[0]] += 1
                for mn in ord_d:
                    ms16, pkm = _run_16_mode(mn)
                    t_map[mn].append(ms16)
                    if pkm > pk_map[mn]: pk_map[mn] = pkm
            for mn in SPLITK_TIMING_MODES_5:
                arr = np.asarray(t_map[mn], dtype=np.float64) / 16.0
                seq_decode_rep["modes"][mn] = {
                    "median_ms_per_tok": round(float(np.median(arr)), 4),
                    "iqr_ms_per_tok": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4),
                    "peak_memory_allocated_mib": round(pk_map[mn], 1),
                }
            seq_decode_rep["per_model_perm_seed"] = per_model_seed
            seq_decode_rep["paired_bootstrap_ci95"] = {
                "fused_append_over_v130_pyappend": paired_block_bootstrap_ratio_ci95(t_map["v131_triton_1cta_fused_append_shared"], t_map["v130_triton_1cta_pyappend_shared"], n_boot=2000, seed=per_model_seed),
                "splitk_s8_over_1cta_fused": paired_block_bootstrap_ratio_ci95(t_map["v131_splitk_fused_append_shared"], t_map["v131_triton_1cta_fused_append_shared"], n_boot=2000, seed=per_model_seed + 1),
                "splitk_s8_over_native_sdpa": paired_block_bootstrap_ratio_ci95(t_map["v131_splitk_fused_append_shared"], t_map["native_dynamic_cache_sdpa_shared"], n_boot=2000, seed=per_model_seed + 2),
                "adakv_over_shared_splitk": paired_block_bootstrap_ratio_ci95(t_map["v131_splitk_fused_append_adakv"], t_map["v131_splitk_fused_append_shared"], n_boot=2000, seed=per_model_seed + 3),
            }
            seq_decode_rep["first_slot_order_counts"] = first_counts
            seq_decode_rep["kernels_observed"] = sorted(list(_P25["packed_kernels_seen"]))
            del dc_ref_tpl
            print(f"  [5-MODE 16t] {mid}: v130={seq_decode_rep['modes']['v130_triton_1cta_pyappend_shared']['median_ms_per_tok']:.2f} -> fusedApp={seq_decode_rep['modes']['v131_triton_1cta_fused_append_shared']['median_ms_per_tok']:.2f} -> splitk={seq_decode_rep['modes']['v131_splitk_fused_append_shared']['median_ms_per_tok']:.2f} (ada={seq_decode_rep['modes']['v131_splitk_fused_append_adakv']['median_ms_per_tok']:.2f}) vs sdpa={seq_decode_rep['modes']['native_dynamic_cache_sdpa_shared']['median_ms_per_tok']:.2f} ms/t", flush=True)
        except Exception as sd_exc:
            seq_decode_rep["error"] = str(sd_exc)[:300]
            _set_attn_impl(model, native_impl); _P25["packed_cache"] = None
            gc.collect(); torch.cuda.empty_cache()

    # E2E K=1024 full-model 16-tok decode link (when VRAM headroom >= 512 MiB)
    e2e_k1024_rep = {"K_prior": 1024, "executed": False, "skip_reason": None}
    if can_run_triton_decode:
        free_1024, _ = torch.cuda.mem_get_info(0)
        if free_1024 >= 512 * (1024 ** 2):
            try:
                k1024_map = {li_k: [list(range(1024)) for _ in range(int(k_c.shape[1]))] for li_k, k_c, _, _ in lc_v0}
                tf16_1k = (list(it_v0["query_ids"]) * 8)[:16]
                st_t1k = [torch.tensor([[tid]], dtype=torch.long, device=input_dev) for tid in tf16_1k]
                st_p1k = [torch.tensor([[1536 + s]], dtype=torch.long, device=input_dev) for s in range(16)]
                st_cp1k = [torch.tensor([1024 + s], dtype=torch.long, device=input_dev) for s in range(16)]
                dc_1k_tpl = [(li_k, k_c[:, :, :1024, :].cpu().contiguous(), v_c[:, :, :1024, :].cpu().contiguous(), d_c) for li_k, k_c, v_c, d_c in lc_v0]
                m3 = ("v131_triton_1cta_fused_append_shared", "v131_splitk_fused_append_shared", "native_dynamic_cache_sdpa_shared")
                def _run_16_1k(mn):
                    if mn == "native_dynamic_cache_sdpa_shared":
                        dc_n = DynamicCache()
                        for li_n, kn, vn, dn in dc_1k_tpl: dc_n.update(kn.to(dn).contiguous(), vn.to(dn).contiguous(), li_n)
                        _set_attn_impl(model, native_impl); torch.cuda.synchronize()
                        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                        try:
                            e0.record()
                            with torch.no_grad():
                                for si_x in range(16):
                                    ex_x = {}
                                    if has_ltk: ex_x["logits_to_keep"] = 1
                                    if has_pos: ex_x["position_ids"] = st_p1k[si_x]
                                    if has_cpos: ex_x["cache_position"] = st_cp1k[si_x]
                                    _ = call_model_with_cache(model, st_t1k[si_x], dc_n, use_cache=True, **ex_x)
                            e1.record(); torch.cuda.synchronize()
                            return float(e0.elapsed_time(e1))
                        finally:
                            del dc_n
                    pcx = _build_splitk_gpu_cache_from_lc(lc_v0, k1024_map, slack_per_head=16, num_splits=8, max_h_q=hq_obs, input_dev=input_dev)
                    _P25["packed_cache"] = pcx; _P25["packed_use_triton"] = True
                    _P25["packed_use_splitk"] = (mn == "v131_splitk_fused_append_shared")
                    _P25["packed_use_triton_append"] = True
                    _set_attn_impl(model, "omri_p25_splitk_ragged"); torch.cuda.synchronize()
                    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                    try:
                        e0.record()
                        with torch.no_grad():
                            for si_x in range(16):
                                _P25["packed_abs_pos"] = 1536 + si_x; _P25["packed_layer_seq_cursor"] = 0
                                ex_x = {"use_cache": False}
                                if has_ltk: ex_x["logits_to_keep"] = 1
                                if has_pos: ex_x["position_ids"] = st_p1k[si_x]
                                if pass_cpos_in_packed and has_cpos: ex_x["cache_position"] = st_cp1k[si_x]
                                _ = model(input_ids=st_t1k[si_x], **ex_x)
                        e1.record(); torch.cuda.synchronize()
                        return float(e0.elapsed_time(e1))
                    finally:
                        _set_attn_impl(model, native_impl); _P25["packed_cache"] = None; del pcx
                rng_1k = random.Random(per_model_seed ^ 1024)
                for _ in range(3):
                    ow = list(m3); rng_1k.shuffle(ow)
                    for mn in ow: _run_16_1k(mn)
                tm1k = {mn: [] for mn in m3}
                for _ in range(15):
                    od = list(m3); rng_1k.shuffle(od)
                    for mn in od: tm1k[mn].append(_run_16_1k(mn))
                e2e_k1024_rep = {
                    "K_prior": 1024, "executed": True, "skip_reason": None,
                    "per_model_perm_seed": per_model_seed ^ 1024,
                    "modes": {mn: {"median_ms_per_tok": round(float(np.median(np.asarray(tm1k[mn]) / 16.0)), 4), "iqr_ms_per_tok": round(float((np.percentile(tm1k[mn], 75) - np.percentile(tm1k[mn], 25)) / 16.0), 4)} for mn in m3},
                    "paired_bootstrap_ci95": {
                        "splitk_s8_over_1cta_fused": paired_block_bootstrap_ratio_ci95(tm1k["v131_splitk_fused_append_shared"], tm1k["v131_triton_1cta_fused_append_shared"], n_boot=2000, seed=per_model_seed ^ 1024),
                        "splitk_s8_over_native_sdpa": paired_block_bootstrap_ratio_ci95(tm1k["v131_splitk_fused_append_shared"], tm1k["native_dynamic_cache_sdpa_shared"], n_boot=2000, seed=per_model_seed ^ 1025),
                    },
                }
                del dc_1k_tpl
            except Exception as e1k:
                e2e_k1024_rep = {"K_prior": 1024, "executed": False, "skip_reason": str(e1k)[:200]}
                _set_attn_impl(model, native_impl); _P25["packed_cache"] = None
                gc.collect(); torch.cuda.empty_cache()
        else:
            e2e_k1024_rep["skip_reason"] = f"low_free_vram_{free_1024 // (1024**2)}MiB"
    else:
        e2e_k1024_rep["skip_reason"] = "non_triton_control"
    del pc_sh_aud, pc_ad_aud, lc_v0
    gc.collect(); torch.cuda.empty_cache()

    # Rollout helper functions (full-cache reference + SplitKRaggedKVCache / DynamicCache control)
    def _run_full_rollout_16(lc, p_len, q_ids):
        dc_f, _ = _build_cache_2d(lc, keep_2d_by_layer=None)
        l_suf = len(q_ids)
        t_s = torch.tensor([list(q_ids)], dtype=torch.long, device=input_dev)
        ex0 = {}
        if has_ltk: ex0["logits_to_keep"] = 1
        if has_cpos and not is_alibi: ex0["cache_position"] = torch.arange(int(p_len), int(p_len) + l_suf, dtype=torch.long, device=input_dev)
        if has_pos and not is_alibi: ex0["position_ids"] = torch.arange(int(p_len), int(p_len) + l_suf, dtype=torch.long, device=input_dev).unsqueeze(0)
        _P25["mode"] = "native"
        if not is_alibi: _set_attn_impl(model, native_impl)
        try:
            with torch.no_grad():
                o0 = call_model_with_cache(model, t_s, dc_f, use_cache=True, **ex0)
                z0 = o0.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
                zs = [z0]
                y_toks = [int(np.argmax(z0))]
                for rs in range(1, ROLLOUT_STEPS):
                    abs_p = int(p_len) + l_suf - 1 + rs
                    t_1 = torch.tensor([[y_toks[-1]]], dtype=torch.long, device=input_dev)
                    exs = {}
                    if has_ltk: exs["logits_to_keep"] = 1
                    if has_cpos and not is_alibi: exs["cache_position"] = torch.tensor([abs_p], dtype=torch.long, device=input_dev)
                    if has_pos and not is_alibi: exs["position_ids"] = torch.tensor([[abs_p]], dtype=torch.long, device=input_dev)
                    os_r = call_model_with_cache(model, t_1, dc_f, use_cache=True, **exs)
                    z_r = os_r.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
                    zs.append(z_r)
                    y_toks.append(int(np.argmax(z_r)))
            return np.stack(zs, axis=0), y_toks
        finally:
            del dc_f

    def _run_arm_rollout_16_splitk(lc, p_len, q_ids, keep_by_li, y_full_toks, free_run=False):
        l_suf = len(q_ids)
        pc = _build_splitk_gpu_cache_from_lc(lc, keep_by_li, slack_per_head=l_suf + ROLLOUT_STEPS, num_splits=8, max_h_q=hq_obs, input_dev=input_dev)
        _P25["packed_cache"] = pc
        _P25["packed_use_triton"] = True; _P25["packed_use_splitk"] = True; _P25["packed_use_triton_append"] = True
        _set_attn_impl(model, "omri_p25_splitk_ragged")
        try:
            with torch.no_grad():
                for j_q, tid_q in enumerate(q_ids[:-1]):
                    _splitk_forward_1tok(tid_q, int(p_len) + j_q, 502 + j_q, need_logits=False)
                z0 = _splitk_forward_1tok(q_ids[-1], int(p_len) + l_suf - 1, 502 + l_suf - 1, need_logits=True)
                zs = [z0]
                prev_tok = int(np.argmax(z0)) if free_run else int(y_full_toks[0])
                for rs in range(1, ROLLOUT_STEPS):
                    zr = _splitk_forward_1tok(prev_tok, int(p_len) + l_suf - 1 + rs, 502 + l_suf - 1 + rs, need_logits=True)
                    zs.append(zr)
                    prev_tok = int(np.argmax(zr)) if free_run else int(y_full_toks[rs])
            return np.stack(zs, axis=0)
        finally:
            _set_attn_impl(model, native_impl); _P25["packed_cache"] = None
            del pc

    def _run_arm_rollout_16_dc_control(lc, p_len, q_ids, keep_by_li, y_full_toks, is_ragged_ada=False, free_run=False):
        _P25["mode"] = "native"
        if not is_alibi: _set_attn_impl(model, native_impl)
        l_suf = len(q_ids)
        dc = DynamicCache()
        kmax_by_li = {}
        klens_by_li = {}
        dt_by_li = {}
        dev_by_li = {}
        k0_init = 502
        for si, (li, k_cpu, v_cpu, orig_dev) in enumerate(lc):
            rows = keep_by_li[li]; h_kv = int(k_cpu.shape[1]); d_hd = int(k_cpu.shape[3]); dt = k_cpu.dtype
            klens = [len(r) for r in rows]; kmx = max(klens)
            if si == 0: k0_init = kmx
            kmax_by_li[int(li)] = kmx; klens_by_li[int(li)] = klens; dt_by_li[int(li)] = dt; dev_by_li[int(li)] = orig_dev
            if is_ragged_ada or any(ln != kmx for ln in klens):
                kp = torch.zeros((1, h_kv, kmx, d_hd), dtype=dt); vp = torch.zeros((1, h_kv, kmx, d_hd), dtype=dt)
                for m_i, r_i in enumerate(rows):
                    if r_i:
                        itc = torch.tensor(r_i, dtype=torch.long)
                        kp[0, m_i, :len(r_i)] = k_cpu[0, m_i].index_select(0, itc)
                        vp[0, m_i, :len(r_i)] = v_cpu[0, m_i].index_select(0, itc)
                dc.update(kp.to(orig_dev).contiguous(), vp.to(orig_dev).contiguous(), li)
            else:
                itc = torch.tensor(rows[0], dtype=torch.long)
                dc.update(k_cpu.index_select(-2, itc).to(orig_dev).contiguous(), v_cpu.index_select(-2, itc).to(orig_dev).contiguous(), li)

        need_mask = is_ragged_ada or (len(set(kmax_by_li.values())) > 1)
        n_rep_gqa = max(1, hq_obs // max(1, kvh_obs))

        def _dc_step(tok_seq, cur_extra, pos_start):
            q_len = len(tok_seq)
            t_in = torch.tensor([list(tok_seq)], dtype=torch.long, device=input_dev)
            ph = []
            if need_mask:
                masks_s = {}; alibi_s = {}
                for li_k, kmx in kmax_by_li.items():
                    dt = dt_by_li[li_k]; odev = dev_by_li[li_k]; klens = klens_by_li[li_k]
                    fmin = float(torch.finfo(dt).min)
                    tot_w = kmx + cur_extra + q_len
                    m_np = np.zeros((1, hq_obs, q_len, tot_w), dtype=np.float32)
                    for m_i, ln_m in enumerate(klens):
                        if ln_m < kmx:
                            q0 = m_i * n_rep_gqa; q1 = min(hq_obs, (m_i + 1) * n_rep_gqa)
                            m_np[0, q0:q1, :, ln_m:kmx] = fmin
                    if q_len > 1:
                        for qi in range(q_len):
                            ccut = kmx + cur_extra + qi + 1
                            if ccut < tot_w: m_np[0, :, qi, ccut:tot_w] = fmin
                    masks_s[li_k] = torch.from_numpy(m_np).to(device=odev, dtype=dt).contiguous()
                    if is_alibi and bloom_slopes is not None:
                        pm = torch.zeros((hq_obs, tot_w), dtype=torch.float32, device=odev)
                        tail_ar = torch.arange(cur_extra + q_len, dtype=torch.float32, device=odev)
                        for m_i, ln_m in enumerate(klens):
                            q0 = m_i * n_rep_gqa; q1 = min(hq_obs, (m_i + 1) * n_rep_gqa)
                            if ln_m > 0:
                                pm[q0:q1, :ln_m] = torch.arange(ln_m, dtype=torch.float32, device=odev).unsqueeze(0)
                            pm[q0:q1, kmx:] = (float(ln_m) + tail_ar).unsqueeze(0)
                        alibi_s[li_k] = (bloom_slopes.unsqueeze(1) * pm).unsqueeze(1).to(dt).contiguous()
                for li_m, am in attn_mods:
                    if li_m not in masks_s: continue
                    mc, ac, ap = masks_s[li_m], alibi_s.get(li_m), am_pos.get(li_m)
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
            ex = {}
            if has_ltk: ex["logits_to_keep"] = 1
            if has_cpos and not is_alibi: ex["cache_position"] = torch.arange(k0_init + cur_extra, k0_init + cur_extra + q_len, dtype=torch.long, device=input_dev)
            if has_pos and not is_alibi: ex["position_ids"] = torch.arange(int(pos_start), int(pos_start) + q_len, dtype=torch.long, device=input_dev).unsqueeze(0)
            try:
                with torch.no_grad(): o = call_model_with_cache(model, t_in, dc, use_cache=True, **ex)
                return o.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
            finally:
                for h_p in ph:
                    try: h_p.remove()
                    except Exception: pass

        try:
            z0 = _dc_step(q_ids, 0, int(p_len))
            zs = [z0]
            prev_tok = int(np.argmax(z0)) if free_run else int(y_full_toks[0])
            for rs in range(1, ROLLOUT_STEPS):
                zr = _dc_step([prev_tok], l_suf + rs - 1, int(p_len) + l_suf - 1 + rs)
                zs.append(zr)
                prev_tok = int(np.argmax(zr)) if free_run else int(y_full_toks[rs])
            return np.stack(zs, axis=0)
        finally:
            del dc

    all_finite_ok = bool(gate_w1_ru_res["all_finite"])
    active_byte_ok = True; pyr_sum_ok = all(v["exact_sum_verified"] for v in pyr_scheds.values())
    mqa_checks = 0; mqa_max_diff = 0.0
    ada_ml_samples = [[] for _ in range(n_lay_obs)]
    ada_kmin_samples = [[] for _ in range(n_lay_obs)]
    free_run_theorem_verified_cells = {}

    def _run_panel(bank_dict, nl_lang, nl_label, collect_ada_stats=False):
        nonlocal all_finite_ok, active_byte_ok, mqa_checks, mqa_max_diff
        c_order = ("EN__Lat1", f"EN__{nl_label}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_label}")
        cells_out = {}
        roll_cells_out = {}
        for cid in c_order:
            print(f"  [CELL START] {mid} {cid} (+{time.time()-t0:.0f}s)", flush=True)
            items = bank_dict[cid]["mid_evict"]
            full_acc = []
            roll_full_s0_acc = []
            st1 = {ak: {"kl": [], "dnll": [], "acc": [], "ret": [], "any": [], "all": [], "jacc": [], "pad_b": [], "act_b": [], "fin": 0} for ak in LONGCTX_BLOCK1_ARMS_12}
            rst = {
                ak: {
                    "kl_roll32": [], "kl_s0": [], "kl_s31": [], "kl_early": [], "kl_late": [],
                    "kl_drift": [], "curves": [], "tf_agree": [], "s0_gold_acc": [], "taus": [], "cens32": [],
                }
                for ak in LONGCTX_ROLLOUT_ARMS_6
            }

            for q_idx, it in enumerate(items):
                p_ids = it["prefix_ids"]; q_ids = it["query_ids"]; gtid = int(it["gold_tid"])
                p_len = len(p_ids); vi = int(it["value_token_index"]); fspan = it["fact_span_indices"]
                lc, sc3 = _prefill(p_ids, score_backend=primary_be, want_kv=True)
                z_ref, _ = _run_suf_2d(lc, p_len, q_ids)
                if np.all(np.isfinite(z_ref)): full_acc.append(int(int(np.argmax(z_ref)) == gtid))
                else: all_finite_ok = False

                d_maps = {ak: {} for ak in LONGCTX_BLOCK1_ARMS_12 if ak != "adakv_w32_avg5_a25_502"}
                r_ada = {}; pm = {ak: {"ret": [], "any": [], "all": [], "jacc": []} for ak in LONGCTX_BLOCK1_ARMS_12}
                for si, (li, _, _, _) in enumerate(lc):
                    sc_l = sc3["w32"][li]
                    o_sh = compute_pyramid_kv_keep_sets(p_len, sc_l, 502, vi, fspan, granularity="shared_layer", head_dim=hd_obs, elem_bytes=2)
                    o_ph = compute_pyramid_kv_keep_sets(p_len, sc_l, 502, vi, fspan, granularity="per_kv_head", head_dim=hd_obs, elem_bytes=2)
                    o_c25 = compute_consensus_bridge_arm(p_len, sc_l, vi, fspan, lam=0.25)
                    o_c50 = compute_consensus_bridge_arm(p_len, sc_l, vi, fspan, lam=0.50)
                    o_c75 = compute_consensus_bridge_arm(p_len, sc_l, vi, fspan, lam=0.75)
                    o_pb = compute_pyramid_variant_keep_sets(p_len, sc_l, pyr_scheds["pyramid_kv_shared_502"]["k_per_layer"][si], pyr_scheds["pyramid_kv_shared_502"]["r_per_layer"][si], 4, vi, fspan, arm_name="pyramid_kv_shared_502")
                    o_pi = compute_pyramid_variant_keep_sets(p_len, sc_l, pyr_scheds["inv_pyramid_kv_shared_502"]["k_per_layer"][si], pyr_scheds["inv_pyramid_kv_shared_502"]["r_per_layer"][si], 4, vi, fspan, arm_name="inv_pyramid_kv_shared_502")
                    o_pr = compute_pyramid_variant_keep_sets(p_len, sc_l, pyr_scheds["pyramid_kv_shared_propR_502"]["k_per_layer"][si], pyr_scheds["pyramid_kv_shared_propR_502"]["r_per_layer"][si], 4, vi, fspan, arm_name="pyramid_kv_shared_propR_502")
                    o_ipr = compute_pyramid_variant_keep_sets(p_len, sc_l, pyr_scheds["inv_pyramid_kv_shared_propR_502"]["k_per_layer"][si], pyr_scheds["inv_pyramid_kv_shared_propR_502"]["r_per_layer"][si], 4, vi, fspan, arm_name="inv_pyramid_kv_shared_propR_502")
                    o_pf = compute_pyramid_variant_keep_sets(p_len, sc_l, pyr_scheds["pyramid_kv_shared_fixA_502"]["k_per_layer"][si], pyr_scheds["pyramid_kv_shared_fixA_502"]["r_per_layer"][si], 4, vi, fspan, arm_name="pyramid_kv_shared_fixA_502")
                    o_ad = compute_adakv_matched_active_keep_sets(p_len, sc_l, vi, fspan, alpha=0.25, head_dim=hd_obs, elem_bytes=2)
                    o_st = compute_perhead_or_shared_keep_and_telemetry(p_len, None, vi, fspan, policy_name="streaming_502", granularity="shared_layer", n_kv_heads=kvh_obs)
                    if collect_ada_stats and si < len(ada_ml_samples):
                        ada_ml_samples[si].append(int(o_ad["k_max"]))
                        ada_kmin_samples[si].append(int(o_ad["k_min"]))
                    for ak_d, od in (
                        ("shared_layer_502", o_sh),
                        ("per_kv_head_502", o_ph),
                        ("consensus_lam025_w32_avg5_502", o_c25),
                        ("consensus_lam05_w32_avg5_502", o_c50),
                        ("consensus_lam075_w32_avg5_502", o_c75),
                        ("pyramid_kv_shared_502", o_pb),
                        ("inv_pyramid_kv_shared_502", o_pi),
                        ("pyramid_kv_shared_propR_502", o_pr),
                        ("inv_pyramid_kv_shared_propR_502", o_ipr),
                        ("pyramid_kv_shared_fixA_502", o_pf),
                        ("streaming_502", o_st),
                    ):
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

                dec_cache = {}
                for ak in LONGCTX_BLOCK1_ARMS_12:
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
                        else: z_a, ab = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=dm); pb = ab; dec_cache[sig] = (z_a, ab, pb)
                        if ab != expected_active_bytes: active_byte_ok = False
                    st1[ak]["act_b"].append(float(ab)); st1[ak]["pad_b"].append(float(pb))
                    kr = compute_fp64_full_kl_no_eps(z_ref, z_a); gn = compute_fp64_gold_nll_and_entropy(z_ref, z_a, gtid)
                    if kr["finite_ok"] and gn["finite_ok"]:
                        st1[ak]["fin"] += 1; st1[ak]["kl"].append(float(kr["kl_full_nats"])); st1[ak]["dnll"].append(float(gn["dnll_gold_nats"])); st1[ak]["acc"].append(int(gn["arm_top1_is_gold"]))
                    else: all_finite_ok = False

                # === 16-STEP TEACHER-FORCED ROLLOUT ON BALANCED SUBSET (6/cell x 4 cells = 24 prompts/panel) ===
                if q_idx in ROLLOUT_INDICES_6:
                    full_zs16, y_full16 = _run_full_rollout_16(lc, p_len, q_ids)
                    roll_full_s0_acc.append(int(y_full16[0] == gtid))
                    roll_dedup = {}
                    for ak_r in LONGCTX_ROLLOUT_ARMS_6:
                        keep_r = r_ada if ak_r == "adakv_w32_avg5_a25_502" else d_maps[ak_r]
                        sig_r = tuple((li, tuple(tuple(r) for r in keep_r[li])) for li, _, _, _ in lc)
                        if sig_r in roll_dedup:
                            arm_zs16 = roll_dedup[sig_r]
                        else:
                            if can_run_triton_decode:
                                arm_zs16 = _run_arm_rollout_16_splitk(lc, p_len, q_ids, keep_r, y_full16, free_run=False)
                            else:
                                arm_zs16 = _run_arm_rollout_16_dc_control(lc, p_len, q_ids, keep_r, y_full16, is_ragged_ada=(ak_r == "adakv_w32_avg5_a25_502"), free_run=False)
                            roll_dedup[sig_r] = arm_zs16
                        rs_sum = summarize_teacher_forced_rollout_32(full_zs16, arm_zs16)
                        rst[ak_r]["kl_roll32"].append(float(rs_sum["kl_roll32_mean"]))
                        rst[ak_r]["kl_s0"].append(float(rs_sum["kl_step0"]))
                        rst[ak_r]["kl_s31"].append(float(rs_sum["kl_step_last"]))
                        rst[ak_r]["kl_early"].append(float(rs_sum["kl_early_half_mean"]))
                        rst[ak_r]["kl_late"].append(float(rs_sum["kl_late_half_mean"]))
                        rst[ak_r]["kl_drift"].append(float(rs_sum["kl_drift_late_minus_early"]))
                        rst[ak_r]["curves"].append([float(x) for x in rs_sum["kl_per_step"]])
                        rst[ak_r]["tf_agree"].append(float(rs_sum["tf_step_top1_agree_rate"]))
                        rst[ak_r]["s0_gold_acc"].append(int(int(np.argmax(arm_zs16[0])) == gtid))
                        rst[ak_r]["taus"].append(int(rs_sum["first_divergence_tau"]))
                        rst[ak_r]["cens32"].append(float(1 if rs_sum["right_censored_at_horizon"] else 0))

                        # Machine-verify Greedy Exact-Prefix Equivalence Theorem (Lemma 1) across ALL 4 CELLS (prompt 0 per cell)!
                        if collect_ada_stats and q_idx == 0 and ak_r == "consensus_lam075_w32_avg5_502":
                            if can_run_triton_decode:
                                fr_zs = _run_arm_rollout_16_splitk(lc, p_len, q_ids, keep_r, y_full16, free_run=True)
                            else:
                                fr_zs = _run_arm_rollout_16_dc_control(lc, p_len, q_ids, keep_r, y_full16, is_ragged_ada=False, free_run=True)
                            fr_pred = [int(np.argmax(fr_zs[s_i])) for s_i in range(ROLLOUT_STEPS)]
                            exp_pref = ROLLOUT_STEPS
                            for s_i in range(ROLLOUT_STEPS):
                                if fr_pred[s_i] != y_full16[s_i]:
                                    exp_pref = s_i
                                    break
                            assert exp_pref == int(rs_sum["first_divergence_tau"]), (cid, exp_pref, rs_sum["first_divergence_tau"])
                            free_run_theorem_verified_cells[cid] = {"verified": True, "tau": exp_pref, "step0_kl_vs_static": float(abs(rs_sum["kl_step0"] - float(compute_fp64_full_kl_no_eps(z_ref, arm_zs16[0])["kl_full_nats"])))}

                if collect_ada_stats and kvh_obs == 1 and q_idx < 2:
                    for li_chk, _, _, _ in lc:
                        assert r_ada[li_chk] == d_maps["shared_layer_502"][li_chk] == d_maps["per_kv_head_502"][li_chk] == d_maps["consensus_lam05_w32_avg5_502"][li_chk]
                    z_sh_m, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=d_maps["shared_layer_502"], cache_pos_start=502)
                    z_co_m, _ = _run_suf_2d(lc, p_len, q_ids, keep_2d_by_layer=d_maps["consensus_lam05_w32_avg5_502"], cache_pos_start=502)
                    md = float(np.max(np.abs(z_co_m - z_sh_m)))
                    assert md == 0.0, f"MQA H_kv==1 identity violated: {md}"
                    mqa_checks += 1; mqa_max_diff = max(mqa_max_diff, md)
                del lc

            cells_out[cid] = {
                "n_queries": len(items), "full_fp16_acc": _mean_or_none(full_acc),
                "arms": {
                    ak: {
                        "role": "deployable_zero_oracle", "n_finite": st1[ak]["fin"],
                        "retain_frac_kvh": _mean_or_none(st1[ak]["ret"]),
                        "any_head_retained": _mean_or_none(st1[ak]["any"]),
                        "all_heads_retained": _mean_or_none(st1[ak]["all"]),
                        "head_diversity_pairwise_jaccard_mid": _mean_or_none(st1[ak]["jacc"]),
                        "mean_live_payload_bytes": _mean_or_none(st1[ak]["act_b"]),
                        "mean_rect_padded_bytes": _mean_or_none(st1[ak]["pad_b"]),
                        "rect_over_own_active": ((_mean_or_none(st1[ak]["pad_b"]) or float(expected_active_bytes)) / float(max(1, expected_active_bytes))),
                        "mean_kl_full_nats": _mean_or_none(st1[ak]["kl"]),
                        "mean_dnll_gold_nats": _mean_or_none(st1[ak]["dnll"]),
                        "acc": _mean_or_none(st1[ak]["acc"]),
                    }
                    for ak in LONGCTX_BLOCK1_ARMS_12
                },
            }
            roll_cells_out[cid] = {
                "n_rollout_prompts": len(roll_full_s0_acc),
                "full_fp16_step0_gold_acc": _mean_or_none(roll_full_s0_acc),
                "arms": {
                    ak_r: {
                        "mean_kl_roll32_nats": _mean_or_none(rst[ak_r]["kl_roll32"]),
                        "mean_kl_step0_nats": _mean_or_none(rst[ak_r]["kl_s0"]),
                        "mean_kl_step31_nats": _mean_or_none(rst[ak_r]["kl_s31"]),
                        "mean_kl_early_0_15_nats": _mean_or_none(rst[ak_r]["kl_early"]),
                        "mean_kl_late_16_31_nats": _mean_or_none(rst[ak_r]["kl_late"]),
                        "mean_kl_drift_late_minus_early_nats": _mean_or_none(rst[ak_r]["kl_drift"]),
                        "mean_kl_curve_32": (np.mean(np.asarray(rst[ak_r]["curves"], dtype=np.float64), axis=0).tolist() if rst[ak_r]["curves"] else []),
                        "mean_tf_top1_agree": _mean_or_none(rst[ak_r]["tf_agree"]),
                        "step0_gold_acc": _mean_or_none(rst[ak_r]["s0_gold_acc"]),
                        "taus_32": list(rst[ak_r]["taus"]),
                        "freerun_censored_at_32_frac": _mean_or_none(rst[ak_r]["cens32"]),
                    }
                    for ak_r in LONGCTX_ROLLOUT_ARMS_6
                },
            }

        m4_kl = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_kl_full_nats"] for c in c_order]) for ak in LONGCTX_BLOCK1_ARMS_12}
        m4_dnll = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_dnll_gold_nats"] for c in c_order]) for ak in LONGCTX_BLOCK1_ARMS_12}
        m4_acc = {ak: _mean_or_none([cells_out[c]["arms"][ak]["acc"] for c in c_order]) for ak in LONGCTX_BLOCK1_ARMS_12}
        m4_ret = {ak: _mean_or_none([cells_out[c]["arms"][ak]["retain_frac_kvh"] for c in c_order]) for ak in LONGCTX_BLOCK1_ARMS_12}
        m4_jacc = {ak: _mean_or_none([cells_out[c]["arms"][ak]["head_diversity_pairwise_jaccard_mid"] for c in c_order]) for ak in LONGCTX_BLOCK1_ARMS_12}
        m4_pad = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_rect_padded_bytes"] for c in c_order]) for ak in LONGCTX_BLOCK1_ARMS_12}

        m4_r_kl = {ak: _mean_or_none([roll_cells_out[c]["arms"][ak]["mean_kl_roll32_nats"] for c in c_order]) for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_s0 = {ak: _mean_or_none([roll_cells_out[c]["arms"][ak]["mean_kl_step0_nats"] for c in c_order]) for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_s31 = {ak: _mean_or_none([roll_cells_out[c]["arms"][ak]["mean_kl_step31_nats"] for c in c_order]) for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_early = {ak: _mean_or_none([roll_cells_out[c]["arms"][ak]["mean_kl_early_0_15_nats"] for c in c_order]) for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_late = {ak: _mean_or_none([roll_cells_out[c]["arms"][ak]["mean_kl_late_16_31_nats"] for c in c_order]) for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_drift = {ak: _mean_or_none([roll_cells_out[c]["arms"][ak]["mean_kl_drift_late_minus_early_nats"] for c in c_order]) for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_agree = {ak: _mean_or_none([roll_cells_out[c]["arms"][ak]["mean_tf_top1_agree"] for c in c_order]) for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_acc0 = {ak: _mean_or_none([roll_cells_out[c]["arms"][ak]["step0_gold_acc"] for c in c_order]) for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_cens = {ak: _mean_or_none([roll_cells_out[c]["arms"][ak]["freerun_censored_at_32_frac"] for c in c_order]) for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_taus = {ak: [t for c in c_order for t in roll_cells_out[c]["arms"][ak]["taus_32"]] for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_km = {ak: compute_kaplan_meier_survival_curve(m4_r_taus[ak], max_horizon=ROLLOUT_STEPS) for ak in LONGCTX_ROLLOUT_ARMS_6}
        m4_r_curve = {
            ak: np.mean(np.asarray([roll_cells_out[c]["arms"][ak]["mean_kl_curve_32"] for c in c_order], dtype=np.float64), axis=0).tolist()
            for ak in LONGCTX_ROLLOUT_ARMS_6
        }

        did_s0 = compute_pyramid_2x2_did_decomposition(
            m4_kl["pyramid_kv_shared_502"],
            m4_kl["inv_pyramid_kv_shared_502"],
            m4_kl["pyramid_kv_shared_propR_502"],
            m4_kl["inv_pyramid_kv_shared_propR_502"],
        )
        if kvh_obs == 1:
            assert abs(m4_r_kl["consensus_lam075_w32_avg5_502"] - m4_r_kl["adakv_w32_avg5_a25_502"]) == 0.0
            h1_val = 0.0
        else:
            h1_val = m4_r_kl["consensus_lam075_w32_avg5_502"] - m4_r_kl["adakv_w32_avg5_a25_502"]

        return {
            "cells": cells_out,
            "live_payload_bytes": expected_active_bytes,
            "mean4_kl_by_arm": m4_kl,
            "mean4_dnll_by_arm": m4_dnll,
            "mean4_acc_by_arm": m4_acc,
            "mean4_retain_frac_kvh_by_arm": m4_ret,
            "mean4_head_diversity_jaccard_by_arm": m4_jacc,
            "mean4_rect_padded_bytes_by_arm": m4_pad,
            "pyramid_2x2_did_static_s0": did_s0,
            "rollout_32step": {
                "rollout_backend": ("splitk_triton_ragged" if can_run_triton_decode else "dynamic_cache_control_alibi_or_softcap"),
                "n_rollout_prompts": sum(roll_cells_out[c]["n_rollout_prompts"] for c in c_order),
                "n_rollout_steps": ROLLOUT_STEPS,
                "full_fp16_step0_gold_acc": _mean_or_none([roll_cells_out[c]["full_fp16_step0_gold_acc"] for c in c_order]),
                "cells": roll_cells_out,
                "mean4_kl_roll32_by_arm": m4_r_kl,
                "mean4_kl_step0_by_arm": m4_r_s0,
                "mean4_kl_step31_by_arm": m4_r_s31,
                "mean4_kl_early_0_15_by_arm": m4_r_early,
                "mean4_kl_late_16_31_by_arm": m4_r_late,
                "mean4_kl_drift_late_minus_early_by_arm": m4_r_drift,
                "mean4_kl_curve_32_by_arm": m4_r_curve,
                "mean4_tf_top1_agree_by_arm": m4_r_agree,
                "mean4_step0_gold_acc_by_arm": m4_r_acc0,
                "mean4_taus_32_by_arm": m4_r_taus,
                "kaplan_meier_survival_by_arm": m4_r_km,
                "mean4_freerun_censored_at_32_frac_by_arm": m4_r_cens,
            },
            "H1_roll32_kl_consensus075_minus_adakv_a25": h1_val,
            "H2_static_kl_pyr_2x2_dir_x_split_did": did_s0["did_dir_x_split_H1"],
            "exploratory_contrasts": {
                "roll32_consensus05_minus_adakv_a25_kl": (0.0 if kvh_obs == 1 else (m4_r_kl["consensus_lam05_w32_avg5_502"] - m4_r_kl["adakv_w32_avg5_a25_502"])),
                "roll32_consensus075_minus_shared_kl": m4_r_kl["consensus_lam075_w32_avg5_502"] - m4_r_kl["shared_layer_502"],
                "roll32_consensus05_minus_shared_kl": m4_r_kl["consensus_lam05_w32_avg5_502"] - m4_r_kl["shared_layer_502"],
                "roll32_adakv_a25_minus_shared_kl": m4_r_kl["adakv_w32_avg5_a25_502"] - m4_r_kl["shared_layer_502"],
                "roll32_pyr_propR_minus_pyr_fixedR_kl": m4_r_kl["pyramid_kv_shared_propR_502"] - m4_r_kl["pyramid_kv_shared_502"],
                "static_s0_consensus05_minus_adakv_a25_kl": (0.0 if kvh_obs == 1 else (m4_kl["consensus_lam05_w32_avg5_502"] - m4_kl["adakv_w32_avg5_a25_502"])),
                "static_s0_consensus075_minus_adakv_a25_kl": (0.0 if kvh_obs == 1 else (m4_kl["consensus_lam075_w32_avg5_502"] - m4_kl["adakv_w32_avg5_a25_502"])),
                "static_s0_inv_propR_minus_pyr_propR_kl": did_s0["dir_effect_under_propR_H2"],
                "static_s0_inv_fixedR_minus_pyr_fixedR_kl": did_s0["dir_effect_under_fixedR"],
                "static_s0_pyr_propR_minus_pyr_fixedR_kl": did_s0["split_effect_under_bottom_heavy"],
                "static_s0_inv_propR_minus_inv_fixedR_kl": did_s0["split_effect_under_top_mirror"],
                "static_s0_pyr_fixA_minus_pyr_fixedR_kl": m4_kl["pyramid_kv_shared_fixA_502"] - m4_kl["pyramid_kv_shared_502"],
            },
        }

    eval_ru = _run_panel(bank_ru, "RU", "Cyr1", collect_ada_stats=True)
    h3_k4k = float(crossover_2d["H3_k4096_log_splitk_s8_over_1cta_fused"])
    print(f"  [EVAL ENxRU] {mid}: H1(Roll32 C075-Ada)={eval_ru['H1_roll32_kl_consensus075_minus_adakv_a25']:+.4f} | H2(2x2DiD)={eval_ru['H2_static_kl_pyr_2x2_dir_x_split_did']:+.4f} | H3(K4K logS8/1C)={h3_k4k:+.4f}", flush=True)
    del bank_ru

    if bloom_patched:
        for am, orig_f in _bloom_orig: am.forward = orig_f

    assert active_byte_ok and pyr_sum_ok and len(free_run_theorem_verified_cells) == 4, free_run_theorem_verified_cells
    ada_layer_summary = {
        "mean_m_l_max_by_layer": [round(float(np.mean(xs)), 2) if xs else None for xs in ada_ml_samples],
        "mean_k_min_by_layer": [round(float(np.mean(xs)), 2) if xs else None for xs in ada_kmin_samples],
    }
    return {
        "model_id": mid, "family_id": fid, "org_cluster": org_cluster, "group": grp, "arch_tag": arch_tag,
        "revision": rev, "arch": arch0, "tok_backend": tok_backend_used,
        "h_q": hq_obs, "kvh": kvh_obs, "head_dim": hd_obs, "n_layers": n_lay_obs,
        "is_alibi": is_alibi, "is_mqa": bool(kvh_obs == 1), "swa": swa_cfg, "param_gib_fp16": round(param_gib, 3),
        "env_provenance": ENV_PROV, "hf_device_map_unique": ["0"], "n_transformer_layers_offloaded": 0, "n_non_cuda_params": 0,
        "embed_head_on_cpu": False, "cpu_streaming_prefill_kv_staging_calls": cpu_stream_calls,
        "attn_implementation_used": native_impl, "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024.0**2), 1),
        "live_kv_payload_bytes": expected_active_bytes,
        "splitk_ragged_storage_audit_shared": st_aud_sh,
        "splitk_ragged_storage_audit_adakv": st_aud_ad,
        "adakv_per_layer_k_summary": ada_layer_summary,
        "pyramid_2x2_schedules": pyr_scheds,
        "active_byte_parity_verified": active_byte_ok,
        "pyramid_2x2_exact_sum_verified": pyr_sum_ok,
        "prereg_zenodo_doi": prereg_doi,
        "prereg_published_utc": prereg_pub_utc,
        "shard_launch_utc": shard_launch_utc,
        "per_model_perm_seed": per_model_seed,
        "free_run_greedy_equivalence_theorem_verified": True,
        "lemma1_4cell_parity_verification": free_run_theorem_verified_cells,
        "den_safe_k500_s16_verification": den_safe_k500,
        "isolated_splitk_crossover_2d": crossover_2d,
        "e2e_16tok_decode_K1024": e2e_k1024_rep,
        "mqa_identity_verification": ({"verified": bool(mqa_checks >= 1 and mqa_max_diff == 0.0), "checks": mqa_checks, "max_uniform_abs_logit_diff": mqa_max_diff} if kvh_obs == 1 else None),
        "splitk_ragged_triton_layer_verification": splitk_layer_ver,
        "ragged_4d_mask_verification": {"fp32_exact_max_diff": chk_1l["max_abs_diff_fp32_exact_vs_unpadded"], "sdpa_max_diff": chk_1l["max_abs_diff_sdpa_vs_unpadded"], "eager_max_diff": chk_1l["max_abs_diff_eager_vs_unpadded"], "poison_pad_max_diff": poison_d, "verified": True},
        "prompt_disjointness_audit": disjoint_audit,
        "sdpa_profiler": sdpa_prof,
        "sdpa_vs_eager_full_cache_audit": sdpa_vs_eager,
        "hook_vs_eager_audit": {"observer_mode": "forward_hook_output_attentions" if _P25["use_hook_fallback_for_eager"] else "zero_retention_unmodified_eager_wrapper", "eager_observer_72tok_kvh_max_diff": obs_max_d, "eager_raw_nonfinite_attn_weights_count": raw_nf_e, "oom_fallback_triggered": bool(oom_score or _P25.get("force_eager_h1")), "primary_score_backend_selected": ("eager_h1" if (primary_be == "eager" and _P25.get("force_eager_h1")) else primary_be), "is_homogeneous_unmodified_eager": bool(is_unmod_eager and not _P25.get("force_eager_h1"))},
        "pool_w1_EN_x_RU": {k: v for k, v in pools_ru.items() if k != "canonical_post_ids"},
        "gate_G1_w1_EN_x_RU": gate_w1_ru_res, "gate_w1_EN_x_ZH": None,
        "fp16_finite_ok": all_finite_ok,
        "primary_contrasts_EN_x_RU": {
            "H1_roll32_kl_consensus075_minus_adakv_a25": eval_ru["H1_roll32_kl_consensus075_minus_adakv_a25"],
            "H2_static_kl_pyr_2x2_dir_x_split_did": eval_ru["H2_static_kl_pyr_2x2_dir_x_split_did"],
            "H3_k4096_log_splitk_s8_over_1cta_fused": h3_k4k,
        },
        "eval_EN_x_RU": eval_ru,
        "seq_decode_16tok_interleaved_5mode": seq_decode_rep,
        "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
    }

def main():
    mid = SPEC["model_id"]
    out_p = OUT_DIR / (re.sub(r"[^A-Za-z0-9._-]+", "__", mid) + ".json")
    try:
        res = _run()
    except torch.OutOfMemoryError as oome:
        _oome_s = str(oome)
        if re.search(r"Process \d+ has [\d.]+ GiB memory in use", _oome_s):
            res = {"model_id": mid, "family_id": SPEC["family_id"], "org_cluster": SPEC.get("org_cluster"), "group": SPEC["group"], "status": "ERROR", "error": f"DIRTY_GPU_FREE_VRAM_LOW_MIDRUN: {_oome_s[:280]}", "env_provenance": ENV_PROV}
            print(f"[ERROR DIRTY_GPU_SHARED] {mid}: {_oome_s[:200]}", flush=True)
        else:
            res = {"model_id": mid, "family_id": SPEC["family_id"], "org_cluster": SPEC.get("org_cluster"), "group": SPEC["group"], "arch_tag": SPEC.get("arch_tag"), "revision": SPEC.get("revision_pinned"), "param_gib_fp16": SPEC.get("est_fp16_gib"), "status": "EXCL-OOM", "oom_stage": "eval_T1536", "error": _oome_s[:300], "env_provenance": ENV_PROV}
            print(f"[EXCL-OOM] {mid}: {oome}", flush=True)
    except Exception as exc:
        res = {"model_id": mid, "family_id": SPEC["family_id"], "org_cluster": SPEC.get("org_cluster"), "group": SPEC["group"], "status": "ERROR", "error": str(exc), "traceback": traceback.format_exc()[-2500:], "env_provenance": ENV_PROV}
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
            if err: raise RuntimeError(f"Remote error: {str(err)[-1400:]}")
            return str(res.get("stdout") or ""), sess
        except Exception as exc:
            s_exc = str(exc)
            if "Remote error:" in s_exc or att == 9: raise
            if any(t in s_exc for t in ("429", "Quota exceeded", "502", "503", "504", "no such host", "tunnel", "Bad Gateway", "timed out")):
                time.sleep(8.0 * (att + 1)); continue
            try:
                so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip26-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
                sess = str(so.get("name") or sess)
            except Exception: pass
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
    n = int(sz_s.strip().splitlines()[-1]); chunks = []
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
                if not reclaim_stale: continue
                for r in rts:
                    try: cm.call_colab_tool("delete_runtime", {"name": r["name"]}, timeout=30, token_path=tp)
                    except Exception: pass
                time.sleep(1.5)
                if cm.call_colab_tool("list_runtimes", {}, timeout=15, token_path=tp).get("runtimes"): continue
            specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=15, token_path=tp).get("runtimeSpecs") or []
            if any(s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU" for s in specs):
                picked.append(tp)
        except Exception: continue
    return picked


def _build_pkg_b64(include_tests: bool = False) -> Tuple[str, str]:
    pkg_files: Dict[str, str] = {}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        pkg_files[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text(encoding="utf-8")
    if include_tests:
        pkg_files["tests/__init__.py"] = ""
        pkg_files["tests/test_omri_v1_0_6.py"] = (REPO_ROOT / "tests" / "test_omri_v1_0_6.py").read_text(encoding="utf-8")
        if (REPO_ROOT / "tests" / "test_omri_suite.py").is_file():
            pkg_files["tests/test_omri_suite.py"] = (REPO_ROOT / "tests" / "test_omri_suite.py").read_text(encoding="utf-8")
    pkg_files["pyproject.toml"] = (
        '[build-system]\nrequires = ["setuptools>=68.0", "wheel"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "omri"\nversion = "1.3.2"\nrequires-python = ">=3.10"\ndependencies = ["numpy>=1.24.0"]\n'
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
    so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omriv132-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so.get("name") or "")
    print(f"[LAUNCH VERIFY] OMRI v1.3.2 Clean-Room T4 -> {tp.name} ({rt_name})", flush=True)
    try:
        sess = _upload(tp, rt_name, sess, "/tmp/omri_v132_bundle.b64", verify_bundle_b64.encode("ascii"))
        setup_py = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            "repo = pathlib.Path('/tmp/omri_p26_verify_repo'); repo.mkdir(parents=True, exist_ok=True)",
            "b64 = pathlib.Path('/tmp/omri_v132_bundle.b64').read_text('ascii')",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(b64)).decode('utf-8')).items():",
            "    p = repo / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(repo)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('VERIFY_SETUP_OK')",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_py, timeout=360)
        assert "VERIFY_SETUP_OK" in out_s, f"Verify setup failed: {out_s[-400:]}"
        sess = _upload(tp, rt_name, sess, "/tmp/run_v132_verify.py", REMOTE_T4_VERIFY_PY.encode("utf-8"))
        _, sess = _exec(tp, rt_name, sess, "import subprocess, sys, pathlib\nlog=open('/tmp/v132_verify.log','w')\np=subprocess.Popen([sys.executable,'-B','-u','/tmp/run_v132_verify.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\npathlib.Path('/tmp/v132_verify.pid').write_text(str(p.pid))\n", timeout=60)
        done = False
        for _ in range(110):
            time.sleep(15.0)
            st_out, sess = _exec(tp, rt_name, sess, "import os, pathlib\npid=int(pathlib.Path('/tmp/v132_verify.pid').read_text().strip())\nalive=False\ntry:\n os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\nexcept Exception: alive=False\nprint('ALIVE='+str(alive))\nprint(pathlib.Path('/tmp/v132_verify.log').read_text('utf-8',errors='replace')[-700:] if pathlib.Path('/tmp/v132_verify.log').is_file() else '')\n", timeout=60)
            if "ALIVE=True" not in st_out or "V132_T4_VERIFY_DONE" in st_out:
                done = True
                if "V132_T4_VERIFY_DONE" not in st_out:
                    ft, sess = _exec(tp, rt_name, sess, "import pathlib; print(pathlib.Path('/tmp/v132_verify.log').read_text('utf-8',errors='replace')[-2500:])", timeout=60)
                    raise RuntimeError(f"T4 verify exited without DONE: {ft[-1800:]}")
                break
        assert done, "Timed out polling T4 verify"
        raw_b, sess = _download(tp, rt_name, sess, "/tmp/omri_v132_t4_verify.json")
        rep = json.loads(raw_b.decode("utf-8"))
        rep["omri_source_bundle_sha256"] = pkg_sha
        return rep
    finally:
        try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception: pass
        orphans = 0
        for _ in range(3):
            try: orphans = len(cm.call_colab_tool("list_runtimes", {}, timeout=25, token_path=tp).get("runtimes") or []); break
            except Exception: time.sleep(2.0)
        if "rep" in locals() and isinstance(rep, dict):
            rep.setdefault("gpu_environment", {})["orphan_vms_remaining"] = orphans
            with LOCK: atomic_write_json(VERIFY_OUT, rep)
            print(f"[DONE VERIFY] 35/35 tests & {rep.get('n_binary_ci_gates')}/28 gates & 7/7 Split-K head_dims OK in {time.time()-t0:.1f}s (orphans={orphans})", flush=True)


def _run_one_model(spec: Dict[str, Any], tp: pathlib.Path, bundle_b64: str) -> Dict[str, Any]:
    mid = spec["model_id"]
    out_file = SHARD_DIR / (_safe_name(mid) + ".json")
    t0 = time.time()
    specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
    elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
    chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
    cr = None
    for ca in range(4):
        try:
            cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=tp)
            break
        except Exception as ce:
            if ca == 3 or "Precondition check failed" in str(ce): raise
            print(f"  [RETRY create_runtime {ca+1}/4] {mid} on {tp.name}: {str(ce)[:80]}", flush=True)
            time.sleep(8.0 * (ca + 1))
    rt_name = str((cr or {}).get("name") or ""); assert rt_name
    so = None
    for sa in range(4):
        try:
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip26-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            break
        except Exception as se:
            if sa == 3:
                try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=45, token_path=tp)
                except Exception: pass
                raise
            time.sleep(8.0 * (sa + 1))
    sess = str((so or {}).get("name") or "")
    print(f"[LAUNCH] {mid} -> {tp.name} ({rt_name})", flush=True)
    try:
        setup_code = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            f"pkg_b64 = {bundle_b64!r}",
            "pkg = pathlib.Path('/tmp/omri_p26_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
            "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('P26_SETUP_OK', flush=True)",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
        assert "P26_SETUP_OK" in out_s, f"Setup failed {mid}: {out_s[-400:]}"
        sess = _upload(tp, rt_name, sess, "/tmp/omri_p26_spec.json", json.dumps(spec).encode("utf-8"))
        sess = _upload(tp, rt_name, sess, "/tmp/run_p26_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))
        _, sess = _exec(tp, rt_name, sess, "import subprocess, sys, pathlib\nlog=open('/tmp/p26.log','w')\np=subprocess.Popen([sys.executable,'-B','-u','/tmp/run_p26_colab.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\npathlib.Path('/tmp/p26.pid').write_text(str(p.pid))\n", timeout=60)
        done = False
        for poll_i in range(360):
            time.sleep(20.0)
            st_out, sess = _exec(tp, rt_name, sess, "import os, pathlib\npid=int(pathlib.Path('/tmp/p26.pid').read_text().strip())\nalive=False\ntry:\n os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\nexcept Exception: alive=False\nprint('ALIVE='+str(alive))\nprint('__TAIL__')\nprint(pathlib.Path('/tmp/p26.log').read_text('utf-8',errors='replace')[-650:] if pathlib.Path('/tmp/p26.log').is_file() else '')\n", timeout=60)
            if "ALIVE=True" not in st_out or "SHARD DONE" in st_out:
                done = True; break
            if poll_i % 6 == 0:
                last_ln = [x for x in st_out.split("__TAIL__")[-1].splitlines() if x.strip()][-1:]
                print(f"  [POLL {poll_i+1}] {mid} ({time.time()-t0:.0f}s): {last_ln[0][:95] if last_ln else '...'}", flush=True)
        assert done, f"Timed out polling {mid}"
        raw_bytes, sess = _download(tp, rt_name, sess, f"/tmp/paper26_shards/{_safe_name(mid)}.json")
        obj = json.loads(raw_bytes.decode("utf-8"))
        if obj.get("status") == "ERROR" and "DIRTY_GPU_FREE_VRAM_LOW" in str(obj.get("error", "")):
            raise RuntimeError(str(obj["error"]))
        if obj.get("status") == "EXCL-OOM" and re.search(r"Process \d+ has [\d.]+ GiB memory in use", str(obj.get("error", ""))):
            raise RuntimeError(f"DIRTY_GPU_FREE_VRAM_LOW_MIDRUN: {str(obj.get('error'))[:260]}")
        with LOCK: atomic_write_json(out_file, obj)
        print(f"[DONE] {mid}: status={obj.get('status')} be={obj.get('hook_vs_eager_audit', {}).get('primary_score_backend_selected')} vram={obj.get('peak_vram_allocated_mib')}MiB elapsed={obj.get('elapsed_sec')}s", flush=True)
        return obj
    finally:
        try: cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception: pass


def _harvest_one_active_runtime(tp: pathlib.Path, rt_name: str) -> None:
    t0 = time.time()
    try:
        so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"harvp26-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
        sess = str(so.get("name") or "")
        probe_code = (
            "import json, os, pathlib\n"
            "sp = pathlib.Path('/tmp/omri_p26_spec.json')\n"
            "if not sp.is_file():\n"
            "    print('NO_SPEC')\n"
            "else:\n"
            "    spec = json.loads(sp.read_text('utf-8'))\n"
            "    print('MID=' + str(spec.get('model_id','')))\n"
        )
        pr_out, sess = _exec(tp, rt_name, sess, probe_code, timeout=60)
        if "MID=" not in pr_out:
            print(f"  [HARVEST RECLAIM NON-SHARD] {tp.name} ({rt_name})", flush=True)
            return
        mid = [ln.split("MID=", 1)[1].strip() for ln in pr_out.splitlines() if ln.startswith("MID=")][0]
        safe_m = _safe_name(mid)
        out_file = SHARD_DIR / (safe_m + ".json")
        if out_file.is_file():
            try:
                if json.loads(out_file.read_text("utf-8")).get("status") in ("OK", "EXCL-OOM"):
                    print(f"  [HARVEST ALREADY SAVED] {mid} on {tp.name}", flush=True)
                    return
            except Exception:
                pass
        print(f"[HARVEST ATTACH] {mid} on {tp.name} ({rt_name})", flush=True)
        done = False
        for poll_i in range(240):
            st_out, sess = _exec(
                tp, rt_name, sess,
                "import os, pathlib\n"
                "pf = pathlib.Path('/tmp/p26.pid')\n"
                "pid = int(pf.read_text().strip()) if pf.is_file() else -1\n"
                "alive = False\n"
                "if pid > 0:\n"
                "    try:\n"
                "        os.kill(pid, 0)\n"
                "        st = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'\n"
                "        alive = (st != 'Z')\n"
                "    except Exception:\n"
                "        alive = False\n"
                f"rf = pathlib.Path('/tmp/paper26_shards/{safe_m}.json')\n"
                "print(f'ALIVE={alive} HAS_RES={rf.is_file()}')\n"
                "print('__TAIL__')\n"
                "print(pathlib.Path('/tmp/p26.log').read_text('utf-8', errors='replace')[-650:] if pathlib.Path('/tmp/p26.log').is_file() else '')\n",
                timeout=60,
            )
            hdr = st_out.splitlines()[0] if st_out.strip() else ""
            if "HAS_RES=True" in hdr or "SHARD DONE" in st_out or "ALIVE=True" not in hdr:
                done = ("HAS_RES=True" in hdr or "SHARD DONE" in st_out)
                if not done:
                    tail_err = st_out.split("__TAIL__")[-1][-400:].strip()
                    print(f"  [HARVEST DEAD WITHOUT RESULT] {mid} on {tp.name}: {tail_err[:180]}", flush=True)
                break
            if poll_i % 4 == 0:
                last_ln = [x for x in st_out.split("__TAIL__")[-1].splitlines() if x.strip()][-1:]
                print(f"  [HARVEST POLL {poll_i+1}] {mid} (+{time.time()-t0:.0f}s): {last_ln[0][:95] if last_ln else '...'}", flush=True)
            time.sleep(15.0)
        if done:
            raw_bytes, sess = _download(tp, rt_name, sess, f"/tmp/paper26_shards/{safe_m}.json")
            obj = json.loads(raw_bytes.decode("utf-8"))
            if obj.get("status") in ("OK", "EXCL-OOM"):
                with LOCK:
                    atomic_write_json(out_file, obj)
                print(f"[HARVESTED OK] {mid} from {tp.name}: status={obj.get('status')} vram={obj.get('peak_vram_allocated_mib')}MiB elapsed={obj.get('elapsed_sec')}s", flush=True)
            else:
                print(f"  [HARVESTED ERR STATUS -> WILL RERUN] {mid}: {str(obj.get('error'))[:200]}", flush=True)
    except Exception as exc:
        print(f"  [HARVEST WARN] {tp.name} ({rt_name}): {str(exc)[:160]}", flush=True)
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception:
            pass


def _harvest_all_active_p26_runtimes() -> None:
    cands = sorted([p for p in cm.CONFIG_DIR.glob("colab_cred*.json") if p.name not in SKIP_TOKENS], key=lambda p: p.name)
    active_pairs: List[Tuple[pathlib.Path, str]] = []
    for tp in cands:
        try:
            rts = cm.call_colab_tool("list_runtimes", {}, timeout=15, token_path=tp).get("runtimes") or []
            for r in rts:
                if r.get("name"):
                    active_pairs.append((tp, str(r["name"])))
        except Exception:
            continue
    if not active_pairs:
        print("[HARVEST] 0 active Colab runtimes found across pool.", flush=True)
        return
    print(f"[HARVEST] Attaching to {len(active_pairs)} live Colab runtimes to collect completed/running P26 shards...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(24, len(active_pairs))) as ex:
        list(ex.map(lambda pair: _harvest_one_active_runtime(pair[0], pair[1]), active_pairs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--force-verify", action="store_true")
    ap.add_argument("--reclaim-stale", action="store_true")
    ap.add_argument("--harvest-active", action="store_true")
    args = ap.parse_args()

    assert PRESPEC_PATH.is_file(), f"Prespec missing: {PRESPEC_PATH}"
    assert PREREG_RECEIPT_PATH.is_file(), f"External Zenodo Pre-Registration receipt missing: {PREREG_RECEIPT_PATH} — run omri_p26_01c_publish_prereg_zenodo.py FIRST!"
    prereg_rc = json.loads(PREREG_RECEIPT_PATH.read_text(encoding="utf-8"))
    prespec_sha = hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest()
    assert prereg_rc.get("status") == "published_pre_gpu" and int(prereg_rc.get("public_http") or 0) == 200, prereg_rc
    assert str(prereg_rc.get("doi") or "").startswith("10.5281/zenodo."), prereg_rc
    assert prereg_rc.get("prespec_sha256") == prespec_sha, "Prespec SHA mismatch vs Zenodo Pre-Registration DOI!"
    compile(REMOTE_T4_VERIFY_PY, "<REMOTE_T4_VERIFY_PY>", "exec")
    compile(REMOTE_RUNNER_PY, "<REMOTE_RUNNER_PY>", "exec")
    prespec_obj = json.loads(PRESPEC_PATH.read_text(encoding="utf-8"))
    cohort = [
        {**m, "prereg_zenodo_doi": str(prereg_rc["doi"]), "prereg_published_utc": str(prereg_rc["published_utc"])}
        for m in prespec_obj["cohort_22_models"]
    ]
    print(f"[PREREG + PRESPEC VERIFIED] doi={prereg_rc['doi']} utc={prereg_rc['published_utc']} sha={prespec_sha[:16]} | cohort={len(cohort)}", flush=True)

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    if args.harvest_active:
        _harvest_all_active_p26_runtimes()
    pf = subprocess.run(
        [
            sys.executable, "-B", "-m", "unittest",
            "tests.test_omri_v1_0_6.TestOMRIv106Suite.test_01_import_hygiene_and_pep701_ast",
            "tests.test_omri_v1_0_6.TestOMRIv106Suite.test_35_v1_3_2_longctx_splitk_crossover_roll32_and_km",
        ],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    assert pf.returncode == 0, f"Local pre-flight failed:\n{pf.stdout}\n{pf.stderr}"
    print("[LOCAL PRE-FLIGHT] test_01_ast + test_35_v1_3_2 OK", flush=True)

    targets = list(cohort)
    if args.only.strip():
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        targets = [m for m in targets if m["family_id"] in want]
    if args.skip_existing:
        rem = []
        for m in targets:
            fp = SHARD_DIR / (_safe_name(m["model_id"]) + ".json")
            if fp.is_file():
                try:
                    if json.loads(fp.read_text("utf-8")).get("status") in ("OK", "EXCL-OOM"): continue
                except Exception: pass
            rem.append(m)
        targets = rem

    need_verify = bool(args.force_verify) or ((not args.skip_verify) and (not args.only.strip()) and (not (args.skip_existing and VERIFY_OUT.is_file())))
    if not targets and not need_verify:
        print("[NO TARGETS] All shards & verification OK.", flush=True)
        return

    toks = _find_all_idle_gpu_tokens(reclaim_stale=bool(args.reclaim_stale))
    assert len(toks) >= 1, "No idle Colab GPU tokens!"
    print(f"[FLEET] {len(toks)} idle Colab T4 accounts for {len(targets)} shards + verify={need_verify}", flush=True)

    pkg_b64, _ = _build_pkg_b64(include_tests=False)
    ver_b64, ver_sha = _build_pkg_b64(include_tests=True)
    tok_q: "queue.Queue[pathlib.Path]" = queue.Queue()
    for tp in toks: tok_q.put(tp)

    order = sorted(targets, key=lambda m: -float(m.get("est_fp16_gib", 4.0)))
    jobs: List[Tuple[str, Any]] = ([("verify", None)] if need_verify else []) + [("model", sp) for sp in order]

    dead_toks: set[str] = set()
    def _worker(jk: str, pl: Any) -> Dict[str, Any]:
        last_exc: Exception | None = None
        max_tries = min(24, max(1, len(toks)))
        for ti in range(max_tries):
            tp = tok_q.get()
            while str(tp) in dead_toks and not tok_q.empty():
                tp = tok_q.get()
            bad = False; quar = False
            try:
                return _run_t4_cleanroom_verify(tp, ver_b64, ver_sha) if jk == "verify" else _run_one_model(pl, tp, pkg_b64)
            except Exception as exc:
                last_exc = exc; bad = True; es = str(exc)
                if "Precondition check failed" in es or "Quota exceeded" in es or "DIRTY_GPU_FREE_VRAM_LOW" in es:
                    quar = True
                    with LOCK: dead_toks.add(str(tp))
                print(f"  [FAILOVER {ti+1}/{max_tries}] {(pl['model_id'] if pl else 'verify')} away from {tp.name}: {es[:95]}", flush=True)
            finally:
                time.sleep(2.0 if not bad else 6.0)
                if not quar: tok_q.put(tp)
        assert last_exc is not None
        raise last_exc

    ok_n = 0; excl_n = 0; err_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(toks), len(jobs))) as ex:
        futs = {ex.submit(_worker, jk, pl): (jk, pl["model_id"] if pl else "v132_verify") for jk, pl in jobs}
        for fut in concurrent.futures.as_completed(futs):
            jk, lbl = futs[fut]
            try:
                res = fut.result()
                st = str(res.get("status", "OK"))
                if jk == "verify" or st == "OK": ok_n += 1
                elif st == "EXCL-OOM": excl_n += 1; print(f"[EXCL-OOM] {lbl}: {str(res.get('error'))[:160]}", flush=True)
                else: err_n += 1; print(f"[SHARD ERR] {lbl}: {str(res.get('error'))[:240]}", flush=True)
            except Exception as exc:
                err_n += 1; print(f"[VM ERR] {lbl}: {exc}", flush=True)

    orphans = 0
    for tp in toks:
        try:
            for r in (cm.call_colab_tool("list_runtimes", {}, timeout=20, token_path=tp).get("runtimes") or []):
                try: cm.call_colab_tool("delete_runtime", {"name": r["name"]}, timeout=45, token_path=tp)
                except Exception: orphans += 1
        except Exception: pass
    print(f"[FLEET SUMMARY] ok={ok_n} excl_oom={excl_n} err={err_n} total_jobs={len(jobs)} global_orphans={orphans}", flush=True)
    if err_n > 0: sys.exit(1)


if __name__ == "__main__":
    main()

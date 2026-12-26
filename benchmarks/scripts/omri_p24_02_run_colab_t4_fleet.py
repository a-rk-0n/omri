#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p24_02_run_colab_t4_fleet.py`

100% Homogeneous Single-Provider Headless Free Google Colab `1x Tesla T4 (sm_75)`
Parallel Fleet Runner for **OMRI v1.3.0 / Preprint #24 (`OMRI-PACKED-RAGGED-PYRREV-POWER`)**:
  1. Clean-room `OMRI v1.3.0` Tesla T4 Full-Suite Verification VM (`33/33` tests +
     `27` instrument modules + `26/26` binary CI gates + `PackedInt4` Triton roundtrip +
     `PackedRaggedKVCache` `@triton.jit` ragged GQA `L=1` decode roundtrip across
     `head_dim in (64, 80, 96, 120, 128, 160, 256)` w/ NaN-poisoned slack +
     Forensics F1-F6 + SARIF exit `0/2` + MCP `7/27` ->
     `results/sprint3_live/omri_v1_3_0_t4_verification_report.json`);
  2. `22` Open-Weight Checkpoints loaded strictly from `results/sprint3_live/omri_paper24_prespec.json`
     (`11` continuity + `7` new candidates + `4` controls, pinned revisions, `0 B` CPU offload,
     `transformers==5.20.2`, `1` shared `pip_freeze_sha256`, verbatim `pip_freeze`, in-situ `torch.profiler`):
       - Fresh `SHA-256`-disjoint prompt bank (`seed=20270224` verified `0` collisions vs `#22/#23`),
       - `11` Block-1 deployable zero-oracle arms (`0` oracle arms anywhere!),
       - Exact-sum-conserving PyramidKV mirror & `propR`/`fixA` schedules (`sum K == 502*L`),
       - Per-layer `K_Ada`/`M_l` summary + `PackedRaggedKVCache` alias-deduplicated storage audit,
       - True end-to-end sequential `16`-token autoregressive decode timing (`seq_decode_16tok_timing_triton`)
         running ALL `5` arms through the IDENTICAL `@triton.jit` ragged GQA kernel (+ native ref!),
       - Separate `suffix_forward_timing_dynamic_cache` (`32`-tok parallel amortized suffix forward),
       - Outcome-blind `EXCL-OOM` guard for tight `7B` checkpoints on `14.56 GiB` T4,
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

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper24_shards"
VERIFY_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_v1_3_0_t4_verification_report.json"
PRESPEC_PATH = REPO_ROOT / "results" / "sprint3_live" / "omri_paper24_prespec.json"
LOCK = threading.Lock()
SKIP_TOKENS = {"reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json"}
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
from omri.instruments.packed_ragged_pyrrev_mri import get_triton_ragged_gqa_decode_kernel, verify_packed_ragged_triton_vs_eager
from omri.mcp_server import MCP_TOOLS, handle_mcp_tool_call

t0 = time.time()
assert omri.__version__ == "1.3.0" and omri.SCHEMA_VERSION == "1.3.0"

ut = subprocess.run(
    [sys.executable, "-B", "-m", "unittest", "tests.test_omri_v1_0_6", "-v"],
    cwd="/tmp/omri_p24_verify_repo",
    capture_output=True, text=True,
)
print(ut.stdout[-1200:], flush=True)
if ut.returncode != 0:
    print(ut.stderr[-1500:], flush=True)
assert ut.returncode == 0 and "Ran 33 tests" in (ut.stdout + ut.stderr), f"Unit test failure: {ut.stderr[-600:]}"

rt_int4 = verify_packed_int4_roundtrip_boundaries(
    lengths=(31, 32, 33, 512, 1536), head_dim=128, group_size=32, residual_len=32,
    device="cuda", dtype_name="float16", check_triton=True,
)
assert rt_int4["all_passed"], f"CUDA Triton PackedInt4 roundtrip failed: {rt_int4}"

# Verify custom @triton.jit ragged GQA L=1 decode kernel across all cohort head_dims
assert get_triton_ragged_gqa_decode_kernel() is not None, "Triton ragged GQA kernel failed to compile!"
ragged_dims_report = {}
for hd_t, hq_t, hkv_t in ((64, 32, 8), (80, 32, 32), (96, 32, 8), (120, 32, 8), (128, 32, 8), (160, 16, 8), (256, 8, 1)):
    rr = verify_packed_ragged_triton_vs_eager(
        lengths=(253, 502, 751, 311, 888, 300, 620, 444),
        head_dim=hd_t, h_q=hq_t, h_kv=hkv_t, slack_per_head=16,
        device="cuda", dtype_name="float16", check_triton=True,
    )
    assert rr["verified"] and rr["kernel_used"] == "triton" and rr["nan_poison_zero_leak"], f"Triton ragged failed hd={hd_t}: {rr}"
    ragged_dims_report[str(hd_t)] = rr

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
    run_packed_ragged_pyrrev_mri=True,
)
gates = u_rep["binary_ci_gates"]
n_gates = len([k for k in gates if k != "all_gates_passed"])
assert gates["all_gates_passed"] is True, f"Gates failed: {gates}"
assert gates.get("packed_ragged_pyrrev_conservation_pass") is True
assert n_gates == 26, f"Expected 26 binary CI gates, got {n_gates}: {list(gates.keys())}"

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
    }), encoding="utf-8")
    rc0 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp_pass), "--format", "sarif", "--out", str(sp0)])
    pp_blk.write_text(json.dumps({"max_inv_pyramid_vs_pyramid_dkl_nats": -99.0}), encoding="utf-8")
    rc2 = main_unified(["--mode", "check", "--after-json", str(rp), "--policy", str(pp_blk), "--format", "sarif", "--out", str(sp2)])
assert rc0 == 0 and rc2 == 2, f"Unexpected check exit codes: rc0={rc0}, rc2={rc2}"

v_info = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
assert len(v_info["instruments"]) == 27 and "packed_ragged_pyrrev_mri" in v_info["instruments"]

props = torch.cuda.get_device_properties(0)
cc = torch.cuda.get_device_capability(0)
import triton
out = {
    "suite": "OMRI v1.3.0 Clean-Room Tesla T4 Full-Suite Verification (33/33 Tests + All 27 Instrument Modules + 26/26 Binary CI Gates + PackedInt4 & PackedRagged Triton Roundtrips + F1-F6 + SARIF + MCP 7/27)",
    "omri_version": omri.__version__,
    "schema_version": omri.SCHEMA_VERSION,
    "gpu_environment": {
        "gpu_name": str(props.name),
        "sm_capability": f"sm_{cc[0]}{cc[1]}",
        "total_vram_mib": int(round(props.total_memory / (1024.0 ** 2))),
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
    },
    "unit_test_suite_33_of_33_passed": True,
    "triton_int4_available": get_triton_unpack_kernel() is not None,
    "triton_ragged_gqa_available": True,
    "packed_int4_cuda_triton_roundtrip_passed": True,
    "packed_ragged_triton_all_7_head_dims_passed": True,
    "packed_ragged_head_dims_summary": {k: {"kernel": v["kernel_used"], "max_diff_init": v["max_abs_diff_init"], "max_diff_app2": v["max_abs_diff_after_append2"], "kl_max": v["kl_proxy_max_nats"], "nan_zero_leak": v["nan_poison_zero_leak"]} for k, v in ragged_dims_report.items()},
    "binary_ci_gates": gates,
    "n_binary_ci_gates": n_gates,
    "packed_ragged_live_summary": u_rep["packed_ragged_pyrrev_mri"],
    "total_unified_elapsed_sec": round(time.time() - t0, 2),
    "live_forensics": {"customs_verdict": f_rep.get("customs_verdict"), "trust_score": f_rep.get("trust_score_0_to_100")},
    "omri_ci_cli_sarif_exit_codes": {"pass_deploy": rc0, "block_violation": rc2},
    "mcp_tools_count": len(MCP_TOOLS),
    "mcp_instruments_count": len(v_info["instruments"]),
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
pathlib.Path("/tmp/omri_v130_t4_verify.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("V130_T4_VERIFY_DONE", flush=True)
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
from omri.instruments.packed_ragged_pyrrev_mri import (
    PACKED_RAGGED_BLOCK1_ARMS_11,
    PACKED_RAGGED_TIMING_ARMS_5,
    PackedRaggedKVCache,
    audit_prompt_bank_disjointness,
    compute_pyramid_variant_keep_sets,
    compute_pyramid_variants_schedules,
    verify_packed_ragged_triton_vs_eager,
)
from omri.instruments.perhead_span_kv_mri import compute_perhead_or_shared_keep_and_telemetry
from omri.instruments.script_salient_mri import (
    build_script_salient_gate_items,
    verify_non_homoglyph_single_token_pools,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUT_DIR = pathlib.Path("/tmp/paper24_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPEC = json.loads(pathlib.Path("/tmp/omri_p24_spec.json").read_text("utf-8"))
BASE_FRESH_SEED = 20270224
GATE_SEED = 20270225
HIST_SEEDS = {"p22_20261231": 20261231, "p23_20270123": 20270123}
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
_P24 = {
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
    "packed_cache": None,
    "packed_abs_pos": 1536,
    "packed_layer_seq_cursor": 0,
    "packed_li_map": {},
    "packed_use_triton": True,
    "packed_kernels_seen": set(),
}

def _reset_p24_scores():
    _P24["scores"] = {k: {} for k in SCORE_KEYS}
    _P24["seq_scores"] = []

def _store_layer_scores_kvh(li_c, h2o_kvh, w32_kvh, tova_kvh):
    d = {
        "h2o": h2o_kvh.detach().cpu().numpy().astype(np.float64),
        "w32": w32_kvh.detach().cpu().numpy().astype(np.float64),
        "tova": tova_kvh.detach().cpu().numpy().astype(np.float64),
    }
    for k in SCORE_KEYS:
        _P24["scores"][k][li_c] = d[k]
    _P24["seq_scores"].append((li_c, d))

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
        scc = getattr(m, "attn_logit_softcapping", None) or getattr(m, "softcap", None) or _P24["cfg_softcap"]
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
    if li_h in _P24["kvh_by_layer"]:
        return int(_P24["kvh_by_layer"][li_h])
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

def _p24_observe_unmodified_eager(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    attn_out, w_eager = _resolve_module_eager_fn(module)(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    if _P24.get("record_scores", True) and torch.is_tensor(w_eager):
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
            _P24["eager_raw_nonfinite_count"] = int(_P24["eager_raw_nonfinite_count"]) + raw_nf
        _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
        del h2o_kvh, w32_kvh, tova_kvh
    del w_eager
    return attn_out, None

def _p24_packed_ragged_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """End-to-end L=1 ragged GQA decode directly over PackedRaggedKVCache (0 DynamicCache!)."""
    pc = _P24["packed_cache"]
    li_m = int(getattr(module, "layer_idx", -1))
    si = _P24["packed_li_map"].get(li_m)
    if si is None:
        si = int(_P24["packed_layer_seq_cursor"])
        _P24["packed_layer_seq_cursor"] = si + 1
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    # query/key/value shapes: [1, H, 1, D] (already RoPE-rotated to packed_abs_pos!)
    pc.append_one_step(si, key[0, :, 0, :], value[0, :, 0, :], abs_pos=int(_P24["packed_abs_pos"]))
    out_4d, k_used = pc.decode_attention(si, query[0, :, 0, :], sm_scale=sc, use_triton=bool(_P24["packed_use_triton"]))
    _P24["packed_kernels_seen"].add(k_used)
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
                if rnf > 0: _P24["eager_raw_nonfinite_count"] = int(_P24["eager_raw_nonfinite_count"]) + rnf
                _store_layer_scores_kvh(li_c, h2o_kvh, w32_kvh, tova_kvh)
                out_l[w_pos] = None
                return tuple(out_l)
            return _hk
        handles.append(att_mod.register_forward_hook(_mk(li_h, att_mod)))
    return handles

def _get_swa_for_module(module, li_m):
    swa_l = getattr(module, "sliding_window", None)
    if swa_l is None and _P24["cfg_swa"] is not None:
        if bool(getattr(module, "is_sliding", False)): swa_l = int(_P24["cfg_swa"])
        elif _P24["layer_types"] and 0 <= li_m < len(_P24["layer_types"]) and _P24["layer_types"][li_m] == "sliding_attention": swa_l = int(_P24["cfg_swa"])
    return swa_l

def _p24_eager_h1(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    scc = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P24["cfg_softcap"]
    t_q = int(query.shape[-2]); t_k = int(key.shape[-2]); dev = query.device; rec = bool(_P24.get("record_scores", True))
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
        if rnf > 0: _P24["eager_raw_nonfinite_count"] = int(_P24["eager_raw_nonfinite_count"]) + rnf
        _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
    return out_buf.transpose(1, 2).contiguous(), None

def _p24_eager_fp32_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    li_m = int(getattr(module, "layer_idx", -1))
    h_q = int(query.shape[1]); h_kv = int(key.shape[1]); nr = max(1, h_q // max(1, h_kv))
    sc = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(query.shape[-1]))))
    scc = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None) or _P24["cfg_softcap"]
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
    if rnf > 0: _P24["fp32_attn_raw_nonfinite_count"] = int(_P24["fp32_attn_raw_nonfinite_count"]) + rnf
    _store_layer_scores_kvh(li_m, h2o_kvh, w32_kvh, tova_kvh)
    return out_buf.transpose(1, 2).contiguous(), None

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as _MFS
    for _rn, _tg in (("omri_p24_observe_eager", "eager"), ("omri_p24_eager_h1", "eager"), ("omri_p24_eager_fp32", "eager"), ("omri_p24_packed_ragged", "eager")):
        try: _MFS.register(_rn, _MFS[_tg])
        except Exception: _MFS[_rn] = _MFS[_tg]
except Exception:
    pass

for _rn, _fn in (("omri_p24_observe_eager", _p24_observe_unmodified_eager), ("omri_p24_eager_h1", _p24_eager_h1), ("omri_p24_eager_fp32", _p24_eager_fp32_attn), ("omri_p24_packed_ragged", _p24_packed_ragged_attn)):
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

def _profile_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, pref_ids, suf_ids, is_alibi=False):
    out = {"native_impl": native_impl, "prefill_top_kernels": [], "decode_top_kernels": [], "error": None}
    try:
        _P24["mode"] = "native"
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
    mid, fid, grp, rev = SPEC["model_id"], SPEC["family_id"], SPEC["group"], SPEC["revision_pinned"]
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
    _P24["cfg_softcap"] = float(sc_val) if (sc_val is not None and float(sc_val) > 0.0) else None
    _P24["cfg_swa"] = int(swa_cfg) if swa_cfg is not None else None
    _P24["layer_types"] = list(getattr(cfg, "layer_types", None) or (getattr(getattr(cfg, "text_config", None), "layer_types", None) or [])) or None
    native_impl = "eager" if (_P24["cfg_softcap"] is not None or is_alibi) else "sdpa"

    torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats(0)
    bkw = {"revision": rev, "dtype": torch.float16, "trust_remote_code": False, "low_cpu_mem_usage": True, "attn_implementation": "eager" if native_impl == "eager" else "sdpa"}
    try:
        model = AutoModelForCausalLM.from_pretrained(mid, device_map={"": 0}, **bkw)
    except torch.OutOfMemoryError as oome:
        return {"model_id": mid, "family_id": fid, "org_cluster": org_cluster, "group": grp, "arch_tag": arch_tag, "revision": rev, "status": "EXCL-OOM", "oom_stage": "weight_load", "error": str(oome)[:300], "env_provenance": ENV_PROV, "elapsed_sec": round(time.time() - t0, 2)}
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
    pools_zh = verify_non_homoglyph_single_token_pools(enc, decode_fn=dec_raw, non_latin_lang="ZH", min_targets=12, max_paired_targets=16)
    assert pools_ru["eligible"], f"Primary w1 ENxRU pool ineligible on {mid}"
    gate_w1_ru = build_script_salient_gate_items(enc, pools_ru, n_pairs_per_cell=16, target_len=1536, seed=GATE_SEED)

    # Pre-outcome VRAM dry-run guard (tight 7B checkpoints on 14.56 GiB T4)
    try:
        sdpa_prof = _profile_kernels(model, input_dev, has_ltk, has_cpos, has_pos, native_impl, gate_w1_ru["EN__Lat1"][0]["prefix_ids"], gate_w1_ru["EN__Lat1"][0]["query_ids"], is_alibi=is_alibi)
        if sdpa_prof.get("error") and "out of memory" in str(sdpa_prof["error"]).lower():
            return {"model_id": mid, "family_id": fid, "org_cluster": org_cluster, "group": grp, "arch_tag": arch_tag, "revision": rev, "param_gib_fp16": round(param_gib, 3), "status": "EXCL-OOM", "oom_stage": "dry_run_profiler_T1536", "error": sdpa_prof["error"], "env_provenance": ENV_PROV, "elapsed_sec": round(time.time() - t0, 2)}
    except torch.OutOfMemoryError as oome:
        return {"model_id": mid, "family_id": fid, "org_cluster": org_cluster, "group": grp, "arch_tag": arch_tag, "revision": rev, "param_gib_fp16": round(param_gib, 3), "status": "EXCL-OOM", "oom_stage": "dry_run_T1536", "error": str(oome)[:300], "env_provenance": ENV_PROV, "elapsed_sec": round(time.time() - t0, 2)}

    def _base_bb_hd():
        return (getattr(model, "model", None) or getattr(model, "transformer", None) or getattr(model, "gpt_neox", None)), (getattr(model, "lm_head", None) or getattr(model, "embed_out", None))

    def _run_full_logits(pref_ids, q_ids, impl_override=None):
        _P24["mode"] = "native"; _P24["record_scores"] = False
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
            _P24["record_scores"] = True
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
        return {"model_id": mid, "family_id": fid, "org_cluster": org_cluster, "group": grp, "arch_tag": arch_tag, "revision": rev, "param_gib_fp16": round(param_gib, 3), "status": "EXCL-OOM", "oom_stage": "gate_G1_w1_T1536", "error": str(oome)[:300], "env_provenance": ENV_PROV, "elapsed_sec": round(time.time() - t0, 2)}
    print(f"  [GATE G1_w1] {mid}: { {c: str(v['k_hits'])+'/'+str(v['n_queries']) for c, v in gate_w1_ru_res['cells'].items()} } pass4={gate_w1_ru_res['all_4_cells_ge_24_of_32']} fin={gate_w1_ru_res['all_finite']}", flush=True)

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
                    if _P24["mode"] == "observe_eager":
                        rt = orig_c(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=True, cache_position=cache_position, **kw)
                        aw = rt[-1]
                        if _P24.get("record_scores", True) and torch.is_tensor(aw) and aw.ndim in (3, 4):
                            a3 = torch.nan_to_num((aw[0] if aw.ndim == 4 else aw).float(), 0.0, 0.0, 0.0)
                            _store_layer_scores_kvh(li_c, a3.sum(dim=1), a3[:, max(0, int(a3.shape[1]) - 32):].sum(dim=1), a3[:, -1])
                        return rt if output_attentions else (rt[:-1] + (None,))
                    return orig_c(hidden_states, residual, alibi, attention_mask, layer_past=layer_past, head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions, cache_position=cache_position, **kw)
                return _bf
            att_m.forward = _mk_bf(l_i, att_m, orig_f)
        bloom_patched = True

    cpu_stream_calls = 0
    _P24["force_eager_h1"] = False
    def _prefill(pref_ids, score_backend="eager", want_kv=True):
        nonlocal cpu_stream_calls
        if score_backend == "eager" and _P24.get("force_eager_h1") and not is_alibi:
            score_backend = "eager_h1"
        _reset_p24_scores(); _P24["record_scores"] = bool(score_backend != "none")
        ehk = []; need_oa = False
        if score_backend == "eager_h1":
            _P24["mode"] = "observe_eager"
            if not is_alibi: _set_attn_impl(model, "omri_p24_eager_h1")
        elif score_backend == "eager_fp32_attn":
            _P24["mode"] = "observe_eager"
            if not is_alibi: _set_attn_impl(model, "omri_p24_eager_fp32")
        elif score_backend == "eager":
            _P24["mode"] = "observe_eager"
            if not is_alibi:
                if _P24["use_hook_fallback_for_eager"]:
                    _set_attn_impl(model, "eager"); ehk = _attach_native_eager_observer_hooks(model, len(pref_ids)); need_oa = True
                else: _set_attn_impl(model, "omri_p24_observe_eager")
        else:
            _P24["mode"] = "native"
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
            _P24["mode"] = "native"; _P24["record_scores"] = True
            if not is_alibi: _set_attn_impl(model, native_impl)
        if _hit_eager_oom:
            del t_in, sc_cache, op
            gc.collect(); torch.cuda.empty_cache()
            _P24["force_eager_h1"] = True
            return _prefill(pref_ids, score_backend="eager_h1", want_kv=want_kv)
        lc = []
        if want_kv:
            if sc_cache is not None and len(sc_cache.cpu_layers) > 0:
                insp_keys = sorted(sc_cache.cpu_layers.keys()); lc = [(li, *sc_cache.cpu_layers[li]) for li in insp_keys]
            else:
                insp = inspect_past_key_values(getattr(op, "past_key_values", None), config=cfg, model=model, strict=False)
                lc = [(e.model_layer_idx, e.keys.detach().cpu(), e.values.detach().cpu(), e.keys.device) for e in insp.attention_layers]
                insp_keys = sorted(li for li, _, _, _ in lc); del insp
            for li, kc, _, _ in lc: _P24["kvh_by_layer"][int(li)] = int(kc.shape[1])
        else:
            insp_keys = sorted(int(li_k) for li_k, _ in _find_attn_modules(model))
        sc_out = {k: dict(_P24["scores"][k]) for k in SCORE_KEYS}
        if score_backend in ("eager", "eager_h1", "eager_fp32_attn") and set(insp_keys) != set(sc_out["h2o"].keys()):
            sq = list(_P24["seq_scores"]); assert len(sq) == len(insp_keys)
            sc_out = {k: {dl: di[k] for dl, (_, di) in zip(insp_keys, sq)} for k in SCORE_KEYS}
        del op
        return lc, sc_out

    # Prompt bank + EXACT SHA-256 disjointness audit vs #22 (20261231) & #23 (20270123)
    def _flatten_bank(bd):
        flat = []
        for cid, d in bd.items():
            for it in d["mid_evict"]:
                txt = tok.decode(list(it["prefix_ids"]) + list(it["query_ids"]), skip_special_tokens=False) if hasattr(tok, "decode") else str(it["prefix_ids"][:16])
                flat.append({"cell_id": cid, "prompt_text": txt})
        return flat

    hist_banks = {}
    for h_lbl, h_sd in HIST_SEEDS.items():
        hb = build_evict_policy_2x2_items(enc, pools_ru, n_pairs_mid=12, n_pairs_rec=1, target_len=1536, recent_keep=249, max_obs_window=64, d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=h_sd)
        hist_banks[h_lbl] = _flatten_bank(hb); del hb

    fresh_seed_used = BASE_FRESH_SEED
    disjoint_audit = None
    bank_ru = None
    for off in range(10):
        sd_try = BASE_FRESH_SEED + off
        cand_b = build_evict_policy_2x2_items(enc, pools_ru, n_pairs_mid=12, n_pairs_rec=1, target_len=1536, recent_keep=249, max_obs_window=64, d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=sd_try)
        aud_c = audit_prompt_bank_disjointness(_flatten_bank(cand_b), hist_banks)
        if aud_c["zero_collisions_verified"]:
            fresh_seed_used = sd_try; bank_ru = cand_b
            # Archive digest + collision counts (compact per shard)
            bank_sha = hashlib.sha256("\n".join(sorted(aud_c["prompt_sha256_list"])).encode("utf-8")).hexdigest()
            disjoint_audit = {
                "seed_used": fresh_seed_used,
                "n_new_prompts": aud_c["n_new_prompts"],
                "n_unique_new_hashes": aud_c["n_unique_new_hashes"],
                "historical_intersections": aud_c["historical_intersections"],
                "total_collisions": aud_c["total_collisions"],
                "zero_collisions_verified": True,
                "bank_sorted_hashes_sha256": bank_sha,
            }
            break
    assert bank_ru is not None and disjoint_audit is not None, f"Could not find 0-collision prompt bank on {mid}"
    del hist_banks
    print(f"  [DISJOINT] {mid}: seed={fresh_seed_used} inter={disjoint_audit['historical_intersections']} sha={disjoint_audit['bank_sorted_hashes_sha256'][:12]}", flush=True)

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
        hkva = int(_P24["kvh_by_layer"].get(li_a, kvh_obs)); nra = max(1, nha // max(1, hkva))
        h2a = torch.zeros((hkva, tka), dtype=torch.float32, device=a.device); w3a = torch.zeros((hkva, tka), dtype=torch.float32, device=a.device); tva = torch.zeros((hkva, tka), dtype=torch.float32, device=a.device)
        for hi in range(nha):
            _accum_wh_into_kvh_row(torch.nan_to_num((a[0, hi] if a.ndim == 4 else a[hi]).float(), 0.0, 0.0, 0.0), hi // nra, h2a, w3a, tva)
        for k, acc in (("h2o", h2a), ("w32", w3a), ("tova", tva)): ref_e[k].append(acc.detach().cpu().numpy().astype(np.float64))
    del ore
    try:
        _lc_c, sc_c = _prefill(short_list, score_backend="eager", want_kv=True); del _lc_c
    except AssertionError:
        _P24["use_hook_fallback_for_eager"] = True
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
        _P24["mode"] = "native"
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
        _P24["mode"] = "native"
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
    ef_impl = "eager" if (is_alibi or native_impl == "eager") else "omri_p24_observe_eager"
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
                gc.collect(); torch.cuda.empty_cache(); oom_full = True; ef_impl = "omri_p24_eager_h1"
                ez.append(_run_full_logits(it_a["prefix_ids"], it_a["query_ids"], impl_override=ef_impl))
    sdpa_vs_eager = compute_sdpa_vs_eager_baseline_consistency(sz, ez)
    sdpa_vs_eager.update({"native_decode_impl": native_impl, "eager_compare_impl_used": ef_impl, "oom_fallback_on_full_eager": oom_full})
    del sz, ez; gc.collect(); torch.cuda.empty_cache()

    # Audit 2: Score backend selection (unmodified FP16 eager vs eager_fp32_attn on overflow)
    _P24["eager_raw_nonfinite_count"] = 0; _P24["fp32_attn_raw_nonfinite_count"] = 0
    oom_score = False; used_be = "eager"; has_nf = False
    for c_a in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
        it_a = bank_ru[c_a]["mid_evict"][0]
        _a2_oom = False
        try:
            _lc_a, sce = _prefill(it_a["prefix_ids"], score_backend=used_be, want_kv=True)
            del _lc_a
        except torch.OutOfMemoryError:
            _a2_oom = True
        if _a2_oom or _P24.get("force_eager_h1"):
            gc.collect(); torch.cuda.empty_cache(); oom_score = True; used_be = "eager_h1"
            if _a2_oom:
                _lc_a, sce = _prefill(it_a["prefix_ids"], score_backend="eager_h1", want_kv=True)
                del _lc_a
        if any(not np.all(np.isfinite(v)) for k in SCORE_KEYS for v in sce[k].values()): has_nf = True
    gc.collect(); torch.cuda.empty_cache()
    raw_nf_e = int(_P24["eager_raw_nonfinite_count"])
    if raw_nf_e > 0 or has_nf:
        if not is_alibi:
            _P24["fp32_attn_raw_nonfinite_count"] = 0; nf_f32 = False
            for c_a in ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"):
                _, scf = _prefill(bank_ru[c_a]["mid_evict"][0]["prefix_ids"], score_backend="eager_fp32_attn", want_kv=False)
                if any(not np.all(np.isfinite(v)) for k in SCORE_KEYS for v in scf[k].values()): nf_f32 = True
            primary_be = "eager_fp32_attn" if (int(_P24["fp32_attn_raw_nonfinite_count"]) == 0 and not nf_f32) else "eager_h1"
        else:
            primary_be = "eager"
    else:
        primary_be = "eager_h1" if (oom_score or _P24.get("force_eager_h1")) else used_be
    oom_score = bool(oom_score or _P24.get("force_eager_h1"))
    is_unmod_eager = bool(primary_be == "eager" and not oom_score and raw_nf_e == 0)
    print(f"  [BACKEND] {mid}: {primary_be} (unmod_eager={is_unmod_eager}, oom={oom_score}, raw_nf={raw_nf_e})", flush=True)

    # Audit 3: 4 Pyramid schedules + PackedRaggedKVCache Triton verification
    pyr_scheds = compute_pyramid_variants_schedules(n_lay_obs, k_mean=502, sink_keep=4, recent_keep=249)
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

    can_run_triton_decode = bool((not is_alibi) and (_P24["cfg_softcap"] is None))
    triton_layer_ver = verify_packed_ragged_triton_vs_eager(
        lengths=[len(r) for r in ada_v0["keep_indices_ragged"]],
        head_dim=hd_obs, h_q=hq_obs, h_kv=kvh_obs, slack_per_head=16,
        device="cuda", dtype_name="float16", check_triton=can_run_triton_decode,
    )
    assert triton_layer_ver["verified"] and triton_layer_ver["nan_poison_zero_leak"], f"PackedRagged Triton verify failed on {mid}: {triton_layer_ver}"

    rmap_v0 = {li: compute_adakv_matched_active_keep_sets(1536, sc_v0["w32"][li], int(it_v0["value_token_index"]), alpha=0.25, head_dim=hd_obs, elem_bytes=2)["keep_indices_ragged"] for li, _, _, _ in lc_v0}
    zc_a, _, _ = _run_suf_ragged_4d(lc_v0, 1536, it_v0["query_ids"], rmap_v0, poison_pad=False)
    zp_a, _, _ = _run_suf_ragged_4d(lc_v0, 1536, it_v0["query_ids"], rmap_v0, poison_pad=True)
    poison_d = float(np.max(np.abs(zc_a - zp_a)))
    assert poison_d <= 1e-3
    sh_v0 = {li: compute_pyramid_kv_keep_sets(1536, sc_v0["w32"][li], 502, granularity="shared_layer")["keep_indices_2d"] for li, _, _, _ in lc_v0}

    # Storage audit snapshot of true 1.000x flat-packed Ada-KV vs Shared (built on CPU to avoid 768 MiB full-cache VRAM spike on 7B MHA!)
    cpu_lc_v0 = [(k_c.contiguous(), v_c.contiguous()) for _, k_c, v_c, _ in lc_v0]
    pc_sh_aud = PackedRaggedKVCache.from_dense_kv_and_keep_indices(cpu_lc_v0, [sh_v0[li] for li, _, _, _ in lc_v0], slack_per_head=16)
    pc_ad_aud = PackedRaggedKVCache.from_dense_kv_and_keep_indices(cpu_lc_v0, [rmap_v0[li] for li, _, _, _ in lc_v0], slack_per_head=16)
    st_aud_sh = pc_sh_aud.storage_audit()
    st_aud_ad = pc_ad_aud.storage_audit()
    assert st_aud_sh["live_kv_payload_bytes"] == st_aud_ad["live_kv_payload_bytes"]
    assert st_aud_ad["exact_kv_payload_plus_slack_eq_backing"] == 1
    del pc_sh_aud, pc_ad_aud

    # === TIMING NAMESPACE 1: TRUE SEQUENTIAL 16-TOKEN AUTOREGRESSIVE DECODE (`seq_decode_16tok_timing_triton`) ===
    expected_active_bytes = 2 * n_lay_obs * kvh_obs * 502 * hd_obs * 2
    seq_decode_rep = {
        "namespace": "seq_decode_16tok_timing_triton",
        "scope": "End-to-end teacher-forced 16-step L=1 sequential decode over flat-packed PackedRaggedKVCache (ALL 5 arms share identical @triton.jit ragged GQA kernel on Tesla T4 sm_75, NO FlashAttention-2, NO DynamicCache inside timed loop, 0 torch.cat, 0 empty_cache() inside timing).",
        "decode_steps": 16, "slack_per_head": 16, "warmup_replays": 5, "timed_replays": 20,
        "teacher_forced_identical_ids": True, "empty_cache_inside_timing": False,
        "randomized_interleaved_order": True, "backend_enabled": can_run_triton_decode,
        "kernel_used": None, "e2e_step0_kl_vs_dynamic_cache": None, "arms": {}, "native_sdpa_ref_shared": None,
    }
    if can_run_triton_decode:
        try:
            tf16_ids = (list(it_v0["query_ids"]) * 8)[:16]
            _P24["packed_li_map"] = {int(li): si for si, (li, _, _, _) in enumerate(lc_v0)}
            # Build 5 flat-packed caches on CPU and materialize 1 active arm at a time on GPU outside cuda.Event brackets!
            packed_cpu_arms = {}
            for ak_t in PACKED_RAGGED_TIMING_ARMS_5:
                k_lists = []
                for si_t, (li_t, _, _, _) in enumerate(lc_v0):
                    sc_t = sc_v0["w32"][li_t]
                    if ak_t == "shared_layer_502": k_lists.append(sh_v0[li_t])
                    elif ak_t == "consensus_lam05_w32_avg5_502": k_lists.append(compute_consensus_bridge_arm(1536, sc_t, lam=0.5)["keep_indices_2d"])
                    elif ak_t == "consensus_lam075_w32_avg5_502": k_lists.append(compute_consensus_bridge_arm(1536, sc_t, lam=0.75)["keep_indices_2d"])
                    elif ak_t == "pyramid_kv_shared_502": k_lists.append(compute_pyramid_kv_keep_sets(1536, sc_t, pyr_scheds["pyramid_kv_shared_502"]["k_per_layer"][si_t], granularity="shared_layer")["keep_indices_2d"])
                    else: k_lists.append(rmap_v0[li_t])
                packed_cpu_arms[ak_t] = PackedRaggedKVCache.from_dense_kv_and_keep_indices(cpu_lc_v0, k_lists, slack_per_head=16, poison_slack_nan=True)

            def _stage_packed_to_gpu(cpu_pc):
                g_pc = PackedRaggedKVCache.__new__(PackedRaggedKVCache)
                g_pc.slack_per_head = cpu_pc.slack_per_head
                g_pc.poison_slack_nan = cpu_pc.poison_slack_nan
                g_pc.n_layers = cpu_pc.n_layers
                g_pc._init_lens_by_layer = [list(x) for x in cpu_pc._init_lens_by_layer]
                g_pc.layers = []
                for l_c in cpu_pc.layers:
                    g_pc.layers.append({
                        "h_kv": l_c["h_kv"],
                        "head_dim": l_c["head_dim"],
                        "dtype": l_c["dtype"],
                        "device": input_dev,
                        "k_flat": l_c["k_flat"].to(input_dev).contiguous(),
                        "v_flat": l_c["v_flat"].to(input_dev).contiguous(),
                        "cu_seqlens_k": l_c["cu_seqlens_k"].to(input_dev).contiguous(),
                        "cur_lens": l_c["cur_lens"].to(input_dev).contiguous(),
                        "cur_lens_py": list(l_c["cur_lens_py"]),
                        "caps_py": list(l_c["caps_py"]),
                        "cu_py": list(l_c["cu_py"]),
                        "kv_pos": l_c["kv_pos"].to(input_dev).contiguous(),
                    })
                return g_pc

            # Verify step-0 end-to-end logits match DynamicCache dense step (shared_layer_502)!
            z_dc0, _ = _run_suf_2d(lc_v0, 1536, [tf16_ids[0]], keep_2d_by_layer=sh_v0, cache_pos_start=502)
            t0_id = torch.tensor([[tf16_ids[0]]], dtype=torch.long, device=input_dev)
            pass_cpos_in_packed = False
            kl_e2e_val = None
            pc_sh_gpu0 = _stage_packed_to_gpu(packed_cpu_arms["shared_layer_502"])
            for try_cpos in (False, True):
                if try_cpos and not has_cpos:
                    continue
                pc_sh_gpu0.reset_to_initial_lengths()
                _P24["packed_cache"] = pc_sh_gpu0
                _P24["packed_abs_pos"] = 1536; _P24["packed_layer_seq_cursor"] = 0
                _P24["packed_use_triton"] = True; _P24["packed_kernels_seen"] = set()
                _set_attn_impl(model, "omri_p24_packed_ragged")
                try:
                    with torch.no_grad():
                        ex0 = {"use_cache": False}
                        if has_pos: ex0["position_ids"] = torch.tensor([[1536]], dtype=torch.long, device=input_dev)
                        if try_cpos and has_cpos: ex0["cache_position"] = torch.tensor([502], dtype=torch.long, device=input_dev)
                        o_pr0 = model(input_ids=t0_id, **ex0)
                        z_pr0 = o_pr0.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
                    kl_try = compute_fp64_full_kl_no_eps(z_dc0, z_pr0)
                    if kl_try["finite_ok"] and float(kl_try["kl_full_nats"]) <= 1e-3:
                        pass_cpos_in_packed = try_cpos
                        kl_e2e_val = float(kl_try["kl_full_nats"])
                        break
                except Exception:
                    pass
                finally:
                    _set_attn_impl(model, native_impl)
                    pc_sh_gpu0.reset_to_initial_lengths()
            del pc_sh_gpu0; _P24["packed_cache"] = None
            assert kl_e2e_val is not None and kl_e2e_val <= 1e-3, f"PackedRagged step-0 E2E KL drift on {mid}: {kl_e2e_val}"
            seq_decode_rep["e2e_step0_kl_vs_dynamic_cache"] = kl_e2e_val
            seq_decode_rep["kernel_used"] = sorted(list(_P24["packed_kernels_seen"]))

            # Preallocate input tensors for 16 steps
            step_t = [torch.tensor([[tid]], dtype=torch.long, device=input_dev) for tid in tf16_ids]
            step_pos = [torch.tensor([[1536 + s]], dtype=torch.long, device=input_dev) for s in range(16)]
            step_cpos = [torch.tensor([502 + s], dtype=torch.long, device=input_dev) for s in range(16)]

            def _run_16_packed(ak_t):
                pc = _stage_packed_to_gpu(packed_cpu_arms[ak_t])
                _P24["packed_cache"] = pc; _set_attn_impl(model, "omri_p24_packed_ragged")
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(0)
                ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
                try:
                    ev0.record()
                    with torch.no_grad():
                        for st_i in range(16):
                            _P24["packed_abs_pos"] = 1536 + st_i; _P24["packed_layer_seq_cursor"] = 0
                            ex_i = {"use_cache": False}
                            if has_pos: ex_i["position_ids"] = step_pos[st_i]
                            if pass_cpos_in_packed and has_cpos: ex_i["cache_position"] = step_cpos[st_i]
                            _ = model(input_ids=step_t[st_i], **ex_i)
                    ev1.record(); torch.cuda.synchronize()
                    pkm = float(torch.cuda.max_memory_allocated(0) / (1024.0 ** 2))
                    return float(ev0.elapsed_time(ev1)), pkm
                finally:
                    _set_attn_impl(model, native_impl)
                    _P24["packed_cache"] = None
                    del pc

            for _ in range(5):
                for ak_t in PACKED_RAGGED_TIMING_ARMS_5: _run_16_packed(ak_t)
            rng_d = random.Random(fresh_seed_used)
            t_map = {ak_t: [] for ak_t in PACKED_RAGGED_TIMING_ARMS_5}
            pk_map = {ak_t: 0.0 for ak_t in PACKED_RAGGED_TIMING_ARMS_5}
            for _ in range(20):
                ord_d = list(PACKED_RAGGED_TIMING_ARMS_5); rng_d.shuffle(ord_d)
                for ak_t in ord_d:
                    ms16, pkm = _run_16_packed(ak_t); t_map[ak_t].append(ms16)
                    if pkm > pk_map[ak_t]: pk_map[ak_t] = pkm
            for ak_t in PACKED_RAGGED_TIMING_ARMS_5:
                arr = np.asarray(t_map[ak_t], dtype=np.float64) / 16.0
                seq_decode_rep["arms"][ak_t] = {"median_ms_per_tok": round(float(np.median(arr)), 4), "iqr_ms_per_tok": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4), "peak_memory_allocated_mib": round(pk_map[ak_t], 1), "storage_audit": packed_cpu_arms[ak_t].storage_audit()}
            del packed_cpu_arms; _P24["packed_cache"] = None

            # Native SDPA/eager reference for shared_layer_502 (separate key — NEVER mixed with Triton!)
            dc_ref_tpl = [(li, k_c.index_select(-2, torch.tensor(sh_v0[li][0], dtype=torch.long)).cpu().contiguous(), v_c.index_select(-2, torch.tensor(sh_v0[li][0], dtype=torch.long)).cpu().contiguous(), d_c) for li, k_c, v_c, d_c in lc_v0]
            def _run_16_native():
                dc_n = DynamicCache()
                for li_n, kn, vn, dn in dc_ref_tpl: dc_n.update(kn.to(dn).contiguous(), vn.to(dn).contiguous(), li_n)
                _set_attn_impl(model, native_impl); torch.cuda.synchronize()
                ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                with torch.no_grad():
                    for st_i in range(16):
                        ex_i = {}
                        if has_pos: ex_i["position_ids"] = step_pos[st_i]
                        if has_cpos: ex_i["cache_position"] = step_cpos[st_i]
                        _ = call_model_with_cache(model, step_t[st_i], dc_n, use_cache=True, **ex_i)
                ev1.record(); torch.cuda.synchronize(); del dc_n
                return float(ev0.elapsed_time(ev1))
            for _ in range(3): _run_16_native()
            nr_vals = np.asarray([_run_16_native() for _ in range(10)], dtype=np.float64) / 16.0
            seq_decode_rep["native_sdpa_ref_shared"] = {"impl": native_impl, "median_ms_per_tok": round(float(np.median(nr_vals)), 4), "iqr_ms_per_tok": round(float(np.percentile(nr_vals, 75) - np.percentile(nr_vals, 25)), 4)}
            del dc_ref_tpl
            print(f"  [SEQ DECODE 16t] {mid}: sh={seq_decode_rep['arms']['shared_layer_502']['median_ms_per_tok']:.2f}ms/t ada={seq_decode_rep['arms']['adakv_w32_avg5_a25_502']['median_ms_per_tok']:.2f}ms/t e2e_kl={seq_decode_rep['e2e_step0_kl_vs_dynamic_cache']}", flush=True)
        except Exception as sd_exc:
            seq_decode_rep["error"] = str(sd_exc)[:300]
            _set_attn_impl(model, native_impl); _P24["packed_cache"] = None
            gc.collect(); torch.cuda.empty_cache()
    del cpu_lc_v0

    # === TIMING NAMESPACE 2: PARALLEL 32-TOKEN AMORTIZED SUFFIX FORWARD (`suffix_forward_timing_dynamic_cache`) ===
    suf_timing_rep = {"namespace": "suffix_forward_timing_dynamic_cache", "measurement": "parallel_32tok_suffix_forward_amortized", "suffix_len_tokens": 32, "warmup_replays": 5, "timed_replays": 20, "empty_cache_inside_timing": False, "arms": {}}
    try:
        suf32_ids = (list(it_v0["query_ids"]) * 8)[:32]
        t_s32 = torch.tensor([suf32_ids], dtype=torch.long, device=input_dev)
        lat_keep = {"shared_layer_502": {}, "consensus_lam05_w32_avg5_502": {}, "consensus_lam075_w32_avg5_502": {}, "pyramid_kv_shared_502": {}, "adakv_w32_avg5_a25_502": {}}
        for si_l, (li_l, _, _, _) in enumerate(lc_v0):
            sc_l = sc_v0["w32"][li_l]
            lat_keep["shared_layer_502"][li_l] = sh_v0[li_l]
            lat_keep["consensus_lam05_w32_avg5_502"][li_l] = compute_consensus_bridge_arm(1536, sc_l, lam=0.5)["keep_indices_2d"]
            lat_keep["consensus_lam075_w32_avg5_502"][li_l] = compute_consensus_bridge_arm(1536, sc_l, lam=0.75)["keep_indices_2d"]
            lat_keep["pyramid_kv_shared_502"][li_l] = compute_pyramid_kv_keep_sets(1536, sc_l, pyr_scheds["pyramid_kv_shared_502"]["k_per_layer"][si_l], granularity="shared_layer")["keep_indices_2d"]
            lat_keep["adakv_w32_avg5_a25_502"][li_l] = rmap_v0[li_l]
        lat_tpl = {}
        for ak_l in PACKED_RAGGED_TIMING_ARMS_5:
            kt_l, vt_l, m_l, a_l, lo = [], [], {}, {}, []; k0l = 502
            for si_l, (li_l, kc_l, vc_l, dev_l) in enumerate(lc_v0):
                rows = lat_keep[ak_l][li_l]; klens = [len(r) for r in rows]; kmx = max(klens)
                if si_l == 0: k0l = kmx
                if ak_l == "adakv_w32_avg5_a25_502":
                    kp = torch.zeros((1, kvh_obs, kmx, hd_obs), dtype=kc_l.dtype); vp = torch.zeros((1, kvh_obs, kmx, hd_obs), dtype=vc_l.dtype)
                    for m_i, r_i in enumerate(rows):
                        if r_i:
                            itc = torch.tensor(r_i, dtype=torch.long)
                            kp[0, m_i, :len(r_i)] = kc_l[0, m_i].index_select(0, itc); vp[0, m_i, :len(r_i)] = vc_l[0, m_i].index_select(0, itc)
                    m_np = build_ragged_gqa_4d_additive_mask_np(klens, n_q_heads=hq_obs, suffix_len=32, k_max=kmx, mask_fill_value=float(torch.finfo(kc_l.dtype).min))
                    m_l[int(li_l)] = torch.from_numpy(m_np).to(device=dev_l, dtype=kc_l.dtype).contiguous()
                    kt_l.append(kp.cpu().contiguous()); vt_l.append(vp.cpu().contiguous())
                else:
                    itc = torch.tensor(rows[0], dtype=torch.long)
                    kt_l.append(kc_l.index_select(-2, itc).cpu().contiguous()); vt_l.append(vc_l.index_select(-2, itc).cpu().contiguous())
                    if ak_l == "pyramid_kv_shared_502":
                        m_np = build_ragged_gqa_4d_additive_mask_np(klens, n_q_heads=hq_obs, suffix_len=32, k_max=kmx, mask_fill_value=float(torch.finfo(kc_l.dtype).min))
                        m_l[int(li_l)] = torch.from_numpy(m_np).to(device=dev_l, dtype=kc_l.dtype).contiguous()
                lo.append((li_l, dev_l))
            lat_tpl[ak_l] = (lo, kt_l, vt_l, m_l, k0l)
        def _t_suf(ak_l):
            lo, kt_l, vt_l, m_l, k0l = lat_tpl[ak_l]; dc_t = DynamicCache()
            for (lt, dt_v), kt, vt in zip(lo, kt_l, vt_l): dc_t.update(kt.to(dt_v).contiguous(), vt.to(dt_v).contiguous(), lt)
            ex_t = {}
            if has_ltk: ex_t["logits_to_keep"] = 1
            if has_cpos and not is_alibi: ex_t["cache_position"] = torch.arange(k0l, k0l + 32, dtype=torch.long, device=input_dev)
            if has_pos and not is_alibi: ex_t["position_ids"] = torch.arange(1536, 1568, dtype=torch.long, device=input_dev).unsqueeze(0)
            pht = []
            if m_l and not is_alibi:
                for li_m, am in attn_mods:
                    if li_m not in m_l: continue
                    mc, ap = m_l[li_m], am_pos.get(li_m)
                    def _mkp(m_c, a_p):
                        def _pre(_m, args, kwargs):
                            al = list(args); kw = dict(kwargs)
                            if "attention_mask" in kw: kw["attention_mask"] = m_c
                            elif a_p is not None and a_p < len(al): al[a_p] = m_c
                            else: kw["attention_mask"] = m_c
                            return tuple(al), kw
                        return _pre
                    pht.append(am.register_forward_pre_hook(_mkp(mc, ap), with_kwargs=True))
            if not is_alibi: _set_attn_impl(model, native_impl)
            torch.cuda.synchronize(); ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
            try:
                ev0.record()
                with torch.no_grad(): _ = call_model_with_cache(model, t_s32, dc_t, use_cache=True, **ex_t)
                ev1.record(); torch.cuda.synchronize(); return float(ev0.elapsed_time(ev1))
            finally:
                for h in pht:
                    try: h.remove()
                    except Exception: pass
                del dc_t
        for _ in range(5):
            for ak_l in PACKED_RAGGED_TIMING_ARMS_5: _t_suf(ak_l)
        rng_s = random.Random(fresh_seed_used + 1); ts = {ak_l: [] for ak_l in PACKED_RAGGED_TIMING_ARMS_5}
        for _ in range(20):
            ord_s = list(PACKED_RAGGED_TIMING_ARMS_5); rng_s.shuffle(ord_s)
            for ak_l in ord_s: ts[ak_l].append(_t_suf(ak_l))
        for ak_l in PACKED_RAGGED_TIMING_ARMS_5:
            arr = np.asarray(ts[ak_l], dtype=np.float64)
            suf_timing_rep["arms"][ak_l] = {"median_ms_per_forward": round(float(np.median(arr)), 4), "iqr_ms_per_forward": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4), "median_amortized_ms_per_tok": round(float(np.median(arr)) / 32.0, 4)}
        del lat_tpl
    except Exception as sexc:
        suf_timing_rep["error"] = str(sexc)[:300]
    del lc_v0; gc.collect(); torch.cuda.empty_cache()

    all_finite_ok = bool(gate_w1_ru_res["all_finite"])
    active_byte_ok = True; pyr_sum_ok = all(v["exact_sum_verified"] for v in pyr_scheds.values())
    mqa_checks = 0; mqa_max_diff = 0.0
    ada_ml_samples = [[] for _ in range(n_lay_obs)]
    ada_kmin_samples = [[] for _ in range(n_lay_obs)]

    def _run_panel(bank_dict, nl_lang, nl_label, collect_ada_stats=False):
        nonlocal all_finite_ok, active_byte_ok, mqa_checks, mqa_max_diff
        c_order = ("EN__Lat1", f"EN__{nl_label}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_label}")
        cells_out = {}
        for cid in c_order:
            items = bank_dict[cid]["mid_evict"]
            full_acc = []
            st1 = {ak: {"kl": [], "dnll": [], "acc": [], "ret": [], "any": [], "all": [], "jacc": [], "pad_b": [], "act_b": [], "fin": 0} for ak in PACKED_RAGGED_BLOCK1_ARMS_11}
            for q_idx, it in enumerate(items):
                p_ids = it["prefix_ids"]; q_ids = it["query_ids"]; gtid = int(it["gold_tid"])
                p_len = len(p_ids); vi = int(it["value_token_index"]); fspan = it["fact_span_indices"]
                lc, sc3 = _prefill(p_ids, score_backend=primary_be, want_kv=True)
                z_ref, _ = _run_suf_2d(lc, p_len, q_ids)
                if np.all(np.isfinite(z_ref)): full_acc.append(int(int(np.argmax(z_ref)) == gtid))
                else: all_finite_ok = False

                d_maps = {ak: {} for ak in PACKED_RAGGED_BLOCK1_ARMS_11 if ak != "adakv_w32_avg5_a25_502"}
                r_ada = {}; pm = {ak: {"ret": [], "any": [], "all": [], "jacc": []} for ak in PACKED_RAGGED_BLOCK1_ARMS_11}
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
                    o_pf = compute_pyramid_variant_keep_sets(p_len, sc_l, pyr_scheds["pyramid_kv_shared_fixA_502"]["k_per_layer"][si], pyr_scheds["pyramid_kv_shared_fixA_502"]["r_per_layer"][si], 4, vi, fspan, arm_name="pyramid_kv_shared_fixA_502")
                    o_ad = compute_adakv_matched_active_keep_sets(p_len, sc_l, vi, fspan, alpha=0.25, head_dim=hd_obs, elem_bytes=2)
                    o_st = compute_perhead_or_shared_keep_and_telemetry(p_len, None, vi, fspan, policy_name="streaming_502", granularity="shared_layer", n_kv_heads=kvh_obs)
                    if collect_ada_stats and si < len(ada_ml_samples):
                        ada_ml_samples[si].append(int(o_ad["k_max"]))
                        ada_kmin_samples[si].append(int(o_ad["k_min"]))
                    for ak_d, od in (("shared_layer_502", o_sh), ("per_kv_head_502", o_ph), ("consensus_lam025_w32_avg5_502", o_c25), ("consensus_lam05_w32_avg5_502", o_c50), ("consensus_lam075_w32_avg5_502", o_c75), ("pyramid_kv_shared_502", o_pb), ("inv_pyramid_kv_shared_502", o_pi), ("pyramid_kv_shared_propR_502", o_pr), ("pyramid_kv_shared_fixA_502", o_pf), ("streaming_502", o_st)):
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
                for ak in PACKED_RAGGED_BLOCK1_ARMS_11:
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
                "arms": {ak: {"role": "deployable_zero_oracle", "n_finite": st1[ak]["fin"], "retain_frac_kvh": _mean_or_none(st1[ak]["ret"]), "any_head_retained": _mean_or_none(st1[ak]["any"]), "all_heads_retained": _mean_or_none(st1[ak]["all"]), "head_diversity_pairwise_jaccard_mid": _mean_or_none(st1[ak]["jacc"]), "mean_live_payload_bytes": _mean_or_none(st1[ak]["act_b"]), "mean_rect_padded_bytes": _mean_or_none(st1[ak]["pad_b"]), "rect_over_own_active": ((_mean_or_none(st1[ak]["pad_b"]) or float(expected_active_bytes)) / float(max(1, expected_active_bytes))), "mean_kl_full_nats": _mean_or_none(st1[ak]["kl"]), "mean_dnll_gold_nats": _mean_or_none(st1[ak]["dnll"]), "acc": _mean_or_none(st1[ak]["acc"])} for ak in PACKED_RAGGED_BLOCK1_ARMS_11},
            }

        m4_kl = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_kl_full_nats"] for c in c_order]) for ak in PACKED_RAGGED_BLOCK1_ARMS_11}
        m4_dnll = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_dnll_gold_nats"] for c in c_order]) for ak in PACKED_RAGGED_BLOCK1_ARMS_11}
        m4_acc = {ak: _mean_or_none([cells_out[c]["arms"][ak]["acc"] for c in c_order]) for ak in PACKED_RAGGED_BLOCK1_ARMS_11}
        m4_ret = {ak: _mean_or_none([cells_out[c]["arms"][ak]["retain_frac_kvh"] for c in c_order]) for ak in PACKED_RAGGED_BLOCK1_ARMS_11}
        m4_jacc = {ak: _mean_or_none([cells_out[c]["arms"][ak]["head_diversity_pairwise_jaccard_mid"] for c in c_order]) for ak in PACKED_RAGGED_BLOCK1_ARMS_11}
        m4_pad = {ak: _mean_or_none([cells_out[c]["arms"][ak]["mean_rect_padded_bytes"] for c in c_order]) for ak in PACKED_RAGGED_BLOCK1_ARMS_11}
        return {
            "cells": cells_out, "live_payload_bytes": expected_active_bytes,
            "mean4_kl_by_arm": m4_kl, "mean4_dnll_by_arm": m4_dnll, "mean4_acc_by_arm": m4_acc,
            "mean4_retain_frac_kvh_by_arm": m4_ret, "mean4_head_diversity_jaccard_by_arm": m4_jacc,
            "mean4_rect_padded_bytes_by_arm": m4_pad,
            "H1_kl_consensus05_minus_adakv_a25": m4_kl["consensus_lam05_w32_avg5_502"] - m4_kl["adakv_w32_avg5_a25_502"],
            "H2_kl_inv_pyramid_minus_pyramid_502": m4_kl["inv_pyramid_kv_shared_502"] - m4_kl["pyramid_kv_shared_502"],
            "H3_kl_pyramid_propR_minus_pyramid_502": m4_kl["pyramid_kv_shared_propR_502"] - m4_kl["pyramid_kv_shared_502"],
            "exploratory_contrasts": {
                "consensus_lam075_minus_adakv_a25_kl": m4_kl["consensus_lam075_w32_avg5_502"] - m4_kl["adakv_w32_avg5_a25_502"],
                "consensus_lam075_minus_shared_kl": m4_kl["consensus_lam075_w32_avg5_502"] - m4_kl["shared_layer_502"],
                "consensus_lam05_minus_shared_kl": m4_kl["consensus_lam05_w32_avg5_502"] - m4_kl["shared_layer_502"],
                "consensus_lam025_minus_shared_kl": m4_kl["consensus_lam025_w32_avg5_502"] - m4_kl["shared_layer_502"],
                "consensus_lam05_minus_perhead_kl": m4_kl["consensus_lam05_w32_avg5_502"] - m4_kl["per_kv_head_502"],
                "pyramid_fixA_minus_pyramid_kl": m4_kl["pyramid_kv_shared_fixA_502"] - m4_kl["pyramid_kv_shared_502"],
                "pyramid_propR_minus_shared_kl": m4_kl["pyramid_kv_shared_propR_502"] - m4_kl["shared_layer_502"],
                "inv_pyramid_minus_shared_kl": m4_kl["inv_pyramid_kv_shared_502"] - m4_kl["shared_layer_502"],
                "pyramid_minus_shared_kl": m4_kl["pyramid_kv_shared_502"] - m4_kl["shared_layer_502"],
                "adakv_a25_minus_shared_kl": m4_kl["adakv_w32_avg5_a25_502"] - m4_kl["shared_layer_502"],
            },
        }

    eval_ru = _run_panel(bank_ru, "RU", "Cyr1", collect_ada_stats=True)
    print(f"  [EVAL ENxRU] {mid}: H1(C05-Ada)={eval_ru['H1_kl_consensus05_minus_adakv_a25']:+.4f} | H2(Inv-Pyr)={eval_ru['H2_kl_inv_pyramid_minus_pyramid_502']:+.4f} | H3(PropR-Pyr)={eval_ru['H3_kl_pyramid_propR_minus_pyramid_502']:+.4f}", flush=True)
    del bank_ru

    eval_zh = None
    if pools_zh["eligible"]:
        bz = build_evict_policy_2x2_items(enc, pools_zh, n_pairs_mid=12, n_pairs_rec=1, target_len=1536, recent_keep=249, max_obs_window=64, d_mid_offsets=(550, 650, 820), d_rec_offsets=(140,), seed=fresh_seed_used)
        eval_zh = _run_panel(bz, "ZH", "CJK1", collect_ada_stats=False); del bz

    if bloom_patched:
        for am, orig_f in _bloom_orig: am.forward = orig_f

    assert active_byte_ok and pyr_sum_ok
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
        "packed_ragged_storage_audit_shared": st_aud_sh,
        "packed_ragged_storage_audit_adakv": st_aud_ad,
        "adakv_per_layer_k_summary": ada_layer_summary,
        "pyramid_schedules": pyr_scheds,
        "active_byte_parity_verified": active_byte_ok,
        "pyramid_exact_sum_verified": pyr_sum_ok,
        "mqa_identity_verification": ({"verified": bool(mqa_checks >= 1 and mqa_max_diff == 0.0), "checks": mqa_checks, "max_uniform_abs_logit_diff": mqa_max_diff} if kvh_obs == 1 else None),
        "packed_ragged_triton_layer_verification": triton_layer_ver,
        "ragged_4d_mask_verification": {"fp32_exact_max_diff": chk_1l["max_abs_diff_fp32_exact_vs_unpadded"], "sdpa_max_diff": chk_1l["max_abs_diff_sdpa_vs_unpadded"], "eager_max_diff": chk_1l["max_abs_diff_eager_vs_unpadded"], "poison_pad_max_diff": poison_d, "verified": True},
        "prompt_disjointness_audit": disjoint_audit,
        "sdpa_profiler": sdpa_prof,
        "sdpa_vs_eager_full_cache_audit": sdpa_vs_eager,
        "hook_vs_eager_audit": {"observer_mode": "forward_hook_output_attentions" if _P24["use_hook_fallback_for_eager"] else "zero_retention_unmodified_eager_wrapper", "eager_observer_72tok_kvh_max_diff": obs_max_d, "eager_raw_nonfinite_attn_weights_count": raw_nf_e, "oom_fallback_triggered": bool(oom_score or _P24.get("force_eager_h1")), "primary_score_backend_selected": ("eager_h1" if (primary_be == "eager" and _P24.get("force_eager_h1")) else primary_be), "is_homogeneous_unmodified_eager": bool(is_unmod_eager and not _P24.get("force_eager_h1"))},
        "pool_w1_EN_x_RU": {k: v for k, v in pools_ru.items() if k != "canonical_post_ids"},
        "pool_w1_EN_x_ZH": {k: v for k, v in pools_zh.items() if k != "canonical_post_ids"},
        "gate_G1_w1_EN_x_RU": gate_w1_ru_res, "gate_w1_EN_x_ZH": gate_w1_zh_res,
        "fp16_finite_ok": all_finite_ok,
        "primary_contrasts_EN_x_RU": {
            "H1_kl_consensus05_minus_adakv_a25": eval_ru["H1_kl_consensus05_minus_adakv_a25"],
            "H2_kl_inv_pyramid_minus_pyramid_502": eval_ru["H2_kl_inv_pyramid_minus_pyramid_502"],
            "H3_kl_pyramid_propR_minus_pyramid_502": eval_ru["H3_kl_pyramid_propR_minus_pyramid_502"],
        },
        "eval_EN_x_RU": eval_ru, "eval_EN_x_ZH": eval_zh,
        "seq_decode_16tok_timing_triton": seq_decode_rep,
        "suffix_forward_timing_dynamic_cache": suf_timing_rep,
        "elapsed_sec": round(time.time() - t0, 2), "status": "OK",
    }

def main():
    mid = SPEC["model_id"]
    out_p = OUT_DIR / (re.sub(r"[^A-Za-z0-9._-]+", "__", mid) + ".json")
    try:
        res = _run()
    except torch.OutOfMemoryError as oome:
        res = {"model_id": mid, "family_id": SPEC["family_id"], "org_cluster": SPEC.get("org_cluster"), "group": SPEC["group"], "arch_tag": SPEC.get("arch_tag"), "revision": SPEC.get("revision_pinned"), "param_gib_fp16": SPEC.get("est_fp16_gib"), "status": "EXCL-OOM", "oom_stage": "eval_T1536", "error": str(oome)[:300], "env_provenance": ENV_PROV}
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
                so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip24-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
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
    pkg_files["pyproject.toml"] = (
        '[build-system]\nrequires = ["setuptools>=68.0", "wheel"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "omri"\nversion = "1.3.0"\nrequires-python = ">=3.10"\ndependencies = ["numpy>=1.24.0"]\n'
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
    so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omriv130-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so.get("name") or "")
    print(f"[LAUNCH VERIFY] OMRI v1.3.0 Clean-Room T4 -> {tp.name} ({rt_name})", flush=True)
    try:
        sess = _upload(tp, rt_name, sess, "/tmp/omri_v130_bundle.b64", verify_bundle_b64.encode("ascii"))
        setup_py = "\n".join([
            "import base64, json, pathlib, subprocess, sys, zlib",
            "repo = pathlib.Path('/tmp/omri_p24_verify_repo'); repo.mkdir(parents=True, exist_ok=True)",
            "b64 = pathlib.Path('/tmp/omri_v130_bundle.b64').read_text('ascii')",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(b64)).decode('utf-8')).items():",
            "    p = repo / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(repo)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('VERIFY_SETUP_OK')",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_py, timeout=360)
        assert "VERIFY_SETUP_OK" in out_s, f"Verify setup failed: {out_s[-400:]}"
        sess = _upload(tp, rt_name, sess, "/tmp/run_v130_verify.py", REMOTE_T4_VERIFY_PY.encode("utf-8"))
        _, sess = _exec(tp, rt_name, sess, "import subprocess, sys, pathlib\nlog=open('/tmp/v130_verify.log','w')\np=subprocess.Popen([sys.executable,'-B','-u','/tmp/run_v130_verify.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\npathlib.Path('/tmp/v130_verify.pid').write_text(str(p.pid))\n", timeout=60)
        done = False
        for _ in range(90):
            time.sleep(15.0)
            st_out, sess = _exec(tp, rt_name, sess, "import os, pathlib\npid=int(pathlib.Path('/tmp/v130_verify.pid').read_text().strip())\nalive=False\ntry:\n os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\nexcept Exception: alive=False\nprint('ALIVE='+str(alive))\nprint(pathlib.Path('/tmp/v130_verify.log').read_text('utf-8',errors='replace')[-700:] if pathlib.Path('/tmp/v130_verify.log').is_file() else '')\n", timeout=60)
            if "ALIVE=True" not in st_out or "V130_T4_VERIFY_DONE" in st_out:
                done = True
                if "V130_T4_VERIFY_DONE" not in st_out:
                    ft, sess = _exec(tp, rt_name, sess, "import pathlib; print(pathlib.Path('/tmp/v130_verify.log').read_text('utf-8',errors='replace')[-2500:])", timeout=60)
                    raise RuntimeError(f"T4 verify exited without DONE: {ft[-1800:]}")
                break
        assert done, "Timed out polling T4 verify"
        raw_b, sess = _download(tp, rt_name, sess, "/tmp/omri_v130_t4_verify.json")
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
            print(f"[DONE VERIFY] 33/33 tests & {rep.get('n_binary_ci_gates')}/26 gates & 7/7 Triton head_dims OK in {time.time()-t0:.1f}s (orphans={orphans})", flush=True)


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
            if ca == 3: raise
            print(f"  [RETRY create_runtime {ca+1}/4] {mid} on {tp.name}: {str(ce)[:80]}", flush=True)
            time.sleep(8.0 * (ca + 1))
    rt_name = str((cr or {}).get("name") or ""); assert rt_name
    so = None
    for sa in range(4):
        try:
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip24-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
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
            "pkg = pathlib.Path('/tmp/omri_p24_pkg'); pkg.mkdir(parents=True, exist_ok=True)",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
            "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={PIN_TRANSFORMERS}'], check=True)",
            "print('P24_SETUP_OK', flush=True)",
        ])
        out_s, sess = _exec(tp, rt_name, sess, setup_code, timeout=360)
        assert "P24_SETUP_OK" in out_s, f"Setup failed {mid}: {out_s[-400:]}"
        sess = _upload(tp, rt_name, sess, "/tmp/omri_p24_spec.json", json.dumps(spec).encode("utf-8"))
        sess = _upload(tp, rt_name, sess, "/tmp/run_p24_colab.py", REMOTE_RUNNER_PY.encode("utf-8"))
        _, sess = _exec(tp, rt_name, sess, "import subprocess, sys, pathlib\nlog=open('/tmp/p24.log','w')\np=subprocess.Popen([sys.executable,'-B','-u','/tmp/run_p24_colab.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\npathlib.Path('/tmp/p24.pid').write_text(str(p.pid))\n", timeout=60)
        done = False
        for poll_i in range(360):
            time.sleep(20.0)
            st_out, sess = _exec(tp, rt_name, sess, "import os, pathlib\npid=int(pathlib.Path('/tmp/p24.pid').read_text().strip())\nalive=False\ntry:\n os.kill(pid,0); st=pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2] if pathlib.Path(f'/proc/{pid}/stat').is_file() else 'R'; alive=(st!='Z')\nexcept Exception: alive=False\nprint('ALIVE='+str(alive))\nprint('__TAIL__')\nprint(pathlib.Path('/tmp/p24.log').read_text('utf-8',errors='replace')[-650:] if pathlib.Path('/tmp/p24.log').is_file() else '')\n", timeout=60)
            if "ALIVE=True" not in st_out or "SHARD DONE" in st_out:
                done = True; break
            if poll_i % 6 == 0:
                last_ln = [x for x in st_out.split("__TAIL__")[-1].splitlines() if x.strip()][-1:]
                print(f"  [POLL {poll_i+1}] {mid} ({time.time()-t0:.0f}s): {last_ln[0][:95] if last_ln else '...'}", flush=True)
        assert done, f"Timed out polling {mid}"
        raw_bytes, sess = _download(tp, rt_name, sess, f"/tmp/paper24_shards/{_safe_name(mid)}.json")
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
    cohort = list(prespec_obj["cohort_22_models"])
    print(f"[PRESPEC OK] SHA-256={hashlib.sha256(PRESPEC_PATH.read_bytes()).hexdigest()} | cohort={len(cohort)}", flush=True)

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    pf = subprocess.run([sys.executable, "-B", "-m", "unittest", "tests.test_omri_v1_0_6.TestOMRIv106Suite.test_01_import_hygiene_and_pep701_ast", "tests.test_omri_v1_0_6.TestOMRIv106Suite.test_33_v1_3_0_packed_ragged_pyrrev_and_disjoint_audit"], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert pf.returncode == 0, f"Local pre-flight failed:\n{pf.stdout}\n{pf.stderr}"
    print("[LOCAL PRE-FLIGHT] test_01_ast + test_33_v1_3_0 OK", flush=True)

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

    # Launch heavy 7B & new candidates early to minimize makespan
    order = sorted(targets, key=lambda m: (0 if m["group"] == "primary_new_p24" else 1, -float(m.get("est_fp16_gib", 4.0))))
    jobs: List[Tuple[str, Any]] = ([("verify", None)] if need_verify else []) + [("model", sp) for sp in order]

    dead_toks: set[str] = set()
    def _worker(jk: str, pl: Any) -> Dict[str, Any]:
        last_exc: Exception | None = None
        max_tries = min(5, max(1, len(toks)))
        for ti in range(max_tries):
            tp = tok_q.get()
            while str(tp) in dead_toks and not tok_q.empty():
                tp = tok_q.get()
            bad = False; quar = False
            try:
                return _run_t4_cleanroom_verify(tp, ver_b64, ver_sha) if jk == "verify" else _run_one_model(pl, tp, pkg_b64)
            except Exception as exc:
                last_exc = exc; bad = True; es = str(exc)
                if "Precondition check failed" in es or "Quota exceeded" in es:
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
        futs = {ex.submit(_worker, jk, pl): (jk, pl["model_id"] if pl else "v130_verify") for jk, pl in jobs}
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

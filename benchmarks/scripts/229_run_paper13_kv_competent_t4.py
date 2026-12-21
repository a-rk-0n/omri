#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/229_run_paper13_kv_competent_t4.py`

Empirical `Tesla T4` Runner for **OMRI Preprint #13 (`OMRI-KVCACHE-COMPETENT-2K`, `OMRI v1.1.8`)**:
  - Balanced 4-shot two-record active-selector revision (`Hamming==1, dL==0`), disjoint `gate` (32 twins = 64 q)
    and `eval` (32 twins = 64 q) splits at `T_short = 512 LATE`, `T_long = 1536 LATE`, plus `T_long = 1536 EARLY`
    (16 twins = 32 q exploratory SWA-boundary probe).
  - Complete `2x2` single-axis KV factorial (`Q00 KIVI`, `Q10 K_tok+V_tok`, `Q01 K_ch+V_ch`, `Q11 K_tok+V_ch`),
    bitwise-untouched `k_only4` / `v_only4`, `Q00_kivi2`, and matched-byte eviction (`streaming`, `h2o`, `snapkv`).
  - Hard preflight assertions: `eager` attention only for `H2O`/`SnapKV` (with `output_attentions is not None`,
    finite, row-sum≈1, `DEGENERATE_BASELINE == False`), `peak_vram_gib < 13.5`, bitwise tail/axis preservation,
    `evict_bytes <= kivi_bytes`, `gemma-3` `FP32` `sliding_window=512` (`4 full + 22 sliding`), `G_0kv` `0.0` drift.
  - Per-model shard resume under `results/sprint3_live/_paper13_shards/`.
  - Aggregates `Holm(3)` + intersection-union `TOST` (`±0.10 nats`, `±3.0 pp`) + ordinary `LOFO (lambda=1.0)`
    into `results/sprint3_live/omri_paper13_kv_competent_empirical.json`.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import os
import pathlib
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
from omri.instruments.kv_competent_mri import (  # noqa: E402
    _COMP_GATE_MIN_K,
    analyze_kv_competent_holm3_and_factorial,
    evaluate_kv_competent_ordinary_lofo,
)

PRESPEC_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper13_prespec.json"
SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper13_shards"
OUT_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper13_kv_competent_empirical.json"
LOCK = threading.Lock()

MODELS_19 = [
    # Fail-fast ordering: hybrids, gemma-3 FP32 SWA, 3B peak-VRAM, and rwkv7 run first!
    {"model_id": "unsloth/gemma-3-1b-pt", "family_id": "gemma3_swa", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "ibm-granite/granite-4.0-h-350m", "family_id": "granite4_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
    {"model_id": "ibm-granite/granite-4.0-h-1b", "family_id": "granite4_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
    {"model_id": "Zyphra/Zamba2-1.2B", "family_id": "zamba2_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
    {"model_id": "LiquidAI/LFM2-1.2B", "family_id": "lfm2_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
    {"model_id": "unsloth/Llama-3.2-3B", "family_id": "llama32", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "BlinkDL/rwkv7-world-1.5B", "family_id": "rwkv7_dplr", "arch": "rwkv7_pth", "arch_group": "pure_o1_state"},
    {"model_id": "Qwen/Qwen2.5-3B", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "tiiuae/Falcon3-3B-Base", "family_id": "falcon3", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "EleutherAI/pythia-2.8b", "family_id": "pythia", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4_longrope", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "Qwen/Qwen2.5-1.5B", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "HuggingFaceTB/SmolLM2-1.7B", "family_id": "smollm2", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "stabilityai/stablelm-2-1_6b", "family_id": "stablelm2", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "allenai/OLMo-2-0425-1B", "family_id": "olmo2", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "Qwen/Qwen3-0.6B-Base", "family_id": "qwen3", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "Qwen/Qwen3-0.6B", "family_id": "qwen3", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "AntonV/mamba2-1.3b-hf", "family_id": "mamba2_ssm", "arch": "hf", "arch_group": "pure_o1_state"},
]

REMOTE_MODEL_PY = r"""
import ast, collections, gc, hashlib, inspect, json, math, os, pathlib, subprocess, sys, time, urllib.request
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
torch.use_deterministic_algorithms(False)  # Avoid rare scatter/cumsum cublas throw; deterministic seed + greedy eval
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(20261228)

w = pathlib.Path("/tmp/omri_p13_run")
pkg = w / "pkg"
if not (pkg / "omri" / "_version.py").is_file():
    pkg.mkdir(parents=True, exist_ok=True)
    bundle = json.loads((w / "bundle.json").read_text("utf-8"))
    for rel, txt in bundle.items():
        p = pkg / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "--no-cache-dir", "--no-deps", str(pkg)], check=True)

from omri.core.cache_call import call_model_with_cache
from omri.core.snapshot import VerifiedSnapshot
from omri.instruments.kv_competent_mri import (
    apply_single_axis_kv_qdq,
    build_kv_competent_items,
    compute_eviction_keep_indices,
    compute_matched_byte_eviction_keep_len,
    score_kv_competent_logits_against_ref,
)
from omri.recipes.kivi_snapkv import audit_eviction_policy_non_degeneracy

spec = json.loads((w / "spec.json").read_text("utf-8"))
mid = spec["model_id"]
fam = spec["family_id"]
arch = spec["arch"]
agrp = spec["arch_group"]
dev = torch.device("cuda")
t0 = time.time()
fwd_counter = 0

def _clone_pkv(pkv):
    import copy
    return copy.deepcopy(pkv)

def _run_hf_model(model, tok, is_gemma, cfg):
    global fwd_counter
    has_cpos = "cache_position" in inspect.signature(model.forward).parameters
    has_pos = "position_ids" in inspect.signature(model.forward).parameters
    swa = getattr(cfg, "sliding_window", None)
    if isinstance(swa, int) and swa <= 0:
        swa = None
    lt = getattr(cfg, "layer_types", None) or getattr(cfg, "layers_block_type", None) or getattr(cfg, "hybrid_layer_types", None)
    ltypes = dict(collections.Counter(str(x) for x in lt)) if isinstance(lt, (list, tuple)) else None
    if is_gemma:
        assert swa == 512, f"Expected gemma-3 sliding_window=512, got {swa}"
        assert ltypes and ltypes.get("full_attention") == 4 and ltypes.get("sliding_attention") == 22, f"Unexpected gemma-3 layer_types: {ltypes}"
    enc = lambda s: [int(x) for x in tok.encode(s, add_special_tokens=False)]
    built = build_kv_competent_items(
        enc, n_gate_pairs=32, n_eval_pairs=32,
        t_short=512, t_long=1536, late_buffer_tokens=128, early_fact_offset_tokens=160,
        group_size=32, residual_len=32, sliding_window=swa, seed=20261228,
    )
    n_lay = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0)) or 0)
    n_kvh = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 0)) or 0)
    n_qh = int(getattr(cfg, "num_attention_heads", 1) or 1)
    head_dim = int(getattr(cfg, "head_dim", getattr(cfg, "hidden_size", 0) // max(1, n_qh)) or 64)
    gqa_ratio = float(n_qh) / float(max(1, n_kvh))
    elem_bytes = 4 if is_gemma else 2
    dt_label = "float32" if is_gemma else ("bfloat16" if agrp != "pure_o1_state" else "float16")
    tot_params = int(sum(p.numel() for p in model.parameters()))
    n_attn_kv = 0

    def _run_suffix(pkv_obj, p_len, suf_ids, attn_mask=None, tag="native"):
        global fwd_counter
        fwd_counter += 1
        s_t = torch.tensor([list(suf_ids)], dtype=torch.long, device=dev)
        ex = {}
        if has_cpos:
            ex["cache_position"] = torch.arange(p_len, p_len + len(suf_ids), dtype=torch.long, device=dev)
        if has_pos:
            ex["position_ids"] = torch.arange(p_len, p_len + len(suf_ids), dtype=torch.long, device=dev).unsqueeze(0)
        if attn_mask is not None:
            ex["attention_mask"] = attn_mask
        with torch.no_grad():
            out = call_model_with_cache(model, s_t, pkv_obj, use_cache=True, **ex)
        z = out.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
        if not np.all(np.isfinite(z)):
            raise RuntimeError(f"Non-finite logits in tag={tag} p_len={p_len} has_mask={attn_mask is not None} n_nan={int(np.isnan(z).sum())} n_inf={int(np.isinf(z).sum())}")
        return z

    def _eval_native_split(blocks):
        global fwd_counter
        refs = []
        for blk in blocks:
            p_t = torch.tensor([blk["prefix_ids"]], dtype=torch.long, device=dev)
            fwd_counter += 1
            with torch.no_grad():
                out_p = model(p_t, use_cache=True)
            snap = VerifiedSnapshot(out_p.past_key_values, config=cfg, model=model)
            c0 = snap.restore(out_p.past_key_values)
            za = _run_suffix(c0, len(blk["prefix_ids"]), blk["suffix_a_ids"])
            c1 = snap.restore(out_p.past_key_values)
            zb = _run_suffix(c1, len(blk["prefix_ids"]), blk["suffix_b_ids"])
            refs.append((za, zb))
        return refs

    # Quick diagnostic on item 0 to catch eager/FP16/position_ids NaN before full sweep
    _p0 = torch.tensor([built["gate_short"][0]["prefix_ids"]], dtype=torch.long, device=dev)
    _s0 = torch.tensor([built["gate_short"][0]["suffix_a_ids"]], dtype=torch.long, device=dev)
    _L0 = len(built["gate_short"][0]["prefix_ids"])
    with torch.no_grad():
        _op = model(_p0, use_cache=True)
        _op_ok = bool(torch.isfinite(_op.logits[0, -1]).all().item())
        _sn = VerifiedSnapshot(_op.past_key_values, config=cfg, model=model)
        _os1 = call_model_with_cache(model, _s0, _sn.restore(_op.past_key_values), use_cache=True, cache_position=torch.arange(_L0, _L0 + _s0.shape[1], device=dev))
        _os1_ok = bool(torch.isfinite(_os1.logits[0, -1]).all().item())
        _os2 = call_model_with_cache(model, _s0, _sn.restore(_op.past_key_values), use_cache=True, cache_position=torch.arange(_L0, _L0 + _s0.shape[1], device=dev), position_ids=torch.arange(_L0, _L0 + _s0.shape[1], device=dev).unsqueeze(0))
        _os2_ok = bool(torch.isfinite(_os2.logits[0, -1]).all().item())
    print(f"  DIAG {mid}: attn={getattr(cfg,'_attn_implementation',None)} dtype={next(model.parameters()).dtype} prefill_ok={_op_ok} suf_cpos_ok={_os1_ok} suf_both_ok={_os2_ok}", flush=True)
    if not _op_ok:
        raise RuntimeError(f"Prefill produced NaN in {next(model.parameters()).dtype} on {mid}!")
    if _os1_ok and not _os2_ok:
        has_pos = False
    del _op, _os1, _os2, _sn

    # 1. Disjoint Gate Split (native FP only)
    gate_sh_z = _eval_native_split(built["gate_short"])
    gate_sh_sc = score_kv_competent_logits_against_ref(built["gate_short"], gate_sh_z, gate_sh_z)
    gate_lg_z = _eval_native_split(built["gate_long_late"])
    gate_lg_sc = score_kv_competent_logits_against_ref(built["gate_long_late"], gate_lg_z, gate_lg_z)
    gate_passed = bool(gate_sh_sc["k_updated"] >= 45 and gate_lg_sc["k_updated"] >= 45)
    print(f"  GATE {mid}: short={gate_sh_sc['k_updated']}/64 long={gate_lg_sc['k_updated']}/64 pass={gate_passed}", flush=True)

    # Pure O(1) mamba2 control
    if agrp == "pure_o1_state":
        ev_sh_z = _eval_native_split(built["eval_short"])
        ev_lg_z = _eval_native_split(built["eval_long_late"])
        # Explicitly verify ZERO attention KV layers and bit-exact no-op restore!
        _pt0 = torch.tensor([built["eval_short"][0]["prefix_ids"]], dtype=torch.long, device=dev)
        with torch.no_grad():
            _op0 = model(_pt0, use_cache=True)
        _sn0 = VerifiedSnapshot(_op0.past_key_values, config=cfg, model=model)
        assert len(_sn0.insp.attention_layers) == 0, f"Expected 0 KV layers on {mid}, got {len(_sn0.insp.attention_layers)}"
        _mut_called = [0]
        def _count_mut(_li, k, v):
            _mut_called[0] += 1
            return k, v
        _c_mut = _sn0.restore(_op0.past_key_values, kv_mutator=_count_mut)
        _z_noop = _run_suffix(_c_mut, len(built["eval_short"][0]["prefix_ids"]), built["eval_short"][0]["suffix_a_ids"], tag="noop_verify")
        noop_diff = float(np.max(np.abs(_z_noop - ev_sh_z[0][0])))
        assert _mut_called[0] == 0 and noop_diff == 0.0, f"Expected exact 0.0 noop diff on {mid}, called={_mut_called[0]}, diff={noop_diff}"
        return {
            "model_id": mid, "revision": str(spec.get("revision", "")), "family_id": fam, "arch": arch, "arch_group": agrp,
            "native_dtype": dt_label,
            "n_layers": n_lay, "n_attn_kv_layers": 0, "gqa_ratio": 0.0, "sliding_window": swa,
            "total_parameters": tot_params, "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "forward_calls": int(fwd_counter), "gate_short": gate_sh_sc, "gate_long_late": gate_lg_sc,
            "gate_passed": gate_passed, "max_noop_diff": noop_diff,
            "eval_short": {"native": score_kv_competent_logits_against_ref(built["eval_short"], ev_sh_z, ev_sh_z)},
            "eval_long_late": {"native": score_kv_competent_logits_against_ref(built["eval_long_late"], ev_lg_z, ev_lg_z)},
            "eval_long_early": {},
            "qdq_errors_short": {}, "qdq_errors_long_late": {}, "eviction_audit": {},
            "byte_budgets": {}, "k_only_v_bitwise_untouched": True, "v_only_k_bitwise_untouched": True,
            "max_chain_rule_abs_err": max(gate_sh_sc["max_chain_rule_abs_err"], gate_lg_sc["max_chain_rule_abs_err"]),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    # Check if attention-bearing model supports eager output_attentions cleanly (and handles HybridMambaAttentionDynamicCache)
    is_hybrid = (agrp == "hybrid_ssm_attn")

    def _run_eval_tier(blocks, tier_name, run_evict=True, run_all_q=True):
        global fwd_counter
        t_len = len(blocks[0]["prefix_ids"])
        bud = compute_matched_byte_eviction_keep_len(
            t_len, head_dim=head_dim, bits=4, group_size=32, residual_len=32,
            fp_elem_bytes=elem_bytes, num_kv_heads=max(1, n_kvh),
        )
        k_keep = int(bud["keep_tokens"])
        assert bud["evict_bytes"] <= bud["kivi_bytes"]
        arms_q = (
            [("Q00_kivi4", "per_channel", "per_token", 4, "both"),
             ("Q10_both_tok4", "per_token", "per_token", 4, "both"),
             ("Q01_both_ch4", "per_channel", "per_channel", 4, "both"),
             ("Q11_rev4", "per_token", "per_channel", 4, "both"),
             ("k_only4", "per_channel", "per_token", 4, "k_only"),
             ("v_only4", "per_channel", "per_token", 4, "v_only"),
             ("Q00_kivi2", "per_channel", "per_token", 2, "both")]
            if run_all_q else
            [("Q00_kivi4", "per_channel", "per_token", 4, "both")]
        )
        z_store = {"native": []}
        for nm, *_ in arms_q:
            z_store[nm] = []
        if run_evict:
            ev_names = ("streaming", "h2o", "snapkv") if run_all_q else ("streaming", "snapkv")
            for en in ev_names:
                z_store[f"evict_{en}"] = []
        err_acc = {nm: {"k": [], "v": []} for nm, *_ in arms_q}
        k_only_ok = True
        v_only_ok = True
        degen_flags = []
        nonlocal n_attn_kv
        ev_aud_sample = None

        for bi, blk in enumerate(blocks):
            p_ids = blk["prefix_ids"]
            p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
            fwd_counter += 1
            want_att = bool(run_evict and (not is_hybrid or True))
            with torch.no_grad():
                out_p = model(p_t, use_cache=True, output_attentions=want_att)
            snap = VerifiedSnapshot(out_p.past_key_values, config=cfg, model=model)
            n_attn_kv = len(snap.insp.attention_layers)
            attns = getattr(out_p, "attentions", None) if want_att else None
            # Verify eager attentions non-None & finite (only hard-assert on non-hybrid or if returned)
            if want_att:
                if attns is None or len(attns) == 0 or all(a is None for a in attns):
                    raise RuntimeError(f"output_attentions returned None on {mid} ({tier_name})! SDPA fallback prohibited.")
                if bi == 0:
                    first_a = next(a for a in attns if a is not None)
                    assert torch.isfinite(first_a).all(), f"Non-finite attention on {mid}"
                    rsum = first_a[0].float().sum(dim=-1)
                    assert float((rsum - 1.0).abs().max().item()) < 5e-2, f"Attn row sum drift on {mid}: {float((rsum-1).abs().max())}"

            # Native reference
            za_r = _run_suffix(snap.restore(out_p.past_key_values), t_len, blk["suffix_a_ids"], tag=f"{tier_name}:native_a:{bi}")
            zb_r = _run_suffix(snap.restore(out_p.past_key_values), t_len, blk["suffix_b_ids"], tag=f"{tier_name}:native_b:{bi}")
            z_store["native"].append((za_r, zb_r))

            # Bitwise single-axis controls on first block
            if bi == 0 and n_attn_kv > 0:
                l0 = snap.insp.attention_layers[0]
                if l0.keys is not None and l0.values is not None:
                    _, vo, _ = apply_single_axis_kv_qdq(l0.keys, l0.values, "per_channel", "per_token", 4, 32, 32, mode="k_only")
                    ko, _, _ = apply_single_axis_kv_qdq(l0.keys, l0.values, "per_channel", "per_token", 4, 32, 32, mode="v_only")
                    k_only_ok = bool(torch.equal(vo, l0.values))
                    v_only_ok = bool(torch.equal(ko, l0.keys))

            # Quantization arms
            for nm, ka, va, bits, qmode in arms_q:
                ke_l, ve_l = [], []
                def _mut(_li, k, v, _ka=ka, _va=va, _b=bits, _m=qmode, _ke=ke_l, _ve=ve_l):
                    kn, vn, er = apply_single_axis_kv_qdq(k, v, _ka, _va, _b, 32, 32, mode=_m)
                    _ke.append(er["k_rel_frob_err"]); _ve.append(er["v_rel_frob_err"])
                    return kn, vn
                c_a = snap.restore(out_p.past_key_values, kv_mutator=_mut)
                if ke_l:
                    err_acc[nm]["k"].append(float(np.mean(ke_l)))
                    err_acc[nm]["v"].append(float(np.mean(ve_l)))
                za = _run_suffix(c_a, t_len, blk["suffix_a_ids"], tag=f"{tier_name}:{nm}_a:{bi}")
                c_b = snap.restore(out_p.past_key_values, kv_mutator=lambda _li, k, v, _ka=ka, _va=va, _b=bits, _m=qmode: apply_single_axis_kv_qdq(k, v, _ka, _va, _b, 32, 32, mode=_m)[:2])
                zb = _run_suffix(c_b, t_len, blk["suffix_b_ids"], tag=f"{tier_name}:{nm}_b:{bi}")
                z_store[nm].append((za, zb))

            # Matched-byte Eviction arms (preserving original RoPE positions!)
            if run_evict:
                ev_list = ("streaming", "h2o", "snapkv") if run_all_q else ("streaming", "snapkv")
                layer_idx_map = [entry.model_layer_idx for entry in snap.insp.attention_layers]
                # Precompute eviction keep-index maps per layer
                ev_kept_by_pol = {en: {} for en in ev_list}
                ev_drop_by_pol = {en: {} for en in ev_list}
                for ai, li in enumerate(layer_idx_map):
                    att_mat = None
                    if attns is not None:
                        if li < len(attns) and attns[li] is not None:
                            att_mat = attns[li]
                        elif len(attns) == len(layer_idx_map) and ai < len(attns) and attns[ai] is not None:
                            att_mat = attns[ai]
                    for en in ev_list:
                        k_idx = compute_eviction_keep_indices(en, t_len, k_keep, attn_matrix=att_mat if en != "streaming" else None, sink_keep=4, obs_window=32, pool_kernel=5)
                        assert len(k_idx) == k_keep, f"len(k_idx)={len(k_idx)} != {k_keep}"
                        ev_kept_by_pol[en][li] = k_idx
                        k_set = set(k_idx)
                        ev_drop_by_pol[en][li] = [ti for ti in range(t_len) if ti not in k_set]
                if bi == 0:
                    aud = audit_eviction_policy_non_degeneracy(
                        ev_drop_by_pol["streaming"],
                        ev_drop_by_pol.get("h2o", ev_drop_by_pol["snapkv"]),
                        ev_drop_by_pol.get("snapkv"),
                        seq_len_prev=t_len,
                        keep_budget=k_keep,
                    )
                    degen_flags.append(bool(aud["DEGENERATE_BASELINE"]))
                    ev_aud_sample = aud

                for en in ev_list:
                    idx_map = ev_kept_by_pol[en]
                    # Slice KV tensors in cache directly to k_keep tokens (preserving original RoPE K vectors!)
                    # Use explicit boolean/ones mask sized k_keep + len(suf) for safe suffix attention
                    def _ev_mut(li_cur, k, v, _im=idx_map):
                        ki = _im.get(li_cur)
                        if ki is None:
                            return k, v
                        it_t = torch.tensor(ki, dtype=torch.long, device=k.device)
                        return k.index_select(-2, it_t), v.index_select(-2, it_t)

                    suf_len = len(blk["suffix_a_ids"])
                    amask = torch.ones((1, k_keep + suf_len), dtype=torch.long, device=dev)
                    # Note: dynamic cache past_seen_tokens = k_keep; pass cache_position = [t_len .. t_len+suf_len-1]
                    # so suffix RoPE angles keep ORIGINAL absolute positions!
                    c_ea = snap.restore(out_p.past_key_values, kv_mutator=_ev_mut)
                    za = _run_suffix(c_ea, t_len, blk["suffix_a_ids"], attn_mask=amask, tag=f"{tier_name}:evict_{en}_a:{bi}")
                    c_eb = snap.restore(out_p.past_key_values, kv_mutator=_ev_mut)
                    zb = _run_suffix(c_eb, t_len, blk["suffix_b_ids"], attn_mask=amask, tag=f"{tier_name}:evict_{en}_b:{bi}")
                    z_store[f"evict_{en}"].append((za, zb))

            # Release eager attentions promptly
            if attns is not None:
                del attns
            del out_p

        ref_z = z_store["native"]
        sc_out = {ak: score_kv_competent_logits_against_ref(blocks, zv, ref_z) for ak, zv in z_store.items()}
        err_sum = {nm: {"k_rel_frob_err": float(np.mean(v["k"])) if v["k"] else 0.0, "v_rel_frob_err": float(np.mean(v["v"])) if v["v"] else 0.0} for nm, v in err_acc.items()}
        return sc_out, err_sum, bud, ev_aud_sample, k_only_ok, v_only_ok, any(degen_flags)

    # Free cache & reset peak VRAM counter before full sweep
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sc_sh, err_sh, bud_sh, aud_sh, ko_ok, vo_ok, deg_sh = _run_eval_tier(built["eval_short"], "short_512", run_evict=True, run_all_q=True)
    sc_lg, err_lg, bud_lg, aud_lg, ko_ok2, vo_ok2, deg_lg = _run_eval_tier(built["eval_long_late"], "long_1536_late", run_evict=True, run_all_q=True)
    # Exploratory EARLY SWA-boundary probe (16 twins = 32 queries)
    sc_ea, err_ea, bud_ea, aud_ea, _, _, _ = _run_eval_tier(built["eval_long_early"][:16], "long_1536_early", run_evict=True, run_all_q=False)

    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    assert peak_gib < 13.5, f"Peak VRAM {peak_gib} GiB exceeded 13.5 GiB guardrail on {mid}!"
    max_chain = max(
        [v["max_chain_rule_abs_err"] for v in sc_sh.values()]
        + [v["max_chain_rule_abs_err"] for v in sc_lg.values()]
        + [v["max_chain_rule_abs_err"] for v in sc_ea.values()]
    )
    assert max_chain <= 1e-13, f"Chain rule err too large: {max_chain}"
    assert not deg_sh and not deg_lg, f"DEGENERATE_BASELINE eviction detected on {mid}!"

    return {
        "model_id": mid, "revision": str(spec.get("revision", "")), "family_id": fam, "arch": arch, "arch_group": agrp,
        "native_dtype": dt_label,
        "n_layers": n_lay, "n_attn_kv_layers": n_attn_kv, "gqa_ratio": round(gqa_ratio, 3),
        "head_dim": head_dim, "n_kv_heads": n_kvh, "sliding_window": swa, "layer_types_counts": ltypes,
        "total_parameters": tot_params, "peak_vram_gib": peak_gib,
        "forward_calls": int(fwd_counter),
        "gate_short": gate_sh_sc, "gate_long_late": gate_lg_sc, "gate_passed": gate_passed,
        "max_noop_diff": None,
        "eval_short": sc_sh, "eval_long_late": sc_lg, "eval_long_early": sc_ea,
        "qdq_errors_short": err_sh, "qdq_errors_long_late": err_lg,
        "byte_budgets": {"short_512": bud_sh, "long_1536": bud_lg},
        "eviction_audit": {"short_512": aud_sh, "long_1536_late": aud_lg, "long_1536_early": aud_ea},
        "k_only_v_bitwise_untouched": bool(ko_ok and ko_ok2),
        "v_only_k_bitwise_untouched": bool(vo_ok and vo_ok2),
        "max_chain_rule_abs_err": float(max_chain),
        "elapsed_sec": round(time.time() - t0, 2),
    }

def _run_rwkv7():
    global fwd_counter
    from huggingface_hub import hf_hub_download
    vf = w / "rwkv_vocab_v20230424.txt"
    if not vf.is_file():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt", str(vf))
    b2id = {}; good = [set() for _ in range(256)]
    for ln in vf.read_text("utf-8").splitlines():
        ln = ln.strip()
        if not ln: continue
        i_s, rest = ln.split(" ", 1); rr, _ = rest.rsplit(" ", 1)
        tv = ast.literal_eval(rr); bv = tv.encode("utf-8") if isinstance(tv, str) else tv
        b2id[bv] = int(i_s); good[bv[0]].add(len(bv))
    gl = [sorted(g, reverse=True) for g in good]
    def enc(text):
        src = text.encode("utf-8"); out = []; i = 0; n = len(src)
        while i < n:
            ml = 0; mi = 0
            for L in gl[src[i]]:
                if i + L <= n and src[i:i+L] in b2id:
                    ml = L; mi = b2id[src[i:i+L]]; break
            if ml == 0: i += 1; continue
            out.append(mi); i += ml
        return out
    built = build_kv_competent_items(enc, n_gate_pairs=32, n_eval_pairs=32, t_short=512, t_long=1536, late_buffer_tokens=128, early_fact_offset_tokens=160, group_size=32, residual_len=32, sliding_window=None, seed=20261228)
    pth = hf_hub_download(repo_id=mid, filename="rwkv7-g1d-1.5b-20260212-ctx8192.pth")
    sd = torch.load(pth, map_location="cpu", weights_only=True)
    sd = {k: v.to(device=dev, dtype=torch.float16) for k, v in sd.items()}
    n_lay = sum(1 for k in sd if k.endswith(".att.r_k"))
    d_model = int(sd["emb.weight"].shape[1])
    h_n, h_d = int(sd["blocks.0.att.r_k"].shape[0]), int(sd["blocks.0.att.r_k"].shape[1])
    tot_params = int(sum(v.numel() for v in sd.values()))
    try:
        pathlib.Path(pth).unlink()
    except Exception:
        pass
    def _ln(x, wi, bi, eps=1e-5):
        return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight=sd[wi], bias=sd[bi], eps=eps)
    def _gn(x, wi, bi, eps=64e-5):
        return torch.nn.functional.group_norm(x.reshape(-1, h_n, h_d).transpose(1, 2), h_n, weight=sd[wi], bias=sd[bi], eps=eps).transpose(1, 2).reshape(x.shape)
    def _step(tok_ids, st_init):
        global fwd_counter
        fwd_counter += 1
        x = _ln(sd["emb.weight"][torch.tensor(tok_ids, dtype=torch.long, device=dev)], "blocks.0.ln0.weight", "blocks.0.ln0.bias")
        st_out = []
        v_first = None
        for li in range(n_lay):
            p = f"blocks.{li}."
            xp, sp_ = st_init[li]
            xx = _ln(x, p + "ln1.weight", p + "ln1.bias")
            T = xx.shape[0]
            xprev = torch.cat([xp.unsqueeze(0), xx[:-1]], dim=0)
            xr = xx + (xprev - xx) * sd[p + "att.x_r"].squeeze()
            xw = xx + (xprev - xx) * sd[p + "att.x_w"].squeeze()
            xk = xx + (xprev - xx) * sd[p + "att.x_k"].squeeze()
            xv = xx + (xprev - xx) * sd[p + "att.x_v"].squeeze()
            xa = xx + (xprev - xx) * sd[p + "att.x_a"].squeeze()
            xg = xx + (xprev - xx) * sd[p + "att.x_g"].squeeze()
            r = (xr @ sd[p + "att.receptance.weight"].T).view(T, h_n, h_d)
            k = (xk @ sd[p + "att.key.weight"].T).view(T, h_n, h_d)
            v = (xv @ sd[p + "att.value.weight"].T).view(T, h_n, h_d)
            ww = (torch.tanh(xw @ sd[p + "att.w1"]) @ sd[p + "att.w2"]) + sd[p + "att.w0"].view(-1)
            w_ = torch.exp(-0.606531 * torch.sigmoid(ww)).view(T, h_n, h_d)
            a_ = torch.sigmoid((xa @ sd[p + "att.a1"]) @ sd[p + "att.a2"] + sd[p + "att.a0"].view(-1)).view(T, h_n, h_d)
            g_ = (torch.sigmoid(xg @ sd[p + "att.g1"]) @ sd[p + "att.g2"])
            if li == 0: v_first = v
            else:
                nu = torch.sigmoid((xv @ sd[p + "att.v1"]) @ sd[p + "att.v2"] + sd[p + "att.v0"].view(-1)).view(T, h_n, h_d)
                v = v + (v_first - v) * nu
            kk = torch.nn.functional.normalize(k * sd[p + "att.k_k"].view(1, h_n, h_d), dim=-1, eps=1e-12)
            k = k * (1.0 + (a_ - 1.0) * sd[p + "att.k_a"].view(1, h_n, h_d))
            st = sp_.float()
            out_y = torch.empty((T, h_n, h_d), device=dev, dtype=torch.float32)
            for ti in range(T):
                kt = k[ti].float(); vt = v[ti].float(); kkt = kk[ti].float(); at = a_[ti].float(); rt = r[ti].float(); wt = w_[ti].float()
                sa = -torch.matmul(st, kkt.unsqueeze(-1)).squeeze(-1)
                st = st * wt.unsqueeze(-2) + torch.matmul(sa.unsqueeze(-1), (kkt * at).unsqueeze(-2)) + torch.matmul(vt.unsqueeze(-1), kt.unsqueeze(-2))
                out_y[ti] = torch.matmul(st, rt.unsqueeze(-1)).squeeze(-1)
            y = _gn(out_y.to(torch.float16).view(T, d_model), p + "att.ln_x.weight", p + "att.ln_x.bias")
            rk_b = ((r * k * sd[p + "att.r_k"].view(1, h_n, h_d)).sum(dim=-1, keepdim=True) * v).view(T, d_model)
            x = x + ((y + rk_b) * g_) @ sd[p + "att.output.weight"].T
            xp_f = x[-1]
            # FFN
            xf = _ln(x, p + "ln2.weight", p + "ln2.bias")
            xpf = st_init[li][0]
            xfp = torch.cat([xpf.unsqueeze(0), xf[:-1]], dim=0)
            xk2 = xf + (xfp - xf) * sd[p + "ffn.x_k"].squeeze()
            kf = torch.relu(xk2 @ sd[p + "ffn.key.weight"].T) ** 2
            x = x + (kf @ sd[p + "ffn.value.weight"].T)
            st_out.append((xp_f, st.to(torch.float16)))
        logits = (_ln(x[-1:], "ln_out.weight", "ln_out.bias") @ sd["head.weight"].T)[0].float().cpu().numpy().astype(np.float64)
        return logits, st_out

    def _eval_split(blocks):
        res = []
        for blk in blocks:
            st0 = [(torch.zeros((d_model,), device=dev, dtype=torch.float16), torch.zeros((h_n, h_d, h_d), device=dev, dtype=torch.float16)) for _ in range(n_lay)]
            _, stp = _step(blk["prefix_ids"], st0)
            za, _ = _step(blk["suffix_a_ids"], [(a.clone(), b.clone()) for a, b in stp])
            zb, _ = _step(blk["suffix_b_ids"], [(a.clone(), b.clone()) for a, b in stp])
            res.append((za, zb))
        return res

    gsh = score_kv_competent_logits_against_ref(built["gate_short"], gsh_z := _eval_split(built["gate_short"]), gsh_z)
    glg = score_kv_competent_logits_against_ref(built["gate_long_late"], glg_z := _eval_split(built["gate_long_late"]), glg_z)
    esh = score_kv_competent_logits_against_ref(built["eval_short"], esh_z := _eval_split(built["eval_short"]), esh_z)
    elg = score_kv_competent_logits_against_ref(built["eval_long_late"], elg_z := _eval_split(built["eval_long_late"]), elg_z)
    return {
        "model_id": mid, "revision": str(spec.get("revision", "")), "family_id": fam, "arch": arch, "arch_group": agrp,
        "native_dtype": "float16", "n_layers": n_lay, "n_attn_kv_layers": 0, "gqa_ratio": 0.0,
        "sliding_window": None, "total_parameters": tot_params,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "forward_calls": int(fwd_counter), "gate_short": gsh, "gate_long_late": glg,
        "gate_passed": bool(gsh["k_updated"] >= 45 and glg["k_updated"] >= 45), "max_noop_diff": 0.0,
        "eval_short": {"native": esh}, "eval_long_late": {"native": elg}, "eval_long_early": {},
        "qdq_errors_short": {}, "qdq_errors_long_late": {}, "eviction_audit": {}, "byte_budgets": {},
        "k_only_v_bitwise_untouched": True, "v_only_k_bitwise_untouched": True,
        "max_chain_rule_abs_err": max(gsh["max_chain_rule_abs_err"], glg["max_chain_rule_abs_err"]),
        "elapsed_sec": round(time.time() - t0, 2),
    }

if arch == "rwkv7_pth":
    out = _run_rwkv7()
else:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    is_gemma = ("gemma-3" in mid.lower())
    cfg = AutoConfig.from_pretrained(mid)
    tok = AutoTokenizer.from_pretrained(mid)
    dt = torch.float32 if is_gemma else (torch.bfloat16 if agrp != "pure_o1_state" else torch.float16)
    load_kw = {"dtype": dt, "low_cpu_mem_usage": True}
    if agrp != "pure_o1_state":
        load_kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(mid, **load_kw).to(dev).eval()
    out = _run_hf_model(model, tok, is_gemma, cfg)
    del model
    gc.collect(); torch.cuda.empty_cache()

(w / "out.json").write_text(json.dumps(out), encoding="utf-8")
print("MODEL_P13_OK", mid, "gate=", out["gate_short"]["k_updated"], out["gate_long_late"]["k_updated"], "pass=", out["gate_passed"], "vram=", out["peak_vram_gib"], "dt=", out["elapsed_sec"], flush=True)
"""


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", mid)


def _exec(tp: pathlib.Path, rt: str, sess: str, code: str, timeout: int = 1200) -> Tuple[str, str]:
    for att in range(7):
        try:
            res = cm.call_colab_tool("execute_code", {"session": sess, "executionId": str(uuid.uuid4()), "code": code}, timeout=timeout, token_path=tp)
            if res.get("error") or res.get("traceback"):
                raise RuntimeError(f"REMOTE_ERR: {str(res.get('error') or res.get('traceback'))[-1200:]}")
            return str(res.get("stdout") or ""), sess
        except Exception as exc:
            if "REMOTE_ERR:" in str(exc):
                raise
            if ("429" in str(exc) or "Quota exceeded" in str(exc)) and att < 6:
                time.sleep(20.0 * (att + 1))
                continue
            if att >= 6:
                raise
            so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"p13-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            sess = str(so.get("name") or sess)
            time.sleep(3.0)
    raise RuntimeError("exec retries exhausted")


def _upload(tp: pathlib.Path, rt: str, sess: str, rpath: str, data: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    parent = str(pathlib.PurePosixPath(rpath).parent)
    chunks = [b64[s0 : s0 + 180000] for s0 in range(0, len(b64), 180000)]
    if len(chunks) == 1:
        _, sess = _exec(tp, rt, sess, f"import base64, zlib, pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}).write_bytes(zlib.decompress(base64.b64decode({chunks[0]!r})))")
        return sess
    _, sess = _exec(tp, rt, sess, f"import pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}+'.b64').write_text({chunks[0]!r})")
    for part in chunks[1:-1]:
        _, sess = _exec(tp, rt, sess, f"open({rpath!r}+'.b64','a').write({part!r})")
    _, sess = _exec(tp, rt, sess, f"import base64, zlib, pathlib; bp=pathlib.Path({rpath!r}+'.b64'); open(bp,'a').write({chunks[-1]!r}); pathlib.Path({rpath!r}).write_bytes(zlib.decompress(base64.b64decode(bp.read_text()))); bp.unlink()")
    return sess


def _provision_t4(slot_cands: List[str], used: set[str]) -> Tuple[pathlib.Path, str, str, str]:
    for cand in slot_cands:
        if cand in used:
            continue
        tp = cm.CONFIG_DIR / cand
        if not tp.is_file():
            continue
        try:
            if cm.call_colab_tool("list_runtimes", {}, timeout=25, token_path=tp).get("runtimes"):
                continue
            specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
            elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
            if not elig:
                continue
            chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
            cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=tp)
            rt = str(cr.get("name") or "")
            if not rt:
                continue
            so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"p13-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            return tp, rt, str(so.get("name") or ""), cand
        except Exception:
            continue
    raise RuntimeError("No idle Colab T4 slot available!")


def _aggregate(all_models: List[Dict[str, Any]], bundle_sha: str, prespec_sha: str) -> Dict[str, Any]:
    def _build_lineage_rows(subset: List[Dict[str, Any]], tier_key: str) -> List[Dict[str, Any]]:
        fams = sorted({m["family_id"] for m in subset})
        out = []
        for fid in fams:
            gm = [m for m in subset if m["family_id"] == fid]
            def _avg(fn):
                return float(sum(fn(m) for m in gm) / len(gm))
            out.append({
                "family_id": fid,
                "n_models": len(gm),
                "dS_Q00": _avg(lambda m: m[tier_key]["Q00_kivi4"]["mean_delta_S_vs_ref"]),
                "dS_Q10": _avg(lambda m: m[tier_key]["Q10_both_tok4"]["mean_delta_S_vs_ref"]),
                "dS_Q01": _avg(lambda m: m[tier_key]["Q01_both_ch4"]["mean_delta_S_vs_ref"]),
                "dS_Q11": _avg(lambda m: m[tier_key]["Q11_rev4"]["mean_delta_S_vs_ref"]),
                "dS_SnapKV": _avg(lambda m: m[tier_key]["evict_snapkv"]["mean_delta_S_vs_ref"]),
                "dS_H2O": _avg(lambda m: m[tier_key]["evict_h2o"]["mean_delta_S_vs_ref"]),
                "dS_Streaming": _avg(lambda m: m[tier_key]["evict_streaming"]["mean_delta_S_vs_ref"]),
                "dAcc_Q00_pp": _avg(lambda m: m[tier_key]["Q00_kivi4"]["acc_pct"] - m[tier_key]["native"]["acc_pct"]),
                "native_S": _avg(lambda m: m[tier_key]["native"]["mean_stale_dominance_S"]),
                "log_params": _avg(lambda m: float(__import__("math").log(max(1, m["total_parameters"])))),
                "gqa_ratio": _avg(lambda m: float(m["gqa_ratio"])),
                "qdq_k_err": _avg(lambda m: float(m["qdq_errors_long_late"]["Q00_kivi4"]["k_rel_frob_err"])),
                "qdq_v_err": _avg(lambda m: float(m["qdq_errors_long_late"]["Q00_kivi4"]["v_rel_frob_err"])),
                "kl_Q00_kivi4": _avg(lambda m: float(m[tier_key]["Q00_kivi4"]["mean_kl_full_vs_ref_nats"])),
            })
        return out

    m_kv = [m for m in all_models if m["arch_group"] == "transformer_kv"]
    m_comp = [m for m in m_kv if m.get("gate_passed")]
    m_hyb = [m for m in all_models if m["arch_group"] == "hybrid_ssm_attn"]
    m_0kv = [m for m in all_models if m["arch_group"] == "pure_o1_state"]

    rows_comp_lg = _build_lineage_rows(m_comp, "eval_long_late") if m_comp else []
    rows_comp_sh = _build_lineage_rows(m_comp, "eval_short") if m_comp else []
    rows_kv_lg = _build_lineage_rows(m_kv, "eval_long_late") if m_kv else []
    rows_hyb_lg = _build_lineage_rows(m_hyb, "eval_long_late") if m_hyb else []

    return {
        "suite": "OMRI Preprint #13 — OMRI-KVCACHE-COMPETENT-2K (Single-Axis 2x2 KV Factorial & Matched-Byte Eviction)",
        "version": "1.1.8",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prespec_sha256": prespec_sha,
        "omri_bundle_sha256": bundle_sha,
        "protocol": {
            "n_models_completed": len(all_models),
            "n_models_gate_passed_all": sum(1 for m in all_models if m.get("gate_passed")),
            "n_models_gate_passed_G_kv": len(m_comp),
            "n_lineages_G_comp": len({m["family_id"] for m in m_comp}),
            "n_lineages_G_kv": len({m["family_id"] for m in m_kv}),
            "n_lineages_G_hyb": len({m["family_id"] for m in m_hyb}),
            "n_lineages_G_0kv": len({m["family_id"] for m in m_0kv}),
            "total_forward_calls": sum(int(m["forward_calls"]) for m in all_models),
            "max_chain_rule_abs_err_global": max(float(m["max_chain_rule_abs_err"]) for m in all_models),
            "all_k_only_v_bitwise_untouched": all(bool(m["k_only_v_bitwise_untouched"]) for m in all_models),
            "all_v_only_k_bitwise_untouched": all(bool(m["v_only_k_bitwise_untouched"]) for m in all_models),
            "max_noop_diff_G_0kv": max((float(m["max_noop_diff"] or 0.0) for m in m_0kv), default=0.0),
            "max_peak_vram_gib": max(float(m["peak_vram_gib"]) for m in all_models),
            "gate_min_k_of_64": _COMP_GATE_MIN_K,
        },
        "confirmatory_G_comp_long_1536_late": analyze_kv_competent_holm3_and_factorial(rows_comp_lg) if rows_comp_lg else None,
        "secondary_G_comp_short_512_late": analyze_kv_competent_holm3_and_factorial(rows_comp_sh) if rows_comp_sh else None,
        "sensitivity_G_kv_all_long_1536_late": analyze_kv_competent_holm3_and_factorial(rows_kv_lg) if rows_kv_lg else None,
        "descriptive_G_hyb_long_1536_late": rows_hyb_lg,
        "lofo_G_kv_dS_Q00_lam1": evaluate_kv_competent_ordinary_lofo(rows_kv_lg, "dS_Q00", lam=1.0) if len(rows_kv_lg) >= 4 else None,
        "lofo_G_kv_kl_Q00_lam1": evaluate_kv_competent_ordinary_lofo(rows_kv_lg, "kl_Q00_kivi4", lam=1.0) if len(rows_kv_lg) >= 4 else None,
        "models": all_models,
    }


def main() -> None:
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    pilot_mid = sys.argv[sys.argv.index("--pilot") + 1] if "--pilot" in sys.argv else None
    n_workers = 1 if pilot_mid else (int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2)
    targets = [m for m in MODELS_19 if m["model_id"] == pilot_mid] if pilot_mid else list(MODELS_19)
    assert targets, f"Unknown pilot model: {pilot_mid}"

    bundle: Dict[str, str] = {}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        bundle[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text("utf-8")
    bundle["pyproject.toml"] = '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.1.8"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    raw_b = json.dumps(bundle, sort_keys=True).encode("utf-8")
    bundle_sha = hashlib.sha256(raw_b).hexdigest()
    prespec_sha = hashlib.sha256(PRESPEC_JSON.read_bytes()).hexdigest()

    # Load existing shards
    todo = []
    for sp in targets:
        sf = SHARD_DIR / f"{_safe_name(sp['model_id'])}.json"
        if sf.is_file() and not pilot_mid:
            continue
        todo.append(sp)
    print(f"[P13 RUN] total={len(targets)} cached={len(targets)-len(todo)} todo={len(todo)} workers={n_workers} prespec={prespec_sha[:12]}", flush=True)

    slot_cands = [os.environ.get(f"OMRI_COLAB_CRED_FILE_{i}", f"cred_slot_{i}.json")  # sanitized placeholder for i in (22, 23, 21, 20, 19, 18, 17, 16, 15, 14, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2)]
    used_slots: set[str] = set()
    q_lock = threading.Lock()
    queue = list(todo)

    def _worker(wid: int) -> None:
        with LOCK:
            tp, rt, sess, slot_nm = _provision_t4(slot_cands, used_slots)
            used_slots.add(slot_nm)
        print(f"[W{wid}] Provisioned T4 ({slot_nm}) -> {rt}", flush=True)
        try:
            sess = _upload(tp, rt, sess, "/tmp/omri_p13_run/bundle.json", raw_b)
            sess = _upload(tp, rt, sess, "/tmp/omri_p13_run/run.py", REMOTE_MODEL_PY.encode("utf-8"))
            while True:
                with q_lock:
                    if not queue:
                        break
                    sp = queue.pop(0)
                mid = sp["model_id"]
                sp_run = dict(sp)
                try:
                    import urllib.request as _ur
                    with _ur.urlopen(_ur.Request(f"https://huggingface.co/api/models/{mid}", headers={"User-Agent": "OMRI/1.1.8"}), timeout=15) as _r:
                        sp_run["revision"] = str(json.loads(_r.read().decode("utf-8")).get("sha") or "")
                except Exception:
                    sp_run["revision"] = ""
                print(f"[W{wid}] Running {mid} (rev={sp_run['revision'][:10]})...", flush=True)
                sess = _upload(tp, rt, sess, "/tmp/omri_p13_run/spec.json", json.dumps(sp_run).encode("utf-8"))
                t_lim = 2400 if sp["arch"] == "rwkv7_pth" else 1800
                log, sess = _exec(tp, rt, sess, "import subprocess, sys; r=subprocess.run([sys.executable,'-B','/tmp/omri_p13_run/run.py'], capture_output=True, text=True); print(r.stdout[-2000:]); print(r.stderr[-1500:]); raise SystemExit(r.returncode) if r.returncode!=0 else None", timeout=t_lim)
                print(f"[W{wid}] {log.strip()[-600:] if log.strip() else 'ok'}", flush=True)
                if "MODEL_P13_OK" not in log:
                    raise RuntimeError(f"Remote failed on {mid}:\n{log[-2500:]}")
                raw_o, sess = _exec(tp, rt, sess, "import pathlib; print('__OUT__'); print(pathlib.Path('/tmp/omri_p13_run/out.json').read_text()); print('__END__')", timeout=120)
                obj = json.loads(raw_o.split("__OUT__", 1)[1].split("__END__", 1)[0].strip())
                sf = SHARD_DIR / f"{_safe_name(mid)}.json"
                atomic_write_json(sf, obj)
                print(f"[W{wid}] Saved shard {sf.name} (gate={obj['gate_short']['k_updated']}/64,{obj['gate_long_late']['k_updated']}/64 pass={obj['gate_passed']} vram={obj['peak_vram_gib']}GiB)", flush=True)
        finally:
            try:
                cm.call_colab_tool("delete_runtime", {"name": rt}, timeout=60, token_path=tp)
            except Exception:
                pass
            print(f"[W{wid}] Deleted T4 runtime {rt} ({slot_nm})", flush=True)

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(n_workers, len(todo))) as ex:
            futs = [ex.submit(_worker, i) for i in range(min(n_workers, len(todo)))]
            for f in concurrent.futures.as_completed(futs):
                f.result()

    if pilot_mid:
        print("[PILOT DONE]", SHARD_DIR / f"{_safe_name(pilot_mid)}.json")
        return

    all_models = []
    for sp in MODELS_19:
        sf = SHARD_DIR / f"{_safe_name(sp['model_id'])}.json"
        if sf.is_file():
            all_models.append(json.loads(sf.read_text("utf-8")))
    assert len(all_models) == 19, f"Expected 19 completed shards, got {len(all_models)}"
    agg = _aggregate(all_models, bundle_sha, prespec_sha)
    sha_o = atomic_write_json(OUT_JSON, agg)
    print(f"[DONE] Saved {OUT_JSON} (SHA-256: {sha_o})", flush=True)


if __name__ == "__main__":
    main()

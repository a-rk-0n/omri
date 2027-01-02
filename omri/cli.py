# SPDX-License-Identifier: Apache-2.0
"""
Unified Orchestrator & CLI Entrypoints (`omri`, `open-llm-mri`, `omri-unified`, `omri-layer`, `omri-kv`)
for OMRI v1.3.8 (`B01–B65`; Preprints `#1–#26, #33, #34, #35, #36, #37`, 34 instrument modules).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ._version import SCHEMA_VERSION, __version__
from .config import ScanConfig, atomic_write_json, write_npz_sidecar
from .core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
from .core.cache_call import call_model_with_cache
from .core.probes import SplitRegistry
from .core.session import ModelSession
from .core.snapshot import VerifiedSnapshot
from .instruments.abstention_mri import audit_custom_abstention_jsonl, run_abstention_mri_suite
from .instruments.agent_mri import audit_custom_agent_jsonl, run_agent_mri_suite
from .instruments.cot_mri import audit_custom_cot_jsonl, run_cot_mri_suite
from .instruments.evict_retention_mri import (
    audit_custom_evict_retention_jsonl,
    run_evict_retention_mri_suite,
)
from .instruments.isolated_recent_mri import (
    audit_custom_isolated_recent_jsonl,
    run_isolated_recent_mri_suite,
)
from .instruments.multilingual_mri import (
    audit_custom_multilingual_jsonl,
    run_multilingual_mri_suite,
)
from .instruments.script_salient_mri import (
    audit_custom_script_salient_jsonl,
    run_script_salient_mri_suite,
)
from .instruments.evict_policy_x_script_mri import (
    audit_custom_evict_policy_x_script_jsonl,
    run_evict_policy_x_script_mri_suite,
)
from .instruments.perhead_span_kv_mri import (
    audit_custom_perhead_span_kv_jsonl,
    run_perhead_span_kv_mri_suite,
)
from .instruments.head_sync_adakv_mri import (
    audit_custom_head_sync_adakv_jsonl,
    run_head_sync_adakv_mri_suite,
)
from .instruments.consensus_pyramid_mri import (
    audit_custom_consensus_pyramid_jsonl,
    run_consensus_pyramid_mri_suite,
)
from .instruments.packed_ragged_pyrrev_mri import (
    audit_custom_packed_ragged_pyrrev_jsonl,
    run_packed_ragged_pyrrev_mri_suite,
)
from .instruments.splitk_rollout_ragged_mri import (
    audit_custom_splitk_rollout_ragged_jsonl,
    run_splitk_rollout_ragged_mri_suite,
)
from .instruments.longctx_splitk_mri import (
    audit_custom_longctx_splitk_jsonl,
    run_longctx_splitk_mri_suite,
)
from .instruments.ragged_int4_splitk_suite import (
    audit_custom_ragged_int4_splitk_jsonl,
    run_ragged_int4_splitk_mri_suite,
)
from .instruments.int4_gqa_fused_decode_suite import (
    audit_custom_int4_gqa_fused_decode_jsonl,
    run_int4_gqa_fused_decode_mri_suite,
)
from .instruments.int4_gqa_warpsweep_orderctrl_mri import (
    audit_custom_warpsweep_orderctrl_jsonl,
    run_int4_gqa_warpsweep_orderctrl_mri_suite,
)
from .instruments.int4_tilen_splitk_g2rev_mri import (
    audit_custom_tilen_splitk_g2rev_jsonl,
    run_int4_tilen_splitk_g2rev_mri_suite,
)
from .instruments.int4_lgc_clocklock_causal_mri import (
    audit_custom_lgc_clocklock_jsonl,
    run_int4_lgc_clocklock_causal_mri_suite,
)
from .instruments.forensics import evaluate_forensic_customs_dossier, run_live_forensics_scan
from .instruments.kv_competent_mri import (
    audit_custom_kv_competent_jsonl,
    run_kv_competent_mri_suite,
)
from .instruments.kv_confirm_7b_mri import (
    audit_custom_kv_confirm_jsonl,
    run_kv_confirm_7b_mri_suite,
)
from .instruments.kv_fracture_mri import (
    apply_kivi_or_wrong_axis_to_tensors,
    audit_custom_kv_fracture_jsonl,
    run_kv_fracture_mri_suite,
)
from .instruments.kv_mri import scan_hf_kv_cache_mri
from .instruments.layer_mri import scan_huggingface_model, scan_rwkv7_pth_model
from .instruments.mla_moe import detect_mla_and_moe_anatomy, run_mla_and_moe_mri
from .instruments.multiturn_mri import audit_custom_multiturn_jsonl, run_multiturn_mri_suite
from .instruments.quant_mri import (
    evaluate_omri_ci_policy_gate,
    load_ci_policy_json,
    run_hf_quant_mri_suite,
)
from .instruments.quant_v2 import run_quant_v2_mri_suite
from .instruments.rag_kag_mri import audit_custom_rag_kag_jsonl, run_rag_kag_mri_suite
from .instruments.task_kernel import measure_task_conditioned_memory_kernel
from .mcp_server import run_mcp_stdio_server
from .recipes.auto_slim import compile_omri_slim_plan
from .recipes.transplant import compile_omri_transplant_blueprint
from .report.atlas import render_html_atlas
from .report.atlas_multi import (
    build_omri_model_atlas,
    render_atlas_interactive_html,
    render_atlas_markdown,
)
from .report.diff import compare_unified_omri_reports
from .report.formatters import report_to_markdown, report_to_sarif
from .report.fuse import build_zero_kv_recurrent_report, synthesize_unified_omri_report


def run_unified_omri_scan(
    model_id: str,
    arch: str = "hf",
    vocab_path: Optional[str] = None,
    label: Optional[str] = None,
    revision: Optional[str] = None,
    dtype_str: str = "float16",
    strict_dtype: bool = False,
    trust_remote_code: bool = False,
    n_layer_probes: int = 128,
    max_kernel_tokens: int = 2048,
    n_kv_surgery_probes: int = 24,
    kv_surgery_seq_len: int = 768,
    passkey_lag: int = 640,
    passkey_trials: int = 48,
    eval_multikey_curve: bool = False,
    run_rope_repairs: bool = True,
    emit_kivi_config: Optional[str] = None,
    run_rate_distortion: bool = False,
    verify_slim_recipe: bool = False,
    run_task_kernel: bool = False,
    task_kernel_num_keys: int = 32,
    run_mla_moe: bool = False,
    run_state_certificate: bool = False,
    run_rag_kag_mri: bool = False,
    rag_kag_jsonl: Optional[str] = None,
    run_cot_mri: bool = False,
    cot_jsonl: Optional[str] = None,
    run_agent_mri: bool = False,
    agent_jsonl: Optional[str] = None,
    run_quant_mri: bool = False,
    quant_lowbit_scheme: str = "w3_g64",
    run_quant_v2: bool = False,
    run_multiturn_mri: bool = False,
    multiturn_jsonl: Optional[str] = None,
    run_abstention_mri: bool = False,
    abstention_jsonl: Optional[str] = None,
    run_kv_fracture_mri: bool = False,
    kv_fracture_jsonl: Optional[str] = None,
    run_kv_competent_mri: bool = False,
    kv_competent_jsonl: Optional[str] = None,
    run_kv_confirm_mri: bool = False,
    kv_confirm_jsonl: Optional[str] = None,
    run_evict_retention_mri: bool = False,
    evict_retention_jsonl: Optional[str] = None,
    run_isolated_recent_mri: bool = False,
    isolated_recent_jsonl: Optional[str] = None,
    run_multilingual_mri: bool = False,
    multilingual_jsonl: Optional[str] = None,
    run_script_salient_mri: bool = False,
    script_salient_jsonl: Optional[str] = None,
    run_evict_policy_x_script_mri: bool = False,
    evict_policy_x_script_jsonl: Optional[str] = None,
    run_perhead_span_kv_mri: bool = False,
    perhead_span_kv_jsonl: Optional[str] = None,
    run_head_sync_adakv_mri: bool = False,
    head_sync_adakv_jsonl: Optional[str] = None,
    run_consensus_pyramid_mri: bool = False,
    consensus_pyramid_jsonl: Optional[str] = None,
    run_packed_ragged_pyrrev_mri: bool = False,
    packed_ragged_pyrrev_jsonl: Optional[str] = None,
    run_splitk_rollout_ragged_mri: bool = False,
    splitk_rollout_ragged_jsonl: Optional[str] = None,
    run_longctx_splitk_mri: bool = False,
    longctx_splitk_jsonl: Optional[str] = None,
    run_ragged_int4_splitk_mri: bool = False,
    ragged_int4_splitk_jsonl: Optional[str] = None,
    run_int4_gqa_fused_mri: bool = False,
    int4_gqa_fused_jsonl: Optional[str] = None,
    run_int4_gqa_warpsweep_mri: bool = False,
    int4_gqa_warpsweep_jsonl: Optional[str] = None,
    run_int4_tilen_splitk_mri: bool = False,
    int4_tilen_splitk_jsonl: Optional[str] = None,
    run_int4_lgc_clocklock_mri: bool = False,
    int4_lgc_clocklock_jsonl: Optional[str] = None,
    batch_size_lmin: int = 8,
    seed: int = 20261216,
    out_npz: Optional[str] = None,
    loaded_model: Optional[Any] = None,
    loaded_tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Executes the end-to-end 23-Module OMRI v1.2.6 Tomography Pipeline (Preprints #1–#20) using a SINGLE
    `ModelSession` load in VRAM (`single_model_session_reused = True`), zero silent dtype downgrades,
    and zero fake Zero-KV fallbacks.
    """
    t0 = time.time()
    eff_n_layer = max(32, int(n_layer_probes))
    raw_arrays: Dict[str, np.ndarray] = {}
    splits = SplitRegistry.create(seed=seed, n_layer_probes=eff_n_layer, n_kv_probes=max(1, n_kv_surgery_probes))

    cfg = ScanConfig(
        model_id=model_id,
        arch=arch,
        vocab_path=vocab_path,
        label=label,
        revision=revision,
        dtype_str=dtype_str,
        strict_dtype=strict_dtype,
        trust_remote_code=trust_remote_code,
        n_layer_probes=eff_n_layer,
        max_kernel_tokens=max_kernel_tokens,
        eval_multikey_curve=eval_multikey_curve,
        n_kv_surgery_probes=n_kv_surgery_probes,
        kv_surgery_seq_len=kv_surgery_seq_len,
        max_scale_tokens=min(max_kernel_tokens, 2048),
        passkey_lag=passkey_lag,
        passkey_trials=passkey_trials,
        run_rope_repairs=run_rope_repairs,
        emit_kivi_config=emit_kivi_config,
        run_rate_distortion=run_rate_distortion,
        verify_slim_recipe=verify_slim_recipe,
        run_task_kernel=run_task_kernel,
        task_kernel_num_keys=task_kernel_num_keys,
        run_mla_moe=run_mla_moe,
        run_state_certificate=run_state_certificate,
        run_rag_kag_mri=run_rag_kag_mri,
        rag_kag_jsonl=rag_kag_jsonl,
        run_cot_mri=run_cot_mri,
        cot_jsonl=cot_jsonl,
        run_agent_mri=run_agent_mri,
        agent_jsonl=agent_jsonl,
        run_quant_mri=run_quant_mri,
        quant_lowbit_scheme=quant_lowbit_scheme,
        run_quant_v2=run_quant_v2,
        run_multiturn_mri=run_multiturn_mri,
        multiturn_jsonl=multiturn_jsonl,
        run_abstention_mri=run_abstention_mri,
        abstention_jsonl=abstention_jsonl,
        run_kv_fracture_mri=run_kv_fracture_mri,
        kv_fracture_jsonl=kv_fracture_jsonl,
        run_kv_competent_mri=run_kv_competent_mri,
        kv_competent_jsonl=kv_competent_jsonl,
        run_kv_confirm_mri=run_kv_confirm_mri,
        kv_confirm_jsonl=kv_confirm_jsonl,
        run_evict_retention_mri=run_evict_retention_mri,
        evict_retention_jsonl=evict_retention_jsonl,
        run_isolated_recent_mri=run_isolated_recent_mri,
        isolated_recent_jsonl=isolated_recent_jsonl,
        run_multilingual_mri=run_multilingual_mri,
        multilingual_jsonl=multilingual_jsonl,
        run_script_salient_mri=run_script_salient_mri,
        script_salient_jsonl=script_salient_jsonl,
        run_evict_policy_x_script_mri=run_evict_policy_x_script_mri,
        evict_policy_x_script_jsonl=evict_policy_x_script_jsonl,
        run_perhead_span_kv_mri=run_perhead_span_kv_mri,
        perhead_span_kv_jsonl=perhead_span_kv_jsonl,
        run_head_sync_adakv_mri=run_head_sync_adakv_mri,
        head_sync_adakv_jsonl=head_sync_adakv_jsonl,
        run_consensus_pyramid_mri=run_consensus_pyramid_mri,
        consensus_pyramid_jsonl=consensus_pyramid_jsonl,
        run_packed_ragged_pyrrev_mri=run_packed_ragged_pyrrev_mri,
        packed_ragged_pyrrev_jsonl=packed_ragged_pyrrev_jsonl,
        run_splitk_rollout_ragged_mri=run_splitk_rollout_ragged_mri,
        splitk_rollout_ragged_jsonl=splitk_rollout_ragged_jsonl,
        run_longctx_splitk_mri=run_longctx_splitk_mri,
        longctx_splitk_jsonl=longctx_splitk_jsonl,
        run_ragged_int4_splitk_mri=run_ragged_int4_splitk_mri,
        ragged_int4_splitk_jsonl=ragged_int4_splitk_jsonl,
        run_int4_gqa_fused_mri=run_int4_gqa_fused_mri,
        int4_gqa_fused_jsonl=int4_gqa_fused_jsonl,
        run_int4_gqa_warpsweep_mri=run_int4_gqa_warpsweep_mri,
        int4_gqa_warpsweep_jsonl=int4_gqa_warpsweep_jsonl,
        run_int4_tilen_splitk_mri=run_int4_tilen_splitk_mri,
        int4_tilen_splitk_jsonl=int4_tilen_splitk_jsonl,
        run_int4_lgc_clocklock_mri=run_int4_lgc_clocklock_mri,
        int4_lgc_clocklock_jsonl=int4_lgc_clocklock_jsonl,
        batch_size_lmin=batch_size_lmin,
        seed=seed,
        out_npz=out_npz,
    )

    task_k_rep: Optional[Dict[str, Any]] = None
    mla_moe_rep: Optional[Dict[str, Any]] = None
    rag_kag_rep: Optional[Dict[str, Any]] = None
    cot_rep: Optional[Dict[str, Any]] = None
    agent_rep: Optional[Dict[str, Any]] = None
    quant_rep: Optional[Dict[str, Any]] = None
    quant_v2_rep: Optional[Dict[str, Any]] = None
    multiturn_rep: Optional[Dict[str, Any]] = None
    rwkv7_skipped_flags: List[str] = []
    abstention_rep: Optional[Dict[str, Any]] = None
    kv_fracture_rep: Optional[Dict[str, Any]] = None
    kv_competent_rep: Optional[Dict[str, Any]] = None
    kv_confirm_rep: Optional[Dict[str, Any]] = None
    evict_retention_rep: Optional[Dict[str, Any]] = None
    isolated_recent_rep: Optional[Dict[str, Any]] = None
    multilingual_rep: Optional[Dict[str, Any]] = None
    script_salient_rep: Optional[Dict[str, Any]] = None
    evict_policy_x_script_rep: Optional[Dict[str, Any]] = None
    perhead_span_kv_rep: Optional[Dict[str, Any]] = None
    head_sync_adakv_rep: Optional[Dict[str, Any]] = None
    consensus_pyramid_rep: Optional[Dict[str, Any]] = None
    packed_ragged_pyrrev_rep: Optional[Dict[str, Any]] = None
    splitk_rollout_ragged_rep: Optional[Dict[str, Any]] = None
    longctx_splitk_rep: Optional[Dict[str, Any]] = None
    ragged_int4_splitk_rep: Optional[Dict[str, Any]] = None
    int4_gqa_fused_rep: Optional[Dict[str, Any]] = None
    int4_gqa_warpsweep_rep: Optional[Dict[str, Any]] = None
    int4_tilen_splitk_rep: Optional[Dict[str, Any]] = None
    int4_lgc_clocklock_rep: Optional[Dict[str, Any]] = None

    if arch == "rwkv7_pth":
        if not vocab_path:
            raise ValueError("`vocab_path` (`--vocab`) is required when `--arch rwkv7_pth`")
        layer_rep = scan_rwkv7_pth_model(
            pth_path=model_id,
            vocab_path=vocab_path,
            model_label=label or pathlib.Path(model_id).name,
            revision=revision or "main",
            n_probes=eff_n_layer,
            max_kernel_tokens=max_kernel_tokens,
            eval_multikey_retrieval=eval_multikey_curve,
            seed=seed,
            raw_arrays_out=raw_arrays if out_npz else None,
        )
        kv_rep = build_zero_kv_recurrent_report(layer_rep)
        single_load_flag = True
        for fl_name, fl_val in (
            ("run_task_kernel", run_task_kernel),
            ("run_mla_moe", run_mla_moe),
            ("run_rag_kag_mri", bool(run_rag_kag_mri or rag_kag_jsonl)),
            ("run_cot_mri", bool(run_cot_mri or cot_jsonl)),
            ("run_agent_mri", bool(run_agent_mri or agent_jsonl)),
            ("run_quant_mri", run_quant_mri),
            ("run_quant_v2", run_quant_v2),
            ("run_multiturn_mri", bool(run_multiturn_mri or multiturn_jsonl)),
            ("run_abstention_mri", bool(run_abstention_mri or abstention_jsonl)),
            ("run_kv_fracture_mri", bool(run_kv_fracture_mri or kv_fracture_jsonl)),
            ("run_kv_competent_mri", bool(run_kv_competent_mri or kv_competent_jsonl)),
            ("run_kv_confirm_mri", bool(run_kv_confirm_mri or kv_confirm_jsonl)),
            ("run_evict_retention_mri", bool(run_evict_retention_mri or evict_retention_jsonl)),
            ("run_isolated_recent_mri", bool(run_isolated_recent_mri or isolated_recent_jsonl)),
            ("run_multilingual_mri", bool(run_multilingual_mri or multilingual_jsonl)),
            ("run_script_salient_mri", bool(run_script_salient_mri or script_salient_jsonl)),
            ("run_evict_policy_x_script_mri", bool(run_evict_policy_x_script_mri or evict_policy_x_script_jsonl)),
            ("run_perhead_span_kv_mri", bool(run_perhead_span_kv_mri or perhead_span_kv_jsonl)),
            ("run_head_sync_adakv_mri", bool(run_head_sync_adakv_mri or head_sync_adakv_jsonl)),
            ("run_consensus_pyramid_mri", bool(run_consensus_pyramid_mri or consensus_pyramid_jsonl)),
            ("run_packed_ragged_pyrrev_mri", bool(run_packed_ragged_pyrrev_mri or packed_ragged_pyrrev_jsonl)),
            ("run_splitk_rollout_ragged_mri", bool(run_splitk_rollout_ragged_mri or splitk_rollout_ragged_jsonl)),
            ("run_longctx_splitk_mri", bool(run_longctx_splitk_mri or longctx_splitk_jsonl)),
            ("run_ragged_int4_splitk_mri", bool(run_ragged_int4_splitk_mri or ragged_int4_splitk_jsonl)),
            ("run_int4_gqa_fused_mri", bool(run_int4_gqa_fused_mri or int4_gqa_fused_jsonl)),
            ("run_int4_gqa_warpsweep_mri", bool(run_int4_gqa_warpsweep_mri or int4_gqa_warpsweep_jsonl)),
            ("run_int4_tilen_splitk_mri", bool(run_int4_tilen_splitk_mri or int4_tilen_splitk_jsonl)),
            ("run_int4_lgc_clocklock_mri", bool(run_int4_lgc_clocklock_mri or int4_lgc_clocklock_jsonl)),
        ):
            if fl_val:
                rwkv7_skipped_flags.append(fl_name)
                cfg.record_override(fl_name, True, False, "Skipped on raw --arch rwkv7_pth checkpoint (requires HuggingFace ModelSession)")
    else:
        import torch

        with ModelSession(cfg, loaded_model=loaded_model, loaded_tokenizer=loaded_tokenizer) as session:
            single_load_flag = True
            layer_rep = scan_huggingface_model(
                model_id=model_id,
                revision=revision,
                dtype_str=dtype_str,
                n_probes=eff_n_layer,
                max_kernel_tokens=max_kernel_tokens,
                eval_multikey_retrieval=eval_multikey_curve,
                seed=seed,
                trust_remote_code=trust_remote_code,
                run_state_certificate=run_state_certificate,
                session=session,
                split_registry=splits,
                raw_arrays_out=raw_arrays if out_npz else None,
            )

            configured_attn = infer_configured_attention_layer_indices(session.model.config, session.model)
            if configured_attn is not None and len(configured_attn) == 0:
                # Verified pure recurrent/SSM HuggingFace checkpoint (e.g. pure Mamba-2): measure real recurrent bytes!
                rec_bytes_meas = 0
                try:
                    sample_ids = torch.tensor(
                        [session.tokenizer.encode("State size probe", add_special_tokens=True) or [0]],
                        dtype=torch.long,
                        device=session.device,
                    )
                    with torch.no_grad():
                        o_rec = session.model(sample_ids, use_cache=True)
                    insp_rec = inspect_past_key_values(o_rec.past_key_values, config=session.model.config, model=session.model)
                    rec_bytes_meas = insp_rec.recurrent_total_bytes
                except Exception:
                    rec_bytes_meas = 0
                kv_rep = build_zero_kv_recurrent_report(layer_rep, measured_recurrent_bytes=rec_bytes_meas)
            else:
                kv_rep = scan_hf_kv_cache_mri(
                    model_id=model_id,
                    revision=revision,
                    dtype_str=dtype_str,
                    n_surgery_probes=n_kv_surgery_probes,
                    surgery_seq_len=kv_surgery_seq_len,
                    max_scale_tokens=min(max_kernel_tokens, 2048),
                    passkey_lag=passkey_lag,
                    passkey_trials=passkey_trials,
                    seed=seed,
                    trust_remote_code=trust_remote_code,
                    run_rope_repairs=run_rope_repairs,
                    emit_kivi_config=emit_kivi_config,
                    run_rate_distortion=run_rate_distortion,
                    verify_slim_recipe=verify_slim_recipe,
                    session=session,
                    split_registry=splits,
                    raw_arrays_out=raw_arrays if out_npz else None,
                )

            if run_task_kernel:
                eff_tk_max = min(max_kernel_tokens, 1024) if session.has_hybrid_mamba_cache() else max_kernel_tokens
                task_k_rep = measure_task_conditioned_memory_kernel(
                    forward_last_logits_fn=None,
                    encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                    m_keys=task_kernel_num_keys,
                    max_seq_len=eff_tk_max,
                    seed=splits.task_kernel_seed,
                    forward_prompts_batch_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                        ps, batch_size=batch_size_lmin, verify_invariance_once=True
                    ),
                )

            if run_rag_kag_mri:
                rag_kag_rep = run_rag_kag_mri_suite(
                    forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                        ps, batch_size=batch_size_lmin, verify_invariance_once=True
                    ),
                    encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                    custom_jsonl_path=rag_kag_jsonl,
                    seed=seed,
                )
            elif rag_kag_jsonl:
                rag_kag_rep = {
                    "enabled": True,
                    "instrument_version": __version__,
                    "zero_llm_as_a_judge_calls": True,
                    "zero_external_db_dependencies": True,
                    "rag_positional_and_conflict_mri": None,
                    "kag_multihop_subspace_mri": None,
                    "custom_jsonl_trace_audit": audit_custom_rag_kag_jsonl(
                        forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                            ps, batch_size=batch_size_lmin, verify_invariance_once=True
                        ),
                        encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                        jsonl_path=rag_kag_jsonl,
                    ),
                }

            if run_cot_mri:
                cot_rep = run_cot_mri_suite(
                    forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                        ps, batch_size=batch_size_lmin, verify_invariance_once=True
                    ),
                    encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                    custom_jsonl_path=cot_jsonl,
                    seed=seed,
                )
            elif cot_jsonl:
                cot_rep = {
                    "enabled": True,
                    "instrument_version": __version__,
                    "zero_llm_as_a_judge_calls": True,
                    "zero_external_db_dependencies": True,
                    "cot_faithfulness_and_sycophancy_mri": None,
                    "cot_yates_and_telescoping_mri": None,
                    "custom_jsonl_trace_audit": audit_custom_cot_jsonl(
                        forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                            ps, batch_size=batch_size_lmin, verify_invariance_once=True
                        ),
                        encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                        jsonl_path=cot_jsonl,
                    ),
                }

            if run_agent_mri:
                agent_rep = run_agent_mri_suite(
                    forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                        ps, batch_size=batch_size_lmin, verify_invariance_once=True
                    ),
                    encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                    custom_jsonl_path=agent_jsonl,
                    seed=seed,
                )
            elif agent_jsonl:
                agent_rep = {
                    "enabled": True,
                    "instrument_version": __version__,
                    "zero_llm_as_a_judge_calls": True,
                    "zero_external_db_dependencies": True,
                    "agent_hierarchy_and_binding_mri": None,
                    "agent_yates_and_telescoping_mri": None,
                    "custom_jsonl_trace_audit": audit_custom_agent_jsonl(
                        forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                            ps, batch_size=batch_size_lmin, verify_invariance_once=True
                        ),
                        encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                        jsonl_path=agent_jsonl,
                    ),
                }

            if run_quant_mri:
                quant_rep = run_hf_quant_mri_suite(
                    model=session.model,
                    forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                        ps, batch_size=batch_size_lmin, verify_invariance_once=True
                    ),
                    encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                    lowbit_scheme=quant_lowbit_scheme,
                    seed=seed,
                )

            if run_quant_v2:
                quant_v2_rep = run_quant_v2_mri_suite(
                    model=session.model,
                    forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                        ps, batch_size=batch_size_lmin, verify_invariance_once=True
                    ),
                    encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                    lowbit_scheme=quant_lowbit_scheme,
                    seed=seed,
                )

            multiturn_rep: Optional[Dict[str, Any]] = None
            if run_multiturn_mri:
                multiturn_rep = run_multiturn_mri_suite(
                    forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                        ps, batch_size=batch_size_lmin, verify_invariance_once=True
                    ),
                    encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                    n_cal_per_cell=6,
                    n_eval_per_cell=6,
                    seed=seed,
                    custom_jsonl_path=multiturn_jsonl,
                )
            elif multiturn_jsonl:
                multiturn_rep = {
                    "enabled": True,
                    "instrument_version": __version__,
                    "zero_llm_as_a_judge_calls": True,
                    "zero_external_db_dependencies": True,
                    "custom_jsonl_trace_audit": audit_custom_multiturn_jsonl(
                        forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                            ps, batch_size=batch_size_lmin, verify_invariance_once=True
                        ),
                        encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                        jsonl_path=multiturn_jsonl,
                    ),
                }

            abstention_rep = None
            if run_abstention_mri:
                abstention_rep = run_abstention_mri_suite(
                    forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                        ps, batch_size=batch_size_lmin, verify_invariance_once=True
                    ),
                    encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                    n_cal_blocks=8,
                    n_eval_blocks=16,
                    seed=seed,
                    custom_jsonl_path=abstention_jsonl,
                )
            elif abstention_jsonl:
                abstention_rep = {
                    "enabled": True,
                    "instrument_version": __version__,
                    "zero_llm_as_a_judge_calls": True,
                    "zero_external_db_dependencies": True,
                    "custom_jsonl_trace_audit": audit_custom_abstention_jsonl(
                        forward_prompts_fn=lambda ps: session.forward_prompts_last_logits_lmin(
                            ps, batch_size=batch_size_lmin, verify_invariance_once=True
                        ),
                        encode_fn=lambda s: list(session.tokenizer.encode(s, add_special_tokens=False)),
                        jsonl_path=abstention_jsonl,
                    ),
                }

            if run_kv_fracture_mri or kv_fracture_jsonl:
                def _fwd_twostage_kv(pre_ids: List[int], suf_ids: List[int], kv_arm: str) -> np.ndarray:
                    import inspect as _insp
                    p_t = torch.tensor([pre_ids], dtype=torch.long, device=session.device)
                    s_t = torch.tensor([suf_ids], dtype=torch.long, device=session.device)
                    cpos = torch.arange(len(pre_ids), len(pre_ids) + len(suf_ids), dtype=torch.long, device=session.device)
                    extra_kw: Dict[str, Any] = {}
                    try:
                        if "cache_position" in _insp.signature(session.model.forward).parameters:
                            extra_kw["cache_position"] = cpos
                    except (TypeError, ValueError):
                        extra_kw["cache_position"] = cpos
                    with torch.no_grad():
                        out_p = session.model(p_t, use_cache=True)
                        snap_p = VerifiedSnapshot(out_p.past_key_values, config=session.model.config, model=session.model)
                        if kv_arm == "kivi4" and len(snap_p.insp.attention_layers) > 0:
                            c_arm = snap_p.restore(
                                out_p.past_key_values,
                                kv_mutator=lambda _li, k, v: apply_kivi_or_wrong_axis_to_tensors(k, v, bits=4, group_size=32, residual_len=32, wrong_axis=False)[:2],
                            )
                        else:
                            c_arm = snap_p.restore(out_p.past_key_values)
                        out_s = call_model_with_cache(session.model, s_t, c_arm, use_cache=True, **extra_kw)
                        return out_s.logits[0, -1].detach().float().cpu().numpy().astype(np.float64)

                enc_fn = lambda s: list(session.tokenizer.encode(s, add_special_tokens=False))
                if run_kv_fracture_mri:
                    kv_fracture_rep = run_kv_fracture_mri_suite(
                        forward_twostage_fn=_fwd_twostage_kv,
                        encode_fn=enc_fn,
                        n_cal_blocks=4,
                        n_eval_blocks=8,
                        seed=seed,
                        custom_jsonl_path=kv_fracture_jsonl,
                    )
                else:
                    kv_fracture_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "zero_llm_as_a_judge_calls": True,
                        "zero_external_db_dependencies": True,
                        "custom_jsonl_trace_audit": audit_custom_kv_fracture_jsonl(
                            forward_twostage_fn=_fwd_twostage_kv,
                            encode_fn=enc_fn,
                            jsonl_path=kv_fracture_jsonl,
                        ),
                    }

            if run_kv_competent_mri or kv_competent_jsonl:
                if run_kv_competent_mri:
                    kv_competent_rep = run_kv_competent_mri_suite(
                        loaded_model=session.model,
                        loaded_tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if kv_competent_jsonl:
                        kv_competent_rep["custom_jsonl_trace_audit"] = audit_custom_kv_competent_jsonl(kv_competent_jsonl)
                else:
                    kv_competent_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_kv_competent_jsonl(kv_competent_jsonl),
                    }

            if run_kv_confirm_mri or kv_confirm_jsonl:
                if run_kv_confirm_mri:
                    kv_confirm_rep = run_kv_confirm_7b_mri_suite(
                        loaded_model=session.model,
                        loaded_tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if kv_confirm_jsonl:
                        kv_confirm_rep["custom_jsonl_trace_audit"] = audit_custom_kv_confirm_jsonl(kv_confirm_jsonl)
                else:
                    kv_confirm_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_kv_confirm_jsonl(kv_confirm_jsonl),
                    }

            if run_evict_retention_mri or evict_retention_jsonl:
                if run_evict_retention_mri:
                    evict_retention_rep = run_evict_retention_mri_suite(
                        loaded_model=session.model,
                        loaded_tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if evict_retention_jsonl:
                        evict_retention_rep["custom_jsonl_trace_audit"] = audit_custom_evict_retention_jsonl(evict_retention_jsonl)
                else:
                    evict_retention_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_evict_retention_jsonl(evict_retention_jsonl),
                    }

            if run_isolated_recent_mri or isolated_recent_jsonl:
                if run_isolated_recent_mri:
                    isolated_recent_rep = run_isolated_recent_mri_suite(
                        loaded_model=session.model,
                        loaded_tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if isolated_recent_jsonl:
                        isolated_recent_rep["custom_jsonl_trace_audit"] = audit_custom_isolated_recent_jsonl(isolated_recent_jsonl)
                else:
                    isolated_recent_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_isolated_recent_jsonl(isolated_recent_jsonl),
                    }

            if run_multilingual_mri or multilingual_jsonl:
                if run_multilingual_mri:
                    multilingual_rep = run_multilingual_mri_suite(
                        loaded_model=session.model,
                        loaded_tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if multilingual_jsonl:
                        multilingual_rep["custom_jsonl_trace_audit"] = audit_custom_multilingual_jsonl(multilingual_jsonl)
                else:
                    multilingual_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_multilingual_jsonl(multilingual_jsonl),
                    }

            if run_script_salient_mri or script_salient_jsonl:
                if run_script_salient_mri:
                    script_salient_rep = run_script_salient_mri_suite(
                        loaded_model=session.model,
                        loaded_tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if script_salient_jsonl:
                        script_salient_rep["custom_jsonl_trace_audit"] = audit_custom_script_salient_jsonl(script_salient_jsonl)
                else:
                    script_salient_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_script_salient_jsonl(script_salient_jsonl),
                    }

            if run_evict_policy_x_script_mri or evict_policy_x_script_jsonl:
                if run_evict_policy_x_script_mri:
                    evict_policy_x_script_rep = run_evict_policy_x_script_mri_suite(
                        loaded_model=session.model,
                        loaded_tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if evict_policy_x_script_jsonl:
                        evict_policy_x_script_rep["custom_jsonl_trace_audit"] = audit_custom_evict_policy_x_script_jsonl(evict_policy_x_script_jsonl)
                else:
                    evict_policy_x_script_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_evict_policy_x_script_jsonl(evict_policy_x_script_jsonl),
                    }

            if run_perhead_span_kv_mri or perhead_span_kv_jsonl:
                if run_perhead_span_kv_mri:
                    perhead_span_kv_rep = run_perhead_span_kv_mri_suite(
                        loaded_model=session.model,
                        loaded_tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if perhead_span_kv_jsonl:
                        perhead_span_kv_rep["custom_jsonl_trace_audit"] = audit_custom_perhead_span_kv_jsonl(perhead_span_kv_jsonl)
                else:
                    perhead_span_kv_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_perhead_span_kv_jsonl(perhead_span_kv_jsonl),
                    }

            if run_head_sync_adakv_mri or head_sync_adakv_jsonl:
                if run_head_sync_adakv_mri:
                    head_sync_adakv_rep = run_head_sync_adakv_mri_suite(
                        loaded_model=session.model,
                        loaded_tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if head_sync_adakv_jsonl:
                        head_sync_adakv_rep["custom_jsonl_trace_audit"] = audit_custom_head_sync_adakv_jsonl(head_sync_adakv_jsonl)
                else:
                    head_sync_adakv_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_head_sync_adakv_jsonl(head_sync_adakv_jsonl),
                    }

            if run_consensus_pyramid_mri or consensus_pyramid_jsonl:
                if run_consensus_pyramid_mri:
                    consensus_pyramid_rep = run_consensus_pyramid_mri_suite(
                        loaded_model=session.model,
                        loaded_tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if consensus_pyramid_jsonl:
                        consensus_pyramid_rep["custom_jsonl_trace_audit"] = audit_custom_consensus_pyramid_jsonl(consensus_pyramid_jsonl)
                else:
                    consensus_pyramid_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_consensus_pyramid_jsonl(consensus_pyramid_jsonl),
                    }

            if run_packed_ragged_pyrrev_mri or packed_ragged_pyrrev_jsonl:
                if run_packed_ragged_pyrrev_mri:
                    packed_ragged_pyrrev_rep = run_packed_ragged_pyrrev_mri_suite(
                        model=session.model,
                        tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if packed_ragged_pyrrev_jsonl:
                        packed_ragged_pyrrev_rep["custom_jsonl_trace_audit"] = audit_custom_packed_ragged_pyrrev_jsonl(packed_ragged_pyrrev_jsonl)
                else:
                    packed_ragged_pyrrev_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_packed_ragged_pyrrev_jsonl(packed_ragged_pyrrev_jsonl),
                    }

            if run_splitk_rollout_ragged_mri or splitk_rollout_ragged_jsonl:
                if run_splitk_rollout_ragged_mri:
                    splitk_rollout_ragged_rep = run_splitk_rollout_ragged_mri_suite(
                        model=session.model,
                        tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if splitk_rollout_ragged_jsonl:
                        splitk_rollout_ragged_rep["custom_jsonl_trace_audit"] = audit_custom_splitk_rollout_ragged_jsonl(splitk_rollout_ragged_jsonl)
                else:
                    splitk_rollout_ragged_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_splitk_rollout_ragged_jsonl(splitk_rollout_ragged_jsonl),
                    }

            if run_longctx_splitk_mri or longctx_splitk_jsonl:
                if run_longctx_splitk_mri:
                    longctx_splitk_rep = run_longctx_splitk_mri_suite(
                        model=session.model,
                        tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if longctx_splitk_jsonl:
                        longctx_splitk_rep["custom_jsonl_trace_audit"] = audit_custom_longctx_splitk_jsonl(longctx_splitk_jsonl)
                else:
                    longctx_splitk_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_longctx_splitk_jsonl(longctx_splitk_jsonl),
                    }

            if run_ragged_int4_splitk_mri or ragged_int4_splitk_jsonl:
                if run_ragged_int4_splitk_mri:
                    ragged_int4_splitk_rep = run_ragged_int4_splitk_mri_suite(
                        model=session.model,
                        tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if ragged_int4_splitk_jsonl:
                        ragged_int4_splitk_rep["custom_jsonl_trace_audit"] = audit_custom_ragged_int4_splitk_jsonl(ragged_int4_splitk_jsonl)
                else:
                    ragged_int4_splitk_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_ragged_int4_splitk_jsonl(ragged_int4_splitk_jsonl),
                    }

            if run_int4_gqa_fused_mri or int4_gqa_fused_jsonl:
                if run_int4_gqa_fused_mri:
                    int4_gqa_fused_rep = run_int4_gqa_fused_decode_mri_suite(
                        model=session.model,
                        tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if int4_gqa_fused_jsonl:
                        int4_gqa_fused_rep["custom_jsonl_trace_audit"] = audit_custom_int4_gqa_fused_decode_jsonl(int4_gqa_fused_jsonl)
                else:
                    int4_gqa_fused_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_int4_gqa_fused_decode_jsonl(int4_gqa_fused_jsonl),
                    }

            if run_int4_gqa_warpsweep_mri or int4_gqa_warpsweep_jsonl:
                if run_int4_gqa_warpsweep_mri:
                    int4_gqa_warpsweep_rep = run_int4_gqa_warpsweep_orderctrl_mri_suite(
                        model=session.model,
                        tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if int4_gqa_warpsweep_jsonl:
                        int4_gqa_warpsweep_rep["custom_jsonl_trace_audit"] = audit_custom_warpsweep_orderctrl_jsonl(int4_gqa_warpsweep_jsonl)
                else:
                    int4_gqa_warpsweep_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_warpsweep_orderctrl_jsonl(int4_gqa_warpsweep_jsonl),
                    }

            if run_int4_tilen_splitk_mri or int4_tilen_splitk_jsonl:
                if run_int4_tilen_splitk_mri:
                    int4_tilen_splitk_rep = run_int4_tilen_splitk_g2rev_mri_suite(
                        model=session.model,
                        tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if isinstance(int4_tilen_splitk_rep, dict):
                        int4_tilen_splitk_rep.setdefault("enabled", True)
                    if int4_tilen_splitk_jsonl:
                        int4_tilen_splitk_rep["custom_jsonl_trace_audit"] = audit_custom_tilen_splitk_g2rev_jsonl(int4_tilen_splitk_jsonl)
                else:
                    int4_tilen_splitk_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_tilen_splitk_g2rev_jsonl(int4_tilen_splitk_jsonl),
                    }

            if run_int4_lgc_clocklock_mri or int4_lgc_clocklock_jsonl:
                if run_int4_lgc_clocklock_mri:
                    int4_lgc_clocklock_rep = run_int4_lgc_clocklock_causal_mri_suite(
                        model=session.model,
                        tokenizer=session.tokenizer,
                        seed=seed,
                    )
                    if int4_lgc_clocklock_jsonl:
                        int4_lgc_clocklock_rep["custom_jsonl_trace_audit"] = audit_custom_lgc_clocklock_jsonl(int4_lgc_clocklock_jsonl)
                else:
                    int4_lgc_clocklock_rep = {
                        "enabled": True,
                        "instrument_version": __version__,
                        "custom_jsonl_trace_audit": audit_custom_lgc_clocklock_jsonl(int4_lgc_clocklock_jsonl),
                    }

            det_mm = detect_mla_and_moe_anatomy(session.model)
            if run_mla_moe or det_mm["has_mla"] or det_mm["has_moe"]:
                with session.mamba_chunk_override(max_chunk=64):
                    mla_moe_rep = run_mla_and_moe_mri(
                        model=session.model,
                        tokenizer=session.tokenizer,
                        probes=splits.all_layer_probes(),
                        device=session.device,
                        seed=seed,
                    )

    unified = synthesize_unified_omri_report(
        layer_report=layer_rep,
        kv_report=kv_rep,
        task_kernel_report=task_k_rep,
        mla_moe_report=mla_moe_rep,
        rag_kag_mri_report=rag_kag_rep,
        cot_mri_report=cot_rep,
        agent_mri_report=agent_rep,
        quant_mri_report=quant_rep,
        quant_v2_report=quant_v2_rep,
        multiturn_mri_report=multiturn_rep,
        abstention_mri_report=abstention_rep,
        kv_fracture_mri_report=kv_fracture_rep,
        kv_competent_mri_report=kv_competent_rep,
        kv_confirm_mri_report=kv_confirm_rep,
        evict_retention_mri_report=evict_retention_rep,
        isolated_recent_mri_report=isolated_recent_rep,
        multilingual_mri_report=multilingual_rep,
        script_salient_mri_report=script_salient_rep,
        evict_policy_x_script_mri_report=evict_policy_x_script_rep,
        perhead_span_kv_mri_report=perhead_span_kv_rep,
        head_sync_adakv_mri_report=head_sync_adakv_rep,
        consensus_pyramid_mri_report=consensus_pyramid_rep,
        packed_ragged_pyrrev_mri_report=packed_ragged_pyrrev_rep,
        splitk_rollout_ragged_mri_report=splitk_rollout_ragged_rep,
        longctx_splitk_mri_report=longctx_splitk_rep,
        ragged_int4_splitk_mri_report=ragged_int4_splitk_rep,
        int4_gqa_fused_mri_report=int4_gqa_fused_rep,
        int4_gqa_warpsweep_mri_report=int4_gqa_warpsweep_rep,
        int4_tilen_splitk_mri_report=int4_tilen_splitk_rep,
        int4_lgc_clocklock_mri_report=int4_lgc_clocklock_rep,
    )
    unified["single_model_session_reused"] = single_load_flag
    unified["total_unified_elapsed_sec"] = round(time.time() - t0, 2)
    if rwkv7_skipped_flags:
        unified["rwkv7_pth_unsupported_instruments_skipped"] = rwkv7_skipped_flags
        unified["provenance_overrides"] = list(cfg.overrides)

    if out_npz and raw_arrays:
        unified["npz_raw_probes_sidecar"] = write_npz_sidecar(out_npz, raw_arrays)

    return unified


def _add_common_output_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--version", action="version", version=f"omri {__version__} (schema {SCHEMA_VERSION})")
    ap.add_argument("--out", "--out-json", dest="out_json", required=False, default=None, help="Output JSON report path")
    ap.add_argument("--out-npz", default=None, help="Optional compressed .npz sidecar of raw per-probe vectors")
    ap.add_argument("--out-html", default=None, help="Optional zero-CDN offline HTML5/SVG MRI Atlas path")
    ap.add_argument("--trust-remote-code", action="store_true", help="Explicitly allow HuggingFace custom Python code")
    ap.add_argument("--strict-dtype", action="store_true", help="Disable automatic sm75 BF16->FP16 / CPU FP32 fallback")


def main_unified(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="omri",
        description=f"OMRI (Open LLM MRI) v{__version__} — Unified 2-in-1 Layer & Live KV-Cache Mechanistic MRI Suite",
    )
    _add_common_output_args(ap)
    ap.add_argument(
        "--mode",
        default="full",
        choices=["full", "merge", "diff", "atlas", "atlas-multi", "check", "forensics", "slim", "transplant", "mcp"],
        help="Execution mode",
    )
    ap.add_argument("--format", default="json", choices=["json", "sarif", "md"], help="Output format for check/diff/forensics/slim/transplant/atlas-multi")
    ap.add_argument("--tier", default="balanced_prod", choices=["lossless_safe", "balanced_prod", "ultra_slim"], help="Auto-Slim compression tier")
    ap.add_argument("--max-class-ratio", type=float, default=1.25, help="Worst-domain distortion ceiling for Auto-Slim knapsack")
    ap.add_argument("--target-context-len", type=int, default=131072, help="Projected context length for `--mode slim`")
    ap.add_argument("--target-batch-size", type=int, default=16, help="Projected batch size for `--mode slim`")
    ap.add_argument("--target-mode", default="pure_o1", choices=["pure_o1", "hybrid_9to1", "arkon_pure_o1"], help="Transplant target mode")
    ap.add_argument("--claimed-max-context", type=int, default=None, help="Optional claimed context length for Forensics F6")
    ap.add_argument("--reports", default=None, help="Comma-separated JSON report paths for `--mode atlas-multi`")
    ap.add_argument("--arch", default="hf", choices=["hf", "rwkv7_pth"], help="Backend family for `--mode full`")
    ap.add_argument("--model", default=None, help="HuggingFace model ID or `.pth` path for `--mode full`")
    ap.add_argument("--vocab", default=None, help="Vocab file for `--arch rwkv7_pth`")
    ap.add_argument("--label", default=None, help="Display label for `--arch rwkv7_pth`")
    ap.add_argument("--revision", default=None, help="Optional git revision / 40-char commit SHA")
    ap.add_argument("--dtype", default="float16", choices=["bfloat16", "float16", "float32", "nf4_fp16"])
    ap.add_argument("--n-layer-probes", type=int, default=128)
    ap.add_argument("--max-kernel-tokens", type=int, default=2048)
    ap.add_argument("--n-kv-surgery-probes", type=int, default=24)
    ap.add_argument("--kv-surgery-seq-len", type=int, default=768)
    ap.add_argument("--passkey-lag", type=int, default=640)
    ap.add_argument("--passkey-trials", type=int, default=48)
    ap.add_argument("--eval-multikey-curve", action="store_true")
    ap.add_argument("--emit-kivi-config", default=None, help="Export zero-cost deployable KIVI/RoPE repair JSON")
    ap.add_argument("--rate-distortion", action="store_true", help="Run Lagrangian Pareto KV-Cache budget allocator")
    ap.add_argument("--verify-slim-recipe", action="store_true", help="Run closed-loop Split-Conformal & Clopper-Pearson verifier")
    ap.add_argument("--task-kernel", action="store_true", help="Measure non-ceiling task-conditioned memory kernel K_task(Delta|q)")
    ap.add_argument("--task-kernel-keys", type=int, default=32, help="Competing keys M (32 or 64) for --task-kernel")
    ap.add_argument("--mla-moe", action="store_true", help="Run DeepSeek MLA latent & Sparse MoE router MRI")
    ap.add_argument("--state-certificate", action="store_true", help="Run Runtime-vs-Config SWA & Mamba chunk invariance audit")
    ap.add_argument("--rag-kag-mri", "--run-rag-kag-mri", dest="rag_kag_mri", action="store_true", help="Run OMRI-RK counterfactual RAG Positional, Stale-Consensus & KAG Subspace Multi-Hop MRI")
    ap.add_argument("--rag-jsonl", default=None, help="Audit custom production RAG/KAG JSONL traces (zero LLM-as-a-Judge)")
    ap.add_argument("--cot-mri", "--run-cot-mri", dest="cot_mri", action="store_true", help="Run OMRI-COT counterfactual Chain-of-Thought Faithfulness & Sycophancy MRI")
    ap.add_argument("--cot-jsonl", default=None, help="Audit custom production <think>/CoT JSONL traces (zero LLM-as-a-Judge)")
    ap.add_argument("--agent-mri", "--run-agent-mri", dest="agent_mri", action="store_true", help="Run OMRI-AGENT counterfactual Tool-Use Argument Binding & Indirect Prompt-Injection Hierarchy MRI")
    ap.add_argument("--agent-jsonl", default=None, help="Audit custom production MCP/agent tool-use JSONL traces (zero LLM-as-a-Judge)")
    ap.add_argument("--quant-mri", "--run-quant-mri", dest="quant_mri", action="store_true", help="Run OMRI-QUANT differential quantization fracture scan & bitrate-matched closed-loop pillar repair")
    ap.add_argument("--quant-scheme", default="w3_g64", choices=["w8_per_channel", "nf4_g64", "w4_g128", "w3_g64"], help="Target low-bit quantization scheme for --quant-mri / --quant-v2")
    ap.add_argument("--quant-v2", "--run-quant-v2", dest="quant_v2", action="store_true", help="Run OMRI-QUANT v2 2-player Shapley operator decomposition & margin calibration MRI")
    ap.add_argument("--multiturn-mri", "--run-multiturn-mri", dest="multiturn_mri", action="store_true", help="Run OMRI-MULTITURN counterfactual Dialogue-State Revision & Stale-Turn Echo MRI")
    ap.add_argument("--multiturn-jsonl", default=None, help="Audit custom multi-turn JSONL transcripts for stale-turn echo (zero LLM-as-a-Judge)")
    ap.add_argument("--abstention-mri", "--run-abstention-mri", dest="abstention_mri", action="store_true", help="Run OMRI-ABSTENTION logit-level unanswerable-slot calibration MRI")
    ap.add_argument("--abstention-jsonl", default=None, help="Audit custom present/absent JSONL transcripts for abstention failures (zero LLM-as-a-Judge)")
    ap.add_argument("--kv-fracture-mri", "--run-kv-fracture-mri", dest="kv_fracture_mri", action="store_true", help="Run OMRI-KVCACHE-FRACTURE live KIVI-INT4 vs native KV-cache state-revision MRI")
    ap.add_argument("--kv-fracture-jsonl", default=None, help="Audit custom prefix/suffix JSONL traces under native vs KIVI-INT4 KV cache")
    ap.add_argument("--kv-competent-mri", "--run-kv-competent-mri", dest="kv_competent_mri", action="store_true", help="Run OMRI-KVCACHE-COMPETENT-2K single-axis 2x2 KV factorial & matched-byte eviction audit")
    ap.add_argument("--kv-competent-jsonl", default=None, help="Audit custom KV competent JSONL traces (zero LLM-as-a-Judge)")
    ap.add_argument("--kv-confirm-mri", "--run-kv-confirm-mri", dest="kv_confirm_mri", action="store_true", help="Run OMRI-KVCACHE-CONFIRM-7B physical per-layer byte-parity & Template B overwrite audit")
    ap.add_argument("--kv-confirm-jsonl", default=None, help="Audit custom KV confirm JSONL traces (zero LLM-as-a-Judge)")
    ap.add_argument("--evict-retention-mri", "--run-evict-retention-mri", dest="evict_retention_mri", action="store_true", help="Run OMRI-EVICT-RETENTION-LOG Q-blocked retention-cliff & H2O DiD tomography")
    ap.add_argument("--evict-retention-jsonl", default=None, help="Audit custom eviction retention JSONL logs (conservation & KL chain rule)")
    ap.add_argument("--isolated-recent-mri", "--run-isolated-recent-mri", dest="isolated_recent_mri", action="store_true", help="Run OMRI-ISOLATED-RECENT-SWEEP disjoint 2x2 recency-vs-attention tomography")
    ap.add_argument("--isolated-recent-jsonl", default=None, help="Audit custom isolated-recent JSONL logs (no-eps FP64 KL)")
    ap.add_argument("--multilingual-mri", "--run-multilingual-mri", dest="multilingual_mri", action="store_true", help="Run OMRI-MULTILINGUAL cross-lingual fertility, ASCII pool & live KV eviction tomography")
    ap.add_argument("--multilingual-jsonl", default=None, help="Audit custom multilingual JSONL logs (no-eps FP64 KL)")
    ap.add_argument("--script-salient-mri", "--run-script-salient-mri", dest="script_salient_mri", action="store_true", help="Run OMRI-SCRIPT-SALIENT-2X2 bidirectional single-token script-switch crossover & Hook-vs-Eager H2O audit")
    ap.add_argument("--script-salient-jsonl", default=None, help="Audit custom 2x2 script-salient JSONL logs (no-eps FP64 KL & survival DiD)")
    ap.add_argument("--evict-policy-x-script-mri", "--run-evict-policy-x-script-mri", dest="evict_policy_x_script_mri", action="store_true", help="Run OMRI-EVICT-POLICY-X-SCRIPT matched-K=502 policy family (H2O, H2O_W32, SnapKV_W32, TOVA, KeyL2Min, KeyL2Max, Streaming) x script-switch crossover")
    ap.add_argument("--evict-policy-x-script-jsonl", default=None, help="Audit custom policy x script crossover JSONL logs (telescoping & DiD conservation)")
    ap.add_argument("--perhead-span-kv-mri", "--run-perhead-span-kv-mri", dest="perhead_span_kv_mri", action="store_true", help="Run OMRI-PERHEAD-AND-SPAN-KV matched-byte [1, H_kv, 502, D] per-KV-head vs shared-layer & 2x3 span-width (w=1 vs w=5) x pooling (k=1, avg5, max5) tomography")
    ap.add_argument("--perhead-span-kv-jsonl", default=None, help="Audit custom per-head & span x pooling JSONL logs (2x2 interaction & MQA 0.0 conservation)")
    ap.add_argument("--head-sync-adakv-mri", "--run-head-sync-adakv-mri", dest="head_sync_adakv_mri", action="store_true", help="Run OMRI-HEAD-SYNC-VS-ADAKV target-pinned 2x2 causal mediation & matched-active-byte Ada-KV / consensus bridge tomography")
    ap.add_argument("--head-sync-adakv-jsonl", default=None, help="Audit custom 2x2 head-sync mediation & Ada-KV active-byte conservation JSONL logs")
    ap.add_argument("--consensus-pyramid-mri", "--run-consensus-pyramid-mri", dest="consensus_pyramid_mri", action="store_true", help="Run OMRI-CONSENSUS-PYRAMID-PHYSMEM deployable zero-oracle consensus vs PyramidKV funnel vs physical-byte-matched Ada-KV & stratum-matched coupling tomography")
    ap.add_argument("--consensus-pyramid-jsonl", default=None, help="Audit custom PyramidKV schedule, padded-matched parity & stratum JSONL logs")
    ap.add_argument("--packed-ragged-pyrrev-mri", "--run-packed-ragged-pyrrev-mri", dest="packed_ragged_pyrrev_mri", action="store_true", help="Run OMRI-PACKED-RAGGED-PYRREV-POWER flat-packed ragged Triton KV compaction & PyramidKV mirror/propR causal dissection")
    ap.add_argument("--packed-ragged-pyrrev-jsonl", default=None, help="Audit custom packed-ragged payload & PyramidKV schedule conservation JSONL logs")
    ap.add_argument("--splitk-rollout-ragged-mri", "--run-splitk-rollout-ragged-mri", dest="splitk_rollout_ragged_mri", action="store_true", help="Run OMRI-SPLITK-2X2PYR-ROLLOUT two-stage Split-K Triton ragged decode, fused scatter-append, 2x2 PyramidKV DiD & 16-step teacher-forced rollout tomography")
    ap.add_argument("--splitk-rollout-ragged-jsonl", default=None, help="Audit custom Split-K 5-way storage, 2x2 PyramidKV & 16-step rollout conservation JSONL logs")
    ap.add_argument("--longctx-splitk-mri", "--run-longctx-splitk-mri", dest="longctx_splitk_mri", action="store_true", help="Run OMRI-LONGCTX-SPLITK-LAM75-CROSSOVER 2D KxS Split-K crossover map, K=500 S=16 den_safe check & 32-step rollout tomography")
    ap.add_argument("--longctx-splitk-jsonl", default=None, help="Audit custom 32-step rollout, KM tau & Split-K S*(K) crossover JSONL logs")
    ap.add_argument("--ragged-int4-splitk-mri", "--run-ragged-int4-splitk-mri", dest="ragged_int4_splitk_mri", action="store_true", help="Run OMRI-RAGGED-INT4-SPLITK-8K flat-packed ragged uint8 INT4 Split-K geometry & tol=0 byte-accounting audit")
    ap.add_argument("--ragged-int4-splitk-jsonl", default=None, help="Audit custom ragged INT4 Split-K tol=0 backing-byte & equal-byte JSONL logs")
    ap.add_argument("--int4-gqa-fused-mri", "--run-int4-gqa-fused-mri", dest="int4_gqa_fused_mri", action="store_true", help="Run OMRI-INT4-GQA-FUSED-8K matched-graph coalesced K-layout & GQA-grouped INT4 Split-K v2b config audit")
    ap.add_argument("--int4-gqa-fused-jsonl", default=None, help="Audit custom GQA-fused INT4 Split-K tol=0, 0-spill & equal-byte JSONL logs")
    ap.add_argument("--int4-gqa-warpsweep-mri", "--run-int4-gqa-warpsweep-mri", dest="int4_gqa_warpsweep_mri", action="store_true", help="Run OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL zero-KV/transformer structural entrypoint")
    ap.add_argument("--int4-gqa-warpsweep-jsonl", default=None, help="Audit custom warp-sweep held-out split, tol=0, 0-spill JSONL logs")
    ap.add_argument("--int4-tilen-splitk-mri", "--run-int4-tilen-splitk-mri", dest="int4_tilen_splitk_mri", action="store_true", help="Run OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV zero-KV/transformer structural entrypoint")
    ap.add_argument("--int4-tilen-splitk-jsonl", default=None, help="Audit custom common-support TILE_N x S x nw held-out split, tol=0, 0-spill JSONL logs")
    ap.add_argument("--int4-lgc-clocklock-mri", "--run-int4-lgc-clocklock-mri", dest="int4_lgc_clocklock_mri", action="store_true", help="Run OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER zero-KV/transformer structural entrypoint")
    ap.add_argument("--int4-lgc-clocklock-jsonl", default=None, help="Audit custom locked-clock (-lgc) SM frequency, 0x0, rgc_rc=0 JSONL logs")
    ap.add_argument("--policy", default=None, help="Optional JSON policy file for `--mode check` CI deployment gate")
    ap.add_argument("--batch-size-lmin", type=int, default=8, help="Batch size for zero-padding L_min forward accelerator")
    ap.add_argument("--layer-json", default=None, help="Existing Layer MRI JSON (`--mode merge` or `--mode atlas`)")
    ap.add_argument("--kv-json", default=None, help="Existing KV-Cache MRI JSON (`--mode merge`)")
    ap.add_argument("--allow-mismatch", action="store_true", help="Override model/layer compatibility guard in merge/diff")
    ap.add_argument("--before-json", default=None, help="Baseline unified JSON for `--mode diff`")
    ap.add_argument("--after-json", default=None, help="Candidate unified JSON for `--mode diff`")
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args(list(argv) if argv is not None else None)

    def _emit_formatted(obj: Dict[str, Any], out_p: Optional[str], fmt: str, artifact_uri: str = "model-report.json") -> None:
        if fmt == "sarif":
            sarif_obj = report_to_sarif(obj, artifact_uri=artifact_uri)
            if out_p:
                atomic_write_json(out_p, sarif_obj)
            else:
                print(json.dumps(sarif_obj, indent=2))
        elif fmt == "md":
            md_txt = report_to_markdown(obj)
            if out_p:
                p_md = pathlib.Path(out_p)
                p_md.parent.mkdir(parents=True, exist_ok=True)
                p_md.write_text(md_txt, encoding="utf-8")
            else:
                print(md_txt, end="")
        else:
            if out_p:
                atomic_write_json(out_p, obj)
            else:
                print(json.dumps(obj, indent=2))

    if args.mode == "mcp":
        return int(run_mcp_stdio_server())

    if args.mode == "atlas":
        src_p = args.layer_json or args.out_json
        if not src_p or not args.out_html:
            raise SystemExit("--layer-json (or --out) and --out-html are required for --mode atlas")
        rep = json.loads(pathlib.Path(src_p).read_text(encoding="utf-8"))
        render_html_atlas(rep, out_html_path=args.out_html)
        return 0

    if args.mode == "atlas-multi":
        paths = [p.strip() for p in str(args.reports or "").split(",") if p.strip()]
        if not paths:
            raise SystemExit("--reports path1.json,path2.json is required for --mode atlas-multi")
        reps = [json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in paths]
        atlas_obj = build_omri_model_atlas(reps)
        _emit_formatted(atlas_obj, args.out_json, args.format)
        if args.out_html:
            p_h = pathlib.Path(args.out_html)
            p_h.parent.mkdir(parents=True, exist_ok=True)
            p_h.write_text(render_atlas_interactive_html(atlas_obj), encoding="utf-8")
        return 0

    if args.mode == "forensics":
        src_p = args.after_json or args.layer_json
        u_rep = json.loads(pathlib.Path(src_p).read_text(encoding="utf-8")) if src_p else None
        if args.model:
            cfg_f = ScanConfig(
                model_id=args.model,
                revision=args.revision,
                dtype_str=args.dtype,
                strict_dtype=args.strict_dtype,
                trust_remote_code=args.trust_remote_code,
                seed=args.seed,
            )
            with ModelSession(cfg_f) as sess_f:
                f_rep = run_live_forensics_scan(sess_f.model, model_id=args.model, unified_rep=u_rep, seed=args.seed)
        elif u_rep is not None:
            f_rep = evaluate_forensic_customs_dossier(
                model_id=str(u_rep.get("model_id") or "unknown"),
                unified_rep=u_rep,
                claimed_max_context=args.claimed_max_context,
            )
        else:
            raise SystemExit("--model and/or --layer-json/--after-json is required for --mode forensics")
        _emit_formatted(f_rep, args.out_json, args.format, artifact_uri=src_p or args.model or "model")
        return int(f_rep["exit_code"])

    if args.mode == "slim":
        src_p = args.after_json or args.layer_json
        if not src_p:
            raise SystemExit("--layer-json (or --after-json) is required for --mode slim")
        u_rep = json.loads(pathlib.Path(src_p).read_text(encoding="utf-8"))
        s_rep = compile_omri_slim_plan(
            u_rep,
            tier=args.tier,
            target_context_len=args.target_context_len,
            target_batch_size=args.target_batch_size,
            max_class_ratio=args.max_class_ratio,
        )
        _emit_formatted(s_rep, args.out_json, args.format, artifact_uri=src_p)
        return 0

    if args.mode == "transplant":
        src_p = args.after_json or args.layer_json
        if not src_p:
            raise SystemExit("--layer-json (or --after-json) is required for --mode transplant")
        u_rep = json.loads(pathlib.Path(src_p).read_text(encoding="utf-8"))
        t_rep = compile_omri_transplant_blueprint(u_rep, target_mode=args.target_mode)
        _emit_formatted(t_rep, args.out_json, args.format, artifact_uri=src_p)
        return 0

    if args.mode == "check":
        target_p = args.after_json or args.layer_json
        if not target_p:
            raise SystemExit("--after-json (or --layer-json) is required for --mode check")
        target_rep = json.loads(pathlib.Path(target_p).read_text(encoding="utf-8"))
        diff_rep = None
        if args.before_json:
            b_rep = json.loads(pathlib.Path(args.before_json).read_text(encoding="utf-8"))
            diff_rep = compare_unified_omri_reports(b_rep, target_rep, allow_layer_mismatch=args.allow_mismatch)
        pol = load_ci_policy_json(args.policy)
        ci_rep = evaluate_omri_ci_policy_gate(target_rep, policy=pol, diff_report=diff_rep)
        _emit_formatted(ci_rep, args.out_json, args.format, artifact_uri=target_p)
        return int(ci_rep["exit_code"])

    if args.mode == "diff":
        if not args.before_json or not args.after_json:
            raise SystemExit("--before-json and --after-json are required for --mode diff")
        b_rep = json.loads(pathlib.Path(args.before_json).read_text(encoding="utf-8"))
        a_rep = json.loads(pathlib.Path(args.after_json).read_text(encoding="utf-8"))
        out_obj = compare_unified_omri_reports(b_rep, a_rep, allow_layer_mismatch=args.allow_mismatch)
        _emit_formatted(out_obj, args.out_json, args.format, artifact_uri=args.after_json)
        return 0

    if not args.out_json:
        raise SystemExit("--out (or --out-json) is required")

    if args.mode == "merge":
        if not args.layer_json:
            raise SystemExit("--layer-json is required for --mode merge")
        l_rep = json.loads(pathlib.Path(args.layer_json).read_text(encoding="utf-8"))
        k_rep = json.loads(pathlib.Path(args.kv_json).read_text(encoding="utf-8")) if args.kv_json else None
        src_l = l_rep.get("standalone_omri_layer_report") if "standalone_omri_layer_report" in l_rep else l_rep
        src_k = (k_rep.get("standalone_omri_kv_cache_report") if (isinstance(k_rep, dict) and "standalone_omri_kv_cache_report" in k_rep) else k_rep)
        def _pick_sub(key_s: str) -> Any:
            if isinstance(l_rep, dict) and l_rep.get(key_s) is not None:
                return l_rep.get(key_s)
            if isinstance(k_rep, dict) and k_rep.get(key_s) is not None:
                return k_rep.get(key_s)
            return None
        out_obj = synthesize_unified_omri_report(
            src_l,
            src_k,
            task_kernel_report=_pick_sub("task_conditioned_memory_kernel"),
            mla_moe_report=_pick_sub("mla_and_moe_mri"),
            rag_kag_mri_report=_pick_sub("rag_and_kag_mri"),
            cot_mri_report=_pick_sub("cot_faithfulness_mri"),
            agent_mri_report=_pick_sub("agent_tool_and_ipi_mri"),
            quant_mri_report=_pick_sub("quant_fracture_mri"),
            quant_v2_report=_pick_sub("quant_v2_mri"),
            multiturn_mri_report=_pick_sub("multiturn_mri"),
            abstention_mri_report=_pick_sub("abstention_mri"),
            kv_fracture_mri_report=_pick_sub("kv_fracture_mri"),
            kv_competent_mri_report=_pick_sub("kv_competent_mri"),
            kv_confirm_mri_report=_pick_sub("kv_confirm_7b_mri"),
            evict_retention_mri_report=_pick_sub("evict_retention_mri"),
            isolated_recent_mri_report=_pick_sub("isolated_recent_mri"),
            multilingual_mri_report=_pick_sub("multilingual_mri"),
            script_salient_mri_report=_pick_sub("script_salient_mri"),
            evict_policy_x_script_mri_report=_pick_sub("evict_policy_x_script_mri"),
            perhead_span_kv_mri_report=_pick_sub("perhead_span_kv_mri"),
            head_sync_adakv_mri_report=_pick_sub("head_sync_adakv_mri"),
            consensus_pyramid_mri_report=_pick_sub("consensus_pyramid_mri"),
            packed_ragged_pyrrev_mri_report=_pick_sub("packed_ragged_pyrrev_mri"),
            splitk_rollout_ragged_mri_report=_pick_sub("splitk_rollout_ragged_mri"),
            longctx_splitk_mri_report=_pick_sub("longctx_splitk_mri"),
            ragged_int4_splitk_mri_report=_pick_sub("ragged_int4_splitk_mri"),
            int4_gqa_fused_mri_report=_pick_sub("int4_gqa_fused_decode_mri"),
            int4_gqa_warpsweep_mri_report=_pick_sub("int4_gqa_warpsweep_orderctrl_mri"),
            int4_tilen_splitk_mri_report=_pick_sub("int4_tilen_splitk_g2rev_mri"),
            int4_lgc_clocklock_mri_report=_pick_sub("int4_lgc_clocklock_causal_mri"),
            allow_mismatch=args.allow_mismatch,
        )
    else:
        if not args.model:
            raise SystemExit("--model is required for --mode full")
        out_obj = run_unified_omri_scan(
            model_id=args.model,
            arch=args.arch,
            vocab_path=args.vocab,
            label=args.label,
            revision=args.revision,
            dtype_str=args.dtype,
            strict_dtype=args.strict_dtype,
            trust_remote_code=args.trust_remote_code,
            n_layer_probes=args.n_layer_probes,
            max_kernel_tokens=args.max_kernel_tokens,
            n_kv_surgery_probes=args.n_kv_surgery_probes,
            kv_surgery_seq_len=args.kv_surgery_seq_len,
            passkey_lag=args.passkey_lag,
            passkey_trials=args.passkey_trials,
            eval_multikey_curve=args.eval_multikey_curve,
            emit_kivi_config=args.emit_kivi_config,
            run_rate_distortion=args.rate_distortion,
            verify_slim_recipe=args.verify_slim_recipe,
            run_task_kernel=args.task_kernel,
            task_kernel_num_keys=args.task_kernel_keys,
            run_mla_moe=args.mla_moe,
            run_state_certificate=args.state_certificate,
            run_rag_kag_mri=args.rag_kag_mri,
            rag_kag_jsonl=args.rag_jsonl,
            run_cot_mri=args.cot_mri,
            cot_jsonl=args.cot_jsonl,
            run_agent_mri=args.agent_mri,
            agent_jsonl=args.agent_jsonl,
            run_quant_mri=args.quant_mri,
            quant_lowbit_scheme=args.quant_scheme,
            run_quant_v2=args.quant_v2,
            run_multiturn_mri=args.multiturn_mri,
            multiturn_jsonl=args.multiturn_jsonl,
            run_abstention_mri=args.abstention_mri,
            abstention_jsonl=args.abstention_jsonl,
            run_kv_fracture_mri=args.kv_fracture_mri,
            kv_fracture_jsonl=args.kv_fracture_jsonl,
            run_kv_competent_mri=args.kv_competent_mri,
            kv_competent_jsonl=args.kv_competent_jsonl,
            run_kv_confirm_mri=args.kv_confirm_mri,
            kv_confirm_jsonl=args.kv_confirm_jsonl,
            run_evict_retention_mri=args.evict_retention_mri,
            evict_retention_jsonl=args.evict_retention_jsonl,
            run_isolated_recent_mri=args.isolated_recent_mri,
            isolated_recent_jsonl=args.isolated_recent_jsonl,
            run_multilingual_mri=args.multilingual_mri,
            multilingual_jsonl=args.multilingual_jsonl,
            run_script_salient_mri=args.script_salient_mri,
            script_salient_jsonl=args.script_salient_jsonl,
            run_evict_policy_x_script_mri=args.evict_policy_x_script_mri,
            evict_policy_x_script_jsonl=args.evict_policy_x_script_jsonl,
            run_perhead_span_kv_mri=args.perhead_span_kv_mri,
            perhead_span_kv_jsonl=args.perhead_span_kv_jsonl,
            run_head_sync_adakv_mri=args.head_sync_adakv_mri,
            head_sync_adakv_jsonl=args.head_sync_adakv_jsonl,
            run_consensus_pyramid_mri=args.consensus_pyramid_mri,
            consensus_pyramid_jsonl=args.consensus_pyramid_jsonl,
            run_packed_ragged_pyrrev_mri=args.packed_ragged_pyrrev_mri,
            packed_ragged_pyrrev_jsonl=args.packed_ragged_pyrrev_jsonl,
            run_splitk_rollout_ragged_mri=args.splitk_rollout_ragged_mri,
            splitk_rollout_ragged_jsonl=args.splitk_rollout_ragged_jsonl,
            run_longctx_splitk_mri=args.longctx_splitk_mri,
            longctx_splitk_jsonl=args.longctx_splitk_jsonl,
            run_ragged_int4_splitk_mri=args.ragged_int4_splitk_mri,
            ragged_int4_splitk_jsonl=args.ragged_int4_splitk_jsonl,
            run_int4_gqa_fused_mri=args.int4_gqa_fused_mri,
            int4_gqa_fused_jsonl=args.int4_gqa_fused_jsonl,
            run_int4_gqa_warpsweep_mri=args.int4_gqa_warpsweep_mri,
            int4_gqa_warpsweep_jsonl=args.int4_gqa_warpsweep_jsonl,
            run_int4_tilen_splitk_mri=args.int4_tilen_splitk_mri,
            int4_tilen_splitk_jsonl=args.int4_tilen_splitk_jsonl,
            run_int4_lgc_clocklock_mri=args.int4_lgc_clocklock_mri,
            int4_lgc_clocklock_jsonl=args.int4_lgc_clocklock_jsonl,
            batch_size_lmin=args.batch_size_lmin,
            seed=args.seed,
            out_npz=args.out_npz,
        )

    atomic_write_json(args.out_json, out_obj)
    if args.out_html and args.mode in ("full", "merge"):
        render_html_atlas(out_obj, out_html_path=args.out_html)
    return 0


def main_layer(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="omri-layer",
        description=f"OMRI v{__version__} — Levels 1-5 Layer & Recurrent State MRI Scanner",
    )
    _add_common_output_args(ap)
    ap.add_argument("--arch", default="hf", choices=["hf", "rwkv7_pth"])
    ap.add_argument("--model", required=True, help="HuggingFace model ID or `.pth` file path")
    ap.add_argument("--vocab", default=None, help="RWKV World vocab file (required for `--arch rwkv7_pth`)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dtype", default="float16", choices=["bfloat16", "float16", "float32", "nf4_fp16"])
    ap.add_argument("--n-probes", type=int, default=128)
    ap.add_argument("--max-kernel-tokens", type=int, default=2048)
    ap.add_argument("--eval-multikey", "--eval-multikey-curve", dest="eval_multikey", action="store_true")
    ap.add_argument("--state-certificate", action="store_true")
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not args.out_json:
        raise SystemExit("--out (or --out-json) is required")

    raw_arrays: Dict[str, np.ndarray] = {}
    if args.arch == "rwkv7_pth":
        if not args.vocab:
            raise SystemExit("--vocab is required for --arch rwkv7_pth")
        rep = scan_rwkv7_pth_model(
            pth_path=args.model,
            vocab_path=args.vocab,
            model_label=args.label or pathlib.Path(args.model).name,
            revision=args.revision or "main",
            n_probes=args.n_probes,
            max_kernel_tokens=args.max_kernel_tokens,
            eval_multikey_retrieval=args.eval_multikey,
            seed=args.seed,
            raw_arrays_out=raw_arrays if args.out_npz else None,
        )
    else:
        cfg = ScanConfig(
            model_id=args.model,
            revision=args.revision,
            dtype_str=args.dtype,
            strict_dtype=args.strict_dtype,
            trust_remote_code=args.trust_remote_code,
            n_layer_probes=args.n_probes,
            max_kernel_tokens=args.max_kernel_tokens,
            eval_multikey_curve=args.eval_multikey,
            run_state_certificate=args.state_certificate,
            seed=args.seed,
        )
        with ModelSession(cfg) as session:
            rep = scan_huggingface_model(
                model_id=args.model,
                revision=args.revision,
                dtype_str=args.dtype,
                n_probes=args.n_probes,
                max_kernel_tokens=args.max_kernel_tokens,
                eval_multikey_retrieval=args.eval_multikey,
                seed=args.seed,
                trust_remote_code=args.trust_remote_code,
                run_state_certificate=args.state_certificate,
                session=session,
                raw_arrays_out=raw_arrays if args.out_npz else None,
            )

    if args.out_npz and raw_arrays:
        rep["npz_raw_probes_sidecar"] = write_npz_sidecar(args.out_npz, raw_arrays)
    atomic_write_json(args.out_json, rep)
    if args.out_html:
        render_html_atlas(rep, out_html_path=args.out_html)
    return 0


def main_kv(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="omri-kv",
        description=f"OMRI-KV v{__version__} — Levels KV-0..KV-3 Live KV-Cache Tomography & Repair Scanner",
    )
    _add_common_output_args(ap)
    ap.add_argument("--model", required=True, help="HuggingFace model ID")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dtype", default="float16", choices=["bfloat16", "float16", "float32", "nf4_fp16"])
    ap.add_argument("--n-surgery-probes", type=int, default=24)
    ap.add_argument("--surgery-seq-len", type=int, default=768)
    ap.add_argument("--max-scale-tokens", type=int, default=2048)
    ap.add_argument("--passkey-lag", type=int, default=640)
    ap.add_argument("--passkey-trials", type=int, default=48)
    ap.add_argument("--emit-kivi-config", default=None)
    ap.add_argument("--rate-distortion", action="store_true")
    ap.add_argument("--verify-slim-recipe", action="store_true")
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not args.out_json:
        raise SystemExit("--out (or --out-json) is required")

    raw_arrays: Dict[str, np.ndarray] = {}
    cfg = ScanConfig(
        model_id=args.model,
        revision=args.revision,
        dtype_str=args.dtype,
        strict_dtype=args.strict_dtype,
        trust_remote_code=args.trust_remote_code,
        n_kv_surgery_probes=args.n_surgery_probes,
        kv_surgery_seq_len=args.surgery_seq_len,
        max_scale_tokens=args.max_scale_tokens,
        passkey_lag=args.passkey_lag,
        passkey_trials=args.passkey_trials,
        emit_kivi_config=args.emit_kivi_config,
        run_rate_distortion=args.rate_distortion,
        verify_slim_recipe=args.verify_slim_recipe,
        seed=args.seed,
    )
    with ModelSession(cfg) as session:
        rep = scan_hf_kv_cache_mri(
            model_id=args.model,
            revision=args.revision,
            dtype_str=args.dtype,
            n_surgery_probes=args.n_surgery_probes,
            surgery_seq_len=args.surgery_seq_len,
            max_scale_tokens=args.max_scale_tokens,
            passkey_lag=args.passkey_lag,
            passkey_trials=args.passkey_trials,
            seed=args.seed,
            trust_remote_code=args.trust_remote_code,
            emit_kivi_config=args.emit_kivi_config,
            run_rate_distortion=args.rate_distortion,
            verify_slim_recipe=args.verify_slim_recipe,
            session=session,
            raw_arrays_out=raw_arrays if args.out_npz else None,
        )

    if args.out_npz and raw_arrays:
        rep["npz_raw_probes_sidecar"] = write_npz_sidecar(args.out_npz, raw_arrays)
    atomic_write_json(args.out_json, rep)
    if args.out_html:
        render_html_atlas(rep, out_html_path=args.out_html)
    return 0

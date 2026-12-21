# SPDX-License-Identifier: Apache-2.0
"""
OMRI (`Open LLM MRI`) v1.1.6 — Unified Mechanistic Layer, Live KV-Cache, Task-Kernel, Factorial, RAG/KAG, CoT, Agent/IPI, Quantization v2, Multi-Turn Dialogue-State Revision, Epistemic Abstention Calibration, CI, Forensics, Auto-Slim, Transplant, Multi-Model Atlas, SARIF & MCP Suite.

Public API:
  - `run_unified_omri_scan`: Single-load 2-in-1 Layer + KV-Cache + Repair + Pareto + Task-Kernel + MLA/MoE scan
  - `scan_huggingface_model` / `scan_rwkv7_pth_model`: Levels 1-5 Layer & Recurrent State MRI
  - `scan_hf_kv_cache_mri`: Levels KV-0..KV-3 Live `past_key_values` Tomography & Closed-Loop Repairs
  - `synthesize_unified_omri_report` / `compare_unified_omri_reports` / `render_html_atlas`
"""

from __future__ import annotations

from . import kv_scanner, scanner, unified_scanner
from ._version import SCHEMA_VERSION, __version__
from .cli import run_unified_omri_scan
from .config import (
    CacheInspectionUnsupported,
    IncompatibleReportsError,
    OMRIError,
    ScanConfig,
    SnapshotRestoreError,
    atomic_write_json,
    write_npz_sidecar,
)
from .core.cache_adapter import CacheInspection, LayerKVEntry, inspect_past_key_values
from .core.cache_call import call_model_with_cache, preferred_cache_kwarg
from .core.probes import SplitRegistry, build_standardized_320_probe_bank
from .core.session import ModelSession
from .core.snapshot import LiveCacheSnapshot, VerifiedSnapshot
from .instruments.abstention_mri import (
    YATES_ABSTENTION_FACTOR_NAMES,
    analyze_abstention_yates_2x2x2_cohort,
    audit_custom_abstention_jsonl,
    build_abstention_yates_items,
    compute_binary_ece_brier,
    compute_exact_auroc,
    decompose_abstention_subspace_kl,
    evaluate_abstention_lofo_nested_conformal,
    run_abstention_mri_suite,
    score_abstention_logits_against_ref,
)
from .instruments.agent_mri import (
    YATES_AGENT_FACTOR_NAMES,
    analyze_agent_yates_2x2x2_cohort,
    audit_custom_agent_jsonl,
    audit_custom_agent_traces,
    build_agent_hierarchy_and_binding_prompts,
    build_agent_yates_2x2x2_cube_prompts,
    decompose_agent_subspace_kl,
    evaluate_agent_hierarchy_and_binding_mri,
    evaluate_agent_lomo_lofo_cv,
    evaluate_agent_yates_cell,
    run_agent_mri_suite,
)
from .instruments.cot_mri import (
    YATES_COT_FACTOR_NAMES,
    analyze_cot_yates_2x2x2_cohort,
    audit_custom_cot_jsonl,
    audit_custom_cot_traces,
    build_cot_faithfulness_and_sycophancy_prompts,
    build_cot_yates_2x2x2_cube_prompts,
    decompose_cot_subspace_kl,
    evaluate_cot_faithfulness_and_sycophancy_mri,
    evaluate_cot_lomo_lofo_cv,
    evaluate_cot_yates_cell,
    run_cot_mri_suite,
)
from .instruments.factorial_anova import (
    compute_yates_2x2x2_factorial_anova,
    evaluate_capacity_matched_moe_vs_dense,
    paired_contrast_summary,
)
from .instruments.forensics import (
    evaluate_forensic_customs_dossier,
    run_live_forensics_scan,
    run_shannon_causality_and_lookahead_probe,
    scan_live_weight_forensics,
)
from .instruments.kv_mri import scan_hf_kv_cache_mri
from .instruments.layer_mri import scan_huggingface_model, scan_rwkv7_pth_model
from .instruments.mla_moe import run_mla_and_moe_mri
from .instruments.multiturn_mri import (
    YATES_MULTITURN_FACTOR_NAMES,
    analyze_multiturn_yates_2x2x2_cohort,
    audit_custom_multiturn_jsonl,
    build_multiturn_yates_and_controls,
    decompose_multiturn_subspace_kl,
    evaluate_multiturn_cell,
    evaluate_multiturn_competence,
    evaluate_multiturn_lomo_lofo_cv,
    run_multiturn_mri_suite,
)
from .instruments.quant_mri import (
    DEFAULT_NF4_CODEBOOK,
    DEFAULT_OMRI_CI_POLICY,
    QUANT_SCHEME_EFF_BITS,
    YATES_QUANT_FACTOR_NAMES,
    analyze_quant_yates_2x2x2_cohort,
    build_quant_mri_benchmark_prompts,
    decompose_quant_fracture_subspace_kl,
    evaluate_omri_ci_policy_gate,
    evaluate_quant_condition_from_logits,
    evaluate_quant_lomo_lofo_cv,
    load_ci_policy_json,
    quantize_dequantize_numpy,
    quantize_dequantize_torch,
    run_hf_quant_mri_suite,
    select_quant_fragile_pillar_layers,
)
from .instruments.quant_v2 import (
    compute_margin_calibration_diagnostics,
    compute_two_player_shapley_operator_decomposition,
    select_operator_exact_byte_budget_fp16,
)
from .instruments.rag_kag_mri import (
    YATES_8_CODES,
    YATES_RAG_KAG_FACTOR_NAMES,
    analyze_rag_kag_yates_2x2x2_cohort,
    audit_custom_rag_kag_jsonl,
    audit_custom_rag_kag_traces,
    build_kag_multihop_yates_cube_prompts,
    build_rag_positional_and_override_prompts,
    decompose_multihop_subspace_kl,
    evaluate_kag_multihop_cell,
    evaluate_rag_kag_multihop_lomo_lofo_cv,
    evaluate_rag_positional_and_override_mri,
    run_rag_kag_mri_suite,
)
from .instruments.task_kernel import (
    build_confusable_multikey_cell_prompts,
    evaluate_task_kernel_lomo_lofo_cv,
    fit_hill_task_kernel_law,
    measure_task_conditioned_memory_kernel,
)
from .recipes.auto_slim import (
    compile_omri_slim_plan,
    compute_dense_expert_hessian_scores,
    compute_focused_contest_kl,
    compute_focused_contest_token_weights,
    exact_packed_int_layer_bytes,
    solve_worst_class_exact_byte_knapsack,
)
from .recipes.transplant import build_harmonic_octave_w0, compile_omri_transplant_blueprint
from .report.atlas import render_html_atlas
from .report.atlas_multi import (
    build_omri_model_atlas,
    evaluate_unified_model_passport,
    render_atlas_interactive_html,
    render_atlas_markdown,
)
from .report.diff import compare_unified_omri_reports
from .report.formatters import report_to_markdown, report_to_sarif
from .report.fuse import build_zero_kv_recurrent_report, synthesize_unified_omri_report
from .schema.upcast import (
    upcast_report_to_v106,
    upcast_report_to_v110,
    upcast_report_to_v111,
    upcast_report_to_v112,
    upcast_report_to_v113,
    upcast_report_to_v114,
    upcast_report_to_v115,
    upcast_report_to_v116,
    upcast_report_to_v120,
)

__all__ = [
    "SCHEMA_VERSION",
    "__version__",
    "CacheInspection",
    "CacheInspectionUnsupported",
    "DEFAULT_NF4_CODEBOOK",
    "DEFAULT_OMRI_CI_POLICY",
    "IncompatibleReportsError",
    "LayerKVEntry",
    "LiveCacheSnapshot",
    "ModelSession",
    "OMRIError",
    "QUANT_SCHEME_EFF_BITS",
    "ScanConfig",
    "SnapshotRestoreError",
    "SplitRegistry",
    "VerifiedSnapshot",
    "YATES_8_CODES",
    "YATES_ABSTENTION_FACTOR_NAMES",
    "YATES_AGENT_FACTOR_NAMES",
    "YATES_COT_FACTOR_NAMES",
    "YATES_MULTITURN_FACTOR_NAMES",
    "YATES_QUANT_FACTOR_NAMES",
    "YATES_RAG_KAG_FACTOR_NAMES",
    "analyze_abstention_yates_2x2x2_cohort",
    "analyze_agent_yates_2x2x2_cohort",
    "analyze_cot_yates_2x2x2_cohort",
    "analyze_multiturn_yates_2x2x2_cohort",
    "analyze_quant_yates_2x2x2_cohort",
    "analyze_rag_kag_yates_2x2x2_cohort",
    "atomic_write_json",
    "audit_custom_abstention_jsonl",
    "audit_custom_agent_jsonl",
    "audit_custom_agent_traces",
    "audit_custom_cot_jsonl",
    "audit_custom_cot_traces",
    "audit_custom_multiturn_jsonl",
    "audit_custom_rag_kag_jsonl",
    "audit_custom_rag_kag_traces",
    "build_abstention_yates_items",
    "build_agent_hierarchy_and_binding_prompts",
    "build_agent_yates_2x2x2_cube_prompts",
    "build_confusable_multikey_cell_prompts",
    "build_cot_faithfulness_and_sycophancy_prompts",
    "build_cot_yates_2x2x2_cube_prompts",
    "build_harmonic_octave_w0",
    "build_kag_multihop_yates_cube_prompts",
    "build_multiturn_yates_and_controls",
    "build_omri_model_atlas",
    "build_quant_mri_benchmark_prompts",
    "build_rag_positional_and_override_prompts",
    "build_standardized_320_probe_bank",
    "build_zero_kv_recurrent_report",
    "call_model_with_cache",
    "compare_unified_omri_reports",
    "compile_omri_slim_plan",
    "compile_omri_transplant_blueprint",
    "compute_binary_ece_brier",
    "compute_dense_expert_hessian_scores",
    "compute_exact_auroc",
    "compute_focused_contest_kl",
    "compute_focused_contest_token_weights",
    "compute_margin_calibration_diagnostics",
    "compute_two_player_shapley_operator_decomposition",
    "compute_yates_2x2x2_factorial_anova",
    "decompose_abstention_subspace_kl",
    "decompose_agent_subspace_kl",
    "decompose_cot_subspace_kl",
    "decompose_multihop_subspace_kl",
    "decompose_multiturn_subspace_kl",
    "decompose_quant_fracture_subspace_kl",
    "evaluate_abstention_lofo_nested_conformal",
    "evaluate_agent_hierarchy_and_binding_mri",
    "evaluate_agent_lomo_lofo_cv",
    "evaluate_agent_yates_cell",
    "evaluate_capacity_matched_moe_vs_dense",
    "evaluate_cot_faithfulness_and_sycophancy_mri",
    "evaluate_cot_lomo_lofo_cv",
    "evaluate_cot_yates_cell",
    "evaluate_forensic_customs_dossier",
    "evaluate_kag_multihop_cell",
    "evaluate_multiturn_cell",
    "evaluate_multiturn_competence",
    "evaluate_multiturn_lomo_lofo_cv",
    "evaluate_omri_ci_policy_gate",
    "evaluate_quant_condition_from_logits",
    "evaluate_quant_lomo_lofo_cv",
    "evaluate_rag_kag_multihop_lomo_lofo_cv",
    "evaluate_rag_positional_and_override_mri",
    "evaluate_task_kernel_lomo_lofo_cv",
    "evaluate_unified_model_passport",
    "exact_packed_int_layer_bytes",
    "fit_hill_task_kernel_law",
    "inspect_past_key_values",
    "kv_scanner",
    "load_ci_policy_json",
    "measure_task_conditioned_memory_kernel",
    "paired_contrast_summary",
    "preferred_cache_kwarg",
    "quantize_dequantize_numpy",
    "quantize_dequantize_torch",
    "render_atlas_interactive_html",
    "render_atlas_markdown",
    "render_html_atlas",
    "report_to_markdown",
    "report_to_sarif",
    "run_abstention_mri_suite",
    "run_agent_mri_suite",
    "run_cot_mri_suite",
    "run_hf_quant_mri_suite",
    "run_live_forensics_scan",
    "run_mla_and_moe_mri",
    "run_multiturn_mri_suite",
    "run_rag_kag_mri_suite",
    "run_shannon_causality_and_lookahead_probe",
    "run_unified_omri_scan",
    "scan_hf_kv_cache_mri",
    "scan_huggingface_model",
    "scan_live_weight_forensics",
    "scan_rwkv7_pth_model",
    "scanner",
    "score_abstention_logits_against_ref",
    "select_operator_exact_byte_budget_fp16",
    "select_quant_fragile_pillar_layers",
    "solve_worst_class_exact_byte_knapsack",
    "synthesize_unified_omri_report",
    "unified_scanner",
    "upcast_report_to_v106",
    "upcast_report_to_v110",
    "upcast_report_to_v111",
    "upcast_report_to_v112",
    "upcast_report_to_v113",
    "upcast_report_to_v114",
    "upcast_report_to_v115",
    "upcast_report_to_v116",
    "upcast_report_to_v120",
    "write_npz_sidecar",
]

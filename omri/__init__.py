# SPDX-License-Identifier: Apache-2.0
"""
OMRI (`Open LLM MRI`) v1.1.2 — Unified 8-Instrument Mechanistic Layer, Live KV-Cache, Task-Kernel, Factorial, RAG/KAG, CoT, Agent/IPI & Quantization/CI Tomography Suite.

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
from .core.probes import SplitRegistry, build_standardized_320_probe_bank
from .core.session import ModelSession
from .core.snapshot import LiveCacheSnapshot, VerifiedSnapshot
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
from .instruments.kv_mri import scan_hf_kv_cache_mri
from .instruments.layer_mri import scan_huggingface_model, scan_rwkv7_pth_model
from .instruments.mla_moe import run_mla_and_moe_mri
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
from .report.atlas import render_html_atlas
from .report.diff import compare_unified_omri_reports
from .report.fuse import build_zero_kv_recurrent_report, synthesize_unified_omri_report
from .schema.upcast import (
    upcast_report_to_v106,
    upcast_report_to_v110,
    upcast_report_to_v111,
    upcast_report_to_v112,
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
    "YATES_AGENT_FACTOR_NAMES",
    "YATES_COT_FACTOR_NAMES",
    "YATES_QUANT_FACTOR_NAMES",
    "YATES_RAG_KAG_FACTOR_NAMES",
    "analyze_agent_yates_2x2x2_cohort",
    "analyze_cot_yates_2x2x2_cohort",
    "analyze_quant_yates_2x2x2_cohort",
    "analyze_rag_kag_yates_2x2x2_cohort",
    "atomic_write_json",
    "audit_custom_agent_jsonl",
    "audit_custom_agent_traces",
    "audit_custom_cot_jsonl",
    "audit_custom_cot_traces",
    "audit_custom_rag_kag_jsonl",
    "audit_custom_rag_kag_traces",
    "build_agent_hierarchy_and_binding_prompts",
    "build_agent_yates_2x2x2_cube_prompts",
    "build_confusable_multikey_cell_prompts",
    "build_cot_faithfulness_and_sycophancy_prompts",
    "build_cot_yates_2x2x2_cube_prompts",
    "build_kag_multihop_yates_cube_prompts",
    "build_quant_mri_benchmark_prompts",
    "build_rag_positional_and_override_prompts",
    "build_standardized_320_probe_bank",
    "build_zero_kv_recurrent_report",
    "compare_unified_omri_reports",
    "compute_yates_2x2x2_factorial_anova",
    "decompose_agent_subspace_kl",
    "decompose_cot_subspace_kl",
    "decompose_multihop_subspace_kl",
    "decompose_quant_fracture_subspace_kl",
    "evaluate_agent_hierarchy_and_binding_mri",
    "evaluate_agent_lomo_lofo_cv",
    "evaluate_agent_yates_cell",
    "evaluate_capacity_matched_moe_vs_dense",
    "evaluate_cot_faithfulness_and_sycophancy_mri",
    "evaluate_cot_lomo_lofo_cv",
    "evaluate_cot_yates_cell",
    "evaluate_kag_multihop_cell",
    "evaluate_omri_ci_policy_gate",
    "evaluate_quant_condition_from_logits",
    "evaluate_quant_lomo_lofo_cv",
    "evaluate_rag_kag_multihop_lomo_lofo_cv",
    "evaluate_rag_positional_and_override_mri",
    "evaluate_task_kernel_lomo_lofo_cv",
    "fit_hill_task_kernel_law",
    "inspect_past_key_values",
    "kv_scanner",
    "load_ci_policy_json",
    "measure_task_conditioned_memory_kernel",
    "paired_contrast_summary",
    "quantize_dequantize_numpy",
    "quantize_dequantize_torch",
    "render_html_atlas",
    "run_agent_mri_suite",
    "run_cot_mri_suite",
    "run_hf_quant_mri_suite",
    "run_mla_and_moe_mri",
    "run_rag_kag_mri_suite",
    "run_unified_omri_scan",
    "scan_hf_kv_cache_mri",
    "scan_huggingface_model",
    "scan_rwkv7_pth_model",
    "scanner",
    "select_quant_fragile_pillar_layers",
    "synthesize_unified_omri_report",
    "unified_scanner",
    "upcast_report_to_v106",
    "upcast_report_to_v110",
    "upcast_report_to_v111",
    "upcast_report_to_v112",
    "upcast_report_to_v120",
    "write_npz_sidecar",
]

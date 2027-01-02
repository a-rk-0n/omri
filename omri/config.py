# SPDX-License-Identifier: Apache-2.0
"""
Unified configuration, provenance metadata, atomic JSON serialization (`allow_nan=False`),
and raw per-probe `.npz` sidecar writer for OMRI v1.3.8.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import pathlib
import platform
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ._version import SCHEMA_VERSION, __version__


class OMRIError(RuntimeError):
    """Base exception for explicit, non-silent OMRI diagnostic failures."""


class CacheInspectionUnsupported(OMRIError):
    """Raised when an attention model produces an unrecognized cache container."""


class SnapshotRestoreError(OMRIError):
    """Raised when VerifiedSnapshot detects non-zero drift on restore."""


class IncompatibleReportsError(OMRIError):
    """Raised when merging or diffing reports from incompatible models/configs."""


@dataclass
class ScanConfig:
    """Unified execution configuration across Layer MRI, KV-Cache MRI, and Recipes."""

    model_id: str = ""
    arch: str = "hf"  # "hf" | "rwkv7_pth"
    vocab_path: Optional[str] = None
    label: Optional[str] = None
    revision: Optional[str] = None
    dtype_str: str = "float16"  # "float16" | "bfloat16" | "float32" | "nf4_fp16"
    strict_dtype: bool = False
    trust_remote_code: bool = False
    offload_dir: str = "/tmp/omri_offload"

    # Layer MRI (Levels 1-5)
    n_layer_probes: int = 128
    max_kernel_tokens: int = 2048
    eval_multikey_curve: bool = False

    # KV-Cache MRI (Levels KV-0..KV-3)
    n_kv_surgery_probes: int = 24
    kv_surgery_seq_len: int = 768
    max_scale_tokens: int = 2048
    passkey_lag: int = 640
    passkey_trials: int = 48

    # Optional v1.0.6 / v1.1.0 Breakthrough Modules
    run_rope_repairs: bool = True
    run_rate_distortion: bool = False
    verify_slim_recipe: bool = False
    run_task_kernel: bool = False
    task_kernel_num_keys: int = 32
    run_mla_moe: bool = False
    run_state_certificate: bool = False
    run_rag_kag_mri: bool = False
    rag_kag_jsonl: Optional[str] = None
    run_cot_mri: bool = False
    cot_jsonl: Optional[str] = None
    run_agent_mri: bool = False
    agent_jsonl: Optional[str] = None
    run_quant_mri: bool = False
    quant_lowbit_scheme: str = "w3_g64"
    run_quant_v2: bool = False
    run_multiturn_mri: bool = False
    multiturn_jsonl: Optional[str] = None
    run_abstention_mri: bool = False
    abstention_jsonl: Optional[str] = None
    run_kv_fracture_mri: bool = False
    kv_fracture_jsonl: Optional[str] = None
    run_kv_competent_mri: bool = False
    kv_competent_jsonl: Optional[str] = None
    run_kv_confirm_mri: bool = False
    kv_confirm_jsonl: Optional[str] = None
    run_evict_retention_mri: bool = False
    evict_retention_jsonl: Optional[str] = None
    run_isolated_recent_mri: bool = False
    isolated_recent_jsonl: Optional[str] = None
    run_multilingual_mri: bool = False
    multilingual_jsonl: Optional[str] = None
    run_script_salient_mri: bool = False
    script_salient_jsonl: Optional[str] = None
    run_evict_policy_x_script_mri: bool = False
    evict_policy_x_script_jsonl: Optional[str] = None
    run_perhead_span_kv_mri: bool = False
    perhead_span_kv_jsonl: Optional[str] = None
    run_head_sync_adakv_mri: bool = False
    head_sync_adakv_jsonl: Optional[str] = None
    run_consensus_pyramid_mri: bool = False
    consensus_pyramid_jsonl: Optional[str] = None
    run_packed_ragged_pyrrev_mri: bool = False
    packed_ragged_pyrrev_jsonl: Optional[str] = None
    run_splitk_rollout_ragged_mri: bool = False
    splitk_rollout_ragged_jsonl: Optional[str] = None
    run_longctx_splitk_mri: bool = False
    longctx_splitk_jsonl: Optional[str] = None
    run_ragged_int4_splitk_mri: bool = False
    ragged_int4_splitk_jsonl: Optional[str] = None
    run_int4_gqa_fused_mri: bool = False
    int4_gqa_fused_jsonl: Optional[str] = None
    run_int4_gqa_warpsweep_mri: bool = False
    int4_gqa_warpsweep_jsonl: Optional[str] = None
    run_int4_tilen_splitk_mri: bool = False
    int4_tilen_splitk_jsonl: Optional[str] = None
    run_int4_lgc_clocklock_mri: bool = False
    int4_lgc_clocklock_jsonl: Optional[str] = None
    ci_policy_json: Optional[str] = None
    batch_size_lmin: int = 8

    # Determinism & Outputs
    seed: int = 20261216
    out_json: Optional[str] = None
    out_npz: Optional[str] = None
    out_html: Optional[str] = None
    emit_kivi_config: Optional[str] = None
    overrides: List[Dict[str, Any]] = field(default_factory=list)

    def record_override(self, field_name: str, requested: Any, effective: Any, reason: str) -> None:
        self.overrides.append(
            {
                "parameter": str(field_name),
                "requested": requested,
                "effective": effective,
                "reason": str(reason),
            }
        )

    def to_public_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        # Strip host-specific local filesystem paths from public JSON provenance
        for path_key in (
            "out_json",
            "out_npz",
            "out_html",
            "emit_kivi_config",
            "offload_dir",
            "vocab_path",
            "rag_kag_jsonl",
            "cot_jsonl",
            "agent_jsonl",
            "multiturn_jsonl",
            "abstention_jsonl",
            "kv_fracture_jsonl",
            "kv_competent_jsonl",
            "kv_confirm_jsonl",
            "evict_retention_jsonl",
            "isolated_recent_jsonl",
            "multilingual_jsonl",
            "script_salient_jsonl",
            "evict_policy_x_script_jsonl",
            "perhead_span_kv_jsonl",
            "head_sync_adakv_jsonl",
            "consensus_pyramid_jsonl",
            "packed_ragged_pyrrev_jsonl",
            "splitk_rollout_ragged_jsonl",
            "longctx_splitk_jsonl",
            "ragged_int4_splitk_jsonl",
            "int4_gqa_fused_jsonl",
            "int4_gqa_warpsweep_jsonl",
            "int4_tilen_splitk_jsonl",
            "int4_lgc_clocklock_jsonl",
            "ci_policy_json",
        ):
            if d.get(path_key):
                d[path_key] = pathlib.Path(str(d[path_key])).name
        if self.arch == "rwkv7_pth" and d.get("model_id"):
            d["model_id"] = pathlib.Path(str(d["model_id"])).name
        return d


def collect_provenance(
    cfg: Optional[ScanConfig] = None,
    resolved_revision: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Captures exact software, hardware, and runtime override provenance."""
    prov: Dict[str, Any] = {
        "omri_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": platform.python_version(),
        "platform_machine": platform.machine(),
        "resolved_revision": resolved_revision or (cfg.revision if cfg and cfg.revision else "main"),
        "overrides": list(cfg.overrides) if cfg else [],
    }
    try:
        import torch

        prov["torch_version"] = str(torch.__version__)
        prov["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cc_maj, cc_min = torch.cuda.get_device_capability(0)
            prov["gpu_name"] = str(props.name)
            prov["gpu_sm_capability"] = f"sm_{cc_maj}{cc_min}"
            prov["gpu_total_vram_mib"] = int(round(props.total_memory / (1024.0 ** 2)))
        else:
            prov["gpu_name"] = None
            prov["gpu_sm_capability"] = None
            prov["gpu_total_vram_mib"] = None
    except Exception:
        prov["torch_version"] = None
        prov["cuda_available"] = False

    try:
        import transformers

        prov["transformers_version"] = str(transformers.__version__)
    except Exception:
        prov["transformers_version"] = None

    if cfg is not None:
        prov["scan_config"] = cfg.to_public_dict()
    if extra:
        prov.update(extra)
    return prov


def _sanitize_strict_json_numbers(obj: Any, path: str = "$") -> Any:
    """Validates and normalizes numbers so `json.dumps(..., allow_nan=False)` never emits NaN/Inf."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float ({fv!r}) encountered at JSON path {path}")
        return fv
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_strict_json_numbers(obj.tolist(), path=path)
    if isinstance(obj, dict):
        return {str(k): _sanitize_strict_json_numbers(v, path=f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_strict_json_numbers(v, path=f"{path}[{i}]") for i, v in enumerate(obj)]
    return str(obj)


def dumps_strict_json(obj: Any, indent: int = 2) -> str:
    """Serializes `obj` with `allow_nan=False` after recursive finiteness validation."""
    clean = _sanitize_strict_json_numbers(obj)
    return json.dumps(clean, ensure_ascii=False, indent=indent, allow_nan=False)


def atomic_write_json(path: str | pathlib.Path, obj: Any, indent: int = 2) -> str:
    """Atomically writes strict RFC-8259 JSON (`allow_nan=False`) via temp file + `os.replace`."""
    out_p = pathlib.Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = dumps_strict_json(obj, indent=indent) + "\n"
    tmp_p = out_p.with_suffix(out_p.suffix + f".tmp.{os.getpid()}")
    try:
        tmp_p.write_text(payload, encoding="utf-8")
        os.replace(str(tmp_p), str(out_p))
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return hashlib.sha256(out_p.read_bytes()).hexdigest()


def write_npz_sidecar(
    npz_path: str | pathlib.Path,
    arrays: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """
    Writes a compressed `.npz` sidecar of raw per-probe vectors/matrices so third-party
    auditors can recompute CIs, McNemar tests, Holm corrections, and Pareto curves offline
    without a GPU.
    """
    out_p = pathlib.Path(npz_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    clean_arrays: Dict[str, np.ndarray] = {}
    for k, arr in sorted(arrays.items()):
        nd = np.asarray(arr)
        if np.issubdtype(nd.dtype, np.floating) and not np.all(np.isfinite(nd)):
            raise ValueError(f"Non-finite values in NPZ sidecar array {k!r}")
        clean_arrays[k] = nd

    tmp_p = out_p.with_name(out_p.name + f".tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(str(tmp_p), **clean_arrays)
        os.replace(str(tmp_p), str(out_p))
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass

    sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
    return {
        "npz_filename": out_p.name,
        "sha256": sha,
        "n_arrays": len(clean_arrays),
        "array_shapes": {k: list(v.shape) for k, v in clean_arrays.items()},
    }

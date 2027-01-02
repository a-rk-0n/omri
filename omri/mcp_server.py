# SPDX-License-Identifier: Apache-2.0
"""
Zero-Dependency JSON-RPC 2.0 `stdio` MCP Server for OMRI (`omri --mode mcp`).

Exposes 7 deterministic offline OMRI tools directly to AI coding agents (`Claude Code`, `Cursor`,
`ZCode`, `Antigravity`): policy gating, Diff v2, Forensics F1–F6, Auto-Slim, Transplant planning,
multi-model Honest Atlas, and version/instrument metadata.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict, List, Mapping, Optional

from ._version import SCHEMA_VERSION, __version__
from .instruments.forensics import evaluate_forensic_customs_dossier
from .instruments.quant_mri import evaluate_omri_ci_policy_gate, load_ci_policy_json
from .recipes.auto_slim import compile_omri_slim_plan
from .recipes.transplant import compile_omri_transplant_blueprint
from .report.atlas_multi import build_omri_model_atlas
from .report.diff import compare_unified_omri_reports
from .report.formatters import report_to_markdown, report_to_sarif

MCP_PROTOCOL_VERSION = "2024-11-05"

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "omri_version_info",
        "description": "Return OMRI package version, schema version, and available offline/GPU diagnostic modes.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "omri_check_policy",
        "description": "Evaluate a Unified OMRI JSON report against a CI deployment policy (`PASS_DEPLOY` exit 0 / `BLOCK_POLICY_VIOLATION` exit 2).",
        "inputSchema": {
            "type": "object",
            "required": ["report_path"],
            "properties": {
                "report_path": {"type": "string"},
                "policy_path": {"type": "string"},
                "before_report_path": {"type": "string"},
                "output_format": {"type": "string", "enum": ["json", "sarif", "md"], "default": "json"},
            },
        },
    },
    {
        "name": "omri_diff_reports",
        "description": "Run Forensic Diff v2 comparing baseline and candidate Unified OMRI JSON reports.",
        "inputSchema": {
            "type": "object",
            "required": ["before_path", "after_path"],
            "properties": {
                "before_path": {"type": "string"},
                "after_path": {"type": "string"},
                "allow_layer_mismatch": {"type": "boolean", "default": False},
                "output_format": {"type": "string", "enum": ["json", "sarif", "md"], "default": "json"},
            },
        },
    },
    {
        "name": "omri_forensics_audit",
        "description": "Run offline OMRI Forensics F1–F6 customs dossier audit on a Unified OMRI JSON report.",
        "inputSchema": {
            "type": "object",
            "required": ["report_path"],
            "properties": {
                "report_path": {"type": "string"},
                "claimed_max_context": {"type": "integer"},
                "output_format": {"type": "string", "enum": ["json", "sarif", "md"], "default": "json"},
            },
        },
    },
    {
        "name": "omri_compile_slim_plan",
        "description": "Compile an OMRI Auto-Slim v1.1 KV & mixed-precision weight plan from a Unified OMRI JSON report.",
        "inputSchema": {
            "type": "object",
            "required": ["report_path"],
            "properties": {
                "report_path": {"type": "string"},
                "tier": {"type": "string", "enum": ["lossless_safe", "balanced_prod", "ultra_slim"], "default": "balanced_prod"},
                "target_context_len": {"type": "integer", "default": 131072},
                "target_batch_size": {"type": "integer", "default": 16},
            },
        },
    },
    {
        "name": "omri_compile_transplant_plan",
        "description": "Compile a 3-Wave Attention -> O(1) Matrix-Recurrent transplant blueprint from a Unified OMRI JSON report.",
        "inputSchema": {
            "type": "object",
            "required": ["report_path"],
            "properties": {
                "report_path": {"type": "string"},
                "target_mode": {"type": "string", "enum": ["pure_o1", "hybrid_9to1", "arkon_pure_o1"], "default": "pure_o1"},
            },
        },
    },
    {
        "name": "omri_build_multi_atlas",
        "description": "Rank multiple Unified OMRI JSON reports across 6 physical axes (Universal, Edge 8G, Server 80G).",
        "inputSchema": {
            "type": "object",
            "required": ["report_paths"],
            "properties": {
                "report_paths": {"type": "array", "items": {"type": "string"}},
                "output_format": {"type": "string", "enum": ["json", "md"], "default": "json"},
            },
        },
    },
]


def _load_json(path_str: str) -> Dict[str, Any]:
    return json.loads(pathlib.Path(path_str).read_text(encoding="utf-8"))


def _format_tool_output(obj: Dict[str, Any], fmt: str = "json") -> str:
    if fmt == "sarif":
        return json.dumps(report_to_sarif(obj), indent=2)
    if fmt == "md":
        return report_to_markdown(obj)
    return json.dumps(obj, indent=2)


def handle_mcp_tool_call(name: str, arguments: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Dispatches one MCP tool call and returns an MCP `CallToolResult` dict."""
    args = dict(arguments or {})
    if name == "omri_version_info":
        payload = {
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            "instruments": [
                "layer_mri",
                "kv_mri",
                "dplr",
                "mla_moe",
                "task_kernel",
                "factorial_anova",
                "rag_kag_mri",
                "cot_mri",
                "agent_mri",
                "quant_mri",
                "quant_v2",
                "forensics",
                "multiturn_mri",
                "abstention_mri",
                "kv_fracture_mri",
                "kv_competent_mri",
                "kv_confirm_7b_mri",
                "evict_retention_mri",
                "kv_packed_int4_mri",
                "isolated_recent_mri",
                "multilingual_mri",
                "script_salient_mri",
                "evict_policy_x_script_mri",
                "perhead_span_kv_mri",
                "head_sync_adakv_mri",
                "consensus_pyramid_mri",
                "packed_ragged_pyrrev_mri",
                "splitk_rollout_ragged_mri",
                "longctx_splitk_mri",
                "ragged_int4_splitk_mri",
                "int4_gqa_fused_decode_mri",
                "int4_gqa_warpsweep_orderctrl_mri",
                "int4_tilen_splitk_g2rev_mri",
                "int4_lgc_clocklock_causal_mri",
            ],
            "modes": ["full", "merge", "diff", "atlas", "atlas-multi", "check", "forensics", "slim", "transplant", "mcp"],
        }
        return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}], "isError": False}

    if name == "omri_check_policy":
        rep = _load_json(str(args["report_path"]))
        diff_rep = compare_unified_omri_reports(_load_json(str(args["before_report_path"])), rep) if args.get("before_report_path") else None
        pol = load_ci_policy_json(args.get("policy_path"))
        out = evaluate_omri_ci_policy_gate(rep, policy=pol, diff_report=diff_rep)
        return {"content": [{"type": "text", "text": _format_tool_output(out, str(args.get("output_format") or "json"))}], "isError": False}

    if name == "omri_diff_reports":
        bef = _load_json(str(args["before_path"]))
        aft = _load_json(str(args["after_path"]))
        out = compare_unified_omri_reports(bef, aft, allow_layer_mismatch=bool(args.get("allow_layer_mismatch", False)))
        return {"content": [{"type": "text", "text": _format_tool_output(out, str(args.get("output_format") or "json"))}], "isError": False}

    if name == "omri_forensics_audit":
        rep = _load_json(str(args["report_path"]))
        out = evaluate_forensic_customs_dossier(
            model_id=str(rep.get("model_id") or "unknown"),
            unified_rep=rep,
            claimed_max_context=int(args["claimed_max_context"]) if args.get("claimed_max_context") is not None else None,
        )
        return {"content": [{"type": "text", "text": _format_tool_output(out, str(args.get("output_format") or "json"))}], "isError": False}

    if name == "omri_compile_slim_plan":
        rep = _load_json(str(args["report_path"]))
        out = compile_omri_slim_plan(
            rep,
            tier=str(args.get("tier") or "balanced_prod"),
            target_context_len=int(args.get("target_context_len") or 131072),
            target_batch_size=int(args.get("target_batch_size") or 16),
        )
        return {"content": [{"type": "text", "text": json.dumps(out, indent=2)}], "isError": False}

    if name == "omri_compile_transplant_plan":
        rep = _load_json(str(args["report_path"]))
        out = compile_omri_transplant_blueprint(rep, target_mode=str(args.get("target_mode") or "pure_o1"))
        return {"content": [{"type": "text", "text": json.dumps(out, indent=2)}], "isError": False}

    if name == "omri_build_multi_atlas":
        reps = [_load_json(str(p)) for p in (args.get("report_paths") or [])]
        out = build_omri_model_atlas(reps)
        return {"content": [{"type": "text", "text": _format_tool_output(out, str(args.get("output_format") or "json"))}], "isError": False}

    return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}


def handle_mcp_request(req: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Handles one parsed JSON-RPC 2.0 request object (`None` for notifications without `id`)."""
    method = str(req.get("method") or "")
    has_id = "id" in req
    rid = req.get("id")
    if method.startswith("notifications/"):
        return None
    if method == "initialize":
        result: Any = {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "omri-mcp", "version": __version__},
        }
    elif method == "tools/list":
        result = {"tools": MCP_TOOLS}
    elif method == "tools/call":
        params = req.get("params") or {}
        try:
            result = handle_mcp_tool_call(str(params.get("name") or ""), params.get("arguments"))
        except Exception as exc:
            result = {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True}
    elif method == "ping":
        result = {}
    else:
        if not has_id:
            return None
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    if not has_id:
        return None
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def run_mcp_stdio_server() -> int:
    """Runs the blocking line-delimited JSON-RPC 2.0 MCP server over `stdin`/`stdout`."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_mcp_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0

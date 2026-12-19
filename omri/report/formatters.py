# SPDX-License-Identifier: Apache-2.0
"""
Structured CI/CD output formatters (`SARIF 2.1.0` for GitHub Code Scanning & GFM Markdown).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from .._version import __version__
from .atlas_multi import render_atlas_markdown


def _sarif_level(severity: str) -> str:
    s = severity.upper()
    if s in ("CRITICAL", "HIGH", "FAIL", "ERROR"):
        return "error"
    if s in ("MEDIUM", "WARN", "WARNING"):
        return "warning"
    return "note"


def report_to_sarif(report: Mapping[str, Any], artifact_uri: str = "model-report.json") -> Dict[str, Any]:
    """Converts an OMRI `check`, `diff`, or `forensics` report into valid SARIF 2.1.0 JSON."""
    results: List[Dict[str, Any]] = []
    rules_seen: Dict[str, Dict[str, Any]] = {}

    def _add(rule_id: str, level: str, message: str) -> None:
        if rule_id not in rules_seen:
            rules_seen[rule_id] = {
                "id": rule_id,
                "name": rule_id,
                "shortDescription": {"text": message[:160] or rule_id},
            }
        results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": artifact_uri},
                            "region": {"startLine": 1},
                        }
                    }
                ],
            }
        )

    mod = str(report.get("suite_module") or "")
    if mod == "omri_ci_policy_gate":
        for v in report.get("violations") or []:
            rid = str(v.get("rule_id") or "OMRI_POLICY_VIOLATION")
            _add(rid, "error", str(v.get("detail") or f"Policy violation: {rid}"))
    elif mod == "omri_forensics_scanner":
        for f in report.get("findings") or []:
            rid = str(f.get("code") or "OMRI_FORENSIC_FINDING")
            _add(rid, _sarif_level(str(f.get("severity") or "warning")), str(f.get("detail") or f"Forensic finding: {rid}"))
    elif "structured_findings" in report:
        for f in report.get("structured_findings") or []:
            rid = str(f.get("code") or "OMRI_DIFF_FINDING")
            _add(rid, _sarif_level(str(f.get("severity") or "warning")), str(f.get("detail") or f.get("message") or rid))
    else:
        for fl in report.get("forensic_anomaly_flags") or []:
            rid = str(fl.get("flag") or "OMRI_ANOMALY")
            _add(rid, "warning", f"Layer {fl.get('layer_idx', '?')}: {rid}")

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "OMRI (Open LLM MRI)",
                        "version": __version__,
                        "informationUri": "https://a-rk-on.github.io/#section-omri",
                        "rules": list(rules_seen.values()),
                    }
                },
                "results": results,
            }
        ],
    }


def report_to_markdown(report: Mapping[str, Any]) -> str:
    """Renders any OMRI `check`, `diff`, `forensics`, `slim`, `transplant`, or `atlas-multi` report as GFM."""
    mod = str(report.get("suite_module") or "")
    if mod == "omri_model_atlas":
        return render_atlas_markdown(report)

    if mod == "omri_ci_policy_gate":
        verdict = report.get("verdict")
        lines = [
            f"## OMRI-CI Policy Gate: `{verdict}` (exit `{report.get('exit_code')}`)",
            "",
            f"- Model: `{report.get('model_id')}` · Checks: `{report.get('n_checks_evaluated')}` · Violations: `{report.get('n_violations')}`",
            "",
            "| Rule | Status | Observed | Threshold | Detail |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ]
        for c in report.get("checks") or []:
            st = "PASS" if c.get("passed") else "FAIL"
            lines.append(f"| `{c.get('rule_id')}` | {st} | `{c.get('observed')}` | `{c.get('threshold')}` | {c.get('detail')} |")
        return "\n".join(lines) + "\n"

    if mod == "omri_forensics_scanner":
        lines = [
            f"## OMRI Forensics Customs X-Ray: `{report.get('customs_verdict')}` (`{report.get('trust_score_0_to_100')}/100`)",
            "",
            f"- Model: `{report.get('model_id')}` · Findings: `{report.get('n_findings')}` · Exit: `{report.get('exit_code')}`",
            "",
            "| Detector | Status | Detail |",
            "| :--- | :---: | :--- |",
        ]
        for ch in report.get("checks") or []:
            lines.append(f"| `{ch.get('id')}` | `{ch.get('status')}` | {ch.get('detail')} |")
        return "\n".join(lines) + "\n"

    if mod == "omri_auto_slim":
        pf = report.get("projected_server_footprint") or {}
        kp = report.get("kv_compression_policy") or {}
        wp = report.get("weight_compression_policy") or {}
        return (
            f"## OMRI Auto-Slim Plan (`{report.get('tier')}`): `{report.get('model_id')}`\n\n"
            f"- Topology: `{report.get('retrieval_topology')}` · Pillars: `{kp.get('n_full_horizon_pillars')}/{report.get('n_attention_kv_layers')}` "
            f"(KL cov: `{kp.get('cumulative_eviction_kl_coverage_pct')}%`)\n"
            f"- Avg weight precision: `{wp.get('average_effective_bpw')} bpw` (`-{wp.get('weight_vram_savings_pct')}%`)\n"
            f"- KV @ `{pf.get('target_context_len')} x B={pf.get('target_batch_size')}`: "
            f"`{pf.get('baseline_fp16_kv_gib')} GiB -> {pf.get('slim_packed_kv_gib')} GiB` (`-{pf.get('kv_vram_savings_pct')}%`)\n"
        )

    if mod == "omri_transplant_planner":
        mp = report.get("memory_projection") or {}
        ws = report.get("three_wave_schedule") or {}
        return (
            f"## OMRI Transplant Blueprint (`{report.get('target_mode')}`): `{report.get('model_id')}`\n\n"
            f"- Graft to O(1): `{report.get('n_layers_to_graft_o1')}/{report.get('n_donor_kv_layers')}` KV layers "
            f"(retained KV: `{report.get('n_layers_retained_kv')}`)\n"
            f"- Waves: W1=`{len(ws.get('wave1_easy_local') or [])}`, W2=`{len(ws.get('wave2_mid_horizon') or [])}`, "
            f"W3=`{len(ws.get('wave3_pillar_with_socket') or [])}`\n"
            f"- 128K B=16 state: `{mp.get('donor_state_gib_at_128k_b16')} GiB -> {mp.get('target_state_gib_at_128k_b16')} GiB` "
            f"(`-{mp.get('state_memory_savings_at_128k_b16_pct')}%`)\n"
        )

    if "structured_findings" in report:
        lines = [
            f"## OMRI Diff v2: `{report.get('verdict')}`",
            "",
            f"- Silent long-context lobotomy: `{report.get('silent_long_context_lobotomy_detected')}`",
            "",
            "| Code | Severity | Detail |",
            "| :--- | :---: | :--- |",
        ]
        for f in report.get("structured_findings") or []:
            lines.append(f"| `{f.get('code')}` | `{f.get('severity')}` | {f.get('detail') or f.get('message') or ''} |")
        if not (report.get("structured_findings") or []):
            lines.append("| — | `CLEAN` | Zero regressions detected |")
        return "\n".join(lines) + "\n"

    return f"## OMRI Report (`v{__version__}`)\n\n- Model: `{report.get('model_id', 'unknown')}`\n"

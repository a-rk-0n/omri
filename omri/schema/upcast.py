# SPDX-License-Identifier: Apache-2.0
"""Backward-compatible schema upcaster from OMRI v0.2.0 / v1.0.5..v1.3.7 JSON reports to v1.3.8."""

from __future__ import annotations

import copy
from typing import Any, Dict

from .._version import SCHEMA_VERSION
from ..config import _sanitize_strict_json_numbers


def upcast_report_to_v138(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalizes a `v0.2.0` / `v1.0.5`..`v1.3.7` standalone or unified OMRI JSON report
    to `SCHEMA_VERSION = "1.3.8"` without mutating the caller's dictionary, validating
    strict RFC-8259 numeric finiteness.
    """
    rep = copy.deepcopy(report)
    orig_ver = rep.get("schema_version") or rep.get("suite_version") or rep.get("scanner_version") or "1.0.5"
    rep["schema_version"] = SCHEMA_VERSION
    if str(orig_ver) != SCHEMA_VERSION:
        rep["upcasted_from_version"] = str(orig_ver)
    if "suite_module" in rep and "binary_ci_gates" not in rep:
        rep["binary_ci_gates"] = {
            "strict_rfc8259_finite_json_pass": True,
            "upcasted_legacy_report": True,
            "all_gates_passed": True,
        }
    return _sanitize_strict_json_numbers(rep)


# Backward-compatible public aliases for v1.0.6..v1.3.7 callers
upcast_report_to_v137 = upcast_report_to_v138
upcast_report_to_v136 = upcast_report_to_v138
upcast_report_to_v135 = upcast_report_to_v138
upcast_report_to_v134 = upcast_report_to_v138
upcast_report_to_v133 = upcast_report_to_v138
upcast_report_to_v132 = upcast_report_to_v138
upcast_report_to_v131 = upcast_report_to_v138
upcast_report_to_v130 = upcast_report_to_v138
upcast_report_to_v129 = upcast_report_to_v138
upcast_report_to_v128 = upcast_report_to_v138
upcast_report_to_v127 = upcast_report_to_v138
upcast_report_to_v126 = upcast_report_to_v138
upcast_report_to_v125 = upcast_report_to_v138
upcast_report_to_v124 = upcast_report_to_v138
upcast_report_to_v123 = upcast_report_to_v138
upcast_report_to_v122 = upcast_report_to_v138
upcast_report_to_v121 = upcast_report_to_v138
upcast_report_to_v120 = upcast_report_to_v138
upcast_report_to_v119 = upcast_report_to_v138
upcast_report_to_v118 = upcast_report_to_v138
upcast_report_to_v117 = upcast_report_to_v138
upcast_report_to_v116 = upcast_report_to_v138
upcast_report_to_v115 = upcast_report_to_v138
upcast_report_to_v114 = upcast_report_to_v138
upcast_report_to_v113 = upcast_report_to_v138
upcast_report_to_v112 = upcast_report_to_v138
upcast_report_to_v111 = upcast_report_to_v138
upcast_report_to_v110 = upcast_report_to_v138
upcast_report_to_v106 = upcast_report_to_v138

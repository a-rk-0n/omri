# SPDX-License-Identifier: Apache-2.0
"""Backward-compatible `omri.unified_scanner` submodule delegating cleanly to modular OMRI v1.2.4."""

from __future__ import annotations

from .cli import main_unified as main, run_unified_omri_scan
from .report.atlas import render_html_atlas
from .report.diff import compare_unified_omri_reports
from .report.fuse import build_zero_kv_recurrent_report, synthesize_unified_omri_report

__all__ = [
    "build_zero_kv_recurrent_report",
    "compare_unified_omri_reports",
    "main",
    "render_html_atlas",
    "run_unified_omri_scan",
    "synthesize_unified_omri_report",
]

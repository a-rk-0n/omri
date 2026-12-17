#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
OMRI Unified 2-in-1 Neural & KV-Cache MRI Suite (`tools/omri_unified_scanner.py`, v1.0.6).

Delegates directly to the modular `omri` package (`omri.cli`, `omri.report.*`).
Note: Byte-frozen `v1.0.5` paper reproduction scripts remain archived identically in
`tools/repro_v1_0_5/` (matching CERN Zenodo `10.5281/zenodo.25321036` & `10.5281/zenodo.25321394`).
"""

from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

try:
    import omri  # noqa: F401
except ModuleNotFoundError:
    _ROOT = pathlib.Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

from omri.cli import main_unified, run_unified_omri_scan  # noqa: E402
from omri.report.atlas import render_html_atlas  # noqa: E402
from omri.report.diff import compare_unified_omri_reports  # noqa: E402
from omri.report.fuse import (  # noqa: E402
    build_zero_kv_recurrent_report,
    synthesize_unified_omri_report,
)

__all__ = [
    "build_zero_kv_recurrent_report",
    "compare_unified_omri_reports",
    "main",
    "render_html_atlas",
    "run_unified_omri_scan",
    "synthesize_unified_omri_report",
]


def main() -> None:
    sys.exit(main_unified())


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""`python -m omri` entrypoint — sets deterministic cuBLAS workspace config BEFORE `import torch` (`B38`)."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from .cli import main_unified  # noqa: E402

if __name__ == "__main__":
    sys.exit(main_unified())

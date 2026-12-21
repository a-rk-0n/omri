# SPDX-License-Identifier: Apache-2.0
"""Canonical OMRI test suite alias (`tests/test_omri_suite.py` -> `tests/test_omri_v1_0_6.py`)."""

from tests.test_omri_v1_0_6 import *  # noqa: F401,F403

if __name__ == "__main__":
    import unittest

    unittest.main(verbosity=2)

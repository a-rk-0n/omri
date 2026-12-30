#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p32_prompt_bank.py`

Strict zero-wraparound `2026-v3` multi-genre, distractor-symmetric long-context
prompt bank for **OMRI Preprint #32 (`OMRI-TF4K-BANKDISJOINT-20G`)** on strictly
frozen unmodified **`OMRI v1.3.2` (`10.5281/zenodo.25680366`)**.

Upgrades over Preprint #31 (`scripts/omri_p31_prompt_bank.py`):
  - Enlarged brand-new **`2026-v3` corpus (`omri_paper32_corpus_2026_v3.json`)**
    screened strictly against **both `#30` and `#31` source corpora** (`0` 13-gram
    hits vs `#30` and `#31`), greedy within-genre pairwise `13`-gram Jaccard `<= 0.10`,
    and `0.0000` cross-genre overlap.
  - Pre-DOI Colab CPU **exact `bank4k_sha256` construction & collision elimination**
    so `N_locked == G_max == len(unique_bank4k)` before minting the pre-registration DOI!
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Callable, Dict, List, Sequence

import omri_p29_prompt_bank as _p29
import omri_p31_prompt_bank as _p31

TARGET_WORDS_CANDIDATES = _p29.TARGET_WORDS_CANDIDATES
verify_single_token_ascii_pool = _p29.verify_single_token_ascii_pool
audit_template_free_shingles = _p29.audit_template_free_shingles
score_llr_and_diagnostics = _p29.score_llr_and_diagnostics
audit_within_bank_13gram_jaccard = _p31.audit_within_bank_13gram_jaccard
build_p32_zero_wrap_items = _p31.build_p31_zero_wrap_items


def load_p32_corpus_2026_v3(corpus_path: str | pathlib.Path, expected_sha256: str) -> Dict[str, List[str]]:
    p = pathlib.Path(corpus_path)
    raw = p.read_bytes()
    got_sha = hashlib.sha256(raw).hexdigest()
    assert got_sha == expected_sha256, f"Corpus v3 SHA-256 mismatch: {got_sha} != {expected_sha256}"
    d = json.loads(raw.decode("utf-8"))
    out: Dict[str, List[str]] = {}
    for g in ("PROSE", "CODE", "JSONLOG"):
        arr = [str(x["text"]) for x in (d.get(g) or []) if str(x.get("text") or "").strip()]
        assert len(arr) >= 350, f"Genre {g} has too few real 2026-v3 items: {len(arr)}"
        out[g] = arr
    return out


def compute_bank4k_sha256(flat_gate_4k: Sequence[Dict[str, Any]], flat_eval_4k: Sequence[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for it in list(flat_gate_4k) + list(flat_eval_4k):
        h.update(str(it["prompt_text_sha256"]).encode("utf-8"))
        h.update(b"|")
        h.update(str(it["gold_tid"]).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()

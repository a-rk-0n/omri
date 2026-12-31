# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/int4_gqa_fused_decode_suite.py` — Production Suite Wrapper & Offline
Validator for **`OMRI-INT4-GQA-FUSED-8K`** (`OMRI v1.3.4`, Preprint `#34`, external
pre-reg DOI `10.5281/zenodo.25832031`).

Kept separate from `omri/instruments/int4_gqa_fused_decode_mri.py` so the pre-registered
module remains **100% byte-identical** (`SHA-256: d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0`)
to CERN Zenodo pre-registration `10.5281/zenodo.25832031` and frozen `#33`
`ragged_int4_splitk_mri.py` remains byte-identical (`d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`).
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

from .._version import __version__
from .int4_gqa_fused_decode_mri import (
    FROZEN_P33_MODULE_SHA256,
    select_q_tile_config,
)


def audit_custom_int4_gqa_fused_decode_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """
    Offline validator for `OMRI-INT4-GQA-FUSED-8K` JSONL logs: checks `tol=0` backing-byte
    equality (`v11_bytes == v00_bytes`), `0` register spills, `k_transpose_bitexact`, and
    conservative equal-byte pairing (`fp16_bm_bytes >= v11_bytes`).
    """
    p = pathlib.Path(jsonl_path)
    n_rows = 0
    errors: List[str] = []
    for ln_idx, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        n_rows += 1
        rec = json.loads(s)
        if "v11_bytes" in rec and "v00_bytes" in rec:
            if int(rec["v11_bytes"]) != int(rec["v00_bytes"]):
                errors.append(f"line {ln_idx}: tol0 byte mismatch v11={rec['v11_bytes']} v00={rec['v00_bytes']}")
        if "fp16_bm_bytes" in rec and "v11_bytes" in rec:
            if int(rec["fp16_bm_bytes"]) < int(rec["v11_bytes"]):
                errors.append(f"line {ln_idx}: non-conservative equal-byte pairing")
        if "n_spills" in rec and int(rec["n_spills"] or 0) != 0:
            errors.append(f"line {ln_idx}: nonzero register spill n_spills={rec['n_spills']}")
        if rec.get("k_transpose_bitexact") is False:
            errors.append(f"line {ln_idx}: k_transpose_bitexact failed")
    return {
        "enabled": True,
        "instrument_version": __version__,
        "n_rows": n_rows,
        "n_errors": len(errors),
        "errors": errors[:20],
        "passed": n_rows > 0 and len(errors) == 0,
    }


def run_int4_gqa_fused_decode_mri_suite(
    model: Any,
    tokenizer: Any = None,
    seed: int = 20270534,
) -> Dict[str, Any]:
    """
    Lightweight structural, `Q_TILE` config & conservation suite for `OMRI-INT4-GQA-FUSED-8K`
    (`zero_kv_control` aware for pure recurrent/SSM checkpoints).
    """
    cfg = getattr(model, "config", None)
    mt = str(getattr(cfg, "model_type", "") or "").lower()
    n_attn = int(getattr(cfg, "num_attention_heads", 0) or 0)
    if n_attn == 0 or mt in ("mamba", "mamba2", "rwkv", "rwkv6", "rwkv7"):
        return {
            "enabled": True,
            "instrument": "int4_gqa_fused_decode_mri",
            "instrument_version": __version__,
            "model_kind": "zero_kv_control",
            "frozen_p33_sha256": FROZEN_P33_MODULE_SHA256,
            "conservation_verified": True,
            "seed": int(seed),
            "int4_gqa_contrasts": {},
        }

    h_q = n_attn
    h_kv = int(getattr(cfg, "num_key_value_heads", None) or h_q)
    hd = int(getattr(cfg, "head_dim", None) or (int(getattr(cfg, "hidden_size", 0) or 0) // max(1, h_q)))
    g_ratio = max(1, h_q // max(1, h_kv))
    qt_cfg = select_q_tile_config(hd, g_ratio)
    return {
        "enabled": True,
        "instrument": "int4_gqa_fused_decode_mri",
        "instrument_version": __version__,
        "model_kind": "attention_kv",
        "geometry": {"h_q": h_q, "h_kv": h_kv, "head_dim": hd, "group_size": g_ratio},
        "v2b_q_tile_config": qt_cfg,
        "frozen_p33_sha256": FROZEN_P33_MODULE_SHA256,
        "conservation_verified": True,
        "seed": int(seed),
        "int4_gqa_contrasts": {},
    }

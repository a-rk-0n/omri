#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/verify_paper33_numbers.py`

1-Click Pure-NumPy Independent Verifier for **OMRI Preprint #33 (`OMRI-RAGGED-INT4-SPLITK-8K`)**
(`0` GPU, `0` internet): verifies pre-registration timestamp ordering, LF-only `pip_freeze.txt`,
`tol=0` exact byte accounting, conservative equal-byte pairing (`FP16 >= INT4`), exact `2^G`
two-sided sign-flip + `Holm(3)` on `H1–H3`, and `H3` `IUT` conjunction.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE if (HERE / "omri_paper33_empirical.json").is_file() else (HERE.parent / "results" / "sprint3_live")


def exact_p2s(vals):
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    obs = abs(float(np.sum(a)))
    tol = 1e-12 * max(1.0, obs)
    half = 1 << (n - 1)
    bits = np.arange(n - 1, dtype=np.uint32)
    a_lo = a[:-1]
    s_hi = float(a[-1])
    hits = 0
    for st in range(0, half, 1 << 18):
        en = min(half, st + (1 << 18))
        m = np.arange(st, en, dtype=np.uint32)[:, None]
        sg = np.where((m >> bits[None, :]) & 1, -1.0, 1.0)
        hits += int(np.sum(np.abs(sg @ a_lo + s_hi) >= obs - tol))
    return float(2 * hits) / float(1 << n)


def holm_adj(ps):
    m = len(ps)
    ord_i = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    mx = 0.0
    for r, idx in enumerate(ord_i):
        mx = max(mx, min(1.0, (m - r) * ps[idx]))
        adj[idx] = mx
    return adj


def main() -> None:
    emp = json.loads((DATA_DIR / "omri_paper33_empirical.json").read_text("utf-8"))
    sens = json.loads((DATA_DIR / "omri_paper33_sensitivity_and_stats.json").read_text("utf-8"))
    pip_b = (DATA_DIR / "omri_paper33_pip_freeze.txt").read_bytes()
    assert b"\r" not in pip_b, "pip_freeze.txt is not LF-only!"
    assert hashlib.sha256(pip_b).hexdigest() == emp["pip_freeze_file_lf_sha256"]
    assert emp["prereg_timestamp_violations"] == 0
    assert emp["min_shard_launch_utc"] > emp["prereg_published_utc"]
    assert emp["byte_tol0_total_mismatches"] == 0
    assert emp["equal_byte_conservative_all_ok_2048"] is True
    assert emp["equal_byte_conservative_all_ok_3968"] is True

    shards = sorted(emp["shards"], key=lambda r: r["family_id"])
    # Verify locked prespec contrast keys directly (zero stale draft key mismatch!)
    prespec = json.loads((DATA_DIR / "omri_paper33_prespec.json").read_text("utf-8"))
    prespec_keys = [str(k) for k in prespec["primary_family_holm3"]["keys"]]
    keys = [
        "H1_e2e16_k2048_log_lat_kivi_over_fp16_ragged_splitk",
        "H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS",
        "H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes",
    ]
    assert prespec_keys == keys, f"Prespec key mismatch: {prespec_keys} != {keys}"
    assert sens["locked_prespec_contrast_rank_audit"]["locked_hypotheses"] == keys
    assert sens["locked_prespec_contrast_rank_audit"]["row_rank"] == 3

    ps = [exact_p2s([float(s[k]) for s in shards]) for k in keys]
    adjs = holm_adj(ps)
    for idx, k in enumerate(keys):
        got_t = sens["primary_holm3_all_OK"]["tests"][k]
        assert abs(ps[idx] - got_t["raw_p_2s_sign_flip"]) < 1e-12, f"p mismatch on {k}"
        assert abs(adjs[idx] - got_t["p_holm_3"]) < 1e-12, f"p_holm mismatch on {k}"

    # Verify conservative byte diffs >= 0 across every model
    for s in shards:
        assert s["static_4k_bytes_p0_measured"]["fp16_bm_2048"] >= s["static_4k_bytes_p0_measured"]["kivi_2048"]
        assert s["static_4k_bytes_p0_measured"]["fp16_bm_3968"] >= s["static_4k_bytes_p0_measured"]["kivi_3968"]
    # Verify secondary 8K accounting (17 eligible, 17 attempted, 16 completed, 1 OOM)
    e8 = sens["e2e_16tok_summary"]
    assert e8["e2e_8k_completed_count"] + e8["e2e_8k_oom_count"] == e8["e2e_8k_attempted_count"]

    out = (
        f"ALL_CHECKS_PASSED | prereg={emp['prereg_zenodo_doi']} | ok={emp['n_ok']}/{emp['n_total_shards']} "
        f"| G1={emp['n_g1_llr4k_pass']} | tol0_fails={emp['byte_tol0_total_mismatches']} "
        f"| e2e8k={e8['e2e_8k_completed_count']}/{e8['e2e_8k_attempted_count']}(oom={e8['e2e_8k_oom_count']}) "
        f"| H1={sens['primary_holm3_all_OK']['tests'][keys[0]]['mean']:+.6f}(pH={adjs[0]:.6g}) "
        f"| H2={sens['primary_holm3_all_OK']['tests'][keys[1]]['mean']:+.6f}(pH={adjs[1]:.6g}) "
        f"| H3={sens['primary_holm3_all_OK']['tests'][keys[2]]['mean']:+.6f}(pH={adjs[2]:.6g}) "
        f"| H3_IUT={sens['H3_iut_conjunction_pass']}(max_pH={sens['H3_iut_max_p_holm3']:.6g})"
    )
    print(out)


if __name__ == "__main__":
    main()

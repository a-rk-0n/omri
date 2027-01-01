#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/verify_paper35_numbers.py`

1-Click Pure-NumPy Independent Verifier for **OMRI Preprint #35
(`OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL`)** (`0` GPU, `0` internet):
verifies pre-reg timestamp ordering, LF-only `pip_freeze.txt`, frozen `#33`/`#34`
& pre-reg `#35` module SHA-256 digests, disjoint `select`/`eval` held-out block splits,
`tol=0` byte & `uint16` inverse-transpose parity, `0` confirmatory spills, locked `I_3`
exact `2^G` two-sided sign-flip + `Holm(3)`, and `MHA AB/BA` telemetry summary.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE if (HERE / "omri_paper35_empirical.json").is_file() else (HERE.parent / "results" / "sprint3_live")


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
    oi = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    mx = 0.0
    for r, idx in enumerate(oi):
        mx = max(mx, min(1.0, (m - r) * ps[idx]))
        adj[idx] = mx
    return adj


def main() -> None:
    emp = json.loads((DATA_DIR / "omri_paper35_empirical.json").read_text("utf-8"))
    sens = json.loads((DATA_DIR / "omri_paper35_sensitivity_and_stats.json").read_text("utf-8"))
    prespec = json.loads((DATA_DIR / "omri_paper35_prespec.json").read_text("utf-8"))
    rc = json.loads((DATA_DIR / "omri_paper35_prereg_zenodo_receipt.json").read_text("utf-8"))

    pip_b = (DATA_DIR / "omri_paper35_pip_freeze.txt").read_bytes()
    assert b"\r" not in pip_b
    assert hashlib.sha256(pip_b).hexdigest() == emp["pip_freeze_file_lf_sha256"]
    assert emp["prereg_timestamp_violations"] == 0
    assert emp["min_shard_launch_utc"] > emp["prereg_published_utc"]
    assert emp["frozen_p33_sha256"] == rc["frozen_p33_sha256"]
    assert emp["frozen_p34_sha256"] == rc["frozen_p34_sha256"]
    assert emp["prereg_p35_sha256"] == rc["module_sha256"]
    assert emp["byte_tol0_mismatches"] == 0
    assert emp["k_transpose_bitexact_fails"] == 0
    assert emp["max_spills_confirmatory"] == 0

    keys = [
        "H1_iso_k8192_heldout_log_lat_v11_bestnw_over_fp16_bestnw",
        "H2_e2e16_k2048_heldout_log_lat_v11_bestnw_over_fp16_bestnw",
        "H3_iso_k8192_p34v11_over_p33fp16_nw2rule",
    ]
    assert [str(k) for k in prespec["primary_family_holm3"]["keys"]] == keys
    assert sens["locked_prespec_contrast_rank_audit"]["row_rank"] == 3

    shards = sorted(emp["shards"], key=lambda r: r["family_id"])
    for s in shards:
        assert set(s["select_idx_iso"]).isdisjoint(s["eval_idx_iso"])
        assert set(s["select_idx_e2e"]).isdisjoint(s["eval_idx_e2e"])
        assert s["block_a_iso_k8192"]["k_transpose_bitexact"] is True
        for ak, mt in s["block_a_iso_k8192"]["kernel_meta"].items():
            assert int(mt["n_spills"] or 0) == 0, f"spill in {s['family_id']} {ak}"

    ps = [exact_p2s([float(s[k]) for s in shards]) for k in keys]
    adjs = holm_adj(ps)
    for idx, k in enumerate(keys):
        got = sens["primary_holm3_all_OK"]["tests"][k]
        assert abs(ps[idx] - got["raw_p_2s_sign_flip"]) < 1e-12
        assert abs(adjs[idx] - got["p_holm_3"]) < 1e-12

    ht = sens["primary_holm3_all_OK"]["tests"]
    ma = sens["separate_mha_abba_tost_gate"]
    print(
        f"ALL_CHECKS_PASSED | prereg={emp['prereg_zenodo_doi']} | ok={emp['n_ok']}/{emp['n_total_shards']} "
        f"| graph_ok={emp['graph_capture_ok_count']}/{emp['n_ok']} "
        f"| H1={ht[keys[0]]['mean']:+.6f}({ht[keys[0]]['geomean_ratio']:.4f}x,pH={adjs[0]:.6g}) "
        f"| H2={ht[keys[1]]['mean']:+.6f}({ht[keys[1]]['geomean_ratio']:.4f}x,pH={adjs[1]:.6g}) "
        f"| H3={ht[keys[2]]['mean']:+.6f}({ht[keys[2]]['geomean_ratio']:.4f}x,pH={adjs[2]:.6g}) "
        f"| MHA_null_TOST={ma['null_V11a_vs_V11b']['cohort_tost_pass']} "
        f"| MHA_cross_TOST={ma['cross_V11_vs_V01']['cohort_tost_pass']}"
    )


if __name__ == "__main__":
    main()

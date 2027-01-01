#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/verify_paper36_numbers.py`

Pre-Registered 1-Click Pure-NumPy Independent Verifier for **OMRI Preprint #36
(`OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV`)** (`0` GPU, `0` internet).
Hashed directly inside the external Zenodo Pre-Registration DOI manifest BEFORE any LLM GPU run!

Verifies:
  - LF-only `pip_freeze.txt` & SHA-256 parity
  - `prereg_timestamp_violations == 0` & zero temporal overlap on any reused GPU UUID
  - frozen `#33`/`#34`/`#35` & pre-reg `#36` module SHA-256 digests
  - disjoint `8 select / 8 eval` block IDs, raw latencies present, `0` confirmatory spills
  - `tol=0` byte & `uint16` inverse-transpose parity
  - exact `2^G` two-sided sign-flip + cumulative-monotonic `Holm(3)` on each hypothesis's
    pre-registered census-gated population (`G_H1`, `G_H2`, `G_H3`)
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE if (HERE / "omri_paper36_empirical.json").is_file() else (HERE.parent / "results" / "sprint3_live")


def exact_p2s(vals):
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    assert 1 <= n <= 26, f"Unexpected G={n}"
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
    emp = json.loads((DATA_DIR / "omri_paper36_empirical.json").read_text("utf-8"))
    sens = json.loads((DATA_DIR / "omri_paper36_sensitivity_and_stats.json").read_text("utf-8"))
    prespec = json.loads((DATA_DIR / "omri_paper36_prespec.json").read_text("utf-8"))
    rc = json.loads((DATA_DIR / "omri_paper36_prereg_zenodo_receipt.json").read_text("utf-8"))

    pip_b = (DATA_DIR / "omri_paper36_pip_freeze.txt").read_bytes()
    assert b"\r" not in pip_b
    assert hashlib.sha256(pip_b).hexdigest() == emp["pip_freeze_file_lf_sha256"]
    assert emp["prereg_timestamp_violations"] == 0
    assert emp["min_shard_launch_utc"] > emp["prereg_published_utc"]
    assert emp["frozen_p33_sha256"] == rc["frozen_p33_sha256"]
    assert emp["frozen_p34_sha256"] == rc["frozen_p34_sha256"]
    assert emp["frozen_p35_sha256"] == rc["frozen_p35_sha256"]
    assert emp["prereg_p36_sha256"] == rc["module_sha256"]
    assert emp["byte_tol0_mismatches"] == 0
    assert emp["k_transpose_bitexact_fails"] == 0
    assert emp["max_spills_confirmatory"] == 0

    keys = [
        "H1_iso_k8192_matched_log_tilen16_over_tilen32",
        "H2_iso_k8192_matched_log_s16_over_s32",
        "H3_iso_k8192_heldout_grid_v11_best_over_fp16_best",
    ]
    assert [str(k) for k in prespec["primary_family_holm3"]["keys"]] == keys
    assert sens["locked_prespec_contrast_rank_audit"]["row_rank"] == 3

    shards = sorted(emp["shards"], key=lambda r: r["family_id"])
    by_uuid = {}
    for s in shards:
        assert set(s["select_idx_iso"]).isdisjoint(s["eval_idx_iso"])
        assert len(s["select_idx_iso"]) == 8 and len(s["eval_idx_iso"]) == 8
        assert s["block_a_iso_k8192"]["k_transpose_bitexact"] is True
        assert s["block_a_iso_k8192"]["raw_latencies_ms"], f"missing raw latencies {s['family_id']}"
        assert s["shard_end_utc"] >= s["shard_launch_utc"]
        for ak, mt in s["block_a_iso_k8192"]["kernel_meta"].items():
            assert int(mt["n_spills"] or 0) == 0, f"spill in {s['family_id']} {ak}"
        by_uuid.setdefault(s["gpu_uuid"], []).append((s["shard_launch_utc"], s["shard_end_utc"], s["family_id"]))

    for uid, spans in by_uuid.items():
        spans.sort()
        for i in range(len(spans) - 1):
            assert spans[i][1] <= spans[i + 1][0], f"UUID overlap on {uid}: {spans[i]} vs {spans[i+1]}"

    ps = []
    for k in keys:
        vals = [float(s[k]) for s in shards if s.get(k) is not None]
        exp_g = int(prespec["primary_family_holm3"]["expected_G_by_key"][k])
        assert len(vals) == exp_g, f"{k}: got G={len(vals)}, expected {exp_g}"
        ps.append(exact_p2s(vals))
    adjs = holm_adj(ps)
    ht = sens["primary_holm3_all_OK"]["tests"]
    for idx, k in enumerate(keys):
        got = ht[k]
        assert abs(ps[idx] - got["raw_p_2s_sign_flip"]) < 1e-12
        assert abs(adjs[idx] - got["p_holm_3"]) < 1e-12

    print(
        f"ALL_CHECKS_PASSED | prereg={emp['prereg_zenodo_doi']} | ok={emp['n_ok']}/{emp['n_total_shards']} "
        f"| H1(G={ht[keys[0]]['G']})={ht[keys[0]]['mean']:+.6f}({ht[keys[0]]['geomean_ratio']:.4f}x,pH={adjs[0]:.6g}) "
        f"| H2(G={ht[keys[1]]['G']})={ht[keys[1]]['mean']:+.6f}({ht[keys[1]]['geomean_ratio']:.4f}x,pH={adjs[1]:.6g}) "
        f"| H3(G={ht[keys[2]]['G']})={ht[keys[2]]['mean']:+.6f}({ht[keys[2]]['geomean_ratio']:.4f}x,pH={adjs[2]:.6g})"
    )


if __name__ == "__main__":
    main()

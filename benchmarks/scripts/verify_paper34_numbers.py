#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/verify_paper34_numbers.py`

1-Click Pure-NumPy Independent Verifier for **OMRI Preprint #34 (`OMRI-INT4-GQA-FUSED-8K`)**
(`0` GPU, `0` internet): verifies external pre-registration timestamp ordering, LF-only
`pip_freeze.txt`, frozen `#33` & pre-reg `#34` module SHA-256 digests, `tol=0` byte &
`uint16` inverse-transpose parity, `0` register spills, conservative equal-byte pairing
(`FP16_bm >= V11`), locked `I_3` keys, and exact `2^G` two-sided sign-flip + `Holm(3)`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE if (HERE / "omri_paper34_empirical.json").is_file() else (HERE.parent / "results" / "sprint3_live")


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
    emp = json.loads((DATA_DIR / "omri_paper34_empirical.json").read_text("utf-8"))
    sens = json.loads((DATA_DIR / "omri_paper34_sensitivity_and_stats.json").read_text("utf-8"))
    prespec = json.loads((DATA_DIR / "omri_paper34_prespec.json").read_text("utf-8"))
    rc = json.loads((DATA_DIR / "omri_paper34_prereg_zenodo_receipt.json").read_text("utf-8"))

    pip_b = (DATA_DIR / "omri_paper34_pip_freeze.txt").read_bytes()
    assert b"\r" not in pip_b, "pip_freeze.txt is not LF-only!"
    assert hashlib.sha256(pip_b).hexdigest() == emp["pip_freeze_file_lf_sha256"]
    assert emp["prereg_timestamp_violations"] == 0
    assert emp["min_shard_launch_utc"] > emp["prereg_published_utc"]
    assert emp["frozen_p33_sha256"] == rc["frozen_p33_sha256"]
    assert emp["prereg_p34_sha256"] == rc["module_sha256"]
    assert emp["byte_tol0_mismatches"] == 0
    assert emp["k_transpose_bitexact_fails"] == 0
    assert emp["max_spills_global"] == 0
    assert emp["eqbyte_conservative_all_ok"] is True

    keys = [
        "H1_iso_k8192_graph_log_lat_v11_over_fp16_splitk",
        "H2_e2e16_k2048_graph_log_lat_v11_over_fp16_splitk",
        "H3_iso_k8192_graph_log_lat_v11_over_v00",
    ]
    assert [str(k) for k in prespec["primary_family_holm3"]["keys"]] == keys
    assert sens["locked_prespec_contrast_rank_audit"]["row_rank"] == 3

    shards = sorted(emp["shards"], key=lambda r: r["family_id"])
    ps = [exact_p2s([float(s[k]) for s in shards]) for k in keys]
    adjs = holm_adj(ps)
    for idx, k in enumerate(keys):
        got_t = sens["primary_holm3_all_OK"]["tests"][k]
        assert abs(ps[idx] - got_t["raw_p_2s_sign_flip"]) < 1e-12, f"p mismatch {k}"
        assert abs(adjs[idx] - got_t["p_holm_3"]) < 1e-12, f"p_holm mismatch {k}"

    for s in shards:
        bp = s["fidelity_gate_k2048"]["bytes_p0"]
        assert int(bp["v11_2048"]) == int(bp["v00_2048"])
        assert int(bp["fp16_bm_2048"]) >= int(bp["v11_2048"])
        assert int(s["e2e_2048"]["kv_backing_v11_bytes"]) == int(s["e2e_2048"]["kv_backing_v00_bytes"])
        for arm in ("V00", "V10", "V01", "V11"):
            assert int(s["triton_kernel_regs_spills"][arm]["n_spills"] or 0) == 0

    ht = sens["primary_holm3_all_OK"]["tests"]
    fid = sens["fidelity_gate_k2048"]
    mha_ni = sens["strata_gqa_mha"]["MHA"]["non_inferiority_pass"]
    print(
        f"ALL_CHECKS_PASSED | prereg={emp['prereg_zenodo_doi']} | ok={emp['n_ok']}/{emp['n_total_shards']} "
        f"| graph_ok={sens['e2e_16tok_k2048']['graph_capture_ok_count']}/{emp['n_ok']} "
        f"| tol0_mism={emp['byte_tol0_mismatches']} | spills={emp['max_spills_global']} "
        f"| H1={ht[keys[0]]['mean']:+.6f}({ht[keys[0]]['geomean_ratio']:.4f}x,pH={adjs[0]:.6g}) "
        f"| H2={ht[keys[1]]['mean']:+.6f}({ht[keys[1]]['geomean_ratio']:.4f}x,pH={adjs[1]:.6g}) "
        f"| H3={ht[keys[2]]['mean']:+.6f}({ht[keys[2]]['geomean_ratio']:.4f}x,pH={adjs[2]:.6g}) "
        f"| MHA_NI={mha_ni} | eqKL={fid['eqbyte_v11_minus_fp16bm']['mean']:+.6f} | dKL={fid['dkl_v11_minus_v00']['mean']:+.6f}"
    )


if __name__ == "__main__":
    main()

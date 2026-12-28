#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`verify_paper27_numbers.py` — 1-click independent pure-NumPy verifier for
**OMRI Preprint #27 (`OMRI-PYR2X2-FRESH-REPLICATION`)**.

Download the CERN Zenodo deposit into any folder and run:
    python verify_paper27_numbers.py
Zero GPU, zero internet, zero HuggingFace downloads required!
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
import numpy as np


def exact_sign_flip_2s(vals):
    a = np.asarray([float(x) for x in vals if abs(float(x)) > 1e-12], dtype=np.float64)
    g = int(a.size)
    assert 2 <= g <= 20, f"Use MC for G={g}"
    obs = abs(float(np.mean(a)))
    n_tot = 1 << g
    ge = 0
    for mask in range(n_tot):
        s = 0.0
        for i in range(g):
            s += a[i] if ((mask >> i) & 1) else -a[i]
        if abs(s) / g >= obs - 1e-15:
            ge += 1
    return ge / n_tot


def main() -> None:
    here = pathlib.Path(__file__).resolve().parent
    emp_p = here / "omri_paper27_pyr2x2_fresh_empirical.json"
    sens_p = here / "omri_paper27_sensitivity_and_stats.json"
    rc_p = here / "omri_paper27_prereg_zenodo_receipt.json"
    pre_p = here / "omri_paper27_prespec_v2.json"
    for p in (emp_p, sens_p, rc_p, pre_p):
        if not p.is_file():
            p2 = here.parent / "results" / "sprint3_live" / p.name
            if p2.is_file():
                emp_p, sens_p, rc_p, pre_p = [here.parent / "results" / "sprint3_live" / x.name for x in (emp_p, sens_p, rc_p, pre_p)]
                break

    emp = json.loads(emp_p.read_text("utf-8"))
    sens = json.loads(sens_p.read_text("utf-8"))
    rc = json.loads(rc_p.read_text("utf-8"))
    pre_sha = hashlib.sha256(pre_p.read_bytes()).hexdigest()
    assert pre_sha == rc["prespec_sha256"], "prespec SHA mismatch!"
    assert pre_sha == emp["prespec_v2_sha256"], "emp prespec SHA mismatch!"

    pub_utc = rc["published_utc"]
    ok_models = emp["models_ok"]
    assert all(m["shard_launch_utc"] >= pub_utc for m in ok_models), "Pre-reg timestamp violation!"
    assert len({m["env_provenance"]["pip_freeze_sha256"] for m in ok_models}) == 1, "Mixed pip_freeze!"

    g1 = [m for m in ok_models if m["gate_G1_w1_EN_x_RU"]["all_4_cells_ge_24_of_32"] and m["fp16_finite_ok"]]
    clusters = {}
    for m in g1:
        k = m["prompt_disjointness_audit"]["bank_sorted_hashes_sha256"]
        m4 = m["eval_EN_x_RU"]["mean4_kl_full_nats"]
        did = (m4["inv_pyramid_kv_shared_propR_502"] - m4["pyramid_kv_shared_propR_502"]) - (m4["inv_pyramid_kv_shared_502"] - m4["pyramid_kv_shared_502"])
        assert abs(did - m["H1_fresh_static_2x2_did_nats"]) < 1e-10
        clusters.setdefault(k, []).append(did)
    c_vals = [float(np.mean(clusters[k])) for k in sorted(clusters.keys())]

    prim = sens["primary_m1_tokenizer_collapsed"]
    assert len(c_vals) == prim["G"], (len(c_vals), prim["G"])
    assert abs(float(np.mean(c_vals)) - prim["mean"]) < 1e-10
    assert abs(float(np.median(c_vals)) - prim["median"]) < 1e-10
    if len(c_vals) <= 20:
        p_ex = exact_sign_flip_2s(c_vals)
        assert abs(p_ex - prim["p_signflip_two_sided"]) < 1e-10, (p_ex, prim["p_signflip_two_sided"])
    # Verify exact binomial sign test, tokenizer_sha256 uniqueness, and normal-likelihood Replication BF_10
    n_pos = sum(1 for v in c_vals if v > 1e-12)
    n_neg = sum(1 for v in c_vals if v < -1e-12)
    nt = n_pos + n_neg
    p_sign = min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(max(n_pos, n_neg), nt + 1)) / (2.0 ** nt))
    assert abs(p_sign - prim["p_exact_sign_descriptive"]) < 1e-10
    tok_shas_g1 = {m["tokenizer_sha256"] for m in g1}
    assert len(tok_shas_g1) == len(g1) == sens["co_primary_uncollapsed_model_level"]["G"]
    rd = sens["replication_diagnostics"]
    bi = rd["bf10_inputs"]
    v0, v1 = bi["se_rep"] ** 2, bi["se_orig"] ** 2 + bi["se_rep"] ** 2
    bf_chk = math.exp(-0.5 * (math.log(2.0 * math.pi * v1) + ((bi["y_rep"] - bi["y_orig"]) ** 2) / v1) + 0.5 * (math.log(2.0 * math.pi * v0) + (bi["y_rep"] ** 2) / v0))
    assert abs(bf_chk - rd["replication_bayes_factor_BF10_vs_p26_prior"]) < 1e-8
    print(f"ALL_CHECKS_PASSED | prereg={rc['doi']} | G_cluster={len(c_vals)} (tok_sha_unique={len(tok_shas_g1)}) | mean={np.mean(c_vals):+.6f} | p_sf={prim['p_signflip_two_sided']:.6f} | p_sign={p_sign:.6f} | BF10={bf_chk:.2f} | REPLICATED={prim['reject_alpha05_same_dir']}")


if __name__ == "__main__":
    main()

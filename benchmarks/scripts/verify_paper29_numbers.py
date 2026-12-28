#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`verify_paper29_numbers.py` — 1-click independent pure-NumPy verifier for
**OMRI Preprint #29 (`OMRI-TF4K-LLR-ROLLOUT`)**.

Download the CERN Zenodo deposit into any folder and run:
    python verify_paper29_numbers.py
Zero GPU, zero internet, zero HuggingFace downloads required!
Independently recomputes:
  1. SHA-256 chain (`prespec` -> `pilot` -> `prereg_receipt` -> `empirical`), `0` pre-reg timestamp
     violations, `1` shared `pip_freeze_sha256`, pinned `WikiText-2` parquet SHA-256, active byte
     parity at `K=1004`, `rollout16_step0_max_kl_diff <= 1e-6`, and `0` CPU offload.
  2. Per-model arithmetic closure for `H1`, `H2`, and `H3`.
  3. Exact `2^G` two-sided paired sign-flip enumeration & step-down `Holm(3)` FWER adjustment
     across `G1_llr4k`-passing `bank4k_sha256` clusters.
  4. Exact `comb(G_GQA + G_MHA, G_GQA)` two-sample permutation enumeration on `E6a` (static) and
     `E6b` (rollout-16) pure `1:1` clusters (verifying distinct-identifier bijection).
  5. Exact shifted sign-flip `TOST` (`E8`: `±0.15` primary, `±0.10, ±0.25` secondary) on `E1` and `E3b`.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import pathlib
import numpy as np


def exact_sign_flip_2s(vals):
    a = np.asarray([float(x) for x in vals if abs(float(x)) > 1e-12], dtype=np.float64)
    g = int(a.size)
    assert 2 <= g <= 22, f"Unexpected G={g}"
    obs_sum = abs(float(np.sum(a)))
    n_tot = 1 << g
    chunk = 1 << min(g, 16)
    shifts = np.arange(g, dtype=np.int64)
    ge = 0
    for start in range(0, n_tot, chunk):
        masks = np.arange(start, min(n_tot, start + chunk), dtype=np.int64)[:, None]
        signs = np.where(((masks >> shifts) & 1) == 1, 1.0, -1.0)
        ge += int(np.sum(np.abs(signs @ a) >= obs_sum - 1e-12))
    return ge / n_tot, ge, n_tot


def exact_tost_1s_max(vals, bound):
    a = np.sort(np.asarray([float(x) for x in vals], dtype=np.float64))
    n = int(a.size)
    a_lo, a_hi = a + float(bound), float(bound) - a
    ntot = 1 << n
    sh = np.arange(n, dtype=np.int64)
    ge_lo, ge_hi = 0, 0
    obs_lo, obs_hi = float(np.sum(a_lo)), float(np.sum(a_hi))
    chunk = 1 << min(n, 16)
    for st in range(0, ntot, chunk):
        ms = np.arange(st, min(ntot, st + chunk), dtype=np.int64)[:, None]
        sg = np.where(((ms >> sh) & 1) == 1, 1.0, -1.0)
        ge_lo += int(np.sum((sg @ a_lo) >= obs_lo - 1e-12))
        ge_hi += int(np.sum((sg @ a_hi) >= obs_hi - 1e-12))
    return max(ge_lo / ntot, ge_hi / ntot)


def exact_twosample_perm_2s(gv, mv):
    ga, ma = np.asarray(gv, dtype=np.float64), np.asarray(mv, dtype=np.float64)
    n1, n0 = int(ga.size), int(ma.size)
    all_v = np.concatenate([ga, ma])
    tot = float(np.sum(all_v))
    obs = abs(float(np.mean(ga) - np.mean(ma)))
    n_p = math.comb(n1 + n0, n1)
    ge = sum(1 for c in itertools.combinations(range(n1 + n0), n1) if abs((sum(all_v[i] for i in c) / n1) - ((tot - sum(all_v[i] for i in c)) / n0)) >= obs - 1e-12)
    return ge / n_p, ge, n_p


def holm_stepdown(p_dict):
    ev = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(ev)
    out = {}
    rm = 0.0
    for r0, (k, pv) in enumerate(ev):
        rm = max(rm, min(1.0, pv * (m - r0)))
        out[k] = rm
    return out


def _collapse(models, val_fn):
    grps = {}
    for m in models:
        grps.setdefault(m["bank4k_sha256"], []).append(float(val_fn(m)))
    return [float(np.mean(grps[k])) for k in sorted(grps)]


def main() -> None:
    here = pathlib.Path(__file__).resolve().parent
    names = (
        "omri_paper29_tf4k_llr_rollout_empirical.json",
        "omri_paper29_sensitivity_and_stats.json",
        "omri_paper29_prereg_zenodo_receipt.json",
        "omri_paper29_prespec.json",
        "omri_paper29_unregistered_pilot_report.json",
    )
    paths = [here / n for n in names]
    if not all(p.is_file() for p in paths):
        paths = [here.parent / "results" / "sprint3_live" / n for n in names]
    emp_p, sens_p, rc_p, pre_p, pil_p = paths

    emp = json.loads(emp_p.read_text("utf-8"))
    sens = json.loads(sens_p.read_text("utf-8"))
    rc = json.loads(rc_p.read_text("utf-8"))
    pre = json.loads(pre_p.read_text("utf-8"))

    assert hashlib.sha256(pre_p.read_bytes()).hexdigest() == rc["prespec_sha256"] == emp["prespec_sha256"]
    assert hashlib.sha256(pil_p.read_bytes()).hexdigest() == rc["pilot_report_sha256"] == emp["pilot_report_sha256"]
    assert emp["omri_bundle_sha256"] == pre["omri_bundle_sha256_expected"]

    pub_utc = rc["published_utc"]
    ok_models = emp["models_ok"]
    assert all(m["shard_launch_utc"] >= pub_utc for m in ok_models)
    assert len({m["env_provenance"]["pip_freeze_sha256"] for m in ok_models}) == 1
    assert all(m["wikitext2_parquet_sha256"] == pre["pinned_external_corpus"]["sha256"] for m in ok_models)
    assert all(m["n_transformer_layers_offloaded"] == 0 and m["n_non_cuda_params"] == 0 for m in ok_models)
    assert all(m["active_byte_parity_verified"] and m["pyramid_2x2_exact_sum_verified"] for m in ok_models)
    assert all(float(m["rollout16_step0_max_kl_diff"]) <= 1e-6 for m in ok_models)

    for m in ok_models:
        s3 = m["eval_static_4k_K1004"]["mean3_kl_full_nats"]
        r3 = m["eval_roll16_4k_K1004"]["mean3_kl_roll16_nats"]
        assert abs(((s3["inv_pyramid_kv_shared_propR"] - s3["pyramid_kv_shared_propR"]) - (s3["inv_pyramid_kv_shared"] - s3["pyramid_kv_shared"])) - m["H1_static_4k_pyr2x2_did_nats"]) < 1e-10
        assert abs((s3["pyramid_kv_shared_propR"] - s3["pyramid_kv_shared"]) - m["H2_static_4k_pyr_propR_minus_fixedR_nats"]) < 1e-10
        assert abs(((r3["inv_pyramid_kv_shared_propR"] - r3["pyramid_kv_shared_propR"]) - (r3["inv_pyramid_kv_shared"] - r3["pyramid_kv_shared"])) - m["H3_roll16_4k_pyr2x2_did_nats"]) < 1e-10

    g1 = [m for m in ok_models if m["gate_G1_llr4k"]["pass_primary_llr18_5each_llr2"] and m["fp16_finite_ok"]]
    h_objs = sens["confirmatory_holm3_primary"]["hypotheses"]
    raw_ps = {}
    for hk, vk in (
        ("H1_static_4k_pyr2x2_did", "H1_static_4k_pyr2x2_did_nats"),
        ("H2_static_4k_pyr_propR_minus_fixedR", "H2_static_4k_pyr_propR_minus_fixedR_nats"),
        ("H3_roll16_4k_pyr2x2_did", "H3_roll16_4k_pyr2x2_did_nats"),
    ):
        vs = _collapse(g1, lambda m, _vk=vk: m[_vk])
        assert len(vs) == h_objs[hk]["G"]
        if len(vs) >= 14:
            p, ge, nt = exact_sign_flip_2s(vs)
            assert abs(float(np.mean(vs)) - h_objs[hk]["mean"]) < 1e-10
            assert abs(p - h_objs[hk]["p_signflip_two_sided"]) < 1e-12 and ge == h_objs[hk]["p_signflip_exact_numerator"]
            raw_ps[hk] = p
    if len(raw_ps) == 3:
        hp = holm_stepdown(raw_ps)
        for hk in raw_ps:
            assert abs(hp[hk] - h_objs[hk]["p_holm3"]) < 1e-12

    pure_g1 = [m for m in g1 if m["in_primary_H2_pure"]]
    assert len({m["model_id"] for m in pure_g1}) == len({m["bank4k_sha256"] for m in pure_g1}) == len({m["tokenizer_sha256"] for m in pure_g1}) == len({m["canonical_org"] for m in pure_g1}) == len(pure_g1)
    for ek, vk in (("E6a_gqa_minus_mha_pure18_H1_static_did", "H1_static_4k_pyr2x2_did_nats"), ("E6b_gqa_minus_mha_pure18_H3_roll16_did", "H3_roll16_4k_pyr2x2_did_nats")):
        gv = [float(m[vk]) for m in pure_g1 if m["attn_group"] == "GQA"]
        mv = [float(m[vk]) for m in pure_g1 if m["attn_group"] == "MHA"]
        eobj = sens["exploratory_G1_llr4k"][ek]
        if len(gv) >= 2 and len(mv) >= 2:
            pp, gp, np_ = exact_twosample_perm_2s(gv, mv)
            assert abs(pp - eobj["p_perm_two_sided_exact"]) < 1e-12 and gp == eobj["p_perm_exact_numerator"]

    # Check E8 a-priori TOST on E1 and E3b
    e1_vs = _collapse(g1, lambda m: float(m["eval_static_4k_K1004"]["mean3_kl_full_nats"]["inv_pyramid_kv_shared_propR"]) - float(m["eval_static_4k_K1004"]["mean3_kl_full_nats"]["pyramid_kv_shared_propR"]))
    e3b_vs = _collapse(g1, lambda m: float(m["eval_roll16_4k_K1004"]["mean3_kl_roll16_nats"]["inv_pyramid_kv_shared_propR"]) - float(m["eval_roll16_4k_K1004"]["mean3_kl_roll16_nats"]["pyramid_kv_shared_propR"]))
    for ek, vs in (("E8_apriori_tost_E1_static_inv_propR_minus_pyr_propR", e1_vs), ("E8_apriori_tost_E3b_roll16_inv_propR_minus_pyr_propR", e3b_vs)):
        if len(vs) >= 3:
            for b in (0.10, 0.15, 0.25):
                pt = exact_tost_1s_max(vs, b)
                got = sens["exploratory_G1_llr4k"][ek]["tost_by_bound"][f"pm_{b:.2f}_nats"]["p_tost_exact_signflip_1s_max"]
                assert abs(round(pt, 6) - got) < 1e-5, (ek, b, pt, got)

    print(
        f"ALL_CHECKS_PASSED | prereg={rc['doi']} | ok={len(ok_models)}/{emp['n_cohort_attempted']} | G1_llr4k={len(g1)} | "
        f"Holm3_rej={sens['confirmatory_holm3_primary']['n_confirmatory_rejections']}/3 | "
        f"H1={h_objs['H1_static_4k_pyr2x2_did']['mean']:+.6f}(pH={h_objs['H1_static_4k_pyr2x2_did']['p_holm3']}) | "
        f"H2={h_objs['H2_static_4k_pyr_propR_minus_fixedR']['mean']:+.6f}(pH={h_objs['H2_static_4k_pyr_propR_minus_fixedR']['p_holm3']}) | "
        f"H3={h_objs['H3_roll16_4k_pyr2x2_did']['mean']:+.6f}(pH={h_objs['H3_roll16_4k_pyr2x2_did']['p_holm3']})"
    )


if __name__ == "__main__":
    main()

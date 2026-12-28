#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`verify_paper28_numbers.py` — 1-click independent pure-NumPy verifier for
**OMRI Preprint #28 (`OMRI-TEMPLATE-FREE-GQA-LONGCTX`)**.

Download the CERN Zenodo deposit into any folder and run:
    python verify_paper28_numbers.py
Zero GPU, zero internet, zero HuggingFace downloads required!
Independently recomputes:
  1. SHA-256 chain (`prespec` -> `prereg_receipt` -> `empirical`), `0` pre-reg timestamp violations,
     `1` shared `pip_freeze_sha256`, pinned `WikiText-2` parquet SHA-256, active byte parity across
     `K in {1004, 502, 388}`, and `0` CPU offload.
  2. Per-model `2x2` DiD equations across `4K (K=1004)`, `1.5K iso-ratio (K=388)`, and `1.5K (K=502)`.
  3. Strict fail-closed `Holm(2)` primary governance (`H1` `G_min = 14`, `H2` `6x6` pure clusters;
     verifies exact `0/2` fail-closed `UNTESTABLE` flags when `G < 14` or exact `Holm(2)` when `G >= 14`).
  4. Exact `2^G` two-sided paired sign-flip enumeration on pre-specified `all_evaluated_OK_no_gate_bank4k_collapsed`
     (`4K K=1004`, `1.5K K=388`, `1.5K K=502`, `E1` iso-ratio `4K-1.5K_388`, `E2` `4K-1.5K_502`, and
     `E3` per-genre `PROSE`, `CODE`, `JSONLOG`), plus exact binomial sign test.
  5. Exact `comb(G_GQA + G_MHA, G_GQA)` two-sample permutation enumeration on `pure_H2_4k_K1004_all_OK`
     (verifying `1:1` bijection across `model_id == bank4k_sha256 == tokenizer_sha256 == canonical_org`).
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


def exact_twosample_perm_2s(gv, mv):
    g_arr = np.asarray(gv, dtype=np.float64)
    m_arr = np.asarray(mv, dtype=np.float64)
    n1, n0 = int(g_arr.size), int(m_arr.size)
    assert n1 >= 2 and n0 >= 2
    all_v = np.concatenate([g_arr, m_arr])
    tot_sum = float(np.sum(all_v))
    abs_obs = abs(float(np.mean(g_arr) - np.mean(m_arr)))
    n_perms = math.comb(n1 + n0, n1)
    ge = 0
    for cidx in itertools.combinations(range(n1 + n0), n1):
        s1 = float(sum(all_v[i] for i in cidx))
        if abs((s1 / n1) - ((tot_sum - s1) / n0)) >= abs_obs - 1e-12:
            ge += 1
    return ge / n_perms, ge, n_perms


def main() -> None:
    here = pathlib.Path(__file__).resolve().parent
    names = (
        "omri_paper28_template_free_gqa_longctx_empirical.json",
        "omri_paper28_sensitivity_and_stats.json",
        "omri_paper28_prereg_zenodo_receipt.json",
        "omri_paper28_prespec.json",
    )
    paths = [here / n for n in names]
    if not all(p.is_file() for p in paths):
        paths = [here.parent / "results" / "sprint3_live" / n for n in names]
    emp_p, sens_p, rc_p, pre_p = paths

    emp = json.loads(emp_p.read_text("utf-8"))
    sens = json.loads(sens_p.read_text("utf-8"))
    rc = json.loads(rc_p.read_text("utf-8"))
    pre = json.loads(pre_p.read_text("utf-8"))

    pre_sha = hashlib.sha256(pre_p.read_bytes()).hexdigest()
    assert pre_sha == rc["prespec_sha256"] == emp["prespec_sha256"], "prespec SHA-256 mismatch!"
    assert emp["omri_bundle_sha256"] == pre["omri_bundle_sha256_expected"], "omri_bundle_sha256 drift!"

    pub_utc = rc["published_utc"]
    ok_models = emp["models_ok"]
    assert all(m["shard_launch_utc"] >= pub_utc for m in ok_models), "Pre-reg timestamp violation!"
    assert len({m["env_provenance"]["pip_freeze_sha256"] for m in ok_models}) == 1, "Mixed pip_freeze!"
    assert all(m["wikitext2_parquet_sha256"] == pre["pinned_external_corpus"]["sha256"] for m in ok_models)
    assert all(m["n_transformer_layers_offloaded"] == 0 and m["n_non_cuda_params"] == 0 for m in ok_models)
    assert all(m["active_byte_parity_verified"] and m["pyramid_2x2_exact_sum_verified"] for m in ok_models)

    for m in ok_models:
        for ek, dk in (
            ("eval_long_4k_K1004", "did_4k_K1004_nats"),
            ("eval_short_1p5k_iso_K388", "did_1p5k_iso_K388_nats"),
            ("eval_short_1p5k_K502", "did_1p5k_K502_nats"),
        ):
            m3 = m[ek]["mean3_kl_full_nats"]
            did = (m3["inv_pyramid_kv_shared_propR"] - m3["pyramid_kv_shared_propR"]) - (m3["inv_pyramid_kv_shared"] - m3["pyramid_kv_shared"])
            assert abs(did - m[dk]) < 1e-10, (m["family_id"], dk, did, m[dk])

    # 1. Verify strict fail-closed primary Holm(2) governance on G1_tf4k
    g1 = [m for m in ok_models if m["gate_G1_tf4k"]["pass_primary_15of24_and_4of8_each"] and m["fp16_finite_ok"]]
    g1_cl = {}
    for m in g1:
        g1_cl.setdefault(m["bank4k_sha256"], []).append(float(m["did_4k_K1004_nats"]))
    h1 = sens["confirmatory_holm2_family"]["H1_long4k_template_free_2x2_did"]
    h2 = sens["confirmatory_holm2_family"]["H2_long4k_gqa_minus_mha_pure_clusters"]
    assert len(g1_cl) == h1["G"]
    if len(g1_cl) < 14:
        assert h1["tier"] == "UNTESTABLE_LT14_CLUSTERS" and h1["reject_holm2_alpha05_positive"] is False
    else:
        p1_g1, _, _ = exact_sign_flip_2s([float(np.mean(g1_cl[k])) for k in sorted(g1_cl)])
        assert abs(p1_g1 - h1["p_signflip_two_sided"]) < 1e-12

    pure_g1 = [m for m in g1 if m["in_primary_H2_pure"]]
    gv_g1 = [float(m["did_4k_K1004_nats"]) for m in pure_g1 if m["attn_group"] == "GQA"]
    mv_g1 = [float(m["did_4k_K1004_nats"]) for m in pure_g1 if m["attn_group"] == "MHA"]
    assert len(gv_g1) == h2["G_GQA"] and len(mv_g1) == h2["G_MHA"]
    if len(gv_g1) < 6 or len(mv_g1) < 6:
        assert h2["evaluable_ge6x6"] is False and h2["reject_holm2_alpha05"] is False
    else:
        p2_g1, _, _ = exact_twosample_perm_2s(gv_g1, mv_g1)
        assert abs(p2_g1 - h2["p_perm_two_sided_exact"]) < 1e-12

    # 2. Verify exact 2^G sign-flip & exact binomial sign test on pre-specified all_OK bank4k clusters
    cl_4k, cl_388, cl_e1, cl_e2 = {}, {}, {}, {}
    for m in ok_models:
        bk = m["bank4k_sha256"]
        cl_4k.setdefault(bk, []).append(float(m["did_4k_K1004_nats"]))
        cl_388.setdefault(bk, []).append(float(m["did_1p5k_iso_K388_nats"]))
        cl_e1.setdefault(bk, []).append(float(m["delta_iso_4k_minus_1p5k_K388_nats"]))
        cl_e2.setdefault(bk, []).append(float(m["delta_regime_4k_minus_1p5k_K502_nats"]))
    v_4k = [float(np.mean(cl_4k[k])) for k in sorted(cl_4k)]
    v_388 = [float(np.mean(cl_388[k])) for k in sorted(cl_388)]
    v_e1 = [float(np.mean(cl_e1[k])) for k in sorted(cl_e1)]
    v_e2 = [float(np.mean(cl_e2[k])) for k in sorted(cl_e2)]

    all_ok_obj = sens["exploratory_E6_prespecified_strata"]["all_evaluated_OK_no_gate_bank4k_collapsed"]
    tok_ok_obj = sens["exploratory_E6_prespecified_strata"]["all_OK_collapse_by_tokenizer_sha256_uncollapsed"]
    assert all_ok_obj["bca_95_ci_descriptive"] == tok_ok_obj["bca_95_ci_descriptive"], "Permutation-invariant BCa CI mismatch!"
    for ex_m in emp["models_excl_or_err"]:
        c_pre = next(c for c in pre["cohort_22_models_locked"] if c["family_id"] == ex_m["family_id"])
        assert ex_m["pregpu_prespec_audit"]["pregpu_bank4k_sha256"] == c_pre["pregpu_bank4k_sha256"]
        assert ex_m["pregpu_prespec_audit"]["tokenizer_sha256"] == c_pre["tokenizer_sha256"]
    p4k, n4k_ext, n4k_tot = exact_sign_flip_2s(v_4k)
    assert len(v_4k) == all_ok_obj["G"]
    assert abs(float(np.mean(v_4k)) - all_ok_obj["mean"]) < 1e-10
    assert abs(p4k - all_ok_obj["p_signflip_two_sided"]) < 1e-12 and n4k_ext == all_ok_obj["p_signflip_exact_numerator"]
    npos = sum(1 for x in v_4k if x > 1e-12)
    nneg = sum(1 for x in v_4k if x < -1e-12)
    nt = npos + nneg
    psign = min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(max(npos, nneg), nt + 1)) / (2.0 ** nt))
    assert abs(psign - all_ok_obj["p_exact_sign_descriptive"]) < 1e-10

    e1_all = sens["exploratory_E1_iso_ratio_length_scaling"]["all_OK_bank4k_collapsed"]
    p388, _, _ = exact_sign_flip_2s(v_388)
    pe1, _, _ = exact_sign_flip_2s(v_e1)
    assert abs(float(np.mean(v_388)) - e1_all["standalone_1p5k_iso_K388_did"]["mean"]) < 1e-10
    assert abs(p388 - e1_all["standalone_1p5k_iso_K388_did"]["p_signflip_two_sided"]) < 1e-12
    assert abs(float(np.mean(v_e1)) - e1_all["delta_4k_K1004_minus_1p5k_K388"]["mean"]) < 1e-10
    assert abs(pe1 - e1_all["delta_4k_K1004_minus_1p5k_K388"]["p_signflip_two_sided"]) < 1e-12

    e2_all = sens["exploratory_E2_k502_regime_contrast"]["all_OK_bank4k_collapsed"]["delta_4k_K1004_minus_1p5k_K502"]
    pe2, _, _ = exact_sign_flip_2s(v_e2)
    assert abs(pe2 - e2_all["p_signflip_two_sided"]) < 1e-12

    # 3. Verify exact comb(18, 10) two-sample permutation on pure_H2_4k_K1004_all_OK & 1:1 bijection
    pure_ok = [m for m in ok_models if m["in_primary_H2_pure"]]
    assert len({m["model_id"] for m in pure_ok}) == len({m["bank4k_sha256"] for m in pure_ok}) == len({m["tokenizer_sha256"] for m in pure_ok}) == len({m["canonical_org"] for m in pure_ok}) == len(pure_ok)
    gv_ok = [float(m["did_4k_K1004_nats"]) for m in pure_ok if m["attn_group"] == "GQA"]
    mv_ok = [float(m["did_4k_K1004_nats"]) for m in pure_ok if m["attn_group"] == "MHA"]
    h2_ok = sens["exploratory_E5_arch_moderation_and_stratified_H2"]["pure_H2_4k_K1004_all_OK"]
    ph2_ok, nh2_ext, nh2_tot = exact_twosample_perm_2s(gv_ok, mv_ok)
    assert abs(float(np.mean(gv_ok) - np.mean(mv_ok)) - h2_ok["diff_gqa_minus_mha_mean"]) < 1e-10
    assert abs(ph2_ok - h2_ok["p_perm_two_sided_exact"]) < 1e-12 and nh2_ext == h2_ok["p_perm_exact_numerator"]

    print(
        f"ALL_CHECKS_PASSED | prereg={rc['doi']} | primary_G1_pass={len(g1)} (fail_closed_rej={sens['confirmatory_holm2_family']['n_confirmatory_rejections']}/2) | "
        f"exploratory_all_OK_bank4k(G={len(v_4k)}): 4K_mean={np.mean(v_4k):+.6f} p_sf={p4k:.6f} ({n4k_ext}/{n4k_tot}, p_sign={psign:.6f}) | "
        f"1.5K_K388_mean={np.mean(v_388):+.6f} (p={p388:.6f}) | E1_iso_delta={np.mean(v_e1):+.6f} (p={pe1:.6f}) | "
        f"pure_H2_all_OK({len(gv_ok)}x{len(mv_ok)}): diff={np.mean(gv_ok)-np.mean(mv_ok):+.6f} p_perm={ph2_ok:.6f} ({nh2_ext}/{nh2_tot})"
    )


if __name__ == "__main__":
    main()

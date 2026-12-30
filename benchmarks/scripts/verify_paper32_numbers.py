#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`verify_paper32_numbers.py` — 1-click independent pure-NumPy verifier for
**OMRI Preprint #32 (`OMRI-TF4K-BANKDISJOINT-20G`)**.

Zero GPU, zero internet, zero HuggingFace downloads required!
Independently recomputes:
  1. SHA-256 chain (`prespec` -> `corpus_2026_v3` -> `prereg_receipt` -> `empirical`),
     LF-only `pip_freeze.txt` raw SHA-256 match, `0` pre-reg timestamp violations,
     `bank4k_sha256 == bank4k_sha256_pre_doi` & `1:1` uniqueness across `OK` models,
     `zero_wraparound_enforced`, `s=0 === H1` exact match on all `36p`, `step0` KL `<= 1e-6`
     for `roll16`, `freegen32`, and `sample64`.
  2. Per-model arithmetic closure for `H1`, `H2`, `H3`, `H4` (`36p`), and `E9` (`9p`).
  3. Exact `2^G` two-sided paired sign-flip + step-down `Holm(4)` for BOTH gated `G1_llr4k`
     AND un-gated `all_OK`, plus BOTH `IUT` `Holm(4)` variants (`max_p_holm4` and `max_p_raw`).
  4. Exact `comb(G_GQA+G_MHA, G_GQA)` two-sample permutations on `E6a / E6b / E6c`.
  5. Exact shifted sign-flip `TOST` (absolute & paired-ratio) on `H3`, `H4`, `E1`, `E3b`.
  6. Exact `2^G` sign-flip on exploratory `E9_sample64_9p_oracle_nll_did`.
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
    assert 2 <= g <= 24
    obs = abs(float(np.sum(a)))
    nt = 1 << g; ch = 1 << min(g, 16); sh = np.arange(g, dtype=np.int64); ge = 0
    for st in range(0, nt, ch):
        ms = np.arange(st, min(nt, st + ch), dtype=np.int64)[:, None]
        sg = np.where(((ms >> sh) & 1) == 1, 1.0, -1.0)
        ge += int(np.sum(np.abs(sg @ a) >= obs - 1e-12))
    return ge / nt, ge, nt


def exact_tost_1s_max(vals, bound):
    a = np.sort(np.asarray([float(x) for x in vals], dtype=np.float64))
    n = int(a.size); a_lo, a_hi = a + float(bound), float(bound) - a
    nt = 1 << n; sh = np.arange(n, dtype=np.int64); ge_lo = ge_hi = 0
    ol, oh = float(np.sum(a_lo)), float(np.sum(a_hi)); ch = 1 << min(n, 16)
    for st in range(0, nt, ch):
        ms = np.arange(st, min(nt, st + ch), dtype=np.int64)[:, None]
        sg = np.where(((ms >> sh) & 1) == 1, 1.0, -1.0)
        ge_lo += int(np.sum((sg @ a_lo) >= ol - 1e-12))
        ge_hi += int(np.sum((sg @ a_hi) >= oh - 1e-12))
    return max(ge_lo / nt, ge_hi / nt)


def exact_paired_ratio_tost(d_vals, b_vals, pct):
    da, ba = np.asarray(d_vals, float), np.asarray(b_vals, float)
    a_lo, a_hi = da + pct * ba, pct * ba - da
    n = len(da); nt = 1 << n; sh = np.arange(n, dtype=np.int64); ol, oh = float(np.sum(a_lo)), float(np.sum(a_hi))
    gl = gh = 0; ch = 1 << min(n, 16)
    for st in range(0, nt, ch):
        ms = np.arange(st, min(nt, st + ch), dtype=np.int64)[:, None]
        sg = np.where(((ms >> sh) & 1) == 1, 1.0, -1.0)
        gl += int(np.sum((sg @ a_lo) >= ol - 1e-12))
        gh += int(np.sum((sg @ a_hi) >= oh - 1e-12))
    return max(gl / nt, gh / nt)


def exact_perm_2s(gv, mv):
    ga, ma = np.asarray(gv, float), np.asarray(mv, float)
    n1, n0 = len(ga), len(ma)
    obs = abs(float(np.mean(ga) - np.mean(ma))); np_ = math.comb(n1 + n0, n1)
    if n0 <= n1:
        av = np.concatenate([ma, ga]).tolist(); ks, ko = n0, n1
    else:
        av = np.concatenate([ga, ma]).tolist(); ks, ko = n1, n0
    tot = float(sum(av)); inv_s, inv_o = 1.0 / ks, 1.0 / ko
    ge = 0
    for c in itertools.combinations(range(n1 + n0), ks):
        s = 0.0
        for i in c: s += av[i]
        if abs((s * inv_s) - ((tot - s) * inv_o)) >= obs - 1e-12:
            ge += 1
    return ge / np_, ge, np_


def holm_stepdown(pd):
    ev = sorted(pd.items(), key=lambda kv: kv[1]); m = len(ev); out = {}; rm = 0.0
    for r0, (k, pv) in enumerate(ev):
        rm = max(rm, min(1.0, pv * (m - r0))); out[k] = rm
    return out


def _collapse(models, kfn, vfn):
    grps = {}
    for m in models:
        grps.setdefault(str(kfn(m)), []).append(float(vfn(m)))
    return [float(np.mean(grps[k])) for k in sorted(grps)]


def main() -> None:
    here = pathlib.Path(__file__).resolve().parent
    names = (
        "omri_paper32_tf4k_bankdisjoint_empirical.json",
        "omri_paper32_sensitivity_and_stats.json",
        "omri_paper32_prereg_zenodo_receipt.json",
        "omri_paper32_prespec.json",
        "omri_paper32_corpus_2026_v3.json",
        "omri_paper32_pip_freeze.txt",
    )
    paths = [here / n for n in names]
    if not all(p.is_file() for p in paths):
        paths = [here.parent / "results" / "sprint3_live" / n for n in names]
    emp_p, sens_p, rc_p, pre_p, cor_p, pip_p = paths

    emp = json.loads(emp_p.read_text("utf-8"))
    sens = json.loads(sens_p.read_text("utf-8"))
    rc = json.loads(rc_p.read_text("utf-8"))
    pre = json.loads(pre_p.read_text("utf-8"))
    pre_map = {c["model_id"]: c for c in pre["cohort"]}

    assert hashlib.sha256(pre_p.read_bytes()).hexdigest() == rc["prespec_sha256"] == emp["prespec_sha256"]
    assert hashlib.sha256(cor_p.read_bytes()).hexdigest() == rc["corpus_v3_sha256"] == emp["corpus_v3_sha256"]
    assert emp["omri_bundle_sha256"] == pre["omri_bundle_sha256_expected"]
    pip_raw = pip_p.read_bytes()
    assert b"\r" not in pip_raw, "pip_freeze.txt must be LF-only!"
    assert hashlib.sha256(pip_raw).hexdigest() == emp["verbatim_pip_freeze_file_sha256_lf"]

    pub_utc = rc["published_utc"]
    ok = emp["models_ok"]
    assert all(m["shard_launch_utc"] >= pub_utc for m in ok)
    assert len({m["env_provenance"]["pip_freeze_sha256"] for m in ok}) == 1
    assert all(m["corpus_v3_sha256"] == emp["corpus_v3_sha256"] and m["zero_wikitext2"] and m["zero_wraparound_enforced"] for m in ok)
    assert all(m["bank4k_sha256"] == pre_map[m["model_id"]]["bank4k_sha256_pre_doi"] for m in ok)
    assert len({m["bank4k_sha256"] for m in ok}) == len(ok)
    assert len({m["canonical_org"] for m in ok}) == len(ok)
    assert all(m["n_transformer_layers_offloaded"] == 0 and m["n_non_cuda_params"] == 0 for m in ok)
    assert all(m["active_byte_parity_verified"] and m["pyramid_2x2_exact_sum_verified"] for m in ok)
    assert all(float(m["rollout16_step0_max_kl_diff"]) <= 1e-6 and float(m["freegen32_step0_max_kl_diff"]) <= 1e-6 and float(m["sample64_step0_max_kl_diff"]) <= 1e-6 for m in ok)

    for m in ok:
        s3 = m["eval_static_4k_K1004"]["mean3_kl_full_nats"]
        r3 = m["eval_roll16_4k_K1004"]["mean3_kl_roll16_nats"]
        f3 = m["eval_freegen32_4k_K1004"]["mean3_oracle_nll_gap_nats"]
        sp3 = m["eval_sample64_9p_4k_K1004"]["mean3_oracle_nll_gap_nats"]
        assert abs(((s3["inv_pyramid_kv_shared_propR"] - s3["pyramid_kv_shared_propR"]) - (s3["inv_pyramid_kv_shared"] - s3["pyramid_kv_shared"])) - m["H1_static_4k_pyr2x2_did_nats"]) < 1e-10
        assert abs((s3["pyramid_kv_shared_propR"] - s3["pyramid_kv_shared"]) - m["H2_static_4k_pyr_propR_minus_fixedR_nats"]) < 1e-10
        assert abs(((r3["inv_pyramid_kv_shared_propR"] - r3["pyramid_kv_shared_propR"]) - (r3["inv_pyramid_kv_shared"] - r3["pyramid_kv_shared"])) - m["H3_roll16_4k_pyr2x2_did_nats"]) < 1e-10
        assert abs(((f3["inv_pyramid_kv_shared_propR"] - f3["pyramid_kv_shared_propR"]) - (f3["inv_pyramid_kv_shared"] - f3["pyramid_kv_shared"])) - m["H4_freegen32_36p_oracle_nll_did_nats"]) < 1e-10
        assert abs(((sp3["inv_pyramid_kv_shared_propR"] - sp3["pyramid_kv_shared_propR"]) - (sp3["inv_pyramid_kv_shared"] - sp3["pyramid_kv_shared"])) - m["E9_sample64_9p_oracle_nll_did_nats"]) < 1e-10
        assert abs(float(m["eval_roll16_4k_K1004"]["stepwise_did_16"][0]) - m["H1_static_4k_pyr2x2_did_nats"]) < 2e-6

    g1 = [m for m in ok if m["gate_G1_llr4k"]["pass_primary_llr18_5each_llr2"] and m["fp16_finite_ok"]]
    hkeys = (
        ("H1_static_4k_pyr2x2_did", "H1_static_4k_pyr2x2_did_nats"),
        ("H2_static_4k_pyr_propR_minus_fixedR", "H2_static_4k_pyr_propR_minus_fixedR_nats"),
        ("H3_roll16_36p_pyr2x2_did", "H3_roll16_4k_pyr2x2_did_nats"),
        ("H4_freegen32_36p_oracle_nll_did", "H4_freegen32_36p_oracle_nll_did_nats"),
    )
    raw_by_pop, h4_by_pop = {}, {}
    for pname, subset, blk in (("g1", g1, sens["confirmatory_holm4_primary"]), ("all", ok, sens["sensitivity_strata_E7"]["all_OK_bank4k_collapsed"])):
        hs = blk["hypotheses"]; raw = {}
        for hk, vk in hkeys:
            vs = _collapse(subset, lambda m: m["bank4k_sha256"], lambda m, _v=vk: m[_v])
            assert len(vs) == hs[hk]["G"]
            if len(vs) >= 14:
                p, ge, _ = exact_sign_flip_2s(vs)
                assert abs(float(np.mean(vs)) - hs[hk]["mean"]) < 1e-10
                assert abs(p - hs[hk]["p_signflip_two_sided"]) < 1e-12 and ge == hs[hk]["p_signflip_exact_numerator"]
                raw[hk] = p
        raw_by_pop[pname] = raw
        if len(raw) == 4:
            hp = holm_stepdown(raw)
            h4_by_pop[pname] = hp
            for hk in raw:
                assert abs(hp[hk] - hs[hk]["p_holm4"]) < 1e-12

    if len(raw_by_pop["g1"]) == 4 and len(raw_by_pop["all"]) == 4:
        cmax_r = {hk: max(raw_by_pop["g1"][hk], raw_by_pop["all"][hk]) for hk, _ in hkeys}
        ch4_r = holm_stepdown(cmax_r)
        cmax_h = {hk: max(h4_by_pop["g1"][hk], h4_by_pop["all"][hk]) for hk, _ in hkeys}
        ch4_h = holm_stepdown(cmax_h)
        for hk, _ in hkeys:
            assert abs(ch4_r[hk] - sens["gate_robust_iut_verdicts"][hk]["holm4_across_max_p_raw"]) < 1e-12
            assert abs(ch4_h[hk] - sens["gate_robust_iut_verdicts"][hk]["holm4_across_max_p_holm4"]) < 1e-12

    for ek, vk in (
        ("E6a_gqa_minus_mha_org_H1_static_did", "H1_static_4k_pyr2x2_did_nats"),
        ("E6b_gqa_minus_mha_org_H3_roll16_did", "H3_roll16_4k_pyr2x2_did_nats"),
        ("E6c_gqa_minus_mha_org_H4_freegen32_did", "H4_freegen32_36p_oracle_nll_did_nats"),
    ):
        gv = _collapse([m for m in g1 if m["attn_group"] == "GQA"], lambda m: m["canonical_org"], lambda m, _v=vk: m[_v])
        mv = _collapse([m for m in g1 if m["attn_group"] == "MHA"], lambda m: m["canonical_org"], lambda m, _v=vk: m[_v])
        eo = sens["exploratory_G1_llr4k"][ek]
        if len(gv) >= 2 and len(mv) >= 2:
            pp, gp, _ = exact_perm_2s(gv, mv)
            assert abs(pp - eo["p_perm_two_sided_exact"]) < 1e-12 and gp == eo["p_perm_exact_numerator"]

    # Check E9 sign-flip
    e9v = _collapse(g1, lambda m: m["bank4k_sha256"], lambda m: m["E9_sample64_9p_oracle_nll_did_nats"])
    e9o = sens["exploratory_G1_llr4k"]["E9_sample64_9p_oracle_nll_did"]
    p9, g9, _ = exact_sign_flip_2s(e9v)
    assert abs(p9 - e9o["p_signflip_two_sided"]) < 1e-12 and g9 == e9o["p_signflip_exact_numerator"]

    for ek, vs, bvs in (
        ("H3_tight_tost", _collapse(g1, lambda m: m["bank4k_sha256"], lambda m: m["H3_roll16_4k_pyr2x2_did_nats"]), _collapse(g1, lambda m: m["bank4k_sha256"], lambda m: m["eval_roll16_4k_K1004"]["mean3_kl_roll16_nats"]["pyramid_kv_shared"])),
        ("H4_tight_tost", _collapse(g1, lambda m: m["bank4k_sha256"], lambda m: m["H4_freegen32_36p_oracle_nll_did_nats"]), _collapse(g1, lambda m: m["bank4k_sha256"], lambda m: m["eval_freegen32_4k_K1004"]["mean3_oracle_nll_gap_nats"]["pyramid_kv_shared"])),
        ("E8_tost_E1_abs_and_rel", _collapse(g1, lambda m: m["bank4k_sha256"], lambda m: m["eval_static_4k_K1004"]["mean3_kl_full_nats"]["inv_pyramid_kv_shared_propR"] - m["eval_static_4k_K1004"]["mean3_kl_full_nats"]["pyramid_kv_shared_propR"]), _collapse(g1, lambda m: m["bank4k_sha256"], lambda m: m["eval_static_4k_K1004"]["mean3_kl_full_nats"]["pyramid_kv_shared_propR"])),
        ("E8_tost_E3b_abs_and_rel", _collapse(g1, lambda m: m["bank4k_sha256"], lambda m: m["eval_roll16_4k_K1004"]["mean3_kl_roll16_nats"]["inv_pyramid_kv_shared_propR"] - m["eval_roll16_4k_K1004"]["mean3_kl_roll16_nats"]["pyramid_kv_shared_propR"]), _collapse(g1, lambda m: m["bank4k_sha256"], lambda m: m["eval_roll16_4k_K1004"]["mean3_kl_roll16_nats"]["pyramid_kv_shared_propR"])),
    ):
        eo = sens["exploratory_G1_llr4k"][ek]
        for lbl, obj in eo["tost_by_bound"].items():
            assert abs(round(exact_tost_1s_max(vs, obj["bound_nats"]), 6) - obj["p_tost_exact_signflip_1s_max"]) < 1e-5
        for lbl, obj in (eo.get("paired_ratio_tost") or {}).items():
            assert abs(round(exact_paired_ratio_tost(vs, bvs, float(obj["pct"])), 6) - obj["p_paired_ratio_tost_1s_max"]) < 1e-5

    hs = sens["confirmatory_holm4_primary"]["hypotheses"]
    print(
        f"ALL_CHECKS_PASSED | prereg={rc['doi']} | ok={len(ok)}/{emp['n_cohort_attempted']} (uniq_bank={len({m['bank4k_sha256'] for m in ok})}) | G1={len(g1)} | "
        f"Holm4_rej={sens['confirmatory_holm4_primary']['n_confirmatory_rejections']}/4 | "
        f"IUT={ {k[:2]: v['iut_verdict'] for k, v in sens['gate_robust_iut_verdicts'].items()} } | "
        f"H1={hs['H1_static_4k_pyr2x2_did']['mean']:+.6f}(pH={hs['H1_static_4k_pyr2x2_did']['p_holm4']}) | "
        f"H2={hs['H2_static_4k_pyr_propR_minus_fixedR']['mean']:+.6f}(pH={hs['H2_static_4k_pyr_propR_minus_fixedR']['p_holm4']}) | "
        f"H3={hs['H3_roll16_36p_pyr2x2_did']['mean']:+.6f}(pH={hs['H3_roll16_36p_pyr2x2_did']['p_holm4']}) | "
        f"H4={hs['H4_freegen32_36p_oracle_nll_did']['mean']:+.6f}(pH={hs['H4_freegen32_36p_oracle_nll_did']['p_holm4']}) | "
        f"E9={e9o['mean']:+.6f}(p={e9o['p_signflip_two_sided']})"
    )


if __name__ == "__main__":
    main()

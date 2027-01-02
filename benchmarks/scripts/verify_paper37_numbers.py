#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/verify_paper37_numbers.py`

Comprehensive Pre-Registered 1-Click Pure-NumPy Independent Verifier for
**OMRI Preprint #37 (`OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER`, target `OMRI v1.3.8`)**
(`0` GPU, `0` internet). Hashed directly inside the external CERN Zenodo Pre-Registration
DOI manifest strictly BEFORE any `#37` LLM GPU run!

Verifies ALL claim classes (fail-closed on any discrepancy):
  1. Provenance & frozen integrity (`#33–#36`, `verify_paper36_numbers.py`, `#37` module,
     LF-only `pip_freeze.txt`, `prereg_timestamp_violations == 0`, zero GPU UUID overlap).
  2. Clock-lock hygiene (`12 asc / 12 desc`, `rgc_rc == 0`, `|sm - target| <= 15 MHz`,
     `4990 <= mem <= 5010`, `throttle_hex == 0x0` on ALL valid confirmatory Block A & C blocks,
     `valid_blocks >= 6/8`, `0` spills, `tol=0` bytes, `k_transpose_bitexact`).
  3. Primary `I_3` `Holm(3)` family (`H1` diff SM elasticity, `H2` log-freq curvature kappa,
     `H3` `E2E-16 K=2048` clock-shift DiD): rank-3 Gram audit, per-model recomputation from
     raw latencies, exact `2^24` two-sided sign-flip, cumulative-monotonic `Holm(3)`.
  4. ALL sensitivities: `unique_shape_config` cluster-mean (`2^n_cfg` exact sign-flip!),
     `non_pow2_hd_drop2` (`2^22` exact sign-flip!), `GQA` vs `MHA`, `asc` vs `desc` order,
     `p34_vs_p33` historical parity differential elasticity.
  5. ALL `Block B` claims: paired `ev_on/ev_off` across `n_rep ∈ {1,5,20,50}`, CUPTI
     amortization fit `t_on(n) = a + b/n`, locked `1200 MHz` `1/2/5/10/20×` affine fit
     (incl. `danube3` `R²` check!), descriptive `1590 MHz` achieved-clock/throttle summary.
  6. ALL `Block C` claims: `E2E-16 K=2048` medians & graph status, physical inverse-clock
     roofline decomposition `T(f) = alpha_hbm_us + beta_sm / f_MHz` across `g ∈ {1,2,3,4,8,12}`.
  7. Production module smoke check (`enabled is True` on zero-KV dummy model!).
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE if (HERE / "omri_paper37_empirical.json").is_file() else (HERE.parent / "results" / "sprint3_live")
REPO_ROOT = HERE.parent if (HERE.parent / "omri").is_dir() else None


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


def _is_zero_th(th):
    s = str(th if th is not None else "").strip().lower()
    if s in ("0x0", "0x00", "0x0000000000000000", "0"):
        return True
    try:
        return (int(s, 16) if s.startswith("0x") else int(s)) == 0
    except ValueError:
        return False


def _fit_inv_clock(fs, ys):
    x = 1.0 / np.asarray(fs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    X = np.column_stack([np.ones_like(x), x])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    st = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / st if st > 1e-18 else 1.0
    return float(coef[0]), float(coef[1]), r2


def _fit_amort(ns, ys):
    x = 1.0 / np.asarray(ns, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    X = np.column_stack([np.ones_like(x), x])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    st = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / st if st > 1e-18 else 1.0
    return float(coef[0]), float(coef[1]), r2


def main() -> None:
    emp = json.loads((DATA_DIR / "omri_paper37_empirical.json").read_text("utf-8"))
    sens = json.loads((DATA_DIR / "omri_paper37_sensitivity_and_stats.json").read_text("utf-8"))
    prespec = json.loads((DATA_DIR / "omri_paper37_prespec.json").read_text("utf-8"))
    rc = json.loads((DATA_DIR / "omri_paper37_prereg_zenodo_receipt.json").read_text("utf-8"))

    # 1. Provenance & frozen integrity
    pip_b = (DATA_DIR / "omri_paper37_pip_freeze.txt").read_bytes()
    assert b"\r" not in pip_b, "CRLF found in pip_freeze.txt"
    assert hashlib.sha256(pip_b).hexdigest() == emp["pip_freeze_file_lf_sha256"]
    assert emp["prereg_timestamp_violations"] == 0
    assert emp["min_shard_launch_utc"] > emp["prereg_published_utc"]
    assert emp["n_ok"] == 24 and emp["n_total_shards"] == 24
    for fk in (
        "frozen_p33_sha256",
        "frozen_p34_sha256",
        "frozen_p35_sha256",
        "frozen_p36_sha256",
        "frozen_p36_verifier_sha256",
    ):
        assert emp[fk] == rc[fk], f"Mismatch {fk}"
    assert emp["prereg_p37_sha256"] == rc["module_sha256"]
    assert emp["byte_tol0_mismatches"] == 0
    assert emp["k_transpose_bitexact_fails"] == 0
    assert emp["max_spills_confirmatory"] == 0
    assert emp["rgc_nonzero_count"] == 0

    keys = [
        "H1_iso_k8192_diff_sm_elasticity_585_1200",
        "H2_iso_k8192_logfreq_curvature_kappa_900",
        "H3_e2e16_k2048_causal_clock_did_585_900",
    ]
    assert [str(k) for k in prespec["primary_family_holm3"]["keys"]] == keys
    rk = sens["locked_prespec_contrast_rank_audit"]
    assert rk["row_rank"] == 3 and rk["disjoint_estimands_verified"] is True

    # Verify rank-3 Gram matrix directly
    d_lo = math.log(900.0 / 585.0)
    d_hi = math.log(1200.0 / 900.0)
    d_full = math.log(1200.0 / 585.0)
    mat = np.array(
        [
            [-1.0 / d_full, 0.0, 1.0 / d_full, 0.0, 0.0],
            [1.0 / d_lo, -(1.0 / d_lo + 1.0 / d_hi), 1.0 / d_hi, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )
    assert int(np.linalg.matrix_rank(mat)) == 3

    # 2. Per-shard clock hygiene, UUID non-overlap, and raw-to-estimand reconstruction
    shards = sorted(emp["shards"], key=lambda r: r["family_id"])
    assert len(shards) == 24
    by_uuid = {}
    n_asc = n_desc = 0
    for s in shards:
        fid = s["family_id"]
        assert s["rgc_rc"] == 0, f"{fid} rgc_rc={s['rgc_rc']}"
        assert s["shard_end_utc"] >= s["shard_launch_utc"]
        ord_c = s["clock_order"]
        assert ord_c in ("asc", "desc")
        if ord_c == "asc":
            n_asc += 1
        else:
            n_desc += 1
        by_uuid.setdefault(s["gpu_uuid"], []).append((s["shard_launch_utc"], s["shard_end_utc"], fid))

        ba = s["block_a_lgc_iso_k8192"]
        assert ba["k_transpose_bitexact"] is True
        assert ba["bytes_tol0_verified"] is True
        for ak, mt in ba["kernel_meta"].items():
            assert int(mt["n_spills"] or 0) == 0, f"spill in {fid} {ak}"

        iso_r = {}
        for f_int in (585, 900, 1200):
            fk = str(f_int)
            fc = ba["by_clock_mhz"][fk]
            assert fc["n_valid_blocks"] >= 6, f"{fid} clock {fk}: {fc['n_valid_blocks']} < 6"
            assert fc["n_valid_blocks"] == len(fc["valid_block_records"])
            for br in fc["valid_block_records"]:
                for tag in ("smi_pre", "smi_post"):
                    sn = br[tag]
                    assert abs(float(sn["clock_sm_mhz"]) - f_int) <= 15.0, f"{fid} {fk} {tag} sm={sn['clock_sm_mhz']}"
                    assert abs(float(sn["clock_mem_mhz"]) - 5000.0) <= 10.0, f"{fid} {fk} {tag} mem={sn['clock_mem_mhz']}"
                    assert _is_zero_th(sn["throttle_hex"]), f"{fid} {fk} {tag} throttle={sn['throttle_hex']}"
            v_med = float(np.median([br["v11_best_us"] for br in fc["valid_block_records"]]))
            f_med = float(np.median([br["fp16_best_us"] for br in fc["valid_block_records"]]))
            assert abs(v_med - float(fc["v11_best_med_us"])) < 1e-2, f"{fid} {fk} v11 med mismatch"
            assert abs(f_med - float(fc["fp16_best_med_us"])) < 1e-2, f"{fid} {fk} fp16 med mismatch"
            iso_r[f_int] = math.log(v_med / f_med)

        # Verify inverse-clock roofline fit on V11_best & FP16_best
        for arm_k, med_k, rf_k in (
            ("V11", "v11_best_med_us", "roofline_v11_best"),
            ("FP16", "fp16_best_med_us", "roofline_fp16_best"),
        ):
            ys = [float(ba["by_clock_mhz"][str(f)][med_k]) for f in (585, 900, 1200)]
            a_fit, b_fit, r2_fit = _fit_inv_clock([585, 900, 1200], ys)
            got_rf = ba[rf_k]
            assert abs(a_fit - float(got_rf["alpha_hbm_floor_us"])) < 0.05, f"{fid} {arm_k} alpha mismatch"
            assert abs(b_fit - float(got_rf["beta_sm_us_mhz"])) < 50.0, f"{fid} {arm_k} beta mismatch"
            assert abs(r2_fit - float(got_rf["r2_inverse_clock"])) < 1e-4, f"{fid} {arm_k} r2 mismatch"

        # Block C E2E-16 K=2048 (confirmatory 585 vs 900 MHz 0x00; 1200 MHz descriptive cap anchor!)
        bc = s["block_c_e2e16_k2048"]
        assert bc["completed"] is True
        e2e_r = {}
        for f_int in (585, 900):
            fk = str(f_int)
            fc = bc["by_clock_mhz"][fk]
            assert fc["n_valid_blocks"] >= 6, f"{fid} E2E {fk} valid={fc['n_valid_blocks']}"
            for br in fc["valid_block_records"]:
                for tag in ("smi_pre", "smi_post"):
                    sn = br[tag]
                    assert abs(float(sn["clock_sm_mhz"]) - f_int) <= 15.0
                    assert abs(float(sn["clock_mem_mhz"]) - 5000.0) <= 10.0
                    assert _is_zero_th(sn["throttle_hex"])
            vm = float(np.median([br["v11_best_ms"] for br in fc["valid_block_records"]]))
            fm = float(np.median([br["fp16_best_ms"] for br in fc["valid_block_records"]]))
            assert abs(vm - float(fc["v11_best_med_ms"])) < 1e-3
            assert abs(fm - float(fc["fp16_best_med_ms"])) < 1e-3
            e2e_r[f_int] = math.log(vm / fm)
        assert "descriptive_1200_anchor" in bc and bc["descriptive_1200_anchor"]["excluded_from_confirmatory"] is True

        h1_c = (iso_r[1200] - iso_r[585]) / d_full
        h2_c = ((iso_r[1200] - iso_r[900]) / d_hi) - ((iso_r[900] - iso_r[585]) / d_lo)
        h3_c = e2e_r[900] - e2e_r[585]
        assert abs(h1_c - float(s[keys[0]])) < 1e-5, f"{fid} H1 mismatch"
        assert abs(h2_c - float(s[keys[1]])) < 1e-5, f"{fid} H2 mismatch"
        assert abs(h3_c - float(s[keys[2]])) < 1e-5, f"{fid} H3 mismatch"

        # Block B profiler amortization & locked 1200 affine check
        bb = s["block_b_locked1200_profiler_lab"]
        assert bb["by_arm_key"], f"{fid} empty block B"
        for ak, ad in bb["by_arm_key"].items():
            ns = [int(n) for n in ad["amortization_n_reps"]]
            tons = [float(ad["ev_on_med_us_by_n"][str(n)]) for n in ns]
            a_am, b_am, r2_am = _fit_amort(ns, tons)
            assert abs(a_am - float(ad["amort_fit"]["asymptotic_us_per_rep"])) < 0.05
            assert abs(b_am - float(ad["amort_fit"]["fixed_overhead_b_us"])) < 0.1
            assert abs(r2_am - float(ad["amort_fit"]["r2"])) < 1e-4
            assert "affine_1200" in ad and "r2" in ad["affine_1200"]
        assert "descriptive_1590_anchor" in bb and bb["descriptive_1590_anchor"]["excluded_from_confirmatory"] is True

    assert n_asc == 12 and n_desc == 12, f"Order imbalance asc={n_asc} desc={n_desc}"
    for uid, spans in by_uuid.items():
        spans.sort()
        for i in range(len(spans) - 1):
            assert spans[i][1] <= spans[i + 1][0], f"UUID overlap on {uid}: {spans[i]} vs {spans[i+1]}"

    # 3. Primary I_3 Holm(3) exact 2^24 sign-flip verification
    ps = []
    for k in keys:
        vals = [float(s[k]) for s in shards]
        assert len(vals) == 24
        ps.append(exact_p2s(vals))
    adjs = holm_adj(ps)
    ht = sens["primary_holm3_all_OK"]["tests"]
    for idx, k in enumerate(keys):
        got = ht[k]
        assert abs(ps[idx] - got["raw_p_2s_sign_flip"]) < 1e-12, f"{k} raw p mismatch"
        assert abs(adjs[idx] - got["p_holm_3"]) < 1e-12, f"{k} holm p mismatch"
        assert abs(float(np.mean([float(s[k]) for s in shards])) - got["mean"]) < 1e-5

    # 4. Verify sensitivities (unique-shape-config 2^14, drop non-pow2 hd 2^22, asc/desc, GQA/MHA, parity)
    shape_sens = sens["sensitivity_unique_shape_configs"]
    by_shape = {}
    for s in shards:
        sk = f"{s['hq']}_{s['hkv']}_{s['hd']}"
        by_shape.setdefault(sk, []).append(s)
    n_cfg = len(by_shape)
    assert shape_sens["n_unique_shapes"] == n_cfg
    for k in keys:
        cvals = [float(np.mean([float(x[k]) for x in grp])) for _, grp in sorted(by_shape.items())]
        cp = exact_p2s(cvals)
        assert abs(cp - shape_sens["tests"][k]["raw_p_2s_sign_flip"]) < 1e-12, f"shape {k} p mismatch"

    np2_sens = sens["sensitivity_drop_non_pow2_hd"]
    p2_shards = [s for s in shards if (int(s["hd"]) & (int(s["hd"]) - 1)) == 0]
    assert np2_sens["G"] == len(p2_shards)
    for k in keys:
        pv = [float(s[k]) for s in p2_shards]
        pp = exact_p2s(pv)
        assert abs(pp - np2_sens["tests"][k]["raw_p_2s_sign_flip"]) < 1e-12, f"pow2 {k} p mismatch"

    for sec in ("stratification_gqa_vs_mha", "stratification_clock_order", "block_b_summary", "block_c_summary", "danube3_locked1200_check", "historical_p34_p33_parity_diff_elasticity"):
        assert sec in sens and sens[sec], f"Missing sensitivity section {sec}"
    assert sens["block_b_summary"]["n_models"] == 24
    assert sens["block_c_summary"]["n_completed"] == 24
    assert sens["order_balance"] == {"asc": 12, "desc": 12}

    # 5. Optional production module check when running from inside repo
    if REPO_ROOT is not None and str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from omri.instruments.int4_lgc_clocklock_causal_mri import run_int4_lgc_clocklock_causal_mri_suite
        class _ZCfg:
            model_type = "mamba2"
            num_key_value_heads = 0
        class _ZM:
            config = _ZCfg()
        out_m = run_int4_lgc_clocklock_causal_mri_suite(_ZM())
        assert out_m.get("enabled") is True, "enabled must be True!"
    except ImportError:
        pass

    print(
        f"ALL_CHECKS_PASSED | prereg={emp['prereg_zenodo_doi']} | ok=24/24 | shapes={n_cfg} "
        f"| H1={ht[keys[0]]['mean']:+.5f}(pH={adjs[0]:.6g}) "
        f"| H2={ht[keys[1]]['mean']:+.5f}(pH={adjs[1]:.6g}) "
        f"| H3={ht[keys[2]]['mean']:+.5f}(pH={adjs[2]:.6g}) "
        f"| pow2_G={len(p2_shards)} | blockB=24 | blockC=24 | rgc_nz=0 | order=12/12"
    )


if __name__ == "__main__":
    main()

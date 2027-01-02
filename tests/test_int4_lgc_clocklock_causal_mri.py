# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import math
import pathlib
import tempfile
import unittest

from omri.instruments.int4_lgc_clocklock_causal_mri import (
    CONFIRMATORY_CLOCKS_MHZ,
    FROZEN_P33_MODULE_SHA256,
    FROZEN_P34_MODULE_SHA256,
    FROZEN_P35_MODULE_SHA256,
    FROZEN_P36_MODULE_SHA256,
    FROZEN_P36_VERIFIER_SHA256,
    LGC_CLOCKLOCK_HOLM3_KEYS,
    assign_counterbalanced_clock_orders,
    audit_custom_lgc_clocklock_jsonl,
    compute_clocklock_estimands,
    compute_theoretical_arithmetic_intensity_int4_vs_fp16,
    fit_inverse_clock_roofline,
    fit_profiler_amortization_curve,
    run_int4_lgc_clocklock_causal_mri_suite,
    validate_clock_lock_snapshot,
    verify_lgc_clocklock_holm3_contrast_matrix_rank,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestInt4LgcClocklockCausalMRI(unittest.TestCase):
    def test_01_all_five_frozen_shas_untouched(self) -> None:
        checks = {
            "omri/instruments/ragged_int4_splitk_mri.py": FROZEN_P33_MODULE_SHA256,
            "omri/instruments/int4_gqa_fused_decode_mri.py": FROZEN_P34_MODULE_SHA256,
            "omri/instruments/int4_gqa_warpsweep_orderctrl_mri.py": FROZEN_P35_MODULE_SHA256,
            "omri/instruments/int4_tilen_splitk_g2rev_mri.py": FROZEN_P36_MODULE_SHA256,
            "scripts/verify_paper36_numbers.py": FROZEN_P36_VERIFIER_SHA256,
        }
        for rel, exp in checks.items():
            got = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(got, exp, f"Frozen SHA changed for {rel}")

    def test_02_rank3_noncollinear_estimands_and_curvature(self) -> None:
        rk = verify_lgc_clocklock_holm3_contrast_matrix_rank()
        self.assertEqual(rk["row_rank"], 3)
        self.assertTrue(rk["disjoint_estimands_verified"])
        self.assertGreater(rk["iso_sub_gram_det"], 0.1)
        self.assertEqual(rk["keys"], list(LGC_CLOCKLOCK_HOLM3_KEYS))
        # Exact power-law r(f) = -0.5 * ln(f/585) => H1 == -0.5, curvature H2 == 0.0
        iso = {f: -0.5 * math.log(f / 585.0) for f in CONFIRMATORY_CLOCKS_MHZ}
        e2e = {585: 0.10, 900: -0.05}
        est = compute_clocklock_estimands(iso, e2e)
        self.assertAlmostEqual(est[LGC_CLOCKLOCK_HOLM3_KEYS[0]], -0.5, places=7)
        self.assertAlmostEqual(est[LGC_CLOCKLOCK_HOLM3_KEYS[1]], 0.0, places=7)
        self.assertAlmostEqual(est[LGC_CLOCKLOCK_HOLM3_KEYS[2]], -0.15, places=7)
        # Bowed curve (g=2 pilot-like): curvature non-zero
        iso_bow = {585: math.log(1.0249), 900: math.log(0.8410), 1200: math.log(0.6836)}
        eb = compute_clocklock_estimands(iso_bow)
        self.assertLess(eb[LGC_CLOCKLOCK_HOLM3_KEYS[0]], -0.5)
        self.assertLess(eb[LGC_CLOCKLOCK_HOLM3_KEYS[1]], 0.0)

    def test_03_clock_lock_gate_and_counterbalance(self) -> None:
        ok_s = {"clock_sm_mhz": 1200.0, "clock_mem_mhz": 5000.0, "throttle_hex": "0x0000000000000000"}
        self.assertTrue(validate_clock_lock_snapshot(ok_s, 1200)["valid"])
        bad_th = {"clock_sm_mhz": 1395.0, "clock_mem_mhz": 5000.0, "throttle_hex": "0x0000000000000004"}
        self.assertFalse(validate_clock_lock_snapshot(bad_th, 1590)["valid"])
        bad_dr = {"clock_sm_mhz": 1170.0, "clock_mem_mhz": 5000.0, "throttle_hex": "0x0"}
        self.assertFalse(validate_clock_lock_snapshot(bad_dr, 1200)["valid"])
        bad_mem = {"clock_sm_mhz": 900.0, "clock_mem_mhz": 405.0, "throttle_hex": "0x0"}
        self.assertFalse(validate_clock_lock_snapshot(bad_mem, 900)["valid"])
        cohort = [
            {"family_id": f"m{i}", "attn_group": ("MHA" if i < 8 else "GQA"), "hq": 16, "hkv": (16 if i < 8 else 4), "hd": 128}
            for i in range(24)
        ]
        orders = assign_counterbalanced_clock_orders(cohort)
        self.assertEqual(sum(1 for v in orders.values() if v == "asc"), 12)
        self.assertEqual(sum(1 for v in orders.values() if v == "desc"), 12)

    def test_04_inverse_clock_roofline_and_profiler_amortization(self) -> None:
        # Exact T(f) = 40 + 60000 / f_MHz
        fs = [585, 900, 1200]
        ys = [40.0 + 60000.0 / f for f in fs]
        rf = fit_inverse_clock_roofline(fs, ys)
        self.assertAlmostEqual(rf["alpha_hbm_floor_us"], 40.0, places=3)
        self.assertAlmostEqual(rf["beta_sm_us_mhz"], 60000.0, places=1)
        self.assertAlmostEqual(rf["r2_inverse_clock"], 1.0, places=6)
        self.assertAlmostEqual(rf["raw_cmp_fraction_at_1200"], 50.0 / 90.0, places=5)
        # Exact CUPTI overhead t_on(n) = 100 + 300 / n, t_off = 100
        ns = [1, 5, 20, 50]
        tons = [100.0 + 300.0 / n for n in ns]
        toffs = [100.0] * 4
        am = fit_profiler_amortization_curve(ns, tons, toffs)
        self.assertAlmostEqual(am["asymptotic_us_per_rep"], 100.0, places=3)
        self.assertAlmostEqual(am["fixed_overhead_b_us"], 300.0, places=3)
        self.assertAlmostEqual(am["r2"], 1.0, places=6)
        self.assertAlmostEqual(am["delta_fixed_overhead_us"], 300.0, places=3)
        ai = compute_theoretical_arithmetic_intensity_int4_vs_fp16(4, 128)
        self.assertGreater(ai["ai_ratio_int4_over_fp16"], 3.5)

    def test_05_jsonl_auditor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "p37.jsonl"
            good = {"n_spills": 0, "rgc_rc": 0, "target_sm_mhz": 900, "clock_sm_mhz": 900, "clock_mem_mhz": 5000, "throttle_hex": "0x0", "valid_blocks": 8}
            jp.write_text(json.dumps(good) + "\n", encoding="utf-8")
            self.assertTrue(audit_custom_lgc_clocklock_jsonl(jp)["passed"])
            bad = {**good, "throttle_hex": "0x4"}
            jp.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            self.assertFalse(audit_custom_lgc_clocklock_jsonl(jp)["passed"])
            bad2 = {**good, "rgc_rc": 1}
            jp.write_text(json.dumps(bad2) + "\n", encoding="utf-8")
            self.assertFalse(audit_custom_lgc_clocklock_jsonl(jp)["passed"])

    def test_06_suite_enabled_true_day1_zero_kv_and_kv_attention(self) -> None:
        class _ZCfg:
            model_type = "mamba2"
            num_key_value_heads = 0

        class _ZM:
            config = _ZCfg()

        class _KCfg:
            model_type = "llama"
            num_attention_heads = 16
            num_key_value_heads = 8
            head_dim = 128

        class _KM:
            config = _KCfg()

        rz = run_int4_lgc_clocklock_causal_mri_suite(_ZM())
        self.assertIs(rz["enabled"], True)
        self.assertEqual(rz["model_kind"], "zero_kv_control")
        self.assertTrue(rz["conservation_verified"])
        rk = run_int4_lgc_clocklock_causal_mri_suite(_KM())
        self.assertIs(rk["enabled"], True)
        self.assertEqual(rk["model_kind"], "kv_attention")
        self.assertIn("arithmetic_intensity", rk)


if __name__ == "__main__":
    unittest.main()

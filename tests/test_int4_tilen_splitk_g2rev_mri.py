# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import math
import pathlib
import tempfile
import unittest

from omri.instruments.int4_tilen_splitk_g2rev_mri import (
    FROZEN_P33_MODULE_SHA256,
    FROZEN_P34_MODULE_SHA256,
    FROZEN_P35_MODULE_SHA256,
    TILEN_SPLITK_HOLM3_KEYS,
    audit_custom_tilen_splitk_g2rev_jsonl,
    cfg_key,
    compute_matched_factor_log_contrast,
    fit_affine_replay_curve,
    make_randomized_block_split,
    parse_cfg_key,
    run_int4_tilen_splitk_g2rev_mri_suite,
    select_grid_best_heldout,
    summarize_leaf_cuda_profiler_events,
    verify_tilen_splitk_holm3_contrast_matrix_rank,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestInt4TilenSplitkG2revMRI(unittest.TestCase):
    def test_01_frozen_p33_p34_p35_shas_untouched(self) -> None:
        p33 = REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
        p34 = REPO_ROOT / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"
        p35 = REPO_ROOT / "omri" / "instruments" / "int4_gqa_warpsweep_orderctrl_mri.py"
        self.assertEqual(hashlib.sha256(p33.read_bytes()).hexdigest(), FROZEN_P33_MODULE_SHA256)
        self.assertEqual(hashlib.sha256(p34.read_bytes()).hexdigest(), FROZEN_P34_MODULE_SHA256)
        self.assertEqual(hashlib.sha256(p35.read_bytes()).hexdigest(), FROZEN_P35_MODULE_SHA256)

    def test_02_rank3_and_cfg_key_roundtrip(self) -> None:
        rk = verify_tilen_splitk_holm3_contrast_matrix_rank()
        self.assertEqual(rk["row_rank"], 3)
        self.assertEqual(rk["keys"], list(TILEN_SPLITK_HOLM3_KEYS))
        self.assertEqual(parse_cfg_key(cfg_key(16, 32, 4)), (16, 32, 4))

    def test_03_heldout_grid_selection_tiebreak_and_disjointness(self) -> None:
        sel, ev = make_randomized_block_split(16, seed=20270636)
        self.assertEqual(len(sel), 8)
        self.assertEqual(len(ev), 8)
        self.assertEqual(set(sel) & set(ev), set())
        cfgs = ["tn16_s16_nw2", "tn16_s32_nw2", "tn32_s16_nw2"]
        lat = {c: [1.0] * 16 for c in cfgs}
        # Tie broken by lower n_regs first, then (TN, S, nw)
        out = select_grid_best_heldout(lat, sel, ev, cfgs, n_regs_by_cfg={"tn16_s16_nw2": 180, "tn16_s32_nw2": 120, "tn32_s16_nw2": 120})
        self.assertEqual(out["best_cfg"], "tn16_s32_nw2")
        self.assertTrue(out["tie_break_applied"])
        # Disjoint scoring prevents select optimism leak
        lat2 = {
            "tn16_s16_nw2": [0.5 if i in sel else 9.0 for i in range(16)],
            "tn32_s16_nw2": [2.0 if i in sel else 0.5 for i in range(16)],
        }
        out2 = select_grid_best_heldout(lat2, sel, ev, ["tn16_s16_nw2", "tn32_s16_nw2"])
        self.assertEqual(out2["best_cfg"], "tn16_s16_nw2")
        self.assertEqual(out2["eval_median"], 9.0)

    def test_04_matched_factor_contrast_and_undefined_guard(self) -> None:
        sel, ev = make_randomized_block_split(16, seed=20270636)
        v11 = {"tn16_s16_nw2": [1.0] * 16, "tn32_s16_nw2": [2.0] * 16, "tn16_s32_nw2": [2.0] * 16, "tn32_s32_nw2": [4.0] * 16}
        fp16 = {"tn16_s16_nw2": [2.0] * 16, "tn32_s16_nw2": [2.0] * 16, "tn16_s32_nw2": [4.0] * 16, "tn32_s32_nw2": [4.0] * 16}
        ct_tn = compute_matched_factor_log_contrast(v11, fp16, ev, list(v11.keys()), factor="tile_n")
        self.assertTrue(ct_tn["defined"])
        self.assertAlmostEqual(ct_tn["v11_mean_log"], math.log(0.5), places=6)
        self.assertAlmostEqual(ct_tn["fp16_mean_log"], 0.0, places=6)
        self.assertAlmostEqual(ct_tn["pooled_mean_log"], 0.5 * math.log(0.5), places=6)
        ct_s = compute_matched_factor_log_contrast(v11, fp16, ev, list(v11.keys()), factor="S")
        self.assertTrue(ct_s["defined"])
        self.assertAlmostEqual(ct_s["pooled_mean_log"], math.log(0.5), places=6)
        # Missing TN=32 returns defined=False instead of fabricating 0.0
        ct_un = compute_matched_factor_log_contrast(v11, fp16, ev, ["tn16_s16_nw2", "tn16_s32_nw2"], factor="tile_n")
        self.assertFalse(ct_un["defined"])
        self.assertIsNone(ct_un["pooled_mean_log"])

    def test_05_affine_fit_profiler_events_jsonl_and_zero_kv(self) -> None:
        fit = fit_affine_replay_curve([1, 2, 5, 10, 20], [15 + 120 * n for n in (1, 2, 5, 10, 20)])
        self.assertAlmostEqual(fit["intercept_a_us"], 15.0, places=3)
        self.assertAlmostEqual(fit["slope_b_us"], 120.0, places=3)
        self.assertAlmostEqual(fit["r2"], 1.0, places=6)
        ev_sum = summarize_leaf_cuda_profiler_events(
            [
                {"name": "triton_stage1_gqa_coal", "start_us": 0.0, "end_us": 100.0, "dur_us": 100.0},
                {"name": "triton_stage2_combine", "start_us": 220.0, "end_us": 240.0, "dur_us": 20.0},
            ],
            n_replays=1,
        )
        self.assertAlmostEqual(ev_sum["sum_device_us_per_rep"], 120.0, places=3)
        self.assertAlmostEqual(ev_sum["wall_span_us_per_rep"], 240.0, places=3)
        self.assertAlmostEqual(ev_sum["gap_us_per_rep"], 120.0, places=3)

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "p36.jsonl"
            jp.write_text(json.dumps({"n_spills": 0, "k_transpose_bitexact": True, "v11_bytes": 100, "v00_bytes": 100, "select_idx": [0, 1], "eval_idx": [2, 3], "arm_cfg": "tn16_s16_nw2", "common_cfgs": ["tn16_s16_nw2"]}) + "\n", encoding="utf-8")
            self.assertTrue(audit_custom_tilen_splitk_g2rev_jsonl(jp)["passed"])
            jp.write_text(json.dumps({"n_spills": 0, "k_transpose_bitexact": True, "v11_bytes": 100, "v00_bytes": 100, "select_idx": [0, 1], "eval_idx": [2, 3], "arm_cfg": "tn32_s16_nw2", "common_cfgs": ["tn16_s16_nw2"]}) + "\n", encoding="utf-8")
            self.assertFalse(audit_custom_tilen_splitk_g2rev_jsonl(jp)["passed"])

        class _Cfg:
            model_type = "mamba2"
            num_key_value_heads = 0

        class _M:
            config = _Cfg()

        self.assertEqual(run_int4_tilen_splitk_g2rev_mri_suite(_M())["model_kind"], "zero_kv_control")


if __name__ == "__main__":
    unittest.main()

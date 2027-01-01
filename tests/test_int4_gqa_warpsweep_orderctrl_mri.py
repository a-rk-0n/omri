# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import pathlib
import tempfile
import unittest

from omri.instruments.int4_gqa_warpsweep_orderctrl_mri import (
    FROZEN_P34_MODULE_SHA256,
    WARPSWEEP_HOLM3_KEYS,
    audit_custom_warpsweep_orderctrl_jsonl,
    compute_abba_pair_stats,
    historical_fp16_nw_p33,
    make_randomized_block_split,
    p34_v11_nw_rule,
    run_int4_gqa_warpsweep_orderctrl_mri_suite,
    select_best_nw_heldout,
    verify_warpsweep_holm3_contrast_matrix_rank,
)
from omri.instruments.int4_gqa_fused_decode_mri import FROZEN_P33_MODULE_SHA256

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestInt4GqaWarpsweepOrderctrlMRI(unittest.TestCase):
    def test_01_frozen_p33_and_p34_shas_untouched(self) -> None:
        p33 = REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
        p34 = REPO_ROOT / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"
        self.assertEqual(hashlib.sha256(p33.read_bytes()).hexdigest(), FROZEN_P33_MODULE_SHA256)
        self.assertEqual(hashlib.sha256(p34.read_bytes()).hexdigest(), FROZEN_P34_MODULE_SHA256)

    def test_02_contrast_matrix_rank3_and_warp_rules(self) -> None:
        rk = verify_warpsweep_holm3_contrast_matrix_rank()
        self.assertEqual(rk["row_rank"], 3)
        self.assertEqual(rk["keys"], list(WARPSWEEP_HOLM3_KEYS))
        self.assertEqual(historical_fp16_nw_p33(64), 2)
        self.assertEqual(historical_fp16_nw_p33(128), 2)
        self.assertEqual(historical_fp16_nw_p33(256), 4)
        self.assertEqual(p34_v11_nw_rule(120, 4), 8)
        self.assertEqual(p34_v11_nw_rule(96, 4), 4)
        self.assertEqual(p34_v11_nw_rule(128, 4), 2)

    def test_03_heldout_block_selection_disjoint_and_tie_break(self) -> None:
        sel, ev = make_randomized_block_split(16, seed=20270535)
        self.assertEqual(len(sel), 8)
        self.assertEqual(len(ev), 8)
        self.assertEqual(set(sel) & set(ev), set())
        self.assertEqual(sorted(sel + ev), list(range(16)))
        # Exact tie resolves to smaller nw (2 over 4)
        lat = {2: [1.0] * 16, 4: [1.0] * 16, 8: [2.0] * 16}
        out = select_best_nw_heldout(lat, sel, ev, [2, 4, 8])
        self.assertEqual(out["best_nw"], 2)
        self.assertEqual(out["eval_median"], 1.0)
        # Disjoint scoring: nw=8 wins select but loses eval -> verifies no reuse!
        lat2 = {2: [2.0 if i in sel else 0.5 for i in range(16)], 8: [1.0 if i in sel else 9.0 for i in range(16)]}
        out2 = select_best_nw_heldout(lat2, sel, ev, [2, 8])
        self.assertEqual(out2["best_nw"], 8)
        self.assertEqual(out2["eval_median"], 9.0)

    def test_04_abba_tost_and_order_effect_cancellation(self) -> None:
        # Pure +0.01 slot-1 bias cancels completely in balanced (d_ab + d_ba)/2!
        d_ab = [0.01] * 16
        d_ba = [-0.01] * 16
        st = compute_abba_pair_stats(d_ab, d_ba, margin_log=0.002)
        self.assertAlmostEqual(st["mean_balanced_log_bias"], 0.0, places=9)
        self.assertAlmostEqual(st["mean_order_effect_first_minus_second"], 0.01, places=9)
        self.assertTrue(st["tost_equivalent"])
        # Persistent -0.006 bias fails TOST!
        st2 = compute_abba_pair_stats([-0.006] * 16, [-0.006] * 16, margin_log=0.002)
        self.assertFalse(st2["tost_equivalent"])

    def test_05_jsonl_audit_and_zero_kv_control(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "p35.jsonl"
            jp.write_text(json.dumps({"n_spills": 0, "k_transpose_bitexact": True, "v11_bytes": 100, "v00_bytes": 100, "select_idx": [0, 1], "eval_idx": [2, 3]}) + "\n", encoding="utf-8")
            self.assertTrue(audit_custom_warpsweep_orderctrl_jsonl(jp)["passed"])
            jp.write_text(json.dumps({"n_spills": 0, "k_transpose_bitexact": True, "v11_bytes": 100, "v00_bytes": 100, "select_idx": [0, 1], "eval_idx": [1, 2]}) + "\n", encoding="utf-8")
            self.assertFalse(audit_custom_warpsweep_orderctrl_jsonl(jp)["passed"])

        class _Cfg:
            model_type = "mamba2"
            num_key_value_heads = 0

        class _M:
            config = _Cfg()

        self.assertEqual(run_int4_gqa_warpsweep_orderctrl_mri_suite(_M())["model_kind"], "zero_kv_control")


if __name__ == "__main__":
    unittest.main()

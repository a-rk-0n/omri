# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for draft `omri.instruments.int4_gqa_fused_decode_mri` (Preprint #34 / v1.3.4)."""

import hashlib
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omri.instruments.int4_gqa_fused_decode_mri import (
    FROZEN_P33_MODULE_SHA256,
    INT4_GQA_FUSED_HOLM3_KEYS,
    CoalescedRaggedInt4KVCache,
    analyze_int4_gqa_holm3,
    select_q_tile_config,
    transpose_k_pk_coal_to_orig,
    transpose_k_pk_orig_to_coal,
    verify_coalesced_layout_bit_exact_cpu,
    verify_int4_gqa_holm3_contrast_matrix_rank,
)
from omri.instruments.ragged_int4_splitk_mri import PackedRaggedInt4KVCache


class TestInt4GqaFusedDecodeMRI(unittest.TestCase):
    def test_01_frozen_p33_sha_untouched(self) -> None:
        p33 = ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
        got = hashlib.sha256(p33.read_bytes()).hexdigest()
        self.assertEqual(got, FROZEN_P33_MODULE_SHA256)

    def test_02_coalesced_layout_bit_exact_all_7_hd(self) -> None:
        res = verify_coalesced_layout_bit_exact_cpu()
        self.assertTrue(res["all_passed"])
        self.assertEqual(res["n_checks"], 7)
        self.assertEqual(res["byte_tolerance"], 0)

    def test_03_storage_audit_tol0_drop_orig(self) -> None:
        import torch

        torch.manual_seed(34)
        ks = [torch.randn((ln, 128), dtype=torch.float32) for ln in (0, 31, 64, 130)]
        vs = [torch.randn((ln, 128), dtype=torch.float32) for ln in (0, 31, 64, 130)]
        c_orig = PackedRaggedInt4KVCache([(ks, vs)], axis_k="per_channel", slack_per_head=32, num_splits=4, max_h_q=16)
        sa0 = c_orig.storage_audit()
        wrap = CoalescedRaggedInt4KVCache(c_orig, coal_k=True, drop_orig_k=True)
        sa1 = wrap.storage_audit_exact()
        self.assertEqual(sa1["kv_backing_storage_bytes"], sa0["kv_backing_storage_bytes"])
        self.assertEqual(sa1["metadata_bytes"], sa0["metadata_bytes"])
        self.assertEqual(sa1["total_backing_storage_bytes"], sa0["total_backing_storage_bytes"])
        self.assertEqual(sa1["exact_total_backing_decomposition"], 1)

    def test_04_q_tile_config_42_cells(self) -> None:
        for hd in (64, 80, 96, 120, 128, 160, 256):
            for g in (1, 2, 4, 6, 8, 16):
                c = select_q_tile_config(hd, g)
                self.assertIn(c["q_tile"], (1, 2, 4))
                self.assertEqual(c["tile_n"], 16 if hd >= 160 else 32)
                if g == 1:
                    self.assertEqual(c["q_tile"], 1)
                    self.assertEqual(c["q_chunks"], 1)
                if hd in (64, 128):
                    self.assertEqual(c["num_warps"], 2)
                elif hd == 120:
                    self.assertEqual(c["num_warps"], 8)
                else:
                    self.assertEqual(c["num_warps"], 4)
                self.assertLessEqual(c["q_tile"], 2)

    def test_05_holm3_contrast_rank_and_analyzer(self) -> None:
        cr = verify_int4_gqa_holm3_contrast_matrix_rank()
        self.assertEqual(cr["row_rank"], 3)
        self.assertEqual(cr["contrast_matrix"], "I_3")
        self.assertTrue(cr["disjoint_estimands_verified"])
        rows = [
            {
                "family_id": f"fam_{i:02d}",
                INT4_GQA_FUSED_HOLM3_KEYS[0]: -0.20 - 0.01 * i,
                INT4_GQA_FUSED_HOLM3_KEYS[1]: -0.05 - 0.005 * i,
                INT4_GQA_FUSED_HOLM3_KEYS[2]: -0.30 - 0.01 * i,
            }
            for i in range(16)
        ]
        out = analyze_int4_gqa_holm3(rows)
        self.assertEqual(out["confirmatory_tier"], "CONFIRMATORY_GE14")
        for k in INT4_GQA_FUSED_HOLM3_KEYS:
            self.assertTrue(out["holm3_tests"][k]["reject_holm3"])


if __name__ == "__main__":
    unittest.main()

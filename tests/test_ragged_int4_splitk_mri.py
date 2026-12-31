# SPDX-License-Identifier: Apache-2.0
"""
Pure-stdlib + optional NumPy/PyTorch/CUDA unit tests for `omri.instruments.ragged_int4_splitk_mri`
(Draft OMRI v1.3.3 / Preprint #33: `OMRI-RAGGED-INT4-SPLITK-8K`).
Runs immediately on stdlib-only Python (e.g. portable ARM64) and automatically expands to
full PyTorch/Triton/CUDA tests when those packages are present.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from omri.instruments.ragged_int4_splitk_mri import (
        DEFAULT_FLUSH_THRESH,
        DEFAULT_RESIDUAL_MIN,
        GROUP_SIZE_INT4,
        RAGGED_INT4_HOLM3_KEYS,
        compute_ragged_int4_layer_bytes,
        derive_per_model_perm_seed,
        kivi_quantized_prefix_len,
        verify_ragged_int4_holm3_contrast_matrix_rank,
    )
except ModuleNotFoundError:
    # Allow running directly on stdlib-only Python (without numpy) bypassing omri/__init__.py
    _mod_path = REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
    _spec = importlib.util.spec_from_file_location("ragged_int4_splitk_mri", _mod_path)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    DEFAULT_FLUSH_THRESH = _mod.DEFAULT_FLUSH_THRESH
    DEFAULT_RESIDUAL_MIN = _mod.DEFAULT_RESIDUAL_MIN
    GROUP_SIZE_INT4 = _mod.GROUP_SIZE_INT4
    RAGGED_INT4_HOLM3_KEYS = _mod.RAGGED_INT4_HOLM3_KEYS
    compute_ragged_int4_layer_bytes = _mod.compute_ragged_int4_layer_bytes
    derive_per_model_perm_seed = _mod.derive_per_model_perm_seed
    kivi_quantized_prefix_len = _mod.kivi_quantized_prefix_len
    verify_ragged_int4_holm3_contrast_matrix_rank = _mod.verify_ragged_int4_holm3_contrast_matrix_rank


class TestRaggedInt4SplitKStdlib(unittest.TestCase):
    def test_kivi_prefix_boundaries(self) -> None:
        expected = [
            (0, (0, 0)),
            (1, (0, 1)),
            (31, (0, 31)),
            (32, (0, 32)),
            (33, (0, 33)),
            (63, (0, 63)),
            (64, (32, 32)),
            (65, (32, 33)),
            (4095, (4032, 63)),
            (4096, (4064, 32)),
            (4097, (4064, 33)),
            (8192, (8160, 32)),
        ]
        for L, exp in expected:
            tq, rq = kivi_quantized_prefix_len(L, GROUP_SIZE_INT4, DEFAULT_RESIDUAL_MIN)
            self.assertEqual((tq, rq), exp, f"L={L}")
            self.assertEqual(tq + rq, L)
            self.assertEqual(tq % GROUP_SIZE_INT4, 0)
            self.assertLess(rq, DEFAULT_FLUSH_THRESH)

    def test_byte_accounting_all_head_dims_and_4k_8k(self) -> None:
        # Realistic ragged Ada-KV-like head lengths centered at 4096 and 8192 (Gini ~ 0.35)
        ragged_4k = [1500, 2200, 3100, 4096, 4800, 5600, 6100, 5372]
        ragged_8k = [2 * x for x in ragged_4k]
        for hd in (64, 80, 96, 120, 128, 160, 256):
            for ak in ("per_channel", "per_token"):
                for lens in (ragged_4k, ragged_8k, [0, 1, 31, 32, 33, 63, 64, 4095]):
                    for slack in (0, 16, 32):
                        b = compute_ragged_int4_layer_bytes(
                            lens, head_dim=hd, axis_k=ak, slack_per_head=slack, h_q=32
                        )
                        self.assertEqual(b["exact_slack_identity"], 1)
                        if lens is ragged_8k and hd in (64, 128, 256) and slack == 0:
                            # At 8K aligned D=64/128/256, ragged INT4 must crush FP16 ragged (>3.0x)
                            # and rectangular padded FP16 (>4.5x).
                            self.assertGreater(b["compression_vs_fp16_ragged_live"], 3.0)
                            self.assertGreater(b["compression_vs_fp16_rect_padded_live"], 4.5)
                        if hd == 80 and lens is ragged_8k and ak == "per_channel" and slack == 0:
                            # K=3.20x, V=2.67x -> blended ~2.9x even with non-32-divisible hd=80
                            self.assertGreater(b["compression_vs_fp16_ragged_live"], 2.85)

    def test_capacity_covers_every_flush_for_all_edge_lengths(self) -> None:
        # Simulate ring length + flush step-by-step across edge lengths & slack=64
        for L in range(0, 132):
            tq0, rq0 = kivi_quantized_prefix_len(L)
            tqm, _ = kivi_quantized_prefix_len(L + 64)
            bl = tq0 // 32
            bc = tqm // 32
            rl = rq0
            for _ in range(64):
                rl += 1
                self.assertLessEqual(rl, DEFAULT_FLUSH_THRESH)
                if rl >= DEFAULT_FLUSH_THRESH:
                    self.assertLess(bl, bc, f"block slack overflow at L={L}")
                    bl += 1
                    rl -= 32
            self.assertEqual(bl * 32 + rl, L + 64)

    def test_contrast_matrix_rank_and_seeds(self) -> None:
        rk = verify_ragged_int4_holm3_contrast_matrix_rank()
        self.assertEqual(rk["row_rank"], 3)
        self.assertTrue(rk["disjoint_column_support_verified"])
        self.assertEqual(len(RAGGED_INT4_HOLM3_KEYS), 3)
        s1 = derive_per_model_perm_seed("fam_a", "org/model-a")
        s2 = derive_per_model_perm_seed("fam_b", "org/model-b")
        self.assertNotEqual(s1, s2)
        self.assertEqual(s1, derive_per_model_perm_seed("fam_a", "org/model-a"))


class TestRaggedInt4SplitKTorch(unittest.TestCase):
    def test_cpu_eager_ring_flush_and_decode(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on this runtime")

        from omri.instruments.ragged_int4_splitk_mri import (
            PackedRaggedInt4KVCache,
            ragged_int4_splitk_eager_ref,
        )

        torch.manual_seed(42)
        lens = [0, 1, 31, 32, 33, 63, 64, 97]
        hd = 80  # intentionally non-divisible by 32!
        for ak in ("per_channel", "per_token"):
            ks = [torch.randn((ln, hd), dtype=torch.float16) for ln in lens]
            vs = [torch.randn((ln, hd), dtype=torch.float16) for ln in lens]
            cache = PackedRaggedInt4KVCache([(ks, vs)], axis_k=ak, slack_per_head=34, num_splits=4, max_h_q=16)
            for st in range(34):
                cache.append_one_step(
                    0,
                    torch.randn((len(lens), hd), dtype=torch.float16),
                    torch.randn((len(lens), hd), dtype=torch.float16),
                    abs_pos=500 + st,
                    use_triton=False,
                )
            sa = cache.storage_audit()
            self.assertEqual(sa["exact_total_backing_decomposition"], 1)
            q = torch.randn((16, hd), dtype=torch.float16)
            out = ragged_int4_splitk_eager_ref(q, cache, 0)
            self.assertEqual(tuple(out.shape), (16, hd))
            self.assertTrue(bool(torch.isfinite(out).all().item()))


if __name__ == "__main__":
    unittest.main(verbosity=2)

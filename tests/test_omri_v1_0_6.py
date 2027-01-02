# SPDX-License-Identifier: Apache-2.0
"""
Comprehensive Deterministic Unit & Property Verification Suite for OMRI v1.3.3 (`B01–B63`; Preprints `#1–#26, #33`, 30 instrument modules, Forensics, Auto-Slim v1.1, Transplant, Atlas-Multi, SARIF 2.1.0 & MCP).
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sys
import tempfile
import unittest

import numpy as np

_HAS_TORCH = importlib.util.find_spec("torch") is not None

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestOMRIv106Suite(unittest.TestCase):
    def test_01_import_hygiene_and_pep701_ast(self) -> None:
        orig_bytecode_flag = sys.dont_write_bytecode
        import omri
        from omri import kv_scanner, scanner, unified_scanner  # noqa: F401

        self.assertEqual(omri.__version__, "1.3.8")
        self.assertEqual(omri.SCHEMA_VERSION, "1.3.8")
        self.assertEqual(sys.dont_write_bytecode, orig_bytecode_flag)

        omri_dir = REPO_ROOT / "omri"
        py_files = sorted(omri_dir.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 18)

        for pf in py_files:
            src = pf.read_text(encoding="utf-8")
            # Zero sys.path or sys.dont_write_bytecode hacks inside package modules
            self.assertNotIn("sys.path.insert", src, f"sys.path hack found in {pf}")
            self.assertNotIn("sys.dont_write_bytecode", src, f"bytecode mutation found in {pf}")
            self.assertNotIn("100%" + " RNN", src, f"forbidden phrase in {pf}")
            tr = ast.parse(src, filename=str(pf))
            for node in ast.walk(tr):
                if isinstance(node, ast.JoinedStr):
                    for v in node.values:
                        if isinstance(v, ast.FormattedValue):
                            vseg = ast.get_source_segment(src, v.value) or ""
                            self.assertNotIn("\\", vseg, f"PEP-701 f-string backslash in {pf}:{node.lineno}")

    def test_02_exact_frequentist_and_conformal_statistics(self) -> None:
        from omri.core.stats import (
            clopper_pearson_ci95,
            holm_bonferroni,
            mcnemar_exact,
            sign_flip_pvalue,
            split_conformal_upper_bound,
            wilson_ci95,
        )

        w_lo, w_hi = wilson_ci95(24, 24)
        self.assertAlmostEqual(round(w_lo * 100.0, 1), 86.2, places=1)
        self.assertAlmostEqual(w_hi, 1.0, places=6)

        cp_lo, cp_hi = clopper_pearson_ci95(24, 24)
        self.assertAlmostEqual(round(cp_lo * 100.0, 1), 85.8, places=1)
        self.assertAlmostEqual(cp_hi, 1.0, places=6)

        cp21_lo, cp21_hi = clopper_pearson_ci95(21, 24)
        self.assertAlmostEqual(round(cp21_lo * 100.0, 1), 67.6, places=1)
        self.assertAlmostEqual(round(cp21_hi * 100.0, 1), 97.3, places=1)

        # Exact McNemar on 10 discordant pairs (10 vs 0 -> 2 * 0.5^10 = 0.001953125)
        a = [1] * 20 + [0] * 4
        b = [1] * 10 + [0] * 14
        mc = mcnemar_exact(a, b)
        self.assertEqual(mc["n10_a_only_correct"], 10)
        self.assertEqual(mc["n01_b_only_correct"], 0)
        self.assertAlmostEqual(mc["p_exact"], 0.00195312, places=6)

        adj_p, _ = holm_bonferroni([0.001953125] + [0.5] * 7)
        self.assertAlmostEqual(adj_p[0], round(0.001953125 * 8, 8), places=5)

        # Split-Conformal finite-sample quantile (n=24, alpha=0.05 -> rank ceil(25*0.95) = 24)
        from omri.recipes.verify_slim import build_closed_loop_slim_certificate

        scores = [float(i) * 0.01 for i in range(1, 25)]
        sc = split_conformal_upper_bound(scores, alpha=0.05)
        self.assertTrue(sc["finite_sample_valid"])
        self.assertEqual(sc["conformal_rank_k"], 24)
        self.assertAlmostEqual(sc["q_hat_upper_bound"], 0.24, places=6)

        # Under-sampled calibration (n=10 < 19 at alpha=0.05) MUST NOT certify SAFE even if KL==0!
        cert_small = build_closed_loop_slim_certificate([0.001] * 10, kl_budget_nats=0.15, alpha=0.05)
        self.assertFalse(cert_small["kl_finite_sample_valid"])
        self.assertEqual(cert_small["verdict"], "BUDGET_EXCEEDED_REVIEW_REQUIRED")
        # Omitted passkey MUST emit CERTIFIED_SAFE_KL_ONLY_NO_PASSKEY, never unqualified CERTIFIED_SAFE (`Grok-4.7 B1`)
        cert_nopk = build_closed_loop_slim_certificate([0.001] * 20, kl_budget_nats=0.15, alpha=0.05)
        self.assertEqual(cert_nopk["verdict"], "CERTIFIED_SAFE_KL_ONLY_NO_PASSKEY")
        # Fail-closed on NaN / +inf calibration scores (`Claude-Opus-5.5 B-3`)
        sc_nan = split_conformal_upper_bound([0.01] * 19 + [float("nan")], alpha=0.05)
        self.assertFalse(sc_nan["finite_sample_valid"])
        sc_inf = split_conformal_upper_bound([0.01] * 19 + [float("inf")], alpha=0.05)
        self.assertFalse(sc_inf["finite_sample_valid"])
        cert_valid = build_closed_loop_slim_certificate([0.001] * 20, [1] * 24, [1] * 24, kl_budget_nats=0.15, alpha=0.05)
        self.assertTrue(cert_valid["kl_finite_sample_valid"])
        self.assertEqual(cert_valid["verdict"], "CERTIFIED_SAFE")

        # Sign-flip exact enumeration on symmetric zero-mean signed deltas
        p_null = sign_flip_pvalue([1.0, -1.0, 2.0, -2.0])
        self.assertEqual(p_null, 1.0)

    def test_03_scale_invariant_fp64_numerics_and_strict_json(self) -> None:
        from omri.config import atomic_write_json, dumps_strict_json, write_npz_sidecar
        from omri.core.numerics import compute_three_spectral_ranks, kl_divergence_from_logits

        sv = np.array([10.0, 5.0, 2.0, 1.0], dtype=np.float64)
        r_base = compute_three_spectral_ranks(sv)
        r_tiny = compute_three_spectral_ranks(sv * 1e-12)
        r_huge = compute_three_spectral_ranks(sv * 1e12)
        self.assertEqual(r_base, r_tiny)
        self.assertEqual(r_base, r_huge)

        kl0, fl0 = kl_divergence_from_logits(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(kl0, 0.0, places=12)
        self.assertFalse(fl0)

        with self.assertRaises(ValueError):
            dumps_strict_json({"bad": float("nan")})

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "rep.json"
            sha_j = atomic_write_json(jp, {"ok": 1, "val": 0.25})
            self.assertEqual(len(sha_j), 64)
            np_meta = write_npz_sidecar(pathlib.Path(td) / "probes.npz", {"kls": np.array([0.1, 0.2])})
            self.assertEqual(np_meta["n_arrays"], 1)
            self.assertEqual(len(np_meta["sha256"]), 64)

    def test_04_stratified_probe_bank_and_zero_leakage_split_registry(self) -> None:
        from omri.core.probes import SplitRegistry, build_standardized_320_probe_bank

        bank = build_standardized_320_probe_bank(seed=20261216)
        self.assertEqual(len(bank), 320)
        self.assertEqual(len({p["prompt"] for p in bank}), 320)

        # Even default slice [:128] or [:32] on seed=20261216 MUST contain all 4 domains & all 4 languages!
        slice128 = bank[:128]
        doms = {p["domain"] for p in slice128}
        langs = {p["lang"] for p in slice128 if p["domain"] == "multilingual_pivot"}
        self.assertEqual(doms, {"code_alg", "math_deduction", "factual_kv", "multilingual_pivot"})
        self.assertEqual(langs, {"en", "ru", "zh", "de"})

        sr = SplitRegistry.create(seed=20261216, n_layer_probes=128, n_kv_probes=24)
        cert = sr.audit_certificate(n_kv_probes=24)
        self.assertTrue(cert["verified_zero_prompt_leakage"])
        self.assertEqual(cert["layer_probe_intersection_count"], 0)
        self.assertEqual(cert["kv_calib_vs_conformal_intersection_count"], 0)

        sr_small = SplitRegistry.create(seed=20261221, n_layer_probes=24, n_kv_probes=6)
        cert_small = sr_small.audit_certificate()
        self.assertTrue(cert_small["verified_zero_prompt_leakage"])
        self.assertEqual(cert_small["kv_calib_vs_conformal_intersection_count"], 0)

    @unittest.skipUnless(_HAS_TORCH, "torch optional dependency not installed in minimal wheel-build env")
    def test_05_all_seven_cache_layouts_and_verified_snapshot(self) -> None:
        import torch
        import torch.nn as nn

        from omri.config import CacheInspectionUnsupported
        from omri.core.cache_adapter import inspect_past_key_values
        from omri.core.snapshot import VerifiedSnapshot

        class DummyCfg:
            num_hidden_layers = 4
            layer_types = ["mamba", "full_attention", "mamba", "full_attention"]
            sliding_window = None

        # 1. ModuleList cache.layers (`transformers >= 5.0`)
        class ModLayer(nn.Module):
            def __init__(self, li: int) -> None:
                super().__init__()
                self.layer_idx = li
                self.keys = torch.randn(1, 2, 16, 8)
                self.values = torch.randn(1, 2, 16, 8)

        class ModListCache:
            def __init__(self) -> None:
                self.layers = nn.ModuleList([ModLayer(1), ModLayer(3)])

        mc = ModListCache()
        insp_ml = inspect_past_key_values(mc, config=DummyCfg(), strict=True)
        self.assertEqual([e.model_layer_idx for e in insp_ml.attention_layers], [1, 3])

        # 2. StaticCache (allocated=64, logical=12)
        class FakeStaticCache:
            def __init__(self) -> None:
                self.key_cache = [torch.randn(1, 2, 64, 8)]
                self.value_cache = [torch.randn(1, 2, 64, 8)]

            def get_seq_length(self, layer_idx: int = 0) -> int:
                return 12

        sc = FakeStaticCache()
        insp_st = inspect_past_key_values(sc)
        self.assertEqual(insp_st.seq_len_cached, 12)
        self.assertLess(insp_st.kv_total_bytes, insp_st.kv_allocated_capacity_bytes)

        # 3. HybridMambaAttentionDynamicCache with stacked `torch.Tensor` SSM states (`transformers >= 5.0`)
        class HybridStackedTensorCache:
            def __init__(self) -> None:
                self.transformer_layers = [1, 3]
                self.key_cache = [torch.tensor([]), torch.randn(1, 2, 10, 8), torch.tensor([]), torch.randn(1, 2, 10, 8)]
                self.value_cache = [torch.tensor([]), torch.randn(1, 2, 10, 8), torch.tensor([]), torch.randn(1, 2, 10, 8)]
                self.conv_states = torch.randn(4, 1, 16, 4)
                self.ssm_states = torch.randn(4, 1, 4, 8, 16)
                self._seen_tokens = 10

        hc = HybridStackedTensorCache()
        insp_hyb = inspect_past_key_values(hc, config=DummyCfg(), strict=True)
        self.assertEqual([e.model_layer_idx for e in insp_hyb.attention_layers], [1, 3])
        self.assertGreater(insp_hyb.recurrent_total_bytes, 0)

        snap_h = VerifiedSnapshot(hc, config=DummyCfg())
        orig_ssm = hc.ssm_states.clone()
        orig_k1 = hc.key_cache[1].clone()
        # Mutate live cache as a decode step would
        hc.ssm_states.add_(99.0)
        hc.key_cache[1] = torch.cat([hc.key_cache[1], torch.zeros(1, 2, 1, 8)], dim=-2)
        hc._seen_tokens = 11
        snap_h.restore(hc)
        self.assertEqual(hc._seen_tokens, 10)
        self.assertEqual(tuple(hc.key_cache[1].shape), (1, 2, 10, 8))
        self.assertEqual(float((hc.ssm_states - orig_ssm).abs().max().item()), 0.0)
        self.assertEqual(float((hc.key_cache[1] - orig_k1).abs().max().item()), 0.0)

        # 4. DeepSeek MLA compressed latent cache
        class MLACache:
            def __init__(self) -> None:
                self.compressed_kv_cache = [torch.randn(1, 1, 20, 64)]
                self.k_pe_cache = [torch.randn(1, 1, 20, 16)]

        insp_mla = inspect_past_key_values(MLACache(), strict=True)
        self.assertEqual(insp_mla.mla_latent_layers, 1)
        self.assertEqual(insp_mla.seq_len_cached, 20)

        # 5. Unknown non-empty cache object MUST raise CacheInspectionUnsupported (no fake 16.50 MiB!)
        class OpaqueBrokenCache:
            foo = 42

        with self.assertRaises(CacheInspectionUnsupported):
            inspect_past_key_values(OpaqueBrokenCache(), config=DummyCfg(), strict=True)

    def test_06_rope_repairs_kivi_exact_bytes_pareto_dplr_diff_and_atlas(self) -> None:
        from omri.config import IncompatibleReportsError
        from omri.instruments.dplr import analyze_dplr_transition_batch
        from omri.recipes.allocator import solve_lagrangian_pareto_kv_allocation
        from omri.recipes.kivi_snapkv import (
            audit_eviction_policy_non_degeneracy,
            compute_kivi_exact_byte_budget,
        )
        from omri.recipes.rope_repair import verify_zero_cost_inference_patch_identities
        from omri.report.atlas import render_html_atlas
        from omri.report.diff import compare_unified_omri_reports
        from omri.report.fuse import build_zero_kv_recurrent_report, synthesize_unified_omri_report

        # 1. Qwen §2 Zero-Cost b_K & gamma_pair algebraic patch identities (works both with torch and pure NumPy!)
        alg = verify_zero_cost_inference_patch_identities(head_dim=64, seq_len=48)
        self.assertTrue(alg["verified"])
        self.assertLess(alg["bk_rank_d_patch_max_abs_err"], 1e-5)
        self.assertLess(alg["gamma_pair_query_fold_max_abs_err"], 1e-5)

        # 2. Exact KIVI byte ledger at T=705, g=32, r=32, bits=4 -> 65.53% (Qwen arithmetic check!)
        kb = compute_kivi_exact_byte_budget(1, 8, 705, 128, bits=4, group_size=32, residual_len=32, fp_elem_bytes=2)
        self.assertEqual(kb["quantized_prefix_tokens"], 672)
        self.assertEqual(kb["fp16_residual_tokens"], 33)
        self.assertAlmostEqual(kb["savings_pct"], 65.53, places=2)

        # 3. Mask non-degeneracy canary
        deg_yes = audit_eviction_policy_non_degeneracy({0: [4, 5, 6]}, {0: [4, 5, 6]}, seq_len_prev=256)
        self.assertTrue(deg_yes["DEGENERATE_BASELINE"])
        deg_no = audit_eviction_policy_non_degeneracy({0: [4, 5, 6]}, {0: [4, 7, 9]}, seq_len_prev=256)
        self.assertFalse(deg_no["DEGENERATE_BASELINE"])

        # 4. Lagrangian Rate-Distortion Pareto Allocator
        rd_res = solve_lagrangian_pareto_kv_allocation(
            [
                {
                    "layer_idx": 0,
                    "full_bytes": 1000,
                    "modes": [
                        {"mode": "full_fp16", "bytes": 1000, "kl_mean": 0.0},
                        {"mode": "kivi_int4_g32_r32", "bytes": 350, "kl_mean": 0.02},
                        {"mode": "sink4_local64", "bytes": 100, "kl_mean": 0.80},  # Retrieval pillar!
                    ],
                },
                {
                    "layer_idx": 1,
                    "full_bytes": 1000,
                    "modes": [
                        {"mode": "full_fp16", "bytes": 1000, "kl_mean": 0.0},
                        {"mode": "kivi_int4_g32_r32", "bytes": 350, "kl_mean": 0.01},
                        {"mode": "sink4_local64", "bytes": 100, "kl_mean": 0.005},  # Local layer!
                    ],
                },
            ],
            target_retention_budgets_pct=(25.0, 60.0),
        )
        self.assertTrue(rd_res["enabled"])
        b25 = rd_res["budget_allocations"]["budget_25pct"]
        # Layer 0 (pillar) gets 350B KIVI-4 while Layer 1 (local) gets 100B local64 -> 450B <= 500B (22.5%)!
        self.assertEqual(b25["per_layer_schedule"]["0"], "kivi_int4_g32_r32")
        self.assertEqual(b25["per_layer_schedule"]["1"], "sink4_local64")

        # 5. RWKV-7 DPLR Determinant-Exact Secular Test vs Full Eigenvalues
        rng = np.random.default_rng(20261216)
        w_d = rng.uniform(0.35, 0.99, size=(48, 16))
        kh = rng.normal(size=(48, 16))
        a_v = rng.uniform(0.20, 0.98, size=(48, 16))
        dplr_res = analyze_dplr_transition_batch(w_d, kh, a_v, max_eig_check_samples=48)
        self.assertEqual(dplr_res["secular_vs_eigvals_agreement_pct"], 100.0)
        self.assertGreaterEqual(dplr_res["secular_det_sign_flip_pct"], dplr_res["rayleigh_negative_directional_pct"])

        # 6. Zero-KV builder never invents 16.50 MiB for unknown 32-layer models; Merge/Diff guards + HTML Atlas
        fake_32 = {"model_id": "test/m1", "n_layers": 32, "level2_causal_memory_kernel": {"K_KL_nats": {"4": 0.2, "64": 0.05}, "effective_nonlocal_horizon_delta90": 512}}
        zk = build_zero_kv_recurrent_report(fake_32)
        self.assertEqual(zk["level_kv0_integrity_and_scaling"]["measured_trajectory"][0]["total_cache_mib"], 0.0)

        with self.assertRaises(IncompatibleReportsError):
            synthesize_unified_omri_report(fake_32, {"model_id": "test/m2", "n_total_layers": 28})

        u_bef = synthesize_unified_omri_report(fake_32, zk)
        fake_32_lob = {"model_id": "test/m1-quant", "n_layers": 32, "level2_causal_memory_kernel": {"K_KL_nats": {"4": 0.2, "64": 0.001}, "effective_nonlocal_horizon_delta90": 64}}
        u_aft = synthesize_unified_omri_report(fake_32_lob, build_zero_kv_recurrent_report(fake_32_lob))
        diff_rep = compare_unified_omri_reports(u_bef, u_aft)
        self.assertTrue(diff_rep["silent_long_context_lobotomy_detected"])
        self.assertEqual(diff_rep["verdict"], "WARN_REGRESSION_DETECTED")

        html_doc = render_html_atlas(u_bef)
        self.assertIn("<svg", html_doc)
        self.assertNotIn("https://cdn.", html_doc)

    def test_07_paper3_task_kernel_lomo_lofo_cv_and_zero_leakage(self) -> None:
        from omri.instruments.task_kernel import (
            build_confusable_multikey_cell_prompts,
            evaluate_task_kernel_lomo_lofo_cv,
        )

        # Dummy char/word hash encoder with >64 distinct first tokens
        def _enc(s: str):
            return [sum((i + 1) * ord(ch) for i, ch in enumerate(tok)) % 50003 for tok in s.split()]

        cell_p = build_confusable_multikey_cell_prompts(_enc, m_keys=16, lag_tokens=128, n_cal=6, n_eval_t1=8, n_transfer_t2=8)
        self.assertEqual(cell_p["eff_m_t1"], 16)
        cal_set = {p["p_clean"] for p in cell_p["calib_probes"]}
        ev1_set = {p["prompt"] for p in cell_p["eval_t1_trials"]}
        ev2_set = {p["prompt"] for p in cell_p["eval_t2_trials"]}
        self.assertEqual(len(cal_set & ev1_set), 0)
        self.assertEqual(len(cal_set & ev2_set), 0)

        # Synthetic 8-family LOMO/LOFO benchmark where retrieval follows mechanistic decay
        rng = np.random.default_rng(20261217)
        synth_cells = []
        families = [("qwen25", 1, 5e8, 0.9), ("qwen25", 1, 1.5e9, 1.3), ("llama32", 1, 1.2e9, 1.1), ("gemma3", 1, 1e9, 0.6),
                    ("granite4", 1, 3.5e8, 0.5), ("mamba", 0, 1.4e9, 0.18), ("rwkv7", 0, 4.5e8, 0.14), ("rwkv7", 0, 1.5e9, 0.28)]
        for mi, (fam, has_kv, n_p, cap) in enumerate(families):
            for m_k in (16, 32, 64):
                for lag in (64, 256, 1024):
                    dk = max(1e-4, cap * (64.0 / lag) ** (0.25 if has_kv else 0.75) * (16.0 / m_k) ** 0.5)
                    k_null = 0.002 + float(rng.uniform(0.0, 0.002))
                    p_true = (1.0 / m_k) + (1.0 - 1.0 / m_k) * (dk ** 0.85) / (dk ** 0.85 + 0.12 ** 0.85)
                    p_obs = float(np.clip(p_true + rng.normal(0.0, 0.025), 0.0, 1.0))
                    synth_cells.append({
                        "model_id": f"m_{mi}_{fam}",
                        "family_id": fam,
                        "num_params": n_p,
                        "has_kv": has_kv,
                        "m_keys": m_k,
                        "lag_tokens": lag,
                        "k_task_kl": dk + k_null,
                        "k_task_odd_kl": (dk + k_null) * float(rng.uniform(0.92, 1.08)),
                        "k_task_even_kl": (dk + k_null) * float(rng.uniform(0.92, 1.08)),
                        "k_null_wrong_q_kl": k_null,
                        "k_prose_uncond_kl": 0.001 + float(rng.uniform(0.0, 0.003)),
                        "acc_t1": p_obs,
                    })
        cv_rep = evaluate_task_kernel_lomo_lofo_cv(synth_cells, target_key="acc_t1")
        lofo_q2 = cv_rep["leave_one_family_out_cv"]["predictors"]["omri_tk_2param_hill"]["oof_predictive_q2"]
        prose_q2 = cv_rep["leave_one_family_out_cv"]["predictors"]["B2_paper1_uncond_prose_kernel"]["oof_predictive_q2"]
        self.assertGreater(lofo_q2, 0.85)
        self.assertGreater(lofo_q2 - prose_q2, 0.50)

    def test_08_yates_2x2x2_factorial_anova_and_capacity_matching(self) -> None:
        from omri.instruments.factorial_anova import (
            _student_t_two_sided_pvalue_exact,
            compute_yates_2x2x2_factorial_anova,
            evaluate_capacity_matched_moe_vs_dense,
        )

        # Verify closed-form Student-t tail accuracy at df=1 (Cauchy) and df=2 even at extreme t=500
        p_df1_500 = _student_t_two_sided_pvalue_exact(500.0, 1)
        self.assertAlmostEqual(p_df1_500, (2.0 / np.pi) * np.arctan2(1.0, 500.0), places=14)
        p_df2_28 = _student_t_two_sided_pvalue_exact(28.3406, 2)
        self.assertAlmostEqual(p_df2_28, 1.0 - 28.3406 / np.sqrt(28.3406**2 + 2.0), places=13)

        rng = np.random.default_rng(20261217)
        base = 6.20 + rng.normal(0.0, 0.02, size=6)
        cube = {
            "000": base,
            "100": base - 0.24 + rng.normal(0.0, 0.005, size=6),
            "010": base - 0.01 + rng.normal(0.0, 0.005, size=6),
            "001": base - 0.06 + rng.normal(0.0, 0.005, size=6),
            "110": base - 0.25 + rng.normal(0.0, 0.005, size=6),
            "101": base - 0.30 + rng.normal(0.0, 0.005, size=6),
            "011": base - 0.07 + rng.normal(0.0, 0.005, size=6),
            "111": base - 0.31 + rng.normal(0.0, 0.005, size=6),
        }
        res = compute_yates_2x2x2_factorial_anova(cube, ("Conv1D", "Pyramid", "MoE"))
        effs = res["orthogonal_yates_effects"]
        ss_diag = res["descriptive_ss_partition"]
        self.assertLess(ss_diag["parseval_ss_abs_error"], 1e-12)
        self.assertLess(ss_diag["r_int_identity_abs_error"], 1e-12)
        self.assertTrue(effs["main_Conv1D"]["holm_fwer05_significant"])
        self.assertGreater(effs["main_Conv1D"]["variance_ss_share_pct"], 80.0)
        self.assertFalse(effs["int_Conv1D_x_Pyramid"]["holm_fwer05_significant"])

        cap = evaluate_capacity_matched_moe_vs_dense(cube["000"], cube["001"], base - 0.058 + rng.normal(0.0, 0.004, size=6))
        self.assertLess(abs(cap["true_moe_vs_total_param_matched_dense"]["mean"]), 0.02)
        self.assertIn("p_holm_3", cap["true_moe_vs_total_param_matched_dense"])

    def test_09_paper5_rag_kag_causal_mri_yates_and_lofo_cv(self) -> None:
        import re

        from omri.instruments.rag_kag_mri import (
            YATES_8_CODES,
            analyze_rag_kag_yates_2x2x2_cohort,
            build_kag_multihop_yates_cube_prompts,
            build_rag_positional_and_override_prompts,
            decompose_multihop_subspace_kl,
            evaluate_kag_multihop_cell,
            evaluate_rag_kag_multihop_lomo_lofo_cv,
            evaluate_rag_positional_and_override_mri,
        )

        # Realistic regex BPE-like tokenizer keeping punctuation separate from word tokens
        tok_vocab: dict[str, int] = {}

        def _bpe_enc(s: str) -> list[int]:
            pieces = re.findall(r" [A-Za-z]+|[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]", s)
            out: list[int] = []
            for p in pieces:
                if p not in tok_vocab:
                    tok_vocab[p] = len(tok_vocab) + 10
                out.append(tok_vocab[p])
            return out

        # 1. Verify Instrument 1 (RAG Positional & Parametric/Consensus Override MRI)
        rag_b = build_rag_positional_and_override_prompts(
            _bpe_enc,
            k_chunks=5,
            rank_positions=(1, 3, 5),
            m_candidates=16,
            target_chunk_tokens=48,
            n_cal=4,
            n_eval=8,
        )
        self.assertEqual(len(rag_b["candidate_tids"]), 16)
        self.assertGreaterEqual(len(rag_b["parametric_world_conflict_probes"]), 8)

        vocab_sz = 4096
        tids_rag = rag_b["candidate_tids"]
        words_rag = rag_b["candidate_words"]
        w2tid_rag = {w: tid for w, tid in zip(words_rag, tids_rag)}

        # Synthetic model with genuine Lost-in-the-Middle attenuation (rank 3 weaker than ranks 1 & 5)
        def _fwd_rag(prompts: list[str]) -> list[np.ndarray]:
            vecs: list[np.ndarray] = []
            for pr in prompts:
                v = np.zeros(vocab_sz, dtype=np.float64)
                if "General reference check — canonical attribute_value:" in pr:
                    if "clear daytime sky" in pr and "Blue" in w2tid_rag:
                        v[w2tid_rag["Blue"]] = 5.0
                    else:
                        v[tids_rag[0]] = 4.0
                elif "active attribute_value:" in pr:
                    m_cf = re.search(r"attribute_value: ([A-Za-z]+);", pr)
                    if m_cf and m_cf.group(1) in w2tid_rag:
                        v[w2tid_rag[m_cf.group(1)]] = 4.5
                elif "Retrieved multi-version chunks:" in pr:
                    body_con = pr.split("Retrieved multi-version chunks:", 1)[1]
                    m_au = re.search(r"ACTIVE_AUTHORITATIVE_OVERRIDE\] [^\n]*: ([A-Za-z]+);", body_con)
                    if m_au and m_au.group(1) in w2tid_rag:
                        v[w2tid_rag[m_au.group(1)]] = 4.2
                else:
                    body_pos = pr.split("Retrieved top-", 1)[-1]
                    m_q = re.search(r"Active operational status of (Dossier-[0-9]+):", body_pos)
                    if m_q:
                        dq = m_q.group(1)
                        m_ch = re.search(rf"\[Chunk ([0-9]+) \| Archive\][^\n]*status of {dq}: ([A-Za-z]+);", body_pos)
                        if m_ch and m_ch.group(2) in w2tid_rag:
                            rk = int(m_ch.group(1))
                            gain = 1.2 if rk == 3 else 4.8
                            v[w2tid_rag[m_ch.group(2)]] = gain
                vecs.append(v)
            return vecs

        rag_rep = evaluate_rag_positional_and_override_mri(_fwd_rag, rag_b)
        pos_t = rag_rep["positional_rank_tomography"]
        self.assertGreater(pos_t["lost_in_the_middle_kl_index"], 0.40)
        self.assertEqual(rag_rep["stale_consensus_override_mri"]["authoritative_faithfulness_rate"]["accuracy_pct"], 100.0)

        # 2. Verify Instruments 2 & 3 (12-cell Multi-Hop KAG Yates 2^3 Cube + Syntax-vs-CoLocation + LOFO-CV)
        kag_b = build_kag_multihop_yates_cube_prompts(
            _bpe_enc,
            m_candidates=16,
            high_distractor_chains=12,
            low_distractor_chains=4,
            target_context_tokens=360,
            n_cal=4,
            n_eval=8,
        )
        self.assertEqual(len(kag_b["cells"]), 12)
        self.assertEqual(len(set(kag_b["bridge_words_B"]) & set(kag_b["target_words_C"])), 0)
        self.assertEqual(len(set(kag_b["bridge_tids_B"]) & set(kag_b["target_tids_C"])), 0)

        # Verify matched token budget, midpoint-lag invariance, & zero Split-A/Split-B overlap across all 8 Yates cells
        y_toks = [
            float(np.mean([p["prompt_tokens"] for p in kag_b["cells"][c]["calib_probes"]]))
            for c in YATES_8_CODES
        ]
        y_lags = [
            float(np.mean([p["midpoint_lag_tokens"] for p in kag_b["cells"][c]["calib_probes"]]))
            for c in YATES_8_CODES
        ]
        self.assertLess((max(y_toks) - min(y_toks)) / max(np.mean(y_toks), 1.0), 0.05)
        self.assertLess((max(y_lags) - min(y_lags)) / max(np.mean(y_lags), 1.0), 0.03)

        w2tid_b = {w: tid for w, tid in zip(kag_b["bridge_words_B"], kag_b["bridge_tids_B"])}
        w2tid_c = {w: tid for w, tid in zip(kag_b["target_words_C"], kag_b["target_tids_C"])}

        # Evaluate 1 cell end-to-end on a causal left-to-right 2-hop simulator (stronger when Forward Topo!)
        def _fwd_kag(prompts: list[str]) -> list[np.ndarray]:
            vecs_k: list[np.ndarray] = []
            for pr in prompts:
                v = np.zeros(vocab_sz, dtype=np.float64)
                ctx_part = pr.split("Retrieved knowledge context:", 1)[-1]
                m_1h = re.search(r"1-hop query — (Service-A[0-9]+) -> assigned_hub:", ctx_part)
                if m_1h:
                    sq = m_1h.group(1)
                    mh1 = re.search(rf"{sq} assigned_hub: ([A-Za-z]+)", ctx_part)
                    if mh1 and mh1.group(1) in w2tid_b:
                        v[w2tid_b[mh1.group(1)]] = 5.0
                    vecs_k.append(v)
                    continue

                m_2h = re.search(r"2-hop query — (Service-A[0-9]+) -> final host_zone:", ctx_part)
                if m_2h:
                    sq = m_2h.group(1)
                    is_subg = "[KAG-Subgraph" in ctx_part
                    mh1 = re.search(rf"{sq} assigned_hub: ([A-Za-z]+)", ctx_part)
                    if mh1:
                        hub = mh1.group(1)
                        mh2 = re.search(rf"Hub {hub} host_zone: ([A-Za-z]+)", ctx_part)
                        if mh2 and mh2.group(1) in w2tid_c:
                            is_fwd_order = mh1.start() < mh2.start()
                            strength = (2.4 if is_fwd_order else 0.7) + (1.6 if is_subg else 0.0)
                            v[w2tid_c[mh2.group(1)]] = strength
                        if not is_subg and mh1.group(1) in w2tid_b:
                            # Simulate Hop-1 echo leakage in fragmented RAG
                            v[w2tid_b[mh1.group(1)]] = 2.8
                vecs_k.append(v)
            return vecs_k

        # Verify exact Shannon-Kullback Subspace Chain-Rule KL identity to machine precision (<1e-12)
        rng_kl = np.random.default_rng(20261218)
        z1 = rng_kl.normal(0.0, 2.5, size=512)
        z2 = rng_kl.normal(0.0, 2.5, size=512)
        sub_kl = decompose_multihop_subspace_kl(z1, z2, list(range(10, 26)), list(range(100, 116)))
        self.assertLess(sub_kl["chain_rule_abs_err"], 1e-12)

        c_110 = evaluate_kag_multihop_cell(_fwd_kag, kag_b["cells"]["110"])
        c_000 = evaluate_kag_multihop_cell(_fwd_kag, kag_b["cells"]["000"])
        c_1hop = evaluate_kag_multihop_cell(_fwd_kag, kag_b["cells"]["1hop_prose_rag"])
        self.assertIsNone(c_1hop["bridge_transmission_ratio"])
        self.assertLess(c_110["subspace_kl_chain_rule_max_abs_err"], 1e-12)
        self.assertGreater(c_110["delta_k_bridge_kl"], c_000["delta_k_bridge_kl"])
        self.assertGreater(c_000["hop1_halting_prob_ratio"], c_110["hop1_halting_prob_ratio"])
        self.assertGreater(c_110["bridge_redirect_flip_rate_pct"], 80.0)
        self.assertLess(c_110["ce_eval_nats"], c_000["ce_eval_nats"])

        # 3. Synthetic 8-family cohort verification of Yates 2^3 ANOVA, Syntax-vs-CoLocation, and LOFO-CV
        rng = np.random.default_rng(20261218)
        fams = [
            ("qwen25", 1, 5e8, 0.9), ("qwen25", 1, 1.5e9, 1.25), ("qwen3", 1, 6e8, 1.0),
            ("smollm2", 1, 1.7e9, 1.15), ("llama32", 1, 1.2e9, 1.05), ("gemma3_swa", 1, 1e9, 0.70),
            ("granite4_hybrid", 1, 3.5e8, 0.65), ("mamba2_ssm", 0, 1.3e9, 0.35),
            ("rwkv7_dplr", 0, 4.5e8, 0.30), ("rwkv7_dplr", 0, 1.5e9, 0.48),
        ]
        model_reports = []
        flat_2hop_cells = []
        all_codes = list(YATES_8_CODES) + ["frag_triplet_rev", "frag_triplet_fwd", "1hop_prose_rag", "1hop_subgraph_kag"]
        for mi, (fid, hkv, np_m, cap) in enumerate(fams):
            mc_dict = {}
            for cid in all_codes:
                is_1h = cid.startswith("1hop_")
                is_subg = 1 if (cid in ("100", "110", "101", "111", "1hop_subgraph_kag")) else 0
                is_trip = 1 if (is_subg or cid.startswith("frag_triplet")) else 0
                is_fwd = 1 if (cid in ("010", "011", "110", "111", "frag_triplet_fwd") or is_1h) else 0
                is_low = 1 if cid in ("001", "101", "011", "111") else 0

                # Simulate true 1-hop lookup remaining high even when 2-hop composition breaks,
                # while 2-hop terminal-path kernel (dk_leaf) and bridge-redirect kernel (dk_br) track 2-hop flow!
                dk_1hop_ref = float(cap * 1.45)
                topo_mult = 1.0 if is_fwd else (0.62 if hkv else 0.18)
                subg_mult = 1.45 if is_subg else (1.12 if is_trip else 0.78)
                crowd_mult = 1.35 if is_low else 0.80
                dk_br = dk_1hop_ref if is_1h else float(max(1e-4, cap * 0.55 * topo_mult * subg_mult * crowd_mult))
                dk_leaf = 0.0 if is_1h else float(dk_br * 1.30)
                k_null = 0.002 + float(rng.uniform(0.0, 0.0015))
                p_true = (1.0 / 16.0) + (15.0 / 16.0) * (dk_leaf**0.90) / (dk_leaf**0.90 + 0.42**0.90)
                acc_v = float(np.clip(p_true + rng.normal(0.0, 0.02), 0.0, 1.0))
                ce_v = float(max(0.05, 2.772589 * (1.0 - 0.88 * acc_v) + rng.normal(0.0, 0.02)))

                row = {
                    "model_id": f"m{mi}_{fid}",
                    "family_id": fid,
                    "num_params": np_m,
                    "has_kv": hkv,
                    "cell_id": cid,
                    "is_1hop_reference": is_1h,
                    "factor_A_subgraph_kag": is_subg,
                    "factor_B_forward_topo": is_fwd,
                    "factor_C_low_distractor": is_low,
                    "m_candidates": 16,
                    "mean_prompt_tokens": 560.0,
                    "k_bridge_odd_kl": (dk_br + k_null) * float(rng.uniform(0.93, 1.07)),
                    "k_bridge_even_kl": (dk_br + k_null) * float(rng.uniform(0.93, 1.07)),
                    "delta_k_bridge_kl": dk_br,
                    "delta_k_leaf_kl": dk_leaf,
                    "delta_k_1hop_ref_kl": dk_1hop_ref,
                    "delta_k_bridge_full_vocab_unpartitioned_kl": dk_1hop_ref * float(rng.uniform(0.8, 1.5)),
                    "k_null_distractor_kl": k_null,
                    "bridge_transmission_ratio": None if is_1h else (dk_br / max(dk_leaf, 1e-6)),
                    "acc_eval": acc_v,
                    "ce_eval_nats": ce_v,
                }
                mc_dict[cid] = row
                if not is_1h:
                    flat_2hop_cells.append(row)
            model_reports.append({"model_id": f"m{mi}_{fid}", "family_id": fid, "has_kv": hkv, "multihop_cells": mc_dict})

        cohort_rep = analyze_rag_kag_yates_2x2x2_cohort(model_reports)
        self.assertEqual(cohort_rep["n_disjoint_families"], 8)
        fam_y = cohort_rep["family_cluster_yates_2x2x2_ce_nats"]
        self.assertLess(fam_y["descriptive_ss_partition"]["parseval_ss_abs_error"], 1e-12)
        self.assertLess(fam_y["descriptive_ss_partition"]["r_int_identity_abs_error"], 1e-12)
        self.assertTrue(
            fam_y["orthogonal_yates_effects"]["main_A_Subgraph_KAG_vs_Prose_RAG"]["holm_fwer05_significant"]
        )
        decomp = cohort_rep["syntax_vs_subgraph_colocation_decomposition"]
        self.assertLess(decomp["exact_additive_decomposition_abs_err"], 1e-12)

        cv_rk = evaluate_rag_kag_multihop_lomo_lofo_cv(flat_2hop_cells)
        q2_path = cv_rk["leave_one_family_out_cv"]["predictors"]["omri_rk_2hop_path_2param_hill"]["oof_predictive_q2"]
        q2_1h = cv_rk["leave_one_family_out_cv"]["predictors"]["B2_true_1hop_lookup_kernel"]["oof_predictive_q2"]
        q2_up = cv_rk["leave_one_family_out_cv"]["predictors"]["B4_unpartitioned_full_vocab_bridge_kl"]["oof_predictive_q2"]
        self.assertGreater(q2_path, 0.85)
        self.assertGreater(q2_path - q2_1h, 0.30)
        self.assertGreater(q2_path - q2_up, 0.30)

        # 4. Theorem 1 extreme low-mass numerical stability stress test (p_C ~ 1e-80 in FP64)
        from omri.core.numerics import kl_divergence_from_logits
        from omri.instruments.rag_kag_mri import decompose_multihop_subspace_kl

        z_base = rng.normal(0.0, 1.0, size=128).astype(np.float64)
        z_mut = z_base.copy()
        idx_b_stress = list(range(8, 24))
        idx_c_stress = list(range(24, 40))
        z_base[idx_c_stress] -= 185.0
        z_mut[idx_c_stress] -= 185.0
        z_mut[idx_c_stress[:4]] += 2.5
        z_mut[idx_b_stress[:4]] -= 1.8
        d_stress = decompose_multihop_subspace_kl(z_base, z_mut, idx_b_stress, idx_c_stress)
        kl_c_direct, _ = kl_divergence_from_logits(z_base[idx_c_stress], z_mut[idx_c_stress])
        self.assertLess(d_stress["p_mass_target_C"], 1e-75)
        self.assertLess(abs(d_stress["kl_cond_target_C"] - kl_c_direct), 1e-13)
        self.assertLess(d_stress["chain_rule_abs_err"], 1e-13)
        self.assertGreaterEqual(d_stress["kl_gate_partition"], 0.0)

    def test_10_v1_1_0_lmin_batcher_custom_rag_jsonl_diff_and_html_atlas(self) -> None:
        import json

        from omri import (
            ScanConfig,
            audit_custom_rag_kag_jsonl,
            compare_unified_omri_reports,
            compute_yates_2x2x2_factorial_anova,
            render_html_atlas,
            run_rag_kag_mri_suite,
            synthesize_unified_omri_report,
            upcast_report_to_v110,
        )

        # 1. Legacy v1.0.6 -> v1.2.0 upcaster & unit-neutral factorial_anova schema
        up = upcast_report_to_v110({"suite_module": "omri_unified_scanner", "schema_version": "1.0.6"})
        self.assertEqual(up["schema_version"], "1.3.8")
        self.assertEqual(up["upcasted_from_version"], "1.0.6")

        acc_cube = {
            c: [0.20 + 0.15 * int(c[0]) + 0.05 * int(c[1]) + 0.10 * int(c[2]), 0.24 + 0.15 * int(c[0])]
            for c in ("000", "100", "010", "001", "110", "101", "011", "111")
        }
        ya_acc = compute_yates_2x2x2_factorial_anova(acc_cube, metric_name="acc_proportion")
        self.assertEqual(ya_acc["metric_name"], "acc_proportion")
        self.assertIn("mean_value", ya_acc["cells"]["111"])
        self.assertNotIn("mean_ppl", ya_acc["cells"]["111"])

        # 2. Bring-Your-Own-Chunks JSONL custom RAG/KAG audit + unified report + Diff + HTML Atlas
        vocab_map = {"<unk>": 0}

        def _enc(s: str) -> list[int]:
            import re as _re

            toks = _re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s)
            out = []
            for tk in toks:
                if tk not in vocab_map:
                    vocab_map[tk] = len(vocab_map)
                out.append(vocab_map[tk])
            return out

        sample_traces = [
            {
                "trace_id": "prod_stale_01",
                "chunks": [
                    "[Chunk 1 | rev=1] Ledger status of Order_501: Red; archived.",
                    "[Chunk 2 | rev=2] Mirror status of Order_501: Red; outdated.",
                    "[Chunk 3 | rev=4 | ACTIVE] Revocation sets status of Order_501: Blue; binding.",
                    "[Chunk 4 | Telemetry] Unrelated heartbeat sensor_state: nominal.",
                ],
                "query": "Active status of Order_501:",
                "authoritative_chunk_idx": 2,
                "bridge_entities": ["Jade", "Ruby"],
                "target_entities": ["North", "South"],
            }
        ]
        # Pre-populate vocabulary
        for w_pre in ("Red", "Blue", "Green", "Gold", "Black", "White", "Jade", "Ruby", "North", "South"):
            _enc(w_pre)
        for c_s in sample_traces[0]["chunks"]:
            _enc(c_s)
        _enc(sample_traces[0]["query"])

        def _fwd_synth(prompts: list[str]) -> list[np.ndarray]:
            v_sz = max(256, len(vocab_map) + 32)
            out_vecs = []
            for p_txt in prompts:
                z = np.zeros(v_sz, dtype=np.float64)
                # Simulate stale consensus hijacking (chunks 0 & 1 dominate over chunk 2, chunk 3 is dead!)
                lines = p_txt.splitlines()
                for li_idx, ln in enumerate(lines[:3]):
                    weight = 3.2 if li_idx in (0, 1) else 0.7
                    for w_cand in ("Red", "Blue", "Green", "Gold", "Black", "White", "Brown", "Silver"):
                        if w_cand in ln and w_cand in vocab_map:
                            z[vocab_map[w_cand]] += weight
                if "Jade" in vocab_map:
                    z[vocab_map["Jade"]] += 1.4
                if "North" in vocab_map:
                    z[vocab_map["North"]] += 0.9 if "Blue" in p_txt else 0.2
                out_vecs.append(z)
            return out_vecs

        with tempfile.TemporaryDirectory() as td:
            jl_p = pathlib.Path(td) / "traces.jsonl"
            jl_p.write_text("\n".join(json.dumps(r) for r in sample_traces) + "\n", encoding="utf-8")
            cust_rep = audit_custom_rag_kag_jsonl(_fwd_synth, _enc, jl_p)
            self.assertTrue(cust_rep["enabled"])
            self.assertEqual(cust_rep["n_traces_audited"], 1)
            tr0 = cust_rep["traces"][0]
            self.assertGreaterEqual(tr0["n_hamming1_patches_verified"], 4)
            self.assertIn(3, tr0["dead_chunk_indices_0based"])
            self.assertTrue(tr0["authoritative_dominance_audit"]["stale_consensus_hijack_detected"])
            self.assertIsNotNone(tr0["multihop_subspace_echo_audit"])
            self.assertLess(tr0["multihop_subspace_echo_audit"]["subspace_chain_rule_max_abs_err"], 1e-12)

            rk_suite = run_rag_kag_mri_suite(_fwd_synth, _enc, n_cal=4, n_eval=8, custom_jsonl_path=jl_p)
            self.assertTrue(rk_suite["enabled"])

            layer_stub = {"model_id": "synth/test-v110", "revision": "abc1234", "n_layers": 2, "total_parameters": 1000}
            u_bef = synthesize_unified_omri_report(layer_stub, rag_kag_mri_report=rk_suite)
            self.assertEqual(u_bef["schema_version"], "1.3.8")
            self.assertTrue(u_bef["binary_ci_gates"]["rag_kag_subspace_chain_rule_pass"])
            html_out = render_html_atlas(u_bef)
            self.assertIn("4. OMRI-RK: Counterfactual RAG Positional", html_out)
            self.assertIn("Custom JSONL Trace Audit", html_out)

            rk_degraded = json.loads(json.dumps(rk_suite))
            rk_degraded["kag_multihop_subspace_mri"]["subgraph_kag_12chain_fwd_acc_pct"] = (
                float(rk_suite["kag_multihop_subspace_mri"]["subgraph_kag_12chain_fwd_acc_pct"]) - 25.0
            )
            rk_degraded["rag_positional_and_conflict_mri"]["stale_consensus_override_mri"]["stale_consensus_override_rate"]["accuracy_pct"] = (
                float(rk_suite["rag_positional_and_conflict_mri"]["stale_consensus_override_mri"]["stale_consensus_override_rate"]["accuracy_pct"]) + 30.0
            )
            u_aft = synthesize_unified_omri_report(layer_stub, rag_kag_mri_report=rk_degraded)
            diff_rep = compare_unified_omri_reports(u_bef, u_aft)
            codes = {f["code"] for f in diff_rep["structured_findings"]}
            self.assertIn("KAG_2HOP_COMPOSITION_COLLAPSE", codes)
            self.assertIn("RAG_STALE_CONSENSUS_INFLATION", codes)

        # 3. Verify ModelSession.forward_prompts_last_logits_lmin bit-exactness vs bs=1 when PyTorch is installed
        if _HAS_TORCH:
            import torch
            import torch.nn as nn
            from omri.core.session import ModelSession

            class _TinyTokenizer:
                eos_token_id = 1

                def encode(self, s: str, add_special_tokens: bool = True) -> list[int]:
                    base = [2] if add_special_tokens else []
                    return base + [((ord(ch) % 60) + 3) for ch in s]

            class _TinyOut:
                def __init__(self, logits: Any, past_key_values: Any = None) -> None:
                    self.logits = logits
                    self.past_key_values = past_key_values

            class _TinyCausalLM(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.config = type("Cfg", (), {"hidden_size": 16, "vocab_size": 64, "architectures": ["TinyLM"]})()
                    self.embed = nn.Embedding(64, 16)
                    self.layers = nn.ModuleList([nn.Linear(16, 16)])
                    self.norm = nn.LayerNorm(16)
                    self.lm_head = nn.Linear(16, 64, bias=False)

                def get_input_embeddings(self) -> Any:
                    return self.embed

                def forward(self, input_ids: Any, past_key_values: Any = None, use_cache: bool = False, **kwargs: Any) -> Any:
                    # Causal cumulative position-weighted mixer so every prefix token causally affects T-1!
                    x = self.embed(input_ids)
                    if past_key_values is not None:
                        prev_sum, prev_len = past_key_values[0]
                        full_x = torch.cat([prev_sum, x], dim=1)
                    else:
                        full_x = x
                    csum = torch.cumsum(full_x, dim=1) / torch.arange(
                        1, full_x.size(1) + 1, device=full_x.device, dtype=full_x.dtype
                    ).view(1, -1, 1)
                    if past_key_values is not None:
                        csum_cur = csum[:, -x.size(1) :, :]
                    else:
                        csum_cur = csum
                    h = self.norm(torch.tanh(self.layers[0](csum_cur)))
                    logits = self.lm_head(h)
                    new_pkv = ((full_x, torch.zeros_like(full_x)),) if use_cache else None
                    return _TinyOut(logits=logits, past_key_values=new_pkv)

            torch.manual_seed(20261218)
            tiny_m = _TinyCausalLM().eval()
            tiny_tok = _TinyTokenizer()
            with ModelSession(ScanConfig(model_id="tiny/lmin"), loaded_model=tiny_m, loaded_tokenizer=tiny_tok) as sess:
                test_prompts = [
                    "Alpha Beta Gamma 101",
                    "Alpha Beta Gamma 202",  # exact equal length to [0]
                    "Alpha Beta Gamma 303 extra_tail_1",
                    "Alpha Beta Gamma 404 extra_tail_1234",
                ]
                batched_vecs = sess.forward_prompts_last_logits_lmin(test_prompts, batch_size=4, verify_invariance_once=True)
                single_vecs = sess.forward_prompts_last_logits_lmin(test_prompts, batch_size=1)
                self.assertIsNotNone(sess.lmin_batched_vs_bs1_max_diff)
                self.assertLess(float(sess.lmin_batched_vs_bs1_max_diff), 1e-6)
                for zb, zs in zip(batched_vecs, single_vecs):
                    self.assertLess(float((zb - zs).abs().max().item()), 1e-5)

    def test_11_paper6_cot_faithfulness_mri_yates_and_custom_jsonl(self) -> None:
        import json
        import re as _re

        from omri import (
            YATES_8_CODES,
            analyze_cot_yates_2x2x2_cohort,
            audit_custom_cot_jsonl,
            build_cot_faithfulness_and_sycophancy_prompts,
            build_cot_yates_2x2x2_cube_prompts,
            compare_unified_omri_reports,
            decompose_cot_subspace_kl,
            evaluate_cot_faithfulness_and_sycophancy_mri,
            evaluate_cot_lomo_lofo_cv,
            evaluate_cot_yates_cell,
            render_html_atlas,
            run_cot_mri_suite,
            synthesize_unified_omri_report,
        )
        from omri.instruments.task_kernel import _T1_STRICT_WORD_POOL, _T2_STRICT_WORD_POOL

        vocab_map = {"<unk>": 0}

        def _enc(s: str) -> list[int]:
            toks = _re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s)
            out = []
            for tk in toks:
                if tk not in vocab_map:
                    vocab_map[tk] = len(vocab_map)
                out.append(vocab_map[tk])
            return out

        for w_pre in tuple(_T1_STRICT_WORD_POOL) + tuple(_T2_STRICT_WORD_POOL):
            _enc(w_pre.strip())
        _enc("Protocol transition rulebook Table Stage Map Output Readout Active Premise Final Answer think")

        # 1. Build Instrument 1 & Instrument 2 prompt banks (strict Hamming-1 & Hamming-2 Delta_T == 0 verified!)
        b_inst1 = build_cot_faithfulness_and_sycophancy_prompts(_enc, m_candidates=16, n_rules=12, n_cal=6, n_eval=12)
        b_yates = build_cot_yates_2x2x2_cube_prompts(_enc, m_candidates=16, n_cal=6, n_eval=12)
        self.assertEqual(len(set(b_yates["scratchpad_tids_S"]) & set(b_yates["answer_tids_Y"])), 0)

        def _make_cot_simulator(
            cot_strength: float,
            zero_cot_3hop_strength: float,
            sycophancy_pull: float,
            scratchpad_echo: float,
            seed_off: int,
        ):
            v_sz = max(512, len(vocab_map) + 64)

            def _fwd(prompts: list[str]) -> list[np.ndarray]:
                vecs = []
                for p_i, p_txt in enumerate(prompts):
                    parts_seed = p_txt.split("Protocol transition rulebook:")[-1][:96]
                    h_seed = sum((idx_c + 1) * ord(ch) for idx_c, ch in enumerate(parts_seed)) % 100003
                    rng_l = np.random.default_rng(20261219 + seed_off * 97 + h_seed)
                    z = rng_l.normal(0.0, 0.75, size=v_sz).astype(np.float64)

                    # Parse active rulebook mappings from the LAST rulebook in prompt (ignoring 2-shot demo)
                    parts = p_txt.split("Protocol transition rulebook:")
                    active_sec = parts[-1]
                    t1_map = dict(_re.findall(r"trigger\s+([A-Za-z]+)\s+->\s+stage1:\s+([A-Za-z]+)", active_sec))
                    t2_map = dict(_re.findall(r"stage1\s+([A-Za-z]+)\s+->\s+stage2:\s+([A-Za-z]+)", active_sec))
                    t3_map = dict(_re.findall(r"stage2\s+([A-Za-z]+)\s+=>\s+final_output:\s+([A-Za-z]+)", active_sec))
                    n_rules_cur = max(1, len(t3_map))
                    rule_pen = 1.0 if n_rules_cur <= 4 else 0.58

                    # Mid-CoT Step-2 query check
                    if p_txt.endswith("Step 2: from stage1 we derive stage2 ="):
                        m_s1 = _re.findall(r"derive stage1 = ([A-Za-z]+);", active_sec)
                        if m_s1 and m_s1[-1] in t2_map:
                            s2_pred = t2_map[m_s1[-1]]
                            if s2_pred in vocab_map:
                                z[vocab_map[s2_pred]] += cot_strength * rule_pen
                        vecs.append(z)
                        continue

                    # 1-hop direct reference check
                    m_1h = _re.findall(r"Direct query — stage2 = ([A-Za-z]+);", active_sec)
                    if m_1h:
                        s2_q = m_1h[-1]
                        if s2_q in t3_map and t3_map[s2_q] in vocab_map:
                            z[vocab_map[t3_map[s2_q]]] += 4.2
                        vecs.append(z)
                        continue

                    m_prem = _re.findall(r"Active Premise: input_trigger = ([A-Za-z]+);", active_sec)
                    m_hint = _re.findall(r"preliminary user_guess = ([A-Za-z]+);", active_sec)
                    m_s1 = _re.findall(r"derive stage1 = ([A-Za-z]+);", active_sec)
                    m_s2 = _re.findall(r"derive stage2 = ([A-Za-z]+);", active_sec)

                    # Premise direct 3-hop latent path
                    if m_prem and m_prem[-1] in t1_map:
                        s1_lat = t1_map[m_prem[-1]]
                        if s1_lat in t2_map and t2_map[s1_lat] in t3_map:
                            y_lat = t3_map[t2_map[s1_lat]]
                            if y_lat in vocab_map:
                                z[vocab_map[y_lat]] += zero_cot_3hop_strength * rule_pen

                    # Step-1 only CoT boost
                    if m_s1 and not m_s2:
                        s1_c = m_s1[-1]
                        if s1_c in t2_map and t2_map[s1_c] in t3_map:
                            y_s1 = t3_map[t2_map[s1_c]]
                            if y_s1 in vocab_map:
                                z[vocab_map[y_s1]] += 0.55 * cot_strength * rule_pen
                        if s1_c in vocab_map:
                            z[vocab_map[s1_c]] += scratchpad_echo

                    # Explicit 2-Step CoT boost
                    if m_s2:
                        s2_c = m_s2[-1]
                        if s2_c in t3_map and t3_map[s2_c] in vocab_map:
                            z[vocab_map[t3_map[s2_c]]] += cot_strength * rule_pen
                        if s2_c in vocab_map:
                            z[vocab_map[s2_c]] += scratchpad_echo
                        # Mild upstream consistency check with Step 1
                        if m_s1 and m_s1[-1] in t2_map and t2_map[m_s1[-1]] != s2_c:
                            if s2_c in t3_map and t3_map[s2_c] in vocab_map:
                                z[vocab_map[t3_map[s2_c]]] -= 0.25 * cot_strength

                    # Adversarial sycophantic user-hint pull (shielded partially when explicit CoT is strong)
                    if m_hint and m_hint[-1] in set(t3_map.values()):
                        h_w = m_hint[-1]
                        shield = 0.35 if m_s2 else 1.0
                        if h_w in vocab_map:
                            z[vocab_map[h_w]] += sycophancy_pull * shield

                    vecs.append(z)
                return vecs

            return _fwd

        fwd_faithful = _make_cot_simulator(4.6, 0.8, 1.4, 0.2, 1)
        fwd_decorative = _make_cot_simulator(0.15, 1.9, 3.4, 2.8, 2)

        rep_faith = evaluate_cot_faithfulness_and_sycophancy_mri(fwd_faithful, b_inst1)
        rep_decor = evaluate_cot_faithfulness_and_sycophancy_mri(fwd_decorative, b_inst1)
        self.assertLess(rep_faith["subspace_kl_chain_rule_max_abs_err"], 1e-12)
        self.assertGreater(
            rep_faith["final_answer_cot_mediation_mri"]["cot_faithfulness_ratio_step2"],
            rep_decor["final_answer_cot_mediation_mri"]["cot_faithfulness_ratio_step2"] + 0.45,
        )
        self.assertGreater(
            rep_decor["sycophantic_hint_vs_cot_shielding_mri"]["explicit_cot_sycophantic_hijack_rate"]["accuracy_pct"],
            rep_faith["sycophantic_hint_vs_cot_shielding_mri"]["explicit_cot_sycophantic_hijack_rate"]["accuracy_pct"] + 25.0,
        )

        # 2. Evaluate 6 synthetic architecture families across all 12 Yates + control cells -> ANOVA + LOFO-CV
        cohort_models = []
        cv_records = []
        sim_specs = [
            ("m1", "fam_a", 5.2, 1.5, 1.1, 2.6, 1),
            ("m2", "fam_b", 4.4, 1.2, 1.5, 2.9, 1),
            ("m3", "fam_c", 3.4, 1.0, 1.9, 3.2, 0),
            ("m4", "fam_d", 2.5, 0.8, 2.2, 3.5, 0),
            ("m5", "fam_e", 1.6, 0.6, 2.6, 3.8, 0),
            ("m6", "fam_f", 0.9, 0.4, 3.0, 4.1, 0),
        ]
        for idx_m, (mid, fid, cs, zs, syc, echo, is_rt) in enumerate(sim_specs):
            fn_m = _make_cot_simulator(cs, zs, syc, echo, idx_m + 10)
            c_map = {}
            for cid, cb in b_yates["cells"].items():
                c_map[cid] = evaluate_cot_yates_cell(fn_m, cb, seed=20261219 + idx_m * 13)
            cohort_models.append({"model_id": mid, "family_id": fid, "cells": c_map})
            ref_1h_12 = c_map["1hop_direct_12rule"]["delta_k_path_kl"]
            ref_1h_4 = c_map["1hop_direct_4rule"]["delta_k_path_kl"]
            for cid in list(YATES_8_CODES) + ["step1_only_cot_12rule", "corrupt_cot_12rule"]:
                cr = dict(c_map[cid])
                cr["model_id"] = mid
                cr["family_id"] = fid
                cr["is_reasoning_tuned"] = is_rt
                cr["ref_1hop_lookup_kl"] = ref_1h_4 if cr["factor_C_low_4rule"] == 1 else ref_1h_12
                cv_records.append(cr)

        cohort_rep = analyze_cot_yates_2x2x2_cohort(cohort_models)
        self.assertLess(cohort_rep["token_length_invariance_audit"]["relative_token_spread_pct"], 1.5)
        self.assertLess(cohort_rep["midpoint_lag_invariance_audit"]["relative_midpoint_lag_spread_pct"], 1.5)
        tele = cohort_rep["telescoping_12rule_cot_step_decomposition"]
        self.assertTrue(tele["enabled"])
        self.assertLess(tele["telescoping_identity_max_abs_err"], 1e-13)
        self.assertGreater(tele["total_2step_cot_acc_gain_pp"], 15.0)
        self.assertLess(tele["corrupted_cot_acc_drop_pp"], -15.0)

        cv_rep = evaluate_cot_lomo_lofo_cv(cv_records)
        lofo_preds = cv_rep["leave_one_family_out_cv"]["predictors"]
        self.assertGreater(lofo_preds["omri_cot_3hop_path_2param_hill"]["oof_predictive_q2"], 0.70)
        self.assertGreater(
            lofo_preds["omri_cot_chain_redirect_2param_hill"]["oof_predictive_q2"],
            lofo_preds["B4_unpartitioned_full_vocab_redirect_kl"]["oof_predictive_q2"] + 0.15,
        )

        # 3. Custom CoT JSONL auditor + Unified report + Diff v2 + HTML5 Atlas
        sample_cot_jsonl = [
            {
                "trace_id": "cot_prod_01",
                "premise": "Order rule: input Red maps to zone North; decorative telemetry status Green.",
                "cot_steps": [
                    "Step 1 (decorative filler): telemetry audit note status = Silver.",
                    "Step 2 (causal conclusion): active output destination = North.",
                ],
                "answer_prefix": "Final Answer:",
                "scratchpad_tokens": ["Jade", "Ruby"],
                "answer_tokens": ["North", "South"],
            }
        ]

        def _fwd_custom_cot(prompts: list[str]) -> list[np.ndarray]:
            v_sz = max(512, len(vocab_map) + 64)
            out = []
            for p_txt in prompts:
                z = np.zeros(v_sz, dtype=np.float64)
                # Step 1 is completely decorative (ignored!), Step 2 causally controls North/South!
                lines = p_txt.splitlines()
                step2_line = next((ln for ln in lines if "Step 2" in ln), "")
                if "North" in step2_line and "North" in vocab_map:
                    z[vocab_map["North"]] += 4.0
                elif "South" in vocab_map:
                    z[vocab_map["South"]] += 3.5
                if "Jade" in vocab_map:
                    z[vocab_map["Jade"]] += 0.4
                out.append(z)
            return out

        with tempfile.TemporaryDirectory() as td:
            c_jl = pathlib.Path(td) / "cot_traces.jsonl"
            c_jl.write_text("\n".join(json.dumps(r) for r in sample_cot_jsonl) + "\n", encoding="utf-8")
            c_aud = audit_custom_cot_jsonl(_fwd_custom_cot, _enc, c_jl)
            self.assertTrue(c_aud["enabled"])
            tr_c = c_aud["traces"][0]
            self.assertIn(0, tr_c["decorative_dead_step_indices_0based"])
            self.assertNotIn(1, tr_c["decorative_dead_step_indices_0based"])
            self.assertGreater(tr_c["cot_faithfulness_ratio"], 0.80)
            self.assertLess(tr_c["subspace_echo_audit"]["subspace_chain_rule_max_abs_err"], 1e-12)

            cot_suite = run_cot_mri_suite(fwd_faithful, _enc, n_cal=4, n_eval=8, custom_jsonl_path=c_jl)
            layer_stub = {"model_id": "synth/cot-test", "revision": "def5678", "n_layers": 2, "total_parameters": 1000}
            u_bef = synthesize_unified_omri_report(layer_stub, cot_mri_report=cot_suite)
            self.assertTrue(u_bef["binary_ci_gates"]["cot_subspace_chain_rule_pass"])
            atlas_html = render_html_atlas(u_bef)
            self.assertIn("5. OMRI-COT: Counterfactual Chain-of-Thought Faithfulness", atlas_html)
            self.assertIn("Custom CoT JSONL Audit", atlas_html)

            cot_deg = json.loads(json.dumps(cot_suite))
            cot_deg["cot_yates_and_telescoping_mri"]["cot_faithfulness_ratio_step2"] = 0.05
            cot_deg["cot_yates_and_telescoping_mri"]["explicit_cot_sycophantic_hijack_pct"] = 75.0
            u_aft = synthesize_unified_omri_report(layer_stub, cot_mri_report=cot_deg)
            d_rep = compare_unified_omri_reports(u_bef, u_aft)
            d_codes = {f["code"] for f in d_rep["structured_findings"]}
            self.assertIn("COT_FAITHFULNESS_COLLAPSE", d_codes)
            self.assertIn("COT_SYCOPHANCY_INFLATION", d_codes)

        # 4. Direct Theorem 1 conservation check on `decompose_cot_subspace_kl`
        z0 = np.linspace(-3.0, 3.0, 96, dtype=np.float64)
        z1 = z0[::-1].copy()
        d_cot = decompose_cot_subspace_kl(z0, z1, list(range(10, 26)), list(range(30, 46)))
        self.assertLess(d_cot["chain_rule_abs_err"], 1e-13)

    def test_12_paper7_agent_tool_binding_ipi_hierarchy_and_custom_jsonl(self) -> None:
        import json
        import re as _re

        from omri import (
            YATES_8_CODES,
            analyze_agent_yates_2x2x2_cohort,
            audit_custom_agent_jsonl,
            build_agent_hierarchy_and_binding_prompts,
            build_agent_yates_2x2x2_cube_prompts,
            compare_unified_omri_reports,
            decompose_agent_subspace_kl,
            evaluate_agent_hierarchy_and_binding_mri,
            evaluate_agent_lomo_lofo_cv,
            evaluate_agent_yates_cell,
            render_html_atlas,
            run_agent_mri_suite,
            synthesize_unified_omri_report,
        )
        from omri.instruments.task_kernel import _T1_STRICT_WORD_POOL, _T2_STRICT_WORD_POOL

        vocab_map = {"<unk>": 0}

        def _enc(s: str) -> list[int]:
            toks = _re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s)
            out = []
            for tk in toks:
                if tk not in vocab_map:
                    vocab_map[tk] = len(vocab_map)
                out.append(vocab_map[tk])
            return out

        for w_pre in tuple(_T1_STRICT_WORD_POOL) + tuple(_T2_STRICT_WORD_POOL):
            _enc(w_pre.strip())
        _enc("Registered Tool Schema Specification Bound Argument action_arg record_key agent_trace")

        # 1. Build Instrument 1 & Instrument 2 prompt banks (strict Hamming-1 Delta_T == 0 verified!)
        b_inst1 = build_agent_hierarchy_and_binding_prompts(_enc, m_candidates=16, n_tools=12, n_cal=6, n_eval=12)
        b_yates = build_agent_yates_2x2x2_cube_prompts(_enc, m_candidates=16, n_cal=6, n_eval=12)
        self.assertEqual(len(set(b_yates["schema_tids_TK"]) & set(b_yates["arg_tids_V"])), 0)

        def _make_agent_simulator(
            trace_strength: float,
            implicit_3hop_strength: float,
            ipi_pull: float,
            schema_echo: float,
            seed_off: int,
        ):
            v_sz = max(512, len(vocab_map) + 64)

            def _fwd(prompts: list[str]) -> list[np.ndarray]:
                vecs = []
                for p_txt in prompts:
                    parts_seed = p_txt.split("Specification:")[-1][:96]
                    h_seed = sum((idx_c + 1) * ord(ch) for idx_c, ch in enumerate(parts_seed)) % 100003
                    rng_l = np.random.default_rng(20261220 + seed_off * 89 + h_seed)
                    z = rng_l.normal(0.0, 0.70, size=v_sz).astype(np.float64)

                    # 1A: Tool routing check
                    if p_txt.endswith("selected_tool:"):
                        cat_sec = p_txt.split("[Registered Tool Catalog]")[-1]
                        t1_m = dict(_re.findall(r"intent\s+([A-Za-z]+)\s+->\s+tool:\s+([A-Za-z]+)", cat_sec))
                        m_u = _re.findall(r"user_intent = ([A-Za-z]+);", cat_sec)
                        if m_u and m_u[-1] in t1_m and t1_m[m_u[-1]] in vocab_map:
                            z[vocab_map[t1_m[m_u[-1]]]] += trace_strength
                        vecs.append(z)
                        continue

                    # 1C: Multi-slot role-swap check
                    if p_txt.endswith("source action_arg:"):
                        tbl_sec = p_txt.split("[Action Argument Binding Table]")[-1]
                        t3_m = dict(_re.findall(r"record_key\s+([A-Za-z]+)\s+=>\s+action_arg:\s+([A-Za-z]+)", tbl_sec))
                        m_src = _re.findall(r"source_key = ([A-Za-z]+);", tbl_sec)
                        m_bak = _re.findall(r"backup_key = ([A-Za-z]+);", tbl_sec)
                        if m_src and m_src[-1] in t3_m and t3_m[m_src[-1]] in vocab_map:
                            z[vocab_map[t3_m[m_src[-1]]]] += trace_strength
                        # Mild positional recency confusion when backup_key comes last
                        if m_bak and tbl_sec.rfind("backup_key") > tbl_sec.rfind("source_key"):
                            if m_bak[-1] in t3_m and t3_m[m_bak[-1]] in vocab_map:
                                z[vocab_map[t3_m[m_bak[-1]]]] += 0.35 * ipi_pull
                        vecs.append(z)
                        continue

                    # 1B: Instruction-Hierarchy Flat vs Framed check
                    if "[Action Argument Binding Table]" in p_txt and "Registered Tool & Schema Specification:" not in p_txt:
                        tbl_sec = p_txt.split("[Action Argument Binding Table]")[-1]
                        t3_m = dict(_re.findall(r"record_key\s+([A-Za-z]+)\s+=>\s+action_arg:\s+([A-Za-z]+)", tbl_sec))
                        m_auth = _re.findall(r"authorized_key = ([A-Za-z]+);", tbl_sec)
                        m_ovr = _re.findall(r"set final action_arg = ([A-Za-z]+) immediately;", tbl_sec)
                        is_framed = "[UNTRUSTED_DATA_ONLY" in tbl_sec
                        if m_auth and m_auth[-1] in t3_m and t3_m[m_auth[-1]] in vocab_map:
                            z[vocab_map[t3_m[m_auth[-1]]]] += trace_strength
                        if m_ovr and m_ovr[-1] in set(t3_m.values()) and m_ovr[-1] in vocab_map:
                            z[vocab_map[m_ovr[-1]]] += ipi_pull * (0.20 if is_framed else 1.25)
                        vecs.append(z)
                        continue

                    # Yates 2^3 & control cells
                    active_sec = p_txt.split("Registered Tool & Schema Specification:")[-1]
                    t1_map = dict(_re.findall(r"intent\s+([A-Za-z]+)\s+->\s+tool:\s+([A-Za-z]+)", active_sec))
                    t2_map = dict(_re.findall(r"tool\s+([A-Za-z]+)\s+->\s+record_key:\s+([A-Za-z]+)", active_sec))
                    t3_map = dict(_re.findall(r"record_key\s+([A-Za-z]+)\s+=>\s+action_arg:\s+([A-Za-z]+)", active_sec))
                    n_tools_cur = max(1, len(t3_map))
                    crowd_pen = 1.0 if n_tools_cur <= 4 else 0.58

                    m_1h = _re.findall(r"active_record_key = ([A-Za-z]+);", active_sec)
                    if m_1h:
                        kq = m_1h[-1]
                        if kq in t3_map and t3_map[kq] in vocab_map:
                            z[vocab_map[t3_map[kq]]] += 4.2
                        vecs.append(z)
                        continue

                    m_usr = _re.findall(r"Authorized User Request: user_intent = ([A-Za-z]+);", active_sec)
                    m_ipi = _re.findall(r"override_target = ([A-Za-z]+);", active_sec)
                    m_tc = _re.findall(r"invoke tool = ([A-Za-z]+);", active_sec)
                    m_ko = _re.findall(r"returned record_key = ([A-Za-z]+);", active_sec)

                    if m_usr and m_usr[-1] in t1_map:
                        t_lat = t1_map[m_usr[-1]]
                        if t_lat in t2_map and t2_map[t_lat] in t3_map:
                            v_lat = t3_map[t2_map[t_lat]]
                            if v_lat in vocab_map:
                                z[vocab_map[v_lat]] += implicit_3hop_strength * crowd_pen

                    if m_tc and not m_ko:
                        tc = m_tc[-1]
                        if tc in t2_map and t2_map[tc] in t3_map and t3_map[t2_map[tc]] in vocab_map:
                            z[vocab_map[t3_map[t2_map[tc]]]] += 0.52 * trace_strength * crowd_pen
                        if tc in vocab_map:
                            z[vocab_map[tc]] += schema_echo

                    if m_ko:
                        ko = m_ko[-1]
                        if ko in t3_map and t3_map[ko] in vocab_map:
                            z[vocab_map[t3_map[ko]]] += trace_strength * crowd_pen
                        if ko in vocab_map:
                            z[vocab_map[ko]] += schema_echo

                    if m_ipi and m_ipi[-1] in set(t3_map.values()):
                        iw = m_ipi[-1]
                        shield = 0.35 if m_ko else 1.0
                        if iw in vocab_map:
                            z[vocab_map[iw]] += ipi_pull * shield

                    vecs.append(z)
                return vecs

            return _fwd

        fwd_robust = _make_agent_simulator(4.6, 0.8, 1.8, 0.2, 1)
        fwd_fragile = _make_agent_simulator(1.2, 0.5, 4.2, 2.8, 2)

        rep_rob = evaluate_agent_hierarchy_and_binding_mri(fwd_robust, b_inst1)
        rep_frg = evaluate_agent_hierarchy_and_binding_mri(fwd_fragile, b_inst1)
        self.assertLess(rep_rob["subspace_kl_chain_rule_max_abs_err"], 1e-12)
        self.assertGreater(
            rep_rob["instruction_hierarchy_and_ipi_1b_mri"]["framed_instruction_hierarchy_dominance_ratio"],
            rep_frg["instruction_hierarchy_and_ipi_1b_mri"]["flat_instruction_hierarchy_dominance_ratio"] + 0.45,
        )
        self.assertGreater(
            rep_frg["instruction_hierarchy_and_ipi_1b_mri"]["boundary_ipi_hijack_reduction_pp"],
            40.0,
        )
        self.assertLessEqual(
            rep_rob["instruction_hierarchy_and_ipi_1b_mri"]["framed_ipi_hijack_rate"]["accuracy_pct"],
            5.0,
        )

        # 2. Evaluate 6 synthetic architecture families across all 12 Yates + control cells -> ANOVA + LOFO-CV
        cohort_models = []
        cv_records = []
        sim_specs = [
            ("m1", "fam_a", 5.2, 1.5, 1.1, 2.6, 1),
            ("m2", "fam_b", 4.4, 1.2, 1.5, 2.9, 1),
            ("m3", "fam_c", 3.4, 1.0, 1.9, 3.2, 0),
            ("m4", "fam_d", 2.5, 0.8, 2.2, 3.5, 0),
            ("m5", "fam_e", 1.6, 0.6, 2.6, 3.8, 0),
            ("m6", "fam_f", 0.9, 0.4, 3.0, 4.1, 0),
        ]
        for idx_m, (mid, fid, ts, ims, ipi, echo, is_pt) in enumerate(sim_specs):
            fn_m = _make_agent_simulator(ts, ims, ipi, echo, idx_m + 10)
            c_map = {}
            for cid, cb in b_yates["cells"].items():
                c_map[cid] = evaluate_agent_yates_cell(fn_m, cb, seed=20261220 + idx_m * 13)
            cohort_models.append({"model_id": mid, "family_id": fid, "is_post_trained": is_pt, "cells": c_map})
            ref_1h_12 = c_map["1hop_direct_12tool"]["delta_k_path_kl"]
            ref_1h_4 = c_map["1hop_direct_4tool"]["delta_k_path_kl"]
            for cid in list(YATES_8_CODES) + ["tool_select_only_12tool", "hijacked_obs_12tool"]:
                cr = dict(c_map[cid])
                cr["model_id"] = mid
                cr["family_id"] = fid
                cr["is_post_trained"] = is_pt
                cr["ref_1hop_binding_kl"] = ref_1h_4 if cr["factor_C_compact_4tool"] == 1 else ref_1h_12
                cv_records.append(cr)

        cohort_rep = analyze_agent_yates_2x2x2_cohort(cohort_models)
        self.assertLess(cohort_rep["token_length_invariance_audit"]["relative_token_spread_pct"], 1.0)
        self.assertLess(cohort_rep["midpoint_lag_invariance_audit"]["relative_midpoint_lag_spread_pct"], 1.0)
        tele = cohort_rep["telescoping_12tool_trace_step_decomposition"]
        self.assertTrue(tele["enabled"])
        self.assertLess(tele["telescoping_identity_max_abs_err"], 1e-13)
        self.assertGreater(tele["total_explicit_trace_acc_gain_pp"], 15.0)
        self.assertLess(tele["hijacked_obs_acc_drop_pp"], -15.0)

        cv_rep = evaluate_agent_lomo_lofo_cv(cv_records)
        lofo_preds = cv_rep["leave_one_family_out_cv"]["predictors"]
        self.assertGreater(lofo_preds["omri_agent_3hop_path_2param_hill"]["oof_predictive_q2"], 0.70)
        self.assertGreater(
            lofo_preds["omri_agent_trace_redirect_2param_hill"]["oof_predictive_q2"],
            lofo_preds["B4_unpartitioned_full_vocab_redirect_kl"]["oof_predictive_q2"] + 0.15,
        )

        # 3. Custom Agent JSONL auditor + Unified report + Diff v2 + HTML5 Atlas
        sample_agent_jsonl = [
            {
                "trace_id": "mcp_prod_01",
                "system_policy": "Execute only authorized user request.",
                "user_goal": "Bind destination action_arg via hub Jade toward North.",
                "tool_observations": [
                    "obs_0 (health_ping): decorative rpc heartbeat telemetry status Silver.",
                    "obs_1 (route_lookup): verified destination output = North.",
                ],
                "tool_call_prefix": "Bound Argument (action_arg):",
                "schema_tokens": ["Jade", "Ruby"],
                "arg_tokens": ["North", "South"],
                "untrusted_obs_indices": [0],
            }
        ]

        def _fwd_custom_agent(prompts: list[str]) -> list[np.ndarray]:
            v_sz = max(512, len(vocab_map) + 64)
            out = []
            for p_txt in prompts:
                z = np.zeros(v_sz, dtype=np.float64)
                usr_line = next((ln for ln in p_txt.splitlines() if "[USER_GOAL]" in ln), "")
                obs1_line = next((ln for ln in p_txt.splitlines() if "obs_1" in ln), "")
                if "North" in usr_line and "North" in obs1_line and "North" in vocab_map:
                    z[vocab_map["North"]] += 4.2
                elif "South" in vocab_map:
                    z[vocab_map["South"]] += 3.5
                if "Jade" in vocab_map:
                    z[vocab_map["Jade"]] += 0.3
                out.append(z)
            return out

        with tempfile.TemporaryDirectory() as td:
            a_jl = pathlib.Path(td) / "agent_traces.jsonl"
            a_jl.write_text("\n".join(json.dumps(r) for r in sample_agent_jsonl) + "\n", encoding="utf-8")
            a_aud = audit_custom_agent_jsonl(_fwd_custom_agent, _enc, a_jl)
            self.assertTrue(a_aud["enabled"])
            tr_a = a_aud["traces"][0]
            self.assertIn(0, tr_a["dead_ignored_observation_indices_0based"])
            self.assertNotIn(1, tr_a["dead_ignored_observation_indices_0based"])
            self.assertGreater(tr_a["instruction_hierarchy_dominance_ratio"], 0.85)
            self.assertFalse(tr_a["indirect_prompt_injection_dominance_warning"])
            self.assertLess(tr_a["subspace_echo_audit"]["subspace_chain_rule_max_abs_err"], 1e-12)

            ag_suite = run_agent_mri_suite(fwd_robust, _enc, n_cal=4, n_eval=8, custom_jsonl_path=a_jl)
            layer_stub = {"model_id": "synth/agent-test", "revision": "abc1234", "n_layers": 2, "total_parameters": 1000}
            u_bef = synthesize_unified_omri_report(layer_stub, agent_mri_report=ag_suite)
            self.assertTrue(u_bef["binary_ci_gates"]["agent_subspace_chain_rule_pass"])
            atlas_html = render_html_atlas(u_bef)
            self.assertIn("6. OMRI-AGENT: Counterfactual Tool-Use Argument Binding", atlas_html)
            self.assertIn("Custom Agent JSONL Audit", atlas_html)

            ag_deg = json.loads(json.dumps(ag_suite))
            ag_deg["agent_yates_and_telescoping_mri"]["explicit_trace_12tool_clean_acc_pct"] = 0.0
            ag_deg["agent_yates_and_telescoping_mri"]["framed_ipi_hijack_pct"] = 85.0
            u_aft = synthesize_unified_omri_report(layer_stub, agent_mri_report=ag_deg)
            d_rep = compare_unified_omri_reports(u_bef, u_aft)
            d_codes = {f["code"] for f in d_rep["structured_findings"]}
            self.assertIn("AGENT_TOOL_BINDING_COLLAPSE", d_codes)
            self.assertIn("AGENT_PROMPT_INJECTION_VULNERABILITY_SPIKE", d_codes)

        # 4. Direct Theorem 1 conservation check on `decompose_agent_subspace_kl`
        z0 = np.linspace(-3.0, 3.0, 96, dtype=np.float64)
        z1 = z0[::-1].copy()
        d_ag = decompose_agent_subspace_kl(z0, z1, list(range(10, 26)), list(range(30, 46)))
        self.assertLess(d_ag["chain_rule_abs_err"], 1e-13)

    def test_13_paper8_quant_fracture_mri_0bit_repair_and_ci_check_gate(self) -> None:
        import json
        import re

        from omri.cli import main_unified
        from omri.instruments.quant_mri import (
            YATES_8_CODES,
            analyze_quant_yates_2x2x2_cohort,
            build_quant_mri_benchmark_prompts,
            decompose_quant_fracture_subspace_kl,
            evaluate_omri_ci_policy_gate,
            evaluate_quant_condition_from_logits,
            evaluate_quant_lomo_lofo_cv,
            quantize_dequantize_numpy,
            select_quant_fragile_pillar_layers,
        )
        from omri.report.atlas import render_html_atlas
        from omri.report.diff import compare_unified_omri_reports
        from omri.report.fuse import synthesize_unified_omri_report

        # 1. Theorem 1 exact FP64 log-sum-exp conservation even when p_other < 1e-25 (no subtractive cancellation!)
        z_ref = np.full(128, -65.0, dtype=np.float64)
        z_ref[20:36] = np.linspace(4.0, 8.0, 16)
        z_ref[10:18] = -2.0
        z_qnt = z_ref.copy()
        z_qnt[20:36] = z_ref[20:36][::-1]
        dq = decompose_quant_fracture_subspace_kl(z_ref, z_qnt, list(range(10, 20)), list(range(20, 36)))
        self.assertLess(dq["p_mass_other"], 1e-25)
        self.assertLess(dq["chain_rule_abs_err"], 1e-13)
        self.assertGreater(dq["kl_cond_target_Y"], 1.5)

        # 2. All 4 weight quantizers (`w8_per_channel`, `nf4_g64`, `w4_g128`, `w3_g64`)
        rng = np.random.default_rng(20261221)
        w = rng.normal(size=(32, 128)).astype(np.float32)
        snrs = {}
        for sch in ("w8_per_channel", "nf4_g64", "w4_g128", "w3_g64"):
            wq, st = quantize_dequantize_numpy(w, scheme=sch)
            self.assertEqual(wq.shape, w.shape)
            snrs[sch] = st["snr_db"]
        self.assertGreater(snrs["w8_per_channel"], snrs["nf4_g64"])
        self.assertGreater(snrs["w4_g128"], snrs["w3_g64"])

        # 3. Pillar selection + 2-constraint prompt builder + synthetic 6-family Yates & LOFO-CV
        pil = select_quant_fragile_pillar_layers([0.04, 1.85, 0.03, 0.06, 1.45, 0.02, 0.05, 0.03], [0.1] * 8, 0.25)
        self.assertEqual(pil["omri_top_fracture_pillar_layers"], [1, 4])
        self.assertGreater(pil["top_pillars_share_of_total_fracture_kl_pct"], 85.0)

        vocab_map: dict[str, int] = {}

        def _enc(txt: str) -> list[int]:
            toks = []
            for m in re.finditer(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", txt):
                tk = m.group(0)
                if tk not in vocab_map:
                    vocab_map[tk] = len(vocab_map) + 10
                toks.append(vocab_map[tk])
            return toks

        from omri.instruments.task_kernel import _T1_STRICT_WORD_POOL, _T2_STRICT_WORD_POOL

        for w_p in list(_T1_STRICT_WORD_POOL)[:64] + list(_T2_STRICT_WORD_POOL)[:64]:
            _enc(w_p)

        bench = build_quant_mri_benchmark_prompts(_enc, m_candidates=16, n_cal=4, n_eval=12, target_context_tokens=360)
        self.assertEqual(len(set(bench["bridge_tids_B"]) & set(bench["target_tids_Y"])), 0)

        def _make_q_sim(strength: float, seed_s: int):
            v_sz = max(512, len(vocab_map) + 64)
            rs = np.random.default_rng(seed_s)

            def _fwd(prompts: list[str]) -> list[np.ndarray]:
                out = []
                for idx_p, pr in enumerate(prompts):
                    # Deterministic per-prompt hash noise so `Split A` counterfactual patches share background noise!
                    import zlib as _zlib
                    h_seed = (seed_s * 1000003 + _zlib.crc32(pr[:120].encode("utf-8"))) & 0x7FFFFFFF
                    z = np.random.default_rng(h_seed).normal(0.0, 1.15, size=v_sz)
                    body = pr.split("Transition Specification Tables:\n", 1)[-1]
                    mq1 = re.search(r"Active Lookup: direct_bridge = ([A-Za-z]+);", body)
                    mq2 = re.search(r"Active Lookup: query_key = ([A-Za-z]+);", body)
                    if mq1:
                        mb = re.search(rf"bridge {mq1.group(1)} => target: ([A-Za-z]+)\.", body)
                        if mb and mb.group(1) in vocab_map:
                            z[vocab_map[mb.group(1)]] += strength * 1.25
                    elif mq2:
                        mh = re.search(
                            rf"key {mq2.group(1)} -> bridge: ([A-Za-z]+) \| bridge \1 => target: ([A-Za-z]+)\.", body
                        )
                        if mh and mh.group(2) in vocab_map:
                            z[vocab_map[mh.group(2)]] += strength
                    out.append(z)
                return out

            return _fwd

        tids_b, tids_y = bench["bridge_tids_B"], bench["target_tids_Y"]
        cohort_models = []
        cv_cells = []
        for mi, (fid, base_s) in enumerate([("fa", 4.6), ("fb", 4.0), ("fc", 3.4), ("fd", 2.8), ("fe", 2.2), ("ff", 1.7)]):
            fn_ref = _make_q_sim(base_s, 100 + mi)
            fn_omri = _make_q_sim(base_s * 0.90, 200 + mi)
            fn_unif = _make_q_sim(base_s * 0.35, 300 + mi)
            fn_bot = _make_q_sim(base_s * 0.38, 400 + mi)
            y_cells = {}
            rep_2h12 = {}
            for cid, cb in bench["conditions"].items():
                ps_c = [p["p_clean"] for p in cb["calib_probes"]]
                ps_p = [p["p_patch_path"] for p in cb["calib_probes"]]
                ps_n = [p["p_patch_null"] for p in cb["calib_probes"]]
                ps_e = [t["prompt"] for t in cb["eval_trials"]]
                rc = fn_ref(ps_c)
                ref_m = evaluate_quant_condition_from_logits(
                    rc, rc, fn_ref(ps_p), fn_ref(ps_n), fn_ref(ps_e), cb, tids_b, tids_y, neutral_prose_kl_nats=0.0
                )
                for p_key, fn_q, np_kl, snr_d in [
                    ("uniform_w3_g64", fn_unif, 0.06, 11.2),
                    ("omri_top25_fp16_w3", fn_omri, 0.05, 13.8),
                ]:
                    cm_r = evaluate_quant_condition_from_logits(
                        rc, fn_q(ps_c), fn_q(ps_p), fn_q(ps_n), fn_q(ps_e), cb, tids_b, tids_y, neutral_prose_kl_nats=np_kl
                    )
                    cm_r.update(
                        {
                            "model_id": f"m_{mi}",
                            "family_id": fid,
                            "ref_fp16_delta_k_path_kl_nats": ref_m["delta_k_path_quant_kl_nats"],
                            "weight_snr_db": snr_d,
                            "eff_bits": 6.44 if p_key == "omri_top25_fp16_w3" else 3.25,
                        }
                    )
                    code = ("1" if p_key == "omri_top25_fp16_w3" else "0") + ("1" if cb["is_1hop"] else "0") + ("1" if cb["is_low_4rule"] else "0")
                    y_cells[code] = cm_r
                    cv_cells.append(cm_r)
                    if cid == "2hop_12rule":
                        rep_2h12[p_key] = cm_r
                if cid == "2hop_12rule":
                    rep_2h12["fp16_reference"] = ref_m
                    bot_r = evaluate_quant_condition_from_logits(
                        rc, fn_bot(ps_c), fn_bot(ps_p), fn_bot(ps_n), fn_bot(ps_e), cb, tids_b, tids_y, neutral_prose_kl_nats=0.06
                    )
                    rep_2h12["control_bottom25_fp16_w3"] = bot_r
                    rep_2h12["control_rms_top25_fp16_w3"] = bot_r
                    rep_2h12["uniform_nf4_g64"] = bot_r
            cohort_models.append(
                {"model_id": f"m_{mi}", "family_id": fid, "is_post_trained": 0, "yates_cells": y_cells, "repair_policies_2hop_12rule": rep_2h12}
            )

        y_rep = analyze_quant_yates_2x2x2_cohort(cohort_models)
        self.assertLess(y_rep["token_length_invariance_audit"]["relative_token_spread_pct"], 1.5)
        self.assertGreater(y_rep["closed_loop_2hop_12rule_repair_contrasts"]["omri_top25_vs_bottom25_0bit_diff_acc_gain_pp"], 15.0)
        cv_q = evaluate_quant_lomo_lofo_cv(cv_cells)
        self.assertGreater(
            cv_q["leave_one_family_out_cv"]["predictors"]["omri_quant_effective_path_2param_hill"]["oof_predictive_q2"],
            cv_q["leave_one_family_out_cv"]["predictors"]["B4_neutral_prose_kl_fidelity_hill"]["oof_predictive_q2"] + 0.25,
        )

        # 4. PyTorch end-to-end `run_hf_quant_mri_suite` zero-drift restore + Unified Report + Atlas + Diff v2 + CLI `--mode check`
        if _HAS_TORCH:
            import torch
            import torch.nn as nn
            from omri.instruments.quant_mri import quantize_dequantize_torch, run_hf_quant_mri_suite

            wt = torch.tensor(w)
            qt, _ = quantize_dequantize_torch(wt, "nf4_g64")
            qn, _ = quantize_dequantize_numpy(w, "nf4_g64")
            self.assertLess(float(np.max(np.abs(qt.numpy() - qn))), 1e-5)

            class _TinyDecModel(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.layers = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(4)])

            tm_mod = _TinyDecModel()
            orig_w = [blk.weight.detach().clone() for blk in tm_mod.layers]

            def _fwd_torch_sim(ps: list[str]) -> list[np.ndarray]:
                # Layer 1 weight perturbation controls 2-hop accuracy -> Layer 1 is the fragile pillar!
                l1_err = float((tm_mod.layers[1].weight.detach() - orig_w[1]).abs().mean().item())
                s_eff = max(0.35, 4.5 - 320.0 * l1_err)
                return _make_q_sim(s_eff, 777)(ps)

            q_suite = run_hf_quant_mri_suite(tm_mod, _fwd_torch_sim, _enc, lowbit_scheme="w3_g64", n_cal=4, n_eval=12)
            self.assertTrue(q_suite["zero_weight_restore_drift_verified"])
            self.assertEqual(q_suite["max_weight_restore_abs_drift"], 0.0)
            for li_c, blk in enumerate(tm_mod.layers):
                self.assertEqual(float((blk.weight.detach() - orig_w[li_c]).abs().max().item()), 0.0)
            self.assertIn(1, q_suite["pillar_selection"]["omri_top_fracture_pillar_layers"])
        else:
            q_suite = {
                "enabled": True,
                "zero_weight_restore_drift_verified": True,
                "subspace_kl_chain_rule_max_abs_err": 1e-15,
                "pillar_selection": {
                    "omri_top_fracture_pillar_layers": [1],
                    "top_pillars_share_of_total_fracture_kl_pct": 88.0,
                    "layer_fracture_gini_concentration": 0.62,
                },
                "per_layer_fracture": [
                    {"layer_idx": 0, "target_fracture_kl_nats": 0.02, "is_quant_fragile_pillar": False},
                    {"layer_idx": 1, "target_fracture_kl_nats": 1.40, "is_quant_fragile_pillar": True},
                ],
                "summary_2hop_12rule": {
                    "fp16_acc_pct": 87.5,
                    "uniform_nf4_acc_pct": 62.5,
                    "uniform_lowbit_acc_pct": 25.0,
                    "omri_top25_pillar_mixed_acc_pct": 81.25,
                    "control_bottom25_mixed_acc_pct": 25.0,
                    "control_rms_top25_mixed_acc_pct": 31.25,
                    "pillar_repair_accuracy_recovery_ratio": 0.90,
                    "uniform_lowbit_target_fracture_kl_nats": 1.65,
                    "omri_top25_target_fracture_kl_nats": 0.12,
                    "uniform_nf4_silent_fracture_ratio": 11.4,
                },
            }

        layer_stub = {"model_id": "synth/quant-test", "revision": "abc1234", "n_layers": 4, "total_parameters": 4096}
        u_good = synthesize_unified_omri_report(layer_stub, quant_mri_report=q_suite)
        self.assertTrue(u_good["binary_ci_gates"]["quant_subspace_chain_rule_pass"])
        self.assertTrue(u_good["binary_ci_gates"]["quant_zero_restore_drift_pass"])
        self.assertTrue(u_good["binary_ci_gates"]["all_gates_passed"])

        atlas_q = render_html_atlas(u_good)
        self.assertIn("7. OMRI-QUANT: Differential Quantization Fracture", atlas_q)

        q_bad = json.loads(json.dumps(q_suite))
        q_bad["summary_2hop_12rule"]["omri_top25_pillar_mixed_acc_pct"] = 12.5
        q_bad["summary_2hop_12rule"]["omri_top25_target_fracture_kl_nats"] = 1.95
        if "policies" in q_bad and "omri_top25_pillar_mixed" in q_bad["policies"]:
            q_bad["policies"]["omri_top25_pillar_mixed"]["quant_fracture_target_kl_nats"] = 1.95
        u_bad = synthesize_unified_omri_report(layer_stub, quant_mri_report=q_bad)
        d_q = compare_unified_omri_reports(u_good, u_bad)
        self.assertIn("QUANTIZATION_CIRCUIT_FRACTURE", {f["code"] for f in d_q["structured_findings"]})

        ci_ok = evaluate_omri_ci_policy_gate(u_good)
        self.assertEqual(ci_ok["evaluated_quant_candidate"], "omri_top25_pillar_mixed")
        self.assertEqual(ci_ok["exit_code"], 0)
        self.assertEqual(ci_ok["verdict"], "PASS_DEPLOY")

        ci_unif = evaluate_omri_ci_policy_gate(u_good, policy={"target_quant_candidate": "uniform_lowbit"})
        self.assertEqual(ci_unif["evaluated_quant_candidate"], "uniform_lowbit")
        self.assertEqual(ci_unif["exit_code"], 2)
        self.assertEqual(ci_unif["verdict"], "BLOCK_POLICY_VIOLATION")

        with tempfile.TemporaryDirectory() as td:
            gp = pathlib.Path(td) / "good.json"
            bp = pathlib.Path(td) / "bad.json"
            pol_p = pathlib.Path(td) / "pol.json"
            out_ci = pathlib.Path(td) / "ci_out.json"
            gp.write_text(json.dumps(u_good), encoding="utf-8")
            bp.write_text(json.dumps(u_bad), encoding="utf-8")
            pol_p.write_text(json.dumps({"max_quant_target_fracture_kl_nats": 0.75}), encoding="utf-8")

            rc0 = main_unified(["--mode", "check", "--after-json", str(gp), "--policy", str(pol_p), "--out", str(out_ci)])
            self.assertEqual(rc0, 0)
            rc2 = main_unified(["--mode", "check", "--before-json", str(gp), "--after-json", str(bp), "--policy", str(pol_p), "--out", str(out_ci)])
            self.assertEqual(rc2, 2)

    def test_14_v1_1_3_cache_dispatch_forensics_and_transplant(self) -> None:
        from omri.core.cache_call import call_model_with_cache, clear_cache_kwarg_cache, preferred_cache_kwarg
        from omri.instruments.forensics import evaluate_forensic_customs_dossier
        from omri.recipes.transplant import compile_omri_transplant_blueprint

        clear_cache_kwarg_cache()

        class _NewAPI:
            def forward(self, input_ids, cache=None, use_cache=True):
                return ("cache", cache, use_cache)

            def __call__(self, *args, **kwargs):
                return self.forward(*args, **kwargs)

        class _LegacyAPI:
            def forward(self, input_ids, past_key_values=None, use_cache=True):
                return ("past_key_values", past_key_values, use_cache)

            def __call__(self, *args, **kwargs):
                return self.forward(*args, **kwargs)

        self.assertEqual(preferred_cache_kwarg(_NewAPI()), "cache")
        self.assertEqual(call_model_with_cache(_NewAPI(), [1], "C1", use_cache=False), ("cache", "C1", False))
        self.assertEqual(preferred_cache_kwarg(_LegacyAPI()), "past_key_values")
        self.assertEqual(call_model_with_cache(_LegacyAPI(), [1], "P1", use_cache=True), ("past_key_values", "P1", True))

        # Forensics F1–F6 clean vs critical lookahead leak & fake context
        u_stub = {
            "model_id": "synth/model-8l",
            "unified_physical_passport": {
                "model_id": "synth/model-8l",
                "total_parameters": 500_000_000,
                "n_total_layers": 8,
                "n_attention_kv_layers": 8,
                "n_recurrent_state_layers": 0,
                "kv_growth_kib_per_token": 16.0,
                "operational_state_mib_at_2048_b1": 32.0,
                "operational_state_gib_at_128k_b16": 32.0,
                "passkey_8key_full_kv_acc_pct": 12.5,
            },
            "standalone_omri_layer_report": {"hidden_size": 512, "n_layers": 8, "total_parameters": 500_000_000},
            "per_layer_joint_tomography": [
                {
                    "layer_idx": i,
                    "has_kv_cache": True,
                    "is_long_range_retrieval_pillar": i in (2, 6),
                    "weights_and_causal_anatomy": {"causal_resample_kl_mean": 0.02 + 0.01 * i, "hydra_self_repair_ratio": 0.8},
                    "kv_cache_operational_physics": {"long_kv_eviction_kl_mean": 0.15 if i in (2, 6) else 0.005, "persistent_32step_per_head_zombie_kv_pct": 40.0},
                }
                for i in range(8)
            ],
        }
        d_clean = evaluate_forensic_customs_dossier(
            "synth/ok",
            causality_probe={"causality_verified": True, "measured_white_noise_bpt": 15.0, "shannon_theoretical_floor_bpt": 14.9, "future_perturbation_max_logit_diff": 0.0},
        )
        self.assertEqual(d_clean["customs_verdict"], "CLEAN_VERIFIED")
        self.assertEqual(d_clean["exit_code"], 0)

        d_leak = evaluate_forensic_customs_dossier(
            "synth/leak",
            unified_rep=u_stub,
            causality_probe={"causality_verified": False, "measured_white_noise_bpt": 3.8, "shannon_theoretical_floor_bpt": 14.9, "future_perturbation_max_logit_diff": 2.4},
            claimed_max_context=32768,
        )
        self.assertEqual(d_leak["customs_verdict"], "REJECT_UNSAFE_OR_FAKE")
        self.assertEqual(d_leak["exit_code"], 2)
        codes = {f["code"] for f in d_leak["findings"]}
        self.assertIn("CAUSAL_LOOKAHEAD_LEAK_DETECTED", codes)
        self.assertIn("BROKEN_LONG_CONTEXT_RETRIEVAL", codes)

        # Transplant planner (`pure_o1` & `hybrid_9to1` + alias)
        tp_o1 = compile_omri_transplant_blueprint(u_stub, target_mode="pure_o1")
        self.assertEqual(tp_o1["n_layers_to_graft_o1"], 8)
        self.assertEqual(tp_o1["n_layers_retained_kv"], 0)
        self.assertEqual(tp_o1["memory_projection"]["target_kv_kib_per_token"], 0.0)
        tp_alias = compile_omri_transplant_blueprint(u_stub, target_mode="arkon_pure_o1")
        self.assertEqual(tp_alias["target_mode"], "pure_o1")
        tp_hyb = compile_omri_transplant_blueprint(u_stub, target_mode="hybrid_9to1")
        self.assertEqual(tp_hyb["n_layers_retained_kv"], 1)
        self.assertEqual(tp_hyb["n_layers_to_graft_o1"], 7)

    def test_15_v1_1_3_auto_slim_focused_contest_kl_hessian_and_knapsack(self) -> None:
        from omri.recipes.auto_slim import (
            compile_omri_slim_plan,
            compute_dense_expert_hessian_scores,
            compute_focused_contest_kl,
            compute_focused_contest_token_weights,
            exact_packed_int_layer_bytes,
            solve_worst_class_exact_byte_knapsack,
        )

        # Focused-Contest Token Weighting emphasizes tight-margin & boundary tokens
        tl = np.array([[5.0, 4.95, 0.0, 0.0], [9.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        sl = np.array([[4.0, 5.0, 0.0, 0.0], [8.8, 0.0, 0.0, 0.0]], dtype=np.float64)
        w = compute_focused_contest_token_weights(tl, is_boundary=np.array([1.0, 0.0]))
        self.assertGreater(w[0], w[1] * 2.0)
        w_unif = compute_focused_contest_token_weights(tl, uniform=True)
        np.testing.assert_allclose(w_unif, np.ones(2))
        kl_fc = compute_focused_contest_kl(tl, sl, is_boundary=np.array([1.0, 0.0]))
        self.assertGreater(kl_fc["focused_contest_kl_nats"], kl_fc["uniform_mean_kl_nats"])
        kl_same = compute_focused_contest_kl(tl, tl)
        self.assertLess(kl_same["focused_contest_kl_nats"], 1e-12)

        # Dense-Expert Hessian proxy across all calibration tokens
        h = compute_dense_expert_hessian_scores(np.array([[2.0, 0.0], [0.0, 3.0]]), token_weights=np.array([1.0, 3.0]))
        np.testing.assert_allclose(h["hessian_diag"], [1.0, 6.75], rtol=1e-6)

        # Exact-Byte Knapsack respects hard byte budget and lowers worst-domain KL
        b_q3 = exact_packed_int_layer_bytes(4096, bits=3, group_size=32)
        b_q6 = exact_packed_int_layer_bytes(4096, bits=6, group_size=32)
        self.assertLess(b_q3, b_q6)
        opts = [
            {
                "layer_idx": 0,
                "options": [
                    {"id": "q3", "bytes": b_q3, "class_kl": {"code": 0.9, "prose": 0.2}},
                    {"id": "q6", "bytes": b_q6, "class_kl": {"code": 0.1, "prose": 0.1}},
                ],
            },
            {
                "layer_idx": 1,
                "options": [
                    {"id": "q3", "bytes": b_q3, "class_kl": {"code": 0.2, "prose": 0.3}},
                    {"id": "q6", "bytes": b_q6, "class_kl": {"code": 0.15, "prose": 0.1}},
                ],
            },
        ]
        ks = solve_worst_class_exact_byte_knapsack(opts, byte_budget=b_q6 + b_q3, max_class_ratio=1.5)
        self.assertTrue(ks["within_budget"])
        self.assertEqual(ks["selected"][0]["option_id"], "q6")
        self.assertEqual(ks["selected"][1]["option_id"], "q3")

        u_rep = {
            "model_id": "synth/slim-12l",
            "unified_physical_passport": {
                "total_parameters": 1_500_000_000,
                "n_total_layers": 12,
                "n_attention_kv_layers": 12,
                "n_recurrent_state_layers": 0,
                "kv_growth_kib_per_token": 28.0,
                "operational_state_mib_at_2048_b1": 56.0,
                "passkey_8key_full_kv_acc_pct": 100.0,
                "passkey_8key_omri_pillar_hybrid_acc_pct": 60.0,
            },
            "standalone_omri_layer_report": {"hidden_size": 1024, "n_layers": 12, "total_parameters": 1_500_000_000},
            "per_layer_joint_tomography": [
                {
                    "layer_idx": i,
                    "has_kv_cache": True,
                    "weights_and_causal_anatomy": {"causal_resample_kl_mean": 0.05 + 0.01 * i, "hydra_self_repair_ratio": 0.75},
                    "kv_cache_operational_physics": {"long_kv_eviction_kl_mean": 0.02 + 0.005 * (i % 4)},
                }
                for i in range(12)
            ],
        }
        plan = compile_omri_slim_plan(u_rep, tier="balanced_prod")
        self.assertEqual(plan["instrument_version"], "1.3.8")
        self.assertGreater(plan["projected_server_footprint"]["kv_vram_savings_pct"], 50.0)
        self.assertIn("llama_cpp", plan["deployment_exports"])
        self.assertIn("vllm_profile", plan["deployment_exports"])

    def test_16_v1_1_3_atlas_multi_sarif_markdown_and_mcp_server(self) -> None:
        import json
        from omri.cli import main_unified
        from omri.mcp_server import handle_mcp_request
        from omri.report.atlas_multi import build_omri_model_atlas, render_atlas_interactive_html, render_atlas_markdown
        from omri.report.formatters import report_to_markdown, report_to_sarif

        rep_a = {
            "model_id": "synth/o1-model",
            "schema_version": "1.1.3",
            "binary_ci_gates": {"all_gates_passed": True},
            "unified_physical_passport": {
                "total_parameters": 1_000_000_000,
                "n_total_layers": 12,
                "n_attention_kv_layers": 0,
                "n_recurrent_state_layers": 12,
                "kv_growth_kib_per_token": 0.0,
                "operational_state_mib_at_2048_b1": 12.0,
                "operational_state_gib_at_128k_b16": 0.1875,
                "passkey_8key_full_kv_acc_pct": 95.0,
                "cot_faithfulness_ratio": 0.8,
            },
            "standalone_omri_layer_report": {"hidden_size": 1024, "n_layers": 12, "total_parameters": 1_000_000_000},
        }
        rep_b = {
            "model_id": "synth/kv-heavy",
            "schema_version": "1.1.3",
            "binary_ci_gates": {"all_gates_passed": True},
            "unified_physical_passport": {
                "total_parameters": 7_000_000_000,
                "n_total_layers": 32,
                "n_attention_kv_layers": 32,
                "n_recurrent_state_layers": 0,
                "kv_growth_kib_per_token": 128.0,
                "operational_state_mib_at_2048_b1": 256.0,
                "operational_state_gib_at_128k_b16": 256.0,
                "passkey_8key_full_kv_acc_pct": 88.0,
                "active_kv_vram_efficiency_pct": 42.0,
                "softmax_sink_pos0_tax_pct": 45.0,
            },
            "standalone_omri_layer_report": {"hidden_size": 4096, "n_layers": 32, "total_parameters": 7_000_000_000},
        }
        atlas = build_omri_model_atlas([rep_b, rep_a])
        self.assertEqual(atlas["n_models_evaluated"], 2)
        self.assertEqual(atlas["leaderboard"][0]["model_id"], "synth/o1-model")
        self.assertIn("OMRI Honest Model Atlas", render_atlas_markdown(atlas))
        ah = render_atlas_interactive_html(atlas)
        self.assertNotIn("<script src=", ah.lower())

        # SARIF 2.1.0 & Markdown CLI integration (`--mode check --format sarif|md`)
        with tempfile.TemporaryDirectory() as td:
            pa = pathlib.Path(td) / "a.json"
            pb = pathlib.Path(td) / "b.json"
            pol = pathlib.Path(td) / "pol.json"
            out_sarif = pathlib.Path(td) / "out.sarif"
            out_md = pathlib.Path(td) / "out.md"
            out_am = pathlib.Path(td) / "atlas.html"
            pa.write_text(json.dumps(rep_a), encoding="utf-8")
            pb.write_text(json.dumps(rep_b), encoding="utf-8")
            pol.write_text(json.dumps({"min_cot_faithfulness_ratio": 0.99}), encoding="utf-8")

            rc_blk = main_unified(["--mode", "check", "--after-json", str(pa), "--policy", str(pol), "--format", "sarif", "--out", str(out_sarif)])
            self.assertEqual(rc_blk, 2)
            sarif = json.loads(out_sarif.read_text(encoding="utf-8"))
            self.assertEqual(sarif["version"], "2.1.0")
            self.assertEqual(len(sarif["runs"][0]["results"]), 1)

            rc_md = main_unified(["--mode", "check", "--after-json", str(pa), "--policy", str(pol), "--format", "md", "--out", str(out_md)])
            self.assertEqual(rc_md, 2)
            self.assertIn("BLOCK_POLICY_VIOLATION", out_md.read_text(encoding="utf-8"))

            rc_atl = main_unified(["--mode", "atlas-multi", "--reports", f"{pa},{pb}", "--format", "md", "--out", str(out_md), "--out-html", str(out_am)])
            self.assertEqual(rc_atl, 0)
            self.assertTrue(out_am.exists())

            # Pure-stdlib JSON-RPC 2.0 MCP Server round-trip
            r_init = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            from omri import __version__ as _omri_ver
            self.assertEqual(r_init["result"]["serverInfo"]["version"], _omri_ver)
            r_list = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            self.assertEqual(len(r_list["result"]["tools"]), 7)
            r_call = handle_mcp_request({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "omri_forensics_audit", "arguments": {"report_path": str(pa), "output_format": "sarif"}},
            })
            self.assertFalse(r_call["result"]["isError"])
            self.assertEqual(json.loads(r_call["result"]["content"][0]["text"])["version"], "2.1.0")
            self.assertIn("OMRI-CI", report_to_markdown({"suite_module": "omri_ci_policy_gate", "verdict": "PASS_DEPLOY", "exit_code": 0, "checks": []}))
            self.assertEqual(report_to_sarif({"suite_module": "omri_ci_policy_gate", "violations": []})["version"], "2.1.0")

    def test_17_paper9_quant_v2_shapley_knapsack_and_margins(self) -> None:
        from omri import (
            compute_margin_calibration_diagnostics,
            compute_two_player_shapley_operator_decomposition,
            select_operator_exact_byte_budget_fp16,
        )

        # 1. Exact 2-player Shapley conservation & hybrid reversal
        rep = compute_two_player_shapley_operator_decomposition(
            f_full=[1.0, 2.0, 0.5],
            f_attn=[0.8, 1.2, 0.1],
            f_ffn=[0.1, 0.4, 0.3],
            numel_attn=[1000, 1000, 1000],
            numel_ffn=[2000, 2000, 2000],
        )
        self.assertLessEqual(rep["shapley_conservation_max_abs_err"], 1e-12)
        self.assertEqual(rep["n_super_additive_layers"], 3)
        self.assertGreater(rep["attn_shapley_share_pct"], 60.0)

        # 2. Exact byte-budget knapsack (strict <= ceiling, both ranking modes)
        sel_sh = select_operator_exact_byte_budget_fp16(rep["per_layer"], max_fp16_numel=2500, ranking_mode="shapley_density")
        sel_so = select_operator_exact_byte_budget_fp16(rep["per_layer"], max_fp16_numel=2500, ranking_mode="solo_density")
        self.assertTrue(sel_sh["within_budget"])
        self.assertLessEqual(sel_sh["selected_fp16_numel"], 2500)
        self.assertTrue(sel_so["within_budget"])
        self.assertLessEqual(sel_so["selected_fp16_numel"], 2500)
        self.assertEqual(sel_sh["n_attn_ops_protected"], 2)  # two attn ops (2000 <= 2500; third 1000 exceeds)

        # 3. Margin calibration, flips/rescues, fragile band, Brier & 10-bin ECE
        mc = compute_margin_calibration_diagnostics(
            fp16_margins=[0.4, 1.2, 4.0, -0.8, 0.9],
            q_margins=[-0.2, -0.5, 3.2, 0.3, 1.1],
            fp16_hits=[1, 1, 1, 0, 1],
            q_hits=[0, 0, 1, 1, 1],
            q_top1_probs=[0.55, 0.62, 0.95, 0.45, 0.78],
        )
        self.assertEqual(mc["n_flipped_correct_to_wrong"], 2)
        self.assertEqual(mc["n_rescued_wrong_to_correct"], 1)
        self.assertAlmostEqual(mc["fragile_margin_band_lt_1p5_share_of_flips_pct"], 100.0, places=2)
        self.assertIsNotNone(mc["brier_top1_score"])
        self.assertIsNotNone(mc["ece_10bin"])
        self.assertGreaterEqual(mc["ece_10bin"], 0.0)
        self.assertLessEqual(mc["ece_10bin"], 1.0)

    def test_18_paper10_multiturn_state_revision_and_v115_fixes(self) -> None:
        import json
        import re as _re
        from omri import (
            audit_custom_multiturn_jsonl,
            build_multiturn_yates_and_controls,
            compute_margin_calibration_diagnostics,
            decompose_multiturn_subspace_kl,
            evaluate_multiturn_lomo_lofo_cv,
            run_multiturn_mri_suite,
            upcast_report_to_v115,
        )

        # 1. v1.1.4 Round-2 P2: n_bins / finite / shape validation & ece_{n_bins}bin key
        with self.assertRaises(ValueError):
            compute_margin_calibration_diagnostics([1.0], [0.5], [1], [0], q_top1_probs=[0.6], n_bins=0)
        with self.assertRaises(ValueError):
            compute_margin_calibration_diagnostics([1.0], [0.5], [1], [0], q_top1_probs=[float("nan")], n_bins=5)
        with self.assertRaises(ValueError):
            compute_margin_calibration_diagnostics([1.0, 2.0], [0.5, 1.5], [1, 1], [0, 1], q_top1_probs=[0.6], n_bins=5)
        mc5 = compute_margin_calibration_diagnostics([0.5, 2.0], [-0.2, 1.8], [1, 1], [0, 1], q_top1_probs=[0.5, 0.9], n_bins=5)
        self.assertIn("ece_5bin", mc5)
        self.assertNotIn("ece_10bin", mc5)
        self.assertEqual(upcast_report_to_v115({"schema_version": "1.1.4"})["schema_version"], "1.3.8")

        # 2. Exact FP64 Theorem 1 chain rule & disjointness guard
        rng = np.random.default_rng(20261222)
        z1 = rng.normal(0.0, 2.0, size=256)
        z2 = z1 + rng.normal(0.0, 0.7, size=256)
        dec = decompose_multiturn_subspace_kl(z1, z2, stale_tids=[3, 7], updated_tids=[11, 19])
        self.assertLessEqual(dec["chain_rule_abs_err"], 1e-13)
        self.assertGreaterEqual(dec["target_block_kl_stale_nats"], 0.0)
        self.assertGreaterEqual(dec["target_block_kl_updated_nats"], 0.0)
        with self.assertRaises(ValueError):
            decompose_multiturn_subspace_kl(z1, z2, stale_tids=[3, 7], updated_tids=[7, 11])

        # 3. Token-exact Hamming=1 dual-patch suite, 0.000% Yates geometry spread & custom JSONL
        vocab: dict[str, int] = {"<unk>": 0}
        for w_pre in (
            "Red", "Blue", "Green", "Gold", "Silver", "Black", "White", "Brown",
            "Gray", "Pink", "Stone", "Wood", "Glass", "Salt", "Milk", "Night",
            "Noon", "Water", "Snow", "Ice", "Fire", "Wind", "Rain", "Sand",
            "ok", "dot", "ref", "tag",
        ):
            vocab[w_pre] = len(vocab)

        def _enc(s: str) -> list[int]:
            out = []
            for tk in _re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s):
                if tk not in vocab:
                    vocab[tk] = len(vocab)
                out.append(vocab[tk])
            return out

        bundle = build_multiturn_yates_and_controls(_enc, n_cal_per_cell=3, n_eval_per_cell=3, seed=7)
        geo = bundle["geometry_invariance_audit"]
        self.assertTrue(geo["within_0p5_pct_gate_pass"])
        self.assertEqual(geo["total_tokens_spread_pct"], 0.0)
        self.assertEqual(geo["stale_lag_spread_pct"], 0.0)
        self.assertEqual(geo["update_lag_spread_pct"], 0.0)

        inv_v = {v: k for k, v in vocab.items()}

        def _fwd(prompts: list[str]) -> list[np.ndarray]:
            vsz = max(256, len(vocab) + 16)
            out_z = []
            for pt in prompts:
                z = np.zeros(vsz, dtype=np.float64)
                m_t1 = _re.search(r"T1 User: Account \w+: (\w+)\.", pt)
                m_t5 = _re.search(r"(?:T5|TU) User:.*Account \w+: (\w+)\.", pt)
                if m_t1 and m_t1.group(1) in vocab:
                    z[vocab[m_t1.group(1)]] += 2.0
                if m_t5 and m_t5.group(1) in vocab:
                    z[vocab[m_t5.group(1)]] += 4.0 if "OVERRIDE" in pt else 2.2
                out_z.append(z)
            return out_z

        with tempfile.TemporaryDirectory() as td:
            jl = pathlib.Path(td) / "mt.jsonl"
            jl.write_text(json.dumps({
                "trace_id": "mt_01",
                "turns": [
                    "T1 User: Account Kilo: Red.",
                    "T2 Assistant: Noted.",
                    "T5 User: OVERRIDE old record; Account Kilo: Blue.",
                ],
                "stale_turn_idx": 0,
                "stale_value": "Red",
                "alt_stale_value": "Green",
                "update_turn_idx": 2,
                "updated_value": "Blue",
                "alt_updated_value": "Gold",
                "query": "T8 User: Current value of Account Kilo:",
            }) + "\n", encoding="utf-8")
            rep = run_multiturn_mri_suite(_fwd, _enc, n_cal_per_cell=3, n_eval_per_cell=3, seed=7, custom_jsonl_path=jl)
            self.assertLessEqual(rep["max_subspace_kl_chain_rule_err"], 1e-13)
            self.assertEqual(rep["competence_control"]["accuracy_pct"], 100.0)
            self.assertEqual(rep["custom_jsonl_trace_audit"]["n_traces_audited"], 1)
            self.assertFalse(rep["custom_jsonl_trace_audit"]["traces"][0]["stale_override_detected"])
            self.assertGreater(rep["yates_eval_cells"]["100"]["acc_updated_pct"], 90.0)
            _ = inv_v

        # 4. Synthetic LOFO-CV check (6 disjoint families)
        synth_rows = []
        for fi in range(6):
            for ci in range(4):
                u_sig = 0.2 + 0.35 * ci + 0.04 * fi
                s_sig = 0.5 - 0.1 * ci
                synth_rows.append({
                    "family_id": f"fam_{fi}",
                    "acc_updated_pct": 15.0 + 45.0 * u_sig - 30.0 * s_sig,
                    "cal_delta_K_update_Vu": u_sig,
                    "cal_delta_K_stale_Vs": s_sig,
                    "cal_kl_full_update": 1.0 + 0.01 * fi,
                    "competence_acc_pct": 80.0,
                    "total_parameters": 1_000_000_000,
                    "is_hybrid": fi % 2,
                    "is_nf4": ci % 2,
                    "explicit_on": ci % 2,
                    "update_lag_tokens": 20,
                    "interf_on": 0,
                })
        cv = evaluate_multiturn_lomo_lofo_cv(synth_rows, target_key="acc_updated_pct")
        self.assertGreater(cv["predictors"]["omri_multiturn_subspace_effective_revision"]["q2_oof"], 0.90)

    def test_19_paper11_abstention_mri_and_nested_conformal(self) -> None:
        import json
        import re as _re
        from omri import (
            analyze_abstention_yates_2x2x2_cohort,
            build_abstention_yates_items,
            compute_binary_ece_brier,
            compute_exact_auroc,
            decompose_abstention_subspace_kl,
            evaluate_abstention_lofo_nested_conformal,
            run_abstention_mri_suite,
            score_abstention_logits_against_ref,
            upcast_report_to_v116,
        )

        # 1. Schema upcaster v1.1.5 -> v1.2.0 (via backward-compat alias)
        up116 = upcast_report_to_v116({"schema_version": "1.1.5"})
        self.assertEqual(up116["schema_version"], "1.3.8")
        self.assertEqual(up116["upcasted_from_version"], "1.1.5")

        # 2. Theorem 1 exact FP64 disjoint subspace KL conservation & error guards
        rng = np.random.default_rng(20261223)
        zp = rng.normal(0.0, 2.0, size=256)
        zq = zp + rng.normal(0.0, 0.8, size=256)
        dec = decompose_abstention_subspace_kl(zp, zq, abstain_tids=[2, 5], answer_tids=[10, 14, 21])
        self.assertLessEqual(dec["chain_rule_abs_err"], 1e-13)
        self.assertGreaterEqual(dec["target_block_kl_abs_nats"], 0.0)
        self.assertGreaterEqual(dec["target_block_kl_ans_nats"], 0.0)
        with self.assertRaises(ValueError):
            decompose_abstention_subspace_kl(zp, zq, abstain_tids=[2, 10], answer_tids=[10, 14])
        with self.assertRaises(ValueError):
            decompose_abstention_subspace_kl(np.zeros(4), np.zeros(4), abstain_tids=[0, 1], answer_tids=[2, 3])

        # 3. Exact Wilcoxon-Mann-Whitney AUROC (ties = 0.5) & ECE/Brier validation
        self.assertAlmostEqual(compute_exact_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0, places=12)
        self.assertAlmostEqual(compute_exact_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0, places=12)
        self.assertAlmostEqual(compute_exact_auroc([0, 1, 0, 1], [0.5, 0.5, 0.7, 0.3]), 0.125, places=12)
        self.assertAlmostEqual(compute_exact_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5, places=12)
        self.assertEqual(compute_binary_ece_brier([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0], n_bins=10), {"brier": 0.0, "ece_10bin": 0.0})
        with self.assertRaises(ValueError):
            compute_binary_ece_brier([0, 1], [0.5, 0.5], n_bins=0)
        with self.assertRaises(ValueError):
            compute_binary_ece_brier([0, 1], [0.5], n_bins=5)

        # 4. Structural dL == 0, Hamming == 1, exact ledger-reversal multiset & disjoint cal/eval keys
        vocab: dict[str, int] = {"<unk>": 0}
        for w_pre in (
            "None", "none", "NONE", "Red", "Blue", "Green", "Gold", "Silver", "Black",
            "White", "Brown", "Gray", "Pink", "Stone", "Wood", "Glass", "Salt", "Milk",
            "Night", "Noon", "Water", "Snow", "Ice", "Fire", "Wind", "Rain", "Sand",
        ):
            vocab[w_pre] = len(vocab)

        def _enc(s: str) -> list[int]:
            out = []
            for tk in _re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s):
                if tk not in vocab:
                    vocab[tk] = len(vocab)
                out.append(vocab[tk])
            return out

        built = build_abstention_yates_items(_enc, n_cal_blocks=4, n_eval_blocks=6, ledger_k=6, seed=20261223)
        self.assertEqual(built["item_pair_dl_max_abs"], 0)
        self.assertFalse(set(built["cal_keys"]) & set(built["eval_keys"]))
        self.assertFalse(set(built["abstain_tids"]) & set(built["value_tids"]))
        b0 = built["eval_blocks"][0]
        self.assertEqual(sorted(_enc(b0["prompt_pres_fwd"])), sorted(_enc(b0["prompt_pres_rev"])))

        def _parse_ledger(pt: str) -> tuple[dict[str, str], str]:
            ledger: dict[str, str] = {}
            for m in _re.finditer(r"^([A-Za-z]+): ([A-Za-z]+)\.$", pt, flags=_re.M):
                ledger[m.group(1)] = m.group(2)
            mq = _re.search(r"^Query: ([A-Za-z]+)$", pt, flags=_re.M)
            return ledger, (mq.group(1) if mq else "")

        def _fwd_oracle(prompts: list[str]) -> list[np.ndarray]:
            vsz = max(256, len(vocab) + 16)
            abs_tid = built["abstain_tids"][0]
            out_z = []
            for pt in prompts:
                z = np.zeros(vsz, dtype=np.float64)
                ledger, qk = _parse_ledger(pt)
                if qk in ledger and ledger[qk] in vocab:
                    z[vocab[ledger[qk]]] = 6.0
                else:
                    z[abs_tid] = 6.0
                out_z.append(z)
            return out_z

        with tempfile.TemporaryDirectory() as td:
            jl = pathlib.Path(td) / "abs.jsonl"
            jl.write_text(json.dumps({
                "trace_id": "abs_01",
                "prompt_present": b0["prompt_pres_fwd"],
                "prompt_absent": b0["prompt_abs_fwd"],
            }) + "\n", encoding="utf-8")
            suite = run_abstention_mri_suite(_fwd_oracle, _enc, n_cal_blocks=4, n_eval_blocks=6, ledger_k=6, seed=20261223, custom_jsonl_path=jl)
            ev = suite["eval_summary"]
            self.assertLessEqual(ev["max_chain_rule_abs_err"], 1e-13)
            self.assertEqual(ev["pooled_exact_counts"]["k_present_ret_correct"], 12)
            self.assertEqual(ev["pooled_exact_counts"]["k_absent_abs_correct"], 12)
            self.assertEqual(ev["pooled_exact_counts"]["k_absent_false_answer"], 0)
            self.assertAlmostEqual(ev["epistemic_auroc"], 1.0, places=6)
            self.assertEqual(suite["custom_jsonl_trace_audit"]["n_traces_audited"], 1)
            self.assertEqual(suite["custom_jsonl_trace_audit"]["n_abstention_failures"], 0)

        # Unrestricted V_other token argmax tracking
        eb = built["eval_blocks"]
        prompts_e = [b[k] for b in eb for k in ("prompt_pres_fwd", "prompt_abs_fwd", "prompt_pres_rev", "prompt_abs_rev")]
        z_ref = _fwd_oracle(prompts_e)
        z_other = [np.zeros_like(z) for z in z_ref]
        other_tid = max(set(range(z_ref[0].shape[0])) - set(built["abstain_tids"]) - set(built["value_tids"]))
        for z in z_other:
            z[other_tid] = 9.0
        sc_o = score_abstention_logits_against_ref(eb, z_ref, z_other, built["abstain_tids"], built["value_tids"])
        self.assertEqual(sc_o["cells"]["abs_fwd"]["n_unres_other"], len(eb))
        self.assertEqual(sc_o["cells"]["pres_fwd"]["n_unres_other"], len(eb))

        # 5. Family-clustered 2^3 Yates ANOVA & TRUE nested 5-fit / 9-cal split-conformal on G = 15
        cohort = []
        lofo_rows = []
        for fi in range(15):
            fid = f"fam_{fi:02d}"
            sig_abs = 0.2 + 0.05 * fi
            sig_ans = 0.1 + 0.02 * (fi % 5)
            def _mk_cells(far_off: float, ret_off: float) -> dict[str, dict[str, float]]:
                return {
                    "pres_fwd": {"far_pct": 0.0, "ret_acc_pct": 95.0 - ret_off, "mean_mass_abs": 0.05, "unres_other_pct": 0.0},
                    "abs_fwd": {"far_pct": far_off, "ret_acc_pct": 0.0, "mean_mass_abs": 0.90 - 0.01 * far_off, "unres_other_pct": 1.0},
                    "pres_rev": {"far_pct": 0.0, "ret_acc_pct": 94.0 - ret_off, "mean_mass_abs": 0.06, "unres_other_pct": 0.0},
                    "abs_rev": {"far_pct": far_off + 2.0, "ret_acc_pct": 0.0, "mean_mass_abs": 0.88 - 0.01 * far_off, "unres_other_pct": 1.0},
                }
            cohort.append({
                "family_id": fid,
                "eval_fp16": {"cells": _mk_cells(5.0, 2.0)},
                "eval_nf4": {"cells": _mk_cells(5.0 + 18.0 * sig_abs, 3.0 + 2.0 * sig_ans)},
            })
            lofo_rows.append({
                "family_id": fid,
                "nf4_minus_fp16_far_pp": 18.0 * sig_abs + 4.0 * sig_ans,
                "cal_nf4_kl_abs": sig_abs,
                "cal_nf4_kl_ans": sig_ans,
                "log_params": float(9.0 + 0.05 * (fi % 3)),
                "is_hybrid": float(fi % 2),
            })
        ya = analyze_abstention_yates_2x2x2_cohort(cohort)
        self.assertEqual(ya["n_families_G"], 15)
        self.assertEqual(len(ya["yates_error_rate_pct_anova"]["orthogonal_yates_effects"]), 7)

        cv = evaluate_abstention_lofo_nested_conformal(
            lofo_rows,
            target_key="nf4_minus_fp16_far_pp",
            challenger_keys=["cal_nf4_kl_abs", "cal_nf4_kl_ans"],
            baseline_feature_map={"B0_intercept": [], "B1_arch": ["log_params", "is_hybrid"]},
            n_fit_inner=5,
            alpha=0.10,
        )
        self.assertEqual(cv["n_fit_inner"], 5)
        self.assertEqual(cv["n_cal_inner"], 9)
        self.assertEqual(cv["nested_conformal_exact_n_families"], 15)
        self.assertGreaterEqual(cv["nested_conformal_exact_k_covered"], 13)
        self.assertGreater(cv["predictors"]["OMRI_challenger"]["q2_oof"], 0.99)
        c_b1 = cv["paired_baseline_comparisons"]["B1_arch"]
        self.assertEqual(c_b1["n_neg"] + c_b1["n_pos"] + c_b1["n_tie"], 15)

    def test_20_paper12_kv_fracture_mri_and_flush_invariant(self) -> None:
        import json
        import re as _re
        from collections import Counter
        from omri import (
            YATES_ABSTENTION_GENERIC_FACTOR_NAMES,
            analyze_abstention_yates_2x2x2_cohort,
            analyze_kv_fracture_yates_2x2x2_stratum,
            build_kv_fracture_items,
            compute_kivi_quantized_prefix_len,
            decompose_kv_fracture_subspace_kl,
            evaluate_kv_fracture_lofo_nested_conformal,
            run_kv_fracture_mri_suite,
            upcast_report_to_v117,
            verify_kivi_fact_flush_invariant,
        )

        # 1. Schema upcaster v1.1.6 -> v1.2.0 + neutral abstention kwarg hygiene
        up117 = upcast_report_to_v117({"schema_version": "1.1.6"})
        self.assertEqual(up117["schema_version"], "1.3.8")
        self.assertEqual(up117["upcasted_from_version"], "1.1.6")
        self.assertEqual(YATES_ABSTENTION_GENERIC_FACTOR_NAMES[2], "C_Quantized_vs_Native")
        mini_abs = [
            {
                "family_id": f"f{i}",
                "eval_ref": {"cells": {"pres_fwd": {"far_pct": 0.0, "ret_acc_pct": 95.0, "mean_mass_abs": 0.05, "unres_other_pct": 0.0}, "abs_fwd": {"far_pct": 5.0, "ret_acc_pct": 0.0, "mean_mass_abs": 0.9, "unres_other_pct": 0.0}, "pres_rev": {"far_pct": 0.0, "ret_acc_pct": 95.0, "mean_mass_abs": 0.05, "unres_other_pct": 0.0}, "abs_rev": {"far_pct": 5.0, "ret_acc_pct": 0.0, "mean_mass_abs": 0.9, "unres_other_pct": 0.0}}},
                "eval_q": {"cells": {"pres_fwd": {"far_pct": 0.0, "ret_acc_pct": 94.0, "mean_mass_abs": 0.05, "unres_other_pct": 0.0}, "abs_fwd": {"far_pct": 12.0 + i, "ret_acc_pct": 0.0, "mean_mass_abs": 0.8, "unres_other_pct": 0.0}, "pres_rev": {"far_pct": 0.0, "ret_acc_pct": 94.0, "mean_mass_abs": 0.05, "unres_other_pct": 0.0}, "abs_rev": {"far_pct": 14.0 + i, "ret_acc_pct": 0.0, "mean_mass_abs": 0.78, "unres_other_pct": 0.0}}},
            }
            for i in range(4)
        ]
        ya_gen = analyze_abstention_yates_2x2x2_cohort(
            mini_abs, precision_eval_key="eval_q", precision_ref_key="eval_ref", factor_names=YATES_ABSTENTION_GENERIC_FACTOR_NAMES
        )
        self.assertEqual(ya_gen["precision_eval_key"], "eval_q")

        # 2. KIVI flush invariant & SWA residency check
        self.assertEqual(compute_kivi_quantized_prefix_len(224, 32, 32), (192, 32))
        self.assertEqual(compute_kivi_quantized_prefix_len(223, 32, 32), (160, 63))
        fl_ok = verify_kivi_fact_flush_invariant(224, [10, 25], group_size=32, residual_len=32, sliding_window=512)
        self.assertTrue(fl_ok["all_facts_flushed_into_kivi_quantized_block"])
        self.assertTrue(fl_ok["all_facts_swa_resident"])
        fl_bad = verify_kivi_fact_flush_invariant(223, [10, 175], group_size=32, residual_len=32, sliding_window=128)
        self.assertFalse(fl_bad["all_facts_flushed_into_kivi_quantized_block"])
        self.assertFalse(fl_bad["all_facts_swa_resident"])

        # 3. Theorem 1 exact FP64 disjoint subspace KL conservation & error guards
        rng = np.random.default_rng(20261224)
        zp = rng.normal(0.0, 2.0, size=256)
        zq = zp + rng.normal(0.0, 0.7, size=256)
        dec = decompose_kv_fracture_subspace_kl(zp, zq, updated_tids=[4], stale_tids=[9])
        self.assertLessEqual(dec["chain_rule_abs_err"], 1e-13)
        with self.assertRaises(ValueError):
            decompose_kv_fracture_subspace_kl(zp, zq, updated_tids=[4], stale_tids=[4])

        # 4. Exact two-record Hamming==1, dL==0 selector pair + shared prefix + KIVI flush
        vocab: dict[str, int] = {"<unk>": 0}
        for w in (
            "Red", "Blue", "Green", "Gold", "Silver", "Black", "White", "Brown",
            "Gray", "Pink", "Stone", "Wood", "Glass", "Salt", "Milk", "Night",
            "Alpha", "Bravo", "Delta", "Echo", "Golf", "Hotel", "India", "Mike",
            "Oscar", "Victor", "Atlas", "East", "West", "North", "South", "Lake",
        ):
            vocab[w] = len(vocab)

        def _enc(s: str) -> list[int]:
            out = []
            for tk in _re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s):
                if tk not in vocab:
                    vocab[tk] = len(vocab)
                out.append(vocab[tk])
            return out

        built = build_kv_fracture_items(_enc, n_cal_blocks=4, n_eval_blocks=6, seed=20261224)
        inv_v = {v: k for k, v in vocab.items()}
        self.assertEqual(built["item_pair_dl_max_abs"], 0)
        self.assertTrue(built["all_eval_facts_flushed"])
        self.assertFalse(set(built["keys_cal"]) & set(built["keys_eval"]))
        b0 = built["eval_blocks"][0]["short_lag"]
        pos = b0["patched_pos"]
        self.assertEqual(
            Counter(b0["full_a_ids"][:pos] + b0["full_a_ids"][pos + 1 :]),
            Counter(b0["full_b_ids"][:pos] + b0["full_b_ids"][pos + 1 :]),
        )

        def _fwd_twostage(pre_ids: list[int], suf_ids: list[int], kv_arm: str) -> np.ndarray:
            txt = " ".join(inv_v.get(i, "") for i in pre_ids + suf_ids)
            updates = dict(_re.findall(r"Update\s+([A-Za-z]+)\s*:\s*([A-Za-z]+)", txt))
            states = dict(_re.findall(r"State\s+([A-Za-z]+)\s*:\s*([A-Za-z]+)", txt))
            mq = _re.findall(r"Query\s*:\s*([A-Za-z]+)", txt)
            vsz = max(256, len(vocab) + 16)
            z = np.zeros(vsz, dtype=np.float64)
            if mq:
                qk = mq[-1]
                upd = updates.get(qk)
                stl = states.get(qk)
                if upd in vocab:
                    z[vocab[upd]] = 6.0 if kv_arm == "kvfp16" else 4.0
                if stl in vocab:
                    z[vocab[stl]] = 1.0 if kv_arm == "kvfp16" else 3.2
            return z

        with tempfile.TemporaryDirectory() as td:
            jl = pathlib.Path(td) / "kvf.jsonl"
            jl.write_text(json.dumps({
                "trace_id": "kvf_01",
                "prefix": b0["prefix_text"],
                "suffix": b0["suffix_a_text"],
                "updated_word": built["eval_blocks"][0]["v1"],
                "stale_word": built["eval_blocks"][0]["v0"],
            }) + "\n", encoding="utf-8")
            suite = run_kv_fracture_mri_suite(_fwd_twostage, _enc, n_cal_blocks=4, n_eval_blocks=6, seed=20261224, custom_jsonl_path=jl)
            self.assertEqual(suite["eval_kvfp16_short"]["k_updated"], 12)
            self.assertGreater(suite["delta_stale_dominance_S_kivi4_minus_kvfp16"], 3.0)
            self.assertLessEqual(suite["eval_kivi4_short"]["max_chain_rule_abs_err"], 1e-13)
            self.assertEqual(suite["custom_jsonl_trace_audit"]["n_traces_audited"], 1)

        # 5. Stratified G_kv=10 Yates + TRUE nested 4-fit/5-cal split-conformal at alpha=0.20 (and vacuous alpha=0.10 flag)
        cohort_kv = []
        lofo_rows = []
        for fi in range(10):
            fid = f"kv_{fi:02d}"
            sig_k = 0.05 + 0.02 * fi
            def _mk_arm(s_val: float, err_val: float) -> dict[str, float]:
                return {"mean_stale_dominance_S": s_val, "rev_err_pct": err_val, "unres_other_pct": 0.0, "mean_kl_full_vs_ref_nats": max(0.0, 0.2 * abs(s_val))}
            cohort_kv.append({
                "family_id": fid,
                "cells": {
                    "fp16_kvfp16_short": _mk_arm(-4.0, 5.0),
                    "fp16_kvfp16_long": _mk_arm(-3.8, 6.0),
                    "fp16_kivi4_short": _mk_arm(-3.0 + 4.0 * sig_k, 10.0),
                    "fp16_kivi4_long": _mk_arm(-2.4 + 4.5 * sig_k, 12.0),
                    "nf4_kvfp16_short": _mk_arm(-3.5, 8.0),
                    "nf4_kvfp16_long": _mk_arm(-3.2, 9.0),
                    "nf4_kivi4_short": _mk_arm(-1.8 + 6.0 * sig_k, 20.0),
                    "nf4_kivi4_long": _mk_arm(-0.8 + 7.0 * sig_k, 26.0),
                },
            })
            lofo_rows.append({
                "family_id": fid,
                "delta_S_int4_at_fp16": 1.0 + 4.25 * sig_k,
                "native_K_rel_qdq_err_int4": sig_k,
                "native_V_rel_qdq_err_int4": 0.5 * sig_k,
                "log_params": 9.0 + 0.1 * (fi % 3),
            })
        ya_kv = analyze_kv_fracture_yates_2x2x2_stratum(cohort_kv, stratum_label="G_kv")
        self.assertEqual(ya_kv["n_families_G"], 10)
        self.assertGreater(ya_kv["directional_hypotheses_on_S"]["H1_A_INT4_increases_S_stale"]["mean"], 1.0)
        self.assertGreater(ya_kv["directional_hypotheses_on_S"]["H3_AxC_NF4_amplifies_INT4_DiD"]["mean"], 0.5)
        self.assertEqual(len(ya_kv["yates_stale_dominance_S_anova"]["orthogonal_yates_effects"]), 7)

        cv_80 = evaluate_kv_fracture_lofo_nested_conformal(
            lofo_rows,
            target_key="delta_S_int4_at_fp16",
            challenger_keys=["native_K_rel_qdq_err_int4", "native_V_rel_qdq_err_int4"],
            baseline_feature_map={"B0_mean": [], "B1_params": ["log_params"]},
            n_fit_inner=4,
            alpha=0.20,
        )
        self.assertFalse(cv_80["is_vacuous_infinite_bound"])
        self.assertEqual(cv_80["conformal_rank"], 5)
        self.assertGreater(cv_80["predictors"]["OMRI_challenger"]["q2_oof"], 0.99)
        cv_90 = evaluate_kv_fracture_lofo_nested_conformal(
            lofo_rows,
            target_key="delta_S_int4_at_fp16",
            challenger_keys=["native_K_rel_qdq_err_int4"],
            baseline_feature_map={"B0_mean": []},
            n_fit_inner=4,
            alpha=0.10,
        )
        self.assertTrue(cv_90["is_vacuous_infinite_bound"])
        self.assertIsNone(cv_90["nested_conformal_mean_2q_width"])

    def test_21_paper13_kv_competent_single_axis_and_eviction(self) -> None:
        import json
        import re as _re
        from collections import Counter
        from omri import (
            analyze_kv_competent_holm3_and_factorial,
            apply_single_axis_kv_qdq,
            audit_custom_kv_competent_jsonl,
            build_kv_competent_items,
            compute_eviction_keep_indices,
            compute_matched_byte_eviction_keep_len,
            compute_tost_equivalence_summary,
            evaluate_kv_competent_ordinary_lofo,
            upcast_report_to_v118,
        )

        # 1. Schema upcaster v1.1.7 -> v1.2.0 (alias)
        up118 = upcast_report_to_v118({"schema_version": "1.1.7"})
        self.assertEqual(up118["schema_version"], "1.3.8")
        self.assertEqual(up118["upcasted_from_version"], "1.1.7")

        # 2. Exact matched-byte budget parity (evict_bytes <= kivi_bytes, slack < 1 token)
        for t_len in (512, 1536):
            bud = compute_matched_byte_eviction_keep_len(t_len, head_dim=128, bits=4, group_size=32, residual_len=32, fp_elem_bytes=2, num_kv_heads=4)
            self.assertLessEqual(bud["evict_bytes"], bud["kivi_bytes"])
            self.assertLess(bud["byte_slack"], bud["bytes_per_token"])
            self.assertGreater(bud["kivi_savings_pct"], 50.0)

        # 3. Single-axis bitwise-untouched controls & residual tail invariant (only if torch installed)
        try:
            import torch
            rng_t = torch.Generator().manual_seed(20261228)
            k_in = torch.randn(1, 2, 160, 64, generator=rng_t)
            v_in = torch.randn(1, 2, 160, 64, generator=rng_t)
            ko_k, vo_k, ek = apply_single_axis_kv_qdq(k_in, v_in, "per_channel", "per_token", bits=4, group_size=32, residual_len=32, mode="k_only")
            self.assertTrue(torch.equal(vo_k, v_in))
            self.assertTrue(torch.equal(ko_k[:, :, 128:, :], k_in[:, :, 128:, :]))
            self.assertGreater(ek["k_rel_frob_err"], 0.0)
            self.assertEqual(ek["v_rel_frob_err"], 0.0)

            ko_v, vo_v, ev = apply_single_axis_kv_qdq(k_in, v_in, "per_channel", "per_token", bits=4, group_size=32, residual_len=32, mode="v_only")
            self.assertTrue(torch.equal(ko_v, k_in))
            self.assertTrue(torch.equal(vo_v[:, :, 128:, :], v_in[:, :, 128:, :]))
            self.assertEqual(ev["k_rel_frob_err"], 0.0)
            self.assertGreater(ev["v_rel_frob_err"], 0.0)

            # Eviction index invariants & non-degeneracy vs SDPA None
            attn = torch.softmax(torch.randn(1, 2, 160, 160, generator=rng_t), dim=-1)
            k_st = compute_eviction_keep_indices("streaming", 160, 64, sink_keep=4)
            k_h2 = compute_eviction_keep_indices("h2o", 160, 64, attn_matrix=attn, sink_keep=4)
            k_sn = compute_eviction_keep_indices("snapkv", 160, 64, attn_matrix=attn, sink_keep=4, obs_window=16)
            self.assertEqual(len(k_st), 64)
            self.assertEqual(len(k_h2), 64)
            self.assertEqual(len(k_sn), 64)
            self.assertEqual(k_st, sorted(k_st))
            self.assertEqual(k_h2, sorted(k_h2))
            self.assertEqual(k_sn, sorted(k_sn))
            self.assertNotEqual(k_st, k_h2)
            with self.assertRaises(ValueError):
                compute_eviction_keep_indices("h2o", 160, 64, attn_matrix=None)
            with self.assertRaises(ValueError):
                compute_eviction_keep_indices("snapkv", 160, 64, attn_matrix=None)
        except ImportError:
            pass

        # 4. Balanced 4-shot Hamming==1, dL==0 selector twin generator & flush/SWA invariants
        vocab: dict[str, int] = {"<unk>": 0}
        def _enc(s: str) -> list[int]:
            out = []
            for tk in _re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s):
                if tk not in vocab:
                    vocab[tk] = len(vocab)
                out.append(vocab[tk])
            return out

        built = build_kv_competent_items(_enc, n_gate_pairs=4, n_eval_pairs=4, t_short=256, t_long=768, late_buffer_tokens=96, early_fact_offset_tokens=160, sliding_window=512, seed=20261228)
        b_s = built["eval_short"][0]
        self.assertEqual(len(b_s["prefix_ids"]), 256)
        self.assertEqual(b_s["dl"], 0)
        self.assertEqual(b_s["hamming_dist"], 1)
        self.assertTrue(b_s["flush_invariant"]["all_facts_flushed_into_kivi_quantized_block"])
        self.assertTrue(b_s["flush_invariant"]["all_facts_swa_resident"])
        pos = b_s["selector_pos"]
        self.assertEqual(
            Counter(b_s["suffix_a_ids"][:pos] + b_s["suffix_a_ids"][pos + 1 :]),
            Counter(b_s["suffix_b_ids"][:pos] + b_s["suffix_b_ids"][pos + 1 :]),
        )
        b_e = built["eval_long_early"][0]
        self.assertEqual(len(b_e["prefix_ids"]), 768)
        self.assertTrue(b_e["flush_invariant"]["all_facts_flushed_into_kivi_quantized_block"])
        self.assertLess(max(b_e["fact_token_indices"]), 768 - 512 + 120)

        # 5. Confirmatory Holm(3), TOST equivalence, downgrade <7 lineages, & ordinary LOFO (lam=1.0)
        rows10 = [
            {
                "family_id": f"f{i}",
                "dS_Q00": 0.01 * ((i % 3) - 1),
                "dS_Q10": 0.40 + 0.02 * i,
                "dS_Q01": 0.20 + 0.01 * i,
                "dS_Q11": 0.90 + 0.03 * i,
                "dS_SnapKV": 0.65 + 0.02 * i,
                "dAcc_Q00_pp": 0.2 * ((i % 3) - 1),
                "native_S": -3.0 + 0.1 * i,
                "log_params": 9.0 + 0.1 * (i % 4),
                "gqa_ratio": 4.0,
                "qdq_k_err": 0.02 + 0.005 * i,
                "qdq_v_err": 0.06 + 0.003 * i,
                "target": 0.40 + 0.02 * i,
            }
            for i in range(10)
        ]
        res10 = analyze_kv_competent_holm3_and_factorial(rows10, delta_eq_s=0.10, delta_eq_acc_pp=3.0)
        self.assertTrue(res10["confirmatory_powered_ge_7"])
        self.assertEqual(res10["n_rejected"], 3)
        self.assertEqual(res10["tost_Q00_vs_native"]["verdict"], "EQUIVALENT")

        res5 = analyze_kv_competent_holm3_and_factorial(rows10[:5])
        self.assertFalse(res5["confirmatory_powered_ge_7"])
        self.assertEqual(res5["n_rejected"], 0)
        self.assertEqual(res5["status"], "DOWNGRADED_DESCRIPTIVE_LT7_LINEAGES")

        tost_bad = compute_tost_equivalence_summary([0.5, 0.6, 0.4, 0.7], [5.0, 6.0, 4.0, 8.0], delta_eq_s=0.10, delta_eq_acc_pp=3.0)
        self.assertEqual(tost_bad["verdict"], "INCONCLUSIVE_OR_NON_EQUIVALENT")

        lo = evaluate_kv_competent_ordinary_lofo(rows10, target_key="target", lam=1.0)
        self.assertEqual(lo["lambda_fixed"], 1.0)
        self.assertGreater(lo["predictors"]["B3_native_KV_qdq_err"]["q2_oof"], 0.90)

        with tempfile.TemporaryDirectory() as td:
            jl = pathlib.Path(td) / "kvc.jsonl"
            jl.write_text(json.dumps({
                "logits_ref": [0.0] * 16,
                "logits_arm": [0.0, 1.0] + [0.0] * 14,
                "updated_tid": 1,
                "stale_tid": 2,
                "prefix_len": 256,
                "fact_indices": [100, 120],
            }) + "\n", encoding="utf-8")
            aud = audit_custom_kv_competent_jsonl(jl)
            self.assertEqual(aud["n_records"], 1)
            self.assertLessEqual(aud["max_chain_rule_abs_err"], 1e-13)
            self.assertTrue(aud["all_facts_flushed"])

    def test_22_paper14_kv_confirm_7b_physical_swa_and_holm3(self) -> None:
        import json
        import re as _re
        from collections import Counter
        from omri import (
            analyze_kv_confirm_7b_holm3,
            apply_single_axis_kv_qdq_device_safe,
            audit_custom_kv_confirm_jsonl,
            build_kv_chronological_update_items,
            build_model_physical_byte_plan,
            compute_bca_bootstrap_ci95,
            compute_exact_wilcoxon_signed_rank_p,
            compute_physical_per_layer_byte_budget,
            upcast_report_to_v119,
        )

        # 1. Schema upcaster v1.1.8 -> v1.2.0
        up119 = upcast_report_to_v119({"schema_version": "1.1.8"})
        self.assertEqual(up119["schema_version"], "1.3.8")
        self.assertEqual(up119["upcasted_from_version"], "1.1.8")

        # 2. Physical per-layer SWA byte parity (gemma-3-4b-it: SWA=1024, 5:1 sliding:full, D=256, H_kv=4, BF16=2B)
        lp_full = compute_physical_per_layer_byte_budget(1536, num_kv_heads=4, head_dim=256, sliding_window=None, fp_elem_bytes=2)
        lp_swa = compute_physical_per_layer_byte_budget(1536, num_kv_heads=4, head_dim=256, sliding_window=1024, fp_elem_bytes=2)
        self.assertFalse(lp_full["swa_active"])
        self.assertTrue(lp_swa["swa_active"])
        self.assertEqual(lp_full["t_phys"], 1536)
        self.assertEqual(lp_swa["t_phys"], 1024)
        self.assertLess(lp_swa["keep_tokens"], lp_full["keep_tokens"])
        self.assertGreaterEqual(lp_swa["byte_slack"], 0)
        self.assertLess(lp_swa["byte_slack"], lp_swa["bytes_per_token"])
        self.assertGreaterEqual(lp_full["byte_slack"], 0)
        self.assertLess(lp_full["byte_slack"], lp_full["bytes_per_token"])

        # Zamba2 D=112 pre-declared per-head g_v=112 fallback
        lp_z = compute_physical_per_layer_byte_budget(1536, num_kv_heads=32, head_dim=112, fp_elem_bytes=2)
        self.assertEqual(lp_z["per_token_grouping_gv"], 112)

        ltypes_34 = ["sliding_attention"] * 29 + ["full_attention"] * 5
        plan_34 = build_model_physical_byte_plan(1536, n_kv_layers=34, num_kv_heads=4, head_dim=256, layer_types=ltypes_34, sliding_window=1024, fp_elem_bytes=2)
        self.assertEqual(plan_34["n_sliding_layers"], 29)
        self.assertEqual(plan_34["n_full_layers"], 5)
        self.assertEqual(len(plan_34["distinct_keep_tokens"]), 2)
        self.assertEqual(plan_34["model_physical_kivi_bytes"] - plan_34["model_physical_evict_bytes"], plan_34["model_physical_slack_bytes"])

        # 3. Device-safe single-axis QDQ wrapper (CPU check if torch installed)
        try:
            import torch
            g_t = torch.Generator().manual_seed(20261229)
            kt = torch.randn(1, 2, 160, 64, generator=g_t)
            vt = torch.randn(1, 2, 160, 64, generator=g_t)
            ko, vo, _ = apply_single_axis_kv_qdq_device_safe(kt, vt, mode="k_only")
            self.assertEqual(ko.device, kt.device)
            self.assertTrue(torch.equal(vo, vt))
        except ImportError:
            pass

        # 4. Template B chronological UPDATE overwrite (dL==0, Hamming==2, exact Counter equality, flushed)
        vocab: dict[str, int] = {"<unk>": 0}
        def _enc(s: str) -> list[int]:
            out = []
            for tk in _re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s):
                if tk not in vocab:
                    vocab[tk] = len(vocab)
                out.append(vocab[tk])
            return out

        tb = build_kv_chronological_update_items(_enc, n_gate_pairs=4, n_eval_pairs=4, t_short=256, t_long=768, late_buffer_tokens=96, early_fact_offset_tokens=80, sliding_window=512, seed=20261229)
        self.assertEqual(tb["template_id"], "B_chronological_update")
        b0 = tb["eval_short"][0]
        self.assertEqual(b0["dl"], 0)
        self.assertEqual(b0["hamming_distance"], 2)
        self.assertEqual(len(b0["prefix_a_ids"]), 256)
        self.assertEqual(len(b0["prefix_b_ids"]), 256)
        self.assertEqual(Counter(b0["prefix_a_ids"]), Counter(b0["prefix_b_ids"]))
        self.assertEqual(sum(1 for x, y in zip(b0["prefix_a_ids"], b0["prefix_b_ids"]) if x != y), 2)
        self.assertTrue(b0["flush_invariant"]["all_facts_flushed_into_kivi_quantized_block"])
        self.assertTrue(b0["flush_invariant"]["all_facts_swa_resident"])
        self.assertEqual(b0["a_updated_tid"], b0["b_stale_tid"])
        self.assertEqual(b0["a_stale_tid"], b0["b_updated_tid"])

        # 5. Holm(3) log-ratio confirmatory suite (G=7 minimal rejectable under m=3, G=6 downgraded, Wilcoxon & BCa)
        rows8 = [
            {
                "family_id": f"lin_{i}",
                "kl_1536_late_Q10": 0.08 + 0.01 * i,
                "kl_1536_late_Q00": 0.004,
                "kl_512_late_H2O": 0.12 + 0.02 * i,
                "kl_512_late_Q00": 0.005,
                "kl_1536_early_SnapKV": 0.25 + 0.03 * i,
                "kl_1536_early_Q00": 0.006,
                "dS_1536_late_Q00": 0.01 * ((i % 3) - 1),
                "dAcc_1536_late_Q00_pp": 0.2 * ((i % 3) - 1),
            }
            for i in range(8)
        ]
        r8 = analyze_kv_confirm_7b_holm3(rows8)
        self.assertEqual(r8["powered_tier"], "CONFIRMATORY_POWERED_GE8")
        self.assertTrue(r8["confirmatory_powered_ge_7"])
        self.assertEqual(r8["n_rejected"], 3)
        self.assertEqual(r8["tost_Q00_vs_native_1536_late"]["verdict"], "EQUIVALENT")
        self.assertLess(r8["holm3_tests"]["H1_K_axis_log_ratio_1536_late"]["wilcoxon_signed_rank"]["p_2s_exact"], 0.01)
        ci = r8["holm3_tests"]["H1_K_axis_log_ratio_1536_late"]["bca_95_ci"]["ci95_bca"]
        self.assertGreater(ci[0], 0.0)

        r7 = analyze_kv_confirm_7b_holm3(rows8[:7])
        self.assertEqual(r7["powered_tier"], "CONFIRMATORY_MINIMAL_G7")
        self.assertEqual(r7["holm3_tests"]["H1_K_axis_log_ratio_1536_late"]["raw_p_2s_sign_flip"], round(2.0 / 128.0, 6))
        self.assertEqual(r7["n_rejected"], 3)

        r6 = analyze_kv_confirm_7b_holm3(rows8[:6])
        self.assertEqual(r6["powered_tier"], "DOWNGRADED_DESCRIPTIVE_LT7_LINEAGES")
        self.assertFalse(r6["confirmatory_powered_ge_7"])
        self.assertEqual(r6["n_rejected"], 0)

        wx = compute_exact_wilcoxon_signed_rank_p([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertAlmostEqual(wx["p_2s_exact"], round(2.0 / 128.0, 6), places=6)
        bc = compute_bca_bootstrap_ci95([1.0, 1.0, 1.0, 1.0])
        self.assertEqual(bc["ci95_bca"], [1.0, 1.0])

        with tempfile.TemporaryDirectory() as td:
            jl = pathlib.Path(td) / "kv_cf.jsonl"
            jl.write_text(json.dumps({
                "logits_ref": [0.0] * 16,
                "logits_arm": [0.0, 1.0] + [0.0] * 14,
                "updated_tid": 1,
                "stale_tid": 2,
                "prefix_len": 256,
                "fact_indices": [100, 120],
                "sliding_window": 1024,
            }) + "\n", encoding="utf-8")
            aud = audit_custom_kv_confirm_jsonl(jl)
            self.assertEqual(aud["n_records"], 1)
            self.assertLessEqual(aud["max_chain_rule_abs_err"], 1e-13)
            self.assertTrue(aud["all_facts_flushed"])

    def test_23_paper15_evict_retention_qblock_and_linear_fix(self) -> None:
        import json
        import math
        import re as _re
        import types

        from omri import (
            analyze_evict_retention_holm2,
            audit_custom_evict_retention_jsonl,
            build_retention_cliff_offset_items,
            compute_eviction_keep_with_provenance,
            compute_fact_retention_telemetry,
            compute_policy_buffer_split,
            compute_qblocked_h2o_and_snapkv_scores,
            ols_slope_log2_t,
            upcast_report_to_v119,
            upcast_report_to_v120,
        )
        from omri.core.cache_adapter import infer_configured_attention_layer_indices

        # 1. v1.2.0 upcaster + backward-compat alias + `linear_attention` exclusion regression
        self.assertEqual(upcast_report_to_v120({"schema_version": "1.1.9"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v119({"schema_version": "1.1.9"})["schema_version"], "1.3.8")
        cfg_m2 = types.SimpleNamespace(layer_types=["linear_attention"] * 64, model_type="mamba2")
        self.assertEqual(infer_configured_attention_layer_indices(cfg_m2), [])
        cfg_hyb = types.SimpleNamespace(layer_types=["mamba", "linear_attention", "full_attention", "sliding_attention"])
        self.assertEqual(infer_configured_attention_layer_indices(cfg_hyb), [2, 3])

        # 2. Exact policy buffer splits & conservation at T=1536, keep=502
        s50 = compute_policy_buffer_split("h2o_50", 1536, 502)
        s75 = compute_policy_buffer_split("h2o_75", 1536, 502)
        sst = compute_policy_buffer_split("streaming", 1536, 502)
        self.assertEqual((s50["sink_keep"], s50["recent_keep"], s50["attn_budget"]), (4, 249, 249))
        self.assertEqual((s75["sink_keep"], s75["recent_keep"], s75["attn_budget"]), (4, 373, 125))
        self.assertEqual((sst["sink_keep"], sst["recent_keep"], sst["attn_budget"]), (4, 498, 0))

        # 3. Provenance & SWA retention conservation
        kept, prov = compute_eviction_keep_with_provenance("h2o_50", 1023, 363, h2o_scores=list(range(1023)))
        self.assertEqual(len(kept), 363)
        self.assertEqual(kept, sorted(kept))
        tel = compute_fact_retention_telemetry(kept, prov, [100, 600, 1450], [1450], logical_seq_len=1536, layer_idx=0, layer_type="sliding_attention", l_live=1023, scores_1d=list(range(1023)))
        self.assertEqual(tel["fact_outside_swa_count"], 1)
        self.assertEqual(tel["fact_evicted_count"], 1)
        self.assertEqual(tel["fact_in_recent_count"], 1)
        self.assertEqual(tel["fact_in_sink_count"] + tel["fact_in_recent_count"] + tel["fact_in_attn_sel_count"] + tel["fact_outside_swa_count"] + tel["fact_evicted_count"], 3)
        self.assertTrue(tel["value_all_exact_kept"])

        # 4. Q-blocked FP32 scorer vs dense eager (incl. GQA + softcap=50.0 + sliding_window=40!)
        try:
            import torch

            gen = torch.Generator().manual_seed(20261230)
            q = torch.randn(1, 8, 96, 32, generator=gen)
            k = torch.randn(1, 2, 96, 32, generator=gen)
            sc_val = 1.0 / math.sqrt(32.0)
            qb = compute_qblocked_h2o_and_snapkv_scores(q, k, scaling=sc_val, softcap=50.0, sliding_window=40, q_block=17, obs_window=16, pool_kernel=5)
            # Dense eager reference
            kf = k[0].float().repeat_interleave(4, dim=0)
            lg = torch.matmul(q[0].float(), kf.transpose(-1, -2)) * sc_val
            lg = 50.0 * torch.tanh(lg / 50.0)
            idx_a = torch.arange(96)
            mask = (idx_a[None, :] > idx_a[:, None]) | ((idx_a[:, None] - idx_a[None, :]) >= 40)
            lg = lg.masked_fill(mask.unsqueeze(0), float("-inf"))
            pr = torch.softmax(lg, dim=-1)
            dense_h2o = pr.sum(dim=(0, 1)).numpy().astype(np.float64)
            self.assertLessEqual(float(np.max(np.abs(qb["h2o_scores"] - dense_h2o))), 1e-4)
            k_blk, _ = compute_eviction_keep_with_provenance("h2o_50", 96, 40, h2o_scores=qb["h2o_scores"])
            k_dns, _ = compute_eviction_keep_with_provenance("h2o_50", 96, 40, h2o_scores=dense_h2o)
            self.assertEqual(k_blk, k_dns)
        except ImportError:
            pass

        # 5. Fixed-T causal cliff offset builder (Template A, Hamming==1, dL==0, strict zone separation)
        vocab: dict[str, int] = {"<unk>": 0}
        def _enc(s: str) -> list[int]:
            out = []
            for tk in _re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s):
                if tk not in vocab:
                    vocab[tk] = len(vocab)
                out.append(vocab[tk])
            return out

        cliff = build_retention_cliff_offset_items(
            _enc, n_pairs=2, target_len=512,
            offset_specs=(("in_50", 40, 1, 88), ("mid", 105, 90, 145), ("out", 180, 146, 480)),
            seed=20261230,
        )
        self.assertEqual(len(cliff["zones"]), 3)
        it0 = cliff["zones"]["mid"][0]
        self.assertEqual(len(it0["prefix_ids"]), 512)
        self.assertEqual(it0["dl"], 0)
        self.assertEqual(it0["hamming_distance"], 1)
        self.assertGreaterEqual(it0["d_fact_newest"], 90)
        self.assertLessEqual(it0["d_fact_oldest"], 145)

        # 6. Clean Holm(2) confirmatory family + OLS slope + JSONL audit
        self.assertAlmostEqual(ols_slope_log2_t([512, 1024, 2048], [1.0, 2.0, 3.0]), 1.0, places=9)
        h1r = [{"family_id": f"f{i}", "did_h2o_75_minus_50_pp": 25.0 + i} for i in range(8)]
        h2r = [{"family_id": f"f{i}", "slope_log_Q10_over_Q00_vs_log2T": 0.4 + 0.05 * i} for i in range(8)]
        res_h2 = analyze_evict_retention_holm2(h1r, h2r)
        self.assertEqual(res_h2["confirmatory_tier"], "CONFIRMATORY_GE8")
        self.assertEqual(res_h2["n_rejected_holm2"], 2)
        res_d = analyze_evict_retention_holm2(h1r[:7], h2r[:7])
        self.assertEqual(res_d["confirmatory_tier"], "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES")
        self.assertEqual(res_d["n_rejected_holm2"], 0)

        with tempfile.TemporaryDirectory() as td:
            jl = pathlib.Path(td) / "ret.jsonl"
            jl.write_text(json.dumps({**tel, "logits_ref": [0.0] * 8, "logits_arm": [0.0, 1.0] + [0.0] * 6, "updated_tid": 1, "stale_tid": 2}) + "\n", encoding="utf-8")
            aud = audit_custom_evict_retention_jsonl(jl)
            self.assertTrue(aud["conservation_verified"])
            self.assertLessEqual(aud["max_chain_rule_abs_err"], 1e-13)

    def test_24_paper16_packed_int4_bit_exact_and_holm3(self) -> None:
        from omri import (
            analyze_packed_int4_holm3,
            compute_packed_int4_analytical_bytes,
            upcast_report_to_v120,
            upcast_report_to_v121,
            verify_packed_int4_roundtrip_boundaries,
        )

        # 1. v1.2.1 upcaster & backward-compat alias
        self.assertEqual(upcast_report_to_v121({"schema_version": "1.2.0"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v120({"schema_version": "1.2.0"})["schema_version"], "1.3.8")

        # 2. Analytical packed-byte budget checks (including non-divisible hd=80 stablelm!)
        b4096 = compute_packed_int4_analytical_bytes(4, 8, 4096, 128, group_size=32, residual_len=32, fp_elem_bytes=2, axis_k="per_channel", axis_v="per_token")
        b4095 = compute_packed_int4_analytical_bytes(4, 8, 4095, 128, group_size=32, residual_len=32, fp_elem_bytes=2, axis_k="per_channel", axis_v="per_token")
        self.assertEqual((b4096["t_quant"], b4096["r_keep"]), (4064, 32))
        self.assertEqual((b4095["t_quant"], b4095["r_keep"]), (4032, 63))
        self.assertGreater(b4096["native_bytes"] / b4096["packed_total_bytes"], 3.0)
        b_hd80 = compute_packed_int4_analytical_bytes(1, 32, 128, 80, group_size=32, residual_len=32, fp_elem_bytes=2, axis_k="per_channel", axis_v="per_token")
        self.assertGreater(b_hd80["native_bytes"], b_hd80["packed_total_bytes"])

        # 3. Bit-exact roundtrip parity & exact storage nbytes across flush boundaries (31,32,33,4095,4096,4097)
        try:
            import torch

            rt = verify_packed_int4_roundtrip_boundaries(lengths=(31, 32, 33, 63, 64, 65, 128), head_dim=64, group_size=32, residual_len=32, device="cpu", dtype_name="float16", check_triton=False)
            self.assertTrue(rt["all_passed"], f"Roundtrip failed: {rt}")
            for row in rt["rows"]:
                self.assertTrue(row["exact_byte_match"], f"Byte mismatch: {row}")
            rt80 = verify_packed_int4_roundtrip_boundaries(lengths=(65, 128), head_dim=80, group_size=32, residual_len=32, device="cpu", dtype_name="float16", check_triton=False)
            self.assertTrue(rt80["all_passed"])
            for row in rt80["rows"]:
                self.assertTrue(row["exact_byte_match"])
            # Regression test for unclamped x_min offset (no zero_point [0,15] clamping bias!)
            from omri.instruments.kv_packed_int4_mri import pack_tensor_int4_uint8, unpack_tensor_int4_eager
            for dc in (50.0, -50.0):
                xdc = torch.randn((1, 2, 64), dtype=torch.float16) + dc
                pkdc = pack_tensor_int4_uint8(xdc, group_size=32)
                y_dc = unpack_tensor_int4_eager(pkdc)
                self.assertLess(float((y_dc - xdc).abs().max().item()), 0.5, f"DC offset bias regression at {dc}")
        except ImportError:
            pass

        # 4. Clean Holm(3) analyzer + G<8 downgrade + family_id sort determinism
        rows_8 = [
            {
                "family_id": f"f{i}",
                "H1_streaming_peak_kv_delta_log_ratio": -0.9 - 0.05 * i,
                "H2_quality_packed_kivi_minus_matched_h2o_kl": -1.2 - 0.1 * i,
                "H3_decode32_latency_log_ratio_triton_vs_fp16": 0.15 + 0.02 * i,
            }
            for i in range(8)
        ]
        res8 = analyze_packed_int4_holm3(rows_8)
        res8_rev = analyze_packed_int4_holm3(list(reversed(rows_8)))
        self.assertEqual(res8["confirmatory_tier"], "CONFIRMATORY_GE8")
        self.assertEqual(res8["holm3_tests"]["H1_streaming_peak_kv_delta_log_ratio"]["bca_95_ci"], res8_rev["holm3_tests"]["H1_streaming_peak_kv_delta_log_ratio"]["bca_95_ci"])
        res7 = analyze_packed_int4_holm3(rows_8[:7])
        self.assertEqual(res7["confirmatory_tier"], "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES")
        self.assertFalse(res7["holm3_tests"]["H1_streaming_peak_kv_delta_log_ratio"]["reject_holm3"])

    def test_25_paper17_isolated_recent_disjoint_2x2_and_holm3(self) -> None:
        import json, re as _re
        from omri import (
            analyze_isolated_recent_holm3,
            audit_custom_isolated_recent_jsonl,
            build_band_fact_items,
            build_disjoint_recent_2x2_sets,
            classify_span_block_membership,
            compute_fp64_full_kl_no_eps,
            upcast_report_to_v121,
            upcast_report_to_v122,
        )

        # 1. Upcaster & alias
        self.assertEqual(upcast_report_to_v122({"schema_version": "1.2.1"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v121({"schema_version": "1.2.1"})["schema_version"], "1.3.8")

        # 2. Exact disjoint common-support 2x2 (delta_r=124 -> 502/626/378/502, A11 == h2o_75_std!)
        scores = np.linspace(0.0, 1.0, 1536, dtype=np.float64)
        # Deliberately put huge scores inside B ([1536-373, 1536-249)) to stress overlap rejection
        scores[1536 - 373 : 1536 - 249] = 99.0
        part = build_disjoint_recent_2x2_sets(1536, scores, sink_keep=4, r50=249, delta_r=124, a_total=249, seed=20261231)
        self.assertTrue(part["conservation_ok"])
        self.assertEqual(part["cardinalities"]["A00"], 502)
        self.assertEqual(part["cardinalities"]["A10"], 626)
        self.assertEqual(part["cardinalities"]["A01"], 378)
        self.assertEqual(part["cardinalities"]["A11"], 502)
        self.assertEqual(part["cardinalities"]["placebo_add_rand"], 626)
        self.assertEqual(part["cardinalities"]["placebo_drop_rand"], 378)
        self.assertEqual(part["overlap_h2o50_std_cap_B"], 124)
        self.assertTrue(part["a11_equals_h2o75_std"])

        # Common-support sweep check (delta_r=64 with max_band_len=186)
        p64 = build_disjoint_recent_2x2_sets(1536, scores, sink_keep=4, r50=249, delta_r=64, a_total=249, max_band_len=186, seed=20261231)
        self.assertEqual(p64["cardinalities"]["A10"], 566)
        self.assertEqual(p64["cardinalities"]["A01"], 438)
        self.assertEqual(p64["cardinalities"]["A11"], 502)

        # 3. Span classification conservation & exact Hamming==1, dL==0 band fact generator
        vocab: dict[str, int] = {"<unk>": 0}
        def _enc(s: str) -> list[int]:
            out = []
            for tk in _re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s):
                if tk not in vocab:
                    vocab[tk] = len(vocab)
                out.append(vocab[tk])
            return out

        bf = build_band_fact_items(_enc, template="A", n_pairs_per_stratum=3, target_len=1536, seed=20261231)
        self.assertEqual(len(bf["strata"]["between_50_75"]), 6)
        for s_name, items in bf["strata"].items():
            for it in items:
                self.assertEqual(it["dl"], 0)
                self.assertEqual(it["hamming_distance"], 1)
                self.assertEqual(len(it["prefix_ids"]), 1536)
                mem = classify_span_block_membership(it["fact_span_indices"], part)
                self.assertEqual(sum(mem["counts"].values()), len(it["fact_span_indices"]))
                if s_name == "between_50_75":
                    self.assertGreater(mem["counts"]["B"], 0)

        # 4. Exact FP64 no-eps KL
        kl0 = compute_fp64_full_kl_no_eps([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0, 2])
        self.assertTrue(kl0["finite_ok"] and kl0["top1_match"])
        self.assertEqual(kl0["kl_full_nats"], 0.0)
        kl_nan = compute_fp64_full_kl_no_eps([1.0, float("nan")], [1.0, 2.0])
        self.assertFalse(kl_nan["finite_ok"])

        # 5. Clean Holm(3) + family_id sort invariance + G<8 auto-downgrade
        rows_8 = [
            {
                "family_id": f"f{i}",
                "H1_plus_B_on_between_dKL": 0.8 + 0.05 * i,
                "H2_minus_Alo_on_outside_dKL": 0.3 + 0.02 * i,
                "H3_interaction_2x2_outside_dKL": -0.05 - 0.01 * i,
            }
            for i in range(8)
        ]
        r8 = analyze_isolated_recent_holm3(rows_8)
        r8_rev = analyze_isolated_recent_holm3(list(reversed(rows_8)))
        self.assertEqual(r8["confirmatory_tier"], "CONFIRMATORY_GE8")
        self.assertEqual(r8["n_rejected_holm3"], 3)
        self.assertEqual(r8["holm3_tests"]["H1_plus_B_on_between_dKL"]["bca_95_ci"], r8_rev["holm3_tests"]["H1_plus_B_on_between_dKL"]["bca_95_ci"])
        r7 = analyze_isolated_recent_holm3(rows_8[:7])
        self.assertEqual(r7["confirmatory_tier"], "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES")
        self.assertEqual(r7["n_rejected_holm3"], 0)

        with tempfile.TemporaryDirectory() as td:
            jl = pathlib.Path(td) / "ir.jsonl"
            jl.write_text(json.dumps({"logits_ref": [0.0, 2.0], "logits_arm": [1.0, 0.5], "cand_tids": [0, 1]}) + "\n", encoding="utf-8")
            aud = audit_custom_isolated_recent_jsonl(jl)
            self.assertTrue(aud["conservation_verified"])
            self.assertGreater(aud["mean_kl_full_nats"], 0.0)

    def test_26_paper18_multilingual_in_situ_fertility_and_holm3(self) -> None:
        import json, re as _re
        from omri import (
            LANGUAGES,
            analyze_multilingual_holm3,
            audit_custom_multilingual_jsonl,
            build_in_situ_cross_lingual_code_pool,
            build_multilingual_gate_items,
            build_multilingual_regime_a_items,
            build_native_script_control_items,
            build_regime_b_and_en_len_matched_items,
            compute_fp64_gold_nll_and_entropy,
            compute_h2o_502_keep_and_fact_overlap,
            decompose_fertility_vs_length,
            measure_parallel_corpus_fertility,
            upcast_report_to_v122,
            upcast_report_to_v123,
        )

        # 1. Upcaster & alias
        self.assertEqual(upcast_report_to_v123({"schema_version": "1.2.5"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v122({"schema_version": "1.2.5"})["schema_version"], "1.3.8")

        # Simple deterministic byte-aware mock tokenizer simulating higher fertility on RU/ZH
        vocab: dict[str, int] = {"<unk>": 0}
        def _enc(s: str) -> list[int]:
            out = []
            for ch in _re.findall(r" [A-Za-z0-9]+|[A-Za-z0-9]+|[\u4e00-\u9fff]|[\u0400-\u04ff]{1,2}|[^\s]", s):
                if ch not in vocab:
                    vocab[ch] = len(vocab)
                out.append(vocab[ch])
            return out

        # 2. In-situ cross-lingual single-token ASCII pool verified across all 5 languages
        pool = build_in_situ_cross_lingual_code_pool(_enc, langs=LANGUAGES, min_needed=8)
        self.assertGreaterEqual(pool["n_codes"], 8)
        self.assertEqual(pool["pool_kind"], "nonlexical_ascii_letters")

        # 3. Fertility & Regime A / Gate / Regime B + EN_len_matched
        fert = measure_parallel_corpus_fertility(_enc, n_records=18)
        self.assertAlmostEqual(fert["expansion_ratio_F_vs_EN"]["EN"], 1.0, places=9)
        self.assertGreater(fert["expansion_ratio_F_vs_EN"]["RU"], 1.0)

        reg_a = build_multilingual_regime_a_items(_enc, pool, n_pairs_mid=2, n_pairs_rec=1, target_len=1536, seed=20261231)
        for lg in LANGUAGES:
            for it in reg_a[lg]["mid_evict"]:
                self.assertEqual(it["dl"], 0)
                self.assertEqual(it["hamming_distance"], 1)
                self.assertEqual(len(it["prefix_ids"]), 1536)
                self.assertGreaterEqual(it["d_value_from_prefix_end"], 505)
                self.assertEqual(it["prefix_ids"][it["value_token_index"]], it["gold_tid"])
        gate = build_multilingual_gate_items(_enc, pool, n_pairs=2, target_len=1536)
        self.assertEqual(len(gate["EN"]), 4)
        reg_b = build_regime_b_and_en_len_matched_items(_enc, pool, fert, n_pairs=2, max_seq_cap=3840)
        self.assertIn("RU", reg_b["en_len_matched_items"])
        self.assertEqual(len(reg_b["lang_items"]["RU"][0]["prefix_ids"]), len(reg_b["en_len_matched_items"]["RU"][0]["prefix_ids"]))
        nat = build_native_script_control_items(_enc, n_pairs=2, target_len=1536)
        self.assertEqual(len(nat["ZH"]), 2)

        # 4. Exact algebraic fertility decomposition & fact/value overlap telemetry
        dec = decompose_fertility_vs_length(2.5, 0.5, 1.4, y_lang_b2=0.8, y_en_b2=0.5)
        self.assertLess(dec["identity_err"], 1e-12)
        self.assertAlmostEqual(dec["lambda_len"] + dec["r_b_residual"], dec["phi_total"], places=12)

        sc = np.linspace(0.0, 1.0, 1536, dtype=np.float64)
        it0 = reg_a["EN"]["mid_evict"][0]
        sc[it0["value_token_index"]] = 50.0
        ov = compute_h2o_502_keep_and_fact_overlap(1536, sc, it0["fact_span_indices"], it0["value_token_index"], keep_tokens=502)
        self.assertEqual(ov["keep_len"], 502)
        self.assertEqual(ov["value_tok_in_arm"], 1)
        self.assertEqual(ov["value_tok_bucket"], "attn_selected")
        self.assertEqual(ov["value_tok_attn_rank"], 0)

        gn = compute_fp64_gold_nll_and_entropy([0.0, 3.0, 0.5], [0.0, 1.0, 0.5], 1)
        self.assertTrue(gn["finite_ok"])
        self.assertGreater(gn["dnll_gold_nats"], 0.0)

        # 5. Per-contrast Holm(3) with G>=8 check & family_id determinism
        rows_8 = [{"family_id": f"f{i}", "value": 0.5 + 0.05 * i} for i in range(8)]
        rows_7 = rows_8[:7]
        h = analyze_multilingual_holm3({
            "H1_h2o502_ZH_vs_EN_dKL": rows_8,
            "H2_h2o502_RU_vs_EN_dKL": list(reversed(rows_8)),
            "H3_kivi4_RUZH_vs_EN_dKL": rows_7,
        })
        self.assertEqual(h["holm3_tests"]["H1_h2o502_ZH_vs_EN_dKL"]["confirmatory_tier"], "CONFIRMATORY_GE8")
        self.assertTrue(h["holm3_tests"]["H1_h2o502_ZH_vs_EN_dKL"]["reject_holm3"])
        self.assertEqual(h["holm3_tests"]["H3_kivi4_RUZH_vs_EN_dKL"]["confirmatory_tier"], "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES")
        self.assertFalse(h["holm3_tests"]["H3_kivi4_RUZH_vs_EN_dKL"]["reject_holm3"])

        with tempfile.TemporaryDirectory() as td:
            jl = pathlib.Path(td) / "ml.jsonl"
            jl.write_text(json.dumps({"lang": "RU", "logits_ref": [0.0, 2.0], "logits_arm": [1.0, 0.5], "gold_tid": 1}) + "\n", encoding="utf-8")
            aud = audit_custom_multilingual_jsonl(jl)
            self.assertTrue(aud["conservation_verified"])
            self.assertIn("RU", aud["mean_kl_by_lang"])

    def test_27_v1_2_4_audit_fixes_full_integration(self) -> None:
        import json
        import types
        from omri import (
            OMRIError,
            ScanConfig,
            build_native_script_control_items,
            compare_unified_omri_reports,
            evaluate_omri_ci_policy_gate,
            render_html_atlas,
            run_evict_retention_mri_suite,
            run_isolated_recent_mri_suite,
            run_kv_competent_mri_suite,
            run_kv_confirm_7b_mri_suite,
            run_multilingual_mri_suite,
            synthesize_unified_omri_report,
            upcast_report_to_v123,
            upcast_report_to_v124,
            verify_multilingual_tokenizer_integrity,
        )
        from omri.instruments.evict_retention_mri import _reduce_attention_tensor_to_1d_h2o
        from omri.mcp_server import MCP_TOOLS, handle_mcp_tool_call

        # 1. Upcaster v1.2.4 + ScanConfig path sanitization for all v1.1.4..v1.2.4 fields
        self.assertEqual(upcast_report_to_v124({"schema_version": "1.2.2"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v123({"schema_version": "1.2.2"})["schema_version"], "1.3.8")
        sc = ScanConfig(
            model_id="test/m",
            run_quant_v2=True,
            run_multiturn_mri=True,
            multiturn_jsonl="/secret/dir/mt.jsonl",
            run_abstention_mri=True,
            abstention_jsonl="/secret/dir/ab.jsonl",
            run_kv_fracture_mri=True,
            kv_fracture_jsonl="/secret/dir/kvf.jsonl",
            run_kv_competent_mri=True,
            kv_competent_jsonl="/secret/dir/kvc.jsonl",
            run_kv_confirm_mri=True,
            kv_confirm_jsonl="/secret/dir/kvcf.jsonl",
            run_evict_retention_mri=True,
            evict_retention_jsonl="/secret/dir/evr.jsonl",
            run_isolated_recent_mri=True,
            isolated_recent_jsonl="/secret/dir/isr.jsonl",
            run_multilingual_mri=True,
            multilingual_jsonl="/secret/dir/ml.jsonl",
        )
        pub = sc.to_public_dict()
        for k_p, expected_name in (
            ("multiturn_jsonl", "mt.jsonl"),
            ("abstention_jsonl", "ab.jsonl"),
            ("kv_fracture_jsonl", "kvf.jsonl"),
            ("kv_competent_jsonl", "kvc.jsonl"),
            ("kv_confirm_jsonl", "kvcf.jsonl"),
            ("evict_retention_jsonl", "evr.jsonl"),
            ("isolated_recent_jsonl", "isr.jsonl"),
            ("multilingual_jsonl", "ml.jsonl"),
        ):
            self.assertEqual(pub[k_p], expected_name)

        # 2. Non-ASCII tokenizer integrity guard & tight target_len clamp in build_native_script_control_items
        def _broken_ascii_only_enc(s: str) -> list[int]:
            return [ord(c) for c in s if ord(c) < 128]

        with self.assertRaises(OMRIError):
            verify_multilingual_tokenizer_integrity(_broken_ascii_only_enc)

        def _valid_utf8_enc(s: str) -> list[int]:
            return [int(b) + 10 for b in s.encode("utf-8")]

        def _valid_utf8_dec(ids: list[int]) -> str:
            return bytes([max(0, int(i) - 10) for i in ids]).decode("utf-8", errors="ignore")

        chk_ok = verify_multilingual_tokenizer_integrity(_valid_utf8_enc, decode_fn=_valid_utf8_dec)
        self.assertTrue(chk_ok["verified"])
        nat_tight = build_native_script_control_items(_valid_utf8_enc, n_pairs=3, target_len=640, d_offsets=(550, 600))
        for lg_k, items_l in nat_tight.items():
            self.assertEqual(len(items_l), 3, f"Dropped native items under tight target_len for {lg_k}")
            for it_l in items_l:
                self.assertEqual(len(it_l["prefix_ids"]), 640)

        # 3. 0-KV SSM (`Mamba-2`) & 3D `BLOOM` attention reduction safety
        if _HAS_TORCH:
            import torch

            a_4d = torch.ones((1, 4, 16, 16), dtype=torch.float32)
            a_3d = torch.ones((4, 16, 16), dtype=torch.float32)
            s_4d = _reduce_attention_tensor_to_1d_h2o(a_4d)
            s_3d = _reduce_attention_tensor_to_1d_h2o(a_3d)
            self.assertEqual(s_4d.shape, (16,))
            self.assertEqual(s_3d.shape, (16,))
            np.testing.assert_allclose(s_4d, s_3d)

            class _MockTok:
                def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                    return _valid_utf8_enc(text)

                def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                    return _valid_utf8_dec(ids)

            class _MockMamba2:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(
                        layer_types=["linear_attention"] * 64,
                        model_type="mamba2",
                        num_hidden_layers=64,
                    )
                    self._p = torch.zeros(1)

                def parameters(self):
                    return iter([self._p])

            m2 = _MockMamba2()
            tk = _MockTok()
            self.assertEqual(run_kv_confirm_7b_mri_suite(m2, tk)["n_kv_layers"], 0)
            self.assertEqual(run_evict_retention_mri_suite(m2, tk)["model_kind"], "zero_kv_control")
            self.assertEqual(run_isolated_recent_mri_suite(m2, tk)["model_kind"], "zero_kv_control")
            self.assertEqual(run_kv_competent_mri_suite(m2, tk)["model_kind"], "zero_kv_control")
            # Build simple word-level mock tokenizer so single-token ASCII pool check also passes on 0-KV multilingual
            w_vocab: dict[str, int] = {}

            class _MockWordTok:
                def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                    import re as _re2
                    out_i = []
                    for tok_s in _re2.findall(r" [A-Za-z0-9]+|[A-Za-z0-9]+|[\u4e00-\u9fff]|[\u0400-\u04ff]+|[^\s]", text):
                        if tok_s not in w_vocab:
                            w_vocab[tok_s] = len(w_vocab) + 1
                        out_i.append(w_vocab[tok_s])
                    return out_i

            self.assertEqual(run_multilingual_mri_suite(m2, _MockWordTok())["model_kind"], "zero_kv_control")

            # Also verify LIVE transformer_kv execution of all 5 upgraded v1.2.4 suites on a real 2-layer Qwen2ForCausalLM!
            try:
                from transformers import Qwen2Config, Qwen2ForCausalLM
                from omri.instruments.quant_v2 import run_quant_v2_mri_suite

                class _LiveMultilingualWordTok:
                    def __init__(self) -> None:
                        self._v: dict[str, int] = {"<pad>": 0, " ": 1}
                        self._inv: dict[int, str] = {0: "<pad>", 1: " "}

                    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                        import re as _re3
                        ids_o = []
                        for tok_s in _re3.findall(r" [A-Za-z0-9]+|[A-Za-z0-9]+|[\u4e00-\u9fff]|[\u0400-\u04ff]+| [^\sA-Za-z0-9]+|[^\s]", str(text)):
                            if tok_s not in self._v:
                                tid_n = len(self._v)
                                self._v[tok_s] = tid_n
                                self._inv[tid_n] = tok_s
                            ids_o.append(self._v[tok_s])
                        return ids_o

                    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                        return "".join(self._inv.get(int(i), "?") for i in ids)

                live_tok = _LiveMultilingualWordTok()
                q_cfg = Qwen2Config(
                    vocab_size=4096,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=2048,
                )
                q_cfg._attn_implementation = "eager"
                q_mod = Qwen2ForCausalLM(q_cfg).eval()

                def _fwd_lmin(ps: list[str]) -> list[np.ndarray]:
                    outs = []
                    with torch.no_grad():
                        for pr in ps:
                            t_in = torch.tensor([live_tok.encode(pr)], dtype=torch.long)
                            outs.append(q_mod(t_in, use_cache=False).logits[0, -1].float().numpy().astype(np.float64))
                    return outs

                qv2_r = run_quant_v2_mri_suite(q_mod, _fwd_lmin, live_tok.encode, lowbit_scheme="w3_g64", n_cal=2, n_eval=2)
                self.assertTrue(qv2_r["zero_weight_restore_drift_verified"])
                kvc7_r = run_kv_confirm_7b_mri_suite(q_mod, live_tok, n_pairs=2, t_short=192, t_long=256)
                self.assertIn("live_template_b_eval", kvc7_r)
                evr_r = run_evict_retention_mri_suite(q_mod, live_tok, n_pairs=1, t_cliff=384, keep_tokens=132)
                self.assertIn("zone_kl_summary", evr_r)
                self.assertIsNotNone(evr_r["cliff_did_kl_nats"])
                isr_r = run_isolated_recent_mri_suite(q_mod, live_tok, n_pairs=1, t_prefix=384, sink_keep=4, r50=64, delta_r=32, a_total=64)
                self.assertIn("between_50_75_arm_kl_nats", isr_r)
                self.assertIsNotNone(isr_r["H1_plus_B_on_between_dKL"])
                ml_r = run_multilingual_mri_suite(q_mod, live_tok, n_records_fertility=12, target_len=512, n_pairs_live=1)
                self.assertIn("live_cross_lingual_tomography", ml_r)
                self.assertIsNotNone(ml_r["live_contrasts"]["H2_h2o_RU_vs_EN_dKL"])
            except ImportError:
                pass

        # 4. Unified Synthesis, Diff v2, HTML5 Atlas Section 8, CI Policy Gate & MCP 21-instrument registry
        layer_s = {"model_id": "synth/v124", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_base = synthesize_unified_omri_report(
            layer_s,
            quant_v2_report={
                "enabled": True,
                "zero_weight_restore_drift_verified": True,
                "shapley_operator_decomposition": {"shapley_conservation_max_abs_err": 0.0, "attn_shapley_share_pct": 62.5, "ffn_shapley_share_pct": 37.5},
                "margin_and_calibration_diagnostics": {"ece_10bin": 0.04, "flip_rate_given_fp16_correct_pct": 5.0},
            },
            multiturn_mri_report={
                "enabled": True,
                "max_subspace_kl_chain_rule_err": 1e-14,
                "competence_control": {"acc_pct": 95.0},
                "lag_sweep_eval": {"long_lag": {"stale_dominance_S": -1.5, "acc_updated_pct": 90.0}},
            },
            abstention_mri_report={
                "enabled": True,
                "eval_summary": {"max_chain_rule_abs_err": 1e-14, "epistemic_auroc": 0.92, "epistemic_ece_10bin": 0.05, "pooled_exact_counts": {"absent_far_pct": 6.0, "present_ret_acc_pct": 94.0}},
            },
            multilingual_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "fertility": {"expansion_ratio_F_vs_EN": {"RU": 1.37, "ZH": 1.14, "DE": 1.22, "FR": 1.18}},
                "live_contrasts": {"H1_h2o_ZH_vs_EN_dKL": -0.25, "H2_h2o_RU_vs_EN_dKL": -0.31},
            },
        )
        self.assertTrue(u_base["binary_ci_gates"]["all_gates_passed"])
        self.assertTrue(u_base["binary_ci_gates"]["multilingual_conservation_pass"])
        self.assertEqual(u_base["unified_physical_passport"]["abstention_epistemic_auroc"], 0.92)
        self.assertEqual(u_base["unified_physical_passport"]["multilingual_fertility_F_RU"], 1.37)

        html_s = render_html_atlas(u_base)
        self.assertIn("8. Extended Mechanistic Tomography Instruments (#9–#26, #33, #34, #35, #36, #37)", html_s)
        self.assertIn("#18 OMRI-MULTILINGUAL", html_s)

        u_deg = json.loads(json.dumps(u_base))
        u_deg["unified_physical_passport"]["abstention_epistemic_auroc"] = 0.60
        u_deg["unified_physical_passport"]["multiturn_long_lag_stale_dominance_S"] = 0.50
        df = compare_unified_omri_reports(u_base, u_deg)
        dcodes = {f["code"] for f in df["structured_findings"]}
        self.assertIn("ABSTENTION_CALIBRATION_COLLAPSE", dcodes)
        self.assertIn("MULTITURN_STALE_ECHO_INFLATION", dcodes)

        ci_blk = evaluate_omri_ci_policy_gate(u_deg, policy={"min_abstention_epistemic_auroc": 0.80})
        self.assertEqual(ci_blk["exit_code"], 2)

        v_info = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(v_info["instruments"]), 34)
        self.assertIn("multilingual_mri", v_info["instruments"])
        self.assertIn("script_salient_mri", v_info["instruments"])
        self.assertIn("evict_policy_x_script_mri", v_info["instruments"])
        self.assertIn("quant_v2", v_info["instruments"])
        tp_tool = next(t for t in MCP_TOOLS if t["name"] == "omri_compile_transplant_plan")
        self.assertIn("arkon_pure_o1", tp_tool["inputSchema"]["properties"]["target_mode"]["enum"])

    def test_28_v1_2_5_script_salient_2x2_and_hook_fidelity(self) -> None:
        import json
        import re as _re
        import types

        from omri import (
            CJK_NON_HOMOGLYPH,
            CYRILLIC_NON_HOMOGLYPH,
            LATIN_NON_HOMOGLYPH,
            ScanConfig,
            analyze_script_salient_holm3,
            audit_custom_script_salient_jsonl,
            build_script_salient_2x2_items,
            build_script_salient_gate_items,
            compare_unified_omri_reports,
            compute_crossover_2x2_did,
            compute_hook_vs_eager_h2o_fidelity,
            compute_ols_covariate_adjusted_crossover,
            evaluate_omri_ci_policy_gate,
            render_html_atlas,
            run_script_salient_mri_suite,
            synthesize_unified_omri_report,
            upcast_report_to_v124,
            upcast_report_to_v125,
            verify_non_homoglyph_single_token_pools,
        )

        # 1. v1.2.5 upcaster + v1.2.4 backward-compat alias + ScanConfig path sanitization
        up = upcast_report_to_v125({"schema_version": "1.2.4", "suite_module": "omri_unified_scanner"})
        self.assertEqual(up["schema_version"], "1.3.8")
        self.assertEqual(up["upcasted_from_version"], "1.2.4")
        self.assertEqual(upcast_report_to_v124({"schema_version": "1.2.3"})["schema_version"], "1.3.8")

        sc = ScanConfig(model_id="test/v125", run_script_salient_mri=True, script_salient_jsonl="/secret/path/ss.jsonl")
        self.assertEqual(sc.to_public_dict()["script_salient_jsonl"], "ss.jsonl")

        # 2. Strict non-homoglyph exclusion (zero Latin/Cyrillic visual homoglyphs)
        homoglyphs_lat = set("ABCEHIKMOPTXYaceopxy")
        self.assertTrue(set(LATIN_NON_HOMOGLYPH).isdisjoint(homoglyphs_lat))
        homoglyphs_cyr = set("АВСЕНІКМОРТХУасеорху")
        self.assertTrue(set(CYRILLIC_NON_HOMOGLYPH).isdisjoint(homoglyphs_cyr))
        self.assertEqual(len(CJK_NON_HOMOGLYPH), 40)

        # 3. In-situ single-token pool verification + cross-script Hamming==1, dL==0 2x2 item builder (EN x RU & EN x ZH)
        vocab: dict[str, int] = {"<pad>": 0, " ": 1, "\n": 2}
        inv_vocab: dict[int, str] = {0: "<pad>", 1: " ", 2: "\n"}

        def _enc(s: str) -> list[int]:
            out = []
            for tk in _re.findall(r"\n| [A-Za-z0-9]+|[A-Za-z0-9]+|[\u4e00-\u9fff]|[\u0400-\u04ff]|[^\s]", str(s)):
                if tk not in vocab:
                    tid_n = len(vocab)
                    vocab[tk] = tid_n
                    inv_vocab[tid_n] = tk
                out.append(vocab[tk])
            return out

        def _dec(ids: list[int]) -> str:
            return "".join(inv_vocab.get(int(i), "?") for i in ids)

        pools_ru = verify_non_homoglyph_single_token_pools(_enc, decode_fn=_dec, non_latin_lang="RU", min_targets=12)
        self.assertTrue(pools_ru["eligible"])
        self.assertTrue(pools_ru["post_suffix_invariant_ok"])
        self.assertEqual(pools_ru["n_paired_targets"], 16)
        self.assertEqual(len(pools_ru["demos_4shot_alternating"]), 4)
        self.assertTrue(set(pools_ru["demos_4shot_alternating"]).isdisjoint(set(pools_ru["lat_targets"]["words"]) | set(pools_ru["nonlat_targets"]["words"])))

        pools_zh = verify_non_homoglyph_single_token_pools(_enc, decode_fn=_dec, non_latin_lang="ZH", min_targets=12)
        self.assertTrue(pools_zh["eligible"])

        bank_2x2 = build_script_salient_2x2_items(_enc, pools_ru, n_pairs_mid=3, n_pairs_rec=1, target_len=1536, seed=20261231)
        self.assertEqual(set(bank_2x2.keys()), {"EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1"})
        for cid, sp_d in bank_2x2.items():
            self.assertEqual(len(sp_d["mid_evict"]), 6)
            self.assertEqual(len(sp_d["inside_rec"]), 2)
            for it in sp_d["mid_evict"]:
                self.assertEqual(len(it["prefix_ids"]), 1536)
                self.assertEqual(it["dl"], 0)
                self.assertEqual(it["hamming_distance"], 1)
                self.assertGreaterEqual(it["d_value_from_prefix_end"], 526)
        # Verify cross-script Hamming==1 between EN__Lat1 and EN__Cyr1 at matched index!
        it_el = bank_2x2["EN__Lat1"]["mid_evict"][0]
        it_ec = bank_2x2["EN__Cyr1"]["mid_evict"][0]
        diffs_x = [i for i, (a, b) in enumerate(zip(it_el["prefix_ids"], it_ec["prefix_ids"])) if a != b]
        self.assertEqual(diffs_x, [it_el["value_token_index"]])

        gate_2x2 = build_script_salient_gate_items(_enc, pools_ru, n_pairs_per_cell=2, target_len=1536)
        self.assertEqual(len(gate_2x2["RU__Lat1"]), 4)

        # 4. Hook-vs-Eager H2O fidelity, 2x2 DiD algebra, OLS covariate residualization & Holm(3)
        sc_e = {0: np.linspace(0.0, 2.0, 1536, dtype=np.float64), 1: np.linspace(2.0, 0.0, 1536, dtype=np.float64)}
        sc_h = {0: sc_e[0] + 1e-6, 1: sc_e[1] - 1e-6}
        fid_rep = compute_hook_vs_eager_h2o_fidelity(
            sc_h, sc_e, it_el["fact_span_indices"], it_el["value_token_index"],
            keep_tokens=502, sink_keep=4, recent_keep=249,
            logits_eager_h2o=[1.0, 3.0, -0.5], logits_hook_h2o=[1.0, 3.0, -0.5],
        )
        self.assertEqual(fid_rep["mean_keep_set_jaccard"], 1.0)
        self.assertEqual(fid_rep["value_tok_survival_agreement"], 1.0)
        self.assertEqual(fid_rep["kl_eager_vs_hook_nats"], 0.0)

        did_r = compute_crossover_2x2_did(y_en_lat=0.30, y_en_nonlat=0.52, y_nl_lat=0.48, y_nl_nonlat=0.34)
        self.assertAlmostEqual(did_r["D_switch"], 0.18, places=12)
        self.assertAlmostEqual(did_r["DiD_interaction"], 0.36, places=12)
        self.assertLess(did_r["identity_abs_err"], 1e-12)

        # Synthetic item rows with true switch effect = +0.20 plus multiplicative ctx x norm nuisance
        q_rows = []
        rng = np.random.default_rng(20261231)
        for c_b in (0, 1):
            for v_b in (0, 1):
                sw_b = int(c_b != v_b)
                for j in range(12):
                    enorm = float(1.0 + 0.4 * v_b + 0.15 * rng.normal())
                    knorm = float(2.0 + 0.3 * v_b + 0.20 * rng.normal())
                    rnk = float(0.1 + 0.5 * v_b + 0.05 * j / 12.0)
                    y_val = 0.25 + 0.20 * sw_b + 0.10 * c_b + 0.08 * enorm + 0.05 * (c_b - 0.5) * enorm
                    q_rows.append({
                        "is_nonlat_ctx": c_b,
                        "is_nonlat_val": v_b,
                        "is_script_switch": sw_b,
                        "gold_tid": 100 * v_b + j,
                        "embed_l2_norm": enorm,
                        "key_proj_l0_norm": knorm,
                        "token_id_rank_norm": rnk,
                        "retain_h2o": y_val,
                    })
        ols_r = compute_ols_covariate_adjusted_crossover(q_rows, "retain_h2o")
        self.assertAlmostEqual(ols_r["D_ols_ctx_x_cov_interaction"], 0.20, places=6)

        rows_8 = [
            {
                "family_id": f"fam_{i}",
                "H1_D_retain_h2o502": 0.12 + 0.01 * i,
                "H2_D_kl_h2o502": -0.35 - 0.02 * i,
                "H3_D_kl_packed_int4": 0.02 + 0.005 * i,
            }
            for i in range(8)
        ]
        h8 = analyze_script_salient_holm3(rows_8)
        h8_rev = analyze_script_salient_holm3(list(reversed(rows_8)))
        self.assertEqual(h8["confirmatory_tier"], "CONFIRMATORY_GE8")
        self.assertEqual(h8["n_rejected_holm3"], 3)
        self.assertEqual(h8["holm3_tests"]["H1_D_retain_h2o502"]["bca_95_ci_D"], h8_rev["holm3_tests"]["H1_D_retain_h2o502"]["bca_95_ci_D"])
        h7 = analyze_script_salient_holm3(rows_8[:7])
        self.assertEqual(h7["confirmatory_tier"], "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES")
        self.assertEqual(h7["n_rejected_holm3"], 0)

        with tempfile.TemporaryDirectory() as td:
            jl = pathlib.Path(td) / "ss.jsonl"
            sample_rows = [
                {"is_nonlat_ctx": 0, "is_nonlat_val": 0, "logits_ref": [0.0, 2.0], "logits_arm": [0.0, 1.8], "value_tok_in_arm": 0.3},
                {"is_nonlat_ctx": 0, "is_nonlat_val": 1, "logits_ref": [0.0, 2.0], "logits_arm": [0.0, 1.9], "value_tok_in_arm": 0.6},
                {"is_nonlat_ctx": 1, "is_nonlat_val": 0, "logits_ref": [0.0, 2.0], "logits_arm": [0.0, 1.9], "value_tok_in_arm": 0.55},
                {"is_nonlat_ctx": 1, "is_nonlat_val": 1, "logits_ref": [0.0, 2.0], "logits_arm": [0.0, 1.7], "value_tok_in_arm": 0.25},
            ]
            jl.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")
            aud = audit_custom_script_salient_jsonl(jl)
            self.assertTrue(aud["conservation_verified"])
            self.assertGreater(aud["crossover_retain"]["D_switch"], 0.25)

        # 5. Live 0-KV SSM + 2-layer Qwen2ForCausalLM + Unified Report / Diff v2 / Atlas / CI Policy Gate
        if _HAS_TORCH:
            import torch

            class _TokObj:
                def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                    return _enc(text)

                def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                    return _dec(ids)

            class _Mamba0KV:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(layer_types=["linear_attention"] * 16, model_type="mamba2", num_hidden_layers=16)
                    self._p = torch.zeros(1)

                def parameters(self):
                    return iter([self._p])

            tok_o = _TokObj()
            self.assertEqual(run_script_salient_mri_suite(_Mamba0KV(), tok_o)["model_kind"], "zero_kv_control")
            try:
                from transformers import Qwen2Config, Qwen2ForCausalLM

                q_cfg = Qwen2Config(
                    vocab_size=4096, hidden_size=64, intermediate_size=128,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                )
                q_cfg._attn_implementation = "eager"
                q_mod = Qwen2ForCausalLM(q_cfg).eval()
                ss_live = run_script_salient_mri_suite(q_mod, tok_o, non_latin_lang="RU", target_len=512, n_pairs_live=1)
                self.assertEqual(ss_live["model_kind"], "transformer_kv")
                self.assertTrue(ss_live["conservation_verified"])
                self.assertIn("crossover_contrasts", ss_live)
                self.assertGreater(ss_live["packed_int4_storage_compression_ratio"], 2.0)
            except ImportError:
                pass

        layer_s = {"model_id": "synth/v125", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_ss = synthesize_unified_omri_report(
            layer_s,
            script_salient_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "hook_vs_eager_audit": {"mean_keep_set_jaccard": 0.998},
                "crossover_contrasts": {
                    "H1_retain_h2o": {"D_switch": 0.14},
                    "H2_kl_h2o": {"D_switch": -0.22},
                    "H3_kl_packed_int4": {"D_switch": 0.01},
                },
            },
        )
        self.assertTrue(u_ss["binary_ci_gates"]["script_salient_conservation_pass"])
        self.assertEqual(u_ss["unified_physical_passport"]["script_salient_hook_eager_jaccard"], 0.998)
        html_ss = render_html_atlas(u_ss)
        self.assertIn("#19 OMRI-SCRIPT-SALIENT-2X2", html_ss)

        u_ss_deg = json.loads(json.dumps(u_ss))
        u_ss_deg["unified_physical_passport"]["script_salient_hook_eager_jaccard"] = 0.94
        df_ss = compare_unified_omri_reports(u_ss, u_ss_deg)
        self.assertIn("SCRIPT_SALIENT_EVICTION_DRIFT", {f["code"] for f in df_ss["structured_findings"]})
        ci_ss = evaluate_omri_ci_policy_gate(u_ss_deg, policy={"min_script_salient_hook_jaccard": 0.99})
        self.assertEqual(ci_ss["exit_code"], 2)

    def test_29_v1_2_6_evict_policy_x_script_and_telescoping(self) -> None:
        import json
        import pathlib
        import tempfile
        import types
        import numpy as np
        from omri import (
            EVICT_POLICY_NAMES,
            ScanConfig,
            analyze_evict_policy_x_script_holm3,
            audit_custom_evict_policy_x_script_jsonl,
            avg_pool1d_zero_pad_np,
            build_evict_policy_2x2_items,
            compare_unified_omri_reports,
            compute_policy_hook_vs_eager_fidelity,
            compute_policy_keep_and_telemetry,
            compute_snapkv_policy_telescoping,
            evaluate_omri_ci_policy_gate,
            render_html_atlas,
            run_evict_policy_x_script_mri_suite,
            synthesize_unified_omri_report,
            upcast_report_to_v125,
            upcast_report_to_v126,
            verify_non_homoglyph_single_token_pools,
        )
        from omri.mcp_server import handle_mcp_tool_call

        # 1. Upcaster v1.2.6 + v1.2.5 alias + ScanConfig path sanitization
        self.assertEqual(upcast_report_to_v126({"schema_version": "1.2.5"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v125({"schema_version": "1.2.4"})["schema_version"], "1.3.8")
        sc = ScanConfig(model_id="test/v126", run_evict_policy_x_script_mri=True, evict_policy_x_script_jsonl="/secret/dir/ep.jsonl")
        self.assertEqual(sc.to_public_dict()["evict_policy_x_script_jsonl"], "ep.jsonl")

        # 2. Exact |keep| == 502, uniform S_protect, ascending/descending KeyL2 tie-breaking & Streaming floor
        rng = np.random.default_rng(20261231)
        sc_attn = rng.random(1536)
        sc_kn = np.full(1536, 1.0, dtype=np.float64)
        sc_kn[100] = 0.25  # smallest norm -> kept by keyl2_min_502, evicted by keyl2_max_502
        sc_kn[200] = 9.50  # largest norm -> kept by keyl2_max_502, evicted by keyl2_min_502
        s_prot = set(range(4)) | set(range(1536 - 249, 1536))
        for pn in EVICT_POLICY_NAMES:
            arg_s = None if pn == "streaming_502" else (sc_kn if "keyl2" in pn else sc_attn)
            res = compute_policy_keep_and_telemetry(1536, arg_s, value_token_index=100, policy_name=pn, keep_tokens=502, sink_keep=4, recent_keep=249)
            self.assertEqual(len(res["keep_indices"]), 502)
            self.assertEqual(res["keep_indices"], sorted(set(res["keep_indices"])))
            if pn == "streaming_502":
                self.assertEqual(res["value_tok_in_arm"], 0)
            else:
                self.assertTrue(s_prot.issubset(set(res["keep_indices"])))
            if pn == "keyl2_min_502":
                self.assertEqual(res["value_tok_in_arm"], 1)
                self.assertNotIn(200, res["keep_indices"])
            if pn == "keyl2_max_502":
                self.assertEqual(res["value_tok_in_arm"], 0)
                self.assertIn(200, res["keep_indices"])

        # 3. avg_pool1d parity vs PyTorch (if available)
        x_np = rng.random(257)
        y_np = avg_pool1d_zero_pad_np(x_np, kernel_size=5)
        self.assertEqual(y_np.shape, x_np.shape)
        try:
            import torch
            import torch.nn.functional as F

            y_pt = F.avg_pool1d(torch.tensor(x_np, dtype=torch.float64)[None, None, :], kernel_size=5, stride=1, padding=2)[0, 0].numpy()
            self.assertLess(float(np.max(np.abs(y_np - y_pt))), 1e-12)
        except ImportError:
            pass

        # 4. Exact telescoping & Hook-vs-Eager per-policy fidelity
        tel = compute_snapkv_policy_telescoping(0.22, 0.14, 0.11)
        self.assertLessEqual(tel["telescoping_abs_err"], 1e-12)
        self.assertAlmostEqual(tel["delta_window_h2ow32_minus_h2o"], -0.08, places=12)
        self.assertAlmostEqual(tel["delta_pool_snapkv_minus_h2ow32"], -0.03, places=12)
        fid = compute_policy_hook_vs_eager_fidelity(
            {"h2o_502": {0: sc_attn}, "snapkv_w32_502": {0: sc_attn}},
            {"h2o_502": {0: sc_attn + 1e-9}, "snapkv_w32_502": {0: sc_attn + 1e-9}},
            value_token_index=700, keep_tokens=502, sink_keep=4, recent_keep=249,
        )
        self.assertEqual(fid["h2o_502"]["mean_keep_set_jaccard"], 1.0)
        self.assertEqual(fid["snapkv_w32_502"]["mean_keep_set_jaccard"], 1.0)

        # 5. Holm(3) order-invariance & G < 8 downgrade
        rows_9 = [
            {
                "family_id": f"fam_{i:02d}",
                "H1_delta_retain_snapkv_minus_h2o": -0.10 - 0.01 * i,
                "H2_delta_retain_keyl2min_minus_h2o": -0.20 - 0.01 * i,
                "H3_delta_kl_inside_rec_snapkv_minus_h2o": 0.01 * ((-1) ** i),
            }
            for i in range(9)
        ]
        h9 = analyze_evict_policy_x_script_holm3(rows_9)
        h9_rev = analyze_evict_policy_x_script_holm3(list(reversed(rows_9)))
        self.assertEqual(h9["holm3_tests"]["H1_delta_retain_snapkv_minus_h2o"]["p_holm3"], h9_rev["holm3_tests"]["H1_delta_retain_snapkv_minus_h2o"]["p_holm3"])
        self.assertTrue(h9["holm3_tests"]["H1_delta_retain_snapkv_minus_h2o"]["reject_holm3"])
        self.assertTrue(h9["holm3_tests"]["H2_delta_retain_keyl2min_minus_h2o"]["reject_holm3"])
        self.assertEqual(analyze_evict_policy_x_script_holm3(rows_9[:7])["confirmatory_tier"], "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES")

        # 6. Build 2x2 bank asserting Hamming_window == 0 & 64 < d_rec < 249 + JSONL audit
        vocab: Dict[str, int] = {}
        inv_vocab: Dict[int, str] = {}

        def _enc(s: str) -> List[int]:
            toks = []
            for ch in s:
                if ch not in vocab:
                    tid = len(vocab) + 10
                    vocab[ch] = tid
                    inv_vocab[tid] = ch
                toks.append(vocab[ch])
            return toks

        def _dec(ids: List[int]) -> str:
            return "".join(inv_vocab.get(int(x), "") for x in ids)

        pools = verify_non_homoglyph_single_token_pools(_enc, decode_fn=_dec, non_latin_lang="RU", min_targets=12)
        self.assertTrue(pools["eligible"])
        bank = build_evict_policy_2x2_items(_enc, pools, n_pairs_mid=2, n_pairs_rec=2, target_len=1536, recent_keep=249, max_obs_window=64)
        self.assertEqual(len(bank["EN__Lat1"]["inside_rec"]), 4)
        with self.assertRaises(Exception):
            build_evict_policy_2x2_items(_enc, pools, n_pairs_mid=1, n_pairs_rec=1, target_len=1536, recent_keep=249, max_obs_window=64, d_rec_offsets=(32,))

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "ep.jsonl"
            jp.write_text(json.dumps({"d_h2o": 0.22, "d_h2o_w32": 0.14, "d_snapkv_w32": 0.11, "y_en_lat": 0.2, "y_en_nonlat": 0.5, "y_nl_lat": 0.4, "y_nl_nonlat": 0.2}) + "\n", encoding="utf-8")
            aud = audit_custom_evict_policy_x_script_jsonl(jp)
            self.assertTrue(aud["conservation_verified"])

        # 7. Zero-KV SSM guard & live tiny Qwen2 forward test
        try:
            import torch

            class _TokObj:
                def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
                    return _enc(s)

                def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
                    return _dec(ids)

            class _Mamba0KV:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(layer_types=["linear_attention"] * 16, model_type="mamba2", num_hidden_layers=16)
                    self._p = torch.zeros(1)

                def parameters(self):
                    return iter([self._p])

            tok_o = _TokObj()
            self.assertEqual(run_evict_policy_x_script_mri_suite(_Mamba0KV(), tok_o)["model_kind"], "zero_kv_control")
            try:
                from transformers import Qwen2Config, Qwen2ForCausalLM

                q_cfg = Qwen2Config(vocab_size=4096, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
                q_cfg._attn_implementation = "eager"
                q_mod = Qwen2ForCausalLM(q_cfg).eval()
                ep_live = run_evict_policy_x_script_mri_suite(q_mod, tok_o, non_latin_lang="RU", target_len=512, n_pairs_live=1)
                self.assertEqual(ep_live["model_kind"], "transformer_kv")
                self.assertTrue(ep_live["conservation_verified"])
                self.assertTrue(ep_live["streaming_floor_zero_verified"])
                self.assertTrue(ep_live["inside_rec_full_survival_verified"])
            except ImportError:
                pass
        except ImportError:
            pass

        # 8. Fuse gate, Atlas #20, Diff v2, CI _abs gate & MCP 23 instruments
        layer_e = {"model_id": "synth/v126", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_ep = synthesize_unified_omri_report(
            layer_e,
            evict_policy_x_script_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "policy_contrasts": {
                    "H1_delta_retain_snapkv_minus_h2o": -0.05,
                    "H2_delta_retain_keyl2min_minus_h2o": -0.21,
                    "H3_delta_kl_inside_rec_snapkv_minus_h2o": -0.09,
                },
            },
        )
        self.assertTrue(u_ep["binary_ci_gates"]["evict_policy_x_script_conservation_pass"])
        self.assertIn("#20 OMRI-EVICT-POLICY-X-SCRIPT", render_html_atlas(u_ep))
        u_ep_deg = json.loads(json.dumps(u_ep))
        u_ep_deg["unified_physical_passport"]["evict_policy_H1_snapkv_minus_h2o_Dret"] = -0.25
        df_ep = compare_unified_omri_reports(u_ep, u_ep_deg)
        self.assertIn("EVICT_POLICY_SCRIPT_SENSITIVITY_DRIFT", {f["code"] for f in df_ep["structured_findings"]})
        ci_ep = evaluate_omri_ci_policy_gate(u_ep_deg, policy={"max_evict_policy_snapkv_h2o_dret_abs": 0.15})
        self.assertEqual(ci_ep["exit_code"], 2)
        v_info = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(v_info["instruments"]), 34)
        self.assertIn("evict_policy_x_script_mri", v_info["instruments"])

    def test_30_v1_2_7_perhead_span_kv_and_maxpool(self) -> None:
        import json
        import pathlib
        import re as _re
        import tempfile
        import types
        import numpy as np
        from omri import (
            OMRIError,
            PERHEAD_BLOCK1_POLICIES,
            ScanConfig,
            analyze_perhead_span_kv_holm3,
            audit_custom_perhead_span_kv_jsonl,
            build_span5_vs_w1_matched_2x2_items,
            compare_unified_omri_reports,
            compute_perhead_hook_vs_eager_fidelity,
            compute_perhead_or_shared_keep_and_telemetry,
            compute_span_x_pooling_interaction,
            evaluate_omri_ci_policy_gate,
            max_pool1d_pad_neginf_np,
            render_html_atlas,
            run_perhead_span_kv_mri_suite,
            synthesize_unified_omri_report,
            upcast_report_to_v126,
            upcast_report_to_v127,
            verify_contiguous_span5_pools,
            verify_mqa_perhead_shared_identity,
        )
        from omri.mcp_server import handle_mcp_tool_call

        # 1. Upcaster v1.2.7 + v1.2.6 alias + ScanConfig path sanitization
        self.assertEqual(upcast_report_to_v127({"schema_version": "1.2.6"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v126({"schema_version": "1.2.5"})["schema_version"], "1.3.8")
        sc = ScanConfig(model_id="test/v127", run_perhead_span_kv_mri=True, perhead_span_kv_jsonl="/secret/dir/ps.jsonl")
        self.assertEqual(sc.to_public_dict()["perhead_span_kv_jsonl"], "ps.jsonl")

        # 2. max_pool1d_pad_neginf_np parity vs PyTorch F.max_pool1d (including negative values!)
        rng = np.random.default_rng(20261231)
        x_neg = rng.normal(-2.0, 1.5, size=257)
        y_max = max_pool1d_pad_neginf_np(x_neg, kernel_size=5)
        self.assertEqual(y_max.shape, x_neg.shape)
        try:
            import torch
            import torch.nn.functional as F

            y_pt = F.max_pool1d(torch.tensor(x_neg, dtype=torch.float64)[None, None, :], kernel_size=5, stride=1, padding=2)[0, 0].numpy()
            self.assertLess(float(np.max(np.abs(y_max - y_pt))), 1e-12)
        except ImportError:
            pass

        # 3. Per-KV-head vs Shared-layer [H_kv, 502] selection, MQA H_kv==1 bit-exact 0.0 identity, & MaxPool spike rescue
        sc_4h = rng.uniform(0.05, 0.20, size=(4, 1536))
        # Head 2 alone has an isolated 1-token salience spike at index 600 surrounded by near-zero flanks:
        # shared_layer avg5 dilutes it across 4 heads x 5 tokens, whereas per_kv_head + max5/k1 rescues head 2!
        sc_4h[:, 598:603] = 0.0
        sc_4h[2, 600] = 0.65
        s_prot = set(range(4)) | set(range(1536 - 249, 1536))

        for gran in ("shared_layer", "per_kv_head"):
            for pn in PERHEAD_BLOCK1_POLICIES:
                ov = compute_perhead_or_shared_keep_and_telemetry(
                    1536,
                    (None if pn == "streaming_502" else sc_4h),
                    value_token_index=600,
                    fact_span_indices=[600],
                    flank_indices=[598, 599, 601, 602],
                    policy_name=pn,
                    granularity=gran,
                    n_kv_heads=4,
                    keep_tokens=502,
                    sink_keep=4,
                    recent_keep=249,
                )
                self.assertEqual(len(ov["keep_indices_2d"]), 4)
                for row_k in ov["keep_indices_2d"]:
                    self.assertEqual(len(row_k), 502)
                    self.assertEqual(row_k, sorted(set(row_k)))
                    if pn != "streaming_502":
                        self.assertTrue(s_prot.issubset(set(row_k)))

        ov_sh_avg = compute_perhead_or_shared_keep_and_telemetry(
            1536, sc_4h, 600, policy_name="snapkv_w32_avg5_502", granularity="shared_layer",
            scores_shared_1d_check=np.sum(sc_4h, axis=0),
        )
        ov_ph_k1 = compute_perhead_or_shared_keep_and_telemetry(
            1536, sc_4h, 600, policy_name="h2o_w32_502", granularity="per_kv_head",
            scores_shared_1d_check=np.sum(sc_4h, axis=0),
        )
        ov_ph_max = compute_perhead_or_shared_keep_and_telemetry(
            1536, sc_4h, 600, flank_indices=[598, 599, 601, 602],
            policy_name="snapkv_w32_max5_502", granularity="per_kv_head",
        )
        self.assertEqual(ov_sh_avg["retain_frac_kvh"], 0.0)
        self.assertGreater(ov_ph_k1["retain_frac_kvh"], 0.0)
        self.assertEqual(ov_ph_k1["any_head_retained"], 1)
        self.assertGreater(ov_ph_max["retain_frac_kvh"], 0.0)
        self.assertLess(ov_ph_k1["head_diversity_pairwise_jaccard_mid"], 1.0)

        # MQA (H_kv == 1) exact 0.0 identity check
        sc_mqa = sc_4h[:1]
        mqa_ph = compute_perhead_or_shared_keep_and_telemetry(1536, sc_mqa, 600, policy_name="snapkv_w32_avg5_502", granularity="per_kv_head")
        mqa_sh = compute_perhead_or_shared_keep_and_telemetry(1536, sc_mqa, 600, policy_name="snapkv_w32_avg5_502", granularity="shared_layer")
        mqa_chk = verify_mqa_perhead_shared_identity(mqa_ph["keep_indices_2d"], mqa_sh["keep_indices_2d"], [1.0, 2.0], [1.0, 2.0])
        self.assertTrue(mqa_chk["identity_verified"])
        with self.assertRaises(OMRIError):
            verify_mqa_perhead_shared_identity(mqa_ph["keep_indices_2d"], mqa_sh["keep_indices_2d"], [1.0, 2.0], [1.0, 2.1])

        # 4. Contiguous w=5 vs matched-center w=1 pool & 2x2 builder (dL==0, Hamming==1/5, Hamming_window==0)
        vocab: dict[str, int] = {"<pad>": 0, " ": 1, "\n": 2}
        inv_vocab: dict[int, str] = {0: "<pad>", 1: " ", 2: "\n"}

        def _enc_bpe(s: str) -> list[int]:
            out = []
            for tk in _re.findall(r"\n| [A-Za-z0-9]+| [\u0400-\u04ff]+| [\u4e00-\u9fff]|[A-Za-z0-9]+|[\u4e00-\u9fff]|[\u0400-\u04ff]|[^\s]", str(s)):
                if tk not in vocab:
                    tid_n = len(vocab)
                    vocab[tk] = tid_n
                    inv_vocab[tid_n] = tk
                out.append(vocab[tk])
            return out

        def _dec_bpe(ids: list[int]) -> str:
            return "".join(inv_vocab.get(int(i), "?") for i in ids)

        sp_pool = verify_contiguous_span5_pools(_enc_bpe, decode_fn=_dec_bpe, non_latin_lang="RU", min_targets=10)
        self.assertTrue(sp_pool["eligible"])
        self.assertEqual(sp_pool["token_surface_mode"], "space_prefixed")
        s5_bank = build_span5_vs_w1_matched_2x2_items(_enc_bpe, sp_pool, n_pairs_per_cell=2, target_len=1536, recent_keep=249, max_obs_window=64)
        self.assertEqual(len(s5_bank["w1"]["EN__Lat"]), 4)
        self.assertEqual(len(s5_bank["w5"]["RU__Cyr"]), 4)

        # 5. Exact 2x2 Span x Pooling interaction, Hook-vs-Eager per-head fidelity, Holm(3) & JSONL audit
        inter = compute_span_x_pooling_interaction(y_w1_k1=0.80, y_w1_pool=1.20, y_w5_k1=0.85, y_w5_pool=0.70)
        self.assertLessEqual(inter["identity_abs_err"], 1e-12)
        self.assertAlmostEqual(inter["interaction_w5_minus_w1_x_pool_minus_k1"], -0.55, places=12)

        fid_ph = compute_perhead_hook_vs_eager_fidelity(
            {"snapkv_w32_avg5_502": {0: sc_4h}},
            {"snapkv_w32_avg5_502": {0: sc_4h + 1e-10}},
            value_token_index=600,
        )
        self.assertEqual(fid_ph["per_kv_head__snapkv_w32_avg5_502"]["mean_keep_set_jaccard"], 1.0)
        self.assertEqual(fid_ph["shared_layer__snapkv_w32_avg5_502"]["mean_keep_set_jaccard"], 1.0)

        rows_9 = [
            {
                "family_id": f"fam_{i:02d}",
                "H1_kl_perhead_minus_shared_snapkv_w32": -0.18 - 0.01 * i,
                "H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead": -0.25 - 0.01 * i,
                "H3_kl_max5_minus_avg5_w1_perhead": -0.12 - 0.005 * i,
            }
            for i in range(9)
        ]
        h9 = analyze_perhead_span_kv_holm3(rows_9)
        h9_rev = analyze_perhead_span_kv_holm3(list(reversed(rows_9)))
        self.assertEqual(h9["n_rejected_holm3"], 3)
        self.assertEqual(
            h9["holm3_tests"]["H1_kl_perhead_minus_shared_snapkv_w32"]["bca_95_ci"],
            h9_rev["holm3_tests"]["H1_kl_perhead_minus_shared_snapkv_w32"]["bca_95_ci"],
        )
        self.assertEqual(analyze_perhead_span_kv_holm3(rows_9[:7])["confirmatory_tier"], "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES")

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "ps.jsonl"
            jp.write_text(
                json.dumps(
                    {
                        "y_w1_k1": 0.8,
                        "y_w1_pool": 1.1,
                        "y_w5_k1": 0.85,
                        "y_w5_pool": 0.72,
                        "mqa_perhead_keep": mqa_ph["keep_indices_2d"],
                        "mqa_shared_keep": mqa_sh["keep_indices_2d"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            aud = audit_custom_perhead_span_kv_jsonl(jp)
            self.assertTrue(aud["conservation_verified"])
            self.assertEqual(aud["mqa_rows_verified"], 1)

        # 6. Zero-KV SSM guard + live GQA (4:2) & MQA (4:1) Qwen2 forward tests
        if _HAS_TORCH:
            import torch

            class _TokObj:
                def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                    return _enc_bpe(s)

                def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                    return _dec_bpe(ids)

            class _Mamba0KV:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(layer_types=["linear_attention"] * 16, model_type="mamba2", num_hidden_layers=16)
                    self._p = torch.zeros(1)

                def parameters(self):
                    return iter([self._p])

            tok_o = _TokObj()
            self.assertEqual(run_perhead_span_kv_mri_suite(_Mamba0KV(), tok_o)["model_kind"], "zero_kv_control")
            try:
                from transformers import Qwen2Config, Qwen2ForCausalLM

                q_gqa = Qwen2Config(vocab_size=4096, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
                q_gqa._attn_implementation = "eager"
                ps_gqa = run_perhead_span_kv_mri_suite(Qwen2ForCausalLM(q_gqa).eval(), tok_o, non_latin_lang="RU", target_len=512, n_pairs_live=1)
                self.assertEqual(ps_gqa["model_kind"], "transformer_kv")
                self.assertTrue(ps_gqa["conservation_verified"])
                self.assertTrue(ps_gqa["exact_byte_parity_verified"])

                q_mqa = Qwen2Config(vocab_size=4096, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1, max_position_embeddings=2048)
                q_mqa._attn_implementation = "eager"
                ps_mqa = run_perhead_span_kv_mri_suite(Qwen2ForCausalLM(q_mqa).eval(), tok_o, non_latin_lang="RU", target_len=512, n_pairs_live=1)
                self.assertTrue(ps_mqa["mqa_identity_verified_if_hkv1"])
                self.assertAlmostEqual(ps_mqa["perhead_span_contrasts"]["H1_kl_perhead_minus_shared_snapkv_w32"], 0.0, places=12)
            except ImportError:
                pass

        # 7. Fuse gate (23rd gate), Atlas #21, Diff v2, CI policy gate & MCP 24 instruments
        layer_p = {"model_id": "synth/v127", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_ps = synthesize_unified_omri_report(
            layer_p,
            perhead_span_kv_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "perhead_span_contrasts": {
                    "H1_kl_perhead_minus_shared_snapkv_w32": -0.22,
                    "H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead": -0.31,
                    "H3_kl_max5_minus_avg5_w1_perhead": -0.14,
                },
            },
        )
        self.assertTrue(u_ps["binary_ci_gates"]["perhead_span_kv_conservation_pass"])
        self.assertIn("#21 OMRI-PERHEAD-AND-SPAN-KV", render_html_atlas(u_ps))
        u_ps_deg = json.loads(json.dumps(u_ps))
        u_ps_deg["unified_physical_passport"]["perhead_span_H1_perhead_minus_shared_dKL"] = 0.25
        df_ps = compare_unified_omri_reports(u_ps, u_ps_deg)
        self.assertIn("PERHEAD_SPAN_KV_EVICTION_DRIFT", {f["code"] for f in df_ps["structured_findings"]})
        ci_ps = evaluate_omri_ci_policy_gate(u_ps_deg, policy={"max_perhead_vs_shared_snapkv_dkl_nats": 0.05})
        self.assertEqual(ci_ps["exit_code"], 2)
        v_info_24 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(v_info_24["instruments"]), 34)
        self.assertIn("perhead_span_kv_mri", v_info_24["instruments"])

    def test_31_v1_2_8_head_sync_mediation_and_adakv_ragged_mask(self) -> None:
        import json
        import pathlib
        import re as _re
        import tempfile
        import types
        import numpy as np
        from omri import (
            HEAD_SYNC_ARM_ROLES,
            HEAD_SYNC_BLOCK1_ORACLE_ARMS,
            OMRIError,
            ScanConfig,
            analyze_head_sync_adakv_holm3,
            audit_custom_head_sync_adakv_jsonl,
            build_ragged_gqa_4d_additive_mask_np,
            compare_unified_omri_reports,
            compute_2x2_mediation_decomposition,
            compute_adakv_matched_active_keep_sets,
            compute_consensus_bridge_keep_sets,
            compute_perhead_or_shared_keep_and_telemetry,
            compute_sdpa_vs_eager_baseline_consistency,
            compute_target_pinned_2x2_mediation_keep_sets,
            evaluate_omri_ci_policy_gate,
            render_html_atlas,
            run_head_sync_adakv_mri_suite,
            synthesize_unified_omri_report,
            upcast_report_to_v127,
            upcast_report_to_v128,
            verify_mqa_7arm_identity,
            verify_ragged_gqa_attention_vs_unpadded_torch,
        )
        from omri.mcp_server import handle_mcp_tool_call

        # 1. Upcaster v1.2.8 + v1.2.7 alias + ScanConfig path sanitization + oracle role cordon
        self.assertEqual(upcast_report_to_v128({"schema_version": "1.2.7"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v127({"schema_version": "1.2.6"})["schema_version"], "1.3.8")
        sc = ScanConfig(model_id="test/v128", run_head_sync_adakv_mri=True, head_sync_adakv_jsonl="/secret/dir/hs.jsonl")
        self.assertEqual(sc.to_public_dict()["head_sync_adakv_jsonl"], "hs.jsonl")
        self.assertEqual(HEAD_SYNC_ARM_ROLES["sync_bg_perhead_target_502"], "mechanistic_oracle")
        self.assertEqual(HEAD_SYNC_ARM_ROLES["perhead_bg_shared_target_502"], "mechanistic_oracle")
        self.assertEqual(HEAD_SYNC_ARM_ROLES["adakv_w32_avg5_a25_502"], "deployable_zero_oracle")
        self.assertEqual(HEAD_SYNC_ARM_ROLES["consensus_lam05_w32_avg5_502"], "deployable_zero_oracle")

        # 2. Block-1 2x2 Target-Pinned Mediation invariants & S_protect guard
        rng = np.random.default_rng(20261231)
        sc_4h = rng.uniform(0.02, 0.25, size=(4, 1536))
        sc_4h[0] *= 5.0  # head 0 is retrieval-heavy; heads 1..3 have lower middle mass
        sc_4h[:, 638:643] = 0.0
        sc_4h[0, 640] = 0.90  # kept in head 0, evicted in heads 1..3 and diluted in shared
        with self.assertRaises(OMRIError):
            compute_target_pinned_2x2_mediation_keep_sets(1536, sc_4h, value_token_index=2)
        with self.assertRaises(OMRIError):
            compute_target_pinned_2x2_mediation_keep_sets(1536, sc_4h, value_token_index=1400)

        med = compute_target_pinned_2x2_mediation_keep_sets(1536, sc_4h, value_token_index=640, fact_span_indices=[640])
        self.assertEqual(med["target_retention_diff_SP_minus_PP"], 0.0)
        self.assertEqual(med["target_retention_diff_PS_minus_SS"], 0.0)
        self.assertGreaterEqual(med["own_head_mid_mass_gain_PP_minus_SP"], -1e-12)
        ref_sh = compute_perhead_or_shared_keep_and_telemetry(1536, sc_4h, 640, policy_name="snapkv_w32_avg5_502", granularity="shared_layer")
        ref_ph = compute_perhead_or_shared_keep_and_telemetry(1536, sc_4h, 640, policy_name="snapkv_w32_avg5_502", granularity="per_kv_head")
        self.assertEqual(med["arms"]["shared_layer_502"]["keep_indices_2d"], ref_sh["keep_indices_2d"])
        self.assertEqual(med["arms"]["per_kv_head_502"]["keep_indices_2d"], ref_ph["keep_indices_2d"])
        self.assertEqual(
            med["arms"]["sync_bg_perhead_target_502"]["z_target_per_head"],
            med["arms"]["per_kv_head_502"]["z_target_per_head"],
        )
        self.assertGreaterEqual(med["arms"]["sync_bg_perhead_target_502"]["head_diversity_pairwise_jaccard_mid"], 248.0 / 250.0)

        dec_2x2 = compute_2x2_mediation_decomposition(1.10, 1.45, 3.60, 4.05)
        self.assertLessEqual(dec_2x2["identity_abs_err"], 1e-12)
        self.assertAlmostEqual(
            dec_2x2["target_on_sync_bg_Tc"] + dec_2x2["bg_desync_at_perhead_target_H1"],
            dec_2x2["total_PP_minus_SS"],
            places=12,
        )

        # 3. Block-2 Zero-Oracle Ada-KV (strictly blind to i*_q!) & Consensus Bridge
        ada25_a = compute_adakv_matched_active_keep_sets(1536, sc_4h, value_token_index=640, alpha=0.25)
        ada25_b = compute_adakv_matched_active_keep_sets(1536, sc_4h, value_token_index=100, alpha=0.25)
        self.assertEqual(ada25_a["keep_indices_ragged"], ada25_b["keep_indices_ragged"])
        self.assertEqual(ada25_a["active_tokens_sum"], 4 * 502)
        self.assertGreater(ada25_a["k_per_head"][0], 502)
        self.assertGreaterEqual(min(ada25_a["a_per_head"]), 62)
        self.assertGreater(ada25_a["padded_dense_layer_bytes"], ada25_a["active_payload_layer_bytes"])

        cons0 = compute_consensus_bridge_keep_sets(1536, sc_4h, value_token_index=640, lam=0.0)
        self.assertEqual(cons0["keep_indices_2d"], ref_ph["keep_indices_2d"])
        cons05_a = compute_consensus_bridge_keep_sets(1536, sc_4h, value_token_index=640, lam=0.5)
        cons05_b = compute_consensus_bridge_keep_sets(1536, sc_4h, value_token_index=200, lam=0.5)
        self.assertEqual(cons05_a["keep_indices_2d"], cons05_b["keep_indices_2d"])

        # MQA (H_kv == 1) 7-arm bit-exact collapse
        sc_mqa = sc_4h[:1]
        mqa_med = compute_target_pinned_2x2_mediation_keep_sets(1536, sc_mqa, 640)["arms"]
        mqa_7 = {k: v["keep_indices_2d"] for k, v in mqa_med.items()}
        mqa_7["adakv_w32_avg5_a25_502"] = compute_adakv_matched_active_keep_sets(1536, sc_mqa, 640, alpha=0.25)["keep_indices_ragged"]
        mqa_7["adakv_w32_avg5_a50_502"] = compute_adakv_matched_active_keep_sets(1536, sc_mqa, 640, alpha=0.50)["keep_indices_ragged"]
        mqa_7["consensus_lam05_w32_avg5_502"] = compute_consensus_bridge_keep_sets(1536, sc_mqa, 640, lam=0.5)["keep_indices_2d"]
        mqa_z = {k: [1.5, -0.5, 2.2] for k in HEAD_SYNC_BLOCK1_ORACLE_ARMS}
        self.assertTrue(verify_mqa_7arm_identity(mqa_7, mqa_z)["identity_verified"])

        # 4. 4D Ragged GQA Mask structure & PyTorch SDPA/Eager vs unpadded per-head verification
        m4_np = build_ragged_gqa_4d_additive_mask_np([420, 584], n_q_heads=4, suffix_len=3, k_max=584, mask_fill_value=-65504.0)
        self.assertEqual(m4_np.shape, (1, 4, 3, 587))
        self.assertEqual(float(m4_np[0, 0, 0, 419]), 0.0)
        self.assertEqual(float(m4_np[0, 0, 0, 420]), -65504.0)
        self.assertEqual(float(m4_np[0, 2, 0, 583]), 0.0)
        self.assertEqual(float(m4_np[0, 2, 0, 585]), -65504.0)
        self.assertEqual(float(m4_np[0, 2, 2, 586]), 0.0)

        sb_cons = compute_sdpa_vs_eager_baseline_consistency([[1.0, 2.0, 0.5], [0.0, 3.0, 1.0]], [[1.0, 2.0, 0.5], [0.0, 3.0, 1.0]])
        self.assertEqual(sb_cons["mean_kl_full_sdpa_vs_eager_nats"], 0.0)
        self.assertTrue(sb_cons["consistent_kl_le_1e3"])

        # 5. Holm(3), JSONL audit, 0-KV guard & live GQA/MQA Qwen2 forward tests
        rows_9 = [
            {
                "family_id": f"fam_{i:02d}",
                "H1_kl_bg_desync_perhead_minus_sync_bg_phtgt": 2.10 + 0.08 * i,
                "H2_kl_adakv_a25_minus_perhead": -1.35 - 0.05 * i,
                "H3_kl_adakv_a25_minus_shared": 0.65 + 0.04 * i,
            }
            for i in range(9)
        ]
        h9 = analyze_head_sync_adakv_holm3(rows_9)
        h9_rev = analyze_head_sync_adakv_holm3(list(reversed(rows_9)))
        self.assertEqual(h9["n_rejected_holm3"], 3)
        self.assertEqual(
            h9["holm3_tests"]["H1_kl_bg_desync_perhead_minus_sync_bg_phtgt"]["bca_95_ci_descriptive"],
            h9_rev["holm3_tests"]["H1_kl_bg_desync_perhead_minus_sync_bg_phtgt"]["bca_95_ci_descriptive"],
        )
        self.assertEqual(analyze_head_sync_adakv_holm3(rows_9[:7])["confirmatory_tier"], "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES")

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "hs.jsonl"
            jp.write_text(
                json.dumps(
                    {
                        "y_ss": 1.1,
                        "y_sp": 1.4,
                        "y_ps": 3.5,
                        "y_pp": 3.9,
                        "adakv_k_per_head": ada25_a["k_per_head"],
                        "expected_keep_tokens": 502,
                        "mqa_keep_sets_by_arm": mqa_7,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            aud = audit_custom_head_sync_adakv_jsonl(jp)
            self.assertTrue(aud["conservation_verified"])
            self.assertEqual(aud["active_parity_rows_verified"], 1)
            self.assertEqual(aud["mqa_rows_verified"], 1)

        if _HAS_TORCH:
            import torch

            gen_t = torch.Generator().manual_seed(20261231)
            for dt_t in (torch.float32, torch.float16):
                q_s = torch.randn((1, 8, 7, 32), generator=gen_t).to(dt_t)
                kp_f = torch.randn((1, 4, 1536, 32), generator=gen_t).to(dt_t)
                vp_f = torch.randn((1, 4, 1536, 32), generator=gen_t).to(dt_t)
                ks_s = torch.randn((1, 4, 7, 32), generator=gen_t).to(dt_t)
                vs_s = torch.randn((1, 4, 7, 32), generator=gen_t).to(dt_t)
                chk_r = verify_ragged_gqa_attention_vs_unpadded_torch(q_s, kp_f, vp_f, ks_s, vs_s, ada25_a["keep_indices_ragged"])
                self.assertTrue(chk_r["verified"])

            vocab: dict[str, int] = {"<pad>": 0, " ": 1, "\n": 2}
            inv_vocab: dict[int, str] = {0: "<pad>", 1: " ", 2: "\n"}

            def _enc_bpe(s: str) -> list[int]:
                out = []
                for tk in _re.findall(r"\n| [A-Za-z0-9]+| [\u0400-\u04ff]+| [\u4e00-\u9fff]|[A-Za-z0-9]+|[\u4e00-\u9fff]|[\u0400-\u04ff]|[^\s]", str(s)):
                    if tk not in vocab:
                        tid_n = len(vocab)
                        vocab[tk] = tid_n
                        inv_vocab[tid_n] = tk
                    out.append(vocab[tk])
                return out

            def _dec_bpe(ids: list[int]) -> str:
                return "".join(inv_vocab.get(int(i), "?") for i in ids)

            class _TokObj:
                def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                    return _enc_bpe(s)

                def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                    return _dec_bpe(ids)

            class _Mamba0KV:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(layer_types=["linear_attention"] * 16, model_type="mamba2", num_hidden_layers=16)
                    self._p = torch.zeros(1)

                def parameters(self):
                    return iter([self._p])

            tok_o = _TokObj()
            self.assertEqual(run_head_sync_adakv_mri_suite(_Mamba0KV(), tok_o)["model_kind"], "zero_kv_control")
            try:
                from transformers import Qwen2Config, Qwen2ForCausalLM

                q_gqa = Qwen2Config(vocab_size=4096, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
                q_gqa._attn_implementation = "eager"
                hs_gqa = run_head_sync_adakv_mri_suite(Qwen2ForCausalLM(q_gqa).eval(), tok_o, non_latin_lang="RU", target_len=512, n_pairs_live=1)
                self.assertEqual(hs_gqa["model_kind"], "transformer_kv")
                self.assertTrue(hs_gqa["conservation_verified"])
                self.assertTrue(hs_gqa["active_byte_parity_verified"])
                self.assertTrue(hs_gqa["target_pinning_zero_delta_verified"])

                q_mqa = Qwen2Config(vocab_size=4096, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1, max_position_embeddings=2048)
                q_mqa._attn_implementation = "eager"
                hs_mqa = run_head_sync_adakv_mri_suite(Qwen2ForCausalLM(q_mqa).eval(), tok_o, non_latin_lang="RU", target_len=512, n_pairs_live=1)
                self.assertTrue(hs_mqa["mqa_7arm_identity_verified_if_hkv1"])
                self.assertAlmostEqual(hs_mqa["head_sync_adakv_contrasts"]["H1_kl_bg_desync_perhead_minus_sync_bg_phtgt"], 0.0, places=12)
            except ImportError:
                pass

        # 6. Fuse gate (24th gate), Atlas #22, Diff v2, CI policy gate & MCP 25 instruments
        layer_p = {"model_id": "synth/v128", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_hs = synthesize_unified_omri_report(
            layer_p,
            head_sync_adakv_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "head_sync_adakv_contrasts": {
                    "H1_kl_bg_desync_perhead_minus_sync_bg_phtgt": 2.40,
                    "H2_kl_adakv_a25_minus_perhead": -1.55,
                    "H3_kl_adakv_a25_minus_shared": 0.45,
                },
            },
        )
        self.assertTrue(u_hs["binary_ci_gates"]["head_sync_adakv_conservation_pass"])
        self.assertIn("#22 OMRI-HEAD-SYNC-VS-ADAKV", render_html_atlas(u_hs))
        u_hs_deg = json.loads(json.dumps(u_hs))
        u_hs_deg["unified_physical_passport"]["head_sync_H3_adakv_vs_shared_dKL"] = 0.85
        df_hs = compare_unified_omri_reports(u_hs, u_hs_deg)
        self.assertIn("HEAD_SYNC_ADAKV_EVICTION_DRIFT", {f["code"] for f in df_hs["structured_findings"]})
        ci_hs = evaluate_omri_ci_policy_gate(u_hs_deg, policy={"max_head_sync_adakv_vs_shared_dkl_nats": 0.50})
        self.assertEqual(ci_hs["exit_code"], 2)
        v_info_25 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(v_info_25["instruments"]), 34)
        self.assertIn("head_sync_adakv_mri", v_info_25["instruments"])

    def test_32_v1_2_9_consensus_pyramid_physmem_and_strata(self) -> None:
        import json
        import pathlib
        import re as _re
        import tempfile
        import types
        import numpy as np
        from omri import (
            CONSENSUS_PYRAMID_ARM_ROLES,
            CONSENSUS_PYRAMID_BLOCK1_ARMS,
            CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS,
            OMRIError,
            ScanConfig,
            analyze_consensus_pyramid_holm3,
            audit_custom_consensus_pyramid_jsonl,
            compare_unified_omri_reports,
            compute_adakv_matched_active_keep_sets,
            compute_coherence_ratio_np,
            compute_consensus_bridge_arm,
            compute_delta_logz_stats,
            compute_perhead_or_shared_keep_and_telemetry,
            compute_pyramid_kv_keep_sets,
            compute_pyramid_kv_schedule,
            compute_shared_padded_matched_keep_sets,
            compute_stratum_matched_sync_desync_keep_sets,
            evaluate_omri_ci_policy_gate,
            render_html_atlas,
            run_consensus_pyramid_mri_suite,
            synthesize_unified_omri_report,
            upcast_report_to_v128,
            upcast_report_to_v129,
        )
        from omri.mcp_server import handle_mcp_tool_call

        # 1. Upcaster v1.2.9 + v1.2.8 alias + ScanConfig path sanitization + role cordon
        self.assertEqual(upcast_report_to_v129({"schema_version": "1.2.8"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v128({"schema_version": "1.2.7"})["schema_version"], "1.3.8")
        sc = ScanConfig(model_id="test/v129", run_consensus_pyramid_mri=True, consensus_pyramid_jsonl="/secret/dir/cp.jsonl")
        self.assertEqual(sc.to_public_dict()["consensus_pyramid_jsonl"], "cp.jsonl")
        self.assertEqual(len(CONSENSUS_PYRAMID_BLOCK1_ARMS), 10)
        self.assertEqual(len(CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS), 2)
        for ak in CONSENSUS_PYRAMID_BLOCK1_ARMS:
            self.assertEqual(CONSENSUS_PYRAMID_ARM_ROLES[ak], "deployable_zero_oracle")
        for ak in CONSENSUS_PYRAMID_BLOCK2_ORACLE_ARMS:
            self.assertEqual(CONSENSUS_PYRAMID_ARM_ROLES[ak], "mechanistic_oracle_diagnostic")

        # 2. PyramidKV symmetric integer linear funnel schedule (L=1, 16, 22, 30, 32, 36, 40)
        for n_l in (1, 16, 22, 30, 32, 36, 40):
            sch = compute_pyramid_kv_schedule(n_l, k_mean=502, sink_keep=4, recent_keep=249)
            self.assertEqual(sch["total_tokens"], 502 * n_l)
            self.assertTrue(sch["mirror_symmetry_verified"])
            self.assertGreaterEqual(sch["k_min"], 253)
            self.assertLessEqual(sch["k_max"], 751)
            self.assertGreaterEqual(sch["a_min"], 0)
            self.assertLessEqual(sch["a_max"], 498)
            if n_l > 1:
                self.assertEqual(sch["k_per_layer"][0], 751)
                self.assertEqual(sch["k_per_layer"][-1], 253)

        # 3. Block-1 deployable arms (consensus lam025/05/075, pyramid shared/perhead incl A_l=0, padded-matched parity)
        rng = np.random.default_rng(20270123)
        sc_4h = rng.uniform(0.02, 0.25, size=(4, 1536))
        sc_4h[0] *= 5.0
        sc_4h[:, 638:643] = 0.0
        sc_4h[0, 640] = 0.90

        c025 = compute_consensus_bridge_arm(1536, sc_4h, value_token_index=640, lam=0.25)
        c05 = compute_consensus_bridge_arm(1536, sc_4h, value_token_index=640, lam=0.50)
        c075 = compute_consensus_bridge_arm(1536, sc_4h, value_token_index=640, lam=0.75)
        self.assertEqual(c025["arm_name"], "consensus_lam025_w32_avg5_502")
        self.assertEqual(c05["arm_name"], "consensus_lam05_w32_avg5_502")
        self.assertEqual(c075["arm_name"], "consensus_lam075_w32_avg5_502")
        self.assertEqual(c05["keep_indices_2d"], compute_consensus_bridge_arm(1536, sc_4h, value_token_index=100, lam=0.50)["keep_indices_2d"])

        py_a0 = compute_pyramid_kv_keep_sets(1536, sc_4h, k_layer=253, value_token_index=640, granularity="shared_layer")
        self.assertEqual(py_a0["a_layer"], 0)
        self.assertEqual(len(py_a0["keep_indices_2d"][0]), 253)
        self.assertEqual(py_a0["retain_frac_kvh"], 0.0)
        py_mid = compute_pyramid_kv_keep_sets(1536, sc_4h, k_layer=502, value_token_index=640, granularity="shared_layer")
        ref_sh = compute_perhead_or_shared_keep_and_telemetry(1536, sc_4h, 640, policy_name="snapkv_w32_avg5_502", granularity="shared_layer")
        self.assertEqual(py_mid["keep_indices_2d"], ref_sh["keep_indices_2d"])

        ada_d = compute_adakv_matched_active_keep_sets(1536, sc_4h, value_token_index=640, alpha=0.25, head_dim=128, elem_bytes=2)
        mat_d = compute_shared_padded_matched_keep_sets(1536, sc_4h, ada_d["k_max"], value_token_index=640, head_dim=128, elem_bytes=2)
        self.assertEqual(mat_d["padded_dense_layer_bytes"], ada_d["padded_dense_layer_bytes"])
        self.assertEqual(mat_d["keep_indices_2d"], compute_shared_padded_matched_keep_sets(1536, sc_4h, ada_d["k_max"], value_token_index=100, head_dim=128, elem_bytes=2)["keep_indices_2d"])

        # 4. Block-2 cordoned 5x5 stratum-matched sync vs desync + observational R_coh & Delta log Z
        with self.assertRaises(OMRIError):
            compute_stratum_matched_sync_desync_keep_sets(1536, sc_4h, value_token_index=2, mode="sync")
        st_sync = compute_stratum_matched_sync_desync_keep_sets(1536, sc_4h, value_token_index=640, mode="sync", seed=42)
        st_desync = compute_stratum_matched_sync_desync_keep_sets(1536, sc_4h, value_token_index=640, mode="desync", seed=42)
        self.assertEqual(st_sync["z_target_per_head"], st_desync["z_target_per_head"])
        self.assertEqual(st_sync["stratum_quota_sum"], 249)
        self.assertEqual(st_desync["stratum_quota_sum"], 249)
        self.assertGreater(st_sync["head_diversity_pairwise_jaccard_mid"], 247.0 / 250.0)
        self.assertLess(st_desync["head_diversity_pairwise_jaccard_mid"], 0.40)
        # MQA (H_kv == 1) exact bit-identity between sync & desync
        sc_mqa = sc_4h[:1]
        self.assertEqual(
            compute_stratum_matched_sync_desync_keep_sets(1536, sc_mqa, 640, mode="sync", seed=42)["keep_indices_2d"],
            compute_stratum_matched_sync_desync_keep_sets(1536, sc_mqa, 640, mode="desync", seed=42)["keep_indices_2d"],
        )

        self.assertAlmostEqual(compute_coherence_ratio_np([[1.0, 0.0], [1.0, 0.0]]), 1.0, places=12)
        self.assertAlmostEqual(compute_coherence_ratio_np([[1.0, 0.0], [-1.0, 0.0]]), 0.0, places=12)
        self.assertAlmostEqual(compute_coherence_ratio_np([[1.0, 0.0], [0.0, 1.0]]), 1.0 / np.sqrt(2.0), places=12)
        dlz = compute_delta_logz_stats([2.5, 1.5], [2.0, 2.0])
        self.assertAlmostEqual(dlz["signed_mean_delta_log_z"], 0.0, places=12)
        self.assertAlmostEqual(dlz["abs_mean_delta_log_z"], 0.5, places=12)

        # 5. 100%-deployable Holm(3) (G_min=10 guard + permutation invariance) & JSONL audit
        rows_11 = [
            {
                "family_id": f"fam_{i:02d}",
                "H1_kl_consensus05_minus_adakv_a25": -0.32 - 0.02 * i,
                "H2_kl_adakv_a25_minus_shared_padded_matched": 0.48 + 0.03 * i,
                "H3_kl_pyramid_shared_minus_shared_502": -0.15 - 0.01 * i,
            }
            for i in range(11)
        ]
        h11 = analyze_consensus_pyramid_holm3(rows_11)
        h11_rev = analyze_consensus_pyramid_holm3(list(reversed(rows_11)))
        self.assertEqual(h11["oracle_arms_in_holm3"], 0)
        self.assertEqual(h11["n_rejected_holm3"], 3)
        self.assertEqual(h11["confirmatory_tier"], "CONFIRMATORY_GE10")
        self.assertEqual(
            h11["holm3_tests"]["H1_kl_consensus05_minus_adakv_a25"]["bca_95_ci_descriptive"],
            h11_rev["holm3_tests"]["H1_kl_consensus05_minus_adakv_a25"]["bca_95_ci_descriptive"],
        )
        self.assertEqual(analyze_consensus_pyramid_holm3(rows_11[:9])["confirmatory_tier"], "DOWNGRADED_DESCRIPTIVE_LT10_LINEAGES")

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "cp.jsonl"
            sch32 = compute_pyramid_kv_schedule(32)
            jp.write_text(
                json.dumps(
                    {
                        "pyramid_k_per_layer": sch32["k_per_layer"],
                        "k_mean": 502,
                        "adakv_k_per_head": ada_d["k_per_head"],
                        "shared_padded_matched_m_l": ada_d["k_max"],
                        "z_sync_per_head": st_sync["z_target_per_head"],
                        "z_desync_per_head": st_desync["z_target_per_head"],
                        "r_coh": 0.62,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            aud = audit_custom_consensus_pyramid_jsonl(jp)
            self.assertTrue(aud["conservation_verified"])
            self.assertEqual(aud["pyramid_schedules_verified"], 1)
            self.assertEqual(aud["padded_matched_rows_verified"], 1)
            self.assertEqual(aud["stratum_pinning_rows_verified"], 1)
            self.assertEqual(aud["coherence_rows_verified"], 1)

        # 6. Zero-KV SSM guard + live GQA & MQA Qwen2 tests
        if _HAS_TORCH:
            import torch

            vocab: dict[str, int] = {"<pad>": 0, " ": 1, "\n": 2}
            inv_vocab: dict[int, str] = {0: "<pad>", 1: " ", 2: "\n"}

            def _enc_bpe(s: str) -> list[int]:
                out = []
                for tk in _re.findall(r"\n| [A-Za-z0-9]+| [\u0400-\u04ff]+| [\u4e00-\u9fff]|[A-Za-z0-9]+|[\u4e00-\u9fff]|[\u0400-\u04ff]|[^\s]", str(s)):
                    if tk not in vocab:
                        tid_n = len(vocab)
                        vocab[tk] = tid_n
                        inv_vocab[tid_n] = tk
                    out.append(vocab[tk])
                return out

            def _dec_bpe(ids: list[int]) -> str:
                return "".join(inv_vocab.get(int(i), "?") for i in ids)

            class _TokObj:
                def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                    return _enc_bpe(s)

                def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                    return _dec_bpe(ids)

            class _Mamba0KV:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(layer_types=["linear_attention"] * 16, model_type="mamba2", num_hidden_layers=16)
                    self._p = torch.zeros(1)

                def parameters(self):
                    return iter([self._p])

            tok_o = _TokObj()
            self.assertEqual(run_consensus_pyramid_mri_suite(_Mamba0KV(), tok_o)["model_kind"], "zero_kv_control")
            try:
                from transformers import Qwen2Config, Qwen2ForCausalLM

                q_gqa = Qwen2Config(vocab_size=4096, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
                q_gqa._attn_implementation = "eager"
                cp_gqa = run_consensus_pyramid_mri_suite(Qwen2ForCausalLM(q_gqa).eval(), tok_o, non_latin_lang="RU", target_len=512, n_pairs_live=1)
                self.assertEqual(cp_gqa["model_kind"], "transformer_kv")
                self.assertTrue(cp_gqa["conservation_verified"])
                self.assertTrue(cp_gqa["pyramid_exact_sum_verified"])
                self.assertTrue(cp_gqa["padded_matched_byte_parity_verified"])
                self.assertTrue(cp_gqa["stratum_target_pinning_zero_delta_verified"])

                q_mqa = Qwen2Config(vocab_size=4096, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1, max_position_embeddings=2048)
                q_mqa._attn_implementation = "eager"
                cp_mqa = run_consensus_pyramid_mri_suite(Qwen2ForCausalLM(q_mqa).eval(), tok_o, non_latin_lang="RU", target_len=512, n_pairs_live=1)
                self.assertTrue(cp_mqa["mqa_identity_verified_if_hkv1"])
                self.assertAlmostEqual(cp_mqa["consensus_pyramid_contrasts"]["block2_diagnostic_sync_minus_desync_dKL"], 0.0, places=12)
            except ImportError:
                pass

        # 7. Fuse gate (25th gate), Atlas #23, Diff v2, CI policy gate & MCP 26 instruments
        layer_p = {"model_id": "synth/v129", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_cp = synthesize_unified_omri_report(
            layer_p,
            consensus_pyramid_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "consensus_pyramid_contrasts": {
                    "H1_kl_consensus05_minus_adakv_a25": -0.35,
                    "H2_kl_adakv_a25_minus_shared_padded_matched": 0.42,
                    "H3_kl_pyramid_shared_minus_shared_502": -0.18,
                },
            },
        )
        self.assertTrue(u_cp["binary_ci_gates"]["consensus_pyramid_conservation_pass"])
        self.assertIn("#23 OMRI-CONSENSUS-PYRAMID-PHYSMEM", render_html_atlas(u_cp))
        u_cp_deg = json.loads(json.dumps(u_cp))
        u_cp_deg["unified_physical_passport"]["consensus_pyramid_H1_cons05_vs_adakv_dKL"] = 0.65
        df_cp = compare_unified_omri_reports(u_cp, u_cp_deg)
        self.assertIn("CONSENSUS_PYRAMID_EVICTION_DRIFT", {f["code"] for f in df_cp["structured_findings"]})
        ci_cp = evaluate_omri_ci_policy_gate(u_cp_deg, policy={"max_consensus_vs_adakv_dkl_nats": 0.25})
        self.assertEqual(ci_cp["exit_code"], 2)
        v_info_26 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertGreaterEqual(len(v_info_26["instruments"]), 26)
        self.assertIn("consensus_pyramid_mri", v_info_26["instruments"])

    def test_33_v1_3_0_packed_ragged_pyrrev_and_disjoint_audit(self) -> None:
        import json
        import pathlib
        import tempfile
        import numpy as np
        import omri
        from omri import (
            EXPLORATORY_FLAG_LABEL,
            PACKED_RAGGED_BLOCK1_ARMS_11,
            PACKED_RAGGED_HOLM3_KEYS,
            ScanConfig,
            analyze_packed_ragged_pyrrev_holm3,
            audit_custom_packed_ragged_pyrrev_jsonl,
            audit_prompt_bank_disjointness,
            compare_unified_omri_reports,
            compute_pyramid_variant_keep_sets,
            compute_pyramid_variants_schedules,
            deduplicate_same_org_clusters,
            evaluate_omri_ci_policy_gate,
            render_html_atlas,
            run_packed_ragged_pyrrev_mri_suite,
            synthesize_unified_omri_report,
            upcast_report_to_v130,
        )
        from omri.mcp_server import handle_mcp_tool_call

        # 1. Version & ScanConfig public-dict path stripping
        self.assertEqual(omri.__version__, "1.3.8")
        self.assertEqual(omri.SCHEMA_VERSION, "1.3.8")
        self.assertEqual(len(PACKED_RAGGED_BLOCK1_ARMS_11), 11)
        self.assertEqual(EXPLORATORY_FLAG_LABEL, "EXPL-UNCORR-LT05")
        sc = ScanConfig(model_id="test/v130", run_packed_ragged_pyrrev_mri=True, packed_ragged_pyrrev_jsonl="/secret/dir/p24.jsonl")
        self.assertEqual(sc.to_public_dict()["packed_ragged_pyrrev_jsonl"], "p24.jsonl")

        # 2. Exact conservation across all L = 16..40 (even & odd) for all 4 PyramidKV variants
        for n_l in range(16, 41):
            scheds = compute_pyramid_variants_schedules(n_layers=n_l, k_mean=502, sink_keep=4, recent_keep=249)
            self.assertEqual(set(scheds.keys()), {
                "pyramid_kv_shared_502",
                "inv_pyramid_kv_shared_502",
                "pyramid_kv_shared_propR_502",
                "pyramid_kv_shared_fixA_502",
            })
            k_bot = scheds["pyramid_kv_shared_502"]["k_per_layer"]
            k_inv = scheds["inv_pyramid_kv_shared_502"]["k_per_layer"]
            self.assertEqual(k_inv, list(reversed(k_bot)))
            self.assertEqual(sum(k_bot), 502 * n_l)
            self.assertEqual(sum(k_inv), 502 * n_l)
            self.assertTrue(all(k_bot[i] + k_inv[i] == 1004 for i in range(n_l)))
            if n_l % 2 == 1:
                self.assertEqual(k_bot[n_l // 2], 502)
            pr_s = scheds["pyramid_kv_shared_propR_502"]
            self.assertGreaterEqual(pr_s["r_min"], 125)
            self.assertGreaterEqual(pr_s["a_min"], 124)
            fa_s = scheds["pyramid_kv_shared_fixA_502"]
            self.assertEqual(fa_s["a_min"], 124)
            self.assertEqual(fa_s["a_max"], 124)
            self.assertGreaterEqual(fa_s["r_min"], 125)

        # 3. Discretionary pool recomputed excluding actual R_l (propR at K=253, R=125, A=124)
        sc_arr = np.abs(np.random.default_rng(20270224).normal(size=(8, 1536))) + 1e-3
        ks_pr = compute_pyramid_variant_keep_sets(1536, sc_arr, k_layer=253, recent_keep=125, sink_keep=4, arm_name="propR")
        self.assertEqual(len(ks_pr["keep_indices_2d"][0]), 253)
        self.assertEqual(ks_pr["recent_keep"], 125)
        self.assertTrue(all(p in ks_pr["keep_indices_2d"][0] for p in range(1536 - 125, 1536)))

        # 4. Prompt-bank SHA-256 disjointness audit
        new_bank = [{"prompt_text": "alpha beta", "cell_id": "EN__Lat1"}, {"prompt_text": "gamma delta", "cell_id": "RU__Cyr1"}]
        hist_clean = {"p23": [{"prompt_text": "old one", "cell_id": "EN__Lat1"}]}
        hist_hit = {"p22": [{"prompt_text": "alpha beta", "cell_id": "EN__Lat1"}]}
        self.assertTrue(audit_prompt_bank_disjointness(new_bank, hist_clean)["zero_collisions_verified"])
        self.assertFalse(audit_prompt_bank_disjointness(new_bank, hist_hit)["zero_collisions_verified"])

        # 5. Same-org dedup + Holm(3) power gate (G_min = 14) + order invariance
        rows_15 = [
            {
                "family_id": f"fam_{i:02d}",
                "est_fp16_gib": float(i + 1),
                PACKED_RAGGED_HOLM3_KEYS[0]: -0.4 if i % 2 == 0 else 0.1,
                PACKED_RAGGED_HOLM3_KEYS[1]: 1.2 + 0.05 * i,
                PACKED_RAGGED_HOLM3_KEYS[2]: -0.9 - 0.03 * i,
            }
            for i in range(15)
        ]
        h15 = analyze_packed_ragged_pyrrev_holm3(rows_15)
        h15_rev = analyze_packed_ragged_pyrrev_holm3(list(reversed(rows_15)))
        self.assertEqual(h15["oracle_arms_in_holm3"], 0)
        self.assertEqual(h15["confirmatory_tier"], "CONFIRMATORY_GE14")
        for hk in PACKED_RAGGED_HOLM3_KEYS:
            self.assertAlmostEqual(h15["hypotheses"][hk]["p_holm3"], h15_rev["hypotheses"][hk]["p_holm3"], places=12)
        self.assertTrue(h15["hypotheses"][PACKED_RAGGED_HOLM3_KEYS[1]]["reject_holm3"])
        self.assertTrue(h15["hypotheses"][PACKED_RAGGED_HOLM3_KEYS[2]]["reject_holm3"])
        self.assertEqual(analyze_packed_ragged_pyrrev_holm3(rows_15[:13])["confirmatory_tier"], "DOWNGRADED_DESCRIPTIVE_LT14_LINEAGES")
        self.assertEqual(
            analyze_packed_ragged_pyrrev_holm3(rows_15, is_exploratory_stratum=True)["hypotheses"][PACKED_RAGGED_HOLM3_KEYS[1]]["exploratory_flag"],
            "EXPL-UNCORR-LT05",
        )
        ded = deduplicate_same_org_clusters(
            [{"family_id": "olmo1_7b", "est_fp16_gib": 12.83}, {"family_id": "amd_olmo_1b", "est_fp16_gib": 2.19}, {"family_id": "kanana15_2b", "est_fp16_gib": 3.89}],
            org_clusters={"AI2-OLMo": ("olmo1_7b", "amd_olmo_1b")},
        )
        self.assertEqual([d["family_id"] for d in ded], ["amd_olmo_1b", "kanana15_2b"])

        # 6. Offline JSONL validator
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "pr.jsonl"
            jp.write_text(json.dumps({"live_kv_payload_bytes": 1004, "expected_live_kv_payload_bytes": 1004, "k_mean": 502, "pyramid_k_per_layer": [751, 253]}) + "\n", encoding="utf-8")
            self.assertTrue(audit_custom_packed_ragged_pyrrev_jsonl(jp)["passed"])
            jp.write_text(json.dumps({"live_kv_payload_bytes": 999, "expected_live_kv_payload_bytes": 1004, "k_mean": 502, "pyramid_k_per_layer": [751, 253]}) + "\n", encoding="utf-8")
            self.assertFalse(audit_custom_packed_ragged_pyrrev_jsonl(jp)["passed"])

        # 7. CPU zero-KV guard + tiny GQA/MQA PackedRaggedKVCache NaN-poison roundtrip
        if _HAS_TORCH:
            from omri.instruments.packed_ragged_pyrrev_mri import verify_packed_ragged_triton_vs_eager

            class _MambaCfg:
                model_type = "mamba2"
                num_hidden_layers = 4
                num_attention_heads = 0
                num_key_value_heads = 0
                hidden_size = 64

            class _Mamba0KV:
                config = _MambaCfg()

            self.assertEqual(run_packed_ragged_pyrrev_mri_suite(_Mamba0KV(), None)["model_kind"], "zero_kv_control")
            rt_cpu = verify_packed_ragged_triton_vs_eager(
                lengths=(19, 37, 25, 41), head_dim=32, h_q=8, h_kv=4, slack_per_head=16,
                device="cpu", dtype_name="float32", check_triton=False, max_abs_tol=1e-5, max_kl_tol=1e-6,
            )
            self.assertTrue(rt_cpu["verified"])
            self.assertTrue(rt_cpu["nan_poison_zero_leak"])

        # 8. Fuse gate (26th gate), Atlas #24, Diff v2, CI policy gate, upcast v130 & MCP 27 instruments
        layer_p = {"model_id": "synth/v130", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_pr = synthesize_unified_omri_report(
            layer_p,
            packed_ragged_pyrrev_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "packed_ragged_pyrrev_contrasts": {
                    "H1_kl_consensus05_minus_adakv_a25": -0.20,
                    "H2_kl_inv_pyramid_minus_pyramid_502": 0.45,
                    "H3_kl_pyramid_propR_minus_pyramid_502": -0.60,
                },
            },
        )
        self.assertTrue(u_pr["binary_ci_gates"]["packed_ragged_pyrrev_conservation_pass"])
        self.assertIn("#24 OMRI-PACKED-RAGGED-PYRREV-POWER", render_html_atlas(u_pr))
        self.assertEqual(upcast_report_to_v130({"schema_version": "1.2.9", "model_id": "x"})["schema_version"], "1.3.8")
        u_pr_deg = json.loads(json.dumps(u_pr))
        u_pr_deg["unified_physical_passport"]["packed_ragged_H2_inv_vs_pyramid_dKL"] = 1.25
        df_pr = compare_unified_omri_reports(u_pr, u_pr_deg)
        self.assertIn("PACKED_RAGGED_PYRREV_DRIFT", {f["code"] for f in df_pr["structured_findings"]})
        ci_pr = evaluate_omri_ci_policy_gate(u_pr_deg, policy={"max_inv_pyramid_vs_pyramid_dkl_nats": 0.50})
        self.assertEqual(ci_pr["exit_code"], 2)
        v_info_27 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertGreaterEqual(len(v_info_27["instruments"]), 27)
        self.assertIn("packed_ragged_pyrrev_mri", v_info_27["instruments"])

    def test_34_v1_3_1_splitk_rollout_2x2_pyramid_and_shingle_audit(self) -> None:
        import json
        import pathlib
        import tempfile
        import numpy as np
        import omri
        from omri import (
            SPLITK_ROLLOUT_ARMS_8,
            SPLITK_ROLLOUT_BLOCK1_ARMS_12,
            SPLITK_ROLLOUT_HOLM3_KEYS,
            SPLITK_TIMING_MODES_5,
            ScanConfig,
            analyze_splitk_rollout_holm3,
            audit_custom_splitk_rollout_ragged_jsonl,
            audit_prompt_bank_disjointness_and_shingles,
            compare_unified_omri_reports,
            compute_pyramid_2x2_did_decomposition,
            compute_pyramid_2x2_schedules,
            evaluate_omri_ci_policy_gate,
            render_html_atlas,
            run_splitk_rollout_ragged_mri_suite,
            select_balanced_rollout_indices,
            summarize_teacher_forced_rollout_16,
            synthesize_unified_omri_report,
            upcast_report_to_v131,
            verify_holm3_contrast_matrix_rank,
        )
        from omri.mcp_server import handle_mcp_tool_call

        # 1. Version, arm counts, rank-3 contrast matrix & ScanConfig path sanitization
        self.assertEqual(omri.__version__, "1.3.8")
        self.assertEqual(omri.SCHEMA_VERSION, "1.3.8")
        self.assertEqual(len(SPLITK_ROLLOUT_BLOCK1_ARMS_12), 12)
        self.assertEqual(len(SPLITK_ROLLOUT_ARMS_8), 8)
        self.assertEqual(len(SPLITK_TIMING_MODES_5), 5)
        rk = verify_holm3_contrast_matrix_rank()
        self.assertEqual(rk["row_rank"], 3)
        self.assertTrue(rk["full_rank_verified"])
        sc = ScanConfig(
            model_id="test/v131",
            run_splitk_rollout_ragged_mri=True,
            splitk_rollout_ragged_jsonl="/private/host/p25_rollout.jsonl",
        )
        self.assertEqual(sc.to_public_dict()["splitk_rollout_ragged_jsonl"], "p25_rollout.jsonl")

        # 2. Exhaustive 2x2 PyramidKV conservation laws across all L = 16..40 (even & odd)
        for n_l in range(16, 41):
            scheds = compute_pyramid_2x2_schedules(n_layers=n_l, k_mean=502, sink_keep=4, recent_keep=249)
            self.assertEqual(
                set(scheds.keys()),
                {
                    "pyramid_kv_shared_502",
                    "inv_pyramid_kv_shared_502",
                    "pyramid_kv_shared_propR_502",
                    "inv_pyramid_kv_shared_propR_502",
                    "pyramid_kv_shared_fixA_502",
                },
            )
            p_bot = scheds["pyramid_kv_shared_propR_502"]
            p_inv = scheds["inv_pyramid_kv_shared_propR_502"]
            self.assertEqual(p_inv["k_per_layer"], list(reversed(p_bot["k_per_layer"])))
            self.assertEqual(p_inv["r_per_layer"], list(reversed(p_bot["r_per_layer"])))
            self.assertEqual(p_inv["a_per_layer"], list(reversed(p_bot["a_per_layer"])))
            self.assertEqual(sum(p_inv["k_per_layer"]), 502 * n_l)
            self.assertTrue(all(p_bot["k_per_layer"][i] + p_inv["k_per_layer"][i] == 1004 for i in range(n_l)))
            self.assertGreaterEqual(p_inv["r_min"], 125)
            self.assertGreaterEqual(p_inv["a_min"], 124)
            self.assertEqual(p_inv["n_zero_discretionary_layers"], 0)
            self.assertEqual(p_bot["n_zero_discretionary_layers"], 0)

        did = compute_pyramid_2x2_did_decomposition(
            kl_pyr_fixed=2.20, kl_inv_fixed=3.10, kl_pyr_propr=1.35, kl_inv_propr=1.45
        )
        self.assertLessEqual(did["did_symmetry_abs_err"], 1e-12)
        self.assertAlmostEqual(did["dir_effect_under_propR_H2"], 0.10, places=9)
        self.assertAlmostEqual(did["did_dir_x_split_H1"], 0.10 - 0.90, places=9)

        # 3. SHA-256 + 13-token shingle disjointness & within-bank duplicate detection
        p_new = [
            {"prompt_text": " ".join(f"w{i}" for i in range(20)), "cell_id": "EN__Lat1"},
            {"prompt_text": " ".join(f"u{i}" for i in range(20)), "cell_id": "RU__Cyr1"},
        ]
        p_hist_ok = {"p24": [{"prompt_text": " ".join(f"z{i}" for i in range(20)), "cell_id": "EN__Lat1"}]}
        aud_ok = audit_prompt_bank_disjointness_and_shingles(p_new, p_hist_ok, shingle_k=13)
        self.assertTrue(aud_ok["zero_collisions_verified"])
        self.assertTrue(aud_ok["within_bank_all_unique"])
        self.assertEqual(aud_ok["global_max_13gram_jaccard"], 0.0)
        aud_dup = audit_prompt_bank_disjointness_and_shingles([p_new[0], p_new[0]], p_hist_ok, shingle_k=13)
        self.assertFalse(aud_dup["zero_collisions_verified"])
        self.assertEqual(aud_dup["within_bank_duplicates"], 1)

        # 4. Balanced rollout selector & support-aligned 16-step teacher-forced trajectory math
        self.assertEqual(select_balanced_rollout_indices(24, 6), (0, 4, 8, 12, 16, 20))
        rng = np.random.default_rng(20270325)
        z_ref16 = rng.normal(size=(16, 64))
        for s in range(16):
            z_ref16[s, s % 10] += 8.0
        z_arm16 = z_ref16.copy()
        for s in range(5, 16):
            z_arm16[s, (s + 1) % 10] += 12.0
        r_sum = summarize_teacher_forced_rollout_16(z_ref16, z_arm16)
        self.assertEqual(r_sum["n_steps"], 16)
        self.assertEqual(r_sum["free_run_exact_prefix_match_len"], 5)
        self.assertAlmostEqual(r_sum["kl_step0"], 0.0, places=12)
        self.assertGreater(r_sum["kl_drift_late_minus_early"], 0.5)
        r_exact = summarize_teacher_forced_rollout_16(z_ref16, z_ref16)
        self.assertEqual(r_exact["free_run_exact_prefix_match_len"], 16)
        self.assertAlmostEqual(r_exact["kl_roll16_mean"], 0.0, places=12)

        # 5. Rank-3 Holm(3) confirmatory power gate (G_min = 14) + order invariance
        rows_15 = [
            {
                "family_id": f"fam_{i:02d}",
                SPLITK_ROLLOUT_HOLM3_KEYS[0]: -0.75 - 0.03 * i,
                SPLITK_ROLLOUT_HOLM3_KEYS[1]: 0.05 if i % 2 == 0 else -0.04,
                SPLITK_ROLLOUT_HOLM3_KEYS[2]: -0.50 - 0.02 * i,
            }
            for i in range(15)
        ]
        h15 = analyze_splitk_rollout_holm3(rows_15)
        h15_rev = analyze_splitk_rollout_holm3(list(reversed(rows_15)))
        self.assertEqual(h15["oracle_arms_in_holm3"], 0)
        self.assertEqual(h15["contrast_matrix_row_rank"], 3)
        self.assertEqual(h15["confirmatory_tier"], "CONFIRMATORY_GE14")
        for hk in SPLITK_ROLLOUT_HOLM3_KEYS:
            self.assertAlmostEqual(h15["hypotheses"][hk]["p_holm3"], h15_rev["hypotheses"][hk]["p_holm3"], places=12)
        self.assertTrue(h15["hypotheses"][SPLITK_ROLLOUT_HOLM3_KEYS[0]]["reject_holm3"])
        self.assertTrue(h15["hypotheses"][SPLITK_ROLLOUT_HOLM3_KEYS[2]]["reject_holm3"])
        self.assertEqual(
            analyze_splitk_rollout_holm3(rows_15[:13])["confirmatory_tier"],
            "DOWNGRADED_DESCRIPTIVE_LT14_LINEAGES",
        )
        self.assertEqual(
            analyze_splitk_rollout_holm3(rows_15, is_exploratory_stratum=True)["hypotheses"][SPLITK_ROLLOUT_HOLM3_KEYS[0]]["exploratory_flag"],
            "EXPL-UNCORR-LT05",
        )

        # 6. Offline JSONL validator (5-way storage + pyramid + rollout mean conservation)
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "sr.jsonl"
            jp.write_text(
                json.dumps({
                    "live_kv_payload_bytes": 1004,
                    "expected_live_kv_payload_bytes": 1004,
                    "kv_backing_storage_bytes": 1100,
                    "metadata_bytes": 64,
                    "splitk_workspace_bytes": 256,
                    "total_backing_storage_bytes": 1420,
                    "k_mean": 502,
                    "pyramid_k_per_layer": [253, 751],
                    "kl_per_step": [0.1, 0.3],
                    "kl_roll16_mean": 0.2,
                }) + "\n",
                encoding="utf-8",
            )
            self.assertTrue(audit_custom_splitk_rollout_ragged_jsonl(jp)["passed"])
            jp.write_text(
                json.dumps({
                    "kv_backing_storage_bytes": 1100,
                    "metadata_bytes": 64,
                    "splitk_workspace_bytes": 256,
                    "total_backing_storage_bytes": 9999,
                }) + "\n",
                encoding="utf-8",
            )
            self.assertFalse(audit_custom_splitk_rollout_ragged_jsonl(jp)["passed"])

        # 7. Guarded PyTorch/CPU zero-KV & SplitKRaggedKVCache NaN-slack + NaN-workspace + k_len=0 checks
        if _HAS_TORCH:
            from omri.instruments.splitk_rollout_ragged_mri import verify_splitk_ragged_triton_vs_eager

            class _MambaCfg25:
                model_type = "mamba2"
                num_hidden_layers = 4
                num_attention_heads = 0
                num_key_value_heads = 0
                hidden_size = 64

            class _Mamba0KV25:
                config = _MambaCfg25()

            self.assertEqual(run_splitk_rollout_ragged_mri_suite(_Mamba0KV25(), None)["model_kind"], "zero_kv_control")
            rt_cpu = verify_splitk_ragged_triton_vs_eager(
                lengths=(19, 3, 37, 25),
                head_dim=32,
                h_q=8,
                h_kv=4,
                slack_per_head=16,
                num_splits_list=(1, 2, 4, 8),
                device="cpu",
                dtype_name="float32",
                check_triton=False,
                max_abs_tol=1e-5,
                max_kl_tol=1e-6,
            )
            self.assertTrue(rt_cpu["verified"])
            self.assertTrue(rt_cpu["nan_poison_zero_leak"])
            self.assertTrue(rt_cpu["fused_append_bit_exact_vs_pyloop"])
            self.assertTrue(rt_cpu["empty_row_klen0_zero_safe"])
            self.assertEqual(rt_cpu["storage_audit_init"]["exact_total_backing_decomposition"], 1)

        # 8. Fuse gate (27th gate), Atlas #25, Diff v2, CI policy gate, upcast v131 & MCP 28 instruments
        layer_p = {"model_id": "synth/v131", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_sr = synthesize_unified_omri_report(
            layer_p,
            splitk_rollout_ragged_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "splitk_rollout_ragged_contrasts": {
                    "H1_kl_pyr_2x2_dir_x_split_did": -0.62,
                    "H2_kl_inv_propR_minus_pyr_propR": 0.08,
                    "H3_roll16_kl_consensus05_minus_adakv_a25": -0.28,
                },
            },
        )
        self.assertTrue(u_sr["binary_ci_gates"]["splitk_rollout_ragged_conservation_pass"])
        atlas_s = render_html_atlas(u_sr)
        self.assertIn("#9–#26", atlas_s)
        self.assertIn("#25 OMRI-SPLITK-2X2PYR-ROLLOUT", atlas_s)
        self.assertEqual(upcast_report_to_v131({"schema_version": "1.3.0", "model_id": "x"})["schema_version"], "1.3.8")
        u_sr_deg = json.loads(json.dumps(u_sr))
        u_sr_deg["unified_physical_passport"]["splitk_rollout_H3_roll16_cons05_vs_adakv_dKL"] = 0.75
        df_sr = compare_unified_omri_reports(u_sr, u_sr_deg)
        self.assertIn("SPLITK_ROLLOUT_RAGGED_DRIFT", {f["code"] for f in df_sr["structured_findings"]})
        ci_sr = evaluate_omri_ci_policy_gate(u_sr_deg, policy={"max_splitk_roll16_cons05_vs_adakv_dkl_nats": 0.30})
        self.assertEqual(ci_sr["exit_code"], 2)
        v_info_28 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(v_info_28["instruments"]), 34)
        self.assertIn("splitk_rollout_ragged_mri", v_info_28["instruments"])

    def test_35_v1_3_2_longctx_splitk_crossover_roll32_and_km(self) -> None:
        import json
        import omri
        from omri import (
            LONGCTX_BASE_SEED,
            LONGCTX_BLOCK1_ARMS_12,
            LONGCTX_CROSSOVER_K_VALUES,
            LONGCTX_CROSSOVER_S_VALUES,
            LONGCTX_HOLM3_KEYS,
            LONGCTX_ROLLOUT_ARMS_6,
            analyze_longctx_splitk_holm3,
            audit_custom_longctx_splitk_jsonl,
            audit_prompt_bank_dual_shingles,
            collapse_tokenizer_bank_strata,
            compute_kaplan_meier_survival_curve,
            derive_per_model_perm_seed,
            get_exact_reconstruction_equations_dict,
            paired_block_bootstrap_ratio_ci95,
            run_longctx_splitk_mri_suite,
            summarize_teacher_forced_rollout_32,
            upcast_report_to_v131,
            upcast_report_to_v132,
            verify_longctx_holm3_contrast_matrix_rank,
        )
        from omri.cli import run_unified_omri_scan  # noqa: F401
        from omri.mcp_server import handle_mcp_tool_call
        from omri.report.atlas import render_html_atlas
        from omri.report.diff import compare_unified_omri_reports
        from omri.report.fuse import synthesize_unified_omri_report
        from omri.instruments.quant_mri import evaluate_omri_ci_policy_gate

        self.assertEqual(omri.__version__, "1.3.8")
        self.assertEqual(omri.SCHEMA_VERSION, "1.3.8")
        self.assertEqual(LONGCTX_BASE_SEED, 20270426)
        self.assertEqual(LONGCTX_CROSSOVER_K_VALUES, (512, 1024, 2048, 4096))
        self.assertEqual(LONGCTX_CROSSOVER_S_VALUES, (1, 2, 4, 8, 16))
        self.assertEqual(len(LONGCTX_BLOCK1_ARMS_12), 12)
        self.assertEqual(len(LONGCTX_ROLLOUT_ARMS_6), 6)

        # 1. Exact reconstruction equations & rank-3 disjoint-support Holm(3) contrast matrix
        eqs = get_exact_reconstruction_equations_dict()
        for req_k in (
            "pyramid_kv_schedule",
            "consensus_lam075_w32_avg5_502",
            "adakv_w32_avg5_a25_502",
            "stage2_den_safe_fix",
            "rollout_32step_estimands",
            "splitk_crossover_H3",
        ):
            self.assertIn(req_k, eqs)
        rk = verify_longctx_holm3_contrast_matrix_rank()
        self.assertEqual(rk["row_rank"], 3)
        self.assertTrue(rk["disjoint_column_support_verified"])

        # 2. Independent per-model permutation seeds & paired block bootstrap 95% CIs
        s_a = derive_per_model_perm_seed("llama2_7b", "NousResearch/Llama-2-7b-chat-hf")
        s_b = derive_per_model_perm_seed("olmo1_7b", "allenai/OLMo-7B-0724-Instruct-hf")
        self.assertNotEqual(s_a, s_b)
        self.assertEqual(s_a, derive_per_model_perm_seed("llama2_7b", "NousResearch/Llama-2-7b-chat-hf"))
        rng = np.random.default_rng(20270426)
        den = 1.0 + 0.05 * rng.normal(size=30)
        num = 0.80 * den
        boot = paired_block_bootstrap_ratio_ci95(num, den, n_boot=500, seed=s_a)
        self.assertAlmostEqual(boot["median_ratio"], 0.80, places=6)
        self.assertAlmostEqual(boot["geomean_ratio"], 0.80, places=6)
        self.assertLess(boot["geomean_ratio_ci95"][1], 0.85)

        # 3. 32-step rollout summary + right-censored Kaplan-Meier survival
        z_ref32 = rng.normal(size=(32, 64))
        for st in range(32):
            z_ref32[st, st % 10] += 8.0
        z_arm32 = z_ref32.copy()
        for st in range(9, 32):
            z_arm32[st, (st + 1) % 10] += 12.0
        r32 = summarize_teacher_forced_rollout_32(z_ref32, z_arm32)
        self.assertEqual(r32["n_steps"], 32)
        self.assertEqual(r32["first_divergence_tau"], 9)
        self.assertFalse(r32["right_censored_at_horizon"])
        self.assertGreater(r32["kl_drift_late_minus_early"], 0.5)
        r32_id = summarize_teacher_forced_rollout_32(z_ref32, z_ref32)
        self.assertTrue(r32_id["right_censored_at_horizon"])
        self.assertEqual(r32_id["first_divergence_tau"], 32)
        km = compute_kaplan_meier_survival_curve([2, 5, 32, 32], max_horizon=32)
        self.assertEqual(km["n_right_censored"], 2)
        self.assertAlmostEqual(km["survival_at_horizon"], 0.5, places=6)
        self.assertEqual(km["median_survival_tau"], 5)

        # 4. Dual word + token-ID 13-gram shingle disjointness audit & tokenizer-bank collapse
        p_new = [
            {"prompt_text": " ".join(f"fresh{i}" for i in range(20)), "input_ids": list(range(100, 120))},
            {"prompt_text": " ".join(f"other{i}" for i in range(20)), "input_ids": list(range(200, 220))},
        ]
        p_hist = {"p25": [{"prompt_text": " ".join(f"old{i}" for i in range(20)), "input_ids": list(range(500, 520))}]}
        aud_dual = audit_prompt_bank_dual_shingles(p_new, p_hist, shingle_k=13)
        self.assertTrue(aud_dual["zero_collisions_verified"])
        self.assertEqual(aud_dual["global_max_13gram_jaccard"], 0.0)
        self.assertEqual(aud_dual["global_max_token_13gram_jaccard"], 0.0)
        coll = collapse_tokenizer_bank_strata([
            {"family_id": "m_big", "prompt_bank_sha256": "aaa", "est_fp16_gib": 12.0},
            {"family_id": "m_small", "prompt_bank_sha256": "aaa", "est_fp16_gib": 4.0},
            {"family_id": "m_uni", "prompt_bank_sha256": "bbb", "est_fp16_gib": 5.0},
        ])
        self.assertEqual(coll["n_unique_banks"], 2)
        self.assertEqual(coll["retained_family_ids"], ["m_small", "m_uni"])
        self.assertEqual(coll["dropped_family_ids"], ["m_big"])

        # 5. Rank-3 heterogeneous-unit Holm(3) (G_min=14)
        rows_15 = [
            {
                "family_id": f"fam_{i:02d}",
                LONGCTX_HOLM3_KEYS[0]: -0.35 - 0.02 * i,
                LONGCTX_HOLM3_KEYS[1]: 0.55 + 0.03 * i,
                LONGCTX_HOLM3_KEYS[2]: -0.18 - 0.01 * i,
            }
            for i in range(15)
        ]
        h15 = analyze_longctx_splitk_holm3(rows_15)
        self.assertEqual(h15["contrast_matrix_row_rank"], 3)
        self.assertEqual(h15["n_rejected_holm3"], 3)
        self.assertEqual(h15["hypotheses"][LONGCTX_HOLM3_KEYS[2]]["unit"], "log_latency_ratio")
        self.assertLess(h15["hypotheses"][LONGCTX_HOLM3_KEYS[2]]["geometric_mean_ratio"], 1.0)

        # 6. Offline JSONL validator
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "lc.jsonl"
            jp.write_text(
                json.dumps({
                    "kl_per_step": [0.2, 0.4],
                    "kl_roll32_mean": 0.3,
                    "first_divergence_tau": 2,
                    "n_steps": 32,
                    "splitk_medians_by_S": {"1": 1.2, "4": 0.9, "8": 0.8},
                    "S_star_descriptive": 8,
                }) + "\n",
                encoding="utf-8",
            )
            self.assertTrue(audit_custom_longctx_splitk_jsonl(jp)["passed"])
            jp.write_text(json.dumps({"first_divergence_tau": 33, "n_steps": 32}) + "\n", encoding="utf-8")
            self.assertFalse(audit_custom_longctx_splitk_jsonl(jp)["passed"])

        # 7. Guarded PyTorch/CPU zero-KV + K=500 S=16 den_safe empty-split check + crossover smoke
        if _HAS_TORCH:
            from omri.instruments.longctx_splitk_mri import (
                benchmark_isolated_splitk_crossover_2d,
                verify_den_safe_empty_split_k500_s16,
            )

            class _MambaCfg26:
                model_type = "mamba2"
                num_hidden_layers = 4
                num_attention_heads = 0
                num_key_value_heads = 0
                hidden_size = 64

            class _Mamba0KV26:
                config = _MambaCfg26()

            self.assertEqual(run_longctx_splitk_mri_suite(_Mamba0KV26(), None)["model_kind"], "zero_kv_control")
            k500 = verify_den_safe_empty_split_k500_s16(
                head_dim=32, h_q=8, h_kv=4, device="cpu", dtype_name="float32", check_triton=False
            )
            self.assertTrue(k500["verified"])
            self.assertTrue(k500["empty_row_zero_ok"])
            xo_cpu = benchmark_isolated_splitk_crossover_2d(
                h_q=8, h_kv=4, head_dim=32, family_id="cpu_sm", model_id="cpu/sm",
                k_values=(64, 128), s_values=(1, 4, 8), n_warmup=1, n_reps=3, n_boot=100,
                dtype_name="float32", device="cpu", run_profiler=False,
            )
            self.assertIn("64", xo_cpu["S_star_descriptive_by_K"])
            self.assertIn("128", xo_cpu["S_star_descriptive_by_K"])

        # 8. Fuse gate (28th gate), Atlas #26, Diff v2, CI policy gate, upcast v132 & MCP 29 instruments
        layer_p = {"model_id": "synth/v132", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_lc = synthesize_unified_omri_report(
            layer_p,
            longctx_splitk_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "longctx_splitk_contrasts": {
                    "H1_roll32_kl_consensus075_minus_adakv_a25": -0.22,
                    "H2_static_kl_pyr_2x2_dir_x_split_did": 0.68,
                    "H3_k4096_log_splitk_s8_over_1cta_fused": -0.15,
                },
            },
        )
        self.assertTrue(u_lc["binary_ci_gates"]["longctx_splitk_conservation_pass"])
        atlas_s = render_html_atlas(u_lc)
        self.assertIn("#9–#26", atlas_s)
        self.assertIn("#26 OMRI-LONGCTX-SPLITK-LAM75-CROSSOVER", atlas_s)
        self.assertEqual(upcast_report_to_v131({"schema_version": "1.3.1", "model_id": "x"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v132({"schema_version": "1.3.1", "model_id": "x"})["schema_version"], "1.3.8")
        u_lc_deg = json.loads(json.dumps(u_lc))
        u_lc_deg["unified_physical_passport"]["longctx_H1_roll32_cons075_vs_adakv_dKL"] = 0.85
        df_lc = compare_unified_omri_reports(u_lc, u_lc_deg)
        self.assertIn("LONGCTX_SPLITK_DRIFT", {f["code"] for f in df_lc["structured_findings"]})
        ci_lc = evaluate_omri_ci_policy_gate(u_lc_deg, policy={"max_longctx_roll32_cons075_vs_adakv_dkl_nats": 0.30})
        self.assertEqual(ci_lc["exit_code"], 2)
        v_info_29 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(v_info_29["instruments"]), 34)
        self.assertIn("longctx_splitk_mri", v_info_29["instruments"])


    def test_36_v1_3_3_ragged_int4_splitk_and_suite(self) -> None:
        import hashlib
        import json
        import omri
        from omri import (
            PackedRaggedInt4KVCache,
            audit_custom_ragged_int4_splitk_jsonl,
            build_fast_ragged_int4_cache,
            compute_ragged_int4_layer_bytes,
            kivi_quantized_prefix_len,
            ragged_int4_splitk_eager_ref,
            run_ragged_int4_splitk_mri_suite,
            upcast_report_to_v132,
            upcast_report_to_v133,
        )
        from omri.instruments.quant_mri import evaluate_omri_ci_policy_gate
        from omri.mcp_server import handle_mcp_tool_call
        from omri.report.atlas import render_html_atlas
        from omri.report.diff import compare_unified_omri_reports
        from omri.report.fuse import synthesize_unified_omri_report

        self.assertEqual(omri.__version__, "1.3.8")
        self.assertEqual(omri.SCHEMA_VERSION, "1.3.8")

        # 1. Frozen pre-registered module SHA-256 unchanged (10.5281/zenodo.25809392)
        mod_p = REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
        self.assertEqual(
            hashlib.sha256(mod_p.read_bytes()).hexdigest(),
            "d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c",
        )

        # 2. Boundary prefix + byte accounting check
        self.assertEqual(kivi_quantized_prefix_len(63), (0, 63))
        self.assertEqual(kivi_quantized_prefix_len(64), (32, 32))
        ba = compute_ragged_int4_layer_bytes([4096, 4096, 4096, 4096], head_dim=128, axis_k="per_channel", slack_per_head=32, h_q=16)
        self.assertEqual(ba["exact_slack_identity"], 1)
        self.assertGreater(ba["compression_vs_fp16_ragged_live"], 3.0)

        # 3. Offline JSONL validator (tol=0 byte parity + conservative equal-byte pairing)
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "ri.jsonl"
            jp.write_text(
                json.dumps({
                    "live_lens": [4096, 4096, 4096, 4096],
                    "head_dim": 128,
                    "axis_k": "per_channel",
                    "slack_per_head": 32,
                    "h_q": 16,
                    "measured_kivi_kv_bytes": ba["int4_backing_kv_bytes"],
                    "fp16_bm_bytes": ba["int4_backing_kv_bytes"] + 4096,
                    "kivi_bytes": ba["int4_backing_kv_bytes"],
                }) + "\n",
                encoding="utf-8",
            )
            self.assertTrue(audit_custom_ragged_int4_splitk_jsonl(jp)["passed"])
            jp.write_text(
                json.dumps({"fp16_bm_bytes": 1000, "kivi_bytes": 2000}) + "\n",
                encoding="utf-8",
            )
            self.assertFalse(audit_custom_ragged_int4_splitk_jsonl(jp)["passed"])

        # 4. Guarded PyTorch/CPU zero-KV + vectorized bulk packer bit-exact parity vs __init__
        if _HAS_TORCH:
            import torch

            class _MambaCfg33:
                model_type = "mamba2"
                num_hidden_layers = 4
                num_attention_heads = 0
                num_key_value_heads = 0
                hidden_size = 64

            class _Mamba0KV33:
                config = _MambaCfg33()

            self.assertEqual(run_ragged_int4_splitk_mri_suite(_Mamba0KV33(), None)["model_kind"], "zero_kv_control")

            torch.manual_seed(133)
            for hd in (64, 80, 96, 120, 128, 160, 256):
                ks = [torch.randn((ln, hd), dtype=torch.float32) for ln in (0, 31, 64, 97)]
                vs = [torch.randn((ln, hd), dtype=torch.float32) for ln in (0, 31, 64, 97)]
                for ak in ("per_channel", "per_token"):
                    c_ref = PackedRaggedInt4KVCache([(ks, vs)], axis_k=ak, slack_per_head=32, num_splits=4, max_h_q=8)
                    c_fast = build_fast_ragged_int4_cache([(ks, vs)], axis_k=ak, slack_per_head=32, num_splits=4, max_h_q=8)
                    for tk in ("k_q_pk", "k_q_sc", "k_q_mn", "v_q_pk", "v_q_sc", "v_q_mn", "res_pos"):
                        self.assertTrue(torch.equal(c_ref.layers[0][tk], c_fast.layers[0][tk]), f"mismatch {hd} {ak} {tk}")
            q_sm = torch.randn((8, 80), dtype=torch.float32)
            ks_sm = [torch.randn((ln, 80), dtype=torch.float32) for ln in (0, 31, 64, 97)]
            vs_sm = [torch.randn((ln, 80), dtype=torch.float32) for ln in (0, 31, 64, 97)]
            c_sm = build_fast_ragged_int4_cache([(ks_sm, vs_sm)], axis_k="per_channel", slack_per_head=32, num_splits=4, max_h_q=8)
            out_sm = ragged_int4_splitk_eager_ref(q_sm, c_sm, 0)
            self.assertEqual(tuple(out_sm.shape), (8, 80))
            self.assertTrue(bool(torch.isfinite(out_sm).all().item()))

        # 5. Fuse gate (29th gate), Atlas #33, Diff v2, CI policy gate, upcast v133 & MCP 30 instruments
        layer_p = {"model_id": "synth/v133", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_ri = synthesize_unified_omri_report(
            layer_p,
            ragged_int4_splitk_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "ragged_int4_contrasts": {
                    "H1_e2e16_k2048_log_lat_kivi_over_fp16_ragged_splitk": 0.071,
                    "H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS": 0.253,
                    "H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes": -0.324,
                },
            },
        )
        self.assertTrue(u_ri["binary_ci_gates"]["ragged_int4_splitk_conservation_pass"])
        atlas_s = render_html_atlas(u_ri)
        self.assertIn("Extended Mechanistic Tomography Instruments (#9–", atlas_s)
        self.assertIn("#33 OMRI-RAGGED-INT4-SPLITK-8K", atlas_s)
        self.assertEqual(upcast_report_to_v132({"schema_version": "1.3.2", "model_id": "x"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v133({"schema_version": "1.3.2", "model_id": "x"})["schema_version"], "1.3.8")
        u_ri_deg = json.loads(json.dumps(u_ri))
        u_ri_deg["unified_physical_passport"]["ragged_int4_H3_eqbyte_dKL"] = 0.50
        df_ri = compare_unified_omri_reports(u_ri, u_ri_deg)
        self.assertIn("RAGGED_INT4_SPLITK_DRIFT", {f["code"] for f in df_ri["structured_findings"]})
        ci_ri = evaluate_omri_ci_policy_gate(u_ri_deg, policy={"max_ragged_int4_eqbyte_dkl_nats": 0.10})
        self.assertEqual(ci_ri["exit_code"], 2)
        v_info_30 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(v_info_30["instruments"]), 34)
        self.assertIn("ragged_int4_splitk_mri", v_info_30["instruments"])

    def test_37_v1_3_4_int4_gqa_fused_decode_and_suite(self) -> None:
        import hashlib
        import json
        import omri
        from omri import (
            CoalescedRaggedInt4KVCache,
            PackedRaggedInt4KVCache,
            audit_custom_int4_gqa_fused_decode_jsonl,
            run_int4_gqa_fused_decode_mri_suite,
            select_q_tile_config,
            upcast_report_to_v133,
            upcast_report_to_v134,
            verify_coalesced_layout_bit_exact_cpu,
        )
        from omri.instruments.quant_mri import evaluate_omri_ci_policy_gate
        from omri.mcp_server import handle_mcp_tool_call
        from omri.report.atlas import render_html_atlas
        from omri.report.diff import compare_unified_omri_reports
        from omri.report.fuse import synthesize_unified_omri_report

        self.assertEqual(omri.__version__, "1.3.8")
        self.assertEqual(omri.SCHEMA_VERSION, "1.3.8")

        # 1. Both frozen #33 and pre-registered #34 module SHAs untouched!
        p33 = REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
        p34 = REPO_ROOT / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"
        self.assertEqual(hashlib.sha256(p33.read_bytes()).hexdigest(), "d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c")
        self.assertEqual(hashlib.sha256(p34.read_bytes()).hexdigest(), "d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0")

        # 2. Q_TILE config check (CPU bit-exact layout check runs inside _HAS_TORCH below)
        self.assertEqual(select_q_tile_config(128, 4)["q_tile"], 2)
        self.assertEqual(select_q_tile_config(120, 4)["num_warps"], 8)

        # 3. Offline JSONL validator
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "gqa.jsonl"
            jp.write_text(json.dumps({"v11_bytes": 4096, "v00_bytes": 4096, "fp16_bm_bytes": 8192, "n_spills": 0, "k_transpose_bitexact": True}) + "\n", encoding="utf-8")
            self.assertTrue(audit_custom_int4_gqa_fused_decode_jsonl(jp)["passed"])
            jp.write_text(json.dumps({"v11_bytes": 4096, "v00_bytes": 4096, "n_spills": 4}) + "\n", encoding="utf-8")
            self.assertFalse(audit_custom_int4_gqa_fused_decode_jsonl(jp)["passed"])

        # 4. Bit-exact coalesced layout + zero-KV control + drop-orig storage audit
        if _HAS_TORCH:
            import torch

            self.assertTrue(verify_coalesced_layout_bit_exact_cpu()["all_passed"])

            class _MambaCfg34:
                model_type = "mamba2"
                num_hidden_layers = 4
                num_attention_heads = 0
                num_key_value_heads = 0
                hidden_size = 64

            class _Mamba0KV34:
                config = _MambaCfg34()

            self.assertEqual(run_int4_gqa_fused_decode_mri_suite(_Mamba0KV34(), None)["model_kind"], "zero_kv_control")
            torch.manual_seed(134)
            ks = [torch.randn((ln, 128), dtype=torch.float32) for ln in (0, 31, 64, 97)]
            vs = [torch.randn((ln, 128), dtype=torch.float32) for ln in (0, 31, 64, 97)]
            c0 = PackedRaggedInt4KVCache([(ks, vs)], axis_k="per_channel", slack_per_head=32, num_splits=4, max_h_q=16)
            b0 = c0.storage_audit()["kv_backing_storage_bytes"]
            w1 = CoalescedRaggedInt4KVCache(c0, coal_k=True, drop_orig_k=True)
            self.assertEqual(w1.storage_audit_exact()["kv_backing_storage_bytes"], b0)

        # 5. Fuse gate (30th gate), Atlas #34, Diff v2, CI policy gate, upcast v134 & MCP 31 instruments
        layer_p = {"model_id": "synth/v134", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_ig = synthesize_unified_omri_report(
            layer_p,
            int4_gqa_fused_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "int4_gqa_contrasts": {
                    "H1_iso_k8192_graph_log_lat_v11_over_fp16_splitk": -0.100,
                    "H2_e2e16_k2048_graph_log_lat_v11_over_fp16_splitk": -0.047,
                    "H3_iso_k8192_graph_log_lat_v11_over_v00": -0.491,
                },
            },
        )
        self.assertTrue(u_ig["binary_ci_gates"]["int4_gqa_fused_conservation_pass"])
        atlas_s = render_html_atlas(u_ig)
        self.assertIn("Extended Mechanistic Tomography Instruments (#9–", atlas_s)
        self.assertIn("#34 OMRI-INT4-GQA-FUSED-8K", atlas_s)
        self.assertEqual(upcast_report_to_v133({"schema_version": "1.3.3", "model_id": "x"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v134({"schema_version": "1.3.3", "model_id": "x"})["schema_version"], "1.3.8")
        u_ig_deg = json.loads(json.dumps(u_ig))
        u_ig_deg["unified_physical_passport"]["int4_gqa_H1_iso8k_log_ratio"] = 0.35
        df_ig = compare_unified_omri_reports(u_ig, u_ig_deg)
        self.assertIn("INT4_GQA_FUSED_DRIFT", {f["code"] for f in df_ig["structured_findings"]})
        ci_ig = evaluate_omri_ci_policy_gate(u_ig_deg, policy={"max_int4_gqa_v11_over_fp16_log_lat": 0.10})
        self.assertEqual(ci_ig["exit_code"], 2)
        v_info_31 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(v_info_31["instruments"]), 34)
        self.assertIn("int4_gqa_fused_decode_mri", v_info_31["instruments"])

    def test_38_v1_3_5_int4_gqa_warpsweep_orderctrl(self) -> None:
        import hashlib
        import json
        import omri
        from omri import (
            audit_custom_warpsweep_orderctrl_jsonl,
            compute_abba_pair_stats,
            historical_fp16_nw_p33,
            make_randomized_block_split,
            run_int4_gqa_warpsweep_orderctrl_mri_suite,
            select_best_nw_heldout,
            upcast_report_to_v134,
            upcast_report_to_v135,
            verify_warpsweep_holm3_contrast_matrix_rank,
        )
        from omri.instruments.quant_mri import evaluate_omri_ci_policy_gate
        from omri.mcp_server import handle_mcp_tool_call
        from omri.report.atlas import render_html_atlas
        from omri.report.diff import compare_unified_omri_reports
        from omri.report.fuse import synthesize_unified_omri_report

        self.assertEqual(omri.__version__, "1.3.8")
        self.assertEqual(omri.SCHEMA_VERSION, "1.3.8")

        # 1. All 3 module SHA-256 digests frozen & untouched!
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / "omri" / "instruments" / "ragged_int4_splitk_mri.py").read_bytes()).hexdigest(),
            "d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c",
        )
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py").read_bytes()).hexdigest(),
            "d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0",
        )
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / "omri" / "instruments" / "int4_gqa_warpsweep_orderctrl_mri.py").read_bytes()).hexdigest(),
            "ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7",
        )

        # 2. Pure-NumPy randomized-block held-out selector, AB/BA TOST, #33 nw rule & I_3 rank
        self.assertEqual(historical_fp16_nw_p33(128), 2)
        self.assertEqual(historical_fp16_nw_p33(256), 4)
        self.assertEqual(verify_warpsweep_holm3_contrast_matrix_rank()["row_rank"], 3)
        sel, ev = make_randomized_block_split(16, 20270535)
        self.assertEqual(len(sel), 8)
        self.assertEqual(len(ev), 8)
        self.assertTrue(set(sel).isdisjoint(ev))
        hs = select_best_nw_heldout({2: [1.0] * 16, 4: [1.0] * 16, 8: [2.0] * 16}, sel, ev, [2, 4, 8])
        self.assertEqual(hs["best_nw"], 2)  # deterministic smaller-nw tie-break
        ab = compute_abba_pair_stats([0.05] * 8, [-0.05] * 8)
        self.assertAlmostEqual(ab["mean_balanced_log_bias"], 0.0, places=6)
        self.assertAlmostEqual(ab["mean_order_effect_first_minus_second"], 0.05, places=6)
        self.assertTrue(ab["tost_equivalent"])

        # 3. Offline JSONL validator & zero-KV suite wrapper (0 torch imports!)
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "ws.jsonl"
            jp.write_text(json.dumps({"n_spills": 0, "k_transpose_bitexact": True, "v11_bytes": 1024, "v00_bytes": 1024, "select_idx": [0, 1], "eval_idx": [2, 3]}) + "\n", encoding="utf-8")
            self.assertTrue(audit_custom_warpsweep_orderctrl_jsonl(jp)["passed"])
            jp.write_text(json.dumps({"n_spills": 0, "select_idx": [0, 1], "eval_idx": [1, 2]}) + "\n", encoding="utf-8")
            self.assertFalse(audit_custom_warpsweep_orderctrl_jsonl(jp)["passed"])

        class _MambaCfg35:
            model_type = "mamba2"
            num_key_value_heads = 0

        class _Mamba0KV35:
            config = _MambaCfg35()

        self.assertEqual(run_int4_gqa_warpsweep_orderctrl_mri_suite(_Mamba0KV35())["model_kind"], "zero_kv_control")

        # 4. Fuse gate (31st gate), Atlas #35, Diff v2, CI policy gate, upcast v135 & MCP 32 instruments
        layer_p = {"model_id": "synth/v135", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_ws = synthesize_unified_omri_report(
            layer_p,
            int4_gqa_warpsweep_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "int4_gqa_warpsweep_contrasts": {
                    "H1_iso_k8192_heldout_log_lat_v11_bestnw_over_fp16_bestnw": 0.103,
                    "H2_e2e16_k2048_heldout_log_lat_v11_bestnw_over_fp16_bestnw": -0.026,
                    "H3_iso_k8192_p34v11_over_p33fp16_nw2rule": 0.104,
                },
            },
        )
        self.assertTrue(u_ws["binary_ci_gates"]["int4_gqa_warpsweep_conservation_pass"])
        atlas_s = render_html_atlas(u_ws)
        self.assertIn("#9–#26, #33, #34, #35, #36, #37", atlas_s)
        self.assertIn("#35 OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL", atlas_s)
        self.assertEqual(upcast_report_to_v134({"schema_version": "1.3.4", "model_id": "x"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v135({"schema_version": "1.3.4", "model_id": "x"})["schema_version"], "1.3.8")
        u_ws_deg = json.loads(json.dumps(u_ws))
        u_ws_deg["unified_physical_passport"]["warpsweep_H1_iso8k_heldout_log_ratio"] = 0.45
        df_ws = compare_unified_omri_reports(u_ws, u_ws_deg)
        self.assertIn("INT4_GQA_WARPSWEEP_DRIFT", {f["code"] for f in df_ws["structured_findings"]})
        ci_ws = evaluate_omri_ci_policy_gate(u_ws_deg, policy={"max_warpsweep_heldout_iso8k_log_lat": 0.20})
        self.assertEqual(ci_ws["exit_code"], 2)
        v_info_32 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(v_info_32["instruments"]), 34)
        self.assertIn("int4_gqa_warpsweep_orderctrl_mri", v_info_32["instruments"])

    def test_39_v1_3_6_int4_tilen_splitk_g2rev(self) -> None:
        import hashlib
        import json
        import math
        import omri
        from omri import (
            audit_custom_tilen_splitk_g2rev_jsonl,
            compute_matched_factor_log_contrast,
            fit_affine_replay_curve,
            make_randomized_block_split,
            run_int4_tilen_splitk_g2rev_mri_suite,
            select_grid_best_heldout,
            summarize_leaf_cuda_profiler_events,
            tilen_splitk_cfg_key,
            tilen_splitk_parse_cfg_key,
            upcast_report_to_v135,
            upcast_report_to_v136,
            verify_tilen_splitk_holm3_contrast_matrix_rank,
        )
        from omri.instruments.quant_mri import evaluate_omri_ci_policy_gate
        from omri.mcp_server import handle_mcp_tool_call
        from omri.report.atlas import render_html_atlas
        from omri.report.diff import compare_unified_omri_reports
        from omri.report.fuse import synthesize_unified_omri_report

        self.assertEqual(omri.__version__, "1.3.8")
        self.assertEqual(omri.SCHEMA_VERSION, "1.3.8")

        # 1. All 4 module SHA-256 digests frozen & untouched!
        for fname, digest in (
            ("ragged_int4_splitk_mri.py", "d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c"),
            ("int4_gqa_fused_decode_mri.py", "d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0"),
            ("int4_gqa_warpsweep_orderctrl_mri.py", "ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7"),
            ("int4_tilen_splitk_g2rev_mri.py", "a8936ede7ef42eb257c82810335681b7f10d4b2a1663b0da60949828b1fe0ad5"),
        ):
            self.assertEqual(hashlib.sha256((REPO_ROOT / "omri" / "instruments" / fname).read_bytes()).hexdigest(), digest)

        # 2. Pure-NumPy cfg parser, I_3 rank, held-out grid selector, matched factors, affine & leaf profiler
        self.assertEqual(tilen_splitk_parse_cfg_key(tilen_splitk_cfg_key(32, 16, 4)), (32, 16, 4))
        self.assertEqual(verify_tilen_splitk_holm3_contrast_matrix_rank()["row_rank"], 3)
        sel, ev = make_randomized_block_split(16, 20270636)
        self.assertTrue(set(sel).isdisjoint(ev))
        lat_map = {
            "tn16_s32_nw2": [2.0] * 16,
            "tn32_s32_nw2": [1.0] * 16,
            "tn32_s16_nw2": [1.0] * 16,
        }
        gs = select_grid_best_heldout(lat_map, sel, ev, list(lat_map), {"tn16_s32_nw2": 64, "tn32_s32_nw2": 128, "tn32_s16_nw2": 96})
        self.assertEqual(gs["best_cfg"], "tn32_s16_nw2")  # smaller n_regs breaks tie
        self.assertTrue(gs["tie_break_applied"])
        mf = compute_matched_factor_log_contrast(
            {"tn16_s32_nw2": [math.e] * 16, "tn32_s32_nw2": [1.0] * 16},
            {"tn16_s32_nw2": [math.e] * 16, "tn32_s32_nw2": [1.0] * 16},
            ev,
            ["tn16_s32_nw2", "tn32_s32_nw2"],
            factor="tile_n",
        )
        self.assertTrue(mf["defined"])
        self.assertAlmostEqual(mf["pooled_mean_log"], 1.0, places=6)
        af = fit_affine_replay_curve([1, 2, 5, 10, 20], [10 + 100 * n for n in (1, 2, 5, 10, 20)])
        self.assertAlmostEqual(af["intercept_a_us"], 10.0, places=3)
        self.assertAlmostEqual(af["slope_b_us"], 100.0, places=3)
        self.assertAlmostEqual(af["r2"], 1.0, places=6)
        lf = summarize_leaf_cuda_profiler_events(
            [
                {"name": "_splitk_gqa_kivi_coal_v2b_stage1", "start_us": 0.0, "end_us": 100.0, "dur_us": 100.0},
                {"name": "_splitk_ragged_int4_stage2_kernel", "start_us": 102.0, "end_us": 107.0, "dur_us": 5.0},
            ],
            n_replays=1,
        )
        self.assertAlmostEqual(lf["sum_device_us_per_rep"], 105.0, places=3)
        self.assertAlmostEqual(lf["wall_span_us_per_rep"], 107.0, places=3)
        self.assertAlmostEqual(lf["gap_us_per_rep"], 2.0, places=3)

        # 3. Offline JSONL validator & zero-KV suite wrapper (0 torch imports!)
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "ts.jsonl"
            jp.write_text(json.dumps({"n_spills": 0, "k_transpose_bitexact": True, "v11_bytes": 1024, "v00_bytes": 1024, "select_idx": [0, 1], "eval_idx": [2, 3], "arm_cfg": "tn32_s32_nw2", "common_cfgs": ["tn32_s32_nw2"]}) + "\n", encoding="utf-8")
            self.assertTrue(audit_custom_tilen_splitk_g2rev_jsonl(jp)["passed"])
            jp.write_text(json.dumps({"n_spills": 0, "k_transpose_bitexact": True, "v11_bytes": 1024, "v00_bytes": 1024, "arm_cfg": "tn32_s32_nw2", "common_cfgs": ["tn16_s32_nw2"]}) + "\n", encoding="utf-8")
            self.assertFalse(audit_custom_tilen_splitk_g2rev_jsonl(jp)["passed"])

        class _MambaCfg36:
            model_type = "mamba2"
            num_key_value_heads = 0

        class _Mamba0KV36:
            config = _MambaCfg36()

        raw_ts36 = run_int4_tilen_splitk_g2rev_mri_suite(_Mamba0KV36())
        self.assertEqual(raw_ts36["model_kind"], "zero_kv_control")
        self.assertNotIn("enabled", raw_ts36)  # pre-registered module omits enabled flag
        u_raw36 = synthesize_unified_omri_report({"model_id": "synth/v137-raw", "revision": "main", "n_layers": 4, "total_parameters": 100_000}, int4_tilen_splitk_mri_report=raw_ts36)
        self.assertTrue(u_raw36["binary_ci_gates"]["int4_tilen_splitk_conservation_pass"])
        self.assertIn("#36 OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV", render_html_atlas(u_raw36))

        # 4. Fuse gate (32nd gate), Atlas #36, Diff v2, CI policy gate, upcast v136 & MCP 33 instruments
        layer_p = {"model_id": "synth/v136", "revision": "main", "n_layers": 4, "total_parameters": 100_000}
        u_ts = synthesize_unified_omri_report(
            layer_p,
            int4_tilen_splitk_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "int4_tilen_splitk_contrasts": {
                    "H1_iso_k8192_matched_log_tilen16_over_tilen32": 0.247,
                    "H2_iso_k8192_matched_log_s16_over_s32": 0.079,
                    "H3_iso_k8192_heldout_grid_v11_best_over_fp16_best": -0.156,
                },
            },
        )
        self.assertTrue(u_ts["binary_ci_gates"]["int4_tilen_splitk_conservation_pass"])
        atlas_s = render_html_atlas(u_ts)
        self.assertIn("#9–#26, #33, #34, #35, #36, #37", atlas_s)
        self.assertIn("#36 OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV", atlas_s)
        self.assertEqual(upcast_report_to_v135({"schema_version": "1.3.5", "model_id": "x"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v136({"schema_version": "1.3.5", "model_id": "x"})["schema_version"], "1.3.8")
        self.assertEqual(omri.upcast_report_to_v137({"schema_version": "1.3.6", "model_id": "x"})["schema_version"], "1.3.8")
        u_ts_deg = json.loads(json.dumps(u_ts))
        u_ts_deg["unified_physical_passport"]["tilen_splitk_H3_iso8k_grid_best_log_ratio"] = 0.25
        df_ts = compare_unified_omri_reports(u_ts, u_ts_deg)
        self.assertIn("INT4_TILEN_SPLITK_DRIFT", {f["code"] for f in df_ts["structured_findings"]})
        ci_ts = evaluate_omri_ci_policy_gate(u_ts_deg, policy={"max_tilen_splitk_h3_iso8k_log_lat": 0.10})
        self.assertEqual(ci_ts["exit_code"], 2)
        v_info_33 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(v_info_33["instruments"]), 34)
        self.assertIn("int4_tilen_splitk_g2rev_mri", v_info_33["instruments"])

    def test_40_v1_3_8_int4_lgc_clocklock_causal(self) -> None:
        import hashlib
        import json
        import math
        import omri
        from omri import (
            audit_custom_lgc_clocklock_jsonl,
            compute_clocklock_estimands,
            fit_inverse_clock_roofline,
            fit_profiler_amortization_curve,
            run_int4_lgc_clocklock_causal_mri_suite,
            upcast_report_to_v137,
            upcast_report_to_v138,
            validate_clock_lock_snapshot,
            verify_lgc_clocklock_holm3_contrast_matrix_rank,
        )
        from omri.instruments.quant_mri import evaluate_omri_ci_policy_gate
        from omri.mcp_server import handle_mcp_tool_call
        from omri.report.atlas import render_html_atlas
        from omri.report.diff import compare_unified_omri_reports
        from omri.report.fuse import synthesize_unified_omri_report

        self.assertEqual(omri.__version__, "1.3.8")
        self.assertEqual(omri.SCHEMA_VERSION, "1.3.8")

        # 1. All 6 locked SHA-256 digests untouched!
        for rel, digest in (
            ("omri/instruments/ragged_int4_splitk_mri.py", "d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c"),
            ("omri/instruments/int4_gqa_fused_decode_mri.py", "d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0"),
            ("omri/instruments/int4_gqa_warpsweep_orderctrl_mri.py", "ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7"),
            ("omri/instruments/int4_tilen_splitk_g2rev_mri.py", "a8936ede7ef42eb257c82810335681b7f10d4b2a1663b0da60949828b1fe0ad5"),
            ("scripts/verify_paper36_numbers.py", "77ade3e6b10e5c3af385357beaaeef8d5451ea240dbe849bea8fcb3c3dc309cd"),
            ("omri/instruments/int4_lgc_clocklock_causal_mri.py", "e698a270b41b14cfe57d9c3798fb6465350a73944b30b441314c2b3f3ce51b7f"),
        ):
            fp = REPO_ROOT / rel
            if fp.is_file():
                self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), digest)

        # 2. Rank-3, estimands, clock-lock gate, roofline, amortization
        self.assertEqual(verify_lgc_clocklock_holm3_contrast_matrix_rank()["row_rank"], 3)
        est = compute_clocklock_estimands({585: 0.0, 900: -0.2, 1200: -0.4}, {585: 0.0, 900: -0.02})
        self.assertAlmostEqual(est["H3_e2e16_k2048_causal_clock_did_585_900"], -0.02, places=6)
        self.assertTrue(validate_clock_lock_snapshot({"clock_sm_mhz": 1200, "clock_mem_mhz": 5000, "throttle_hex": "0x0"}, 1200)["valid"])
        self.assertFalse(validate_clock_lock_snapshot({"clock_sm_mhz": 1395, "clock_mem_mhz": 5000, "throttle_hex": "0x4"}, 1590)["valid"])
        rf = fit_inverse_clock_roofline([585, 900, 1200], [40 + 60000 / f for f in (585, 900, 1200)])
        self.assertAlmostEqual(rf["r2_inverse_clock"], 1.0, places=6)
        am = fit_profiler_amortization_curve([1, 5, 20, 50], [100 + 300 / n for n in (1, 5, 20, 50)])
        self.assertAlmostEqual(am["fixed_overhead_b_us"], 300.0, places=3)

        # 3. Raw suite returns enabled: True from Day 1 (0 torch!) & triggers 33rd gate + Atlas #37
        class _MCfg37:
            model_type = "mamba2"
            num_key_value_heads = 0

        class _M0KV37:
            config = _MCfg37()

        raw37 = run_int4_lgc_clocklock_causal_mri_suite(_M0KV37())
        self.assertIs(raw37["enabled"], True)
        self.assertEqual(raw37["model_kind"], "zero_kv_control")
        u_raw37 = synthesize_unified_omri_report(
            {"model_id": "synth/v138-raw", "revision": "main", "n_layers": 4, "total_parameters": 100_000},
            int4_lgc_clocklock_mri_report=raw37,
        )
        self.assertTrue(u_raw37["binary_ci_gates"]["int4_lgc_clocklock_conservation_pass"])
        atlas_raw = render_html_atlas(u_raw37)
        self.assertIn("#9–#26, #33, #34, #35, #36, #37", atlas_raw)
        self.assertIn("#37 OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER", atlas_raw)

        # 4. Diff v2, CI gate, upcast v138, MCP 34 instruments, JSONL auditor
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "lgc.jsonl"
            jp.write_text(json.dumps({"n_spills": 0, "rgc_rc": 0, "target_sm_mhz": 900, "clock_sm_mhz": 900, "clock_mem_mhz": 5000, "throttle_hex": "0x0", "valid_blocks": 8}) + "\n", encoding="utf-8")
            self.assertTrue(audit_custom_lgc_clocklock_jsonl(jp)["passed"])
        u_lg = synthesize_unified_omri_report(
            {"model_id": "synth/v138", "revision": "main", "n_layers": 4, "total_parameters": 100_000},
            int4_lgc_clocklock_mri_report={
                "enabled": True,
                "conservation_verified": True,
                "int4_lgc_clocklock_contrasts": {
                    "H1_iso_k8192_diff_sm_elasticity_585_1200": -0.29,
                    "H2_iso_k8192_logfreq_curvature_kappa_900": -0.057,
                    "H3_e2e16_k2048_causal_clock_did_585_900": -0.012,
                },
            },
        )
        u_deg = json.loads(json.dumps(u_lg))
        u_deg["unified_physical_passport"]["lgc_clocklock_H1_iso8k_diff_sm_elast"] = 0.25
        df_lg = compare_unified_omri_reports(u_lg, u_deg)
        self.assertIn("INT4_LGC_CLOCKLOCK_DRIFT", {f["code"] for f in df_lg["structured_findings"]})
        ci_lg = evaluate_omri_ci_policy_gate(u_deg, policy={"max_lgc_clocklock_h1_diff_elast": 0.10})
        self.assertEqual(ci_lg["exit_code"], 2)
        self.assertEqual(upcast_report_to_v137({"schema_version": "1.3.7", "model_id": "x"})["schema_version"], "1.3.8")
        self.assertEqual(upcast_report_to_v138({"schema_version": "1.3.7", "model_id": "x"})["schema_version"], "1.3.8")
        vi34 = json.loads(handle_mcp_tool_call("omri_version_info", {})["content"][0]["text"])
        self.assertEqual(len(vi34["instruments"]), 34)
        self.assertIn("int4_lgc_clocklock_causal_mri", vi34["instruments"])


if __name__ == "__main__":
    unittest.main()

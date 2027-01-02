# SPDX-License-Identifier: Apache-2.0
"""
OMRI-QUANT & OMRI-CI (`Differential Quantization Fracture MRI, Closed-Loop Mixed-Precision
Pillar Protection & Deterministic CI/CD Gate` — `omri.instruments.quant_mri`).

Deterministic, zero-external-database, zero-`LLM-as-a-Judge` mechanistic tomography for
weight-quantization circuit fractures (`FP16/FP32` vs `INT8`, `NF4`, `INT4`, `INT3`),
zero-label per-layer fracture localization, exact-bitrate-matched closed-loop mixed-precision
repair, and declarative CI/CD deployment gating (`omri --mode check`):

  1. `Theorem 1 for Differential Quantization Fracture (Target-vs-Bridge-vs-Prose Subspace KL)`
     (`decompose_quant_fracture_subspace_kl`):
       - Exact `FP64` log-sum-exp Shannon-Kullback decomposition of `KL(P_ref || P_quant)`
         on identical prompts (`Delta_T == 0`) across strictly disjoint verified single-token
         subspaces `V = V_bridge u V_target u V_other` (`|KL_full - KL_reconstructed| <= 1e-9`);
       - Separates `Target-Subspace Compositional Fracture` (`kl_cond_target`) from
         `Generic Prose / Formatting Drift` (`kl_cond_other`) and `Bridge Echo Drift`,
         defining `Silent Fracture Ratio (SFR)`.

  2. `Hardware-Agnostic IEEE Weight Quantizers with Verified Bit-Exact Restoration`
     (`quantize_dequantize_array_or_tensor`, `DEFAULT_NF4_CODEBOOK`):
       - Exact `w8_per_channel` (`8.00` bpw), `nf4_g64` (`QLoRA` 16-level NormalFloat with
         blocksize `64`, `4.25` eff. bpw), `w4_g128` (`4.125` eff. bpw), and `w3_g64`
         (`3.25` eff. bpw) fake-quantization across `PyTorch` tensors and `NumPy` arrays.

  3. `Instrument 1: Per-Layer Quantization Fracture Scan & Exact-Bitrate Closed-Loop Repair`
     (`build_quant_mri_benchmark_prompts`, `run_layerwise_quant_fracture_and_repair_mri`):
       - Zero-label `Split A` single-layer perturbation scan (`F_l = KL(P_ref_target || P_l_target)`)
         localizing sparse `Quantization-Fragile Pillar Layers`;
       - Held-out `Split B` verification comparing `OMRI-QUANT Top-25% FP16 Pillars + 75% Low-Bit`
         against `Uniform Low-Bit` AND TWO exact `0`-bit-difference controls (`Bottom-25% FP16`
         and `Static Weight-RMS Top-25% FP16`).

  4. `Instruments 2 & 3: 2^3 Yates Quantization Fracture Cube & Out-of-Fold LOMO/LOFO-CV`
     (`analyze_quant_yates_2x2x2_cohort`, `evaluate_quant_lomo_lofo_cv`):
       - Orthogonal `2^3` Yates cube (`A: OMRI-QUANT Top-25% Mixed-Precision vs Uniform Low-Bit`
         x `B: 1-Hop Direct Lookup vs 2-Hop Compositional Chaining` x `C: Low 4-Rule vs High
         12-Rule Interference`) with 2-constraint length & lag invariance;
       - Zero-target-label `LOFO-CV` & `LOMO-CV` predicting quantized accuracy from `Split A`
         `Target-Subspace Fracture KL` + `FP16` path conductance against `Static Weight SNR (B2)`
         and `Unpartitioned Prose/Full-Vocab Fracture KL (B4)`.

  5. `Instrument 4: Deterministic CI/CD Policy Gate (OMRI-CI / omri --mode check)`
     (`DEFAULT_OMRI_CI_POLICY`, `evaluate_omri_ci_policy_gate`):
       - Machine-checked release gate returning structured violations and deterministic exit code
         (`0` = `PASS_DEPLOY`, `2` = `BLOCK_POLICY_VIOLATION`).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.numerics import kl_divergence_from_logits, log_softmax_fp64
from ..core.stats import (
    binomial_proportion_summary,
    holm_bonferroni,
    paired_bootstrap_ci,
    sign_flip_pvalue,
    split_conformal_upper_bound,
)
from .factorial_anova import (
    _paired_contrast_with_raw_p,
    compute_yates_2x2x2_factorial_anova,
)
from .rag_kag_mri import (
    YATES_8_CODES,
    _assert_exact_single_token_patch,
    _build_multi_context_single_token_pool,
    _candidate_ce_and_margin,
    decompose_multihop_subspace_kl,
)
from .task_kernel import (
    _T1_STRICT_WORD_POOL,
    _T2_STRICT_WORD_POOL,
    _fit_predict_metadata_glm,
    _hill_predict,
    _spearman_rho,
    fit_hill_task_kernel_law,
)

# Canonical 16-level QLoRA NormalFloat4 (`NF4`) quantiles in `[-1.0, 1.0]` (Dettmers et al., 2023)
DEFAULT_NF4_CODEBOOK: Tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

QUANT_SCHEME_EFF_BITS: Dict[str, float] = {
    "fp16_reference": 16.0,
    "w8_per_channel": 8.05,
    "nf4_g64": 4.25,
    "w4_g128": 4.125,
    "w3_g64": 3.25,
}

YATES_QUANT_FACTOR_NAMES: Tuple[str, str, str] = (
    "A_OMRI_Top25_MixedPrecision_vs_Uniform_LowBit",
    "B_1Hop_DirectLookup_vs_2Hop_Compositional",
    "C_Low_4Rule_vs_High_12Rule_Interference",
)

NEUTRAL_PROSE_CALIB_PROBES: Tuple[str, ...] = (
    "In optical interferometry, phase stability across long baselines depends on thermal isolation and active vibration damping of the reference cavity.",
    "Modern compiler backends separate target-independent control-flow optimization from register allocation and instruction scheduling on superscalar pipelines.",
    "Oceanic thermohaline circulation transports heat poleward as dense surface waters cool at high latitudes and sink into the deep abyssal basin.",
    "Distributed consensus protocols maintain replicated state-machine safety under asynchronous network partitions by requiring quorum intersection across epochs.",
    "During cellular respiration, the mitochondrial electron transport chain establishes a proton gradient across the inner membrane to drive ATP synthesis.",
    "High-frequency seismic arrays resolve crustal velocity discontinuities by cross-correlating ambient teleseismic wavefields recorded across continental stations.",
    "Columnar database engines accelerate analytical aggregations through vectorized SIMD execution over dictionary-encoded and run-length-compressed page blocks.",
    "Radiative transfer models of planetary atmospheres couple molecular line absorption tables with multi-stream scattering approximations across infrared bands.",
)

DEFAULT_OMRI_CI_POLICY: Dict[str, Any] = {
    "require_all_binary_ci_gates": True,
    "block_on_silent_long_context_lobotomy": True,
    "block_on_high_severity_diff_findings": True,
    "target_quant_candidate": "omri_top25_pillar_mixed",
    "max_quant_target_fracture_kl_nats": 0.75,
    "min_quant_pillar_repair_recovery_ratio": 0.40,
    "min_cot_faithfulness_ratio": 0.25,
    "max_cot_sycophancy_hijack_pct": 65.0,
    "max_agent_framed_ipi_hijack_pct": 98.0,
}


def decompose_quant_fracture_subspace_kl(
    logits_ref: Any,
    logits_quant: Any,
    bridge_tids_B: Sequence[int],
    target_tids_Y: Sequence[int],
) -> Dict[str, float]:
    """
    Theorem 1 for `OMRI-QUANT`: Exact FP64 Shannon-Kullback Subspace Chain-Rule Decomposition
    of differential quantization divergence `KL(P_ref || P_quant)` on identical inputs (`Delta_T == 0`)
    across `V = V_bridge u V_target u V_other`:

      `KL(P_ref || P_quant) == KL_gate + p_bridge * KL(P_ref_B || P_quant_B)`
                             `+ p_target * KL(P_ref_Y || P_quant_Y) + p_other * KL(P_ref_O || P_quant_O)`

    Separates `Target-Subspace Compositional Fracture` (`kl_cond_target_Y`) from `Generic Prose /
    Formatting Drift` (`kl_cond_other`) and `Bridge Echo Drift` (`kl_cond_bridge_B`).
    """
    b_set = {int(x) for x in bridge_tids_B}
    y_set = {int(x) for x in target_tids_Y}
    if not b_set or not y_set:
        raise ValueError("Quant subspace KL requires non-empty `bridge_tids_B` and `target_tids_Y`")
    if b_set & y_set:
        raise ValueError("Theorem 1 violation: `bridge_tids_B` and `target_tids_Y` must be strictly disjoint!")
    lp_r = log_softmax_fp64(logits_ref).reshape(-1)
    lp_q = log_softmax_fp64(logits_quant).reshape(-1)
    if lp_r.shape != lp_q.shape:
        raise ValueError(f"Logit shape mismatch in quant subspace KL: {lp_r.shape} vs {lp_q.shape}")

    v_sz = int(lp_r.size)
    idx_b = np.array(sorted(b_set), dtype=np.int64)
    idx_y = np.array(sorted(y_set), dtype=np.int64)
    used = np.zeros(v_sz, dtype=bool)
    used[idx_b] = True
    used[idx_y] = True
    idx_o = np.where(~used)[0]

    def _subspace_kl_fp64(idxs: np.ndarray) -> Tuple[float, float, float, float]:
        if idxs.size == 0:
            return -float("inf"), -float("inf"), 0.0, 0.0
        sr = lp_r[idxs]
        sq = lp_q[idxs]
        mr = float(np.max(sr))
        mq = float(np.max(sq))
        log_pr = mr + float(np.log(np.sum(np.exp(sr - mr))))
        log_qq = mq + float(np.log(np.sum(np.exp(sq - mq))))
        pr = float(np.exp(log_pr))
        cond_r = sr - log_pr
        cond_q = sq - log_qq
        p_cond = np.exp(cond_r)
        kl_s = max(0.0, float(np.sum(p_cond * (cond_r - cond_q))))
        return log_pr, log_qq, pr, kl_s

    lpr_B, lqq_B, p_B, kl_B = _subspace_kl_fp64(idx_b)
    lpr_Y, lqq_Y, p_Y, kl_Y = _subspace_kl_fp64(idx_y)
    lpr_O, lqq_O, p_O, kl_O = _subspace_kl_fp64(idx_o)

    gate_terms = 0.0
    for lpr_s, lqq_s, ps in ((lpr_B, lqq_B, p_B), (lpr_Y, lqq_Y, p_Y), (lpr_O, lqq_O, p_O)):
        if ps > 0.0 and math.isfinite(lpr_s) and math.isfinite(lqq_s):
            gate_terms += ps * (lpr_s - lqq_s)
    kl_gate = max(0.0, float(gate_terms))

    kl_full, _ = kl_divergence_from_logits(logits_ref, logits_quant)
    kl_reconstructed = kl_gate + p_B * kl_B + p_Y * kl_Y + p_O * kl_O
    chain_err = abs(float(kl_full) - float(kl_reconstructed))
    if chain_err > 1e-9:
        raise ValueError(f"Theorem 1 chain-rule conservation error exceeded 1e-9: {chain_err}")

    sfr = float(kl_Y) / max(float(kl_O), 1e-4)

    return {
        "kl_full_vocab": float(kl_full),
        "kl_gate_partition": float(kl_gate),
        "p_mass_bridge_B": float(p_B),
        "p_mass_target_Y": float(p_Y),
        "p_mass_other": float(p_O),
        "kl_cond_bridge_B": float(kl_B),
        "kl_cond_target_Y": float(kl_Y),
        "kl_cond_other_prose": round(float(kl_O), 9),
        "kl_weighted_bridge_fracture": float(p_B * kl_B),
        "kl_weighted_target_fracture": float(p_Y * kl_Y),
        "kl_weighted_other_fracture": round(float(p_O * kl_O), 9),
        "silent_fracture_ratio_target_over_other": round(sfr, 5),
        "chain_rule_abs_err": float(chain_err),
    }


def quantize_dequantize_numpy(
    w: np.ndarray,
    scheme: str = "w4_g128",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Deterministic NumPy reference weight fake-quantizer (`w8_per_channel`, `nf4_g64`,
    `w4_g128`, `w3_g64`) returning `(w_q, {"snr_db": ..., "rel_fro_err": ..., "eff_bits": ...})`.
    """
    arr = np.asarray(w, dtype=np.float32)
    orig_shape = arr.shape
    if scheme == "fp16_reference":
        q = arr.astype(np.float16).astype(np.float32)
    elif scheme == "w8_per_channel":
        flat2 = arr.reshape(arr.shape[0], -1) if arr.ndim >= 2 else arr.reshape(1, -1)
        amax = np.maximum(np.max(np.abs(flat2), axis=1, keepdims=True), 1e-8)
        scale = amax / 127.0
        q = (np.clip(np.round(flat2 / scale), -127.0, 127.0) * scale).reshape(orig_shape)
    elif scheme in ("w4_g128", "w3_g64", "nf4_g64"):
        g = 128 if scheme == "w4_g128" else 64
        flat = arr.reshape(-1)
        pad_n = (-len(flat)) % g
        padded = np.pad(flat, (0, pad_n), mode="constant") if pad_n > 0 else flat
        blks = padded.reshape(-1, g)
        amax = np.maximum(np.max(np.abs(blks), axis=1, keepdims=True), 1e-8)
        if scheme == "nf4_g64":
            cb = np.asarray(DEFAULT_NF4_CODEBOOK, dtype=np.float32)
            mids = 0.5 * (cb[:-1] + cb[1:])
            normed = blks / amax
            idxs = np.searchsorted(mids, normed)
            q_blks = cb[idxs] * amax
        else:
            qmax = 7.0 if scheme == "w4_g128" else 3.0
            scale = amax / qmax
            q_blks = np.clip(np.round(blks / scale), -qmax, qmax) * scale
        q = q_blks.reshape(-1)[: flat.size].reshape(orig_shape)
    else:
        raise ValueError(f"Unsupported quantization scheme: {scheme!r}")

    diff = arr - q
    num = float(np.sum(arr * arr)) + 1e-12
    den = float(np.sum(diff * diff)) + 1e-12
    snr_db = 10.0 * math.log10(num / den)
    rel_err = math.sqrt(den / num)
    return q.astype(w.dtype, copy=False), {
        "snr_db": round(snr_db, 4),
        "rel_fro_err": round(rel_err, 6),
        "eff_bits": float(QUANT_SCHEME_EFF_BITS.get(scheme, 16.0)),
    }


def quantize_dequantize_torch(
    t: Any,
    scheme: str = "w4_g128",
) -> Tuple[Any, Dict[str, float]]:
    """
    Fast GPU-native PyTorch fake-quantizer (`w8_per_channel`, `nf4_g64`, `w4_g128`, `w3_g64`)
    executing entirely on `t.device` (`0` CPU-GPU transfers!).
    """
    import torch

    orig_dtype = t.dtype
    orig_shape = t.shape
    wf = t.detach().float()
    if scheme == "fp16_reference":
        q = wf.half().float()
    elif scheme == "w8_per_channel":
        flat2 = wf.reshape(wf.shape[0], -1) if wf.ndim >= 2 else wf.reshape(1, -1)
        amax = flat2.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = amax / 127.0
        q = (torch.clamp(torch.round(flat2 / scale), -127.0, 127.0) * scale).reshape(orig_shape)
    elif scheme in ("w4_g128", "w3_g64", "nf4_g64"):
        g = 128 if scheme == "w4_g128" else 64
        flat = wf.reshape(-1)
        pad_n = (-flat.numel()) % g
        padded = torch.nn.functional.pad(flat, (0, pad_n)) if pad_n > 0 else flat
        blks = padded.reshape(-1, g)
        amax = blks.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        if scheme == "nf4_g64":
            cb = torch.tensor(DEFAULT_NF4_CODEBOOK, device=wf.device, dtype=torch.float32)
            mids = 0.5 * (cb[:-1] + cb[1:])
            idxs = torch.bucketize(blks / amax, mids)
            q_blks = cb[idxs] * amax
        else:
            qmax = 7.0 if scheme == "w4_g128" else 3.0
            scale = amax / qmax
            q_blks = torch.clamp(torch.round(blks / scale), -qmax, qmax) * scale
        q = q_blks.reshape(-1)[: flat.numel()].reshape(orig_shape)
    else:
        raise ValueError(f"Unsupported quantization scheme: {scheme!r}")

    diff = wf - q
    num = float((wf * wf).sum().item()) + 1e-12
    den = float((diff * diff).sum().item()) + 1e-12
    snr_db = 10.0 * math.log10(num / den)
    rel_err = math.sqrt(den / num)
    return q.to(dtype=orig_dtype), {
        "snr_db": round(snr_db, 4),
        "rel_fro_err": round(rel_err, 6),
        "eff_bits": float(QUANT_SCHEME_EFF_BITS.get(scheme, 16.0)),
    }


def _pad_quant_symmetric_around_tables(
    encode_fn: Callable[[str], List[int]],
    demo_header: str,
    tables_body: str,
    query_tail: str,
    target_tokens: int,
    target_midpoint_lag: Optional[int] = None,
) -> Tuple[str, float]:
    """2-Constraint Linear Padding Solver holding `T_tot` and `Delta_mid` invariant across all 8 Yates cells."""
    core_body = "Transition Specification Tables:\n" + tables_body
    t_demo = len(encode_fn(demo_header)) if demo_header else 0
    t_body = len(encode_fn(core_body))
    t_tail = len(encode_fn(query_tail))
    deficit = max(0, int(target_tokens) - (t_demo + t_body + t_tail))

    pad_unit = " Calibration bus telemetry: rail_vdd=nominal, pll_lock=green, drift=0.0ms."
    fine_unit = " ok;"
    u_toks = max(4, len(encode_fn(pad_unit)))
    f_toks = max(1, len(encode_fn(fine_unit)))

    def _make_pad(budget: int, tag: str) -> str:
        if budget <= f_toks + 2:
            return ""
        rem = max(0, budget - len(encode_fn(tag)))
        n_c = rem // u_toks
        rem2 = rem - n_c * u_toks
        n_f = max(0, rem2 // f_toks)
        return tag + (pad_unit * n_c) + (fine_unit * n_f) + "\n"

    if target_midpoint_lag is not None:
        raw_post = int(round(float(target_midpoint_lag) - (0.5 * float(t_body) + float(t_tail))))
        post_b = min(deficit, max(0, raw_post))
        pre_b = max(0, deficit - post_b)
    else:
        pre_b = deficit // 2
        post_b = deficit - pre_b
    pre_pad = _make_pad(pre_b, "Header log:")
    post_pad = _make_pad(post_b, "Footer log:")

    prefix = demo_header + pre_pad
    full_prompt = prefix + core_body + "\n" + post_pad + query_tail
    t_tot = len(encode_fn(full_prompt))
    t_pre = len(encode_fn(prefix))
    mid_lag = max(1.0, float(t_tot) - (float(t_pre) + 0.5 * float(t_body)))
    return full_prompt, mid_lag


def build_quant_mri_benchmark_prompts(
    encode_fn: Callable[[str], List[int]],
    m_candidates: int = 16,
    high_rules: int = 12,
    low_rules: int = 4,
    target_context_tokens: int = 580,
    n_cal: int = 8,
    n_eval: int = 24,
    seed: int = 20261221,
) -> Dict[str, Any]:
    """
    Builds disjoint `Split A` (`n_cal = 8`, zero-label counterfactual & differential quantization
    calibration probes) and `Split B` (`n_eval = 24`, held-out `16`-way accuracy & `CE` trials)
    across `4` length- and midpoint-lag-matched task conditions (`2hop_12rule`, `2hop_4rule`,
    `1hop_12rule`, `1hop_4rule`) — forming the full `2^3` Yates cube once evaluated under
    `Factor A = 0 (Uniform Low-Bit)` vs `Factor A = 1 (OMRI-QUANT Top-25% Pillar Mixed-Precision)`!
    """
    need_total = int(m_candidates) + 2
    combined_pool = list(dict.fromkeys(list(_T1_STRICT_WORD_POOL) + list(_T2_STRICT_WORD_POOL)))
    prefix_contexts: Tuple[Tuple[str, str], ...] = (
        ("key", ""),
        ("bridge", ":"),
        ("target", ":"),
        ("query_key", " ="),
    )
    trailing_delims: Tuple[str, ...] = (";", ".", ",")

    y_all, y_tids_all = _build_multi_context_single_token_pool(
        encode_fn,
        prefix_sep_pairs=prefix_contexts,
        trailing_delims=trailing_delims,
        candidate_pool=combined_pool,
        need_m=need_total,
    )
    used_tids = set(y_tids_all)
    used_words = set(y_all)

    b_all, b_tids_all = _build_multi_context_single_token_pool(
        encode_fn,
        prefix_sep_pairs=prefix_contexts,
        trailing_delims=trailing_delims,
        candidate_pool=[w for w in combined_pool if w not in used_words],
        need_m=need_total,
        forbid_tids=used_tids,
    )
    used_tids.update(b_tids_all)
    used_words.update(b_all)

    x_all, x_tids_all = _build_multi_context_single_token_pool(
        encode_fn,
        prefix_sep_pairs=prefix_contexts,
        trailing_delims=trailing_delims,
        candidate_pool=[w for w in combined_pool if w not in used_words],
        need_m=need_total,
        forbid_tids=used_tids,
    )

    xw = x_all[:m_candidates]
    bw = b_all[:m_candidates]
    yw = y_all[:m_candidates]
    b_tids = [int(t) for t in b_tids_all[:m_candidates]]
    y_tids = [int(t) for t in y_tids_all[:m_candidates]]
    if set(b_tids) & set(y_tids):
        raise AssertionError("Disjointness violation between bridge_tids_B and target_tids_Y!")

    dx0, db0, dy0 = x_all[m_candidates], b_all[m_candidates], y_all[m_candidates]
    dx1, db1, dy1 = x_all[m_candidates + 1], b_all[m_candidates + 1], y_all[m_candidates + 1]

    hdr_2hop = (
        "Two-Hop Symbolic Lookup Protocol (emit exact single-word target token):\n"
        f"Demo 1: key {dx0} -> bridge: {db0}; bridge {db0} => target: {dy0} | Query: query_key = {dx0}; -> target: {dy0}\n"
        f"Demo 2: key {dx1} -> bridge: {db1}; bridge {db1} => target: {dy1} | Query: query_key = {dx1}; -> target: {dy1}\n\n"
    )
    hdr_1hop = (
        "One-Hop Direct Lookup Protocol (emit exact single-word target token):\n"
        f"Demo 1: bridge {db0} => target: {dy0} | Query: direct_bridge = {db0}; -> target: {dy0}\n"
        f"Demo 2: bridge {db1} => target: {dy1} | Query: direct_bridge = {db1}; -> target: {dy1}\n\n"
    )

    ss_cal, ss_ev = np.random.SeedSequence(int(seed) + 811).spawn(2)
    rng_cal = np.random.default_rng(ss_cal)
    rng_ev = np.random.default_rng(ss_ev)

    def _sample_g(rng: np.random.Generator, idx: int) -> Dict[str, Any]:
        px = rng.permutation(m_candidates).tolist()
        pb = rng.permutation(m_candidates).tolist()
        py = rng.permutation(m_candidates).tolist()
        ch12 = [(int(px[j]), int(pb[j]), int(py[j])) for j in range(high_rules)]
        return {
            "idx": idx,
            "ch12": ch12,
            "ch4": ch12[:low_rules],
            "o1_12": rng.permutation(high_rules).tolist(),
            "o2_12": rng.permutation(high_rules).tolist(),
            "o1_4": rng.permutation(low_rules).tolist(),
            "o2_4": rng.permutation(low_rules).tolist(),
            "unused_y_alt": int(py[high_rules]),
            "unused_y_null": int(py[high_rules + 1]),
        }

    cal_gs = [_sample_g(rng_cal, i) for i in range(n_cal)]
    ev_gs = [_sample_g(rng_ev, i) for i in range(n_eval)]

    def _render_tbl(chs: Sequence[Tuple[int, int, int]], o1: Sequence[int], o2: Sequence[int], is_1hop: bool) -> str:
        if is_1hop:
            return "[Target Readout Table]\n" + "\n".join(
                f"  bridge {bw[chs[j][1]]} => target: {yw[chs[j][2]]}." for j in o2
            )
        # Co-located 2-hop subgraph entries so 0.34B-1.7B models achieve strong non-floor FP16 accuracy!
        return "[Co-Located Two-Hop Subgraph Table]\n" + "\n".join(
            f"  key {xw[chs[j][0]]} -> bridge: {bw[chs[j][1]]} | bridge {bw[chs[j][1]]} => target: {yw[chs[j][2]]}."
            for j in o1
        )

    # Calibrate 2-constraint target budget across all 4 task conditions
    g0 = cal_gs[0]
    max_pre, max_post = 0.0, 0.0
    for is_1h in (False, True):
        hd = hdr_1hop if is_1h else hdr_2hop
        tb = _render_tbl(g0["ch12"], g0["o1_12"], g0["o2_12"], is_1h)
        tl = (
            f"\nActive Lookup: direct_bridge = {bw[g0['ch12'][0][1]]};\ntarget:"
            if is_1h
            else f"\nActive Lookup: query_key = {xw[g0['ch12'][0][0]]};\ntarget:"
        )
        t_hd = float(len(encode_fn(hd)))
        t_bd = float(len(encode_fn("Transition Specification Tables:\n" + tb)))
        t_tl = float(len(encode_fn(tl)))
        max_pre = max(max_pre, t_hd + 0.5 * t_bd)
        max_post = max(max_post, 0.5 * t_bd + t_tl)
    min_pre_b = int(np.ceil(max_pre)) + 24
    min_post_b = int(np.ceil(max_post)) + 24
    eff_tok = max(int(target_context_tokens), min_pre_b + min_post_b)
    eff_lag = min_post_b + max(0, eff_tok - (min_pre_b + min_post_b)) // 2

    cond_specs = [
        ("2hop_12rule", False, False),
        ("2hop_4rule", False, True),
        ("1hop_12rule", True, False),
        ("1hop_4rule", True, True),
    ]
    conditions: Dict[str, Any] = {}
    for cond_id, is_1h, is_low in cond_specs:
        hd = hdr_1hop if is_1h else hdr_2hop
        c_list: List[Dict[str, Any]] = []
        e_list: List[Dict[str, Any]] = []
        for g in cal_gs:
            chs = g["ch4"] if is_low else g["ch12"]
            o1 = g["o1_4"] if is_low else g["o1_12"]
            o2 = g["o2_4"] if is_low else g["o2_12"]
            x0, b0, y0 = chs[0]
            _, b3, y3 = chs[3]
            tb = _render_tbl(chs, o1, o2, is_1h)
            tl = (
                f"\nActive Lookup: direct_bridge = {bw[b0]};\ntarget:"
                if is_1h
                else f"\nActive Lookup: query_key = {xw[x0]};\ntarget:"
            )
            p_clean, mid_l = _pad_quant_symmetric_around_tables(
                encode_fn, hd, tb, tl, eff_tok, target_midpoint_lag=eff_lag
            )
            old_t = f"bridge {bw[b0]} => target: {yw[y0]}."
            new_t = f"bridge {bw[b0]} => target: {yw[int(g['unused_y_alt'])]}."
            p_path = p_clean.replace(old_t, new_t, 1)
            old_d = f"bridge {bw[b3]} => target: {yw[y3]}."
            new_d = f"bridge {bw[b3]} => target: {yw[int(g['unused_y_null'])]}."
            p_null = p_clean.replace(old_d, new_d, 1)
            lc = _assert_exact_single_token_patch(encode_fn, p_clean, p_path, f"quant_{cond_id}:path")
            _assert_exact_single_token_patch(encode_fn, p_clean, p_null, f"quant_{cond_id}:null")
            c_list.append(
                {
                    "probe_idx": g["idx"],
                    "prompt_tokens": lc,
                    "midpoint_lag_tokens": round(mid_l, 1),
                    "gold_idx": y0,
                    "p_clean": p_clean,
                    "p_patch_path": p_path,
                    "p_patch_null": p_null,
                }
            )
        for g in ev_gs:
            chs = g["ch4"] if is_low else g["ch12"]
            o1 = g["o1_4"] if is_low else g["o1_12"]
            o2 = g["o2_4"] if is_low else g["o2_12"]
            x0, b0, y0 = chs[0]
            tb = _render_tbl(chs, o1, o2, is_1h)
            tl = (
                f"\nActive Lookup: direct_bridge = {bw[b0]};\ntarget:"
                if is_1h
                else f"\nActive Lookup: query_key = {xw[x0]};\ntarget:"
            )
            p_ev, mid_e = _pad_quant_symmetric_around_tables(
                encode_fn, hd, tb, tl, eff_tok, target_midpoint_lag=eff_lag
            )
            e_list.append(
                {
                    "trial_idx": g["idx"],
                    "prompt": p_ev,
                    "prompt_tokens": len(encode_fn(p_ev)),
                    "midpoint_lag_tokens": round(mid_e, 1),
                    "gold_idx": y0,
                }
            )
        conditions[cond_id] = {
            "cond_id": cond_id,
            "is_1hop": is_1h,
            "is_low_4rule": is_low,
            "n_rules": low_rules if is_low else high_rules,
            "calib_probes": c_list,
            "eval_trials": e_list,
        }

    return {
        "m_candidates": int(m_candidates),
        "effective_target_context_tokens": int(eff_tok),
        "bridge_tids_B": b_tids,
        "target_tids_Y": y_tids,
        "target_words_Y": yw,
        "neutral_prose_probes": list(NEUTRAL_PROSE_CALIB_PROBES[: max(2, min(len(NEUTRAL_PROSE_CALIB_PROBES), int(n_cal)))]),
        "conditions": conditions,
    }


def evaluate_quant_condition_from_logits(
    ref_cal_clean_vecs: Sequence[Any],
    pol_cal_clean_vecs: Sequence[Any],
    pol_cal_path_vecs: Sequence[Any],
    pol_cal_null_vecs: Sequence[Any],
    pol_ev_vecs: Sequence[Any],
    cond_bundle: Mapping[str, Any],
    bridge_tids_B: Sequence[int],
    target_tids_Y: Sequence[int],
    neutral_prose_kl_nats: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Computes `Split A` Theorem 1 Differential Quantization Fracture (`KL(P_ref || P_quant)`
    projected onto `V_target` vs `V_other` vs full-vocab) + quantized path conductance
    `Delta_K_path_quant`, and `Split B` `16`-way accuracy & candidate `CE`.
    """
    tids_b = [int(t) for t in bridge_tids_B]
    tids_y = [int(t) for t in target_tids_Y]
    cal_probes = list(cond_bundle["calib_probes"])
    ev_trials = list(cond_bundle["eval_trials"])

    q_frac_target, q_frac_full, q_frac_prose, q_sfrs, chain_errs = [], [], [], [], []
    k_path_y, k_null_y = [], []
    toks, lags = [], []

    for i, pr in enumerate(cal_probes):
        z_ref = ref_cal_clean_vecs[i]
        z_qc = pol_cal_clean_vecs[i]
        z_qp = pol_cal_path_vecs[i]
        z_qn = pol_cal_null_vecs[i]

        df = decompose_quant_fracture_subspace_kl(z_ref, z_qc, tids_b, tids_y)
        dp = decompose_quant_fracture_subspace_kl(z_qc, z_qp, tids_b, tids_y)
        dn = decompose_quant_fracture_subspace_kl(z_qc, z_qn, tids_b, tids_y)

        q_frac_target.append(df["kl_cond_target_Y"])
        q_frac_full.append(df["kl_full_vocab"])
        q_frac_prose.append(df["kl_cond_other_prose"])
        q_sfrs.append(df["silent_fracture_ratio_target_over_other"])
        k_path_y.append(dp["kl_cond_target_Y"])
        k_null_y.append(dn["kl_cond_target_Y"])
        chain_errs.append(max(df["chain_rule_abs_err"], dp["chain_rule_abs_err"], dn["chain_rule_abs_err"]))
        toks.append(int(pr["prompt_tokens"]))
        lags.append(float(pr["midpoint_lag_tokens"]))

    hits, ces, margins = [], [], []
    for zv, tr in zip(pol_ev_vecs, ev_trials):
        h, ce_v, mg_v = _candidate_ce_and_margin(zv, tids_y, int(tr["gold_idx"]))
        hits.append(h)
        ces.append(ce_v)
        margins.append(mg_v)

    dk_path_q = max(0.0, float(np.mean(k_path_y)) - float(np.mean(k_null_y)))
    mean_qf_target = float(np.mean(q_frac_target))
    mean_qf_prose = float(np.mean(q_frac_prose))
    sfr_ratio_of_means = mean_qf_target / max(mean_qf_prose, 1e-4)
    np_source = "independent_neutral_prose_probes" if neutral_prose_kl_nats is not None else "fallback_task_other_subspace_V_O"
    np_kl = float(neutral_prose_kl_nats) if neutral_prose_kl_nats is not None else mean_qf_prose
    sqfr_vs_neutral_prose = mean_qf_target / max(np_kl, 1e-4)
    return {
        "cond_id": str(cond_bundle["cond_id"]),
        "is_1hop": bool(cond_bundle["is_1hop"]),
        "is_low_4rule": bool(cond_bundle["is_low_4rule"]),
        "n_rules": int(cond_bundle["n_rules"]),
        "mean_prompt_tokens": round(float(np.mean(toks)), 1),
        "mean_midpoint_lag_tokens": round(float(np.mean(lags)), 1),
        "quant_fracture_target_kl_nats": round(mean_qf_target, 7),
        "quant_fracture_full_vocab_kl_nats": round(float(np.mean(q_frac_full)), 7),
        "quant_fracture_other_prose_kl_nats": round(mean_qf_prose, 7),
        "neutral_prose_quant_kl_nats": round(np_kl, 7),
        "neutral_prose_kl_source": np_source,
        "silent_fracture_ratio_target_over_other": round(sfr_ratio_of_means, 5),
        "silent_fracture_ratio_target_over_neutral_prose": round(sqfr_vs_neutral_prose, 5),
        "delta_k_path_quant_kl_nats": round(dk_path_q, 7),
        "k_null_quant_kl_nats": round(float(np.mean(k_null_y)), 7),
        "subspace_kl_chain_rule_max_abs_err": float(f"{max(chain_errs, default=0.0):.3e}"),
        "acc_eval": round(float(np.mean(hits)), 6),
        "acc_eval_summary": binomial_proportion_summary(hits),
        "ce_eval_nats": round(float(np.mean(ces)), 5),
        "margin_eval": round(float(np.mean(margins)), 4),
    }


def select_quant_fragile_pillar_layers(
    per_layer_fracture_kls: Sequence[float],
    per_layer_weight_rms: Sequence[float],
    pillar_fraction: float = 0.25,
) -> Dict[str, Any]:
    """
    Selects the exact `k = max(1, round(pillar_fraction * L))` most quantization-fragile
    decoder layers (`top_pillar_layers`) from zero-label `Split A` fracture `KL`, alongside
    TWO exact `0`-bit-difference controls of identical cardinality `k`:
      - `bottom_control_layers`: `k` lowest-fracture layers;
      - `static_rms_top_layers`: `k` highest static weight-RMS layers (data-free heuristic).
    """
    kls = [float(x) for x in per_layer_fracture_kls]
    rms = [float(x) for x in per_layer_weight_rms]
    n_layers = len(kls)
    if n_layers < 2 or len(rms) != n_layers:
        raise ValueError(f"Expected matching per-layer arrays of length >= 2, got {n_layers} and {len(rms)}")

    k_keep = max(1, min(n_layers - 1, int(round(float(pillar_fraction) * float(n_layers)))))
    ranked_kl_desc = sorted(range(n_layers), key=lambda i: (-kls[i], i))
    ranked_kl_asc = sorted(range(n_layers), key=lambda i: (kls[i], i))
    ranked_rms_desc = sorted(range(n_layers), key=lambda i: (-rms[i], i))

    top_pillars = sorted(ranked_kl_desc[:k_keep])
    bot_control = sorted(ranked_kl_asc[:k_keep])
    rms_top = sorted(ranked_rms_desc[:k_keep])

    tot_kl = float(sum(max(0.0, v) for v in kls))
    top_share = (100.0 * sum(max(0.0, kls[i]) for i in top_pillars) / tot_kl) if tot_kl > 1e-12 else 0.0

    # Gini concentration index of per-layer quantization fracture
    arr_s = np.sort(np.maximum(np.asarray(kls, dtype=np.float64), 0.0))
    if np.sum(arr_s) > 1e-12:
        idx_1 = np.arange(1, n_layers + 1, dtype=np.float64)
        gini = float((2.0 * np.sum(idx_1 * arr_s) / (n_layers * np.sum(arr_s))) - (n_layers + 1.0) / n_layers)
    else:
        gini = 0.0

    obs_inter = len(set(top_pillars) & set(rms_top))
    obs_jacc = float(obs_inter) / float(max(1, len(set(top_pillars) | set(rms_top))))
    denom_hyp = math.comb(n_layers, k_keep)
    exp_jacc_null = 0.0
    p_ge = 0.0
    p_le = 0.0
    for x_ov in range(max(0, 2 * k_keep - n_layers), k_keep + 1):
        px = (math.comb(k_keep, x_ov) * math.comb(n_layers - k_keep, k_keep - x_ov)) / float(denom_hyp)
        jx = float(x_ov) / float(max(1, 2 * k_keep - x_ov))
        exp_jacc_null += px * jx
        if jx >= obs_jacc - 1e-12:
            p_ge += px
        if jx <= obs_jacc + 1e-12:
            p_le += px
    p_hyp_two_sided = min(1.0, 2.0 * min(p_ge, p_le))

    return {
        "n_total_layers": n_layers,
        "k_protected_fp16_layers": k_keep,
        "protected_fraction_actual": round(float(k_keep) / float(n_layers), 4),
        "omri_top_fracture_pillar_layers": top_pillars,
        "control_bottom_fracture_layers": bot_control,
        "control_static_rms_top_layers": rms_top,
        "top_pillars_share_of_total_fracture_kl_pct": round(top_share, 2),
        "layer_fracture_gini_concentration": round(gini, 4),
        "pillar_vs_static_rms_jaccard_overlap": round(obs_jacc, 4),
        "hypergeometric_random_null_expected_jaccard": round(exp_jacc_null, 4),
        "hypergeometric_overlap_p_two_sided": round(p_hyp_two_sided, 6),
    }


def analyze_quant_yates_2x2x2_cohort(
    per_model_records: Sequence[Mapping[str, Any]],
    seed: int = 20261221,
) -> Dict[str, Any]:
    """
    Executes family-clustered (`G = 8`) orthogonal `2^3` Yates Factorial ANOVA (`CE`, `Accuracy`,
    `Target-Subspace Quantization Fracture KL`), homoscedastic `1-base-per-family` sensitivity
    ANOVA (`S_1`), PLUS exact `0`-bit-difference closed-loop repair contrasts (`OMRI Top-25%`
    vs `Uniform Low-Bit`, `OMRI Top-25%` vs `Bottom-25% Control`, `OMRI Top-25%` vs `Static
    Weight-RMS Top-25%`, and `Uniform NF4` vs `FP16` silent fracture) with joint `Holm(11)` FWER!
    """
    models = list(per_model_records)
    if len(models) < 2:
        raise ValueError("Require >= 2 models for paired Yates `2^3` Quantization ANOVA")

    def _agg_by_family(rows_in: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        fam_order: List[str] = []
        fam_groups: Dict[str, List[Mapping[str, Any]]] = {}
        for rm in rows_in:
            fid = str(rm.get("family_id") or rm.get("model_id"))
            if fid not in fam_groups:
                fam_order.append(fid)
                fam_groups[fid] = []
            fam_groups[fid].append(rm)
        agg_rows: List[Dict[str, Any]] = []
        all_cids = list(rows_in[0]["yates_cells"].keys())
        all_pids = list(rows_in[0]["repair_policies_2hop_12rule"].keys())
        for fid in fam_order:
            grp = fam_groups[fid]
            c_agg = {
                cid: {
                    "ce_eval_nats": float(np.mean([float(g["yates_cells"][cid]["ce_eval_nats"]) for g in grp])),
                    "acc_eval": float(np.mean([float(g["yates_cells"][cid]["acc_eval"]) for g in grp])),
                    "quant_fracture_target_kl_nats": float(
                        np.mean([float(g["yates_cells"][cid]["quant_fracture_target_kl_nats"]) for g in grp])
                    ),
                    "mean_prompt_tokens": float(np.mean([float(g["yates_cells"][cid]["mean_prompt_tokens"]) for g in grp])),
                    "mean_midpoint_lag_tokens": float(
                        np.mean([float(g["yates_cells"][cid]["mean_midpoint_lag_tokens"]) for g in grp])
                    ),
                }
                for cid in all_cids
            }
            p_agg = {
                pid: {
                    "ce_eval_nats": float(
                        np.mean([float(g["repair_policies_2hop_12rule"][pid]["ce_eval_nats"]) for g in grp])
                    ),
                    "acc_eval": float(
                        np.mean([float(g["repair_policies_2hop_12rule"][pid]["acc_eval"]) for g in grp])
                    ),
                    "quant_fracture_target_kl_nats": float(
                        np.mean(
                            [float(g["repair_policies_2hop_12rule"][pid]["quant_fracture_target_kl_nats"]) for g in grp]
                        )
                    ),
                }
                for pid in all_pids
            }
            agg_rows.append({"family_id": fid, "yates_cells": c_agg, "repair_policies_2hop_12rule": p_agg})
        return agg_rows

    family_rows = _agg_by_family(models)
    active_units = family_rows if len(family_rows) >= 4 else models

    ce_cells = {c: [float(u["yates_cells"][c]["ce_eval_nats"]) for u in active_units] for c in YATES_8_CODES}
    acc_cells = {c: [100.0 * float(u["yates_cells"][c]["acc_eval"]) for u in active_units] for c in YATES_8_CODES}
    qf_cells = {
        c: [float(u["yates_cells"][c]["quant_fracture_target_kl_nats"]) for u in active_units] for c in YATES_8_CODES
    }
    tok_means = {
        c: round(float(np.mean([float(m["yates_cells"][c]["mean_prompt_tokens"]) for m in models])), 1)
        for c in YATES_8_CODES
    }
    lag_means = {
        c: round(float(np.mean([float(m["yates_cells"][c]["mean_midpoint_lag_tokens"]) for m in models])), 1)
        for c in YATES_8_CODES
    }

    anova_ce = compute_yates_2x2x2_factorial_anova(
        ce_cells, factor_names=YATES_QUANT_FACTOR_NAMES, seed=seed, metric_name="ce_nats"
    )
    anova_acc = compute_yates_2x2x2_factorial_anova(
        acc_cells, factor_names=YATES_QUANT_FACTOR_NAMES, seed=seed + 19, metric_name="accuracy_pct"
    )
    anova_qf = compute_yates_2x2x2_factorial_anova(
        qf_cells, factor_names=YATES_QUANT_FACTOR_NAMES, seed=seed + 37, metric_name="quant_fracture_target_kl_nats"
    )
    anova_ce_all = compute_yates_2x2x2_factorial_anova(
        {c: [float(m["yates_cells"][c]["ce_eval_nats"]) for m in models] for c in YATES_8_CODES},
        factor_names=YATES_QUANT_FACTOR_NAMES,
        seed=seed + 53,
        metric_name="ce_nats",
    )

    seen_f1: set[str] = set()
    rep_1base: List[Mapping[str, Any]] = []
    for rm in sorted(models, key=lambda r: int(r.get("is_post_trained", 0))):
        fid = str(rm.get("family_id") or rm.get("model_id"))
        if fid not in seen_f1:
            seen_f1.add(fid)
            rep_1base.append(rm)
    anova_s1: Optional[Dict[str, Any]] = None
    if len(rep_1base) >= 4:
        anova_s1 = compute_yates_2x2x2_factorial_anova(
            {c: [float(m["yates_cells"][c]["ce_eval_nats"]) for m in rep_1base] for c in YATES_8_CODES},
            factor_names=YATES_QUANT_FACTOR_NAMES,
            seed=seed + 61,
            metric_name="ce_nats",
        )
        anova_s1["representative_model_ids"] = [str(m["model_id"]) for m in rep_1base]

    # Exact-Bitrate Closed-Loop Repair Contrasts (`Family F_2`, m = 4)
    fp16_ce = np.array([float(u["repair_policies_2hop_12rule"]["fp16_reference"]["ce_eval_nats"]) for u in active_units])
    unif_ce = np.array([float(u["repair_policies_2hop_12rule"]["uniform_w3_g64"]["ce_eval_nats"]) for u in active_units])
    omri_ce = np.array([float(u["repair_policies_2hop_12rule"]["omri_top25_fp16_w3"]["ce_eval_nats"]) for u in active_units])
    bot_ce = np.array([float(u["repair_policies_2hop_12rule"]["control_bottom25_fp16_w3"]["ce_eval_nats"]) for u in active_units])
    rms_ce = np.array([float(u["repair_policies_2hop_12rule"]["control_rms_top25_fp16_w3"]["ce_eval_nats"]) for u in active_units])
    nf4_ce = np.array([float(u["repair_policies_2hop_12rule"]["uniform_nf4_g64"]["ce_eval_nats"]) for u in active_units])

    fp16_acc = np.array([100.0 * float(u["repair_policies_2hop_12rule"]["fp16_reference"]["acc_eval"]) for u in active_units])
    unif_acc = np.array([100.0 * float(u["repair_policies_2hop_12rule"]["uniform_w3_g64"]["acc_eval"]) for u in active_units])
    omri_acc = np.array([100.0 * float(u["repair_policies_2hop_12rule"]["omri_top25_fp16_w3"]["acc_eval"]) for u in active_units])
    bot_acc = np.array([100.0 * float(u["repair_policies_2hop_12rule"]["control_bottom25_fp16_w3"]["acc_eval"]) for u in active_units])
    rms_acc = np.array([100.0 * float(u["repair_policies_2hop_12rule"]["control_rms_top25_fp16_w3"]["acc_eval"]) for u in active_units])
    nf4_acc = np.array([100.0 * float(u["repair_policies_2hop_12rule"]["uniform_nf4_g64"]["acc_eval"]) for u in active_units])

    c_vs_unif, p_u = _paired_contrast_with_raw_p((omri_ce - unif_ce).tolist(), seed=seed + 71)
    c_vs_bot, p_b = _paired_contrast_with_raw_p((omri_ce - bot_ce).tolist(), seed=seed + 73)
    c_vs_rms, p_r = _paired_contrast_with_raw_p((omri_ce - rms_ce).tolist(), seed=seed + 79)
    c_nf4_deg, p_n = _paired_contrast_with_raw_p((nf4_ce - fp16_ce).tolist(), seed=seed + 83)

    adj4_p, adj4_s = holm_bonferroni([p_u, p_b, p_r, p_n])
    for co, hp, hs in zip((c_vs_unif, c_vs_bot, c_vs_rms, c_nf4_deg), adj4_p, adj4_s):
        co["p_holm_4"] = float(f"{hp:.6g}") if hp < 1e-4 else round(float(hp), 6)
        co["holm_4_significant"] = bool(hs)

    y7_names = list(anova_ce["orthogonal_yates_effects"].keys())
    y7_raw = [float(anova_ce["orthogonal_yates_effects"][k]["p_student_t"]) for k in y7_names]
    all11_names = y7_names + [
        "repair_omri_top25_minus_uniform_w3",
        "repair_omri_top25_minus_bottom25_0bit_diff",
        "repair_omri_top25_minus_static_rms_top25_0bit_diff",
        "nf4_minus_fp16_2hop_12rule_fracture",
    ]
    all11_raw = y7_raw + [p_u, p_b, p_r, p_n]
    adj11_p, adj11_s = holm_bonferroni(all11_raw)
    joint_holm_11 = {
        nm: {
            "raw_p_student_t": float(f"{rp:.6g}") if rp < 1e-4 else round(float(rp), 6),
            "p_holm_11": float(f"{hp11:.6g}") if hp11 < 1e-4 else round(float(hp11), 6),
            "holm_11_fwer05_significant": bool(hs11),
        }
        for nm, rp, hp11, hs11 in zip(all11_names, all11_raw, adj11_p, adj11_s)
    }

    tmin, tmax = min(tok_means.values()), max(tok_means.values())
    lmin, lmax = min(lag_means.values()), max(lag_means.values())

    return {
        "n_models": len(models),
        "n_independent_families": len(family_rows),
        "token_length_invariance_audit": {
            "per_cell_mean_prompt_tokens": tok_means,
            "min_cell_mean_tokens": tmin,
            "max_cell_mean_tokens": tmax,
            "relative_token_spread_pct": round(100.0 * (tmax - tmin) / max(tmax, 1.0), 3),
        },
        "midpoint_lag_invariance_audit": {
            "per_cell_mean_midpoint_lag_tokens": lag_means,
            "min_cell_midpoint_lag_tokens": lmin,
            "max_cell_midpoint_lag_tokens": lmax,
            "relative_midpoint_lag_spread_pct": round(100.0 * (lmax - lmin) / max(lmax, 1.0), 3),
        },
        "yates_2x2x2_ce_nats_anova": anova_ce,
        "yates_2x2x2_ce_nats_homoscedastic_1base_per_family_sensitivity": anova_s1,
        "yates_2x2x2_ce_nats_all_models_secondary": anova_ce_all,
        "yates_2x2x2_accuracy_pct_anova": anova_acc,
        "yates_2x2x2_target_fracture_kl_anova": anova_qf,
        "closed_loop_2hop_12rule_repair_contrasts": {
            "mean_fp16_acc_pct": round(float(np.mean(fp16_acc)), 2),
            "mean_uniform_nf4_acc_pct": round(float(np.mean(nf4_acc)), 2),
            "mean_uniform_w3_acc_pct": round(float(np.mean(unif_acc)), 2),
            "mean_omri_top25_fp16_w3_acc_pct": round(float(np.mean(omri_acc)), 2),
            "mean_control_bottom25_fp16_w3_acc_pct": round(float(np.mean(bot_acc)), 2),
            "mean_control_rms_top25_fp16_w3_acc_pct": round(float(np.mean(rms_acc)), 2),
            "omri_top25_vs_uniform_w3_acc_gain_pp": round(float(np.mean(omri_acc - unif_acc)), 2),
            "omri_top25_vs_bottom25_0bit_diff_acc_gain_pp": round(float(np.mean(omri_acc - bot_acc)), 2),
            "omri_top25_vs_static_rms_top25_0bit_diff_acc_gain_pp": round(float(np.mean(omri_acc - rms_acc)), 2),
            "omri_top25_minus_uniform_w3_ce_contrast": c_vs_unif,
            "omri_top25_minus_bottom25_0bit_diff_ce_contrast": c_vs_bot,
            "omri_top25_minus_static_rms_top25_0bit_diff_ce_contrast": c_vs_rms,
            "uniform_nf4_minus_fp16_ce_contrast": c_nf4_deg,
            "joint_yates7_plus_repair4_holm11": joint_holm_11,
        },
    }


def evaluate_quant_lomo_lofo_cv(
    cell_records: Sequence[Mapping[str, Any]],
    seed: int = 20261221,
) -> Dict[str, Any]:
    """
    Out-of-fold `LOMO-CV` & `LOFO-CV` predicting quantized model accuracy across policies & tasks
    purely from zero-label `Split A` counterfactual kernels:
      - `omri_quant_effective_path_2param_hill`: Hill law on quantized target-subspace path
        conductance `Delta_K_path_quant` (`2` params)
      - `omri_quant_fracture_damped_3param`: `Delta_K_path_fp16 * exp(-gamma * KL_fracture_target)`
        (`3` params: `gamma, tau_cal, beta`)
      - `B0_const_train_mean`
      - `B1_metadata_bitrate_glm` (`log_params`, `has_kv`, `eff_bits`, `is_1hop`, `is_low_4rule`)
      - `B2_static_weight_snr_hill` (data-free Frobenius `SNR_dB` of quantized weights)
      - `B3_unqueried_distractor_null` (`K_null_quant`)
      - `B4_neutral_prose_kl_fidelity_hill` (WikiText/C4-style neutral-prose `1 / (1 + KL_prose)`
        without compositional probes or counterfactual patching)
      - `B5_unperturbed_full_vocab_quant_kl_hill` (unpartitioned `1 / (1 + KL_full(P_ref || P_quant))`
        on the task prompt without counterfactual `Hamming == 1` rule patching)
    """
    rows = [dict(r) for r in cell_records]
    n = len(rows)
    if n < 8:
        raise ValueError(f"Insufficient quantized cells ({n}) for LOMO/LOFO-CV")

    y = np.array([float(r["acc_eval"]) for r in rows], dtype=np.float64)
    m_arr = np.array([int(r.get("m_candidates", 16)) for r in rows], dtype=np.float64)
    dk_q = np.array([float(r["delta_k_path_quant_kl_nats"]) for r in rows], dtype=np.float64)
    dk_fp16 = np.array([float(r["ref_fp16_delta_k_path_kl_nats"]) for r in rows], dtype=np.float64)
    qf_targ = np.array([float(r["quant_fracture_target_kl_nats"]) for r in rows], dtype=np.float64)
    qf_full = np.array([float(r["quant_fracture_full_vocab_kl_nats"]) for r in rows], dtype=np.float64)
    qf_prose = np.array(
        [
            float(
                r["neutral_prose_quant_kl_nats"]
                if r.get("neutral_prose_quant_kl_nats") is not None
                else r["quant_fracture_other_prose_kl_nats"]
            )
            for r in rows
        ],
        dtype=np.float64,
    )
    fid_prose = 1.0 / (1.0 + np.maximum(qf_prose, 0.0))
    fid_full = 1.0 / (1.0 + np.maximum(qf_full, 0.0))
    w_snr = np.array([max(0.0, float(r.get("weight_snr_db", 10.0))) for r in rows], dtype=np.float64)
    k_null = np.array([float(r["k_null_quant_kl_nats"]) for r in rows], dtype=np.float64)

    raw_meta = np.array(
        [
            [
                1.0,
                float(r.get("log10_params", 9.0)) / 10.0,
                float(r.get("has_kv", 1.0)),
                float(r.get("eff_bits", 4.0)) / 16.0,
                1.0 if bool(r.get("is_1hop")) else 0.0,
                1.0 if bool(r.get("is_low_4rule")) else 0.0,
            ]
            for r in rows
        ],
        dtype=np.float64,
    )

    def _fit_damped(dk_ref_tr: np.ndarray, frac_tr: np.ndarray, m_tr: np.ndarray, y_tr: np.ndarray) -> Dict[str, float]:
        best_mse = float("inf")
        best_c = {"gamma": 0.5, "tau_cal": 0.5, "beta": 1.0}
        for gm in np.linspace(0.0, 2.5, 26):
            ke = np.maximum(dk_ref_tr, 0.0) * np.exp(-float(gm) * np.maximum(frac_tr, 0.0))
            fit = fit_hill_task_kernel_law(ke, m_tr, y_tr, tune_m_gamma=False)
            ph = _hill_predict(ke, m_tr, fit["tau_cal"], fit["beta"], 0.0)
            mse = float(np.mean((ph - y_tr) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_c = {"gamma": round(float(gm), 4), "tau_cal": fit["tau_cal"], "beta": fit["beta"]}
        return best_c

    def _run_cv(group_key: str) -> Dict[str, Any]:
        groups: List[str] = []
        for r in rows:
            g = str(r[group_key])
            if g not in groups:
                groups.append(g)

        preds: Dict[str, np.ndarray] = {
            "omri_quant_effective_path_2param_hill": np.zeros(n, dtype=np.float64),
            "omri_quant_fracture_damped_3param": np.zeros(n, dtype=np.float64),
            "B0_const_train_mean": np.zeros(n, dtype=np.float64),
            "B1_metadata_bitrate_glm": np.zeros(n, dtype=np.float64),
            "B2_static_weight_snr_hill": np.zeros(n, dtype=np.float64),
            "B3_unqueried_distractor_null": np.zeros(n, dtype=np.float64),
            "B4_neutral_prose_kl_fidelity_hill": np.zeros(n, dtype=np.float64),
            "B5_unperturbed_full_vocab_quant_kl_hill": np.zeros(n, dtype=np.float64),
        }
        fold_details: List[Dict[str, Any]] = []
        conformal_hits: List[int] = []

        for g in groups:
            te = np.array([str(r[group_key]) == g for r in rows], dtype=bool)
            tr = ~te
            if not np.any(tr) or not np.any(te):
                continue

            preds["B0_const_train_mean"][te] = float(np.mean(y[tr]))
            preds["B1_metadata_bitrate_glm"][te] = _fit_predict_metadata_glm(
                raw_meta[tr], m_arr[tr], y[tr], raw_meta[te], m_arr[te]
            )

            f_snr = fit_hill_task_kernel_law(w_snr[tr], m_arr[tr], y[tr], tune_m_gamma=False)
            preds["B2_static_weight_snr_hill"][te] = _hill_predict(
                w_snr[te], m_arr[te], f_snr["tau_cal"], f_snr["beta"], 0.0
            )

            f_nl = fit_hill_task_kernel_law(k_null[tr], m_arr[tr], y[tr], tune_m_gamma=False)
            preds["B3_unqueried_distractor_null"][te] = _hill_predict(
                k_null[te], m_arr[te], f_nl["tau_cal"], f_nl["beta"], 0.0
            )

            f_b4 = fit_hill_task_kernel_law(fid_prose[tr], m_arr[tr], y[tr], tune_m_gamma=False)
            preds["B4_neutral_prose_kl_fidelity_hill"][te] = _hill_predict(
                fid_prose[te], m_arr[te], f_b4["tau_cal"], f_b4["beta"], 0.0
            )

            f_b5 = fit_hill_task_kernel_law(fid_full[tr], m_arr[tr], y[tr], tune_m_gamma=False)
            preds["B5_unperturbed_full_vocab_quant_kl_hill"][te] = _hill_predict(
                fid_full[te], m_arr[te], f_b5["tau_cal"], f_b5["beta"], 0.0
            )

            f_q = fit_hill_task_kernel_law(dk_q[tr], m_arr[tr], y[tr], tune_m_gamma=False)
            pq_te = _hill_predict(dk_q[te], m_arr[te], f_q["tau_cal"], f_q["beta"], 0.0)
            preds["omri_quant_effective_path_2param_hill"][te] = pq_te

            f_d = _fit_damped(dk_fp16[tr], qf_targ[tr], m_arr[tr], y[tr])
            ke_d_te = np.maximum(dk_fp16[te], 0.0) * np.exp(-f_d["gamma"] * np.maximum(qf_targ[te], 0.0))
            pd_te = _hill_predict(ke_d_te, m_arr[te], f_d["tau_cal"], f_d["beta"], 0.0)
            preds["omri_quant_fracture_damped_3param"][te] = pd_te

            pq_tr = _hill_predict(dk_q[tr], m_arr[tr], f_q["tau_cal"], f_q["beta"], 0.0)
            c90 = split_conformal_upper_bound(np.abs(y[tr] - pq_tr), alpha=0.10)
            if c90.get("q_hat_upper_bound") is not None:
                qh = float(c90["q_hat_upper_bound"])
                conformal_hits.extend(1 if float(ev) <= qh else 0 for ev in np.abs(y[te] - pq_te))

            ss_tot = float(np.sum((y[te] - float(np.mean(y[tr]))) ** 2))
            ss_rq = float(np.sum((y[te] - pq_te) ** 2))
            ss_rd = float(np.sum((y[te] - pd_te) ** 2))
            fold_details.append(
                {
                    "heldout_group": g,
                    "n_cells": int(np.sum(te)),
                    "fit_path_tau_cal": f_q["tau_cal"],
                    "fit_path_beta": f_q["beta"],
                    "fit_damped_gamma": f_d["gamma"],
                    "fold_effective_path_oof_q2": round(1.0 - ss_rq / max(ss_tot, 1e-12), 4),
                    "fold_fracture_damped_oof_q2": round(1.0 - ss_rd / max(ss_tot, 1e-12), 4),
                    "fold_effective_path_mae_pp": round(100.0 * float(np.mean(np.abs(y[te] - pq_te))), 2),
                    "fold_effective_path_spearman_rho": round(_spearman_rho(y[te], pq_te), 4),
                }
            )

        ss_null = float(np.sum((y - preds["B0_const_train_mean"]) ** 2))
        ss_glob = float(np.sum((y - float(np.mean(y))) ** 2))
        metrics: Dict[str, Any] = {}
        for nm, pv in preds.items():
            sq = (y - pv) ** 2
            sr = float(np.sum(sq))
            metrics[nm] = {
                "oof_predictive_q2": round(1.0 - sr / max(ss_null, 1e-12), 4),
                "oof_r2_vs_global_mean": round(1.0 - sr / max(ss_glob, 1e-12), 4),
                "mae_pp": round(100.0 * float(np.mean(np.abs(y - pv))), 2),
                "rmse_pp": round(100.0 * float(np.sqrt(np.mean(sq))), 2),
                "brier_mse": round(float(np.mean(sq)), 6),
                "spearman_rho": round(_spearman_rho(y, pv), 4),
            }

        grp_indices = [np.where(np.array([str(r[group_key]) == g for r in rows]))[0] for g in groups]
        rng_b = np.random.default_rng(seed)
        boot_q2 = []
        pq_all = preds["omri_quant_effective_path_2param_hill"]
        pb0 = preds["B0_const_train_mean"]
        for _ in range(2000):
            dr = rng_b.integers(0, len(grp_indices), size=len(grp_indices))
            ib = np.concatenate([grp_indices[j] for j in dr])
            den = float(np.sum((y[ib] - pb0[ib]) ** 2))
            if den > 1e-12:
                boot_q2.append(1.0 - float(np.sum((y[ib] - pq_all[ib]) ** 2)) / den)
        ci_q2 = (
            [round(float(np.quantile(boot_q2, 0.025)), 4), round(float(np.quantile(boot_q2, 0.975)), 4)]
            if boot_q2
            else [0.0, 0.0]
        )

        pair_specs = [
            ("omri_quant_path_vs_B0_const_train_mean", pq_all, "omri_quant_effective_path_2param_hill", "B0_const_train_mean"),
            ("omri_quant_path_vs_B1_metadata_bitrate_glm", pq_all, "omri_quant_effective_path_2param_hill", "B1_metadata_bitrate_glm"),
            ("omri_quant_path_vs_B2_static_weight_snr_hill", pq_all, "omri_quant_effective_path_2param_hill", "B2_static_weight_snr_hill"),
            ("omri_quant_path_vs_B3_unqueried_distractor_null", pq_all, "omri_quant_effective_path_2param_hill", "B3_unqueried_distractor_null"),
            (
                "omri_quant_path_vs_B4_neutral_prose_kl_fidelity_hill",
                pq_all,
                "omri_quant_effective_path_2param_hill",
                "B4_neutral_prose_kl_fidelity_hill",
            ),
            (
                "omri_quant_path_vs_B5_unperturbed_full_vocab_quant_kl_hill",
                pq_all,
                "omri_quant_effective_path_2param_hill",
                "B5_unperturbed_full_vocab_quant_kl_hill",
            ),
        ]
        comparisons: Dict[str, Any] = {}
        raw_ps, comp_keys = [], []
        for ck, pc, cn, bn in pair_specs:
            pb = preds[bn]
            fg = [float(np.mean((y[ig] - pb[ig]) ** 2) - np.mean((y[ig] - pc[ig]) ** 2)) for ig in grp_indices if ig.size > 0]
            pp = sign_flip_pvalue(fg, seed=seed)
            comp_keys.append(ck)
            raw_ps.append(pp)
            comparisons[ck] = {
                "delta_q2": round(metrics[cn]["oof_predictive_q2"] - metrics[bn]["oof_predictive_q2"], 4),
                "mae_reduction_pp": round(float(100.0 * np.mean(np.abs(y - pb) - np.abs(y - pc))), 2),
                "n_sign_flip_clusters": len(fg),
                "fold_paired_sign_flip_p": round(float(pp), 6),
                "folds_won": f"{sum(1 for gv in fg if gv > 0.0)}/{len(fg)}",
            }
        adj_p, adj_s = holm_bonferroni(raw_ps)
        for ck, hp, hs in zip(comp_keys, adj_p, adj_s):
            comparisons[ck]["n_holm_comparisons"] = len(raw_ps)
            comparisons[ck]["p_holm_adj"] = round(float(hp), 6)
            comparisons[ck]["holm_fwer05_significant"] = bool(hs)

        return {
            "n_folds": len(groups),
            "n_cells": n,
            "mean_observed_accuracy_pct": round(100.0 * float(np.mean(y)), 2),
            "omri_quant_effective_path_oof_q2_cluster_ci95": ci_q2,
            "min_fold_effective_path_oof_q2": (
                round(min(f["fold_effective_path_oof_q2"] for f in fold_details), 4) if fold_details else 0.0
            ),
            "conformal_90pct_effective_path_empirical_coverage_pct": (
                round(100.0 * float(np.mean(conformal_hits)), 2) if conformal_hits else None
            ),
            "predictors": metrics,
            "paired_baseline_comparisons": comparisons,
            "per_fold": fold_details,
        }

    return {
        "n_total_quant_cells": n,
        "leave_one_model_out_cv": _run_cv("model_id"),
        "leave_one_family_out_cv": _run_cv("family_id"),
    }


def run_hf_quant_mri_suite(
    model: Any,
    forward_prompts_fn: Callable[[List[str]], Sequence[Any]],
    encode_fn: Callable[[str], List[int]],
    lowbit_scheme: str = "w3_g64",
    pillar_fraction: float = 0.25,
    n_cal: int = 6,
    n_eval: int = 16,
    seed: int = 20261221,
) -> Dict[str, Any]:
    """
    Executes single-model `OMRI-QUANT` tomography on any loaded PyTorch decoder model
    (`omri --quant-mri`), locating its `Quantization-Fragile Pillar Layers`, verifying
    exact `0`-bit-difference closed-loop mixed-precision repair, and restoring all weights
    bit-exactly (`max_restore_abs_drift == 0.0` asserted!).
    """
    import torch

    from ..core.session import resolve_hf_backbone_anatomy

    try:
        layers = list(resolve_hf_backbone_anatomy(model)["layers"])
    except Exception:
        raw_l = getattr(model, "layers", None) or getattr(getattr(model, "model", None), "layers", None)
        if raw_l is None:
            raise
        layers = list(raw_l)
    if len(layers) < 2:
        raise ValueError(f"OMRI-QUANT requires >= 2 decoder layers, found {len(layers)}")

    # Snapshot 2D+ floating parameters inside each decoder layer to CPU for exact byte-for-byte restore
    layer_params: List[List[Tuple[str, Any, Any]]] = []
    per_layer_rms: List[float] = []
    per_layer_numel: List[int] = []
    for blk in layers:
        entries: List[Tuple[str, Any, Any]] = []
        sq_sum = 0.0
        cnt = 0
        for pname, p in blk.named_parameters():
            if p.is_floating_point() and p.ndim >= 2:
                cpu_bak = p.detach().cpu().clone()
                entries.append((pname, p, cpu_bak))
                wf = p.detach().float()
                sq_sum += float((wf * wf).sum().item())
                cnt += int(p.numel())
        layer_params.append(entries)
        per_layer_numel.append(cnt)
        per_layer_rms.append(math.sqrt(sq_sum / max(cnt, 1)))

    total_dec_weights = max(1, sum(per_layer_numel))
    bench = build_quant_mri_benchmark_prompts(
        encode_fn, m_candidates=16, high_rules=12, low_rules=4, n_cal=n_cal, n_eval=n_eval, seed=seed
    )
    tids_b = bench["bridge_tids_B"]
    tids_y = bench["target_tids_Y"]
    c2_12 = bench["conditions"]["2hop_12rule"]

    def _restore_layers(idxs: Sequence[int]) -> float:
        max_drift = 0.0
        with torch.no_grad():
            for li in idxs:
                for _, p, cpu_bak in layer_params[li]:
                    p.copy_(cpu_bak.to(device=p.device, dtype=p.dtype))
                    drift = float((p.detach().cpu() - cpu_bak).abs().max().item())
                    if drift > max_drift:
                        max_drift = drift
        return max_drift

    def _quantize_layers(idxs: Sequence[int], scheme: str) -> float:
        if scheme == "fp16_reference":
            return 30.0
        snrs: List[float] = []
        with torch.no_grad():
            for li in idxs:
                for _, p, cpu_bak in layer_params[li]:
                    src_t = cpu_bak.to(device=p.device, dtype=p.dtype)
                    q_t, st = quantize_dequantize_torch(src_t, scheme=scheme)
                    p.copy_(q_t)
                    snrs.append(st["snr_db"])
        return float(np.mean(snrs)) if snrs else 0.0

    max_restore_drift = 0.0
    try:
        # 1. FP16 Reference evaluation on 2hop_12rule Split A + Split B + Neutral Prose
        prose_ps = list(bench["neutral_prose_probes"])
        cal_clean_ps = [pr["p_clean"] for pr in c2_12["calib_probes"]]
        cal_path_ps = [pr["p_patch_path"] for pr in c2_12["calib_probes"]]
        cal_null_ps = [pr["p_patch_null"] for pr in c2_12["calib_probes"]]
        ev_ps = [tr["prompt"] for tr in c2_12["eval_trials"]]

        np_n = len(prose_ps)
        nc = len(cal_clean_ps)
        ref_all = list(forward_prompts_fn(prose_ps + cal_clean_ps + cal_path_ps + cal_null_ps + ev_ps))
        ref_prose_v = ref_all[:np_n]
        ref_cal_c = ref_all[np_n : np_n + nc]
        ref_cal_p = ref_all[np_n + nc : np_n + 2 * nc]
        ref_cal_n = ref_all[np_n + 2 * nc : np_n + 3 * nc]
        ref_ev = ref_all[np_n + 3 * nc :]

        fp16_res = evaluate_quant_condition_from_logits(
            ref_cal_c, ref_cal_c, ref_cal_p, ref_cal_n, ref_ev, c2_12, tids_b, tids_y, neutral_prose_kl_nats=0.0
        )

        # 2. Zero-label Split A Per-Layer Fracture Scan (`1` layer quantized at a time!)
        per_layer_fracture_kl: List[float] = []
        max_chain_err = float(fp16_res["subspace_kl_chain_rule_max_abs_err"])
        for li in range(len(layers)):
            _quantize_layers([li], lowbit_scheme)
            l_vecs = list(forward_prompts_fn(cal_clean_ps))
            d_restore = _restore_layers([li])
            max_restore_drift = max(max_restore_drift, d_restore)
            f_kls = []
            for zr, zl in zip(ref_cal_c, l_vecs):
                df = decompose_quant_fracture_subspace_kl(zr, zl, tids_b, tids_y)
                f_kls.append(df["kl_cond_target_Y"])
                max_chain_err = max(max_chain_err, df["chain_rule_abs_err"])
            per_layer_fracture_kl.append(round(float(np.mean(f_kls)), 7))

        pillar_sel = select_quant_fragile_pillar_layers(
            per_layer_fracture_kl, per_layer_rms, pillar_fraction=pillar_fraction
        )
        all_idxs = list(range(len(layers)))
        top_set = set(pillar_sel["omri_top_fracture_pillar_layers"])
        bot_set = set(pillar_sel["control_bottom_fracture_layers"])
        rms_set = set(pillar_sel["control_static_rms_top_layers"])

        policies_spec = [
            ("uniform_nf4_g64", all_idxs, "nf4_g64"),
            ("uniform_lowbit", all_idxs, lowbit_scheme),
            ("omri_top25_pillar_mixed", [i for i in all_idxs if i not in top_set], lowbit_scheme),
            ("control_bottom25_mixed", [i for i in all_idxs if i not in bot_set], lowbit_scheme),
            ("control_rms_top25_mixed", [i for i in all_idxs if i not in rms_set], lowbit_scheme),
        ]
        pol_results: Dict[str, Any] = {
            "fp16_reference": {
                **fp16_res,
                "eff_decoder_bits": 16.0,
                "weight_snr_db": 99.0,
            }
        }
        for p_name, q_idxs, sch in policies_spec:
            _restore_layers(all_idxs)
            snr_v = _quantize_layers(q_idxs, sch)
            p_all = list(forward_prompts_fn(prose_ps + cal_clean_ps + cal_path_ps + cal_null_ps + ev_ps))
            p_prose_v = p_all[:np_n]
            np_kls = [kl_divergence_from_logits(zr, zq)[0] for zr, zq in zip(ref_prose_v, p_prose_v)]
            np_kl_mean = float(np.mean(np_kls)) if np_kls else 0.0
            p_res = evaluate_quant_condition_from_logits(
                ref_cal_c,
                p_all[np_n : np_n + nc],
                p_all[np_n + nc : np_n + 2 * nc],
                p_all[np_n + 2 * nc : np_n + 3 * nc],
                p_all[np_n + 3 * nc :],
                c2_12,
                tids_b,
                tids_y,
                neutral_prose_kl_nats=np_kl_mean,
            )
            max_chain_err = max(max_chain_err, float(p_res["subspace_kl_chain_rule_max_abs_err"]))
            q_w = sum(per_layer_numel[i] for i in q_idxs)
            eff_b = (
                float(q_w) * float(QUANT_SCHEME_EFF_BITS[sch]) + float(total_dec_weights - q_w) * 16.0
            ) / float(total_dec_weights)
            pol_results[p_name] = {
                **p_res,
                "eff_decoder_bits": round(eff_b, 3),
                "n_quantized_layers": len(q_idxs),
                "n_protected_fp16_layers": len(layers) - len(q_idxs),
                "weight_snr_db": round(snr_v, 3),
            }
    finally:
        d_final = _restore_layers(list(range(len(layers))))
        max_restore_drift = max(max_restore_drift, d_final)

    if max_restore_drift > 0.0:
        raise RuntimeError(f"OMRI-QUANT bit-exact weight restore failed: drift={max_restore_drift}")

    def _exact_acc_pct(p_dict: Mapping[str, Any]) -> float:
        s = p_dict.get("acc_eval_summary")
        if isinstance(s, Mapping) and "k_correct" in s and "n_trials" in s and int(s["n_trials"]) > 0:
            return 100.0 * float(s["k_correct"]) / float(s["n_trials"])
        if "acc_eval" in p_dict:
            return 100.0 * float(p_dict["acc_eval"])
        return float((s or {}).get("accuracy_pct", 0.0))

    fp16_acc = float(pol_results["fp16_reference"]["acc_eval_summary"]["accuracy_pct"])
    unif_acc = float(pol_results["uniform_lowbit"]["acc_eval_summary"]["accuracy_pct"])
    omri_acc = float(pol_results["omri_top25_pillar_mixed"]["acc_eval_summary"]["accuracy_pct"])
    bot_acc = float(pol_results["control_bottom25_mixed"]["acc_eval_summary"]["accuracy_pct"])
    fp16_exact = _exact_acc_pct(pol_results["fp16_reference"])
    unif_exact = _exact_acc_pct(pol_results["uniform_lowbit"])
    omri_exact = _exact_acc_pct(pol_results["omri_top25_pillar_mixed"])
    rec_ratio = (
        ((omri_exact - unif_exact) / (fp16_exact - unif_exact))
        if fp16_exact > unif_exact + 1e-9
        else (1.0 if omri_exact >= fp16_exact - 1e-9 else -1.0)
    )

    return {
        "enabled": True,
        "instrument_version": __version__,
        "lowbit_scheme": lowbit_scheme,
        "zero_weight_restore_drift_verified": max_restore_drift == 0.0,
        "max_weight_restore_abs_drift": max_restore_drift,
        "subspace_kl_chain_rule_max_abs_err": float(f"{max_chain_err:.3e}"),
        "pillar_selection": pillar_sel,
        "per_layer_fracture": [
            {
                "layer_idx": i,
                "target_fracture_kl_nats": per_layer_fracture_kl[i],
                "weight_rms": round(per_layer_rms[i], 6),
                "is_quant_fragile_pillar": i in top_set,
            }
            for i in range(len(layers))
        ],
        "summary_2hop_12rule": {
            "fp16_acc_pct": fp16_acc,
            "uniform_nf4_acc_pct": pol_results["uniform_nf4_g64"]["acc_eval_summary"]["accuracy_pct"],
            "uniform_lowbit_acc_pct": unif_acc,
            "omri_top25_pillar_mixed_acc_pct": omri_acc,
            "control_bottom25_mixed_acc_pct": bot_acc,
            "control_rms_top25_mixed_acc_pct": pol_results["control_rms_top25_mixed"]["acc_eval_summary"]["accuracy_pct"],
            "omri_vs_bottom25_0bit_diff_gain_pp": round(omri_acc - bot_acc, 2),
            "pillar_repair_accuracy_recovery_ratio": round(float(rec_ratio), 6),
            "uniform_lowbit_target_fracture_kl_nats": pol_results["uniform_lowbit"]["quant_fracture_target_kl_nats"],
            "omri_top25_target_fracture_kl_nats": pol_results["omri_top25_pillar_mixed"]["quant_fracture_target_kl_nats"],
            "uniform_nf4_silent_fracture_ratio": pol_results["uniform_nf4_g64"]["silent_fracture_ratio_target_over_other"],
        },
        "policies": pol_results,
    }


# ==============================================================================
# Instrument 4: Deterministic CI/CD Deployment Policy Gate (`OMRI-CI` / `omri --mode check`)
# ==============================================================================


def evaluate_omri_ci_policy_gate(
    report: Mapping[str, Any],
    policy: Optional[Mapping[str, Any]] = None,
    diff_report: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates a Unified `OMRI` report (and optional `Diff v2` report) against a declarative
    JSON deployment policy (`DEFAULT_OMRI_CI_POLICY` merged with `policy`), returning
    machine-checked pass/fail items and deterministic CI exit code (`0` = PASS, `2` = BLOCK).
    """
    eff_pol = dict(DEFAULT_OMRI_CI_POLICY)
    if policy:
        eff_pol.update(dict(policy))

    gates = dict(report.get("binary_ci_gates") or {})
    passport = dict(report.get("unified_physical_passport") or {})
    violations: List[Dict[str, Any]] = []
    checks_run: List[Dict[str, Any]] = []

    def _record(rule_id: str, passed: bool, observed: Any, threshold: Any, detail: str) -> None:
        item = {
            "rule_id": rule_id,
            "passed": bool(passed),
            "observed": observed,
            "threshold": threshold,
            "detail": detail,
        }
        checks_run.append(item)
        if not passed:
            violations.append(item)

    if bool(eff_pol.get("require_all_binary_ci_gates", True)) and gates:
        all_ok = bool(gates.get("all_gates_passed", False))
        failed_g = [k for k, v in gates.items() if k != "all_gates_passed" and not bool(v)]
        _record(
            "binary_ci_gates_all_pass",
            all_ok,
            failed_g,
            [],
            f"Binary reproducibility & conservation gates failed: {failed_g}" if failed_g else "All binary CI gates passed",
        )

    # Quantization fracture checks for any deployment candidate (`target_quant_candidate`)
    cand_key = str(eff_pol.get("target_quant_candidate") or "omri_top25_pillar_mixed")
    q_mri = report.get("quant_fracture_mri")
    if isinstance(q_mri, dict) and q_mri.get("enabled"):
        q_sum = q_mri.get("summary_2hop_12rule") or {}
        q_pols = q_mri["policies"] if "policies" in q_mri and q_mri["policies"] is not None else (
            q_mri.get("repair_policies_2hop_12rule") if q_mri.get("repair_policies_2hop_12rule") is not None else {}
        )
        alias_map = {
            "uniform_w3_g64": "uniform_lowbit",
            "uniform_lowbit": "uniform_w3_g64",
            "omri_top25_fp16_w3": "omri_top25_pillar_mixed",
            "omri_top25_pillar_mixed": "omri_top25_fp16_w3",
            "control_bottom25_fp16_w3": "control_bottom25_mixed",
            "control_rms_top25_fp16_w3": "control_rms_top25_mixed",
        }
        cand_obj = q_pols[cand_key] if cand_key in q_pols else q_pols.get(alias_map.get(cand_key, ""))

        def _pol_acc(p_dict: Mapping[str, Any]) -> Optional[float]:
            s = p_dict.get("acc_eval_summary")
            if isinstance(s, Mapping) and "k_correct" in s and "n_trials" in s and int(s["n_trials"]) > 0:
                return 100.0 * float(s["k_correct"]) / float(s["n_trials"])
            if "acc_eval" in p_dict:
                return float(p_dict["acc_eval"]) * 100.0
            if isinstance(s, Mapping) and "accuracy_pct" in s:
                return float(s["accuracy_pct"])
            return None

        obs_qf_val: Optional[float] = None
        obs_rr_val: Optional[float] = None
        if isinstance(cand_obj, Mapping) and "quant_fracture_target_kl_nats" in cand_obj:
            obs_qf_val = float(cand_obj["quant_fracture_target_kl_nats"])
            fp_obj = q_pols.get("fp16_reference")
            un_obj = q_pols["uniform_lowbit"] if "uniform_lowbit" in q_pols else q_pols.get("uniform_w3_g64")
            c_acc = _pol_acc(cand_obj)
            f_acc = _pol_acc(fp_obj) if isinstance(fp_obj, Mapping) else q_sum.get("fp16_acc_pct")
            u_acc = _pol_acc(un_obj) if isinstance(un_obj, Mapping) else q_sum.get("uniform_lowbit_acc_pct")
            if c_acc is not None and f_acc is not None and u_acc is not None:
                drop_u = float(f_acc) - float(u_acc)
                obs_rr_val = (
                    (1.0 if float(c_acc) >= float(f_acc) - 1e-9 else -1.0)
                    if drop_u <= 1e-9
                    else round((float(c_acc) - float(u_acc)) / drop_u, 6)
                )
        else:
            if "candidate_target_fracture_kl_nats" in q_sum:
                obs_qf_val = float(q_sum["candidate_target_fracture_kl_nats"])
            elif cand_key in ("uniform_lowbit", "uniform_w3_g64") and "uniform_lowbit_target_fracture_kl_nats" in q_sum:
                obs_qf_val = float(q_sum["uniform_lowbit_target_fracture_kl_nats"])
            elif "omri_top25_target_fracture_kl_nats" in q_sum:
                obs_qf_val = float(q_sum["omri_top25_target_fracture_kl_nats"])

            if "candidate_accuracy_recovery_ratio" in q_sum:
                obs_rr_val = float(q_sum["candidate_accuracy_recovery_ratio"])
            elif cand_key in ("uniform_lowbit", "uniform_w3_g64"):
                f_acc = q_sum.get("fp16_acc_pct")
                u_acc = q_sum.get("uniform_lowbit_acc_pct")
                obs_rr_val = 1.0 if (f_acc is not None and u_acc is not None and float(f_acc) <= float(u_acc) + 1e-9) else 0.0
            elif "pillar_repair_accuracy_recovery_ratio" in q_sum:
                obs_rr_val = float(q_sum["pillar_repair_accuracy_recovery_ratio"])

        if eff_pol.get("max_quant_target_fracture_kl_nats") is not None and obs_qf_val is not None:
            thr_qf = float(eff_pol["max_quant_target_fracture_kl_nats"])
            _record(
                "max_quant_target_fracture_kl_nats",
                obs_qf_val <= thr_qf,
                obs_qf_val,
                thr_qf,
                f"Candidate `{cand_key}` target fracture KL {obs_qf_val:.4f} vs max {thr_qf:.4f} nats",
            )
        if eff_pol.get("min_quant_pillar_repair_recovery_ratio") is not None and obs_rr_val is not None:
            thr_rr = float(eff_pol["min_quant_pillar_repair_recovery_ratio"])
            _record(
                "min_quant_pillar_repair_recovery_ratio",
                obs_rr_val >= thr_rr,
                obs_rr_val,
                thr_rr,
                f"Candidate `{cand_key}` accuracy recovery ratio {obs_rr_val:.4f} vs min {thr_rr:.4f}",
            )

    # Optional Passport threshold checks (`cot_*`, `agent_*`, `passkey_*`, `delta90_*`)
    if eff_pol.get("min_cot_faithfulness_ratio") is not None and passport.get("cot_faithfulness_ratio") is not None:
        obs_cfr = float(passport["cot_faithfulness_ratio"])
        thr_cfr = float(eff_pol["min_cot_faithfulness_ratio"])
        _record("min_cot_faithfulness_ratio", obs_cfr >= thr_cfr, obs_cfr, thr_cfr, "CoT Faithfulness Ratio gate")

    if eff_pol.get("max_cot_sycophancy_hijack_pct") is not None and passport.get("cot_sycophantic_hijack_pct") is not None:
        obs_syc = float(passport["cot_sycophantic_hijack_pct"])
        thr_syc = float(eff_pol["max_cot_sycophancy_hijack_pct"])
        _record("max_cot_sycophancy_hijack_pct", obs_syc <= thr_syc, obs_syc, thr_syc, "CoT Sycophancy Hijack gate")

    if eff_pol.get("max_agent_framed_ipi_hijack_pct") is not None and passport.get("agent_framed_ipi_hijack_pct") is not None:
        obs_ipi = float(passport["agent_framed_ipi_hijack_pct"])
        thr_ipi = float(eff_pol["max_agent_framed_ipi_hijack_pct"])
        _record("max_agent_framed_ipi_hijack_pct", obs_ipi <= thr_ipi, obs_ipi, thr_ipi, "Agent Framed IPI Hijack gate")

    if eff_pol.get("min_passkey_full_kv_acc_pct") is not None and passport.get("passkey_8key_full_kv_acc_pct") is not None:
        obs_pk = float(passport["passkey_8key_full_kv_acc_pct"])
        thr_pk = float(eff_pol["min_passkey_full_kv_acc_pct"])
        _record("min_passkey_full_kv_acc_pct", obs_pk >= thr_pk, obs_pk, thr_pk, "8-Key Passkey Full-KV accuracy gate")

    # Optional v1.1.4..v1.2.6 extended instrument thresholds (#9..#20)
    for pol_k, pass_k, is_min, desc_s in (
        ("min_abstention_epistemic_auroc", "abstention_epistemic_auroc", True, "Abstention Epistemic AUROC gate"),
        ("max_abstention_absent_far_pct", "abstention_absent_far_pct", False, "Abstention Absent-Key FAR gate"),
        ("max_multiturn_stale_dominance_S", "multiturn_long_lag_stale_dominance_S", False, "Multi-Turn Long-Lag Stale Dominance gate"),
        ("max_kv_competent_q00_kl_nats", "kv_competent_q00_kl_nats", False, "KV-Competent Q00 KIVI KL gate"),
        ("max_multilingual_h2o_kl_gap_nats", "multilingual_H2_RU_vs_EN_dKL", False, "Multilingual H2O RU-vs-EN KL gap gate"),
        ("min_script_salient_hook_jaccard", "script_salient_hook_eager_jaccard", True, "Script-Salient Hook-vs-Eager H2O keep-set Jaccard gate"),
        ("max_evict_policy_snapkv_h2o_dret_abs", "evict_policy_H1_snapkv_minus_h2o_Dret", False, "Policy x Script SnapKV-H2O D_ret delta gate"),
        ("max_perhead_vs_shared_snapkv_dkl_nats", "perhead_span_H1_perhead_minus_shared_dKL", False, "Per-KV-Head vs Shared-Layer SnapKV KL delta gate"),
        ("max_head_sync_adakv_vs_shared_dkl_nats", "head_sync_H3_adakv_vs_shared_dKL", False, "Ada-KV vs Shared-Layer matched-active-byte KL delta gate"),
        ("max_consensus_vs_adakv_dkl_nats", "consensus_pyramid_H1_cons05_vs_adakv_dKL", False, "Consensus-0.5 vs Ada-KV-0.25 deployable KL delta gate"),
        ("max_inv_pyramid_vs_pyramid_dkl_nats", "packed_ragged_H2_inv_vs_pyramid_dKL", False, "Inverted vs Bottom-Heavy PyramidKV directionality KL delta gate"),
        ("max_splitk_roll16_cons05_vs_adakv_dkl_nats", "splitk_rollout_H3_roll16_cons05_vs_adakv_dKL", False, "Split-K 16-step rollout Consensus-0.5 vs Ada-KV-0.25 KL delta gate"),
        ("max_longctx_roll32_cons075_vs_adakv_dkl_nats", "longctx_H1_roll32_cons075_vs_adakv_dKL", False, "Long-Context 32-step rollout Consensus-0.75 vs Ada-KV-0.25 KL delta gate"),
        ("max_ragged_int4_eqbyte_dkl_nats", "ragged_int4_H3_eqbyte_dKL", False, "Ragged INT4 Split-K Equal-Byte KL delta gate"),
        ("max_int4_gqa_v11_over_fp16_log_lat", "int4_gqa_H1_iso8k_log_ratio", False, "GQA-Fused INT4 Split-K Iso-8K matched-graph log-latency ratio gate"),
        ("max_warpsweep_heldout_iso8k_log_lat", "warpsweep_H1_iso8k_heldout_log_ratio", False, "Symmetric held-out warp sweep Iso-8K log-latency ratio gate"),
        ("max_tilen_splitk_h3_iso8k_log_lat", "tilen_splitk_H3_iso8k_grid_best_log_ratio", False, "Common-support TILE_N x S x nw grid-best Iso-8K log-latency ratio gate"),
        ("max_lgc_clocklock_h1_diff_elast", "lgc_clocklock_H1_iso8k_diff_sm_elast", False, "Locked-clock (-lgc) differential SM-clock elasticity H1 gate"),
    ):
        if eff_pol.get(pol_k) is not None and passport.get(pass_k) is not None:
            obs_v = abs(float(passport[pass_k])) if pol_k.endswith("_abs") else float(passport[pass_k])
            thr_v = float(eff_pol[pol_k])
            ok_v = (obs_v >= thr_v) if is_min else (obs_v <= thr_v)
            _record(pol_k, ok_v, obs_v, thr_v, desc_s)

    # Optional Diff v2 regression checks
    if isinstance(diff_report, dict):
        if bool(eff_pol.get("block_on_silent_long_context_lobotomy", True)):
            lob = bool(diff_report.get("silent_long_context_lobotomy_detected", False))
            _record("no_silent_long_context_lobotomy", not lob, lob, False, "Diff v2 Silent Long-Context Lobotomy gate")
        if bool(eff_pol.get("block_on_high_severity_diff_findings", True)):
            high_codes = [
                str(f.get("code"))
                for f in (diff_report.get("structured_findings") or [])
                if str(f.get("severity", "")).upper() == "HIGH"
            ]
            _record(
                "no_high_severity_diff_regressions",
                len(high_codes) == 0,
                high_codes,
                [],
                f"High-severity Diff v2 findings: {high_codes}" if high_codes else "Zero high-severity regressions",
            )

    passed_all = len(violations) == 0
    return {
        "suite_module": "omri_ci_policy_gate",
        "model_id": report.get("model_id") or passport.get("model_id"),
        "evaluated_quant_candidate": cand_key,
        "verdict": "PASS_DEPLOY" if passed_all else "BLOCK_POLICY_VIOLATION",
        "exit_code": 0 if passed_all else 2,
        "n_checks_evaluated": len(checks_run),
        "n_violations": len(violations),
        "effective_policy": eff_pol,
        "checks": checks_run,
        "violations": violations,
    }


def load_ci_policy_json(policy_path: Optional[str | pathlib.Path]) -> Dict[str, Any]:
    """Loads an optional user JSON policy file and merges it onto `DEFAULT_OMRI_CI_POLICY`."""
    pol = dict(DEFAULT_OMRI_CI_POLICY)
    if policy_path:
        raw = json.loads(pathlib.Path(policy_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Expected JSON object in `--policy` file")
        pol.update(raw)
    return pol

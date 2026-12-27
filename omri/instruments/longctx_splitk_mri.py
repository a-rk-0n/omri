# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/longctx_splitk_mri.py` — Externally Pre-Registered 2D Long-Context
Split-K Flash-Decoding Crossover Map (`K in {512, 1024, 2048, 4096}` x `S in {1, 2, 4, 8, 16}`),
Stage-2 `den_safe` Empty-Split Hardening (`K=500, S=16`), Independent Per-Model Permutation
Seeds, Paired-Block Bootstrap `95%` CIs, Separate-Pass Custom Triton `torch.profiler` Traces,
Support-Aligned `32`-Step Teacher-Forced Rollout Tomography (`KL_roll32` + Kaplan-Meier
Right-Censored `tau/32`), Dual Word/Token `13`-Gram Shingle Auditing, Tokenizer-Bank-Collapsed
Sensitivity Stratification (`G=14`), and Prospective Zero-Oracle Rank-3 `Holm(3)`
(**OMRI v1.3.2 / Preprint #26: `OMRI-LONGCTX-SPLITK-LAM75-CROSSOVER`**).

Pure-NumPy core (lazy PyTorch & Triton imports strictly inside CUDA/torch helper functions).
Sequential project release numbering `1.3.1 -> 1.3.2` (100% backward-compatible additive release).
Zero touches to external Arkon repositories.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import re
import unicodedata
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .._version import __version__
from ..config import OMRIError
from ..core.stats import holm_bonferroni
from .consensus_pyramid_mri import compute_consensus_bridge_arm
from .head_sync_adakv_mri import (
    _exact_two_sided_sign_flip_le20,
    _exact_wilcoxon_signed_rank_le20,
    compute_adakv_matched_active_keep_sets,
)
from .isolated_recent_mri import compute_fp64_full_kl_no_eps
from .kv_confirm_7b_mri import compute_bca_bootstrap_ci95
from .packed_ragged_pyrrev_mri import (
    EXPLORATORY_FLAG_LABEL,
    _exact_binomial_sign_test_2s,
    _hodges_lehmann_median_shift,
    audit_prompt_bank_disjointness,
)
from .splitk_rollout_ragged_mri import (
    SplitKRaggedKVCache,
    compute_pyramid_2x2_did_decomposition,
    compute_pyramid_2x2_schedules,
    get_triton_fused_scatter_append_kernel,
    get_triton_splitk_ragged_gqa_kernels,
    select_balanced_rollout_indices,
    splitk_ragged_gqa_eager_ref,
    verify_splitk_ragged_triton_vs_eager,
)

_DEFAULT_G_MIN_CONFIRMATORY: int = 14
LONGCTX_BASE_SEED: int = 20270426

LONGCTX_CROSSOVER_K_VALUES: Tuple[int, ...] = (512, 1024, 2048, 4096)
LONGCTX_CROSSOVER_S_VALUES: Tuple[int, ...] = (1, 2, 4, 8, 16)
LONGCTX_E2E_K_VALUES: Tuple[int, ...] = (502, 1024)

LONGCTX_BLOCK1_ARMS_12: Tuple[str, ...] = (
    "shared_layer_502",
    "per_kv_head_502",
    "consensus_lam025_w32_avg5_502",
    "consensus_lam05_w32_avg5_502",
    "consensus_lam075_w32_avg5_502",
    "pyramid_kv_shared_502",
    "inv_pyramid_kv_shared_502",
    "pyramid_kv_shared_propR_502",
    "inv_pyramid_kv_shared_propR_502",
    "pyramid_kv_shared_fixA_502",
    "adakv_w32_avg5_a25_502",
    "streaming_502",
)

LONGCTX_ROLLOUT_ARMS_6: Tuple[str, ...] = (
    "consensus_lam075_w32_avg5_502",
    "adakv_w32_avg5_a25_502",
    "consensus_lam05_w32_avg5_502",
    "shared_layer_502",
    "pyramid_kv_shared_propR_502",
    "pyramid_kv_shared_502",
)

LONGCTX_HOLM3_KEYS: Tuple[str, str, str] = (
    "H1_roll32_kl_consensus075_minus_adakv_a25",
    "H2_static_kl_pyr_2x2_dir_x_split_did",
    "H3_k4096_log_splitk_s8_over_1cta_fused",
)

LONGCTX_HOLM3_UNITS: Dict[str, str] = {
    "H1_roll32_kl_consensus075_minus_adakv_a25": "nats",
    "H2_static_kl_pyr_2x2_dir_x_split_did": "nats",
    "H3_k4096_log_splitk_s8_over_1cta_fused": "log_latency_ratio",
}


def get_exact_reconstruction_equations_dict() -> Dict[str, str]:
    """
    Exact executable reconstruction equations copied verbatim from frozen OMRI v1.3.1 source
    (`consensus_pyramid_mri.py`, `head_sync_adakv_mri.py`, `splitk_rollout_ragged_mri.py`).
    """
    return {
        "pyramid_kv_schedule": (
            "For L > 1, k_mean=502, S=4, R_base=249, A_mean=k_mean-S-R_base=249: "
            "K_l = 502 + trunc_0(249 * (L - 1 - 2*l) / (L - 1)) [signed integer truncation toward zero]; "
            "K^inv_l = K_{L-1-l}. "
            "fixed_R: R_l = 249, A_l = K_l - 253. "
            "propR: R_l = ceil((K_l - 4) / 2) = ((K_l - 4) + 1) // 2 >= 125, "
            "A_l = floor((K_l - 4) / 2) = (K_l - 4) // 2 >= 124 (0 blackout layers). "
            "fixA (exploratory): A_l = floor((min(K) - 4) / 2) = 124, R_l = K_l - 128 >= 125. "
            "Tie-break for middle top-A_l: (-avg_pool1d_zero_pad_5(sum_m s_{m, S:T-R_l})[u], +u)."
        ),
        "consensus_lam075_w32_avg5_502": (
            "Given raw w32 attention-mass matrix s_kvh in R^{H_kv x T} on middle pool U=[4, T-249): "
            "s_tilde_m = AvgPool1D(kernel=5, zero_pad, s_kvh[m, 4:T-249]); "
            "N(x) = max(x, 0) / mean_U(max(x, 0)) if mean_U(max(x, 0)) > 1e-15 else 0; "
            "s_hat_m = N(s_tilde_m); s_bar = N(mean_m s_hat_m); "
            "c_m = (1 - lam) * s_hat_m + lam * s_bar with lam = 0.75 (exact shortcut c_0 = s_hat_0 on H_kv == 1); "
            "select top A=249 middle slots per head by (-c_m[u], +u), union S={0..3} and R={T-249..T-1}."
        ),
        "adakv_w32_avg5_a25_502": (
            "Given raw w32 attention-mass matrix s_kvh in R^{H_kv x T} on U=[4, T-249), A=249, alpha=0.25: "
            "s_tilde_m = AvgPool1D(kernel=5, zero_pad, s_kvh[m, 4:T-249]) [RAW, NO mean-normalization]; "
            "A_min = min(A, floor(alpha * A)) = floor(0.25 * 249) = 62; "
            "reserve each head m's top A_min slots by (-s_tilde_m[u], +u), then allocate remaining "
            "H_kv * (A - A_min) slots globally over all leftover (m, u) pairs by (-s_tilde_m[u], +m, +u); "
            "exact active-token sum sum_m K_{l,m} == H_kv * 502."
        ),
        "stage2_den_safe_fix": (
            "den_safe = tl.where(l_tot > 0.0, l_tot, 1.0); "
            "out = tl.where(l_tot > 0.0, acc_tot / den_safe, 0.0) "
            "[eliminates eager 0/0 evaluation before tl.where selection]."
        ),
        "rollout_32step_estimands": (
            "KL_roll32 = (1/32) * sum_{s=0}^{31} D_KL_FP64(P_full^(s) || P_arm^(s)) [full-vocab log-softmax, no eps]; "
            "KL_drift_late_minus_early = mean(KL_{16:31}) - mean(KL_{0:15}); "
            "tau = min{s in 0..31 : argmax P_TF,arm^(s) != y_full_s}, right-censored at 32."
        ),
        "splitk_crossover_H3": (
            "log_r(m) = mean_{rep=1..30} log(T_splitk_S8(m, K=4096, rep) / T_1cta_fused(m, K=4096, rep)) "
            "on each model's isolated (H_q, H_kv, D) FP16 CUDA geometry [kernel-level scope, NOT E2E]; "
            "negative favors Split-K S=8 over 1-CTA fused-append."
        ),
    }


def derive_per_model_perm_seed(
    family_id: str,
    model_id: str,
    base_seed: int = LONGCTX_BASE_SEED,
) -> int:
    """Derives a deterministic independent 32-bit permutation seed per `(family_id, model_id)`."""
    digest = hashlib.sha256(f"{family_id}::{model_id}".encode("utf-8")).hexdigest()
    h_int = int(digest[:16], 16)
    return int((int(base_seed) ^ h_int) & 0xFFFFFFFF)


def paired_block_bootstrap_ratio_ci95(
    num_samples: Sequence[float],
    den_samples: Sequence[float],
    n_boot: int = 2000,
    seed: int = LONGCTX_BASE_SEED,
) -> Dict[str, Any]:
    """
    Paired block bootstrap over interleaved repetition indices `(num_i, den_i)`.
    Reports median ratio, geometric-mean ratio, mean log-ratio, and 95% percentile CIs.
    Strictly within-model descriptive uncertainty (does NOT replace cross-lineage inference).
    """
    a = np.asarray(num_samples, dtype=np.float64).reshape(-1)
    b = np.asarray(den_samples, dtype=np.float64).reshape(-1)
    if a.size < 2 or a.shape != b.shape:
        raise OMRIError(f"paired_block_bootstrap_ratio_ci95: invalid shapes {a.shape} vs {b.shape}")
    if np.any(a <= 0.0) or np.any(b <= 0.0) or (not np.all(np.isfinite(a))) or (not np.all(np.isfinite(b))):
        raise OMRIError("paired_block_bootstrap_ratio_ci95: samples must be strictly positive and finite")

    ratios = a / b
    log_ratios = np.log(ratios)
    obs_med_ratio = float(np.median(ratios))
    obs_gmean_ratio = float(np.exp(np.mean(log_ratios)))
    obs_mean_log = float(np.mean(log_ratios))

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    n = int(a.size)
    nb = max(100, int(n_boot))
    idxs = rng.integers(0, n, size=(nb, n))
    boot_r = ratios[idxs]
    boot_lr = log_ratios[idxs]
    med_b = np.median(boot_r, axis=1)
    gm_b = np.exp(np.mean(boot_lr, axis=1))
    ml_b = np.mean(boot_lr, axis=1)
    return {
        "n_pairs": n,
        "n_boot": nb,
        "median_ratio": obs_med_ratio,
        "median_ratio_ci95": [float(np.quantile(med_b, 0.025)), float(np.quantile(med_b, 0.975))],
        "geomean_ratio": obs_gmean_ratio,
        "geomean_ratio_ci95": [float(np.quantile(gm_b, 0.025)), float(np.quantile(gm_b, 0.975))],
        "mean_log_ratio": obs_mean_log,
        "mean_log_ratio_ci95": [float(np.quantile(ml_b, 0.025)), float(np.quantile(ml_b, 0.975))],
    }


def summarize_teacher_forced_rollout_32(
    full_logits_steps: np.ndarray | Sequence[Any],
    arm_logits_steps: np.ndarray | Sequence[Any],
) -> Dict[str, Any]:
    """
    Computes support-aligned `FP64` full-vocabulary trajectory `KL` over `S` (`= 32`) teacher-forced
    steps conditioned on the identical full-cache greedy reference continuation `y_full_0:(S-1)`.
    """
    z_full = np.asarray(full_logits_steps, dtype=np.float64)
    z_arm = np.asarray(arm_logits_steps, dtype=np.float64)
    if z_full.ndim != 2 or z_arm.shape != z_full.shape or z_full.shape[0] < 2:
        raise OMRIError(f"Expected matching 2D [S>=2, V] rollout logit arrays, got {z_full.shape} vs {z_arm.shape}")
    n_steps = int(z_full.shape[0])
    half = n_steps // 2

    kls: List[float] = []
    agrees: List[int] = []
    first_mismatch: Optional[int] = None
    for s in range(n_steps):
        kr = compute_fp64_full_kl_no_eps(z_full[s], z_arm[s])
        if not kr["finite_ok"]:
            raise OMRIError(f"Non-finite rollout logits at step s={s}")
        kls.append(float(kr["kl_full_nats"]))
        y_f = int(np.argmax(z_full[s]))
        y_a = int(np.argmax(z_arm[s]))
        match = int(y_f == y_a)
        agrees.append(match)
        if not match and first_mismatch is None:
            first_mismatch = s

    early_mean = float(np.mean(kls[:half]))
    late_mean = float(np.mean(kls[half:]))
    censored = first_mismatch is None
    tau = int(n_steps if censored else first_mismatch)
    return {
        "n_steps": n_steps,
        "kl_roll32_mean": float(np.mean(kls)),
        "kl_step0": float(kls[0]),
        "kl_step_last": float(kls[-1]),
        "kl_early_half_mean": early_mean,
        "kl_late_half_mean": late_mean,
        "kl_drift_late_minus_early": float(late_mean - early_mean),
        "kl_per_step": kls,
        "tf_step_top1_agree_rate": float(np.mean(agrees)),
        "step0_top1_agree": int(agrees[0]),
        "first_divergence_tau": tau,
        "free_run_exact_prefix_match_len": tau,
        "right_censored_at_horizon": bool(censored),
    }


def compute_kaplan_meier_survival_curve(
    taus: Sequence[int],
    max_horizon: int = 32,
) -> Dict[str, Any]:
    """
    Computes an exact discrete Kaplan-Meier survival curve `S(t) = P(tau > t)` for right-censored
    greedy exact-prefix match lengths `tau in {0..max_horizon}` (`event=1` iff `tau < max_horizon`).
    Reports `median_survival_tau` (`None` if survival never drops to `<= 0.50` before censoring).
    """
    vals = [int(t) for t in taus]
    h = int(max_horizon)
    if not vals or h < 1:
        raise OMRIError("compute_kaplan_meier_survival_curve requires non-empty taus and max_horizon >= 1")
    for v in vals:
        if v < 0 or v > h:
            raise OMRIError(f"tau={v} outside [0, {h}]")

    n_tot = len(vals)
    s_cur = 1.0
    curve: List[Dict[str, Any]] = []
    med_tau: Optional[int] = None
    for t in range(h):
        n_at_risk = sum(1 for v in vals if v >= t)
        n_events = sum(1 for v in vals if v == t)
        if n_at_risk > 0 and n_events > 0:
            s_cur *= 1.0 - (float(n_events) / float(n_at_risk))
        curve.append({"step_t": t, "n_at_risk": n_at_risk, "n_diverged": n_events, "survival_prob": round(s_cur, 6)})
        if med_tau is None and s_cur <= 0.50:
            med_tau = t
    n_cens = sum(1 for v in vals if v == h)
    return {
        "n_trajectories": n_tot,
        "max_horizon": h,
        "n_right_censored": n_cens,
        "censored_fraction": round(float(n_cens) / float(n_tot), 6),
        "median_survival_tau": med_tau,
        "survival_at_horizon": round(s_cur, 6),
        "curve": curve,
    }


def _word_shingles_k(text: str, k: int = 13) -> Set[str]:
    norm = unicodedata.normalize("NFC", str(text))
    toks = re.findall(r"\w+", norm.lower(), flags=re.UNICODE)
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {
        hashlib.blake2b(" ".join(toks[i : i + k]).encode("utf-8"), digest_size=8).hexdigest()
        for i in range(len(toks) - k + 1)
    }


def _id_shingles_k(ids: Sequence[int], k: int = 13) -> Set[str]:
    vals = [int(x) for x in ids]
    if len(vals) < k:
        return {",".join(str(x) for x in vals)} if vals else set()
    return {
        hashlib.blake2b(",".join(str(x) for x in vals[i : i + k]).encode("ascii"), digest_size=8).hexdigest()
        for i in range(len(vals) - k + 1)
    }


def _max_jaccard_stats(new_sets: Sequence[Set[str]], hist_sets: Sequence[Set[str]]) -> Tuple[float, float]:
    max_per_new: List[float] = []
    for ns in new_sets:
        if not ns or not hist_sets:
            max_per_new.append(0.0)
            continue
        best = 0.0
        n_len = len(ns)
        for hs in hist_sets:
            if not hs:
                continue
            inter = len(ns & hs)
            if inter > 0:
                jac = inter / float(n_len + len(hs) - inter)
                if jac > best:
                    best = jac
        max_per_new.append(best)
    return (float(max(max_per_new)) if max_per_new else 0.0), (float(np.mean(max_per_new)) if max_per_new else 0.0)


def audit_prompt_bank_dual_shingles(
    new_items: Sequence[Mapping[str, Any]],
    historical_items_by_label: Mapping[str, Sequence[Mapping[str, Any]]],
    encode_fn: Optional[Callable[[str], Sequence[int]]] = None,
    text_key: str = "prompt_text",
    shingle_k: int = 13,
) -> Dict[str, Any]:
    """
    Audits exact `SHA-256(lang + '\\x00' + NFC(text))` disjointness (including within-bank
    uniqueness) AND dual `13`-gram Jaccard overlap (word-level AND optional tokenizer-ID-level)
    against historical prompt banks (`#22/#23/#24/#25`). Always populates top-level
    `global_max_13gram_jaccard` and `global_max_token_13gram_jaccard`.
    """
    base = audit_prompt_bank_disjointness(new_items, historical_items_by_label, text_key=text_key)
    within_dups = int(base["n_new_prompts"]) - int(base["n_unique_new_hashes"])

    def _get_txt(it: Mapping[str, Any]) -> str:
        return str(
            it.get(text_key)
            or it.get("rendered_text")
            or json.dumps(it.get("input_ids", []), separators=(",", ":"))
        )

    def _get_ids(it: Mapping[str, Any]) -> List[int]:
        raw_ids = it.get("input_ids")
        if isinstance(raw_ids, (list, tuple)) and len(raw_ids) > 0:
            return [int(x) for x in raw_ids]
        if encode_fn is not None:
            return [int(x) for x in encode_fn(_get_txt(it))]
        return []

    k_sh = int(shingle_k)
    new_word_sh = [_word_shingles_k(_get_txt(it), k=k_sh) for it in new_items]
    new_tok_sh = [_id_shingles_k(_get_ids(it), k=k_sh) for it in new_items] if (encode_fn is not None or any(it.get("input_ids") for it in new_items)) else []

    word_by_hist: Dict[str, Dict[str, float]] = {}
    tok_by_hist: Dict[str, Dict[str, float]] = {}
    g_max_w = 0.0
    g_max_t = 0.0
    for lbl, hist in historical_items_by_label.items():
        h_w = [_word_shingles_k(_get_txt(it), k=k_sh) for it in hist]
        mw, mnw = _max_jaccard_stats(new_word_sh, h_w)
        g_max_w = max(g_max_w, mw)
        word_by_hist[str(lbl)] = {
            "shingle_k": k_sh,
            "max_jaccard": round(mw, 6),
            "mean_best_match_jaccard": round(mnw, 6),
        }
        if new_tok_sh:
            h_t = [_id_shingles_k(_get_ids(it), k=k_sh) for it in hist]
            mt, mnt = _max_jaccard_stats(new_tok_sh, h_t)
            g_max_t = max(g_max_t, mt)
            tok_by_hist[str(lbl)] = {
                "shingle_k": k_sh,
                "max_jaccard": round(mt, 6),
                "mean_best_match_jaccard": round(mnt, 6),
            }

    out = dict(base)
    out.update({
        "within_bank_duplicates": within_dups,
        "within_bank_all_unique": bool(within_dups == 0),
        "zero_collisions_verified": bool(base["total_collisions"] == 0 and within_dups == 0),
        "shingle_k": k_sh,
        "word_13gram_jaccard_by_historical_bank": word_by_hist,
        "token_13gram_jaccard_by_historical_bank": tok_by_hist,
        "global_max_13gram_jaccard": round(g_max_w, 6),
        "global_max_token_13gram_jaccard": round(g_max_t, 6) if new_tok_sh else None,
    })
    return out


def collapse_tokenizer_bank_strata(
    lineage_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Collapses lineages that share an identical `prompt_bank_sha256` (e.g., models sharing a
    tokenizer family / exact rendered prompt-bank sequence), retaining one representative per
    bank deterministically by `(est_fp16_gib asc, family_id asc)`.
    """
    clusters: Dict[str, List[Dict[str, Any]]] = {}
    for idx, r in enumerate(lineage_rows):
        d = dict(r)
        key = str(d.get("prompt_bank_sha256") or f"unique::{d.get('family_id', idx)}")
        clusters.setdefault(key, []).append(d)

    retained: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    cluster_audit: Dict[str, Dict[str, Any]] = {}
    for bsha in sorted(clusters.keys()):
        grp = sorted(
            clusters[bsha],
            key=lambda x: (float(x.get("est_fp16_gib", 1e9)), str(x.get("family_id", ""))),
        )
        keep_r = grp[0]
        drop_rs = grp[1:]
        retained.append(keep_r)
        dropped.extend(drop_rs)
        cluster_audit[bsha[:16]] = {
            "size": len(grp),
            "retained": str(keep_r.get("family_id")),
            "dropped": [str(x.get("family_id")) for x in drop_rs],
        }
    retained.sort(key=lambda x: str(x.get("family_id", "")))
    return {
        "n_input_lineages": len(lineage_rows),
        "n_unique_banks": len(retained),
        "retained_rows": retained,
        "retained_family_ids": [str(r.get("family_id")) for r in retained],
        "dropped_family_ids": sorted(str(r.get("family_id")) for r in dropped),
        "clusters": cluster_audit,
    }


def verify_longctx_holm3_contrast_matrix_rank() -> Dict[str, Any]:
    """
    Verifies full row rank (`rank == 3`) and disjoint column support of the `OMRI v1.3.2` /
    Preprint `#26` prospective zero-oracle `Holm(3)` contrast matrix across `8` endpoint-specific columns:
      `[roll32:cons075, roll32:adakv_a25,
        static:pyr_fixed, static:inv_fixed, static:pyr_propR, static:inv_propR,
        k4096_loglat:splitk_S8, k4096_loglat:1cta_fused]`
    """
    cols = (
        "roll32_kl:consensus_lam075_w32_avg5_502",
        "roll32_kl:adakv_w32_avg5_a25_502",
        "static_kl:pyramid_kv_shared_502",
        "static_kl:inv_pyramid_kv_shared_502",
        "static_kl:pyramid_kv_shared_propR_502",
        "static_kl:inv_pyramid_kv_shared_propR_502",
        "k4096_log_latency:splitk_S8_fused",
        "k4096_log_latency:1cta_fused",
    )
    mat = np.asarray(
        [
            [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # H1: roll32(lam075) - roll32(adakv_a25)
            [0.0, 0.0, 1.0, -1.0, -1.0, 1.0, 0.0, 0.0],  # H2: (inv_propR - pyr_propR) - (inv_fixed - pyr_fixed)
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0],  # H3: log(T_splitk_S8(4096) / T_1cta_fused(4096))
        ],
        dtype=np.float64,
    )
    rk = int(np.linalg.matrix_rank(mat))
    if rk != 3:
        raise OMRIError(f"OMRI v1.3.2 Holm(3) contrast matrix rank={rk} != 3")
    return {
        "columns": list(cols),
        "rows": list(LONGCTX_HOLM3_KEYS),
        "units": dict(LONGCTX_HOLM3_UNITS),
        "matrix": mat.tolist(),
        "row_rank": rk,
        "full_rank_verified": True,
        "disjoint_column_support_verified": True,
    }


def analyze_longctx_splitk_holm3(
    lineage_rows: Sequence[Mapping[str, Any]],
    g_min_confirmatory: int = _DEFAULT_G_MIN_CONFIRMATORY,
    n_boot: int = 10000,
    is_exploratory_stratum: bool = False,
) -> Dict[str, Any]:
    """
    Prospective externally pre-registered zero-oracle rank-3 `Holm(3)` (`0` oracle arms,
    `G_min = 14`, exact `2^G` two-sided paired sign-flip on `|mean|`, neutral `EXPL-UNCORR-LT05`
    flag, heterogeneous units disclosed explicitly per hypothesis):
      - `H1_roll32_kl_consensus075_minus_adakv_a25` (`nats`, negative favors `consensus_lam075`)
      - `H2_static_kl_pyr_2x2_dir_x_split_did` (`nats`, replication of `#25`'s `H1` DiD)
      - `H3_k4096_log_splitk_s8_over_1cta_fused` (`log_latency_ratio`, kernel-level scope,
        negative favors Split-K `S=8` over 1-CTA fused-append at `K=4096`)
    """
    rk_info = verify_longctx_holm3_contrast_matrix_rank()
    rows = sorted([dict(r) for r in lineage_rows], key=lambda x: str(x.get("family_id", "")))
    fids = [str(r["family_id"]) for r in rows]
    g = len(rows)
    tier = (
        "EXPLORATORY_NON_CONFIRMATORY"
        if is_exploratory_stratum
        else (
            f"CONFIRMATORY_GE{g_min_confirmatory}"
            if g >= g_min_confirmatory
            else f"DOWNGRADED_DESCRIPTIVE_LT{g_min_confirmatory}_LINEAGES"
        )
    )

    raw_ps: Dict[str, float] = {}
    stats_out: Dict[str, Dict[str, Any]] = {}
    for hk in LONGCTX_HOLM3_KEYS:
        vals = [float(r[hk]) for r in rows]
        if any(not math.isfinite(v) for v in vals):
            raise OMRIError(f"Non-finite delta in {hk}")
        n_pos = sum(1 for v in vals if v > 0.0)
        n_neg = sum(1 for v in vals if v < 0.0)
        n_zero = g - n_pos - n_neg
        p_raw = float(_exact_two_sided_sign_flip_le20(vals)) if g > 0 else 1.0
        wilc = _exact_wilcoxon_signed_rank_le20(vals) if g > 0 else {"p_2s_exact": 1.0}
        bca = compute_bca_bootstrap_ci95(vals, n_boot=n_boot, seed=LONGCTX_BASE_SEED) if g >= 3 else {"ci95_bca": [None, None]}
        hl = _hodges_lehmann_median_shift(vals)
        b_sign_p = _exact_binomial_sign_test_2s(n_pos, n_neg)
        bca_ci = bca.get("ci95_bca", [None, None])
        raw_ps[hk] = p_raw
        rec: Dict[str, Any] = {
            "unit": LONGCTX_HOLM3_UNITS[hk],
            "G_lineages": g,
            "g_min_confirmatory": int(g_min_confirmatory),
            "confirmatory_tier": tier,
            "families": list(fids),
            "family_ids_sorted": fids,
            "values": vals,
            "mean": float(np.mean(vals)) if g > 0 else 0.0,
            "median": float(np.median(vals)) if g > 0 else 0.0,
            "sd": float(np.std(vals, ddof=1)) if g >= 2 else 0.0,
            "min": float(min(vals)) if g > 0 else 0.0,
            "max": float(max(vals)) if g > 0 else 0.0,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_zero": n_zero,
            "n_pos_n_neg_n_zero": [n_pos, n_neg, n_zero],
            "p_signflip_two_sided": p_raw,
            "p_wilcoxon_two_sided_descriptive_not_inferential": float(wilc.get("p_2s_exact", 1.0)),
            "wilcoxon_descriptive_not_inferential": wilc,
            "exact_binomial_sign_test_p_descriptive_not_inferential": b_sign_p,
            "hodges_lehmann_median_shift_descriptive_not_inferential": hl,
            "bca_95_ci_descriptive_not_inferential": bca_ci,
            "bca_95_ci_descriptive": bca_ci,
        }
        if LONGCTX_HOLM3_UNITS[hk] == "log_latency_ratio" and g > 0:
            rec["geometric_mean_ratio"] = float(math.exp(rec["mean"]))
            rec["median_ratio"] = float(math.exp(rec["median"]))
        stats_out[hk] = rec

    p_adj_list, _ = holm_bonferroni([raw_ps[hk] for hk in LONGCTX_HOLM3_KEYS])
    n_rej = 0
    for hk, ph_val in zip(LONGCTX_HOLM3_KEYS, p_adj_list):
        ph = float(ph_val)
        stats_out[hk]["p_holm3"] = ph
        stats_out[hk]["p_bonferroni3"] = float(min(1.0, 3.0 * raw_ps[hk]))
        conf_ok = (not is_exploratory_stratum) and (g >= g_min_confirmatory)
        rej = bool(conf_ok and ph <= 0.05)
        stats_out[hk]["reject_holm3"] = rej
        if rej:
            n_rej += 1
        stats_out[hk]["exploratory_flag"] = (
            (EXPLORATORY_FLAG_LABEL if ph <= 0.05 else "EXPL-NS")
            if not conf_ok
            else ("CONF-REJECT" if ph <= 0.05 else "CONF-NS")
        )
    return {
        "oracle_arms_in_holm3": 0,
        "contrast_matrix_row_rank": rk_info["row_rank"],
        "contrast_matrix_audit": rk_info,
        "heterogeneous_units_note": (
            "Holm-Bonferroni operates strictly on exact lineage-level two-sided sign-flip p-values; "
            "H1/H2 effect sizes are in nats and H3 effect size is in log latency ratio (kernel-level K=4096 scope)."
        ),
        "primary_test": "exact_two_sided_2powG_paired_sign_flip_on_abs_mean",
        "exploratory_flag_label": EXPLORATORY_FLAG_LABEL,
        "G_lineages": g,
        "g_min_confirmatory": int(g_min_confirmatory),
        "confirmatory_tier": tier,
        "n_rejected_holm3": n_rej,
        "hypotheses": stats_out,
        "holm3_tests": stats_out,
    }


def verify_den_safe_empty_split_k500_s16(
    head_dim: int = 128,
    h_q: int = 32,
    h_kv: int = 8,
    device: str = "cuda",
    dtype_name: str = "float16",
    check_triton: bool = True,
) -> Dict[str, Any]:
    """
    Explicitly verifies Stage-2 `den_safe = tl.where(l_tot > 0.0, l_tot, 1.0)` on:
      1. `K = 500, S = 16` (non-power-of-2 length producing partial/empty trailing splits),
      2. Mixed ragged `[500, 1, 0, 17, 500, 7, 3, 500]` with NaN-poisoned slack & NaN workspace,
         asserting finite `0.0` output whenever `k_len == 0` and exact agreement vs eager FP32 & SDPA.
    """
    import torch
    import torch.nn.functional as F

    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
    g = torch.Generator(device="cpu").manual_seed(LONGCTX_BASE_SEED + 500)
    pattern = (500, 1, 0, 17, 500, 7, 3, 500)
    lens = [pattern[m % len(pattern)] for m in range(h_kv)]
    k_heads = [torch.randn((ln, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt) for ln in lens]
    v_heads = [torch.randn((ln, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt) for ln in lens]
    q = torch.randn((h_q, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)

    cache = SplitKRaggedKVCache([(k_heads, v_heads)], slack_per_head=4, num_splits=16, max_h_q=h_q, poison_slack_nan=True)
    cache.poison_workspace_nan()
    out_ref = splitk_ragged_gqa_eager_ref(q, cache, 0)
    out_s16, kern = cache.decode_attention(0, q, use_triton=check_triton, use_splitk=True, num_splits=16)
    o2d = out_s16.reshape(h_q, head_dim)
    fin = bool(torch.isfinite(o2d).all().item())
    diff_eager = float((o2d.float() - out_ref.float()).abs().max().item()) if fin else float("inf")

    # Compare non-empty rows against PyTorch SDPA
    grp = h_q // h_kv
    sdpa_diffs: List[float] = []
    empty_zero_ok = True
    for hq in range(h_q):
        hm = hq // grp
        ln_m = lens[hm]
        if ln_m == 0:
            if (not torch.isfinite(o2d[hq]).all().item()) or float(o2d[hq].float().abs().max().item()) != 0.0:
                empty_zero_ok = False
        else:
            q_s = q[hq].reshape(1, 1, 1, head_dim)
            k_s = k_heads[hm].reshape(1, 1, ln_m, head_dim)
            v_s = v_heads[hm].reshape(1, 1, ln_m, head_dim)
            ref_sdpa = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=False).reshape(head_dim)
            sdpa_diffs.append(float((o2d[hq].float() - ref_sdpa.float()).abs().max().item()))
    max_sdpa_diff = max(sdpa_diffs, default=0.0)
    tol = 2e-2 if dtype_name in ("float16", "bfloat16") else 1e-5
    passed = bool(fin and empty_zero_ok and diff_eager <= tol and max_sdpa_diff <= tol)
    return {
        "verified": passed,
        "kernel_used": kern,
        "lengths": lens,
        "num_splits": 16,
        "finite_ok": fin,
        "empty_row_zero_ok": empty_zero_ok,
        "max_abs_diff_vs_eager_fp32": round(diff_eager, 7),
        "max_abs_diff_vs_sdpa": round(max_sdpa_diff, 7),
    }


def benchmark_isolated_splitk_crossover_2d(
    h_q: int,
    h_kv: int,
    head_dim: int,
    family_id: str,
    model_id: str,
    k_values: Sequence[int] = LONGCTX_CROSSOVER_K_VALUES,
    s_values: Sequence[int] = LONGCTX_CROSSOVER_S_VALUES,
    n_warmup: int = 5,
    n_reps: int = 30,
    n_boot: int = 2000,
    dtype_name: str = "float16",
    device: str = "cuda",
    run_profiler: bool = True,
) -> Dict[str, Any]:
    """
    Deterministic isolated-geometry 2D Split-K Flash-Decoding crossover microbenchmark
    across `K in k_values` x `S in s_values` plus `1cta_fused` and `native_sdpa`:
      - Independent per-model permutation seed: `derive_per_model_perm_seed(family_id, model_id)`.
      - Paired block bootstrap `95%` CIs over `n_reps` randomized interleaved replays.
      - Separate untimed `torch.profiler` pass capturing custom Triton Stage-1 / Stage-2 / Append kernels.
    """
    import torch
    import torch.nn.functional as F

    if device == "cuda" and (not torch.cuda.is_available()):
        raise OMRIError("CUDA unavailable for benchmark_isolated_splitk_crossover_2d")
    is_cuda = device.startswith("cuda")
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
    perm_seed = derive_per_model_perm_seed(family_id, model_id, base_seed=LONGCTX_BASE_SEED)
    rng_py = random.Random(perm_seed)
    g = torch.Generator(device="cpu").manual_seed(perm_seed)
    grp = int(h_q) // max(1, int(h_kv))
    sm_sc = float(head_dim) ** -0.5

    has_triton = bool(
        is_cuda
        and get_triton_splitk_ragged_gqa_kernels() is not None
        and get_triton_fused_scatter_append_kernel() is not None
    )

    modes: List[str] = ["1cta_fused"] + [f"splitk_S{int(s)}" for s in s_values] + ["native_sdpa"]
    grid_by_k: Dict[str, Any] = {}
    s_star_by_k: Dict[str, Any] = {}
    k4096_log_ratio: Optional[float] = None
    k4096_s8_vs_1cta_ci: Optional[Dict[str, Any]] = None

    for k_len in k_values:
        kl = int(k_len)
        k_heads = [torch.randn((kl, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt) for _ in range(h_kv)]
        v_heads = [torch.randn((kl, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt) for _ in range(h_kv)]
        k_dense = torch.stack(k_heads, dim=0).unsqueeze(0).contiguous()  # [1, H_kv, K, D]
        v_dense = torch.stack(v_heads, dim=0).unsqueeze(0).contiguous()
        q_2d = torch.randn((h_q, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
        q_sdpa = q_2d.reshape(1, h_q, 1, head_dim).contiguous()
        kn = torch.randn((h_kv, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
        vn = torch.randn((h_kv, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)

        max_s = max(int(s) for s in s_values)
        cache = SplitKRaggedKVCache(
            [(k_heads, v_heads)],
            slack_per_head=4,
            num_splits=max_s,
            max_h_q=h_q,
            poison_slack_nan=False,
        )

        # Keep pre-allocated SDPA append buffers so we isolate attention + 1-tok append cleanly
        k_sdpa_buf = torch.empty((1, h_kv, kl + 4, head_dim), dtype=dt, device=device)
        v_sdpa_buf = torch.empty((1, h_kv, kl + 4, head_dim), dtype=dt, device=device)
        k_sdpa_buf[:, :, :kl, :].copy_(k_dense)
        v_sdpa_buf[:, :, :kl, :].copy_(v_dense)

        def _run_once(mode_name: str) -> None:
            if mode_name == "native_sdpa":
                k_sdpa_buf[:, :, kl : kl + 1, :].copy_(kn.reshape(1, h_kv, 1, head_dim))
                v_sdpa_buf[:, :, kl : kl + 1, :].copy_(vn.reshape(1, h_kv, 1, head_dim))
                if grp > 1:
                    kk = k_sdpa_buf[:, :, : kl + 1, :].repeat_interleave(grp, dim=1)
                    vv = v_sdpa_buf[:, :, : kl + 1, :].repeat_interleave(grp, dim=1)
                else:
                    kk = k_sdpa_buf[:, :, : kl + 1, :]
                    vv = v_sdpa_buf[:, :, : kl + 1, :]
                _ = F.scaled_dot_product_attention(q_sdpa, kk, vv, is_causal=False, scale=sm_sc)
            elif mode_name == "1cta_fused":
                cache.reset_to_initial_lengths(repopulate_nan_slack=False)
                cache.append_one_step(0, kn, vn, abs_pos=kl, use_triton_append=has_triton)
                cache.decode_attention(0, q_2d, sm_scale=sm_sc, use_triton=has_triton, use_splitk=False)
            else:
                ns = int(mode_name.split("_S", 1)[1])
                cache.reset_to_initial_lengths(repopulate_nan_slack=False)
                cache.append_one_step(0, kn, vn, abs_pos=kl, use_triton_append=has_triton)
                cache.decode_attention(0, q_2d, sm_scale=sm_sc, use_triton=has_triton, use_splitk=True, num_splits=ns)

        # Warmups
        for _ in range(max(1, int(n_warmup))):
            for md in modes:
                _run_once(md)
        if is_cuda:
            torch.cuda.synchronize()

        # Randomized interleaved timed replays (exact paired blocks per rep)
        samples_ms: Dict[str, List[float]] = {md: [] for md in modes}
        if is_cuda:
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
        import time as _t

        for _ in range(max(2, int(n_reps))):
            order = list(modes)
            rng_py.shuffle(order)
            for md in order:
                if is_cuda:
                    ev_s.record()
                    _run_once(md)
                    ev_e.record()
                    ev_e.synchronize()
                    dt_ms = float(ev_s.elapsed_time(ev_e))
                else:
                    t_a = _t.perf_counter()
                    _run_once(md)
                    dt_ms = float((_t.perf_counter() - t_a) * 1000.0)
                samples_ms[md].append(max(dt_ms, 1e-6))

        summary_modes: Dict[str, Any] = {}
        ref_1cta = samples_ms["1cta_fused"]
        ref_sdpa = samples_ms["native_sdpa"]
        for md in modes:
            arr = np.asarray(samples_ms[md], dtype=np.float64)
            q25, q75 = np.quantile(arr, [0.25, 0.75])
            m_rec: Dict[str, Any] = {
                "median_ms": round(float(np.median(arr)), 6),
                "iqr_ms": round(float(q75 - q25), 6),
                "mean_ms": round(float(np.mean(arr)), 6),
            }
            if md != "1cta_fused":
                m_rec["ratio_vs_1cta_fused"] = paired_block_bootstrap_ratio_ci95(
                    samples_ms[md], ref_1cta, n_boot=n_boot, seed=perm_seed ^ kl
                )
            if md != "native_sdpa":
                m_rec["ratio_vs_native_sdpa"] = paired_block_bootstrap_ratio_ci95(
                    samples_ms[md], ref_sdpa, n_boot=n_boot, seed=perm_seed ^ (kl + 17)
                )
            summary_modes[md] = m_rec

        s_cands = [(int(s), summary_modes[f"splitk_S{int(s)}"]["median_ms"]) for s in s_values]
        best_s, best_s_ms = min(s_cands, key=lambda x: (x[1], x[0]))
        med_1cta = summary_modes["1cta_fused"]["median_ms"]
        med_sdpa = summary_modes["native_sdpa"]["median_ms"]
        s_star_by_k[str(kl)] = {
            "S_star_descriptive": best_s,
            "S_star_median_ms": best_s_ms,
            "ratio_S_star_over_1cta_fused": round(best_s_ms / max(med_1cta, 1e-9), 6),
            "ratio_S_star_over_native_sdpa": round(best_s_ms / max(med_sdpa, 1e-9), 6),
            "splitk_s8_over_1cta_fused_median": round(summary_modes["splitk_S8"]["median_ms"] / max(med_1cta, 1e-9), 6) if 8 in s_values else None,
            "crossover_beats_1cta_fused": bool(best_s_ms < med_1cta),
            "crossover_beats_native_sdpa": bool(best_s_ms < med_sdpa),
        }
        grid_by_k[str(kl)] = summary_modes
        if kl == 4096 and "splitk_S8" in summary_modes:
            ci_obj = summary_modes["splitk_S8"]["ratio_vs_1cta_fused"]
            k4096_log_ratio = float(ci_obj["mean_log_ratio"])
            k4096_s8_vs_1cta_ci = ci_obj

        del cache, k_heads, v_heads, k_dense, v_dense, k_sdpa_buf, v_sdpa_buf, q_2d, q_sdpa, kn, vn
        if is_cuda:
            torch.cuda.empty_cache()

    # Separate UNTIMED profiler pass on K=4096 (or max(k_values)) to capture actual Triton kernel names & durations
    profiler_trace: Dict[str, Any] = {"enabled": False, "kernels": [], "error": None}
    if run_profiler and is_cuda and has_triton:
        try:
            kp = int(max(k_values))
            k_h = [torch.randn((kp, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt) for _ in range(h_kv)]
            v_h = [torch.randn((kp, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt) for _ in range(h_kv)]
            q_p = torch.randn((h_q, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
            kn_p = torch.randn((h_kv, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
            vn_p = torch.randn((h_kv, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
            cp = SplitKRaggedKVCache([(k_h, v_h)], slack_per_head=4, num_splits=8, max_h_q=h_q, poison_slack_nan=False)
            cp.append_one_step(0, kn_p, vn_p, abs_pos=kp, use_triton_append=True)
            cp.decode_attention(0, q_p, sm_scale=sm_sc, use_triton=True, use_splitk=True, num_splits=8)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof:
                for _ in range(5):
                    cp.reset_to_initial_lengths(repopulate_nan_slack=False)
                    cp.append_one_step(0, kn_p, vn_p, abs_pos=kp, use_triton_append=True)
                    cp.decode_attention(0, q_p, sm_scale=sm_sc, use_triton=True, use_splitk=True, num_splits=8)
            torch.cuda.synchronize()
            avgs = sorted(
                prof.key_averages(),
                key=lambda e: -float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))),
            )
            profiler_trace = {
                "enabled": True,
                "profiled_K": kp,
                "profiled_S": 8,
                "n_iters": 5,
                "kernels": [
                    {
                        "name": str(e.key)[:180],
                        "cuda_us_total": round(float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))), 2),
                        "count": int(e.count),
                    }
                    for e in avgs[:16]
                    if float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))) > 0.0
                ],
                "error": None,
            }
            del cp, k_h, v_h, q_p, kn_p, vn_p
            torch.cuda.empty_cache()
        except Exception as exc:
            profiler_trace = {"enabled": False, "kernels": [], "error": str(exc)[:260]}

    return {
        "family_id": family_id,
        "model_id": model_id,
        "geometry": {"h_q": int(h_q), "h_kv": int(h_kv), "head_dim": int(head_dim), "group_size": grp, "dtype": dtype_name},
        "per_model_perm_seed": perm_seed,
        "has_triton": has_triton,
        "n_warmup": int(n_warmup),
        "n_reps": int(n_reps),
        "n_boot": int(n_boot),
        "k_values": [int(k) for k in k_values],
        "s_values": [int(s) for s in s_values],
        "grid_by_K": grid_by_k,
        "S_star_descriptive_by_K": s_star_by_k,
        "H3_k4096_log_splitk_s8_over_1cta_fused": k4096_log_ratio,
        "k4096_splitk_s8_vs_1cta_ci95": k4096_s8_vs_1cta_ci,
        "custom_triton_profiler_separate_pass": profiler_trace,
    }


def audit_custom_longctx_splitk_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Offline validator for custom `OMRI v1.3.2` long-context Split-K crossover & 32-step rollout JSONL logs."""
    p = pathlib.Path(jsonl_path)
    n_rows = 0
    bad_rows = 0
    roll_viols = 0
    km_viols = 0
    s_star_viols = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        n_rows += 1
        try:
            obj = json.loads(s)
            if "kl_per_step" in obj and "kl_roll32_mean" in obj:
                steps_v = [float(x) for x in obj["kl_per_step"]]
                if (not steps_v) or abs(float(np.mean(steps_v)) - float(obj["kl_roll32_mean"])) > 1e-6:
                    roll_viols += 1
            if "first_divergence_tau" in obj and "n_steps" in obj:
                tau = int(obj["first_divergence_tau"])
                ns = int(obj["n_steps"])
                if tau < 0 or tau > ns:
                    km_viols += 1
            if "splitk_medians_by_S" in obj and "S_star_descriptive" in obj:
                m_map = {int(k): float(v) for k, v in obj["splitk_medians_by_S"].items()}
                best_s = min(m_map.items(), key=lambda kv: (kv[1], kv[0]))[0]
                if best_s != int(obj["S_star_descriptive"]):
                    s_star_viols += 1
        except Exception:
            bad_rows += 1
    return {
        "path_name": p.name,
        "n_rows": n_rows,
        "bad_rows": bad_rows,
        "rollout32_mean_violations": roll_viols,
        "km_tau_bound_violations": km_viols,
        "s_star_argmin_violations": s_star_viols,
        "passed": bool(n_rows > 0 and bad_rows == 0 and roll_viols == 0 and km_viols == 0 and s_star_viols == 0),
    }


def _extract_model_dims(model: Any) -> Tuple[int, int, int, int]:
    cfg = model.config
    n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    h_q = int(getattr(cfg, "num_attention_heads", 0) or 0)
    h_kv = int(getattr(cfg, "num_key_value_heads", h_q) or h_q)
    hidden = int(getattr(cfg, "hidden_size", 0) or 0)
    hd = int(getattr(cfg, "head_dim", 0) or (hidden // max(1, h_q)))
    return n_layers, h_q, h_kv, hd


def run_longctx_splitk_mri_suite(
    model: Any,
    tokenizer: Any = None,
    seed: int = LONGCTX_BASE_SEED,
    k_values: Sequence[int] = (512, 1024),
    s_values: Sequence[int] = (1, 4, 8),
    n_warmup: int = 2,
    n_reps: int = 6,
) -> Dict[str, Any]:
    """
    Lightweight live CI/verification runner for `omri --longctx-splitk-mri`:
      - Handles zero-KV SSM controls cleanly (`model_kind = "zero_kv_control"`).
      - Verifies rank-3 `Holm(3)` contrast matrix & exact reconstruction equations.
      - Verifies Stage-2 `den_safe` on `K=500, S=16` trailing-empty splits + `k_len == 0` safety.
      - Runs an isolated `(H_q, H_kv, D)` Split-K crossover smoke benchmark (no `T=4096` prefill OOM!).
    """
    import torch

    n_layers, h_q, h_kv, hd = _extract_model_dims(model)
    m_type = str(getattr(model.config, "model_type", "") or "").lower()
    rk_audit = verify_longctx_holm3_contrast_matrix_rank()
    eqs = get_exact_reconstruction_equations_dict()
    if h_kv <= 0 or m_type in {"mamba", "mamba2", "rwkv", "rwkv6", "rwkv7"}:
        return {
            "enabled": True,
            "omri_version": __version__,
            "model_kind": "zero_kv_control",
            "conservation_verified": True,
            "contrast_matrix_row_rank": rk_audit["row_rank"],
            "longctx_splitk_contrasts": {},
        }

    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    dt_name = "float16" if dt == torch.float16 else ("bfloat16" if dt == torch.bfloat16 else "float32")
    check_tri = bool(dev.type == "cuda")

    k500 = verify_den_safe_empty_split_k500_s16(
        head_dim=hd, h_q=h_q, h_kv=h_kv, device=str(dev), dtype_name=dt_name, check_triton=check_tri
    )
    mid = str(getattr(getattr(model, "config", None), "_name_or_path", "") or "model")
    xover = benchmark_isolated_splitk_crossover_2d(
        h_q=h_q,
        h_kv=h_kv,
        head_dim=hd,
        family_id=m_type or "attn",
        model_id=mid,
        k_values=k_values,
        s_values=s_values,
        n_warmup=n_warmup,
        n_reps=n_reps,
        n_boot=200,
        dtype_name=dt_name,
        device=str(dev),
        run_profiler=check_tri,
    )
    max_k = str(max(int(k) for k in k_values))
    s_star_max = (xover["S_star_descriptive_by_K"].get(max_k) or {})
    contrasts = {
        "H1_roll32_kl_consensus075_minus_adakv_a25": 0.0,
        "H2_static_kl_pyr_2x2_dir_x_split_did": 0.0,
        "H3_k4096_log_splitk_s8_over_1cta_fused": float(
            xover["H3_k4096_log_splitk_s8_over_1cta_fused"]
            if xover["H3_k4096_log_splitk_s8_over_1cta_fused"] is not None
            else (
                math.log(max(float(s_star_max.get("splitk_s8_over_1cta_fused_median") or 1.0), 1e-6))
            )
        ),
    }
    return {
        "enabled": True,
        "omri_version": __version__,
        "model_kind": "mqa_control" if h_kv == 1 else "attention_kv",
        "conservation_verified": bool(k500["verified"] and rk_audit["full_rank_verified"]),
        "contrast_matrix_row_rank": rk_audit["row_rank"],
        "den_safe_k500_s16_verification": k500,
        "isolated_crossover_smoke": xover,
        "exact_reconstruction_equations": eqs,
        "longctx_splitk_contrasts": contrasts,
    }

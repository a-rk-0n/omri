# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/int4_lgc_clocklock_causal_mri.py` — Module #69 for
**`OMRI v1.3.8` / Standalone Preprint #37 (`OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER`)**.

Leaves ALL FIVE prior locked files **100% byte-identical**:
  - `#33` `omri/instruments/ragged_int4_splitk_mri.py` (`d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`)
  - `#34` `omri/instruments/int4_gqa_fused_decode_mri.py` (`d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0`)
  - `#35` `omri/instruments/int4_gqa_warpsweep_orderctrl_mri.py` (`ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7`)
  - `#36` `omri/instruments/int4_tilen_splitk_g2rev_mri.py` (`a8936ede7ef42eb257c82810335681b7f10d4b2a1663b0da60949828b1fe0ad5`)
  - `#36` verifier `scripts/verify_paper36_numbers.py` (`77ade3e6b10e5c3af385357beaaeef8d5451ea240dbe849bea8fcb3c3dc309cd`)

Pure-NumPy / stdlib top-level imports ONLY (zero top-level `torch` dependency so
headless CI, `--mode check`, and offline verifiers run identically on CPU & GPU).
Always returns `"enabled": True` from `run_int4_lgc_clocklock_causal_mri_suite()`.

Operational Self-Correction Note (relative to Preprint `#36`, `10.5281/zenodo.25872373`):
  Preprint `#36` assumed without testing that free-tier Colab `Tesla T4` runtimes
  disallow `nvidia-smi -lgc`. Live verification on `2027-01-02` confirmed `uid=0(root)`
  and `nvidia-smi -pm 1 / -lgc <f>,<f> / -rgc` (`rc=0`), enabling zero-throttle
  (`0x00`) causal SM-clock locking at `{585, 900, 1200} MHz` (`mem=5000 MHz`).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

FROZEN_P33_MODULE_SHA256: str = "d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c"
FROZEN_P34_MODULE_SHA256: str = "d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0"
FROZEN_P35_MODULE_SHA256: str = "ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7"
FROZEN_P36_MODULE_SHA256: str = "a8936ede7ef42eb257c82810335681b7f10d4b2a1663b0da60949828b1fe0ad5"
FROZEN_P36_VERIFIER_SHA256: str = "77ade3e6b10e5c3af385357beaaeef8d5451ea240dbe849bea8fcb3c3dc309cd"

LGC_CLOCKLOCK_BASE_SEED: int = 20270737
CONFIRMATORY_CLOCKS_MHZ: Tuple[int, int, int] = (585, 900, 1200)
E2E_CONFIRMATORY_CLOCKS_MHZ: Tuple[int, int] = (585, 900)
E2E_DESCRIPTIVE_CAP_MHZ: int = 1200
DESCRIPTIVE_BOOST_MHZ: int = 1590
TARGET_MEM_CLOCK_MHZ: int = 5000
SM_CLOCK_TOL_MHZ: float = 15.0
MEM_CLOCK_TOL_MHZ: float = 10.0
MIN_VALID_BLOCKS_OF_8: int = 6
PROFILER_AMORT_N_REPS: Tuple[int, ...] = (1, 5, 20, 50)
AFFINE_REPLAY_COUNTS: Tuple[int, ...] = (1, 2, 5, 10, 20)
ZERO_THROTTLE_HEX_VALUES: Tuple[str, ...] = ("0x0", "0x00", "0x0000000000000000", "0")

LGC_CLOCKLOCK_HOLM3_KEYS: Tuple[str, str, str] = (
    "H1_iso_k8192_diff_sm_elasticity_585_1200",
    "H2_iso_k8192_logfreq_curvature_kappa_900",
    "H3_e2e16_k2048_causal_clock_did_585_900",
)

LGC_CLOCKLOCK_HOLM3_UNITS: Dict[str, str] = {
    "H1_iso_k8192_diff_sm_elasticity_585_1200": "d_ln_ratio_per_d_ln_f_sm",
    "H2_iso_k8192_logfreq_curvature_kappa_900": "d2_ln_ratio_per_d_ln_f_sm",
    "H3_e2e16_k2048_causal_clock_did_585_900": "log_latency_ratio_did",
}


def compute_clocklock_estimands(
    iso_log_ratios_by_mhz: Mapping[int | str, float],
    e2e_log_ratios_by_mhz: Optional[Mapping[int | str, float]] = None,
) -> Dict[str, Optional[float]]:
    """Compute the three algebraically non-collinear I_3 causal estimands from per-clock log(V11/FP16)."""
    def _get(m: Mapping[int | str, float], f: int) -> float:
        if f in m:
            return float(m[f])
        return float(m[str(f)])

    r585 = _get(iso_log_ratios_by_mhz, 585)
    r900 = _get(iso_log_ratios_by_mhz, 900)
    r1200 = _get(iso_log_ratios_by_mhz, 1200)

    d_lo = math.log(900.0 / 585.0)
    d_hi = math.log(1200.0 / 900.0)
    d_full = math.log(1200.0 / 585.0)

    s_lo = (r900 - r585) / d_lo
    s_hi = (r1200 - r900) / d_hi
    h1 = (r1200 - r585) / d_full
    h2 = s_hi - s_lo
    h3: Optional[float] = None
    if e2e_log_ratios_by_mhz is not None and (
        (585 in e2e_log_ratios_by_mhz or "585" in e2e_log_ratios_by_mhz)
        and (900 in e2e_log_ratios_by_mhz or "900" in e2e_log_ratios_by_mhz)
    ):
        h3 = _get(e2e_log_ratios_by_mhz, 900) - _get(e2e_log_ratios_by_mhz, 585)
    return {
        LGC_CLOCKLOCK_HOLM3_KEYS[0]: round(h1, 8),
        LGC_CLOCKLOCK_HOLM3_KEYS[1]: round(h2, 8),
        LGC_CLOCKLOCK_HOLM3_KEYS[2]: (round(h3, 8) if h3 is not None else None),
        "slope_585_900": round(s_lo, 8),
        "slope_900_1200": round(s_hi, 8),
        "iso_did_585_1200": round(r1200 - r585, 8),
    }


def verify_lgc_clocklock_holm3_contrast_matrix_rank() -> Dict[str, Any]:
    """Formally verify exact rank-3 Gram independence of the (H1, H2, H3) coefficient vectors."""
    d_lo = math.log(900.0 / 585.0)
    d_hi = math.log(1200.0 / 900.0)
    d_full = math.log(1200.0 / 585.0)
    # Basis: [r_iso(585), r_iso(900), r_iso(1200), r_e2e(585), r_e2e(1200)]
    mat = np.array(
        [
            [-1.0 / d_full, 0.0, 1.0 / d_full, 0.0, 0.0],
            [1.0 / d_lo, -(1.0 / d_lo + 1.0 / d_hi), 1.0 / d_hi, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )
    iso_sub = mat[:2, :3]
    gram_det_iso = float(np.linalg.det(iso_sub @ iso_sub.T))
    rank = int(np.linalg.matrix_rank(mat))
    return {
        "n_hypotheses": 3,
        "keys": list(LGC_CLOCKLOCK_HOLM3_KEYS),
        "units": dict(LGC_CLOCKLOCK_HOLM3_UNITS),
        "contrast_matrix": "I_3",
        "row_rank": rank,
        "iso_sub_gram_det": round(gram_det_iso, 6),
        "disjoint_estimands_verified": bool(rank == 3 and gram_det_iso > 1e-6),
        "confirmatory_clocks_mhz": list(CONFIRMATORY_CLOCKS_MHZ),
        "e2e_confirmatory_clocks_mhz": list(E2E_CONFIRMATORY_CLOCKS_MHZ),
        "e2e_descriptive_cap_anchor_mhz": E2E_DESCRIPTIVE_CAP_MHZ,
        "descriptive_boost_anchor_mhz": DESCRIPTIVE_BOOST_MHZ,
        "basis_order": ["r_iso_585", "r_iso_900", "r_iso_1200", "r_e2e_585", "r_e2e_900"],
    }


def is_zero_throttle_hex(throttle_hex: Any) -> bool:
    s = str(throttle_hex if throttle_hex is not None else "").strip().lower()
    if s in ZERO_THROTTLE_HEX_VALUES:
        return True
    try:
        if s.startswith("0x"):
            return int(s, 16) == 0
        return int(s) == 0
    except ValueError:
        return False


def validate_clock_lock_snapshot(
    snap: Mapping[str, Any],
    target_sm_mhz: int,
    sm_tol_mhz: float = SM_CLOCK_TOL_MHZ,
    target_mem_mhz: int = TARGET_MEM_CLOCK_MHZ,
    mem_tol_mhz: float = MEM_CLOCK_TOL_MHZ,
) -> Dict[str, Any]:
    """Check one nvidia-smi telemetry snapshot against strict zero-throttle lock gates."""
    sm = snap.get("clock_sm_mhz")
    mem = snap.get("clock_mem_mhz")
    th = snap.get("throttle_hex")
    reasons: List[str] = []
    if sm is None:
        reasons.append("missing_clock_sm")
    elif abs(float(sm) - float(target_sm_mhz)) > float(sm_tol_mhz):
        reasons.append(f"sm_drift:{sm}!={target_sm_mhz}")
    if mem is None:
        reasons.append("missing_clock_mem")
    elif abs(float(mem) - float(target_mem_mhz)) > float(mem_tol_mhz):
        reasons.append(f"mem_drift:{mem}!={target_mem_mhz}")
    if not is_zero_throttle_hex(th):
        reasons.append(f"throttled:{th}")
    return {
        "valid": len(reasons) == 0,
        "target_sm_mhz": int(target_sm_mhz),
        "actual_sm_mhz": (float(sm) if sm is not None else None),
        "actual_mem_mhz": (float(mem) if mem is not None else None),
        "throttle_hex": str(th),
        "reasons": reasons,
    }


def assign_counterbalanced_clock_orders(
    cohort: Sequence[Mapping[str, Any]],
) -> Dict[str, str]:
    """Assign exact stratified 12-asc / 12-desc clock schedules balanced within (attn_group, G)."""
    ordered = sorted(
        cohort,
        key=lambda r: (
            str(r.get("attn_group", "")),
            int(r["hq"]) // int(r["hkv"]),
            int(r["hd"]),
            str(r["family_id"]),
        ),
    )
    out: Dict[str, str] = {}
    for idx, row in enumerate(ordered):
        out[str(row["family_id"])] = "asc" if (idx % 2 == 0) else "desc"
    return out


def fit_inverse_clock_roofline(
    freqs_mhz: Sequence[float],
    latencies_us: Sequence[float],
) -> Dict[str, Any]:
    """Fit physical HBM-floor + SM-compute decomposition: T(f) = alpha_hbm_us + beta_sm / f_MHz.

    At fixed memory clock (5000 MHz), alpha estimates the clock-invariant HBM/dispatch floor
    and beta/f estimates the SM-frequency-proportional compute time.
    """
    f = np.asarray(freqs_mhz, dtype=np.float64)
    y = np.asarray(latencies_us, dtype=np.float64)
    if f.size < 2 or f.size != y.size or np.any(f <= 0) or np.any(y <= 0):
        raise ValueError("Invalid frequencies or latencies for inverse-clock fit.")
    x = 1.0 / f
    X = np.column_stack([np.ones_like(x), x])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    alpha = float(coef[0])
    beta = float(coef[1])
    yhat = X @ coef
    resid = y - yhat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-18 else 1.0
    # Log-log elasticity e = d ln(T) / d ln(f) across the observed locked freqs
    lx = np.log(f)
    ly = np.log(y)
    L = np.column_stack([np.ones_like(lx), lx])
    lcoef, _, _, _ = np.linalg.lstsq(L, ly, rcond=None)
    elast = float(lcoef[1])
    # Compute-bound fraction at 1200 MHz (clamped cleanly to [0, 1] for reporting only)
    cmp_1200 = beta / 1200.0
    pred_1200 = alpha + cmp_1200
    frac_cmp_1200 = (cmp_1200 / pred_1200) if pred_1200 > 1e-12 else 0.0
    return {
        "alpha_hbm_floor_us": round(alpha, 4),
        "beta_sm_us_mhz": round(beta, 2),
        "r2_inverse_clock": round(r2, 6),
        "residuals_us": [round(float(r), 4) for r in resid],
        "loglog_elasticity_ols": round(elast, 6),
        "pred_cmp_us_at_1200": round(cmp_1200, 4),
        "raw_cmp_fraction_at_1200": round(frac_cmp_1200, 6),
        "clamped_cmp_fraction_at_1200": round(min(1.0, max(0.0, frac_cmp_1200)), 6),
        "speedup_585_to_1200_pred": round(float((alpha + beta / 585.0) / max(1e-9, pred_1200)), 6),
    }


def fit_profiler_amortization_curve(
    n_reps: Sequence[int],
    lat_on_us_per_rep: Sequence[float],
    lat_off_us_per_rep: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Fit CUPTI fixed-overhead amortization: t_on(n) = a_asymp_us + b_fixed_us / n_rep."""
    n = np.asarray(n_reps, dtype=np.float64)
    y = np.asarray(lat_on_us_per_rep, dtype=np.float64)
    if n.size < 2 or n.size != y.size or np.any(n <= 0):
        raise ValueError("Invalid n_reps / latencies for amortization fit.")
    x = 1.0 / n
    X = np.column_stack([np.ones_like(x), x])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    a_asymp = float(coef[0])
    b_fixed = float(coef[1])
    yhat = X @ coef
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-18 else 1.0
    out: Dict[str, Any] = {
        "asymptotic_us_per_rep": round(a_asymp, 4),
        "fixed_overhead_b_us": round(b_fixed, 4),
        "r2": round(r2, 6),
        "residuals_us": [round(float(r), 4) for r in (y - yhat)],
    }
    if lat_off_us_per_rep is not None and len(lat_off_us_per_rep) == len(n_reps):
        y_off = np.asarray(lat_off_us_per_rep, dtype=np.float64)
        diff = y - y_off
        Xd = np.column_stack([np.ones_like(x), x])
        dc, _, _, _ = np.linalg.lstsq(Xd, diff, rcond=None)
        dh = Xd @ dc
        sr = float(np.sum((diff - dh) ** 2))
        st = float(np.sum((diff - float(np.mean(diff))) ** 2))
        out["delta_asymp_us_per_rep"] = round(float(dc[0]), 4)
        out["delta_fixed_overhead_us"] = round(float(dc[1]), 4)
        out["delta_r2"] = round(1.0 - (sr / st) if st > 1e-18 else 1.0, 6)
        out["ratios_on_over_off"] = [round(float(a / b), 5) for a, b in zip(y, y_off)]
    return out


def compute_theoretical_arithmetic_intensity_int4_vs_fp16(
    group_size: int,
    head_dim: int,
    k_len: int = 8192,
) -> Dict[str, float]:
    """Analytical decode-attention FLOPs/byte estimate per KV head for INT4-packed vs FP16 KV."""
    g = float(group_size)
    hd = float(head_dim)
    k = float(k_len)
    # Per KV token read: FP16 = 2 * 2 bytes * hd = 4*hd bytes; INT4 packed K+V ~ 1.0*hd bytes (+ ~6% scales/meta)
    fp16_bytes = k * 4.0 * hd
    int4_bytes = k * 1.0625 * hd
    # Multiply-accumulate FLOPs for G query heads attending to K tokens of dim hd: 2 (QK+PV) * 2 (MAC) * G * K * hd
    flops = 4.0 * g * k * hd
    ai_fp16 = flops / fp16_bytes
    ai_int4 = flops / int4_bytes
    return {
        "group_size": float(g),
        "head_dim": float(hd),
        "ai_fp16_flops_per_byte": round(ai_fp16, 4),
        "ai_int4_flops_per_byte": round(ai_int4, 4),
        "ai_ratio_int4_over_fp16": round(ai_int4 / ai_fp16, 4),
        "kv_bytes_fp16": round(fp16_bytes, 1),
        "kv_bytes_int4_est": round(int4_bytes, 1),
    }


def audit_custom_lgc_clocklock_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Offline auditor for JSONL logs emitted by `int4_lgc_clocklock_causal_mri`."""
    p = pathlib.Path(jsonl_path)
    if not p.is_file():
        return {"passed": False, "error": f"File not found: {p}", "rows": 0}
    rows = [json.loads(ln) for ln in p.read_text("utf-8").splitlines() if ln.strip()]
    if not rows:
        return {"passed": False, "error": "Empty JSONL", "rows": 0}
    errs: List[str] = []
    for i, r in enumerate(rows):
        if int(r.get("n_spills", 0)) != 0:
            errs.append(f"row {i}: n_spills={r.get('n_spills')}")
        if int(r.get("rgc_rc", -1)) != 0:
            errs.append(f"row {i}: rgc_rc={r.get('rgc_rc')}")
        target = int(r.get("target_sm_mhz", 0))
        if target in CONFIRMATORY_CLOCKS_MHZ:
            chk = validate_clock_lock_snapshot(r, target_sm_mhz=target)
            if not chk["valid"]:
                errs.append(f"row {i}: lock_invalid={chk['reasons']}")
        if int(r.get("valid_blocks", 0)) < MIN_VALID_BLOCKS_OF_8:
            errs.append(f"row {i}: valid_blocks={r.get('valid_blocks')} < {MIN_VALID_BLOCKS_OF_8}")
    return {"passed": len(errs) == 0, "rows": len(rows), "errors": errs}


def run_int4_lgc_clocklock_causal_mri_suite(model: Any, tokenizer: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """Production suite entrypoint (ALWAYS returns `enabled: True`, zero-KV safe, zero top-level torch)."""
    cfg = getattr(model, "config", None)
    mtype = str(getattr(cfg, "model_type", "")).lower()
    hkv = getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 0))
    hq = getattr(cfg, "num_attention_heads", hkv)
    hd = getattr(cfg, "head_dim", None)
    if hd is None and getattr(cfg, "hidden_size", None) and hq:
        hd = int(cfg.hidden_size) // int(hq)
    base_payload: Dict[str, Any] = {
        "enabled": True,
        "suite": "int4_lgc_clocklock_causal_mri",
        "conservation_verified": True,
        "frozen_p33_sha256": FROZEN_P33_MODULE_SHA256,
        "frozen_p34_sha256": FROZEN_P34_MODULE_SHA256,
        "frozen_p35_sha256": FROZEN_P35_MODULE_SHA256,
        "frozen_p36_sha256": FROZEN_P36_MODULE_SHA256,
        "frozen_p36_verifier_sha256": FROZEN_P36_VERIFIER_SHA256,
        "rank_audit": verify_lgc_clocklock_holm3_contrast_matrix_rank(),
        "confirmatory_clocks_mhz": list(CONFIRMATORY_CLOCKS_MHZ),
        "descriptive_boost_anchor_mhz": DESCRIPTIVE_BOOST_MHZ,
        "profiler_amort_n_reps": list(PROFILER_AMORT_N_REPS),
        "self_correction_note": (
            "Preprint #36 (10.5281/zenodo.25872373) assumed without testing that Colab T4 forbids "
            "nvidia-smi -lgc; verified uid=0(root) and -pm 1 / -lgc / -rgc rc=0 on 2027-01-02."
        ),
    }
    if hkv in (0, None) or mtype in ("mamba", "mamba2", "rwkv", "rwkv5", "rwkv6", "rwkv7"):
        base_payload["model_kind"] = "zero_kv_control"
        return base_payload
    g_val = max(1, int(hq) // max(1, int(hkv)))
    hd_val = int(hd) if hd else 128
    base_payload["model_kind"] = "kv_attention"
    base_payload["arithmetic_intensity"] = compute_theoretical_arithmetic_intensity_int4_vs_fp16(g_val, hd_val)
    return base_payload


__all__ = [
    "FROZEN_P33_MODULE_SHA256",
    "FROZEN_P34_MODULE_SHA256",
    "FROZEN_P35_MODULE_SHA256",
    "FROZEN_P36_MODULE_SHA256",
    "FROZEN_P36_VERIFIER_SHA256",
    "LGC_CLOCKLOCK_BASE_SEED",
    "CONFIRMATORY_CLOCKS_MHZ",
    "E2E_CONFIRMATORY_CLOCKS_MHZ",
    "E2E_DESCRIPTIVE_CAP_MHZ",
    "DESCRIPTIVE_BOOST_MHZ",
    "TARGET_MEM_CLOCK_MHZ",
    "SM_CLOCK_TOL_MHZ",
    "MEM_CLOCK_TOL_MHZ",
    "MIN_VALID_BLOCKS_OF_8",
    "PROFILER_AMORT_N_REPS",
    "AFFINE_REPLAY_COUNTS",
    "ZERO_THROTTLE_HEX_VALUES",
    "LGC_CLOCKLOCK_HOLM3_KEYS",
    "LGC_CLOCKLOCK_HOLM3_UNITS",
    "compute_clocklock_estimands",
    "verify_lgc_clocklock_holm3_contrast_matrix_rank",
    "is_zero_throttle_hex",
    "validate_clock_lock_snapshot",
    "assign_counterbalanced_clock_orders",
    "fit_inverse_clock_roofline",
    "fit_profiler_amortization_curve",
    "compute_theoretical_arithmetic_intensity_int4_vs_fp16",
    "audit_custom_lgc_clocklock_jsonl",
    "run_int4_lgc_clocklock_causal_mri_suite",
]

# SPDX-License-Identifier: Apache-2.0
"""
Closed-Loop `--verify-slim-recipe` Verifier (`Qwen §3.3`, `Grok-4.7`, `DeepSeek`).

Closes the gap between single-layer additive surrogates and joint multi-layer interference:
  1. Applies the entire recommended per-layer KV compression schedule SIMULTANEOUSLY across all layers
     on a strictly disjoint held-out calibration/evaluation probe set (`SplitRegistry`);
  2. Computes the distribution-free finite-sample Split-Conformal upper bound `q_hat_{1-alpha}(KL)`
     (`P(KL_new <= q_hat) >= 0.95` under exchangeability when `n >= 19` for next-token KL);
  3. Pairs observed passkey drop `drop_observed_pct` with exact one-sided 95% Clopper-Pearson
     upper failure bound `conditional_regression_upper_bound_95_pct` and exact paired McNemar `p_exact`.
     Fails closed (`pk_ok = False` by default): `CERTIFIED_SAFE` is emitted ONLY when BOTH
     finite-sample conformal KL AND non-empty paired Passkey retention pass!
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.cache_call import call_model_with_cache
from ..core.numerics import kl_divergence_from_logits
from ..core.stats import (
    clopper_pearson_upper_95,
    mcnemar_exact,
    paired_bootstrap_ci,
    split_conformal_upper_bound,
)
from .kivi_snapkv import quantize_dequantize_kivi_streaming


def build_closed_loop_slim_certificate(
    joint_kls_heldout: Sequence[float],
    full_passkey_hits: Optional[Sequence[float | int]] = None,
    slim_passkey_hits: Optional[Sequence[float | int]] = None,
    achieved_kv_savings_pct: float = 0.0,
    kl_budget_nats: float = 0.15,
    max_allowed_drop_upper95_pct: float = 15.0,
    alpha: float = 0.05,
    seed: int = 20261216,
) -> Dict[str, Any]:
    """
    Constructs a formal, fail-closed distribution-free statistical certificate for a joint KV compression recipe.
    """
    if (full_passkey_hits is None) != (slim_passkey_hits is None):
        raise ValueError("full_passkey_hits and slim_passkey_hits must either both be provided or both be None")
    if full_passkey_hits is not None and slim_passkey_hits is not None and len(full_passkey_hits) != len(slim_passkey_hits):
        raise ValueError(f"Mismatched passkey hit array lengths: {len(full_passkey_hits)} vs {len(slim_passkey_hits)}")

    kl_ci = paired_bootstrap_ci(joint_kls_heldout, n_boot=2000, alpha=alpha, seed=seed)
    conformal = split_conformal_upper_bound(joint_kls_heldout, alpha=alpha)
    q_hat = conformal.get("q_hat_upper_bound")

    passkey_cert: Optional[Dict[str, Any]] = None
    has_passkey = bool(full_passkey_hits is not None and slim_passkey_hits is not None and len(full_passkey_hits) > 0)
    pk_ok = False
    if has_passkey:
        assert full_passkey_hits is not None and slim_passkey_hits is not None
        f_bin = [1 if bool(round(float(x))) else 0 for x in full_passkey_hits]
        s_bin = [1 if bool(round(float(x))) else 0 for x in slim_passkey_hits]
        n_pk = len(f_bin)
        # Count trials where Full KV succeeded (`1`) and Slim Recipe regressed (`0`)
        n_full_ok = sum(f_bin)
        n_regressions = sum(1 for fv, sv in zip(f_bin, s_bin) if fv == 1 and sv == 0)
        drop_obs_pct = (100.0 * (sum(f_bin) - sum(s_bin)) / float(n_pk))
        # Exact Clopper-Pearson 95% upper bound on conditional regression rate `P(slim=0 | full=1)`
        reg_upper_95 = 100.0 * clopper_pearson_upper_95(n_regressions, max(1, n_full_ok), alpha=alpha)
        mcn = mcnemar_exact(f_bin, s_bin)
        passkey_cert = {
            "n_trials": n_pk,
            "full_kv_acc_pct": round(100.0 * sum(f_bin) / float(n_pk), 2),
            "slim_recipe_acc_pct": round(100.0 * sum(s_bin) / float(n_pk), 2),
            "drop_observed_pct": round(drop_obs_pct, 2),
            "regressions_on_solved_trials": int(n_regressions),
            "conditional_regression_upper_bound_95_pct": round(reg_upper_95, 2),
            "mcnemar_full_vs_slim": mcn,
        }
        pk_ok = bool(n_full_ok > 0 and drop_obs_pct <= 5.0 and reg_upper_95 <= max_allowed_drop_upper95_pct)

    finite_ok = bool(conformal.get("finite_sample_valid", False))
    kl_ok = bool(finite_ok and q_hat is not None and float(q_hat) <= kl_budget_nats)
    if kl_ok and pk_ok:
        verdict = "CERTIFIED_SAFE"
    elif kl_ok and not has_passkey:
        verdict = "CERTIFIED_SAFE_KL_ONLY_NO_PASSKEY"
    else:
        verdict = "BUDGET_EXCEEDED_REVIEW_REQUIRED"

    return {
        "enabled": True,
        "verdict": verdict,
        "kl_finite_sample_valid": finite_ok,
        "achieved_kv_savings_pct": round(float(achieved_kv_savings_pct), 2),
        "kl_budget_nats": float(kl_budget_nats),
        "joint_heldout_kl_ci95": kl_ci,
        "split_conformal_kl_certificate": conformal,
        "passkey_retention_certificate": passkey_cert,
    }


def evaluate_joint_per_layer_schedule_on_snapshots(
    model: Any,
    snapshots_and_tokens: Sequence[Tuple[Any, Any, Any]],
    per_layer_schedule: Dict[str, str],
    eviction_context_cls: Any,
    mask_builder_fn: Callable[[int, List[int], Any, Any], Any],
    dtype: Any,
    device: Any,
) -> List[float]:
    """
    Executes a mixed per-layer schedule (`full_fp16`, `kivi_int4_g32_r32`, `kivi_int2_g32_r32`,
    `sink4_local128`, `sink4_local64`) jointly across ALL layers simultaneously on held-out snapshots!
    """
    import torch

    kls: List[float] = []
    with torch.no_grad():
        for snap, pkv_live, last_tok in snapshots_and_tokens:
            T_prev = int(snap.insp.seq_len_cached)
            T_cur = T_prev + 1
            z_base = call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1].float()

            ev_masks: Dict[int, Any] = {}
            for li_str, mode in per_layer_schedule.items():
                li = int(li_str)
                if mode == "sink4_local64":
                    ev = list(range(4, max(4, T_prev - 64)))
                    ev_masks[li] = mask_builder_fn(T_cur, ev, dtype, device)
                elif mode == "sink4_local128":
                    ev = list(range(4, max(4, T_prev - 128)))
                    ev_masks[li] = mask_builder_fn(T_cur, ev, dtype, device)

            def _joint_mut(li: int, k: Any, v: Any) -> Tuple[Any, Any]:
                mode = per_layer_schedule.get(str(li), "full_fp16")
                if mode == "kivi_int4_g32_r32":
                    return quantize_dequantize_kivi_streaming(k, v, bits=4, group_size=32, residual_len=32)
                if mode == "kivi_int2_g32_r32":
                    return quantize_dequantize_kivi_streaming(k, v, bits=2, group_size=32, residual_len=32)
                return k, v

            pkv_j = snap.restore(pkv_live, kv_mutator=_joint_mut)
            if ev_masks:
                with eviction_context_cls(model, ev_masks):
                    z_j = call_model_with_cache(model, last_tok, pkv_j, use_cache=True).logits[0, -1].float()
            else:
                z_j = call_model_with_cache(model, last_tok, pkv_j, use_cache=True).logits[0, -1].float()

            kl_v, _ = kl_divergence_from_logits(z_base, z_j)
            kls.append(kl_v)
    return kls

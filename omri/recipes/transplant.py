# SPDX-License-Identifier: Apache-2.0
"""
OMRI Transplant Planner (`omri.recipes.transplant`) — MRI-Guided `Attention -> O(1) Matrix-Recurrent`
Graft Schedule & Harmonic Octave Timescale Banding.

Vendor-neutral planner converting Transformer / Hybrid checkpoints into `O(1)` constant-memory
matrix-recurrent architectures (`RWKV-7 DPLR` / linear state-space hybrids) using OMRI causal
linearizability rankings, 3-Wave progressive conversion schedules, and infra-slow clamped octaves.
Pure `NumPy` core (`torch` optional for `build_harmonic_octave_w0`).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Tuple

from .._version import __version__


def build_harmonic_octave_w0(
    num_heads: int,
    head_dim: int,
    octave_shares: Tuple[float, float, float] = (0.375, 0.375, 0.250),
    flat_mode: bool = False,
) -> Tuple[Any, Any]:
    """Returns `(w0_init [H, D], w_upper_clamp [H, D])` with `d = exp(-exp(w))` (`w = -ln(tau)`)."""
    import torch

    if flat_mode:
        return torch.full((num_heads, head_dim), -3.8, dtype=torch.float32), torch.full((num_heads, head_dim), 0.5, dtype=torch.float32)

    h1 = max(1, int(round(num_heads * octave_shares[0])))
    h2 = max(1, int(round(num_heads * octave_shares[1])))
    if h1 + h2 >= num_heads:
        h2 = max(1, num_heads - h1 - 1) if num_heads >= 3 else 0
    h3 = max(0, num_heads - h1 - h2)

    w0 = torch.empty((num_heads, head_dim), dtype=torch.float32)
    wc = torch.empty((num_heads, head_dim), dtype=torch.float32)
    idx = 0
    for count, tau_lo, tau_hi, clamp_tau in (
        (h1, 2.0, 16.0, 1.5),
        (h2, 32.0, 512.0, 8.0),
        (h3, 1024.0, 65536.0, 1024.0),
    ):
        for k in range(count):
            frac = float(k) / float(max(count - 1, 1))
            tau = tau_lo * ((tau_hi / tau_lo) ** frac)
            w0[idx + k, :] = -math.log(tau)
            wc[idx + k, :] = -math.log(clamp_tau)
        idx += count
    return w0, wc


def compile_omri_transplant_blueprint(
    unified_rep: Mapping[str, Any],
    target_mode: str = "pure_o1",
) -> Dict[str, Any]:
    """
    Compiles an MRI-guided `Attention -> O(1) Matrix-Recurrent` 3-Wave transplant blueprint.
    Accepts `target_mode` in `{"pure_o1", "hybrid_9to1"}` (plus alias `"arkon_pure_o1"`).
    """
    norm_mode = "pure_o1" if target_mode in ("pure_o1", "arkon_pure_o1") else target_mode
    if norm_mode not in ("pure_o1", "hybrid_9to1"):
        raise ValueError(f"Unsupported target_mode `{target_mode}`; expected 'pure_o1' or 'hybrid_9to1'")

    pp = unified_rep.get("unified_physical_passport") or {}
    layer_rep = unified_rep.get("standalone_omri_layer_report") or {}
    jts = unified_rep.get("per_layer_joint_tomography") or []

    model_id = str(unified_rep.get("model_id") or pp.get("model_id") or "unknown")
    total_params = int(pp.get("total_parameters") or layer_rep.get("total_parameters") or 0)
    n_layers = int(pp.get("n_total_layers") or layer_rep.get("n_layers") or max(1, len(jts)))
    n_kv_layers = int(pp.get("n_attention_kv_layers") or sum(1 for r in jts if r.get("has_kv_cache")))
    n_rec_layers = int(pp.get("n_recurrent_state_layers") or max(0, n_layers - n_kv_layers))
    d_model = int(layer_rep.get("hidden_size") or 2048)
    head_dim = 64
    n_wkv_heads = max(1, d_model // head_dim)

    kv_kib_tok = float(pp.get("kv_growth_kib_per_token") or 0.0)
    state_2k_mib = float(pp.get("operational_state_mib_at_2048_b1") or 0.0)
    donor_rec_mib = max(0.0, state_2k_mib - (kv_kib_tok * 2048.0) / 1024.0)

    kv_rows = [r for r in jts if r.get("has_kv_cache")]
    max_ev_kl = max([float(((r.get("kv_cache_operational_physics") or {}).get("long_kv_eviction_kl_mean")) or 0.0) for r in kv_rows] or [1e-6])
    max_res_kl = max([float(((r.get("weights_and_causal_anatomy") or {}).get("causal_resample_kl_mean")) or 0.0) for r in kv_rows] or [1e-6])

    scored_kv_layers: List[Dict[str, Any]] = []
    for r in kv_rows:
        li = int(r["layer_idx"])
        wa = r.get("weights_and_causal_anatomy") or {}
        kp = r.get("kv_cache_operational_physics") or {}
        ev_kl = float(kp.get("long_kv_eviction_kl_mean") or 0.0)
        zomb = float(kp.get("persistent_32step_per_head_zombie_kv_pct") or 50.0) / 100.0
        hydra = float(wa.get("hydra_self_repair_ratio") if wa.get("hydra_self_repair_ratio") is not None else 0.85)
        res_kl = float(wa.get("causal_resample_kl_mean") or 0.0)

        ev_ease = 1.0 - min(1.0, ev_kl / max(max_ev_kl, 1e-6))
        res_ease = 1.0 - min(1.0, res_kl / max(max_res_kl, 1e-6))
        ease_score = round(0.45 * ev_ease + 0.25 * zomb + 0.20 * hydra + 0.10 * res_ease, 4)

        is_pillar = bool(r.get("is_long_range_retrieval_pillar")) or (ev_kl >= 0.55 * max_ev_kl and max_ev_kl > 0.004)
        if is_pillar:
            octaves = (0.25, 0.25, 0.50)
            ext_socket = "EXACT_SUFFIX_PLUS_SEMANTIC_SOCKET"
        elif ev_ease >= 0.70:
            octaves = (0.50, 0.35, 0.15)
            ext_socket = "NONE_INTERNAL_RECURRENT_SUFFICIENT"
        else:
            octaves = (0.375, 0.375, 0.25)
            ext_socket = "NONE_INTERNAL_RECURRENT_SUFFICIENT"

        h1 = max(1, int(round(n_wkv_heads * octaves[0])))
        h2 = max(1, int(round(n_wkv_heads * octaves[1])))
        h3 = max(1, n_wkv_heads - h1 - h2)
        h1 = max(0, n_wkv_heads - h2 - h3)
        scored_kv_layers.append(
            {
                "layer_idx": li,
                "layer_1based": li + 1,
                "donor_functional_role": r.get("functional_role"),
                "linearization_ease_score": ease_score,
                "donor_long_kv_eviction_kl_nats": round(ev_kl, 5),
                "donor_zombie_kv_pct": round(zomb * 100.0, 2),
                "donor_hydra_self_repair": round(hydra, 4),
                "harmonic_octave_heads": {
                    "octave1_fast_tau_2_to_16": h1,
                    "octave2_mid_tau_32_to_512": h2,
                    "octave3_infraslow_tau_1024_to_65536_clamped": h3,
                },
                "external_retrieval_socket": ext_socket,
            }
        )

    ranked_easy = sorted(scored_kv_layers, key=lambda x: x["linearization_ease_score"], reverse=True)
    if n_kv_layers == 0:
        graft_targets: List[int] = []
        kept_kv_targets: List[int] = []
        waves: Dict[str, List[int]] = {"wave1_easy_local": [], "wave2_mid_horizon": [], "wave3_pillar_with_socket": []}
    elif norm_mode == "pure_o1":
        graft_targets = sorted(x["layer_idx"] for x in ranked_easy)
        kept_kv_targets = []
        c1 = max(1, len(ranked_easy) // 2)
        c2 = max(c1, int(round(len(ranked_easy) * 0.80)))
        waves = {
            "wave1_easy_local": sorted(x["layer_idx"] for x in ranked_easy[:c1]),
            "wave2_mid_horizon": sorted(x["layer_idx"] for x in ranked_easy[c1:c2]),
            "wave3_pillar_with_socket": sorted(x["layer_idx"] for x in ranked_easy[c2:]),
        }
    else:
        n_keep = max(1, int(round(0.10 * n_layers)))
        n_graft = max(0, len(ranked_easy) - n_keep)
        graft_targets = sorted(x["layer_idx"] for x in ranked_easy[:n_graft])
        kept_kv_targets = sorted(x["layer_idx"] for x in ranked_easy[n_graft:])
        c1 = max(1, n_graft // 2) if n_graft else 0
        waves = {
            "wave1_easy_local": sorted(x["layer_idx"] for x in ranked_easy[:c1]),
            "wave2_mid_horizon": sorted(x["layer_idx"] for x in ranked_easy[c1:n_graft]),
            "wave3_pillar_with_socket": [],
        }

    # Exact FP16 DPLR matrix state budget: `n_graft * H * D * D * 2 bytes`
    graft_state_mib_fp16 = (len(graft_targets) * n_wkv_heads * head_dim * head_dim * 2.0) / (1024.0 ** 2)
    retained_kv_kib_tok = kv_kib_tok * (float(len(kept_kv_targets)) / float(max(n_kv_layers, 1))) if n_kv_layers > 0 else 0.0
    donor_128k_b16_gib = (kv_kib_tok * 131072.0 * 16.0) / (1024.0 ** 2) + (donor_rec_mib * 16.0) / 1024.0
    target_128k_b16_gib = (retained_kv_kib_tok * 131072.0 * 16.0) / (1024.0 ** 2) + ((donor_rec_mib + graft_state_mib_fp16) * 16.0) / 1024.0

    return {
        "suite_module": "omri_transplant_planner",
        "instrument_version": __version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": model_id,
        "target_mode": norm_mode,
        "total_parameters": total_params,
        "n_total_layers": n_layers,
        "n_donor_kv_layers": n_kv_layers,
        "n_donor_recurrent_layers": n_rec_layers,
        "n_layers_to_graft_o1": len(graft_targets),
        "n_layers_retained_kv": len(kept_kv_targets),
        "graft_target_layers": graft_targets,
        "retained_kv_layers": kept_kv_targets,
        "three_wave_schedule": waves,
        "memory_projection": {
            "wkv_heads_per_graft_layer": n_wkv_heads,
            "wkv_head_dim": head_dim,
            "graft_constant_state_mib_b1_fp16": round(graft_state_mib_fp16, 3),
            "donor_kv_kib_per_token": round(kv_kib_tok, 3),
            "target_kv_kib_per_token": round(retained_kv_kib_tok, 3),
            "donor_state_gib_at_128k_b16": round(donor_128k_b16_gib, 3),
            "target_state_gib_at_128k_b16": round(target_128k_b16_gib, 3),
            "state_memory_savings_at_128k_b16_pct": round(100.0 * (1.0 - target_128k_b16_gib / max(donor_128k_b16_gib, 1e-9)), 2) if donor_128k_b16_gib > 1e-9 else 0.0,
        },
        "distillation_protocol": {
            "phase1": "Cold-chunk harmonic octave alignment (S_0 = 0, FFN/backbone frozen)",
            "phase2": "Stateful Stream Carry (S_0_next = detach(S_end_prev), p_cold_reset = 0.08)",
            "infraslow_decay_clamp": "w_upper_clamp = -ln(1024) on Octave 3 heads",
        },
        "per_kv_layer_ranking": ranked_easy,
    }

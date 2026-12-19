# SPDX-License-Identifier: Apache-2.0
"""
OMRI Honest Multi-Model Atlas (`omri.report.atlas_multi`) — 6-Axis Physics Leaderboard.

Ranks 1..N Unified OMRI JSON reports purely from causal, spectral, byte, and compression
measurements across 3 deployment profiles (`Universal Balanced`, `Edge 8 GiB @ 32K`,
`Server 80 GiB B=16 @ 128K`), rendering JSON, Markdown, and zero-CDN offline HTML.
"""

from __future__ import annotations

import html
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .._version import __version__

BALANCED_WEIGHTS: Dict[str, float] = {
    "context_and_retrieval": 0.25,
    "vram_operational_efficiency": 0.25,
    "weight_spectral_integrity": 0.15,
    "compression_and_healing": 0.15,
    "causal_layer_utilization": 0.10,
    "residual_stream_coherence": 0.10,
}

EDGE_8GB_WEIGHTS: Dict[str, float] = {
    "context_and_retrieval": 0.22,
    "vram_operational_efficiency": 0.38,
    "weight_spectral_integrity": 0.10,
    "compression_and_healing": 0.18,
    "causal_layer_utilization": 0.06,
    "residual_stream_coherence": 0.06,
}

SERVER_80GB_B16_WEIGHTS: Dict[str, float] = {
    "context_and_retrieval": 0.30,
    "vram_operational_efficiency": 0.28,
    "weight_spectral_integrity": 0.14,
    "compression_and_healing": 0.12,
    "causal_layer_utilization": 0.08,
    "residual_stream_coherence": 0.08,
}


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _grade_from_score(score: float) -> str:
    if score >= 82.0:
        return "AAA"
    if score >= 74.0:
        return "AA"
    if score >= 66.0:
        return "A"
    if score >= 56.0:
        return "B"
    return "C"


def _extract_passkey_full_acc(unified_rep: Mapping[str, Any]) -> Optional[float]:
    pp = unified_rep.get("unified_physical_passport") or {}
    acc = pp.get("passkey_8key_full_kv_acc_pct")
    if isinstance(acc, (int, float)):
        return float(acc)
    by_lag = (((unified_rep.get("standalone_omri_layer_report") or {}).get("multikey_passkey_retrieval_curve")) or {}).get("by_lag") or {}
    for preferred_lag in ("512", "1024", "256", "2048"):
        if preferred_lag in by_lag and isinstance(by_lag[preferred_lag].get("accuracy_pct"), (int, float)):
            return float(by_lag[preferred_lag]["accuracy_pct"])
    if by_lag:
        vals = [float(v["accuracy_pct"]) for v in by_lag.values() if isinstance(v, Mapping) and "accuracy_pct" in v]
        if vals:
            return float(np.mean(vals))
    return None


def evaluate_unified_model_passport(unified_rep: Mapping[str, Any]) -> Dict[str, Any]:
    """Computes the 6 physical axes (`0..100`), 3 hardware profiles, and feasibility flags."""
    pp = unified_rep.get("unified_physical_passport") or {}
    bp = unified_rep.get("unified_slim_and_transplant_blueprint") or {}
    layer_rep = unified_rep.get("standalone_omri_layer_report") or {}
    kv_rep = unified_rep.get("standalone_omri_kv_cache_report") or {}

    model_id = str(unified_rep.get("model_id") or pp.get("model_id") or "unknown")
    total_params = int(pp.get("total_parameters") or layer_rep.get("total_parameters") or 0)
    n_layers = int(pp.get("n_total_layers") or layer_rep.get("n_layers") or 1)
    n_kv_layers = int(pp.get("n_attention_kv_layers", 0))
    n_rec_layers = int(pp.get("n_recurrent_state_layers", max(0, n_layers - n_kv_layers)))
    d_model = int(layer_rep.get("hidden_size") or 2048)

    # Axis 1: Context & Long-Range Retrieval
    d50 = float(pp.get("causal_memory_horizon_delta50_tokens") or 0.0)
    d90 = float(pp.get("causal_memory_horizon_delta90_tokens") or 0.0)
    k_nats = ((layer_rep.get("level2_causal_memory_kernel") or {}).get("K_KL_nats")) or {}
    nonlocal_sum = sum(float(v) for k, v in k_nats.items() if str(k).isdigit() and int(k) >= 4)
    far_sum = sum(float(v) for k, v in k_nats.items() if str(k).isdigit() and int(k) >= 256)
    far_tail_share = (far_sum / nonlocal_sum) if nonlocal_sum > 1e-9 else 0.0
    pk_full = _extract_passkey_full_acc(unified_rep)
    pk_norm = _clip01(((pk_full if pk_full is not None else 12.5) - 12.5) / 87.5)
    s_ctx = round(100.0 * (0.65 * pk_norm + 0.20 * _clip01(math.log1p(max(0.0, d90)) / math.log1p(1024.0)) + 0.15 * _clip01(far_tail_share / 0.35)), 2)

    # Axis 2: Operational Memory Efficiency
    kv_kib_tok = float(pp.get("kv_growth_kib_per_token") or 0.0)
    state_2k_mib = float(pp.get("operational_state_mib_at_2048_b1") or 0.0)
    state_128k_b16_gib = float(pp.get("operational_state_gib_at_128k_b16") or 0.0)
    active_vram_pct = float(pp.get("active_kv_vram_efficiency_pct") if pp.get("active_kv_vram_efficiency_pct") is not None else 100.0)
    zombie_pct = float(pp.get("persistent_32step_zombie_kv_pct") or 0.0)
    sink_tax_pct = float(pp.get("softmax_sink_pos0_tax_pct") or 0.0)
    s_mem = round(100.0 * (0.50 / (1.0 + max(0.0, state_128k_b16_gib) / 16.0) + 0.35 * _clip01(active_vram_pct / 100.0) + 0.15 * _clip01(1.0 - sink_tax_pct / 100.0)), 2)

    # Axis 3: Weight Spectral Integrity
    l1_rows = layer_rep.get("level1_spectral_ranks") or []
    seq_ers = [float(r.get("seq_entropic_rank") or 0.0) for r in l1_rows if float(r.get("seq_entropic_rank") or 0.0) > 0]
    ffn_ers = [float(r.get("ffn_entropic_rank") or 0.0) for r in l1_rows if float(r.get("ffn_entropic_rank") or 0.0) > 0]
    mean_seq_er = float(np.mean(seq_ers)) if seq_ers else 0.0
    mean_ffn_er = float(np.mean(ffn_ers)) if ffn_ers else 0.0
    flags = unified_rep.get("forensic_anomaly_flags") or []
    collapsed_cnt = sum(1 for f in flags if f.get("flag") in ("SPECTRALLY_COLLAPSED_WEIGHT_LAYER", "NEAR_ZERO_CAUSAL_CONTRIBUTION_LAYER"))
    s_spec = round(100.0 * (0.45 * _clip01((mean_seq_er / max(float(d_model), 64.0)) / 0.45) + 0.35 * _clip01((mean_ffn_er / max(float(d_model), 64.0)) / 0.75) + 0.20 * _clip01(1.0 - float(collapsed_cnt) / max(float(n_layers), 1.0))), 2)

    # Axis 4: Compression & Self-Repair Resilience
    l45_rows = layer_rep.get("level4_5_causal_knockout_and_sparsity") or []
    hydras = [float(r.get("hydra_self_repair_ratio") or 0.0) for r in l45_rows]
    mean_hydra = float(np.mean(hydras)) if hydras else 0.5
    if n_kv_layers == 0:
        comp_ret, slim_headroom = 1.0, 1.0
    else:
        pk_int4 = pp.get("passkey_8key_asymmetric_int4_acc_pct")
        if isinstance(pk_int4, (int, float)) and pk_full and pk_full > 1e-6:
            comp_ret = _clip01(float(pk_int4) / float(pk_full))
        else:
            srg = (kv_rep.get("level_kv3_causal_kv_surgery") or {}).get("surgeries") or {}
            k4c = float(((srg.get("quant_K_int4_chan") or {}).get("kl_nats_ci95") or {}).get("mean", 0.05))
            v4t = float(((srg.get("quant_V_int4_tok") or {}).get("kl_nats_ci95") or {}).get("mean", 0.05))
            comp_ret = _clip01(math.exp(-2.0 * (k4c + v4t)))
        slim_headroom = _clip01(float(((bp.get("kv_cache_schedule") or {}).get("combined_pillar_window_plus_int4_kv_savings_pct")) or 0.0) / 100.0)
    s_comp = round(100.0 * (0.55 * comp_ret + 0.25 * _clip01(mean_hydra) + 0.20 * slim_headroom), 2)

    # Axis 5: Causal Layer Utilization
    sig_frac = _clip01(float(sum(1 for r in l45_rows if r.get("bh_significant_q001") is True)) / max(float(len(l45_rows)), 1.0)) if l45_rows else 0.0
    l3_rows = layer_rep.get("level3_raw_and_tuned_lens") or []
    late_lens_pct = float(np.mean([float(r.get("tuned_lens_gt_rank_pct") or 0.0) for r in l3_rows[max(0, len(l3_rows) - max(1, len(l3_rows) // 4)):]])) if l3_rows else 0.0
    s_causal = round(100.0 * (0.55 * sig_frac + 0.45 * _clip01((late_lens_pct - 80.0) / 20.0)), 2)

    # Axis 6: Residual Stream Coherence
    if l3_rows:
        raw_ranks = [float(r.get("raw_lens_gt_rank_pct") or 0.0) for r in l3_rows]
        mean_raw = float(np.mean(raw_ranks))
        drop_pp = float(sum(max(0.0, raw_ranks[i - 1] - raw_ranks[i]) for i in range(1, len(raw_ranks))))
        final_agree = float(l3_rows[-1].get("raw_lens_final_top1_agree_pct") or 0.0)
        res_coh = 0.45 * _clip01((mean_raw - 50.0) / 50.0) + 0.30 * _clip01(1.0 - drop_pp / 50.0) + 0.25 * _clip01(final_agree / 100.0)
    else:
        mean_raw, drop_pp, final_agree, res_coh = 0.0, 0.0, 0.0, 0.5
    piv_dict = layer_rep.get("level3_multilingual_en_pivot_logprob_gap") or {}
    piv_means = [float(np.mean(np.maximum(0.0, np.asarray(v, dtype=np.float64)))) for v in piv_dict.values() if isinstance(v, list) and v]
    mean_piv = float(np.mean(piv_means)) if piv_means else 0.0
    s_coh = round(100.0 * ((0.65 * res_coh + 0.35 * _clip01(math.exp(-0.22 * mean_piv))) if piv_means else res_coh), 2)

    axes = {
        "context_and_retrieval": s_ctx,
        "vram_operational_efficiency": s_mem,
        "weight_spectral_integrity": s_spec,
        "compression_and_healing": s_comp,
        "causal_layer_utilization": s_causal,
        "residual_stream_coherence": s_coh,
    }
    w_fn = lambda wm: round(sum(axes[k] * w for k, w in wm.items()), 2)
    bal = w_fn(BALANCED_WEIGHTS)
    edge_raw = w_fn(EDGE_8GB_WEIGHTS)
    srv_raw = w_fn(SERVER_80GB_B16_WEIGHTS)

    rec_const_mib = max(0.0, state_2k_mib - (kv_kib_tok * 2048.0) / 1024.0)
    edge_gib = round((total_params * 0.55) / (1024.0 ** 3) + (kv_kib_tok * 32768.0 / 1024.0 + rec_const_mib) / 1024.0, 3)
    srv_gib = round((total_params * 2.0) / (1024.0 ** 3) + state_128k_b16_gib, 3)
    fits_edge = edge_gib <= 7.2
    fits_srv = srv_gib <= 76.0

    badges: List[str] = []
    if n_kv_layers == 0:
        badges.append("ZERO_KV_O1")
    elif n_rec_layers > 0:
        badges.append(f"HYBRID_{n_rec_layers}_OF_{n_layers}_O1")
    if pk_full is not None and pk_full >= 95.0:
        badges.append("PASSKEY_GE_95")
    if sink_tax_pct >= 35.0:
        badges.append(f"HIGH_SINK_POS0_{round(sink_tax_pct, 1)}PCT")
    if not fits_srv:
        badges.append(f"OOM_80GB_B16_128K_{srv_gib}GIB")

    return {
        "model_id": model_id,
        "architecture_class": pp.get("architecture_class") or layer_rep.get("architecture_class"),
        "total_parameters": total_params,
        "total_parameters_b": round(total_params / 1e9, 2),
        "n_total_layers": n_layers,
        "n_attention_kv_layers": n_kv_layers,
        "n_recurrent_state_layers": n_rec_layers,
        "omri_honest_score": bal,
        "omri_grade": _grade_from_score(bal),
        "profile_scores": {
            "universal_balanced": bal,
            "edge_8gb_at_32k": edge_raw if fits_edge else round(edge_raw * (7.2 / max(edge_gib, 7.21)), 2),
            "server_80gb_b16_at_128k": srv_raw if fits_srv else round(srv_raw * (76.0 / max(srv_gib, 76.1)), 2),
        },
        "hardware_feasibility": {
            "edge_8gb_int4_plus_32k_state_gib": edge_gib,
            "fits_edge_8gb_at_32k": fits_edge,
            "server_80gb_fp16_plus_b16_128k_state_gib": srv_gib,
            "fits_server_80gb_b16_at_128k": fits_srv,
        },
        "six_physical_axes_0_to_100": axes,
        "raw_physical_measurements": {
            "passkey_8key_full_acc_pct": pk_full,
            "causal_horizon_delta50_tokens": int(d50),
            "causal_horizon_delta90_tokens": int(d90),
            "kv_growth_kib_per_token": round(kv_kib_tok, 2),
            "state_gib_at_128k_b16": round(state_128k_b16_gib, 3),
            "active_non_zombie_vram_pct": round(active_vram_pct, 2),
            "persistent_32step_zombie_kv_pct": round(zombie_pct, 2),
            "softmax_sink_pos0_tax_pct": round(sink_tax_pct, 2),
            "mean_hydra_self_repair_ratio": round(mean_hydra, 4),
            "mean_raw_lens_gt_rank_pct": round(mean_raw, 3),
            "raw_lens_nonmonotonic_drop_pp": round(drop_pp, 3),
            "final_raw_lens_top1_agree_pct": round(final_agree, 2),
        },
        "diagnostic_badges": badges,
    }


def build_omri_model_atlas(unified_reports: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Ranks 1..N Unified OMRI reports across 6 physical axes and 3 deployment profiles."""
    entries = [evaluate_unified_model_passport(rep) for rep in unified_reports]
    entries.sort(key=lambda e: e["omri_honest_score"], reverse=True)
    for idx, ent in enumerate(entries, start=1):
        ent["rank_universal"] = idx
    for idx, ent in enumerate(sorted(entries, key=lambda e: e["profile_scores"]["edge_8gb_at_32k"], reverse=True), start=1):
        ent["rank_edge_8gb"] = idx
    for idx, ent in enumerate(sorted(entries, key=lambda e: e["profile_scores"]["server_80gb_b16_at_128k"], reverse=True), start=1):
        ent["rank_server_80gb"] = idx
    return {
        "suite_module": "omri_model_atlas",
        "instrument_version": __version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_models_evaluated": len(entries),
        "weights": {
            "universal_balanced": BALANCED_WEIGHTS,
            "edge_8gb_32k": EDGE_8GB_WEIGHTS,
            "server_80gb_b16_128k": SERVER_80GB_B16_WEIGHTS,
        },
        "leaderboard": entries,
    }


def render_atlas_markdown(atlas: Mapping[str, Any]) -> str:
    rows = atlas.get("leaderboard") or []
    lines = [
        f"# OMRI Honest Model Atlas (v{__version__})",
        "",
        f"- Models evaluated: `{len(rows)}` · Generated: `{atlas.get('timestamp_utc', '—')}`",
        "",
        "| # | Model | Params | KV/O(1) | Score | Grade | Edge 8G | Server 80G | KV KiB/t | Passkey | Badges |",
        "|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        rm = r["raw_physical_measurements"]
        ps = r["profile_scores"]
        pk_s = f"{rm['passkey_8key_full_acc_pct']:.1f}%" if rm["passkey_8key_full_acc_pct"] is not None else "—"
        b_s = ", ".join(r["diagnostic_badges"]) if r["diagnostic_badges"] else "—"
        lines.append(
            f"| {r['rank_universal']} | `{r['model_id']}` | `{r['total_parameters_b']:.2f}B` | "
            f"`{r['n_attention_kv_layers']}/{r['n_recurrent_state_layers']}` | **`{r['omri_honest_score']:.2f}`** | "
            f"`{r['omri_grade']}` | `{ps['edge_8gb_at_32k']:.1f}` | `{ps['server_80gb_b16_at_128k']:.1f}` | "
            f"`{rm['kv_growth_kib_per_token']:.1f}` | `{pk_s}` | {b_s} |"
        )
    return "\n".join(lines) + "\n"


def render_atlas_interactive_html(atlas: Mapping[str, Any]) -> str:
    """Renders a zero-CDN offline HTML table comparing all models in `atlas`."""
    rows_html = []
    for r in atlas.get("leaderboard") or []:
        rm = r["raw_physical_measurements"]
        ax = r["six_physical_axes_0_to_100"]
        ps = r["profile_scores"]
        pk_s = f"{rm['passkey_8key_full_acc_pct']:.1f}%" if rm["passkey_8key_full_acc_pct"] is not None else "—"
        rows_html.append(
            "<tr>"
            f"<td>{r['rank_universal']}</td>"
            f"<td><code>{html.escape(str(r['model_id']))}</code></td>"
            f"<td><b>{r['omri_honest_score']:.2f}</b> ({html.escape(str(r['omri_grade']))})</td>"
            f"<td>{ps['edge_8gb_at_32k']:.1f} / {ps['server_80gb_b16_at_128k']:.1f}</td>"
            f"<td>{ax['context_and_retrieval']:.1f}</td>"
            f"<td>{ax['vram_operational_efficiency']:.1f}</td>"
            f"<td>{ax['weight_spectral_integrity']:.1f}</td>"
            f"<td>{ax['compression_and_healing']:.1f}</td>"
            f"<td>{ax['causal_layer_utilization']:.1f}</td>"
            f"<td>{ax['residual_stream_coherence']:.1f}</td>"
            f"<td>{pk_s}</td>"
            "</tr>"
        )
    body = "\n".join(rows_html)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>OMRI Honest Model Atlas v{__version__}</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px}"
        "table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid #d0d0d0;padding:6px 8px;text-align:left}"
        "th{background:#f4f4f4}</style></head><body>"
        f"<h1>OMRI Honest Model Atlas v{__version__}</h1>"
        "<p>Zero-CDN offline multi-model physics leaderboard (0 memorizable Q&amp;A benchmarks).</p>"
        "<table><thead><tr><th>#</th><th>Model</th><th>Score (Grade)</th><th>Edge 8G / Srv 80G</th>"
        "<th>Ctx</th><th>Mem</th><th>Spec</th><th>Comp</th><th>Causal</th><th>Coh</th><th>Passkey</th></tr></thead>"
        f"<tbody>{body}</tbody></table></body></html>\n"
    )

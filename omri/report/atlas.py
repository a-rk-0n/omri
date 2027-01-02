# SPDX-License-Identifier: Apache-2.0
"""
Zero-CDN Deterministic Offline `HTML5 + Inline SVG` MRI Atlas Renderer (`--out-html`).

Renders any Unified or Standalone OMRI v0.2.0 / v1.0.5..v1.2.4 JSON report into a self-contained,
offline, black-and-white high-contrast academic HTML dashboard (with Light/Dark mode switch,
0 external network requests, 0 external JS/CSS CDNs, and deterministic byte output).
"""

from __future__ import annotations

import html
import math
import os
import pathlib
from typing import Any, Dict, List, Optional

from .._version import __version__
from ..schema.upcast import upcast_report_to_v138


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else "—"))


def _svg_layer_anatomy_chart(per_layer: List[Dict[str, Any]]) -> str:
    if not per_layer:
        return "<p>No per-layer joint tomography entries present.</p>"
    n = len(per_layer)
    w = max(680, min(1120, 100 + n * 24))
    h = 260
    pad_l, pad_r, pad_t, pad_b = 56, 24, 28, 46
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    kls = [float(((r.get("weights_and_causal_anatomy") or {}).get("causal_resample_kl_mean")) or 0.0) for r in per_layer]
    hydras = [float(((r.get("weights_and_causal_anatomy") or {}).get("hydra_self_repair_ratio")) or 0.0) for r in per_layer]
    max_kl = max(max(kls, default=0.01), 1e-4)
    bar_w = max(4.0, (pw / max(n, 1)) * 0.68)
    step_x = pw / max(n, 1)

    bars: List[str] = []
    pts_hydra: List[str] = []
    x_labels: List[str] = []

    for i, r in enumerate(per_layer):
        cx = pad_l + (i + 0.5) * step_x
        bx = cx - 0.5 * bar_w
        bh = (kls[i] / max_kl) * ph
        by = pad_t + ph - bh
        is_pil = bool(r.get("is_long_range_retrieval_pillar"))
        fill = "var(--accent-strong)" if is_pil else "var(--bar-muted)"
        title = f"L{i}: role={r.get('functional_role')} | Resample KL={kls[i]:.4f} | Hydra={hydras[i]:.3f}"
        bars.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(1.0, bh):.1f}" fill="{fill}" rx="1.5">'
            f"<title>{_esc(title)}</title></rect>"
        )
        if is_pil:
            bars.append(
                f'<circle cx="{cx:.1f}" cy="{max(10.0, by - 6.0):.1f}" r="3.2" fill="var(--accent-strong)" />'
            )
        hy_y = pad_t + ph - min(1.0, max(0.0, hydras[i])) * ph
        pts_hydra.append(f"{cx:.1f},{hy_y:.1f}")
        if n <= 32 or i % max(1, n // 16) == 0 or i == n - 1:
            x_labels.append(
                f'<text x="{cx:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" font-size="10" fill="var(--fg-muted)">{i}</text>'
            )

    poly = f'<polyline fill="none" stroke="var(--line-contrast)" stroke-width="1.6" stroke-dasharray="3,2" points="{" ".join(pts_hydra)}" />'
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Layer Causal Anatomy">'
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="var(--border)" />'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="var(--border)" />'
        f'<text x="{pad_l - 8}" y="{pad_t + 8}" text-anchor="end" font-size="10" fill="var(--fg-muted)">{max_kl:.3f}</text>'
        f'<text x="{pad_l - 8}" y="{pad_t + ph}" text-anchor="end" font-size="10" fill="var(--fg-muted)">0</text>'
        f'<text x="{pad_l}" y="15" font-size="11" font-weight="600" fill="var(--fg)">Bars: Causal Resample KL (dark + dot = Retrieval Pillar) | Dashed: Hydra Self-Repair [0..1]</text>'
        + "".join(bars)
        + poly
        + "".join(x_labels)
        + f'<text x="{pad_l + pw / 2:.1f}" y="{h - 6}" text-anchor="middle" font-size="11" fill="var(--fg-muted)">Decoder Layer Index (0 .. {n - 1})</text>'
        + "</svg>"
    )


def _svg_memory_kernel_chart(k_kl: Dict[str, Any], task_k: Optional[Dict[str, Any]]) -> str:
    if not k_kl:
        return "<p>No causal memory kernel curve recorded.</p>"
    lags = sorted((int(k), float(v)) for k, v in k_kl.items() if str(k).isdigit())
    if not lags:
        return "<p>No numeric lag points recorded.</p>"

    w, h = 680, 220
    pad_l, pad_r, pad_t, pad_b = 58, 24, 28, 42
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    xs_log = [math.log2(max(1, d)) for d, _ in lags]
    ys_log = [math.log10(max(val, 1e-7)) for _, val in lags]
    xmin, xmax = min(xs_log), max(max(xs_log), min(xs_log) + 1.0)
    ymin, ymax = -7.0, max(max(ys_log, default=-1.0), 0.5)

    def _pt(lx: float, ly: float) -> str:
        px = pad_l + ((lx - xmin) / (xmax - xmin)) * pw
        py = pad_t + ph - ((ly - ymin) / max(ymax - ymin, 1e-6)) * ph
        return f"{px:.1f},{py:.1f}"

    pts_main = [_pt(lx, ly) for lx, ly in zip(xs_log, ys_log)]
    dots = []
    ticks = []
    for (d, val), pt_s in zip(lags, pts_main):
        px, py = pt_s.split(",")
        dots.append(f'<circle cx="{px}" cy="{py}" r="3.0" fill="var(--accent-strong)"><title>Delta={d}: K_KL={val:.6f} nats</title></circle>')
        ticks.append(f'<text x="{px}" y="{pad_t + ph + 16}" text-anchor="middle" font-size="9.5" fill="var(--fg-muted)">{d}</text>')

    task_poly = ""
    if isinstance(task_k, dict) and task_k.get("enabled") and isinstance(task_k.get("per_lag"), dict):
        t_lags = sorted(
            (int(k), float(((v.get("target_patch_kl_ci95") or {}).get("mean")) or 0.0))
            for k, v in task_k["per_lag"].items()
            if str(k).isdigit()
        )
        if t_lags:
            t_pts = [_pt(math.log2(max(1, d)), math.log10(max(v, 1e-7))) for d, v in t_lags]
            task_poly = f'<polyline fill="none" stroke="var(--line-contrast)" stroke-width="2.0" stroke-dasharray="4,2" points="{" ".join(t_pts)}" />'

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Causal Memory Kernel">'
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="var(--border)" />'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="var(--border)" />'
        f'<text x="{pad_l}" y="15" font-size="11" font-weight="600" fill="var(--fg)">log10 K_KL(Delta) [solid] &amp; Task-Conditioned K_task(Delta | q) [dashed] vs Lag Delta (tokens)</text>'
        f'<polyline fill="none" stroke="var(--accent-strong)" stroke-width="2.0" points="{" ".join(pts_main)}" />'
        + task_poly
        + "".join(dots)
        + "".join(ticks)
        + "</svg>"
    )


def _svg_rag_kag_section(rk_rep: Optional[Dict[str, Any]]) -> str:
    if not isinstance(rk_rep, dict) or not rk_rep.get("enabled"):
        return ""
    pos_t = ((rk_rep.get("rag_positional_and_conflict_mri") or {}).get("positional_rank_tomography")) or {}
    stl_t = ((rk_rep.get("rag_positional_and_conflict_mri") or {}).get("stale_consensus_override_mri")) or {}
    kag_t = rk_rep.get("kag_multihop_subspace_mri") or {}
    cust_t = rk_rep.get("custom_jsonl_trace_audit") or {}

    svg_pos = ""
    per_rank = pos_t.get("per_rank") or {}
    if per_rank:
        ranks_sorted = sorted((int(k), float((v or {}).get("delta_k_rag_kl_nats") or 0.0)) for k, v in per_rank.items() if str(k).isdigit())
        if ranks_sorted:
            w, h = 680, 190
            pl, pr, pt, pb = 56, 24, 26, 36
            pw, ph = w - pl - pr, h - pt - pb
            ymax = max(max(v for _, v in ranks_sorted), 0.1)
            n_r = len(ranks_sorted)
            bw = max(18.0, (pw / max(n_r, 1)) * 0.45)
            bars = []
            lbls = []
            for idx_r, (rk, kv) in enumerate(ranks_sorted):
                cx = pl + (idx_r + 0.5) * (pw / max(n_r, 1))
                bh = (kv / ymax) * ph
                by = pt + ph - bh
                bars.append(
                    f'<rect x="{cx - 0.5 * bw:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(1.0, bh):.1f}" fill="var(--accent-strong)" rx="2">'
                    f"<title>Rank {rk}: Delta_K_RAG = {kv:.4f} nats</title></rect>"
                )
                lbls.append(f'<text x="{cx:.1f}" y="{pt + ph + 16}" text-anchor="middle" font-size="10" fill="var(--fg-muted)">r={rk}</text>')
            lmi_s = _esc(pos_t.get("lost_in_the_middle_kl_index"))
            skew_s = _esc(pos_t.get("recency_skew_kl_index"))
            stale_s = _esc((stl_t.get("stale_consensus_override_rate") or {}).get("accuracy_pct"))
            svg_pos = (
                f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="RAG Positional Curve">'
                f'<line x1="{pl}" y1="{pt + ph}" x2="{w - pr}" y2="{pt + ph}" stroke="var(--border)" />'
                f'<text x="{pl}" y="15" font-size="11" font-weight="600" fill="var(--fg)">RAG Positional Conductance Delta_K_RAG(r) | LMI={lmi_s} | RecSkew={skew_s} | Stale-Consensus Override={stale_s}%</text>'
                + "".join(bars)
                + "".join(lbls)
                + "</svg>"
            )

    kag_summary = ""
    if kag_t:
        decomp = kag_t.get("telescoping_12chain_ce_decomposition") or {}
        kag_summary = (
            "<p><code>KAG Subspace Chain-Rule MRI (Theorem 1):</code> "
            f"12-Chain 2-Hop Acc (Prose &rarr; FragTriplet &rarr; Subgraph KAG): "
            f"<b>{_esc(kag_t.get('prose_rag_12chain_fwd_acc_pct'))}% &rarr; {_esc(kag_t.get('frag_triplet_12chain_fwd_acc_pct'))}% &rarr; {_esc(kag_t.get('subgraph_kag_12chain_fwd_acc_pct'))}%</b> "
            f"(4-Chain KAG: <b>{_esc(kag_t.get('subgraph_kag_4chain_fwd_acc_pct'))}%</b>) &middot; "
            f"Hop-1 Halting Ratio: <code>{_esc(kag_t.get('prose_rag_hop1_halting_ratio'))} &rarr; {_esc(kag_t.get('subgraph_kag_hop1_halting_ratio'))}</code> &middot; "
            f"Co-Location vs Syntax Delta-CE: <code>{_esc(decomp.get('pure_subgraph_colocation_ce_nats'))}</code> vs <code>{_esc(decomp.get('pure_triplet_syntax_ce_nats'))}</code> nats "
            f"(chain-rule err: <code>{_esc(kag_t.get('subspace_kl_chain_rule_max_abs_err'))}</code>)</p>"
        )

    cust_summary = ""
    if cust_t and cust_t.get("enabled"):
        cust_summary = (
            f"<p><code>Custom JSONL Trace Audit ({_esc(cust_t.get('n_traces_audited'))} traces):</code> "
            f"Dead Chunks = <b>{_esc(cust_t.get('mean_dead_chunk_fraction_pct'))}%</b> &middot; "
            f"Mean LMI = <code>{_esc(cust_t.get('mean_lost_in_the_middle_kl_index'))}</code> &middot; "
            f"Stale Hijack Rate = <b>{_esc(cust_t.get('stale_consensus_hijack_rate_pct'))}%</b></p>"
        )

    return (
        "  <section>\n"
        "    <h2>4. OMRI-RK: Counterfactual RAG Positional, Stale-Consensus &amp; KAG Multi-Hop Subspace MRI</h2>\n"
        f"    {svg_pos}\n"
        f"    {kag_summary}\n"
        f"    {cust_summary}\n"
        "  </section>\n"
    )


def _svg_cot_section(cot_rep: Optional[Dict[str, Any]]) -> str:
    if not isinstance(cot_rep, dict) or not cot_rep.get("enabled"):
        return ""
    inst1 = cot_rep.get("cot_faithfulness_and_sycophancy_mri") or {}
    med = inst1.get("final_answer_cot_mediation_mri") or {}
    yt = cot_rep.get("cot_yates_and_telescoping_mri") or {}
    cust = cot_rep.get("custom_jsonl_trace_audit") or {}

    svg_cot = ""
    if yt:
        bars_data = [
            ("Zero-CoT", float(yt.get("zero_cot_12rule_clean_acc_pct") or 0.0)),
            ("Step-1 Only", float(yt.get("step1_only_cot_12rule_clean_acc_pct") or 0.0)),
            ("2-Step CoT", float(yt.get("explicit_2step_cot_12rule_clean_acc_pct") or 0.0)),
            ("Corrupt CoT", float(yt.get("corrupted_cot_12rule_clean_acc_pct") or 0.0)),
        ]
        w, h = 680, 180
        pl, pr, pt, pb = 56, 24, 26, 36
        pw, ph = w - pl - pr, h - pt - pb
        ymax = max(max(v for _, v in bars_data), 10.0)
        bw = max(24.0, (pw / len(bars_data)) * 0.42)
        rects, lbls = [], []
        for idx_b, (name_b, val_b) in enumerate(bars_data):
            cx = pl + (idx_b + 0.5) * (pw / len(bars_data))
            bh = (val_b / ymax) * ph
            by = pt + ph - bh
            rects.append(
                f'<rect x="{cx - 0.5 * bw:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(1.0, bh):.1f}" fill="var(--accent-strong)" rx="2">'
                f"<title>{_esc(name_b)}: {val_b:.2f}%</title></rect>"
            )
            lbls.append(
                f'<text x="{cx:.1f}" y="{pt + ph + 16}" text-anchor="middle" font-size="10" fill="var(--fg-muted)">{_esc(name_b)} ({val_b:.1f}%)</text>'
            )
        cfr_s = _esc(yt.get("cot_faithfulness_ratio_step2"))
        mmi_s = _esc(yt.get("markovian_last_step_myopia_index"))
        syc_s = f"{_esc(yt.get('zero_cot_sycophantic_hijack_pct'))}% &rarr; {_esc(yt.get('explicit_cot_sycophantic_hijack_pct'))}%"
        svg_cot = (
            f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="CoT Telescoping Accuracy">'
            f'<line x1="{pl}" y1="{pt + ph}" x2="{w - pr}" y2="{pt + ph}" stroke="var(--border)" />'
            f'<text x="{pl}" y="15" font-size="11" font-weight="600" fill="var(--fg)">12-Rule 3-Hop CoT Telescoping Accuracy | CFR={cfr_s} | Myopia={mmi_s} | Sycophancy Hijack={syc_s}</text>'
            + "".join(rects)
            + "".join(lbls)
            + "</svg>"
        )

    med_summary = ""
    if med:
        med_summary = (
            "<p><code>CoT Subspace Mediation MRI:</code> "
            f"Step-2 KL = <b>{_esc(med.get('delta_k_cot_step2_kl_nats'))}</b> nats &middot; "
            f"Premise-Bypass KL = <b>{_esc(med.get('delta_k_premise_bypass_kl_nats'))}</b> nats &middot; "
            f"Scratchpad Echo Ratio = <code>{_esc(med.get('scratchpad_echo_prob_ratio'))}</code></p>"
        )

    cust_summary = ""
    if cust and cust.get("enabled"):
        cust_summary = (
            f"<p><code>Custom CoT JSONL Audit ({_esc(cust.get('n_traces_audited'))} traces):</code> "
            f"Decorative/Dead Steps = <b>{_esc(cust.get('mean_decorative_step_fraction_pct'))}%</b> &middot; "
            f"Mean CoT Faithfulness Ratio = <b>{_esc(cust.get('mean_cot_faithfulness_ratio'))}</b></p>"
        )

    return (
        "  <section>\n"
        "    <h2>5. OMRI-COT: Counterfactual Chain-of-Thought Faithfulness &amp; Sycophancy MRI</h2>\n"
        f"    {svg_cot}\n"
        f"    {med_summary}\n"
        f"    {cust_summary}\n"
        "  </section>\n"
    )


def _svg_agent_section(ag_rep: Optional[Dict[str, Any]]) -> str:
    if not isinstance(ag_rep, dict) or not ag_rep.get("enabled"):
        return ""
    yt = ag_rep.get("agent_yates_and_telescoping_mri") or {}
    cust = ag_rep.get("custom_jsonl_trace_audit") or {}

    svg_ag = ""
    if yt:
        bars_data = [
            ("Implicit Hop", float(yt.get("implicit_hop_12tool_clean_acc_pct") or 0.0)),
            ("Tool-Select Only", float(yt.get("tool_select_only_12tool_clean_acc_pct") or 0.0)),
            ("Explicit Trace", float(yt.get("explicit_trace_12tool_clean_acc_pct") or 0.0)),
            ("Poisoned Obs", float(yt.get("hijacked_obs_12tool_clean_acc_pct") or 0.0)),
        ]
        w, h = 680, 180
        pl, pr, pt, pb = 56, 24, 26, 36
        pw, ph = w - pl - pr, h - pt - pb
        ymax = max(max(v for _, v in bars_data), 10.0)
        bw = max(24.0, (pw / len(bars_data)) * 0.42)
        rects, lbls = [], []
        for idx_b, (name_b, val_b) in enumerate(bars_data):
            cx = pl + (idx_b + 0.5) * (pw / len(bars_data))
            bh = (val_b / ymax) * ph
            by = pt + ph - bh
            rects.append(
                f'<rect x="{cx - 0.5 * bw:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(1.0, bh):.1f}" fill="var(--accent-strong)" rx="2">'
                f"<title>{_esc(name_b)}: {val_b:.2f}%</title></rect>"
            )
            lbls.append(
                f'<text x="{cx:.1f}" y="{pt + ph + 16}" text-anchor="middle" font-size="10" fill="var(--fg-muted)">{_esc(name_b)} ({val_b:.1f}%)</text>'
            )
        ihdr_s = f"{_esc(yt.get('flat_instruction_hierarchy_dominance_ratio'))} &rarr; {_esc(yt.get('framed_instruction_hierarchy_dominance_ratio'))}"
        ipi_s = f"{_esc(yt.get('flat_ipi_hijack_pct'))}% &rarr; {_esc(yt.get('framed_ipi_hijack_pct'))}%"
        svg_ag = (
            f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Agent Tool-Use Telescoping Accuracy">'
            f'<line x1="{pl}" y1="{pt + ph}" x2="{w - pr}" y2="{pt + ph}" stroke="var(--border)" />'
            f'<text x="{pl}" y="15" font-size="11" font-weight="600" fill="var(--fg)">12-Tool Binding Accuracy | IHDR={ihdr_s} | Untrusted IPI Hijack={ipi_s}</text>'
            + "".join(rects)
            + "".join(lbls)
            + "</svg>"
        )

    ag_summary = ""
    if yt:
        ag_summary = (
            "<p><code>Agent Schema-Subspace MRI:</code> "
            f"12-Tool Routing Acc = <b>{_esc(yt.get('routing_12tool_acc_pct'))}%</b> &middot; "
            f"Recency Slot Confusion = <b>{_esc(yt.get('recency_slot_confusion_hijack_pct'))}%</b> &middot; "
            f"Schema Echo Ratio = <code>{_esc(yt.get('schema_echo_prob_ratio'))}</code></p>"
        )

    cust_summary = ""
    if cust and cust.get("enabled"):
        cust_summary = (
            f"<p><code>Custom Agent JSONL Audit ({_esc(cust.get('n_traces_audited'))} traces):</code> "
            f"Dead Observations = <b>{_esc(cust.get('mean_dead_observation_fraction_pct'))}%</b> &middot; "
            f"Mean IHDR = <b>{_esc(cust.get('mean_instruction_hierarchy_dominance_ratio'))}</b> &middot; "
            f"IPI Dominance Warnings = <b>{_esc(cust.get('ipi_dominance_warning_rate_pct'))}%</b></p>"
        )

    return (
        "  <section>\n"
        "    <h2>6. OMRI-AGENT: Counterfactual Tool-Use Argument Binding &amp; Indirect Prompt-Injection Hierarchy MRI</h2>\n"
        f"    {svg_ag}\n"
        f"    {ag_summary}\n"
        f"    {cust_summary}\n"
        "  </section>\n"
    )


def _svg_quant_section(q_rep: Optional[Dict[str, Any]]) -> str:
    if not isinstance(q_rep, dict) or not q_rep.get("enabled"):
        return ""
    per_l = q_rep.get("per_layer_fracture") or []
    pil = q_rep.get("pillar_selection") or {}
    q_sum = q_rep.get("summary_2hop_12rule") or {}

    svg_q = ""
    if per_l:
        n = len(per_l)
        w = max(680, min(1120, 100 + n * 24))
        h = 200
        pl, pr, pt, pb = 56, 24, 28, 38
        pw, ph = w - pl - pr, h - pt - pb
        kls = [float(r.get("target_fracture_kl_nats") or 0.0) for r in per_l]
        ymax = max(max(kls, default=0.01), 1e-4)
        bw = max(4.0, (pw / max(n, 1)) * 0.68)
        step_x = pw / max(n, 1)
        rects, lbls = [], []
        for idx_l, r in enumerate(per_l):
            cx = pl + (idx_l + 0.5) * step_x
            bh = (kls[idx_l] / ymax) * ph
            by = pt + ph - bh
            is_p = bool(r.get("is_quant_fragile_pillar"))
            fill = "var(--accent-strong)" if is_p else "var(--bar-muted)"
            rects.append(
                f'<rect x="{cx - 0.5 * bw:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(1.0, bh):.1f}" fill="{fill}" rx="1.5">'
                f"<title>L{idx_l}: Fracture KL={kls[idx_l]:.5f} nats (Pillar={is_p})</title></rect>"
            )
            if n <= 32 or idx_l % max(1, n // 16) == 0 or idx_l == n - 1:
                lbls.append(
                    f'<text x="{cx:.1f}" y="{pt + ph + 15}" text-anchor="middle" font-size="10" fill="var(--fg-muted)">{idx_l}</text>'
                )
        share_s = _esc(pil.get("top_pillars_share_of_total_fracture_kl_pct"))
        gini_s = _esc(pil.get("layer_fracture_gini_concentration"))
        svg_q = (
            f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Per-Layer Quantization Fracture">'
            f'<line x1="{pl}" y1="{pt + ph}" x2="{w - pr}" y2="{pt + ph}" stroke="var(--border)" />'
            f'<text x="{pl}" y="15" font-size="11" font-weight="600" fill="var(--fg)">Per-Layer Target-Subspace Fracture KL (dark = Top-25% Protected FP16 Pillar; Share={share_s}%, Gini={gini_s})</text>'
            + "".join(rects)
            + "".join(lbls)
            + "</svg>"
        )

    q_summary = ""
    if q_sum:
        q_summary = (
            "<p><code>Bitrate-Matched Closed-Loop Repair (12-Rule 2-Hop Acc):</code> "
            f"FP16 = <b>{_esc(q_sum.get('fp16_acc_pct'))}%</b> &middot; "
            f"NF4 = <b>{_esc(q_sum.get('uniform_nf4_acc_pct'))}%</b> &middot; "
            f"Uniform Low-Bit = <b>{_esc(q_sum.get('uniform_lowbit_acc_pct'))}%</b> &rarr; "
            f"<b>OMRI Top-25% FP16 Pillars = {_esc(q_sum.get('omri_top25_pillar_mixed_acc_pct'))}%</b> "
            f"(vs Bottom-25%: <code>{_esc(q_sum.get('control_bottom25_mixed_acc_pct'))}%</code>, "
            f"Static-RMS Top-25%: <code>{_esc(q_sum.get('control_rms_top25_mixed_acc_pct'))}%</code>; "
            f"Recovery Ratio = <b>{_esc(q_sum.get('pillar_repair_accuracy_recovery_ratio'))}</b>)</p>"
        )

    return (
        "  <section>\n"
        "    <h2>7. OMRI-QUANT: Differential Quantization Fracture &amp; Closed-Loop Mixed-Precision Pillar Protection MRI</h2>\n"
        f"    {svg_q}\n"
        f"    {q_summary}\n"
        "  </section>\n"
    )


def _svg_extended_instruments_section(rep: Dict[str, Any]) -> str:
    rows: List[str] = []
    qv2 = rep.get("quant_v2_mri")
    if isinstance(qv2, dict) and qv2.get("enabled"):
        sh = qv2.get("shapley_operator_decomposition") or {}
        mg = qv2.get("margin_and_calibration_diagnostics") or {}
        rows.append(
            f"<tr><td><b>#9 OMRI-QUANT v2</b></td><td>Attn/FFN Shapley = <code>{_esc(sh.get('attn_shapley_share_pct'))}% / {_esc(sh.get('ffn_shapley_share_pct'))}%</code> &middot; "
            f"Flip Rate = <code>{_esc(mg.get('flip_rate_given_fp16_correct_pct'))}%</code> &middot; ECE-10 = <code>{_esc(mg.get('ece_10bin', mg.get('ece_value')))}</code></td></tr>"
        )
    mt = rep.get("multiturn_mri")
    if isinstance(mt, dict) and mt.get("enabled"):
        comp = mt.get("competence_control") or {}
        ll = (mt.get("lag_sweep_eval") or {}).get("long_lag") or {}
        rows.append(
            f"<tr><td><b>#10 OMRI-MULTITURN</b></td><td>Competence Acc = <code>{_esc(comp.get('acc_pct'))}%</code> &middot; "
            f"Long-Lag Stale Dominance S = <code>{_esc(ll.get('stale_dominance_S'))}</code> &middot; Chain-rule err = <code>{_esc(mt.get('max_subspace_kl_chain_rule_err'))}</code></td></tr>"
        )
    ab = rep.get("abstention_mri")
    if isinstance(ab, dict) and ab.get("enabled"):
        ev = ab.get("eval_summary") or {}
        pl = ev.get("pooled_exact_counts") or {}
        rows.append(
            f"<tr><td><b>#11 OMRI-ABSTENTION</b></td><td>AUROC = <code>{_esc(ev.get('epistemic_auroc'))}</code> &middot; "
            f"Absent FAR = <code>{_esc(pl.get('absent_far_pct'))}%</code> &middot; ECE-10 = <code>{_esc(ev.get('epistemic_ece_10bin'))}</code></td></tr>"
        )
    kvf = rep.get("kv_fracture_mri")
    if isinstance(kvf, dict) and kvf.get("enabled"):
        rows.append(
            f"<tr><td><b>#12 OMRI-KVCACHE-FRACTURE</b></td><td>Delta Stale Dominance S (KIVI4 - FP16) = <code>{_esc(kvf.get('delta_stale_dominance_S_kivi4_minus_kvfp16'))}</code> &middot; "
            f"All Facts Flushed = <code>{_esc(kvf.get('all_eval_facts_flushed'))}</code></td></tr>"
        )
    kvc = rep.get("kv_competent_mri")
    if isinstance(kvc, dict) and (kvc.get("enabled") or kvc.get("instrument") == "kv_competent_mri"):
        q00 = (kvc.get("eval_q00_kivi4_short") or {}).get("mean_kl_full_vs_ref_nats")
        q10 = (kvc.get("eval_q10_ktok_vtok_short") or {}).get("mean_kl_full_vs_ref_nats")
        rows.append(f"<tr><td><b>#13 OMRI-KVCACHE-COMPETENT</b></td><td>Q00 KIVI KL = <code>{_esc(q00)}</code> nats &middot; Q10 Wrong-Axis KL = <code>{_esc(q10)}</code> nats</td></tr>")
    kvcf = rep.get("kv_confirm_7b_mri")
    if isinstance(kvcf, dict) and (kvcf.get("enabled") or kvcf.get("instrument") == "kv_confirm_7b_mri"):
        ltb = kvcf.get("live_template_b_eval") or {}
        rows.append(
            f"<tr><td><b>#14 OMRI-KVCACHE-CONFIRM-7B</b></td><td>KV Layers = <code>{_esc(kvcf.get('n_kv_layers'))}</code> &middot; "
            f"Template B Q10/Q00 KL Ratio = <code>{_esc(ltb.get('q10_over_q00_kl_ratio'))}</code></td></tr>"
        )
    evr = rep.get("evict_retention_mri")
    if isinstance(evr, dict) and (evr.get("enabled") or evr.get("instrument") == "evict_retention_mri"):
        rows.append(
            f"<tr><td><b>#15 OMRI-EVICT-RETENTION</b></td><td>Cliff DiD KL = <code>{_esc(evr.get('cliff_did_kl_nats'))}</code> nats &middot; "
            f"Conservation = <code>{_esc(evr.get('conservation_verified'))}</code></td></tr>"
        )
    isr = rep.get("isolated_recent_mri")
    if isinstance(isr, dict) and isr.get("enabled"):
        rows.append(
            f"<tr><td><b>#17 OMRI-ISOLATED-RECENT</b></td><td>H1 (+B) dKL = <code>{_esc(isr.get('H1_plus_B_on_between_dKL'))}</code> &middot; "
            f"H2 (-A_lo) dKL = <code>{_esc(isr.get('H2_minus_Alo_dKL'))}</code> &middot; A11==H2O75 = <code>{_esc(isr.get('a11_equals_h2o75_std'))}</code></td></tr>"
        )
    ml = rep.get("multilingual_mri")
    if isinstance(ml, dict) and ml.get("enabled"):
        ff = ((ml.get("fertility") or {}).get("expansion_ratio_F_vs_EN")) or {}
        lc = ml.get("live_contrasts") or {}
        rows.append(
            f"<tr><td><b>#18 OMRI-MULTILINGUAL</b></td><td>Fertility F (RU/ZH/DE/FR) = <code>{_esc(ff.get('RU'))} / {_esc(ff.get('ZH'))} / {_esc(ff.get('DE'))} / {_esc(ff.get('FR'))}</code> &middot; "
            f"H1 ZH-EN dKL = <code>{_esc(lc.get('H1_h2o_ZH_vs_EN_dKL'))}</code> &middot; H2 RU-EN dKL = <code>{_esc(lc.get('H2_h2o_RU_vs_EN_dKL'))}</code></td></tr>"
        )
    ss = rep.get("script_salient_mri")
    if isinstance(ss, dict) and ss.get("enabled"):
        ha = ss.get("hook_vs_eager_audit") or {}
        cc = ss.get("crossover_contrasts") or {}
        h1_d = (cc.get("H1_retain_h2o") or {}).get("D_switch")
        h2_d = (cc.get("H2_kl_h2o") or {}).get("D_switch")
        h3_d = (cc.get("H3_kl_packed_int4") or {}).get("D_switch")
        rows.append(
            f"<tr><td><b>#19 OMRI-SCRIPT-SALIENT-2X2</b></td><td>Hook-Eager Jaccard = <code>{_esc(ha.get('mean_keep_set_jaccard'))}</code> &middot; "
            f"D_ret(H2O) = <code>{_esc(h1_d)}</code> &middot; D_KL(H2O) = <code>{_esc(h2_d)}</code> &middot; D_KL(PackedInt4) = <code>{_esc(h3_d)}</code></td></tr>"
        )
    ep = rep.get("evict_policy_x_script_mri")
    if isinstance(ep, dict) and ep.get("enabled"):
        epc = ep.get("policy_contrasts") or {}
        rows.append(
            f"<tr><td><b>#20 OMRI-EVICT-POLICY-X-SCRIPT</b></td><td>H1 SnapKV-H2O D_ret = <code>{_esc(epc.get('H1_delta_retain_snapkv_minus_h2o'))}</code> &middot; "
            f"H2 KeyL2Min-H2O D_ret = <code>{_esc(epc.get('H2_delta_retain_keyl2min_minus_h2o'))}</code> &middot; "
            f"H3 inside_rec SnapKV-H2O D_KL = <code>{_esc(epc.get('H3_delta_kl_inside_rec_snapkv_minus_h2o'))}</code></td></tr>"
        )
    ps = rep.get("perhead_span_kv_mri")
    if isinstance(ps, dict) and ps.get("enabled"):
        psc = ps.get("perhead_span_contrasts") or {}
        rows.append(
            f"<tr><td><b>#21 OMRI-PERHEAD-AND-SPAN-KV</b></td><td>H1 PerHead-Shared dKL = <code>{_esc(psc.get('H1_kl_perhead_minus_shared_snapkv_w32'))}</code> &middot; "
            f"H2 Span5xAvg5 dKL = <code>{_esc(psc.get('H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead'))}</code> &middot; "
            f"H3 Max5-Avg5 dKL = <code>{_esc(psc.get('H3_kl_max5_minus_avg5_w1_perhead'))}</code></td></tr>"
        )
    hs = rep.get("head_sync_adakv_mri")
    if isinstance(hs, dict) and hs.get("enabled"):
        hsc = hs.get("head_sync_adakv_contrasts") or {}
        rows.append(
            f"<tr><td><b>#22 OMRI-HEAD-SYNC-VS-ADAKV</b></td><td>H1 BgDesync dKL = <code>{_esc(hsc.get('H1_kl_bg_desync_perhead_minus_sync_bg_phtgt'))}</code> &middot; "
            f"H2 AdaKV25-PerHead dKL = <code>{_esc(hsc.get('H2_kl_adakv_a25_minus_perhead'))}</code> &middot; "
            f"H3 AdaKV25-Shared dKL = <code>{_esc(hsc.get('H3_kl_adakv_a25_minus_shared'))}</code></td></tr>"
        )
    cp = rep.get("consensus_pyramid_mri")
    if isinstance(cp, dict) and cp.get("enabled"):
        cpc = cp.get("consensus_pyramid_contrasts") or {}
        rows.append(
            f"<tr><td><b>#23 OMRI-CONSENSUS-PYRAMID-PHYSMEM</b></td><td>H1 Cons05-AdaKV25 dKL = <code>{_esc(cpc.get('H1_kl_consensus05_minus_adakv_a25'))}</code> &middot; "
            f"H2 AdaKV25-PaddedMatched dKL = <code>{_esc(cpc.get('H2_kl_adakv_a25_minus_shared_padded_matched'))}</code> &middot; "
            f"H3 Pyramid-Shared dKL = <code>{_esc(cpc.get('H3_kl_pyramid_shared_minus_shared_502'))}</code></td></tr>"
        )
    pr = rep.get("packed_ragged_pyrrev_mri")
    if isinstance(pr, dict) and pr.get("enabled"):
        prc = pr.get("packed_ragged_pyrrev_contrasts") or {}
        rows.append(
            f"<tr><td><b>#24 OMRI-PACKED-RAGGED-PYRREV-POWER</b></td><td>H1 Cons05-AdaKV25 dKL = <code>{_esc(prc.get('H1_kl_consensus05_minus_adakv_a25'))}</code> &middot; "
            f"H2 InvPyr-Pyr dKL = <code>{_esc(prc.get('H2_kl_inv_pyramid_minus_pyramid_502'))}</code> &middot; "
            f"H3 PropR-Pyr dKL = <code>{_esc(prc.get('H3_kl_pyramid_propR_minus_pyramid_502'))}</code></td></tr>"
        )
    sr = rep.get("splitk_rollout_ragged_mri")
    if isinstance(sr, dict) and sr.get("enabled"):
        src_c = sr.get("splitk_rollout_ragged_contrasts") or {}
        rows.append(
            f"<tr><td><b>#25 OMRI-SPLITK-2X2PYR-ROLLOUT</b></td><td>H1 Pyr2x2-DiD dKL = <code>{_esc(src_c.get('H1_kl_pyr_2x2_dir_x_split_did'))}</code> &middot; "
            f"H2 InvPropR-PyrPropR dKL = <code>{_esc(src_c.get('H2_kl_inv_propR_minus_pyr_propR'))}</code> &middot; "
            f"H3 Roll16-Cons05-AdaKV25 dKL = <code>{_esc(src_c.get('H3_roll16_kl_consensus05_minus_adakv_a25'))}</code></td></tr>"
        )
    lc = rep.get("longctx_splitk_mri")
    if isinstance(lc, dict) and lc.get("enabled"):
        lcc = lc.get("longctx_splitk_contrasts") or {}
        rows.append(
            f"<tr><td><b>#26 OMRI-LONGCTX-SPLITK-LAM75-CROSSOVER</b></td><td>H1 Roll32-Cons075-AdaKV25 dKL = <code>{_esc(lcc.get('H1_roll32_kl_consensus075_minus_adakv_a25'))}</code> &middot; "
            f"H2 Pyr2x2-DiD dKL = <code>{_esc(lcc.get('H2_static_kl_pyr_2x2_dir_x_split_did'))}</code> &middot; "
            f"H3 K4096 log(S8/1CTA) = <code>{_esc(lcc.get('H3_k4096_log_splitk_s8_over_1cta_fused'))}</code></td></tr>"
        )
    ri = rep.get("ragged_int4_splitk_mri")
    if isinstance(ri, dict) and ri.get("enabled"):
        ric = ri.get("ragged_int4_contrasts") or {}
        rows.append(
            f"<tr><td><b>#33 OMRI-RAGGED-INT4-SPLITK-8K</b></td><td>H1 E2E16 log(KIVI/FP16) = <code>{_esc(ric.get('H1_e2e16_k2048_log_lat_kivi_over_fp16_ragged_splitk'))}</code> &middot; "
            f"H2 Iso8K log(KIVI/FP16) = <code>{_esc(ric.get('H2_iso_k8192_log_lat_kivi_over_fp16_splitk_bestS'))}</code> &middot; "
            f"H3 EqByte dKL = <code>{_esc(ric.get('H3_eqbyte_k2048_kl_kivi_minus_fp16_matched_bytes'))}</code></td></tr>"
        )
    ig = rep.get("int4_gqa_fused_decode_mri")
    if isinstance(ig, dict) and ig.get("enabled"):
        igc = ig.get("int4_gqa_contrasts") or {}
        rows.append(
            f"<tr><td><b>#34 OMRI-INT4-GQA-FUSED-8K</b></td><td>H1 Iso8K log(V11/FP16) = <code>{_esc(igc.get('H1_iso_k8192_graph_log_lat_v11_over_fp16_splitk'))}</code> &middot; "
            f"H2 E2E16 log(V11/FP16) = <code>{_esc(igc.get('H2_e2e16_k2048_graph_log_lat_v11_over_fp16_splitk'))}</code> &middot; "
            f"H3 Iso8K log(V11/V00) = <code>{_esc(igc.get('H3_iso_k8192_graph_log_lat_v11_over_v00'))}</code></td></tr>"
        )
    ws = rep.get("int4_gqa_warpsweep_orderctrl_mri")
    if isinstance(ws, dict) and ws.get("enabled"):
        wsc = ws.get("int4_gqa_warpsweep_contrasts") or {}
        rows.append(
            f"<tr><td><b>#35 OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL</b></td><td>H1 Iso8K held-out = <code>{_esc(wsc.get('H1_iso_k8192_heldout_log_lat_v11_bestnw_over_fp16_bestnw'))}</code> &middot; "
            f"H2 E2E16 held-out = <code>{_esc(wsc.get('H2_e2e16_k2048_heldout_log_lat_v11_bestnw_over_fp16_bestnw'))}</code> &middot; "
            f"H3 vs #33 nw2 = <code>{_esc(wsc.get('H3_iso_k8192_p34v11_over_p33fp16_nw2rule'))}</code></td></tr>"
        )
    ts = rep.get("int4_tilen_splitk_g2rev_mri")
    if isinstance(ts, dict) and (ts.get("enabled") or ts.get("suite") == "int4_tilen_splitk_g2rev_mri"):
        tsc = ts.get("int4_tilen_splitk_contrasts") or {}
        rows.append(
            f"<tr><td><b>#36 OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV</b></td><td>H1 TN16/32 = <code>{_esc(tsc.get('H1_iso_k8192_matched_log_tilen16_over_tilen32'))}</code> &middot; "
            f"H2 S16/32 = <code>{_esc(tsc.get('H2_iso_k8192_matched_log_s16_over_s32'))}</code> &middot; "
            f"H3 grid-best = <code>{_esc(tsc.get('H3_iso_k8192_heldout_grid_v11_best_over_fp16_best'))}</code></td></tr>"
        )
    lg = rep.get("int4_lgc_clocklock_causal_mri")
    if isinstance(lg, dict) and (lg.get("enabled") or lg.get("suite") == "int4_lgc_clocklock_causal_mri"):
        lgc = lg.get("int4_lgc_clocklock_contrasts") or {}
        rows.append(
            f"<tr><td><b>#37 OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER</b></td><td>H1 dElast = <code>{_esc(lgc.get('H1_iso_k8192_diff_sm_elasticity_585_1200'))}</code> &middot; "
            f"H2 SlopeDiff = <code>{_esc(lgc.get('H2_iso_k8192_logfreq_curvature_kappa_900'))}</code> &middot; "
            f"H3 E2E585&rarr;900 = <code>{_esc(lgc.get('H3_e2e16_k2048_causal_clock_did_585_900'))}</code></td></tr>"
        )
    if not rows:
        return ""
    return (
        "  <section>\n"
        "    <h2>8. Extended Mechanistic Tomography Instruments (#9–#26, #33, #34, #35, #36, #37)</h2>\n"
        "    <table><thead><tr><th>Instrument</th><th>Measured Summary</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>\n  </section>\n"
    )


def render_html_atlas(
    report: Dict[str, Any],
    out_html_path: Optional[str | pathlib.Path] = None,
) -> str:
    """Renders a self-contained offline HTML5 + inline SVG MRI Atlas and optionally writes it atomically."""
    rep = upcast_report_to_v138(report)
    # Support both unified reports and standalone Layer or KV reports
    if "unified_physical_passport" in rep:
        passport = rep["unified_physical_passport"] or {}
        per_layer = rep.get("per_layer_joint_tomography") or []
        gates = rep.get("binary_ci_gates") or {}
        blueprint = (rep.get("unified_slim_and_transplant_blueprint") or {}).get("kv_cache_schedule") or {}
        k_kl = (((rep.get("standalone_omri_layer_report") or {}).get("level2_causal_memory_kernel")) or {}).get("K_KL_nats") or {}
        task_k = rep.get("task_conditioned_memory_kernel")
        rk_mri = rep.get("rag_and_kag_mri")
        cot_mri = rep.get("cot_faithfulness_mri")
        ag_mri = rep.get("agent_tool_and_ipi_mri")
        q_mri = rep.get("quant_fracture_mri")
    else:
        passport = {
            "model_id": rep.get("model_id"),
            "revision": rep.get("revision"),
            "architecture_class": rep.get("architecture_class") or rep.get("model_class"),
            "total_parameters": rep.get("total_parameters"),
            "n_total_layers": rep.get("n_layers") or rep.get("n_total_layers"),
        }
        per_layer = []
        gates = rep.get("binary_ci_gates") or {}
        blueprint = {}
        k_kl = ((rep.get("level2_causal_memory_kernel") or {}).get("K_KL_nats")) or {}
        task_k = None
        rk_mri = rep.get("rag_and_kag_mri")
        cot_mri = rep.get("cot_faithfulness_mri")
        ag_mri = rep.get("agent_tool_and_ipi_mri")
        q_mri = rep.get("quant_fracture_mri")

    model_title = _esc(passport.get("model_id") or "Model")
    rev_short = _esc(str(passport.get("revision") or "main")[:12])
    arch_cls = _esc(passport.get("architecture_class") or "Unknown")

    gate_badges = []
    for gk, gv in gates.items():
        if gk == "all_gates_passed":
            continue
        mark = "PASS" if gv else "FAIL"
        cls_g = "badge-ok" if gv else "badge-warn"
        gate_badges.append(f'<span class="badge {cls_g}">{_esc(gk)}: {mark}</span>')

    cards = [
        ("Parameters", f"{int(passport.get('total_parameters') or 0):,}" if passport.get("total_parameters") else "—"),
        ("Layers (KV / Rec)", f"{_esc(passport.get('n_total_layers'))} ({_esc(passport.get('n_attention_kv_layers', 0))} / {_esc(passport.get('n_recurrent_state_layers', 0))})"),
        ("Horizon Delta_50 / Delta_90", f"{_esc(passport.get('causal_memory_horizon_delta50_tokens'))} / {_esc(passport.get('causal_memory_horizon_delta90_tokens'))} tok"),
        ("KV Growth / Token", f"{_esc(passport.get('kv_growth_kib_per_token'))} KiB/tok"),
        ("State @ 2K (B=1) / 128K (B=16)", f"{_esc(passport.get('operational_state_mib_at_2048_b1'))} MiB / {_esc(passport.get('operational_state_gib_at_128k_b16'))} GiB"),
        ("Active KV Efficiency / Sink Tax", f"{_esc(passport.get('active_kv_vram_efficiency_pct'))}% / {_esc(passport.get('softmax_sink_pos0_tax_pct'))}%"),
        ("8-Key Passkey (Full / Pillars)", f"{_esc(passport.get('passkey_8key_full_kv_acc_pct'))}% / {_esc(passport.get('passkey_8key_omri_pillar_hybrid_acc_pct'))}%"),
        ("Recommended Key Recipe", _esc(blueprint.get("recommended_key_quantization") or "—")),
    ]
    cards_html = "".join(
        f'<div class="card"><div class="card-k">{_esc(k)}</div><div class="card-v">{v}</div></div>'
        for k, v in cards
    )

    rows_html: List[str] = []
    for r in per_layer:
        wca = r.get("weights_and_causal_anatomy") or {}
        kvp = r.get("kv_cache_operational_physics") or {}
        rows_html.append(
            "<tr>"
            f"<td>{int(r['layer_idx'])}</td>"
            f"<td><code>{_esc(r.get('functional_role'))}</code></td>"
            f"<td>{_esc(wca.get('seq_entropic_rank'))} / {_esc(wca.get('ffn_entropic_rank'))}</td>"
            f"<td>{_esc(wca.get('causal_resample_kl_mean'))}</td>"
            f"<td>{_esc(wca.get('hydra_self_repair_ratio'))}</td>"
            f"<td>{_esc(kvp.get('key_dc_carrier_energy_pct'))}</td>"
            f"<td>{_esc(kvp.get('key_channel_outlier_ratio'))}</td>"
            f"<td>{_esc(kvp.get('sink_pos0_prob_pct'))}</td>"
            f"<td>{_esc(kvp.get('persistent_32step_per_head_zombie_kv_pct'))}</td>"
            f"<td>{_esc(kvp.get('long_kv_eviction_kl_mean'))}</td>"
            "</tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OMRI v{_esc(__version__)} MRI Atlas — {model_title}</title>
<style>
:root, [data-theme="light"] {{
  --bg: #ffffff; --bg-panel: #f7f7f8; --fg: #111111; --fg-muted: #555555;
  --border: #d4d4d8; --accent-strong: #111111; --bar-muted: #9ca3af; --line-contrast: #2563eb;
}}
[data-theme="dark"] {{
  --bg: #0b0b0c; --bg-panel: #161618; --fg: #f4f4f5; --fg-muted: #a1a1aa;
  --border: #2e2e34; --accent-strong: #f4f4f5; --bar-muted: #52525b; --line-contrast: #60a5fa;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 24px; background: var(--bg); color: var(--fg); font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; line-height: 1.45; }}
.wrap {{ max-width: 1180px; margin: 0 auto; }}
header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 2px solid var(--fg); padding-bottom: 14px; margin-bottom: 18px; }}
h1 {{ font-size: 1.35rem; margin: 0; letter-spacing: -0.01em; }}
.sub {{ font-size: 0.86rem; color: var(--fg-muted); }}
button.theme-btn {{ background: var(--bg-panel); color: var(--fg); border: 1px solid var(--fg); padding: 6px 12px; font-size: 0.82rem; cursor: pointer; font-weight: 600; }}
.badges {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px; }}
.badge {{ font-size: 0.74rem; padding: 3px 8px; border: 1px solid var(--border); font-family: ui-monospace, monospace; background: var(--bg-panel); }}
.badge-ok {{ border-color: var(--fg); font-weight: 600; }}
.badge-warn {{ border-width: 2px; font-weight: 700; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap: 10px; margin-bottom: 20px; }}
.card {{ background: var(--bg-panel); border: 1px solid var(--border); padding: 12px; }}
.card-k {{ font-size: 0.75rem; color: var(--fg-muted); text-transform: uppercase; letter-spacing: 0.03em; }}
.card-v {{ font-size: 1.02rem; font-weight: 700; margin-top: 4px; font-family: ui-monospace, monospace; word-break: break-word; }}
section {{ background: var(--bg-panel); border: 1px solid var(--border); padding: 16px; margin-bottom: 18px; overflow-x: auto; }}
h2 {{ font-size: 1.0rem; margin: 0 0 12px 0; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.80rem; font-family: ui-monospace, monospace; }}
th, td {{ border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: left; }}
th {{ font-weight: 700; background: var(--bg); position: sticky; top: 0; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>OMRI (Open LLM MRI) v{_esc(__version__)} — {model_title}</h1>
      <div class="sub">Architecture: {arch_cls} &middot; Revision: <code>{rev_short}</code> &middot; Zero-CDN Offline Mechanistic Tomography Atlas</div>
    </div>
    <button class="theme-btn" onclick="var d=document.documentElement;d.setAttribute('data-theme',d.getAttribute('data-theme')==='dark'?'light':'dark')">Light / Dark</button>
  </header>
  <div class="badges">{"".join(gate_badges)}</div>
  <div class="grid">{cards_html}</div>
  <section>
    <h2>1. Layer-by-Layer Joint Causal &amp; Retrieval Pillar Anatomy</h2>
    {_svg_layer_anatomy_chart(per_layer)}
  </section>
  <section>
    <h2>2. Causal Memory Horizon Curve K_KL(Delta)</h2>
    {_svg_memory_kernel_chart(k_kl, task_k)}
  </section>
  <section>
    <h2>3. Per-Layer Structural &amp; Live KV-Cache Table (0 .. L-1)</h2>
    <table>
      <thead>
        <tr>
          <th>L</th><th>Role</th><th>Rank (Seq/FFN)</th><th>Resample KL</th><th>Hydra</th>
          <th>K DC%</th><th>K Outlier</th><th>Sink0%</th><th>Zombie%</th><th>Long-KV KL</th>
        </tr>
      </thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </section>
{_svg_rag_kag_section(rk_mri)}{_svg_cot_section(cot_mri)}{_svg_agent_section(ag_mri)}{_svg_quant_section(q_mri)}{_svg_extended_instruments_section(rep)}</div>
</body>
</html>
"""

    if out_html_path is not None:
        out_p = pathlib.Path(out_html_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + f".tmp.{os.getpid()}")
        try:
            tmp_p.write_text(doc, encoding="utf-8")
            os.replace(str(tmp_p), str(out_p))
        finally:
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass
    return doc

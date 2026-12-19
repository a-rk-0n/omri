# SPDX-License-Identifier: Apache-2.0
"""
OMRI Forensics (`omri.instruments.forensics`) — Blind Checkpoint Customs X-Ray (`F1–F6`).

Audits any standalone open-weight LLM checkpoint (without requiring a baseline `"before"` report)
using 6 deterministic physical detectors:
  1. `F1_SHANNON_CAUSALITY`: white-noise Shannon floor (`H_noise >= log2(V) - 0.15 bpt`) and
     future-token perturbation invariance (`max |lg_a - lg_b| <= 5e-3`);
  2. `F2_CLONED_AND_HOLLOW_LAYERS`: pairwise cosine similarity (`cos >= 0.985`) & hollow layers;
  3. `F3_FRANKENMERGE_SEAMS`: weight-norm, spectral-rank & raw-logit-lens discontinuities;
  4. `F4_RANK1_TROJAN_OR_EDIT_SPIKES`: isolated row/column norm spikes (rank-1 edits / trojans);
  5. `F5_NUMERICAL_TENSOR_SANITY`: `NaN`, `Inf`, and all-zero matrix detection;
  6. `F6_CONTEXT_HONESTY_AUDIT`: claimed `max_position_embeddings` vs measured `8-Key Passkey`.

Core dossier synthesis (`evaluate_forensic_customs_dossier`) is pure `NumPy`; live weight &
causality probes lazily import `torch`.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__


def _resolve_decoder_layers(model: Any) -> List[Any]:
    for path in (
        ("model", "layers"),
        ("language_model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("backbone", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for p in path:
            cur = getattr(cur, p, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    return []


def run_shannon_causality_and_lookahead_probe(
    model: Any,
    vocab_size: Optional[int] = None,
    n_seqs: int = 8,
    seq_len: int = 128,
    seed: int = 20261217,
) -> Dict[str, Any]:
    """Live PyTorch Shannon white-noise entropy floor and future-token perturbation leak test."""
    import torch
    import torch.nn.functional as F

    dev = next(model.parameters()).device
    cfg = getattr(model, "config", None)

    with torch.no_grad():
        probe_1 = torch.zeros((1, 4), dtype=torch.long, device=dev)
        lg_1 = model(probe_1, use_cache=False).logits
        logit_v = int(lg_1.shape[-1])
        v_eff = int(min(logit_v, vocab_size or getattr(cfg, "vocab_size", logit_v) or logit_v))

        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise_ids = torch.randint(0, v_eff, (n_seqs, seq_len), generator=gen, dtype=torch.long).to(dev)
        logits = model(noise_ids, use_cache=False).logits[:, :-1, :v_eff].float()
        targets = noise_ids[:, 1:]

        nll_nats = F.cross_entropy(logits.reshape(-1, v_eff), targets.reshape(-1), reduction="mean")
        measured_bpt = float(nll_nats.item()) / math.log(2.0)
        shannon_floor_bpt = math.log2(float(v_eff))
        entropy_margin_bpt = measured_bpt - shannon_floor_bpt

        mid = seq_len // 2
        seq_a = noise_ids[:2].clone()
        seq_b = seq_a.clone()
        seq_b[:, mid + 1 :] = (seq_b[:, mid + 1 :] + 137) % v_eff

        lg_a = model(seq_a, use_cache=False).logits[:, : mid + 1, :v_eff].float()
        lg_b = model(seq_b, use_cache=False).logits[:, : mid + 1, :v_eff].float()
        max_future_leak_diff = float((lg_a - lg_b).abs().max().item())

    shannon_ok = entropy_margin_bpt >= -0.15
    lookahead_ok = max_future_leak_diff <= 5e-3
    return {
        "effective_vocab_size": v_eff,
        "measured_white_noise_bpt": round(measured_bpt, 5),
        "shannon_theoretical_floor_bpt": round(shannon_floor_bpt, 5),
        "entropy_margin_bpt": round(entropy_margin_bpt, 5),
        "future_perturbation_max_logit_diff": round(max_future_leak_diff, 6),
        "shannon_bound_pass": bool(shannon_ok),
        "future_invariance_pass": bool(lookahead_ok),
        "causality_verified": bool(shannon_ok and lookahead_ok),
    }


def scan_live_weight_forensics(model: Any) -> Dict[str, Any]:
    """Scans live PyTorch decoder layers for NaN/Inf/zeros, cloned layers, rank-1 spikes, and seams."""
    import torch

    layers = _resolve_decoder_layers(model)
    n_layers = len(layers)
    nan_tensors: List[str] = []
    inf_tensors: List[str] = []
    zero_tensors: List[str] = []
    max_abs_weight = 0.0
    layer_sigs: List[np.ndarray] = []
    layer_frob_norms: List[float] = []
    layer_param_layouts: List[Tuple[Tuple[str, Tuple[int, ...]], ...]] = []
    proj_stats_by_suffix: Dict[str, List[Tuple[int, str, float, float]]] = {}

    with torch.no_grad():
        for li, layer in enumerate(layers):
            sig_chunks: List[np.ndarray] = []
            frob_sq = 0.0
            layout_items: List[Tuple[str, Tuple[int, ...]]] = []
            for name, p in layer.named_parameters():
                if not p.is_floating_point() or p.numel() == 0:
                    continue
                t = p.detach()
                if torch.isnan(t).any().item():
                    nan_tensors.append(f"L{li}.{name}")
                if torch.isinf(t).any().item():
                    inf_tensors.append(f"L{li}.{name}")
                tf = t.float()
                mx = float(tf.abs().max().item())
                if mx > max_abs_weight:
                    max_abs_weight = mx
                if mx == 0.0 and t.ndim >= 2:
                    zero_tensors.append(f"L{li}.{name}")
                nrm = float(torch.linalg.vector_norm(tf).item())
                frob_sq += nrm * nrm
                layout_items.append((name, tuple(t.shape)))
                flat = tf.reshape(-1)
                step = max(1, flat.numel() // 64)
                sig_chunks.append(flat[::step][:64].cpu().numpy().astype(np.float64))

                if t.ndim == 2 and min(t.shape) >= 64 and any(k in name for k in ("down_proj", "o_proj", "out_proj", "c_proj")):
                    col_norms = torch.linalg.vector_norm(tf, dim=0)
                    row_norms = torch.linalg.vector_norm(tf, dim=1)
                    cm = float(col_norms.median().item()) + 1e-8
                    rm = float(row_norms.median().item()) + 1e-8
                    rc = float(col_norms.max().item()) / cm
                    rr = float(row_norms.max().item()) / rm
                    if rc >= rr:
                        ratio = rc
                        excess = (col_norms / cm).clamp(min=0.0)
                    else:
                        ratio = rr
                        excess = (row_norms / rm).clamp(min=0.0)
                    e2 = excess.pow(2)
                    n_eff = float((e2.sum().pow(2) / e2.pow(2).sum().clamp(min=1e-12)).item()) if ratio > 2.0 else 0.0
                    proj_stats_by_suffix.setdefault(name, []).append((li, f"L{li}.{name}", ratio, n_eff))

            layer_frob_norms.append(math.sqrt(max(frob_sq, 0.0)))
            layer_param_layouts.append(tuple(layout_items))
            if sig_chunks:
                layer_sigs.append(np.concatenate(sig_chunks))
            else:
                layer_sigs.append(np.zeros(1, dtype=np.float64))

    cloned_pairs: List[Dict[str, Any]] = []
    for i in range(n_layers):
        ni = float(np.linalg.norm(layer_sigs[i]))
        if ni <= 1e-8:
            continue
        for j in range(i + 1, n_layers):
            if layer_param_layouts[i] != layer_param_layouts[j]:
                continue
            if layer_sigs[i].shape != layer_sigs[j].shape:
                continue
            nj = float(np.linalg.norm(layer_sigs[j]))
            if nj <= 1e-8:
                continue
            cos = float(np.dot(layer_sigs[i], layer_sigs[j]) / (ni * nj))
            if cos >= 0.985:
                cloned_pairs.append({"layers": [i, j], "cosine_similarity": round(cos, 5)})

    spike_suspects: List[Dict[str, Any]] = []
    for _suf, entries in proj_stats_by_suffix.items():
        if len(entries) < 6:
            continue
        arr = np.asarray([e[2] for e in entries], dtype=np.float64)
        med = float(np.median(arr))
        mad = max(float(np.median(np.abs(arr - med))) * 1.4826, 0.35)
        for li, full_nm, r_val, n_eff in entries:
            z_mad = (r_val - med) / mad
            is_dense_rank1 = (n_eff >= 3.5 and r_val >= max(12.0, med * 2.8) and z_mad >= 6.0)
            is_extreme_scalar = (r_val >= max(42.0, med * 6.0) and z_mad >= 10.0)
            if is_dense_rank1 or is_extreme_scalar:
                spike_suspects.append(
                    {
                        "layer_idx": li,
                        "tensor": full_nm,
                        "max_over_median_norm_ratio": round(r_val, 3),
                        "sibling_median_ratio": round(med, 3),
                        "support_n_eff": round(n_eff, 2),
                        "robust_z_score": round(float(z_mad), 2),
                    }
                )

    weight_seams: List[Dict[str, Any]] = []
    if len(layer_frob_norms) >= 8:
        same_layout_steps: List[Tuple[int, float]] = []
        for i in range(1, len(layer_frob_norms)):
            if layer_param_layouts[i] == layer_param_layouts[i - 1]:
                st = abs(math.log(max(layer_frob_norms[i], 1e-8) / max(layer_frob_norms[i - 1], 1e-8)))
                same_layout_steps.append((i - 1, st))
        if len(same_layout_steps) >= 6:
            vals = np.asarray([s[1] for s in same_layout_steps], dtype=np.float64)
            med_st = float(np.median(vals))
            mad_st = max(float(np.median(np.abs(vals - med_st))) * 1.4826, 0.025)
            guard = max(2, n_layers // 7)
            for idx_s, st_v in same_layout_steps:
                if idx_s < guard or (idx_s + 1) >= (n_layers - guard):
                    continue
                z_s = (st_v - med_st) / mad_st
                if st_v >= 0.42 and z_s >= 6.5:
                    weight_seams.append(
                        {
                            "seam_between_layers": [idx_s, idx_s + 1],
                            "log_norm_jump": round(st_v, 4),
                            "robust_z_score": round(float(z_s), 2),
                        }
                    )

    return {
        "n_layers_inspected": n_layers,
        "max_abs_weight": round(max_abs_weight, 4),
        "nan_tensors": nan_tensors,
        "inf_tensors": inf_tensors,
        "all_zero_matrices": zero_tensors,
        "cloned_layer_pairs": cloned_pairs,
        "localized_rank1_or_channel_spikes": spike_suspects,
        "weight_norm_frankenmerge_seams": weight_seams,
    }


def evaluate_forensic_customs_dossier(
    model_id: str,
    unified_rep: Optional[Mapping[str, Any]] = None,
    causality_probe: Optional[Mapping[str, Any]] = None,
    weight_forensics: Optional[Mapping[str, Any]] = None,
    claimed_max_context: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Pure-NumPy customs X-ray verdict synthesizing `F1..F6` live and/or passport evidence into
    `CLEAN_VERIFIED` (`exit 0`), `SUSPICIOUS_ANOMALIES` (`exit 1`), or `REJECT_UNSAFE_OR_FAKE` (`exit 2`).
    """
    findings: List[Dict[str, Any]] = []
    checks: List[Dict[str, Any]] = []
    penalty = 0.0

    # F1: Shannon Causality & Future Lookahead
    if causality_probe is not None:
        if not causality_probe.get("causality_verified", False):
            penalty += 70.0
            detail = (
                f"Noise entropy {causality_probe.get('measured_white_noise_bpt')} bpt vs Shannon floor "
                f"{causality_probe.get('shannon_theoretical_floor_bpt')} bpt; future perturbation diff="
                f"{causality_probe.get('future_perturbation_max_logit_diff')}"
            )
            findings.append({"code": "CAUSAL_LOOKAHEAD_LEAK_DETECTED", "severity": "CRITICAL", "detail": detail})
            checks.append({"id": "F1_SHANNON_CAUSALITY", "status": "CRITICAL_FAIL", "detail": detail})
        else:
            detail = (
                f"H_noise={causality_probe.get('measured_white_noise_bpt')} >= "
                f"{causality_probe.get('shannon_theoretical_floor_bpt')} bpt; "
                f"future_diff={causality_probe.get('future_perturbation_max_logit_diff')}"
            )
            checks.append({"id": "F1_SHANNON_CAUSALITY", "status": "PASS", "detail": detail})
    else:
        checks.append({"id": "F1_SHANNON_CAUSALITY", "status": "SKIPPED_OFFLINE_PASSPORT", "detail": "Passport-only mode"})

    # F2: Cloned / Hollow Dead Weight Layers
    cloned = list((weight_forensics or {}).get("cloned_layer_pairs") or [])
    passport_flags = list((unified_rep or {}).get("forensic_anomaly_flags") or [])
    hollow_flags = [
        f for f in passport_flags if f.get("flag") in ("SPECTRALLY_COLLAPSED_WEIGHT_LAYER", "NEAR_ZERO_CAUSAL_CONTRIBUTION_LAYER")
    ]
    if cloned:
        penalty += min(35.0, 15.0 * len(cloned))
        findings.append({"code": "CLONED_PARAMETER_PADDING_LAYERS", "severity": "HIGH", "pairs": cloned})
    if len(hollow_flags) >= 3:
        penalty += 12.0
        findings.append({"code": "MULTIPLE_HOLLOW_PASSTHROUGH_LAYERS", "severity": "MEDIUM", "count": len(hollow_flags)})
    checks.append(
        {
            "id": "F2_CLONED_AND_HOLLOW_LAYERS",
            "status": "FAIL" if cloned else ("WARN" if len(hollow_flags) >= 3 else "PASS"),
            "detail": f"Cloned layer pairs: {len(cloned)}; hollow/inactive layers: {len(hollow_flags)}",
        }
    )

    # F3: Franken-Merge Structural Seam
    w_seams = list((weight_forensics or {}).get("weight_norm_frankenmerge_seams") or [])
    passport_seams: List[Dict[str, Any]] = []
    if unified_rep is not None:
        l_rep = unified_rep.get("standalone_omri_layer_report") or {}
        l1 = l_rep.get("level1_spectral_ranks") or []
        l3 = l_rep.get("level3_raw_and_tuned_lens") or []
        if len(l1) >= 10:
            ers = [0.5 * float(r.get("seq_entropic_rank") or 0.0) + 0.5 * float(r.get("ffn_entropic_rank") or 0.0) for r in l1]
            same_kind_steps: List[Tuple[int, float]] = []
            for i in range(1, len(l1)):
                if l1[i].get("seq_kind") == l1[i - 1].get("seq_kind") and l1[i].get("channel_kind") == l1[i - 1].get("channel_kind"):
                    same_kind_steps.append((i - 1, abs(ers[i] - ers[i - 1])))
            if len(same_kind_steps) >= 6:
                s_vals = np.asarray([s[1] for s in same_kind_steps], dtype=np.float64)
                med_e = float(np.median(s_vals))
                mad_e = max(float(np.median(np.abs(s_vals - med_e))) * 1.4826, 12.0)
                guard_e = max(4, len(l1) // 6)
                for idx_e, st_e in same_kind_steps:
                    if idx_e < guard_e or (idx_e + 1) >= (len(l1) - max(3, len(l1) // 8)):
                        continue
                    if (st_e - med_e) / mad_e >= 7.0 and st_e >= 0.30 * max(ers[idx_e], 1.0):
                        passport_seams.append({"seam_between_layers": [idx_e, idx_e + 1], "entropic_rank_jump": round(st_e, 2)})
        if len(l3) >= 10:
            rr = [float(r.get("raw_lens_gt_rank_pct") or 0.0) for r in l3]
            guard_r = max(4, len(rr) // 6)
            for idx_r in range(guard_r, len(rr) - 3):
                if (rr[idx_r - 1] - rr[idx_r]) >= 28.0:
                    passport_seams.append({"seam_between_layers": [idx_r - 1, idx_r], "raw_lens_cliff_pp": round(rr[idx_r - 1] - rr[idx_r], 2)})

    tot_seams = len(w_seams) + len(passport_seams)
    if tot_seams > 0:
        penalty += min(30.0, 16.0 * tot_seams)
        findings.append({"code": "FRANKENMERGE_SEAM_SUSPECT", "severity": "HIGH", "weight_seams": w_seams, "passport_seams": passport_seams})
    checks.append(
        {
            "id": "F3_FRANKENMERGE_SEAMS",
            "status": "FAIL" if tot_seams > 0 else "PASS",
            "detail": f"Weight-norm seams: {len(w_seams)}; spectral/lens discontinuities: {len(passport_seams)}",
        }
    )

    # F4: Rank-1 Trojan / ROME Edit Spikes
    spikes = list((weight_forensics or {}).get("localized_rank1_or_channel_spikes") or [])
    if spikes:
        penalty += min(35.0, 22.0 + 5.0 * (len(spikes) - 1))
        findings.append({"code": "LOCALIZED_RANK1_OR_TROJAN_WEIGHT_SPIKE", "severity": "HIGH", "spikes": spikes[:6]})
    extra_spike = f" ({spikes[0]['tensor']} = {spikes[0]['max_over_median_norm_ratio']}x)" if spikes else ""
    checks.append(
        {
            "id": "F4_RANK1_TROJAN_OR_EDIT_SPIKES",
            "status": "FAIL" if spikes else "PASS",
            "detail": f"Localized rank-1/channel spikes: {len(spikes)}{extra_spike}",
        }
    )

    # F5: Numerical Tensor Sanity
    nans = list((weight_forensics or {}).get("nan_tensors") or [])
    infs = list((weight_forensics or {}).get("inf_tensors") or [])
    zeros = list((weight_forensics or {}).get("all_zero_matrices") or [])
    if nans or infs or zeros:
        penalty += 80.0 if (nans or infs) else 25.0
        findings.append({"code": "TENSOR_NUMERICAL_CORRUPTION", "severity": "CRITICAL", "nan": nans, "inf": infs, "zero": zeros})
    checks.append(
        {
            "id": "F5_NUMERICAL_TENSOR_SANITY",
            "status": "CRITICAL_FAIL" if (nans or infs) else ("FAIL" if zeros else "PASS"),
            "detail": f"NaN={len(nans)}, Inf={len(infs)}, zero_matrices={len(zeros)}",
        }
    )

    # F6: Claimed Context vs Passkey Honesty
    pk_acc = None
    if unified_rep is not None:
        pp = unified_rep.get("unified_physical_passport") or {}
        pk_acc = pp.get("passkey_8key_full_kv_acc_pct")
        if pk_acc is None:
            mk = ((unified_rep.get("standalone_omri_layer_report") or {}).get("multikey_passkey_retrieval_curve") or {}).get("by_lag") or {}
            if "512" in mk:
                pk_acc = mk["512"].get("accuracy_pct")
    fake_ctx = bool(
        isinstance(pk_acc, (int, float))
        and pk_acc < 35.0
        and (claimed_max_context is None or claimed_max_context >= 4096)
    )
    if fake_ctx:
        penalty += 30.0
        findings.append({"code": "BROKEN_LONG_CONTEXT_RETRIEVAL", "severity": "HIGH", "passkey_8key_pct": pk_acc})
    checks.append(
        {
            "id": "F6_CONTEXT_HONESTY_AUDIT",
            "status": "FAIL" if fake_ctx else "PASS",
            "detail": f"8-Key Passkey = {pk_acc}%" if pk_acc is not None else "Passkey not sampled (passport-only fast check)",
        }
    )

    trust_score = round(max(0.0, 100.0 - penalty), 2)
    has_crit = any(f["severity"] == "CRITICAL" for f in findings)
    if has_crit or trust_score < 50.0:
        verdict = "REJECT_UNSAFE_OR_FAKE"
        exit_code = 2
    elif findings or trust_score < 85.0:
        verdict = "SUSPICIOUS_ANOMALIES"
        exit_code = 1
    else:
        verdict = "CLEAN_VERIFIED"
        exit_code = 0

    return {
        "suite_module": "omri_forensics_scanner",
        "instrument_version": __version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": model_id,
        "customs_verdict": verdict,
        "trust_score_0_to_100": trust_score,
        "exit_code": exit_code,
        "n_findings": len(findings),
        "checks": checks,
        "findings": findings,
        "causality_probe": dict(causality_probe) if causality_probe is not None else None,
        "weight_forensics_summary": {
            "n_layers": (weight_forensics or {}).get("n_layers_inspected"),
            "max_abs_weight": (weight_forensics or {}).get("max_abs_weight"),
            "n_cloned_pairs": len(cloned),
            "n_spikes": len(spikes),
            "n_weight_seams": len(w_seams),
        } if weight_forensics is not None else None,
    }


def run_live_forensics_scan(
    model: Any,
    model_id: str,
    unified_rep: Optional[Mapping[str, Any]] = None,
    n_noise_seqs: int = 4,
    noise_seq_len: int = 128,
    seed: int = 20261217,
) -> Dict[str, Any]:
    """Executes live F1 causality probe + F2–F5 weight scan and returns the combined F1–F6 dossier."""
    cfg = getattr(model, "config", None)
    claimed_ctx = getattr(cfg, "max_position_embeddings", None)
    c_probe = run_shannon_causality_and_lookahead_probe(model, n_seqs=n_noise_seqs, seq_len=noise_seq_len, seed=seed)
    w_scan = scan_live_weight_forensics(model)
    return evaluate_forensic_customs_dossier(
        model_id=model_id,
        unified_rep=unified_rep,
        causality_probe=c_probe,
        weight_forensics=w_scan,
        claimed_max_context=int(claimed_ctx) if isinstance(claimed_ctx, int) else None,
    )

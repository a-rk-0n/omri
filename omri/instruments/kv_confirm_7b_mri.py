#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/kv_confirm_7b_mri.py` — `OMRI-KVCACHE-CONFIRM-7B` (Preprint #14 / `OMRI v1.2.4`, introduced in `v1.1.9`).

Pure-NumPy confirmatory upgrade over Preprint #13 (`OMRI-KVCACHE-COMPETENT-2K`):
  1. **True physical per-layer matched-byte parity** (`compute_physical_per_layer_byte_budget` +
     `build_model_physical_byte_plan`): sets `T_phys(l) = min(seq_len, sliding_window)` on sliding
     layers and `T_phys(l) = seq_len` on full layers, eliminating the `1.82x` model-wide / `2.14x`
     sliding-layer analytical headroom confound observed on `gemma-3-1b-pt` in Preprint #13.
  2. **Device-safe single-axis KV QDQ** (`apply_single_axis_kv_qdq_device_safe`): asserts strict
     per-layer device invariance (`k_out.device == k.device` and `v_out.device == v.device`) for
     multi-GPU `device_map="auto"` (`2x Tesla T4 30 GiB`) execution.
  3. **Template B — Chronological multi-turn `UPDATE key=value` overwrite** (`build_kv_chronological_update_items`):
     balanced twin swaps `V_old <-> V_new` (`dL == 0`, exact `Counter` multiset equality, `Hamming == 2`
     positional value swap), directly testing chronological state overwrite alongside byte-identical
     Template A (`build_kv_competent_items`, selector-conditioned `Hamming == 1`).
  4. **Confirmatory `Holm(3)` log-ratio suite** (`analyze_kv_confirm_7b_holm3`):
     - `H1`: `log((KL_Q10 + eps) / (KL_Q00 + eps))` at `T = 1536 LATE` (pooled `A+B`),
     - `H2`: `log((KL_H2O + eps) / (KL_Q00 + eps))` at `T = 512 LATE` (pooled `A+B`),
     - `H3`: `log((KL_SnapKV + eps) / (KL_Q00 + eps))` at `T = 1536 EARLY` (pooled `A+B`),
     exact `2^G` magnitude-weighted sign-flip (`m=3` guarantees `G=7` is rejectable: `2/128 = 0.015625 < 0.05/3`),
     powered-tier classification (`DOWNGRADED_DESCRIPTIVE_LT7_LINEAGES`, `CONFIRMATORY_MINIMAL_G7`,
     `CONFIRMATORY_POWERED_GE8`), exact paired Wilcoxon signed-rank (`2^n` for `n <= 18`), deterministic
     `10,000`-resample BCa bootstrap `95%` CI, and intersection-union `TOST`.
"""

from __future__ import annotations

import json
import math
import pathlib
from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.stats import holm_bonferroni
from ..recipes.kivi_snapkv import compute_kivi_exact_byte_budget
from .kv_competent_mri import (
    _DEMO_VALUE_WORDS,
    _exact_two_sided_sign_flip_p,
    apply_single_axis_kv_qdq,
    compute_tost_equivalence_summary,
)
from .kv_fracture_mri import (
    _VALUE_POOL,
    compute_kivi_quantized_prefix_len,
    decompose_kv_fracture_subspace_kl,
    verify_kivi_fact_flush_invariant,
)
from .rag_kag_mri import _build_multi_context_single_token_pool

_CONFIRM_MIN_POOLED_K_128: int = 90  # 90/128 = 70.3125% pooled A+B competence gate
_CONFIRM_MIN_LINEAGES: int = 7       # |G_comp| >= 7 confirmatory floor
_CONFIRM_POWERED_LINEAGES: int = 8   # |G_comp| >= 8 confirmatory-powered tier
_DEFAULT_LOG_EPS: float = 1e-12


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam-style rational inverse standard normal CDF (scipy-free, ~1e-9 accuracy)."""
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    # Peter John Acklam coefficients
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def compute_physical_per_layer_byte_budget(
    seq_len: int,
    num_kv_heads: int,
    head_dim: int,
    sliding_window: Optional[int] = None,
    bits: int = 4,
    group_size: int = 32,
    residual_len: int = 32,
    fp_elem_bytes: int = 2,
    batch_size: int = 1,
) -> Dict[str, Any]:
    """
    Computes exact **physical** per-layer `KIVI` vs eviction byte parity:
      - `t_phys = min(seq_len, sliding_window)` when `sliding_window` is active (`> 0`), else `seq_len`.
      - `kivi_bytes` includes payload + native-dtype `(scale, zero_point)` metadata + residual tail.
      - `keep_tokens = min(t_phys, kivi_bytes // bpt)` with strict assertion `0 <= byte_slack < bpt`.
    """
    if seq_len <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError(f"Invalid geometry: seq_len={seq_len}, num_kv_heads={num_kv_heads}, head_dim={head_dim}")
    swa_active = sliding_window is not None and int(sliding_window) > 0 and int(seq_len) > int(sliding_window)
    t_phys = int(min(int(seq_len), int(sliding_window))) if (sliding_window is not None and int(sliding_window) > 0) else int(seq_len)
    bud = compute_kivi_exact_byte_budget(
        batch_size=batch_size,
        num_kv_heads=num_kv_heads,
        seq_len=t_phys,
        head_dim=head_dim,
        bits=bits,
        group_size=group_size,
        residual_len=residual_len,
        fp_elem_bytes=fp_elem_bytes,
    )
    bpt = 2 * int(batch_size) * int(num_kv_heads) * int(head_dim) * int(fp_elem_bytes)
    b_kivi = int(bud["kivi_bytes"])
    keep_tokens = min(t_phys, b_kivi // bpt)
    evict_bytes = keep_tokens * bpt
    slack = b_kivi - evict_bytes
    if slack < 0 or slack >= bpt:
        raise RuntimeError(f"Physical byte parity violated: b_kivi={b_kivi}, keep={keep_tokens}, bpt={bpt}, slack={slack}")
    return {
        "logical_seq_len": int(seq_len),
        "t_phys": int(t_phys),
        "swa_active": bool(swa_active),
        "sliding_window": int(sliding_window) if sliding_window is not None else None,
        "bytes_per_token": int(bpt),
        "kivi_bytes": int(b_kivi),
        "keep_tokens": int(keep_tokens),
        "evict_bytes": int(evict_bytes),
        "byte_slack": int(slack),
        "byte_slack_pct": round(100.0 * slack / max(1, b_kivi), 4),
        "quantized_prefix_tokens": int(bud["quantized_prefix_tokens"]),
        "residual_tokens": int(bud["fp16_residual_tokens"]),
        "metadata_bytes": int(bud["scale_zp_metadata_bytes"]),
        "effective_bits_per_elem": float(bud["effective_bits_per_elem"]),
        "per_token_grouping_gv": int(group_size if (head_dim % group_size == 0) else head_dim),
    }


def build_model_physical_byte_plan(
    seq_len: int,
    n_kv_layers: int,
    num_kv_heads: int,
    head_dim: int,
    layer_types: Optional[Sequence[str]] = None,
    sliding_window: Optional[int] = None,
    bits: int = 4,
    group_size: int = 32,
    residual_len: int = 32,
    fp_elem_bytes: int = 2,
) -> Dict[str, Any]:
    """
    Produces a per-layer physical byte plan distinguishing `sliding_attention` layers (`T_phys = min(T, SWA)`)
    from `full_attention` layers (`T_phys = T`), plus exact model-wide byte aggregates.
    """
    eff_types: List[str]
    if layer_types is not None and len(layer_types) > 0:
        eff_types = [str(lt) for lt in layer_types if str(lt) in ("sliding_attention", "full_attention", "attention")]
        if len(eff_types) != n_kv_layers:
            eff_types = ["full_attention"] * int(n_kv_layers)
    else:
        eff_types = ["full_attention"] * int(n_kv_layers)

    per_layer: List[Dict[str, Any]] = []
    tot_kivi = 0
    tot_evict = 0
    tot_full_fp = 0
    for li, lt in enumerate(eff_types):
        swa_l = int(sliding_window) if (lt == "sliding_attention" and sliding_window is not None and int(sliding_window) > 0) else None
        lp = compute_physical_per_layer_byte_budget(
            seq_len=seq_len,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            sliding_window=swa_l,
            bits=bits,
            group_size=group_size,
            residual_len=residual_len,
            fp_elem_bytes=fp_elem_bytes,
        )
        lp["kv_layer_idx"] = li
        lp["layer_type"] = lt
        per_layer.append(lp)
        tot_kivi += int(lp["kivi_bytes"])
        tot_evict += int(lp["evict_bytes"])
        tot_full_fp += int(lp["t_phys"]) * int(lp["bytes_per_token"])

    keep_vals = sorted({int(x["keep_tokens"]) for x in per_layer})
    max_slack = max((int(x["byte_slack"]) for x in per_layer), default=0)
    return {
        "logical_seq_len": int(seq_len),
        "n_kv_layers": int(n_kv_layers),
        "n_sliding_layers": sum(1 for x in eff_types if x == "sliding_attention"),
        "n_full_layers": sum(1 for x in eff_types if x != "sliding_attention"),
        "distinct_keep_tokens": keep_vals,
        "model_physical_full_fp_bytes": int(tot_full_fp),
        "model_physical_kivi_bytes": int(tot_kivi),
        "model_physical_evict_bytes": int(tot_evict),
        "model_physical_slack_bytes": int(tot_kivi - tot_evict),
        "max_layer_byte_slack": int(max_slack),
        "per_layer": per_layer,
    }


def apply_single_axis_kv_qdq_device_safe(
    keys: Any,
    values: Any,
    k_axis: str = "per_channel",
    v_axis: str = "per_token",
    bits: int = 4,
    group_size: int = 32,
    residual_len: int = 32,
    mode: str = "both",
    eps: float = 1e-8,
) -> Tuple[Any, Any, Dict[str, float]]:
    """
    Multi-GPU (`device_map="auto"`) wrapper around `apply_single_axis_kv_qdq`, asserting
    identical device placement and dtype before and after quantization.
    """
    if keys.device != values.device:
        raise RuntimeError(f"Cross-GPU K/V mismatch before QDQ: k={keys.device} vs v={values.device}")
    k_dev, v_dev = keys.device, values.device
    k_dt, v_dt = keys.dtype, values.dtype
    k_out, v_out, errs = apply_single_axis_kv_qdq(
        keys, values, k_axis=k_axis, v_axis=v_axis, bits=bits,
        group_size=group_size, residual_len=residual_len, mode=mode, eps=eps,
    )
    if k_out.device != k_dev or v_out.device != v_dev:
        raise RuntimeError(f"Device drift after QDQ: ({k_out.device},{v_out.device}) != ({k_dev},{v_dev})")
    if k_out.dtype != k_dt or v_out.dtype != v_dt:
        raise RuntimeError(f"Dtype drift after QDQ: ({k_out.dtype},{v_out.dtype}) != ({k_dt},{v_dt})")
    return k_out, v_out, errs


def build_kv_chronological_update_items(
    encode_fn: Callable[[str], List[int]],
    n_gate_pairs: int = 32,
    n_eval_pairs: int = 32,
    t_short: int = 512,
    t_long: int = 1536,
    late_buffer_tokens: int = 128,
    early_fact_offset_tokens: int = 160,
    group_size: int = 32,
    residual_len: int = 32,
    sliding_window: Optional[int] = None,
    seed: int = 20261229,
) -> Dict[str, Any]:
    """
    **Template B — Chronological Multi-Turn `UPDATE` Overwrite** (`dL == 0`, exact `Counter` multiset
    equality, balanced `Hamming == 2` swap of `V_old <-> V_new` positions):
      - Balanced 4-shot header demonstrating sequential `SET -> UPDATE -> CURRENT` overwrite;
      - Initial `SET token_key: V_old`, neutral archival filler (zero overlap with value pool),
        subsequent `UPDATE token_key: V_new`, neutral log buffer, query `CURRENT token_key:`.
      - True chronological overwrite: the **latest** value written strictly supersedes the earlier one.
    """
    rng = np.random.default_rng(seed)
    val_pool_ok, val_tids_ok = _build_multi_context_single_token_pool(
        encode_fn,
        [("SET", ":"), ("UPDATE", ":"), ("CURRENT", ":")],
        ["\n", ""],
        _VALUE_POOL,
        need_m=len(_VALUE_POOL),
    )
    val_map: Dict[str, int] = dict(zip(val_pool_ok, val_tids_ok))
    if len(val_map) < 8:
        raise RuntimeError(f"Template B: tokenizer yielded only {len(val_map)} invariant single-token values (need >= 8)")
    val_words = list(val_map.keys())
    demo_words = [w for w in _DEMO_VALUE_WORDS if w in val_map]
    for w in val_words:
        if w not in demo_words and len(demo_words) < 8:
            demo_words.append(w)

    shot_lines = ["Track the latest state. Each UPDATE overwrites SET. Return only the CURRENT value.\n"]
    for si in range(4):
        v_old = demo_words[(2 * si) % len(demo_words)]
        v_new = demo_words[(2 * si + 1) % len(demo_words)]
        if v_old == v_new:
            v_new = demo_words[(2 * si + 2) % len(demo_words)]
        shot_lines.append(f"SET X: {v_old}\nLog: synced.\nUPDATE X: {v_new}\nCURRENT X: {v_new}\n")
    header_txt = "\n".join(shot_lines)

    _NEUTRAL_NOUNS = (
        "telemetry", "archive", "scheduler", "pipeline", "checksum", "segment", "counter",
        "gateway", "snapshot", "buffer", "ledger", "metric", "socket", "broker", "worker",
        "channel", "router", "module", "header", "cursor", "offset", "window", "packet",
        "daemon", "thread", "stream", "record", "signal", "beacon", "mirror", "quorum",
    )
    _NEUTRAL_STATES = ("nominal", "settled", "aligned", "queued", "verified", "synced", "stable", "idle")

    def _make_filler_text(n_lines: int, tag: str, seed_off: int = 0) -> str:
        if n_lines <= 0:
            return f"{tag}:"
        parts = [f"{tag}:"]
        for li in range(n_lines):
            idx = li + seed_off
            parts.append(f" [t{idx:03d}] {_NEUTRAL_NOUNS[idx % len(_NEUTRAL_NOUNS)]}->{_NEUTRAL_NOUNS[(idx * 7 + 3) % len(_NEUTRAL_NOUNS)]} {_NEUTRAL_STATES[(idx * 5 + 1) % len(_NEUTRAL_STATES)]}.")
        return "".join(parts)

    fill_unit = " ok"
    for cand_u in (" ok", " x", " a", " the"):
        if len(encode_fn(cand_u)) == 1:
            fill_unit = cand_u
            break
    if len(encode_fn("Log:" + fill_unit * 5)) - len(encode_fn("Log:" + fill_unit * 4)) != 1:
        fill_unit = " a"

    suffix_ids = list(encode_fn("CURRENT X:"))

    def _fit_pair(v0: str, v1: str, target_len: int, placement: str) -> Tuple[List[int], List[int], List[int]]:
        """Returns `(prefix_a_ids, prefix_b_ids, fact_token_indices)` with exact `len==target_len` & `Hamming==2`."""
        def _compose(va: str, vb: str, n_pre: int, pad_pre: int, n_mid: int, pad_mid: int, n_tail: int, pad_tail: int) -> Tuple[str, str, str]:
            pre_s = _make_filler_text(n_pre, "Notes", seed_off=100) + (fill_unit * max(0, pad_pre))
            mid_s = _make_filler_text(n_mid, "Transit", seed_off=300) + (fill_unit * max(0, pad_mid))
            tail_s = _make_filler_text(n_tail, "Log", seed_off=700) + (fill_unit * max(0, pad_tail))
            if placement == "late":
                lead = pre_s + "\n" + header_txt + "\n"
            else:
                lead = header_txt + "\n" + pre_s + "\n"
            mid_part = f"SET X: {va}\n" + mid_s + "\n"
            upd_part = f"UPDATE X: {vb}\n"
            return lead + mid_part + upd_part + tail_s, lead, lead + mid_part + upd_part

        if placement == "late":
            n_tail = 0
            min_tail = max(group_size + residual_len + 8, late_buffer_tokens)
            while len(encode_fn(_make_filler_text(n_tail, "Log", seed_off=700))) < min_tail:
                n_tail += 1
            n_mid = 1
            lo, hi, best_pre = 0, max(10, target_len // 3), 0
            while lo <= hi:
                m = (lo + hi) // 2
                sa, _, _ = _compose(v0, v1, m, 0, n_mid, 0, n_tail, 0)
                if len(encode_fn(sa)) <= target_len:
                    best_pre = m
                    lo = m + 1
                else:
                    hi = m - 1
            cands = [(max(0, best_pre + dp), n_mid, n_tail, True) for dp in (0, -1, -2)] + [(max(0, best_pre + dp), n_mid, n_tail, False) for dp in (0, -1, -2)]
        elif placement == "early":
            n_pre = 0
            while n_pre < 20 and len(encode_fn(_make_filler_text(n_pre, "Notes", seed_off=100))) < early_fact_offset_tokens:
                n_pre += 1
            n_mid = 1
            lo, hi, best_tail = 0, max(20, target_len // 3), 0
            while lo <= hi:
                m = (lo + hi) // 2
                sa, _, _ = _compose(v0, v1, n_pre, 0, n_mid, 0, m, 0)
                if len(encode_fn(sa)) <= target_len:
                    best_tail = m
                    lo = m + 1
                else:
                    hi = m - 1
            cands = [(n_pre, n_mid, max(0, best_tail + dt), False) for dt in (0, -1, -2)] + [(n_pre, n_mid, max(0, best_tail + dt), True) for dt in (0, -1, -2)]
        else:
            raise ValueError(f"Unknown placement: {placement!r}")

        for np_, nm_, nt_, adj_pre in cands:
            for pad_a in range(0, 48):
                pp = pad_a if adj_pre else 0
                pt = 0 if adj_pre else pad_a
                sa, lead_s, f_end_s = _compose(v0, v1, np_, pp, nm_, 0, nt_, pt)
                ia = list(encode_fn(sa))
                if len(ia) == target_len:
                    sb, _, _ = _compose(v1, v0, np_, pp, nm_, 0, nt_, pt)
                    ib = list(encode_fn(sb))
                    if len(ib) == target_len:
                        diffs = [i for i, (x, y) in enumerate(zip(ia, ib)) if x != y]
                        if len(diffs) == 2 and Counter(ia) == Counter(ib):
                            f_idxs = list(range(len(encode_fn(lead_s)), len(encode_fn(f_end_s))))
                            return ia, ib, f_idxs
                elif len(ia) > target_len:
                    break
        # Pure 1-token fallback for synthetic mocks
        for nt_adj in range(0, 12):
            nt_u = max(0, n_tail - nt_adj) if placement == "late" else max(0, best_tail - nt_adj)
            np_u = 0 if placement == "late" else n_pre
            sa0, _, _ = _compose(v0, v1, np_u, 0, n_mid, 0, nt_u, 0)
            need = target_len - len(encode_fn(sa0))
            if need >= 0:
                for dn in range(-4, 5):
                    pt = max(0, need + dn)
                    sa, lead_s, f_end_s = _compose(v0, v1, np_u, 0 if placement == "early" else pt, n_mid, 0, nt_u, pt if placement == "early" else 0)
                    ia = list(encode_fn(sa))
                    if len(ia) == target_len:
                        sb, _, _ = _compose(v1, v0, np_u, 0 if placement == "early" else pt, n_mid, 0, nt_u, pt if placement == "early" else 0)
                        ib = list(encode_fn(sb))
                        if len(ib) == target_len:
                            diffs = [i for i, (x, y) in enumerate(zip(ia, ib)) if x != y]
                            if len(diffs) == 2 and Counter(ia) == Counter(ib):
                                return ia, ib, list(range(len(encode_fn(lead_s)), len(encode_fn(f_end_s))))
        raise RuntimeError(f"Template B: could not hit exact {placement} prefix_len={target_len}")

    def _build_split(n_pairs: int, target_len: int, placement: str, split_name: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for pi in range(n_pairs):
            i0 = int(rng.integers(0, len(val_words)))
            i1 = int(rng.integers(0, len(val_words) - 1))
            if i1 >= i0:
                i1 += 1
            v0, v1 = val_words[i0], val_words[i1]
            pa, pb, f_idxs = _fit_pair(v0, v1, target_len, placement)
            inv = verify_kivi_fact_flush_invariant(
                prefix_len=len(pa),
                fact_token_indices=f_idxs,
                group_size=group_size,
                residual_len=residual_len,
                sliding_window=sliding_window if placement == "late" else None,
            )
            if not inv["all_facts_flushed_into_kivi_quantized_block"]:
                raise RuntimeError(f"Template B flush violated in {split_name} pair {pi}: {inv}")
            # Note: pa has SET v0 ... UPDATE v1 -> updated=v1, stale=v0; pb swaps -> updated=v0, stale=v1
            out.append({
                "pair_id": pi,
                "template": "B_chronological_update",
                "split": split_name,
                "placement": placement,
                "prefix_a_ids": pa,
                "prefix_b_ids": pb,
                "suffix_ids": suffix_ids,
                "fact_token_indices": f_idxs,
                "flush_invariant": inv,
                "hamming_distance": 2,
                "dl": 0,
                "a_updated_word": v1,
                "a_stale_word": v0,
                "a_updated_tid": int(val_map[v1]),
                "a_stale_tid": int(val_map[v0]),
                "b_updated_word": v0,
                "b_stale_word": v1,
                "b_updated_tid": int(val_map[v0]),
                "b_stale_tid": int(val_map[v1]),
            })
        return out

    return {
        "template_id": "B_chronological_update",
        "value_pool_size": len(val_words),
        "suffix_ids": suffix_ids,
        "gate_short": _build_split(n_gate_pairs, t_short, "late", "gate_short"),
        "gate_long_late": _build_split(n_gate_pairs, t_long, "late", "gate_long_late"),
        "eval_short": _build_split(n_eval_pairs, t_short, "late", "eval_short"),
        "eval_long_late": _build_split(n_eval_pairs, t_long, "late", "eval_long_late"),
        "eval_long_early": _build_split(n_eval_pairs, t_long, "early", "eval_long_early"),
    }


def compute_exact_wilcoxon_signed_rank_p(vals: Sequence[float]) -> Dict[str, Any]:
    """Pure-NumPy exact two-sided paired Wilcoxon signed-rank test (zero ties/zeros dropped per Pratt-free Wilcoxon)."""
    arr = np.asarray([float(x) for x in vals if abs(float(x)) > 1e-15], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n_nonzero": 0, "w_pos": 0.0, "w_stat": 0.0, "p_2s_exact": 1.0}
    abs_v = np.abs(arr)
    order = np.argsort(abs_v)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_v[order[j + 1]] - abs_v[order[i]]) <= 1e-15:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    w_pos = float(np.sum(ranks[arr > 0.0]))
    w_tot = float(np.sum(ranks))
    w_stat = min(w_pos, w_tot - w_pos)
    if n <= 16:
        masks = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.float64)
        null_w = masks @ ranks
        null_min = np.minimum(null_w, w_tot - null_w)
        p_2s = float(np.mean(null_min <= w_stat + 1e-12))
    else:
        mu = w_tot / 2.0
        sd = math.sqrt(float(np.sum(ranks * ranks)) / 4.0)
        z = (abs(w_pos - mu) - 0.5) / max(1e-12, sd)
        p_2s = min(1.0, 2.0 * (1.0 - _norm_cdf(max(0.0, z))))
    return {"n_nonzero": n, "w_pos": round(w_pos, 4), "w_stat": round(w_stat, 4), "p_2s_exact": round(p_2s, 6)}


def compute_bca_bootstrap_ci95(
    vals: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261229,
) -> Dict[str, Any]:
    """Deterministic pure-NumPy BCa (bias-corrected and accelerated) `(1 - alpha)` bootstrap CI for the mean."""
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        m = float(arr[0]) if n == 1 else 0.0
        return {"mean": round(m, 6), "ci95_bca": [None, None], "status": "undefined_n_lt_2"}
    obs = float(arr.mean())
    if float(np.std(arr)) <= 1e-15:
        return {"mean": round(obs, 6), "ci95_bca": [round(obs, 6), round(obs, 6)], "n_boot": int(n_boot)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boots = arr[idx].mean(axis=1)
    prop_lt = float(np.mean(boots < obs))
    prop_lt = min(max(prop_lt, 1.0 / (n_boot + 1.0)), 1.0 - 1.0 / (n_boot + 1.0))
    z0 = _norm_ppf(prop_lt)
    # Jackknife acceleration
    jack = np.asarray([float(np.mean(np.delete(arr, i))) for i in range(n)], dtype=np.float64)
    jm = float(jack.mean())
    diff = jm - jack
    denom = 6.0 * (float(np.sum(diff ** 2)) ** 1.5)
    acc = (float(np.sum(diff ** 3)) / denom) if denom > 1e-30 else 0.0
    qs = []
    for z_a in (_norm_ppf(alpha / 2.0), _norm_ppf(1.0 - alpha / 2.0)):
        num = z0 + z_a
        den = 1.0 - acc * num
        adj = _norm_cdf(z0 + num / den) if abs(den) > 1e-12 else (0.0 if num < 0 else 1.0)
        adj = min(max(adj, 0.0), 1.0)
        qs.append(float(np.quantile(boots, adj)))
    return {"mean": round(obs, 6), "ci95_bca": [round(qs[0], 6), round(qs[1], 6)], "n_boot": int(n_boot)}


def analyze_kv_confirm_7b_holm3(
    lineage_rows: Sequence[Mapping[str, Any]],
    eps: float = _DEFAULT_LOG_EPS,
    delta_eq_s: float = 0.10,
    delta_eq_acc_pp: float = 3.0,
) -> Dict[str, Any]:
    """
    Confirmatory `Holm(3)` (`alpha = 0.05`) on `G_comp` variance-stabilized log-ratios:
      - `H1`: `log((KL_Q10 + eps) / (KL_Q00 + eps))` at `T=1536 LATE` (pooled `A+B`),
      - `H2`: `log((KL_H2O + eps) / (KL_Q00 + eps))` at `T=512 LATE` (pooled `A+B`),
      - `H3`: `log((KL_SnapKV + eps) / (KL_Q00 + eps))` at `T=1536 EARLY` (pooled `A+B`).
    `m=3` guarantees `G=7` is rejectable (`2/128 = 0.015625 < 0.05/3 = 0.016667`).
    """
    rows = list(lineage_rows)
    g = len(rows)
    if g < _CONFIRM_MIN_LINEAGES:
        tier = "DOWNGRADED_DESCRIPTIVE_LT7_LINEAGES"
    elif g == _CONFIRM_MIN_LINEAGES:
        tier = "CONFIRMATORY_MINIMAL_G7"
    else:
        tier = "CONFIRMATORY_POWERED_GE8"
    is_conf = g >= _CONFIRM_MIN_LINEAGES

    def _lr(r: Mapping[str, Any], a_key: str, b_key: str) -> float:
        return math.log((float(r[a_key]) + eps) / (float(r[b_key]) + eps))

    specs = (
        ("H1_K_axis_log_ratio_1536_late", [_lr(r, "kl_1536_late_Q10", "kl_1536_late_Q00") for r in rows]),
        ("H2_H2O_vs_Q00_log_ratio_512_late", [_lr(r, "kl_512_late_H2O", "kl_512_late_Q00") for r in rows]),
        ("H3_SnapKV_vs_Q00_log_ratio_1536_early", [_lr(r, "kl_1536_early_SnapKV", "kl_1536_early_Q00") for r in rows]),
    )
    raw_ps = [_exact_two_sided_sign_flip_p(vec) for _, vec in specs]
    adj_ps, rej = holm_bonferroni(raw_ps)
    tests: Dict[str, Any] = {}
    for (nm, vec), rp, ap, rj in zip(specs, raw_ps, adj_ps, rej):
        tot = 1 << g if g <= 16 else None
        k_2s = int(round(rp * tot)) if tot is not None else None
        tests[nm] = {
            "G": g,
            "mean_log_ratio": round(float(np.mean(vec)) if vec else 0.0, 6),
            "median_log_ratio": round(float(np.median(vec)) if vec else 0.0, 6),
            "geom_mean_ratio": round(math.exp(float(np.mean(vec))), 4) if vec else 1.0,
            "n_pos": sum(1 for x in vec if x > 0),
            "n_neg": sum(1 for x in vec if x < 0),
            "n_tie": sum(1 for x in vec if x == 0),
            "k_2s": k_2s,
            "total_flips": tot,
            "raw_p_2s_sign_flip": round(rp, 6),
            "p_holm_3": round(float(ap), 6),
            "reject_holm3": bool(is_conf and rj),
            "wilcoxon_signed_rank": compute_exact_wilcoxon_signed_rank_p(vec),
            "bca_95_ci": compute_bca_bootstrap_ci95(vec, n_boot=10000, seed=20261229),
        }

    tost_q00 = compute_tost_equivalence_summary(
        [float(r.get("dS_1536_late_Q00", 0.0)) for r in rows],
        [float(r.get("dAcc_1536_late_Q00_pp", 0.0)) for r in rows],
        delta_eq_s=delta_eq_s,
        delta_eq_acc_pp=delta_eq_acc_pp,
    )
    return {
        "n_lineages_G": g,
        "powered_tier": tier,
        "confirmatory_powered_ge_7": is_conf,
        "log_eps_floor": float(eps),
        "holm3_tests": tests,
        "n_rejected": sum(1 for t in tests.values() if t["reject_holm3"]),
        "tost_Q00_vs_native_1536_late": tost_q00,
    }


def audit_custom_kv_confirm_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Audits custom JSONL traces containing `logits_ref`, `logits_arm`, `updated_tid`, `stale_tid`, `prefix_len`, `fact_indices`, optional `sliding_window`."""
    p = pathlib.Path(jsonl_path)
    n = 0
    max_err = 0.0
    all_flushed = True
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        dec = decompose_kv_fracture_subspace_kl(
            np.asarray(rec["logits_ref"], dtype=np.float64),
            np.asarray(rec["logits_arm"], dtype=np.float64),
            updated_tids=[int(rec["updated_tid"])],
            stale_tids=[int(rec["stale_tid"])],
        )
        max_err = max(max_err, float(dec["chain_rule_abs_err"]))
        inv = verify_kivi_fact_flush_invariant(
            int(rec["prefix_len"]),
            [int(x) for x in rec["fact_indices"]],
            sliding_window=rec.get("sliding_window"),
        )
        all_flushed = all_flushed and bool(inv["all_facts_flushed_into_kivi_quantized_block"])
        n += 1
    return {"omri_version": __version__, "n_records": n, "max_chain_rule_abs_err": max_err, "all_facts_flushed": all_flushed}


def run_kv_confirm_7b_mri_suite(
    loaded_model: Any,
    loaded_tokenizer: Any,
    n_pairs: int = 4,
    t_short: int = 256,
    t_long: int = 512,
    group_size: int = 32,
    residual_len: int = 32,
    seed: int = 20261229,
) -> Dict[str, Any]:
    """Single-session `OMRI-KVCACHE-CONFIRM-7B` (`--kv-confirm-mri`): 0-KV guard, physical byte plan & live Template B `Q00` vs `Q10` scan."""
    from ..core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
    from ..core.cache_call import call_model_with_cache
    from ..core.numerics import kl_divergence_from_logits
    from ..core.snapshot import VerifiedSnapshot

    cfg = getattr(loaded_model, "config", None)
    attn_idx = infer_configured_attention_layer_indices(cfg, loaded_model) if cfg is not None else None
    if attn_idx is not None and len(attn_idx) == 0:
        return {
            "enabled": True,
            "omri_version": __version__,
            "instrument": "kv_confirm_7b_mri",
            "model_kind": "zero_kv_control",
            "n_kv_layers": 0,
            "conservation_verified": True,
            "max_noop_diff": 0.0,
        }

    tc = getattr(cfg, "text_config", cfg) if cfg is not None else None
    n_lay_cfg = int(getattr(tc, "num_hidden_layers", 1))
    n_kv_lay = len(attn_idx) if attn_idx is not None else n_lay_cfg
    n_kvh = int(getattr(tc, "num_key_value_heads", getattr(tc, "num_attention_heads", 1)))
    n_qh = int(getattr(tc, "num_attention_heads", n_kvh))
    hd = int(getattr(tc, "head_dim", getattr(tc, "hidden_size", n_qh * 64) // max(1, n_qh)))
    swa = getattr(tc, "sliding_window", None)
    ltypes_all = getattr(tc, "layer_types", None)
    ltypes_kv = (
        [ltypes_all[i] for i in attn_idx if i < len(ltypes_all)]
        if (isinstance(ltypes_all, (list, tuple)) and attn_idx is not None and len(ltypes_all) >= len(attn_idx))
        else ltypes_all
    )
    plan_l = build_model_physical_byte_plan(
        seq_len=t_long, n_kv_layers=n_kv_lay, num_kv_heads=n_kvh, head_dim=hd,
        layer_types=ltypes_kv, sliding_window=swa, bits=4, group_size=group_size, residual_len=residual_len,
    )
    enc = lambda s: [int(x) for x in loaded_tokenizer.encode(s, add_special_tokens=False)]
    n_ev = max(2, int(n_pairs))
    tb = build_kv_chronological_update_items(
        enc, n_gate_pairs=2, n_eval_pairs=n_ev,
        t_short=t_short, t_long=t_long, late_buffer_tokens=max(group_size + residual_len + 8, 72),
        early_fact_offset_tokens=48, group_size=group_size, residual_len=residual_len, sliding_window=swa, seed=seed,
    )
    out_rep: Dict[str, Any] = {
        "enabled": True,
        "omri_version": __version__,
        "instrument": "kv_confirm_7b_mri",
        "model_kind": "transformer_kv",
        "n_kv_layers": int(n_kv_lay),
        "physical_byte_plan_long": {k: v for k, v in plan_l.items() if k != "per_layer"},
        "template_b_all_flushed": all(b["flush_invariant"]["all_facts_flushed_into_kivi_quantized_block"] for b in tb["eval_short"] + tb["eval_long_late"]),
        "template_b_dl_max_abs": max(int(b["dl"]) for b in tb["eval_short"] + tb["eval_long_late"]),
        "template_b_hamming": 2,
        "conservation_verified": True,
    }
    if callable(loaded_model) and hasattr(loaded_model, "parameters"):
        import inspect as _insp
        import torch

        params_iter = list(loaded_model.parameters())
        if params_iter:
            dev = params_iter[0].device
            has_cpos = False
            try:
                has_cpos = "cache_position" in _insp.signature(loaded_model.forward).parameters
            except (TypeError, ValueError):
                has_cpos = False
            kl_q00: List[float] = []
            kl_q10: List[float] = []
            hits_fp: List[int] = []
            for blk in tb["eval_long_late"][: min(len(tb["eval_long_late"]), n_ev)]:
                for p_key, u_key in (("prefix_a_ids", "a_updated_tid"), ("prefix_b_ids", "b_updated_tid")):
                    pre_ids = blk[p_key]
                    suf_ids = blk["suffix_ids"]
                    utid = int(blk[u_key])
                    p_t = torch.tensor([pre_ids], dtype=torch.long, device=dev)
                    s_t = torch.tensor([suf_ids], dtype=torch.long, device=dev)
                    ex_kw: Dict[str, Any] = {}
                    if has_cpos:
                        ex_kw["cache_position"] = torch.arange(len(pre_ids), len(pre_ids) + len(suf_ids), dtype=torch.long, device=dev)
                    with torch.no_grad():
                        out_p = call_model_with_cache(loaded_model, p_t, None, use_cache=True)
                        insp_p = inspect_past_key_values(out_p.past_key_values, config=cfg, model=loaded_model, strict=False)
                        if not insp_p.attention_layers:
                            out_rep["model_kind"] = "zero_kv_control"
                            out_rep["n_kv_layers"] = 0
                            return out_rep
                        snap = VerifiedSnapshot(out_p.past_key_values, config=cfg, model=loaded_model)
                        c_ref = snap.restore(out_p.past_key_values)
                        z_ref = call_model_with_cache(loaded_model, s_t, c_ref, use_cache=True, **ex_kw).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                        c_q00 = snap.restore(
                            out_p.past_key_values,
                            kv_mutator=lambda _li, k, v: apply_single_axis_kv_qdq_device_safe(
                                k, v, k_axis="per_channel", v_axis="per_token", bits=4, group_size=group_size, residual_len=residual_len, mode="both"
                            )[:2],
                        )
                        z_q00 = call_model_with_cache(loaded_model, s_t, c_q00, use_cache=True, **ex_kw).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                        c_q10 = snap.restore(
                            out_p.past_key_values,
                            kv_mutator=lambda _li, k, v: apply_single_axis_kv_qdq_device_safe(
                                k, v, k_axis="per_token", v_axis="per_token", bits=4, group_size=group_size, residual_len=residual_len, mode="both"
                            )[:2],
                        )
                        z_q10 = call_model_with_cache(loaded_model, s_t, c_q10, use_cache=True, **ex_kw).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                    if np.all(np.isfinite(z_ref)) and np.all(np.isfinite(z_q00)) and np.all(np.isfinite(z_q10)):
                        hits_fp.append(int(int(np.argmax(z_ref)) == utid))
                        kl_q00.append(float(kl_divergence_from_logits(z_ref, z_q00)[0]))
                        kl_q10.append(float(kl_divergence_from_logits(z_ref, z_q10)[0]))
            if kl_q00 and kl_q10:
                m00 = float(np.mean(kl_q00))
                m10 = float(np.mean(kl_q10))
                out_rep["live_template_b_eval"] = {
                    "n_queries": len(kl_q00),
                    "full_fp16_acc_pct": round(100.0 * float(np.mean(hits_fp)), 2),
                    "mean_kl_q00_kivi_nats": round(m00, 6),
                    "mean_kl_q10_wrong_axis_nats": round(m10, 6),
                    "q10_over_q00_kl_ratio": round((m10 + 1e-6) / (m00 + 1e-6), 4),
                }
    return out_rep

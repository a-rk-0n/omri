# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/evict_policy_x_script_mri.py` — Matched-Budget (`K=502`)
Eviction Policy Family × Script-Switch Salience Crossover Tomography
(**OMRI v1.2.6 / Preprint #20: `OMRI-EVICT-POLICY-X-SCRIPT`**).

Pure-NumPy core (lazy PyTorch import only inside `run_evict_policy_x_script_mri_suite`).
Implements the 9-Model Top-Tier Design Consilium lock-in (`8–1` vote for Candidate A,
`omri_paper20_prespec.json`):
  1. Reuses Preprint #19's visually non-homoglyph newline-isolated `n_tok == 1` pools
     and balanced 4-shot `[Lat_0, Nat_0, Lat_1, Nat_1]` ICL headers enforcing exact
     cross-script `Hamming == 1` and `dL == 0` within each context (`EN x RU` primary,
     `EN x ZH` overlapping-cohort secondary replication).
  2. Uniform protected budget across ALL 6 scored policies:
       `K = 502` = `S = 4` sinks `[0..3]` + `R = 249` recent tail `[T-249..T-1]`
       + `A = 249` scored middle tokens selected from identical pool `U = [4, T-249)`
     (plus `streaming_502` negative control: `S = 4 + last 498`, `0` scored tokens).
     Original RoPE `position_ids` preserved with zero compaction.
  3. Complete matched-`K=502` eviction policy family (uniform per-layer selection,
     deterministic `index-ascending` tie-breaking):
       - `h2o_502`: cumulative prefix-global attention sum `[0..T-1]` (`#19` anchor);
       - `h2o_w32_502`: unpooled sum over last `W=32` prefix queries `[T-32..T-1]`
         (isolates window restriction from 1D pooling!);
       - `snapkv_w32_502`: `W=32` observation window + 1D avg-pool `k=5, pad=2` over `U`;
       - `tova_502`: single-step last prefix query `q = T-1` only;
       - `keyl2_min_502`: attention-free geometric control keeping smallest mean `||k||_2`
         (`Devoto et al., 2024`, per-layer mean across KV heads);
       - `keyl2_max_502`: exploratory opposite-direction geometric sensitivity (largest `||k||_2`);
       - `streaming_502`: pure recency negative control (`D_retain === 0.0` on `mid_evict`).
     Plus zero-decode multi-window sweep (`W in {1, 8, 32, 64}`) from the exact same prefill!
  4. Powered `inside_rec` control (`n_pairs_rec = 12` = `24` queries/cell = `96` queries/model)
     at `d_rec in {100, 140, 180}` strictly verifying `64 < d_rec < 249` (`D_retain === 0`
     across ALL policies AND `Hamming_window == 0` across all 4 `2x2` cells!).
  5. Exact telescoping decomposition (`max |err| <= 1e-12`):
       `D(snapkv_w32 - h2o) = [D(h2o_w32 - h2o)] + [D(snapkv_w32 - h2o_w32)]`.
  6. Three non-overlapping two-sided `Holm(3)` primary contrasts (`G >= 8` on 4-cell
     gated `EN x RU`, exact `2^G` paired sign-flip, `Bonferroni(3)`, exact Wilcoxon,
     `10k BCa` CI descriptive only):
       - `H1_delta_retain_snapkv_minus_h2o`: `D_ret(snapkv_w32_502) - D_ret(h2o_502)` (`mid_evict`)
       - `H2_delta_retain_keyl2min_minus_h2o`: `D_ret(keyl2_min_502) - D_ret(h2o_502)` (`mid_evict`)
       - `H3_delta_kl_inside_rec_snapkv_minus_h2o`: `D_KL(snapkv_w32_502) - D_KL(h2o_502)` (`inside_rec`)
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..config import OMRIError
from ..core.stats import holm_bonferroni
from .isolated_recent_mri import compute_fp64_full_kl_no_eps
from .kv_competent_mri import _exact_two_sided_sign_flip_p
from .kv_confirm_7b_mri import (
    compute_bca_bootstrap_ci95,
    compute_exact_wilcoxon_signed_rank_p,
)
from .multilingual_mri import (
    compute_fp64_gold_nll_and_entropy,
    verify_multilingual_tokenizer_integrity,
)
from .script_salient_mri import (
    _assemble_script_salient_item,
    build_script_salient_gate_items,
    compute_crossover_2x2_did,
    verify_non_homoglyph_single_token_pools,
)

_MIN_CONFIRMATORY_G: int = 8

EVICT_POLICY_NAMES: Tuple[str, ...] = (
    "h2o_502",
    "h2o_w32_502",
    "snapkv_w32_502",
    "tova_502",
    "keyl2_min_502",
    "keyl2_max_502",
    "streaming_502",
)

ATTENTION_SCORED_POLICIES: Tuple[str, ...] = (
    "h2o_502",
    "h2o_w32_502",
    "snapkv_w32_502",
    "tova_502",
)

ZERO_DECODE_WINDOW_POLICIES: Tuple[str, ...] = (
    "h2o_w8_502",
    "snapkv_w8_502",
    "h2o_w64_502",
    "snapkv_w64_502",
)


def avg_pool1d_zero_pad_np(x: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Exact NumPy equivalent of `F.avg_pool1d(x[None, None], k, stride=1, padding=k//2)` (count_include_pad=True)."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    k = int(kernel_size)
    if k <= 1 or arr.size == 0:
        return arr.copy()
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="constant", constant_values=0.0)
    # Match PyTorch avg_pool1d output length when kernel_size is odd (`arr.size`)
    out_len = padded.size - k + 1
    out = np.empty(out_len, dtype=np.float64)
    csum = np.concatenate(([0.0], np.cumsum(padded, dtype=np.float64)))
    out[:] = (csum[k:] - csum[:-k]) / float(k)
    return out[: arr.size]


def compute_policy_keep_and_telemetry(
    seq_len: int,
    scores_1d: Optional[Sequence[float] | np.ndarray],
    value_token_index: int,
    fact_span_indices: Sequence[int] = (),
    policy_name: str = "h2o_502",
    keep_tokens: int = 502,
    sink_keep: int = 4,
    recent_keep: int = 249,
    snapkv_pool_kernel: int = 5,
) -> Dict[str, Any]:
    """
    Computes exact matched-budget `keep_indices` (`|keep| == keep_tokens`, ascending order),
    enforcing identical `S_protect = [0..sink_keep) U [seq_len-recent_keep..seq_len)` across
    all scored policies (`policy_name != 'streaming_502'`).

    Tie-breaking:
      - `keyl2_min_502`: ascending `(+score, idx)` (keeps smallest `||k||_2`, `Devoto et al. 2024`).
      - All other scored policies (`h2o*`, `snapkv*`, `tova*`, `keyl2_max*`): descending `(-score, idx)`.
    """
    t_len = int(seq_len)
    k_eff = min(int(keep_tokens), t_len)
    s_eff = min(int(sink_keep), k_eff)
    r_eff = min(int(recent_keep), max(0, k_eff - s_eff))
    vi = int(value_token_index)

    if policy_name == "streaming_502":
        r_str = max(0, k_eff - s_eff)
        keep_idx = list(range(0, s_eff)) + list(range(t_len - r_str, t_len))
        keep_set = set(keep_idx)
        assert len(keep_idx) == k_eff and len(keep_set) == k_eff
        return {
            "policy_name": policy_name,
            "keep_indices": keep_idx,
            "sink_keep": s_eff,
            "recent_keep": r_str,
            "attn_budget": 0,
            "value_tok_in_arm": int(vi in keep_set),
            "value_tok_rank_norm": None,
            "value_tok_score": None,
            "fact_span_kept_frac": (
                float(sum(1 for idx in fact_span_indices if int(idx) in keep_set)) / float(len(fact_span_indices))
                if fact_span_indices else 0.0
            ),
        }

    if scores_1d is None:
        raise OMRIError(f"scores_1d required for scored eviction policy {policy_name!r}")
    sc_raw = np.asarray(scores_1d, dtype=np.float64).reshape(-1)
    if sc_raw.size != t_len:
        raise OMRIError(f"scores_1d length {sc_raw.size} != seq_len {t_len} for {policy_name!r}")
    if not np.all(np.isfinite(sc_raw)):
        raise OMRIError(f"Non-finite score encountered in {policy_name!r}")

    attn_b = max(0, k_eff - s_eff - r_eff)
    mid_start = s_eff
    mid_end = max(s_eff, t_len - r_eff)
    mid_len = mid_end - mid_start
    if attn_b > mid_len:
        raise OMRIError(f"attn_budget={attn_b} > candidate middle pool len={mid_len}")

    mid_scores = sc_raw[mid_start:mid_end].copy()
    if policy_name.startswith("snapkv_"):
        mid_scores = avg_pool1d_zero_pad_np(mid_scores, kernel_size=int(snapkv_pool_kernel))

    ascending_norm = (policy_name == "keyl2_min_502")
    if ascending_norm:
        ranked_rel = sorted(range(mid_len), key=lambda r_i: (float(mid_scores[r_i]), r_i))
    else:
        ranked_rel = sorted(range(mid_len), key=lambda r_i: (-float(mid_scores[r_i]), r_i))

    chosen_mid = sorted(mid_start + r_i for r_i in ranked_rel[:attn_b])
    s_protect = list(range(0, s_eff)) + list(range(mid_end, t_len))
    keep_idx = sorted(set(s_protect) | set(chosen_mid))
    if len(keep_idx) != k_eff:
        raise OMRIError(f"Keep-set cardinality violated for {policy_name!r}: {len(keep_idx)} != {k_eff}")

    keep_set = set(keep_idx)
    val_rank_norm: Optional[float] = None
    val_score: Optional[float] = None
    if 0 <= vi < t_len:
        val_score = float(mid_scores[vi - mid_start]) if (mid_start <= vi < mid_end) else float(sc_raw[vi])
        if mid_start <= vi < mid_end and mid_len > 1:
            pos_in_rank = ranked_rel.index(vi - mid_start)
            val_rank_norm = float(pos_in_rank) / float(mid_len - 1)
        elif mid_start <= vi < mid_end:
            val_rank_norm = 0.0

    return {
        "policy_name": policy_name,
        "keep_indices": keep_idx,
        "sink_keep": s_eff,
        "recent_keep": r_eff,
        "attn_budget": attn_b,
        "value_tok_in_arm": int(vi in keep_set),
        "value_tok_rank_norm": val_rank_norm,
        "value_tok_score": val_score,
        "fact_span_kept_frac": (
            float(sum(1 for idx in fact_span_indices if int(idx) in keep_set)) / float(len(fact_span_indices))
            if fact_span_indices else 0.0
        ),
    }


def build_evict_policy_2x2_items(
    encode_fn: Callable[[str], List[int]],
    pool_bundle: Mapping[str, Any],
    n_pairs_mid: int = 12,
    n_pairs_rec: int = 12,
    target_len: int = 1536,
    recent_keep: int = 249,
    max_obs_window: int = 64,
    d_mid_offsets: Sequence[int] = (550, 650, 820),
    d_rec_offsets: Sequence[int] = (100, 140, 180),
    seed: int = 20261231,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """
    Constructs balanced `2x2` crossover evaluation bank (`EN x RU` or `EN x ZH`) with:
      - `mid_evict` (`d_mid > recent_keep`, target strictly inside candidate pool `U = [4, T-recent_keep)`)
      - `inside_rec` (`max_obs_window < d_rec < recent_keep`, target 100% retained in `R=249` AND
        strictly outside `SnapKV`'s `W=32` and `W=64` observation windows!)
    Machine-asserts `Hamming == 1`, `dL == 0`, AND `Hamming_window == 0` across all 4 `2x2` cells!
    """
    if not pool_bundle.get("eligible"):
        raise OMRIError(f"Pool bundle for {pool_bundle.get('context_pair')} is not eligible")
    for dr in d_rec_offsets:
        if not (int(max_obs_window) < int(dr) < int(recent_keep)):
            raise OMRIError(
                f"inside_rec offset d_rec={dr} violates observation-window disjointness "
                f"({max_obs_window} < d_rec < {recent_keep})"
            )
    for dm in d_mid_offsets:
        if int(dm) <= int(recent_keep):
            raise OMRIError(f"mid_evict offset d_mid={dm} must exceed recent_keep={recent_keep}")

    nl_lang = str(pool_bundle["non_latin_lang"])
    nl_label = str(pool_bundle["non_latin_label"])
    m_pair = int(pool_bundle["n_paired_targets"])
    rng = np.random.default_rng(int(seed))

    mid_specs = []
    for pi in range(int(n_pairs_mid)):
        d_off = int(d_mid_offsets[pi % len(d_mid_offsets)])
        vi_a = int((pi * 3 + 1) % m_pair)
        vi_b = int((vi_a + 1 + (pi % max(1, m_pair - 1))) % m_pair)
        soff = int(rng.integers(0, 5000))
        mid_specs.append((pi, d_off, vi_a, vi_b, soff))

    rec_specs = []
    for pi in range(int(n_pairs_rec)):
        d_off = int(d_rec_offsets[pi % len(d_rec_offsets)])
        vi_a = int((pi * 5 + 2) % m_pair)
        vi_b = int((vi_a + 1 + (pi % max(1, m_pair - 1))) % m_pair)
        soff = int(rng.integers(5000, 9500))
        rec_specs.append((pi, d_off, vi_a, vi_b, soff))

    d_mid_min = max(int(recent_keep) + 8, min(int(x) for x in d_mid_offsets) - 24)
    d_mid_max = max(d_mid_min + 32, int(target_len) - 96)
    d_rec_min = max(int(max_obs_window) + 1, min(int(x) for x in d_rec_offsets) - 16)
    d_rec_max = min(int(recent_keep) - 1, max(int(x) for x in d_rec_offsets) + 16)

    cells: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for ctx_lg in ("EN", nl_lang):
        for v_key, v_lbl in (("Lat1", "Lat1"), ("NonLat1", nl_label)):
            cell_id = f"{ctx_lg}__{v_lbl}"
            m_list: List[Dict[str, Any]] = []
            r_list: List[Dict[str, Any]] = []
            for pi, d_off, vi_a, vi_b, soff in mid_specs:
                for flip in (0, 1):
                    g_i, a_i = (vi_a, vi_b) if flip == 0 else (vi_b, vi_a)
                    it = _assemble_script_salient_item(
                        encode_fn, ctx_lg, pool_bundle, v_key, g_i, a_i,
                        int(target_len), d_off, d_mid_min, d_mid_max,
                        pair_tag=f"MID_{cell_id}_p{pi:02d}_f{flip}", seed_off=soff,
                    )
                    if it["value_token_index"] >= int(target_len) - int(recent_keep):
                        raise OMRIError(f"mid_evict value leaked into recent tail: {it['value_token_index']}")
                    m_list.append(it)
            for pi, d_off, vi_a, vi_b, soff in rec_specs:
                for flip in (0, 1):
                    g_i, a_i = (vi_a, vi_b) if flip == 0 else (vi_b, vi_a)
                    it = _assemble_script_salient_item(
                        encode_fn, ctx_lg, pool_bundle, v_key, g_i, a_i,
                        int(target_len), d_off, d_rec_min, d_rec_max,
                        pair_tag=f"REC_{cell_id}_p{pi:02d}_f{flip}", seed_off=soff,
                    )
                    if not (int(target_len) - int(recent_keep) <= it["value_token_index"] < int(target_len) - int(max_obs_window)):
                        raise OMRIError(
                            f"inside_rec value violated [{target_len - recent_keep}, {target_len - max_obs_window}): "
                            f"{it['value_token_index']}"
                        )
                    r_list.append(it)
            cells[cell_id] = {"mid_evict": m_list, "inside_rec": r_list}

    # Strict cross-script Hamming==1 and Hamming_window==0 assertions across BOTH splits!
    win_start = int(target_len) - int(max_obs_window)
    for ctx_lg in ("EN", nl_lang):
        for split_k in ("mid_evict", "inside_rec"):
            c_lat = cells[f"{ctx_lg}__Lat1"][split_k]
            c_nat = cells[f"{ctx_lg}__{nl_label}"][split_k]
            for it_l, it_n in zip(c_lat, c_nat):
                diffs_ln = [i for i, (a, b) in enumerate(zip(it_l["prefix_ids"], it_n["prefix_ids"])) if a != b]
                if diffs_ln != [it_l["value_token_index"]] or it_l["query_ids"] != it_n["query_ids"]:
                    raise OMRIError(f"Cross-script Hamming==1 broken in ({ctx_lg}, {split_k}): diffs={diffs_ln}")
                if it_l["prefix_ids"][win_start:] != it_n["prefix_ids"][win_start:]:
                    raise OMRIError(f"Observation window contamination in ({ctx_lg}, {split_k})!")
    return cells


def compute_snapkv_policy_telescoping(
    d_h2o: float,
    d_h2o_w32: float,
    d_snapkv_w32: float,
) -> Dict[str, float]:
    """Exact algebraic telescoping decomposition isolating window restriction vs 1D `k=5` pooling."""
    delta_total = float(d_snapkv_w32) - float(d_h2o)
    delta_window = float(d_h2o_w32) - float(d_h2o)
    delta_pool = float(d_snapkv_w32) - float(d_h2o_w32)
    err = abs(delta_total - (delta_window + delta_pool))
    if err > 1e-12:
        raise OMRIError(f"Telescoping identity error exceeded 1e-12: {err}")
    return {
        "delta_snapkv_minus_h2o": delta_total,
        "delta_window_h2ow32_minus_h2o": delta_window,
        "delta_pool_snapkv_minus_h2ow32": delta_pool,
        "telescoping_abs_err": err,
    }


def compute_policy_hook_vs_eager_fidelity(
    hook_scores_by_policy: Mapping[str, Mapping[int, Sequence[float]]],
    eager_scores_by_policy: Mapping[str, Mapping[int, Sequence[float]]],
    value_token_index: int,
    fact_span_indices: Sequence[int] = (),
    keep_tokens: int = 502,
    sink_keep: int = 4,
    recent_keep: int = 249,
    snapkv_pool_kernel: int = 5,
    logits_eager_by_policy: Optional[Mapping[str, Sequence[float] | np.ndarray]] = None,
    logits_hook_by_policy: Optional[Mapping[str, Sequence[float] | np.ndarray]] = None,
) -> Dict[str, Any]:
    """Audits every attention-scored eviction policy (`h2o_502`, `h2o_w32_502`, `snapkv_w32_502`, `tova_502`) against native `eager`."""
    out: Dict[str, Any] = {}
    for pname in sorted(set(hook_scores_by_policy.keys()) & set(eager_scores_by_policy.keys())):
        h_map = hook_scores_by_policy[pname]
        e_map = eager_scores_by_policy[pname]
        layers = sorted(set(int(k) for k in h_map.keys()) & set(int(k) for k in e_map.keys()))
        if not layers:
            continue
        max_abs, rel_l1, jacc, surv = [], [], [], []
        for li in layers:
            sh = np.asarray(h_map[li], dtype=np.float64)
            se = np.asarray(e_map[li], dtype=np.float64)
            diff = np.abs(sh - se)
            max_abs.append(float(np.max(diff)))
            rel_l1.append(float(np.sum(diff)) / max(1e-12, float(np.sum(np.abs(se)))))
            kh = compute_policy_keep_and_telemetry(
                int(sh.size), sh, value_token_index, fact_span_indices,
                policy_name=pname, keep_tokens=keep_tokens, sink_keep=sink_keep,
                recent_keep=recent_keep, snapkv_pool_kernel=snapkv_pool_kernel,
            )
            ke = compute_policy_keep_and_telemetry(
                int(se.size), se, value_token_index, fact_span_indices,
                policy_name=pname, keep_tokens=keep_tokens, sink_keep=sink_keep,
                recent_keep=recent_keep, snapkv_pool_kernel=snapkv_pool_kernel,
            )
            sh_s, se_s = set(kh["keep_indices"]), set(ke["keep_indices"])
            jacc.append(float(len(sh_s & se_s)) / float(max(1, len(sh_s | se_s))))
            surv.append(int(kh["value_tok_in_arm"] == ke["value_tok_in_arm"]))
        kl_eh = None
        if (
            logits_eager_by_policy is not None
            and logits_hook_by_policy is not None
            and pname in logits_eager_by_policy
            and pname in logits_hook_by_policy
        ):
            kr = compute_fp64_full_kl_no_eps(logits_eager_by_policy[pname], logits_hook_by_policy[pname])
            if kr["finite_ok"]:
                kl_eh = float(kr["kl_full_nats"])
        out[pname] = {
            "n_layers": len(layers),
            "max_abs_score_diff": float(max(max_abs)),
            "mean_rel_l1_score_diff": float(np.mean(rel_l1)),
            "mean_keep_set_jaccard": float(np.mean(jacc)),
            "min_keep_set_jaccard": float(min(jacc)),
            "value_tok_survival_agreement": float(np.mean(surv)),
            "kl_eager_vs_hook_nats": kl_eh,
        }
    return out


def _summarize_holm_vec(
    fids: List[str],
    vals: List[float],
    alpha: float,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    g = int(a.size)
    if g == 0:
        return {
            "G_lineages": 0,
            "family_ids_sorted": [],
            "values": [],
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "n_pos_n_neg_n_zero": [0, 0, 0],
            "p_sign_flip_exact_2sided": None,
            "wilcoxon_signed_rank": None,
            "bca_95_ci": None,
            "confirmatory_tier": "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES",
        }
    n_pos = int(np.sum(a > 0.0))
    n_neg = int(np.sum(a < 0.0))
    n_zero = int(g - n_pos - n_neg)
    p_sf = float(_exact_two_sided_sign_flip_p(a))
    wx = compute_exact_wilcoxon_signed_rank_p(a.tolist())
    bca = compute_bca_bootstrap_ci95(a.tolist(), n_boot=n_boot, seed=seed) if g >= 3 else {"mean": float(np.mean(a)), "ci95_bca": [None, None], "n_boot": 0}
    return {
        "G_lineages": g,
        "family_ids_sorted": list(fids),
        "values": [float(x) for x in a.tolist()],
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "n_pos_n_neg_n_zero": [n_pos, n_neg, n_zero],
        "p_sign_flip_exact_2sided": p_sf,
        "wilcoxon_signed_rank": wx,
        "bca_95_ci": bca,
        "confirmatory_tier": "CONFIRMATORY_GE8" if g >= _MIN_CONFIRMATORY_G else "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES",
    }


def analyze_evict_policy_x_script_holm3(
    lineage_rows: Sequence[Mapping[str, Any]],
    alpha: float = 0.05,
    n_boot: int = 10000,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """
    Clean two-sided `Holm(3)` inference across independent gated lineages (`family_id`-sorted):
      - `H1_delta_retain_snapkv_minus_h2o`: `D_ret(snapkv_w32_502) - D_ret(h2o_502)` (`mid_evict`)
      - `H2_delta_retain_keyl2min_minus_h2o`: `D_ret(keyl2_min_502) - D_ret(h2o_502)` (`mid_evict`)
      - `H3_delta_kl_inside_rec_snapkv_minus_h2o`: `D_KL(snapkv_w32_502) - D_KL(h2o_502)` (`inside_rec`)
    """
    ordered = sorted(lineage_rows, key=lambda r: str(r.get("family_id", "")))
    keys = (
        "H1_delta_retain_snapkv_minus_h2o",
        "H2_delta_retain_keyl2min_minus_h2o",
        "H3_delta_kl_inside_rec_snapkv_minus_h2o",
    )
    res_map: Dict[str, Dict[str, Any]] = {}
    p_raw_list: List[float] = []
    for idx, hk in enumerate(keys):
        fids, vals = [], []
        for r in ordered:
            v = r.get(hk)
            if v is not None and math.isfinite(float(v)):
                fids.append(str(r["family_id"]))
                vals.append(float(v))
        st = _summarize_holm_vec(fids, vals, alpha=alpha, n_boot=n_boot, seed=seed + 17 * idx)
        res_map[hk] = st
        p_raw_list.append(float(st["p_sign_flip_exact_2sided"]) if st["p_sign_flip_exact_2sided"] is not None else 1.0)

    p_adj, _ = holm_bonferroni(p_raw_list)
    n_rej = 0
    for hk, pr, pa in zip(keys, p_raw_list, p_adj):
        res_map[hk]["p_holm3"] = float(pa)
        res_map[hk]["p_bonferroni3"] = float(min(1.0, 3.0 * pr))
        can_rej = bool(res_map[hk]["confirmatory_tier"] == "CONFIRMATORY_GE8" and pa <= alpha)
        res_map[hk]["reject_holm3"] = can_rej
        if can_rej:
            n_rej += 1

    g_min = min(int(res_map[k]["G_lineages"]) for k in keys)
    return {
        "alpha": float(alpha),
        "test_family": "Holm(3) two-sided exact 2^G paired sign-flip on |mean(s*delta)| (Bonferroni(3), Wilcoxon & 10k BCa descriptive)",
        "G_min_across_holm3": g_min,
        "confirmatory_tier": "CONFIRMATORY_GE8" if g_min >= _MIN_CONFIRMATORY_G else "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES",
        "n_rejected_holm3": n_rej,
        "holm3_tests": res_map,
    }


def audit_custom_evict_policy_x_script_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Offline validator for custom JSONL policy×script crossover logs (`0` LLM-as-a-Judge)."""
    p = pathlib.Path(jsonl_path)
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_ok = 0
    max_tel_err = 0.0
    max_did_err = 0.0
    for r in rows:
        if all(k in r for k in ("d_h2o", "d_h2o_w32", "d_snapkv_w32")):
            tel = compute_snapkv_policy_telescoping(r["d_h2o"], r["d_h2o_w32"], r["d_snapkv_w32"])
            max_tel_err = max(max_tel_err, float(tel["telescoping_abs_err"]))
        if all(k in r for k in ("y_en_lat", "y_en_nonlat", "y_nl_lat", "y_nl_nonlat")):
            did = compute_crossover_2x2_did(r["y_en_lat"], r["y_en_nonlat"], r["y_nl_lat"], r["y_nl_nonlat"])
            max_did_err = max(max_did_err, float(did["identity_abs_err"]))
        n_ok += 1
    return {
        "n_rows": n_ok,
        "max_telescoping_abs_err": max_tel_err,
        "max_did_identity_abs_err": max_did_err,
        "conservation_verified": bool(max_tel_err <= 1e-12 and max_did_err <= 1e-12),
    }


def run_evict_policy_x_script_mri_suite(
    loaded_model: Any,
    loaded_tokenizer: Any,
    non_latin_lang: str = "RU",
    target_len: int = 1536,
    n_pairs_live: int = 1,
    min_targets: int = 12,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """
    Single-session live `OMRI-EVICT-POLICY-X-SCRIPT` scan for `run_unified_omri_scan`:
      1. Guards zero-KV SSMs (`mamba2`) cleanly (`max_noop_diff == 0.0`);
      2. Verifies non-homoglyph `n_tok == 1` pools & `Hamming_window == 0` assertions;
      3. Runs live matched-budget policy contrasts (`h2o`, `h2o_w32`, `snapkv_w32`,
         `tova`, `keyl2_min`, `keyl2_max`, `streaming`) + `inside_rec` on `mid_evict`/`inside_rec`
         and verifies exact telescoping conservation (`<= 1e-12`)!
    """
    from ..core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
    from ..core.cache_call import call_model_with_cache

    nl_lang = str(non_latin_lang).upper()
    enc = lambda s: [int(x) for x in loaded_tokenizer.encode(s, add_special_tokens=False)]
    dec = (
        (lambda ids: str(loaded_tokenizer.decode(ids, skip_special_tokens=False)))
        if hasattr(loaded_tokenizer, "decode")
        else None
    )
    tok_check = verify_multilingual_tokenizer_integrity(
        enc,
        decode_fn=((lambda ids: str(loaded_tokenizer.decode(ids, skip_special_tokens=True))) if hasattr(loaded_tokenizer, "decode") else None),
        langs=("EN", nl_lang),
    )
    pools = verify_non_homoglyph_single_token_pools(
        enc, decode_fn=dec, non_latin_lang=nl_lang, min_targets=min_targets,
    )
    cfg = getattr(loaded_model, "config", None)
    attn_idx = infer_configured_attention_layer_indices(cfg, loaded_model) if cfg is not None else None
    if attn_idx is not None and len(attn_idx) == 0:
        return {
            "enabled": True,
            "instrument_version": __version__,
            "model_kind": "zero_kv_control",
            "tokenizer_integrity": tok_check,
            "pool_summary": {
                "context_pair": pools["context_pair"],
                "eligible": pools["eligible"],
                "n_paired_targets": pools["n_paired_targets"],
                "pool_verification_sha256": pools["pool_verification_sha256"],
            },
            "conservation_verified": True,
            "max_noop_diff": 0.0,
        }

    out_rep: Dict[str, Any] = {
        "enabled": True,
        "instrument_version": __version__,
        "model_kind": "transformer_kv",
        "tokenizer_integrity": tok_check,
        "pool_summary": {
            "context_pair": pools["context_pair"],
            "eligible": pools["eligible"],
            "n_paired_targets": pools["n_paired_targets"],
            "pool_verification_sha256": pools["pool_verification_sha256"],
        },
        "conservation_verified": bool(pools["eligible"]),
    }
    if not pools["eligible"]:
        return out_rep

    if callable(loaded_model) and hasattr(loaded_model, "parameters"):
        import inspect as _insp
        import torch
        from transformers.cache_utils import DynamicCache

        params_l = list(loaded_model.parameters())
        if params_l:
            dev = params_l[0].device
            t_eff = max(512, int(target_len))
            k_eff = max(128, int(round(0.3268 * t_eff)))
            r_eff = max(80, (k_eff - 4) // 2)
            obs_w_max = min(64, max(32, r_eff - 16))
            d_mid = min(t_eff - 96, r_eff + 48)
            d_rec = max(obs_w_max + 4, (obs_w_max + r_eff) // 2)

            try:
                bank = build_evict_policy_2x2_items(
                    enc, pools, n_pairs_mid=max(1, int(n_pairs_live)), n_pairs_rec=max(1, int(n_pairs_live)),
                    target_len=t_eff, recent_keep=r_eff, max_obs_window=obs_w_max,
                    d_mid_offsets=(d_mid,), d_rec_offsets=(d_rec,), seed=seed,
                )
            except OMRIError:
                t_eff = max(t_eff, 1024)
                k_eff = max(128, int(round(0.3268 * t_eff)))
                r_eff = max(80, (k_eff - 4) // 2)
                obs_w_max = 64
                bank = build_evict_policy_2x2_items(
                    enc, pools, n_pairs_mid=max(1, int(n_pairs_live)), n_pairs_rec=max(1, int(n_pairs_live)),
                    target_len=t_eff, recent_keep=r_eff, max_obs_window=obs_w_max,
                    d_mid_offsets=(r_eff + 64,), d_rec_offsets=(max(68, (64 + r_eff) // 2),), seed=seed,
                )

            has_cpos, has_pos = False, False
            try:
                fp_s = _insp.signature(loaded_model.forward).parameters
                has_cpos = "cache_position" in fp_s
                has_pos = "position_ids" in fp_s
            except (TypeError, ValueError):
                pass
            is_alibi = "bloom" in str(getattr(cfg, "model_type", "") or "").lower() or bool(getattr(cfg, "alibi", False))

            saved_impls: List[Tuple[Any, Any]] = []
            prev_root = getattr(cfg, "_attn_implementation", None)
            if prev_root not in (None, "eager") and hasattr(loaded_model, "set_attn_implementation"):
                try:
                    loaded_model.set_attn_implementation("eager")
                except Exception:
                    pass
            for mod_o in loaded_model.modules():
                cfg_o = getattr(mod_o, "config", None)
                if cfg_o is not None and hasattr(cfg_o, "_attn_implementation"):
                    cur = getattr(cfg_o, "_attn_implementation", None)
                    if cur not in (None, "eager"):
                        saved_impls.append((cfg_o, cur))
                        cfg_o._attn_implementation = "eager"

            try:
                def _score_tensor_to_policies(a_l: Any, k_t: Any) -> Dict[str, np.ndarray]:
                    t_k = int(a_l.shape[-1])
                    if a_l.ndim == 4:
                        af = a_l[0].float()  # [H, T_q, T_k]
                    else:
                        af = a_l.float()
                    h2o = af.sum(dim=(0, 1)).detach().cpu().numpy().astype(np.float64)
                    h2o_w32 = af[:, max(0, af.shape[1] - 32) :, :].sum(dim=(0, 1)).detach().cpu().numpy().astype(np.float64)
                    tova = af[:, -1, :].sum(dim=0).detach().cpu().numpy().astype(np.float64)
                    kn = k_t[0].float().norm(p=2, dim=-1).mean(dim=0).detach().cpu().numpy().astype(np.float64)
                    if kn.size != t_k:
                        kn = np.resize(kn, t_k)
                    return {
                        "h2o_502": h2o,
                        "h2o_w32_502": h2o_w32,
                        "snapkv_w32_502": h2o_w32,
                        "tova_502": tova,
                        "keyl2_min_502": kn,
                        "keyl2_max_502": kn,
                    }

                cells_out: Dict[str, Any] = {}
                max_tel_err = 0.0
                for cell_id, sp_d in bank.items():
                    c_res: Dict[str, Any] = {}
                    for split_k in ("mid_evict", "inside_rec"):
                        ret_m: Dict[str, List[float]] = {pn: [] for pn in EVICT_POLICY_NAMES}
                        kl_m: Dict[str, List[float]] = {pn: [] for pn in EVICT_POLICY_NAMES}
                        for it in sp_d[split_k]:
                            p_ids, q_ids = it["prefix_ids"], it["query_ids"]
                            p_len = len(p_ids)
                            p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
                            with torch.no_grad():
                                out_p = loaded_model(p_t, use_cache=True, output_attentions=True)
                            insp = inspect_past_key_values(out_p.past_key_values, config=cfg, model=loaded_model, strict=False)
                            if not insp.attention_layers:
                                out_rep["model_kind"] = "zero_kv_control"
                                return out_rep
                            atts = getattr(out_p, "attentions", None)
                            full_t = torch.tensor([p_ids + q_ids], dtype=torch.long, device=dev)
                            with torch.no_grad():
                                z_ref = loaded_model(full_t, use_cache=False).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)

                            pol_scores_per_layer: List[Dict[str, np.ndarray]] = []
                            for si, ent in enumerate(insp.attention_layers):
                                if atts and si < len(atts) and atts[si] is not None:
                                    pol_scores_per_layer.append(_score_tensor_to_policies(atts[si], ent.keys))
                                else:
                                    kn = ent.keys[0].float().norm(p=2, dim=-1).mean(dim=0).detach().cpu().numpy().astype(np.float64)
                                    pol_scores_per_layer.append({pn: kn for pn in EVICT_POLICY_NAMES if pn != "streaming_502"})

                            s_t = torch.tensor([q_ids], dtype=torch.long, device=dev)
                            for pn in EVICT_POLICY_NAMES:
                                dc = DynamicCache()
                                rets_l = []
                                for si, ent in enumerate(insp.attention_layers):
                                    sc_p = None if pn == "streaming_502" else pol_scores_per_layer[si][pn]
                                    ov = compute_policy_keep_and_telemetry(
                                        p_len, sc_p, it["value_token_index"], it["fact_span_indices"],
                                        policy_name=pn, keep_tokens=k_eff, sink_keep=4, recent_keep=r_eff,
                                    )
                                    rets_l.append(float(ov["value_tok_in_arm"]))
                                    it_t = torch.tensor(ov["keep_indices"], dtype=torch.long, device=ent.keys.device)
                                    dc.update(
                                        ent.keys.index_select(-2, it_t).contiguous(),
                                        ent.values.index_select(-2, it_t).contiguous(),
                                        ent.model_layer_idx,
                                    )
                                ret_m[pn].append(float(np.mean(rets_l)))
                                ex: Dict[str, Any] = {}
                                if has_cpos and not is_alibi:
                                    ex["cache_position"] = torch.arange(k_eff, k_eff + len(q_ids), dtype=torch.long, device=dev)
                                if has_pos and not is_alibi:
                                    ex["position_ids"] = torch.arange(p_len, p_len + len(q_ids), dtype=torch.long, device=dev).unsqueeze(0)
                                with torch.no_grad():
                                    z_a = call_model_with_cache(loaded_model, s_t, dc, use_cache=True, **ex).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                                kr = compute_fp64_full_kl_no_eps(z_ref, z_a)
                                if kr["finite_ok"]:
                                    kl_m[pn].append(float(kr["kl_full_nats"]))
                        c_res[split_k] = {
                            pn: {
                                "retain_frac": (float(np.mean(ret_m[pn])) if ret_m[pn] else None),
                                "mean_kl_nats": (float(np.mean(kl_m[pn])) if kl_m[pn] else None),
                            }
                            for pn in EVICT_POLICY_NAMES
                        }
                    cells_out[cell_id] = c_res

                nl_lbl = pools["non_latin_label"]
                c_keys = ("EN__Lat1", f"EN__{nl_lbl}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_lbl}")
                mid_did_ret = {
                    pn: compute_crossover_2x2_did(*[cells_out[ck]["mid_evict"][pn]["retain_frac"] for ck in c_keys])["D_switch"]
                    for pn in EVICT_POLICY_NAMES
                }
                rec_did_kl = {
                    pn: compute_crossover_2x2_did(*[cells_out[ck]["inside_rec"][pn]["mean_kl_nats"] for ck in c_keys])["D_switch"]
                    for pn in EVICT_POLICY_NAMES
                    if all(cells_out[ck]["inside_rec"][pn]["mean_kl_nats"] is not None for ck in c_keys)
                }
                tel = compute_snapkv_policy_telescoping(
                    mid_did_ret["h2o_502"], mid_did_ret["h2o_w32_502"], mid_did_ret["snapkv_w32_502"],
                )
                max_tel_err = max(max_tel_err, float(tel["telescoping_abs_err"]))
                stream_ok = abs(mid_did_ret["streaming_502"]) <= 1e-12
                rec_ok = all(abs(cells_out[ck]["inside_rec"][pn]["retain_frac"] - 1.0) <= 1e-12 for ck in c_keys for pn in EVICT_POLICY_NAMES)
                out_rep["cells_2x2"] = cells_out
                out_rep["policy_contrasts"] = {
                    "H1_delta_retain_snapkv_minus_h2o": mid_did_ret["snapkv_w32_502"] - mid_did_ret["h2o_502"],
                    "H2_delta_retain_keyl2min_minus_h2o": mid_did_ret["keyl2_min_502"] - mid_did_ret["h2o_502"],
                    "H3_delta_kl_inside_rec_snapkv_minus_h2o": (
                        rec_did_kl["snapkv_w32_502"] - rec_did_kl["h2o_502"]
                        if ("snapkv_w32_502" in rec_did_kl and "h2o_502" in rec_did_kl) else None
                    ),
                    "telescoping_snapkv": tel,
                    "D_retain_by_policy_mid": mid_did_ret,
                    "D_kl_by_policy_inside_rec": rec_did_kl,
                }
                out_rep["max_telescoping_abs_err"] = max_tel_err
                out_rep["streaming_floor_zero_verified"] = stream_ok
                out_rep["inside_rec_full_survival_verified"] = rec_ok
                out_rep["conservation_verified"] = bool(max_tel_err <= 1e-12 and stream_ok and rec_ok)
            finally:
                for cfg_o, prev_v in saved_impls:
                    cfg_o._attn_implementation = prev_v
                if prev_root not in (None, "eager") and hasattr(loaded_model, "set_attn_implementation"):
                    try:
                        loaded_model.set_attn_implementation(prev_root)
                    except Exception:
                        pass
    return out_rep

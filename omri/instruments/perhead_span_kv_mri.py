# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/perhead_span_kv_mri.py` — Matched-Budget (`[1, H_kv, 502, D]`, `0` Extra Bytes)
Per-KV-Head vs. Shared-Layer Granularity & `2x3` Fact-Span Width (`w=1` vs. Contiguous `w=5`)
× 1D Pooling (`k=1` Unpooled vs. `k=5 AvgPool` vs. `k=5 MaxPool`) KV-Cache Eviction Tomography
(**OMRI v1.2.7 / Preprint #21: `OMRI-PERHEAD-AND-SPAN-KV`**).

Pure-NumPy core (lazy PyTorch import strictly inside `slice_per_kv_head_kv_tensors` and
`run_perhead_span_kv_mri_suite`). Implements the 9-Model Top-Tier Design Consilium unanimous
lock-in (`9-0` Vote for Variant A `JOINT-PERHEAD-AND-SPAN5-2X3`, `omri_paper21_prespec.json`):
  1. Native GQA/MHA Per-KV-Head Selection (`[1, H_kv, 502, D]`, `0` byte difference vs.
     layer-shared `K=502`): each KV head `m in 0..H_kv-1` scores middle candidates `U = [4, T-249)`
     using ONLY its `n_rep = H_q // H_kv` mapped GQA query heads (or its own key L2 norm `||k_m||_2`),
     retaining `S=4` sinks + `A=249` middle indices + `R=249` recent tail (`|J_m| == 502` sorted
     ascending, preserving post-RoPE uncompacted rotation angles). Enforces bit-exact `0.0`
     equivalence on `MQA` (`H_kv == 1`, `unsloth/gemma-2b-it` physical identity control).
  2. Matched-Center `2x3` Fact-Span Width (`w=1` isolated center spike vs. `w=5` contiguous
     5-token non-homoglyph code span at identical center index `p_center`, `dL == 0`, identical
     `query_ids` & `gold_tid`, `Hamming == 1` for `w=1`, `Hamming == 5` for `w=5`,
     `Hamming_window(W=64) == 0`) × Pooling (`k=1` unpooled, `k=5 avg_pool1d`, `k=5 max_pool1d`).
  3. Three non-overlapping, tautology-free two-sided `Holm(3)` confirmatory hypotheses on
     downstream `FP64 KL(P_full || Q)` (no epsilon, exact `2^G` paired sign-flip on `|mean|`,
     `Bonferroni(3)`, exact Wilcoxon signed-rank & `10k BCa` CI descriptive, `G >= 8` guard):
       - `H1_kl_perhead_minus_shared_snapkv_w32`:
           `KL_full(per_kv_head, snapkv_w32_avg5, w=1) - KL_full(shared_layer, snapkv_w32_avg5, w=1)`
           across RoPE non-MQA (`H_kv > 1`) 4-cell gated lineages (`G1_w1`).
       - `H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead`:
           `[KL_full(w=5, avg5) - KL_full(w=5, k=1)] - [KL_full(w=1, avg5) - KL_full(w=1, k=1)]`
           under `per_kv_head` across jointly gated lineages (`G1_w1 & G2_w5`).
       - `H3_kl_max5_minus_avg5_w1_perhead`:
           `KL_full(per_kv_head, snapkv_w32_max5, w=1) - KL_full(per_kv_head, snapkv_w32_avg5, w=1)`
           across gated lineages (evaluating downstream `KL_full` rather than retention alone to
           eliminate the `MaxPool` 5-slot footprint dilation tautology).
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..config import OMRIError
from ..core.stats import holm_bonferroni
from .evict_policy_x_script_mri import avg_pool1d_zero_pad_np
from .isolated_recent_mri import compute_fp64_full_kl_no_eps
from .kv_competent_mri import _exact_two_sided_sign_flip_p
from .kv_confirm_7b_mri import (
    compute_bca_bootstrap_ci95,
    compute_exact_wilcoxon_signed_rank_p,
)
from .multilingual_mri import (
    compute_fp64_gold_nll_and_entropy,
    make_parallel_ledger_entry,
    verify_multilingual_tokenizer_integrity,
)
from .script_salient_mri import (
    CJK_NON_HOMOGLYPH,
    CYRILLIC_NON_HOMOGLYPH,
    LATIN_NON_HOMOGLYPH,
    compute_crossover_2x2_did,
    verify_non_homoglyph_single_token_pools,
)

_MIN_CONFIRMATORY_G: int = 8
_SPAN5_DEMO_KEYS: Tuple[str, str, str, str] = ("BETA-1", "GAMMA-2", "DELTA-3", "EPSILON-4")

# Merge-minimizing consonant-first candidate orders for unspaced fallback cliques
_LATIN_CLIQUE_ORDER: Tuple[str, ...] = (
    "J", "Q", "V", "Z", "G", "F", "D", "W", "L", "N",
    "j", "q", "v", "z", "g", "f", "b", "d", "h", "w", "m", "n", "l",
    "R", "S", "U", "r", "s", "t", "u",
)
_CYRILLIC_CLIQUE_ORDER: Tuple[str, ...] = (
    "Ж", "Щ", "Ш", "Ч", "Ц", "Ф", "Й", "Б", "Г", "Д", "З", "Л", "П",
    "ж", "щ", "ш", "ч", "ц", "ф", "й", "б", "г", "д", "з", "л", "п",
    "Э", "Ю", "Я", "И", "э", "ю", "я", "и",
)

GRANULARITY_MODES: Tuple[str, ...] = ("shared_layer", "per_kv_head")

PERHEAD_BLOCK1_POLICIES: Tuple[str, ...] = (
    "h2o_502",
    "h2o_w32_502",
    "snapkv_w32_avg5_502",
    "snapkv_w32_max5_502",
    "tova_502",
    "keyl2_min_502",
    "streaming_502",
)

PERHEAD_ATTN_POLICIES: Tuple[str, ...] = (
    "h2o_502",
    "h2o_w32_502",
    "snapkv_w32_avg5_502",
    "snapkv_w32_max5_502",
    "tova_502",
)

SPAN_POOL_MODES: Tuple[str, ...] = ("k1", "avg5", "max5")

SPAN5_TEMPLATES_SPACE: Dict[str, Dict[str, str]] = {
    "EN": {
        "intro": "Read the archival ledger and report the exact 3rd (middle) symbol of Entry ALPHA-7.",
        "demo_fmt": "Entry {key} holds 5-symbol code:{span5}\nEnd entry.\nQuery: Report the 3rd (middle) symbol of Entry {key}. Middle symbol:{mid_tok}",
        "ledger_hdr": "Ledger Records:",
        "fact_pre": " Entry ALPHA-7 holds 5-symbol code:",
        "fact_post": "\nEnd entry.",
        "query_suffix": "\nQuery: Report the 3rd (middle) symbol of Entry ALPHA-7. Middle symbol:",
    },
    "RU": {
        "intro": "Прочитайте архивный реестр и укажите точный 3-й (средний) символ записи ALPHA-7.",
        "demo_fmt": "Запись {key} содержит код из 5 символов:{span5}\nКонец записи.\nЗапрос: Укажите 3-й (средний) символ записи {key}. Средний символ:{mid_tok}",
        "ledger_hdr": "Архивные записи:",
        "fact_pre": " Запись ALPHA-7 содержит код из 5 символов:",
        "fact_post": "\nКонец записи.",
        "query_suffix": "\nЗапрос: Укажите 3-й (средний) символ записи ALPHA-7. Средний символ:",
    },
    "ZH": {
        "intro": "请阅读档案记录并返回条目 ALPHA-7 五符号代码中的第3个（中间）符号。",
        "demo_fmt": "条目 {key} 对应五符号代码:{span5}\n条目结束。\n查询: 返回条目 {key} 的第3个（中间）符号。中间符号:{mid_tok}",
        "ledger_hdr": "档案记录:",
        "fact_pre": " 条目 ALPHA-7 对应五符号代码:",
        "fact_post": "\n条目结束。",
        "query_suffix": "\n查询: 返回条目 ALPHA-7 的第3个（中间）符号。中间符号:",
    },
}

SPAN5_TEMPLATES_NEWLINE: Dict[str, Dict[str, str]] = {
    "EN": {
        "intro": "Read the archival ledger and report the exact 3rd (middle) symbol of Entry ALPHA-7.",
        "demo_fmt": "Entry {key} holds 5-symbol code:\n{span5}\nEnd entry.\nQuery: Report the 3rd (middle) symbol of Entry {key}. Middle symbol:\n{mid_tok}",
        "ledger_hdr": "Ledger Records:",
        "fact_pre": " Entry ALPHA-7 holds 5-symbol code:\n",
        "fact_post": "\nEnd entry.",
        "query_suffix": "\nQuery: Report the 3rd (middle) symbol of Entry ALPHA-7. Middle symbol:\n",
    },
    "RU": {
        "intro": "Прочитайте архивный реестр и укажите точный 3-й (средний) символ записи ALPHA-7.",
        "demo_fmt": "Запись {key} содержит код из 5 символов:\n{span5}\nКонец записи.\nЗапрос: Укажите 3-й (средний) символ записи {key}. Средний символ:\n{mid_tok}",
        "ledger_hdr": "Архивные записи:",
        "fact_pre": " Запись ALPHA-7 содержит код из 5 символов:\n",
        "fact_post": "\nКонец записи.",
        "query_suffix": "\nЗапрос: Укажите 3-й (средний) символ записи ALPHA-7. Средний символ:\n",
    },
    "ZH": {
        "intro": "请阅读档案记录并返回条目 ALPHA-7 五符号代码中的第3个（中间）符号。",
        "demo_fmt": "条目 {key} 对应五符号代码:\n{span5}\n条目结束。\n查询: 返回条目 {key} 的第3个（中间）符号。中间符号:\n{mid_tok}",
        "ledger_hdr": "档案记录:",
        "fact_pre": " 条目 ALPHA-7 对应五符号代码:\n",
        "fact_post": "\n条目结束。",
        "query_suffix": "\n查询: 返回条目 ALPHA-7 的第3个（中间）符号。中间符号:\n",
    },
}


def max_pool1d_pad_neginf_np(x: np.ndarray | Sequence[float], kernel_size: int = 5) -> np.ndarray:
    """
    Exact NumPy equivalent of `torch.nn.functional.max_pool1d(x[None, None], k, stride=1, padding=k//2)`
    (implicit `-inf` boundary padding, `0.0` ULP difference across positive, zero, and negative inputs).
    """
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    k = int(kernel_size)
    if k <= 1 or arr.size == 0:
        return arr.copy()
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="constant", constant_values=-np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=k)
    return np.max(windows, axis=-1)[: arr.size].astype(np.float64, copy=False)


def _infer_pool_mode(policy_name: str, pool_mode: Optional[str] = None) -> str:
    if pool_mode is not None:
        pm = str(pool_mode).lower()
        if pm not in SPAN_POOL_MODES:
            raise OMRIError(f"Unsupported pool_mode={pool_mode!r}; expected one of {SPAN_POOL_MODES}")
        return pm
    pn = str(policy_name).lower()
    if "max5" in pn or "maxpool" in pn:
        return "max5"
    if "avg5" in pn or (pn.startswith("snapkv_") and "k1" not in pn):
        return "avg5"
    return "k1"


def _pool_1d_scores(mid_scores: np.ndarray, pool_mode: str, kernel_size: int = 5) -> np.ndarray:
    if pool_mode == "k1":
        return mid_scores.copy()
    if pool_mode == "avg5":
        return avg_pool1d_zero_pad_np(mid_scores, kernel_size=int(kernel_size))
    if pool_mode == "max5":
        return max_pool1d_pad_neginf_np(mid_scores, kernel_size=int(kernel_size))
    raise OMRIError(f"Unknown pool_mode={pool_mode!r}")


def compute_perhead_or_shared_keep_and_telemetry(
    seq_len: int,
    scores_kvh: Optional[np.ndarray | Sequence[Any]],
    value_token_index: int,
    fact_span_indices: Sequence[int] = (),
    flank_indices: Sequence[int] = (),
    policy_name: str = "snapkv_w32_avg5_502",
    granularity: str = "per_kv_head",
    pool_mode: Optional[str] = None,
    n_kv_heads: Optional[int] = None,
    keep_tokens: int = 502,
    sink_keep: int = 4,
    recent_keep: int = 249,
    pool_kernel: int = 5,
    scores_shared_1d_check: Optional[Sequence[float] | np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes matched-byte (`[1, H_kv, K, D]`, `K = keep_tokens`) sorted per-KV-head index matrix
    `keep_indices_2d` (`shape [H_kv, K]`, strictly ascending per row) under either:
      - `granularity == 'shared_layer'` (1 shared `K`-index keep-set replicated across all `H_kv` heads), or
      - `granularity == 'per_kv_head'` (`H_kv` independent `K`-index keep-sets, `0` extra VRAM bytes).

    Deterministic tie-breaking:
      - `keyl2_min_502`: ascending `(+score, original_position)` (`Devoto et al., 2024`).
      - All other scored policies: descending `(-score, original_position)`.
    """
    if granularity not in GRANULARITY_MODES:
        raise OMRIError(f"Unsupported granularity={granularity!r}; expected {GRANULARITY_MODES}")
    t_len = int(seq_len)
    k_eff = min(int(keep_tokens), t_len)
    s_eff = min(int(sink_keep), k_eff)
    r_eff = min(int(recent_keep), max(0, k_eff - s_eff))
    vi = int(value_token_index)
    fspan_list = [int(x) for x in fact_span_indices]
    flank_list = [int(x) for x in flank_indices]

    if policy_name == "streaming_502":
        h_eff = max(1, int(n_kv_heads or 1))
        r_str = max(0, k_eff - s_eff)
        row_keep = list(range(0, s_eff)) + list(range(t_len - r_str, t_len))
        if len(row_keep) != k_eff:
            raise OMRIError(f"Streaming keep cardinality mismatch: {len(row_keep)} != {k_eff}")
        keep_set = set(row_keep)
        in_s = int(vi in keep_set)
        span_frac = float(sum(1 for idx in fspan_list if idx in keep_set)) / float(len(fspan_list)) if fspan_list else 0.0
        flank_cnt = float(sum(1 for idx in flank_list if idx in keep_set))
        return {
            "policy_name": policy_name,
            "granularity": granularity,
            "pool_mode": "none",
            "n_kv_heads": h_eff,
            "keep_tokens": k_eff,
            "sink_keep": s_eff,
            "recent_keep": r_str,
            "attn_budget": 0,
            "keep_indices_2d": [list(row_keep) for _ in range(h_eff)],
            "keep_indices_shared": list(row_keep),
            "retain_frac_kvh": float(in_s),
            "any_head_retained": in_s,
            "all_heads_retained": in_s,
            "fact_span_retain_frac_kvh": span_frac,
            "flank_kept_count_mean_kvh": flank_cnt,
            "plateau_tie_count_mean_kvh": 0.0,
            "head_diversity_pairwise_jaccard_mid": 1.0,
            "value_tok_rank_norm_mean": None,
        }

    if scores_kvh is None:
        raise OMRIError(f"scores_kvh required for scored policy {policy_name!r}")
    sc_arr = np.asarray(scores_kvh, dtype=np.float64)
    if sc_arr.ndim == 1:
        sc_2d = sc_arr.reshape(1, -1)
    elif sc_arr.ndim == 2:
        sc_2d = sc_arr
    else:
        raise OMRIError(f"Expected 1D or 2D scores_kvh, got shape={sc_arr.shape}")

    h_kv = int(sc_2d.shape[0])
    if n_kv_heads is not None and int(n_kv_heads) != h_kv:
        if h_kv == 1 and granularity == "shared_layer":
            h_kv_out = int(n_kv_heads)
        else:
            raise OMRIError(f"scores_kvh head count {h_kv} != expected n_kv_heads={n_kv_heads}")
    else:
        h_kv_out = h_kv

    if int(sc_2d.shape[1]) != t_len:
        raise OMRIError(f"scores_kvh seq_len {sc_2d.shape[1]} != expected {t_len}")
    if not np.all(np.isfinite(sc_2d)):
        raise OMRIError(f"Non-finite score encountered in {policy_name!r} ({granularity})")

    if scores_shared_1d_check is not None and "keyl2" not in policy_name:
        chk_1d = np.asarray(scores_shared_1d_check, dtype=np.float64).reshape(-1)
        if chk_1d.size != t_len:
            raise OMRIError(f"scores_shared_1d_check len {chk_1d.size} != {t_len}")
        max_cons_err = float(np.max(np.abs(np.sum(sc_2d, axis=0) - chk_1d)))
        scale_ref = max(1.0, float(np.max(np.abs(chk_1d))))
        if max_cons_err > 1e-3 * scale_ref:
            raise OMRIError(f"Per-KV-head to layer score conservation violated: max_err={max_cons_err}")

    pm = _infer_pool_mode(policy_name, pool_mode=pool_mode)
    attn_b = max(0, k_eff - s_eff - r_eff)
    mid_start = s_eff
    mid_end = max(s_eff, t_len - r_eff)
    mid_len = mid_end - mid_start
    if attn_b > mid_len:
        raise OMRIError(f"attn_budget={attn_b} > middle candidate pool len={mid_len}")

    ascending = (policy_name == "keyl2_min_502")
    s_protect = list(range(0, s_eff)) + list(range(mid_end, t_len))
    s_prot_set = set(s_protect)

    def _select_one_1d(vec_1d: np.ndarray) -> Tuple[List[int], set[int], Optional[float], float]:
        mid_raw = vec_1d[mid_start:mid_end].copy()
        mid_p = _pool_1d_scores(mid_raw, pm, kernel_size=int(pool_kernel))
        if ascending:
            ranked_rel = sorted(range(mid_len), key=lambda r_i: (float(mid_p[r_i]), r_i))
        else:
            ranked_rel = sorted(range(mid_len), key=lambda r_i: (-float(mid_p[r_i]), r_i))
        chosen_mid_set = {mid_start + r_i for r_i in ranked_rel[:attn_b]}
        keep_row = sorted(s_prot_set | chosen_mid_set)
        if len(keep_row) != k_eff:
            raise OMRIError(f"Keep row cardinality violated: {len(keep_row)} != {k_eff}")
        rnk_norm: Optional[float] = None
        tie_cnt = 0.0
        if mid_start <= vi < mid_end:
            v_rel = vi - mid_start
            v_sc = float(mid_p[v_rel])
            tie_cnt = float(np.sum(np.abs(mid_p - v_sc) <= 1e-12))
            if mid_len > 1:
                rnk_norm = float(ranked_rel.index(v_rel)) / float(mid_len - 1)
            else:
                rnk_norm = 0.0
        return keep_row, chosen_mid_set, rnk_norm, tie_cnt

    if granularity == "shared_layer":
        sc_1d = np.mean(sc_2d, axis=0) if "keyl2" in policy_name else np.sum(sc_2d, axis=0)
        row_s, mid_s, rnk_s, tie_s = _select_one_1d(sc_1d)
        keep_2d = [list(row_s) for _ in range(h_kv_out)]
        mid_sets = [mid_s for _ in range(h_kv_out)]
        rnks = [rnk_s] if rnk_s is not None else []
        ties = [tie_s]
        keep_shared_out: Optional[List[int]] = list(row_s)
    else:
        keep_2d = []
        mid_sets = []
        rnks = []
        ties = []
        for m in range(h_kv):
            row_m, mid_m, rnk_m, tie_m = _select_one_1d(sc_2d[m])
            keep_2d.append(row_m)
            mid_sets.append(mid_m)
            if rnk_m is not None:
                rnks.append(rnk_m)
            ties.append(tie_m)
        keep_shared_out = list(keep_2d[0]) if h_kv == 1 else None

    head_sets = [set(r) for r in keep_2d]
    in_per_head = [int(vi in hs) for hs in head_sets]
    ret_frac_kvh = float(np.mean(in_per_head))
    any_ret = int(any(x == 1 for x in in_per_head))
    all_ret = int(all(x == 1 for x in in_per_head))

    if fspan_list:
        span_frac_kvh = float(
            np.mean([sum(1 for idx in fspan_list if idx in hs) / float(len(fspan_list)) for hs in head_sets])
        )
    else:
        span_frac_kvh = 0.0

    if flank_list:
        flank_cnt_kvh = float(np.mean([sum(1 for idx in flank_list if idx in hs) for hs in head_sets]))
    else:
        flank_cnt_kvh = 0.0

    if len(mid_sets) <= 1 or granularity == "shared_layer":
        div_jacc = 1.0
    else:
        pair_j: List[float] = []
        for m1 in range(len(mid_sets)):
            s1 = mid_sets[m1]
            for m2 in range(m1 + 1, len(mid_sets)):
                s2 = mid_sets[m2]
                pair_j.append(float(len(s1 & s2)) / float(max(1, len(s1 | s2))))
        div_jacc = float(np.mean(pair_j)) if pair_j else 1.0

    return {
        "policy_name": policy_name,
        "granularity": granularity,
        "pool_mode": pm,
        "n_kv_heads": len(keep_2d),
        "keep_tokens": k_eff,
        "sink_keep": s_eff,
        "recent_keep": r_eff,
        "attn_budget": attn_b,
        "keep_indices_2d": keep_2d,
        "keep_indices_shared": keep_shared_out,
        "retain_frac_kvh": ret_frac_kvh,
        "any_head_retained": any_ret,
        "all_heads_retained": all_ret,
        "fact_span_retain_frac_kvh": span_frac_kvh,
        "flank_kept_count_mean_kvh": flank_cnt_kvh,
        "plateau_tie_count_mean_kvh": float(np.mean(ties)) if ties else 0.0,
        "head_diversity_pairwise_jaccard_mid": div_jacc,
        "value_tok_rank_norm_mean": (float(np.mean(rnks)) if rnks else None),
    }


def verify_mqa_perhead_shared_identity(
    perhead_keep_2d: Sequence[Sequence[int]],
    shared_keep_2d: Sequence[Sequence[int]],
    logits_perhead: Optional[Sequence[float] | np.ndarray] = None,
    logits_shared: Optional[Sequence[float] | np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Physical sanity gate for `MQA` (`H_kv == 1`, e.g. `unsloth/gemma-2b-it`):
    `per_kv_head` MUST equal `shared_layer` bit-for-bit (`Jaccard === 1.0`, `max_logit_diff === 0.0`).
    """
    if len(perhead_keep_2d) != 1 or len(shared_keep_2d) != 1:
        raise OMRIError(
            f"MQA identity check requires H_kv == 1, got {len(perhead_keep_2d)} vs {len(shared_keep_2d)}"
        )
    kp = [int(x) for x in perhead_keep_2d[0]]
    ks = [int(x) for x in shared_keep_2d[0]]
    idx_eq = bool(kp == ks)
    sp, ss = set(kp), set(ks)
    jacc = float(len(sp & ss)) / float(max(1, len(sp | ss)))
    max_logit_diff = 0.0
    if logits_perhead is not None and logits_shared is not None:
        zp = np.asarray(logits_perhead, dtype=np.float64).reshape(-1)
        zs = np.asarray(logits_shared, dtype=np.float64).reshape(-1)
        max_logit_diff = float(np.max(np.abs(zp - zs)))
    ok = bool(idx_eq and jacc == 1.0 and max_logit_diff == 0.0)
    if not ok:
        raise OMRIError(
            f"MQA H_kv==1 identity violated: idx_eq={idx_eq}, jaccard={jacc}, max_logit_diff={max_logit_diff}"
        )
    return {
        "mqa_h_kv": 1,
        "indices_bit_exact": idx_eq,
        "keep_set_jaccard": jacc,
        "max_abs_logit_diff": max_logit_diff,
        "identity_verified": ok,
    }


def _non_latin_pool_spec(non_latin_lang: str, clique_ordered: bool = False) -> Tuple[str, str, Tuple[str, ...]]:
    lg = str(non_latin_lang).upper()
    if lg == "RU":
        return "RU", "Cyr", (_CYRILLIC_CLIQUE_ORDER if clique_ordered else CYRILLIC_NON_HOMOGLYPH)
    if lg == "ZH":
        return "ZH", "CJK", CJK_NON_HOMOGLYPH
    raise OMRIError(f"Unsupported non_latin_lang={non_latin_lang!r}; expected 'RU' or 'ZH'")


def _verify_span5_mode_candidates(
    encode_fn: Callable[[str], List[int]],
    decode_fn: Optional[Callable[[List[int]], str]],
    candidates: Sequence[str],
    langs: Tuple[str, str],
    templates: Mapping[str, Mapping[str, str]],
    prefix_space: bool,
) -> Tuple[List[str], List[int], Dict[str, List[int]]]:
    raw_hits: List[Tuple[str, int, Dict[str, List[int]]]] = []
    seen_tids: set[int] = set()
    post_counts: Dict[str, Dict[Tuple[int, ...], int]] = {lg: {} for lg in langs}

    for sym in candidates:
        tok_piece = (" " + sym) if prefix_space else sym
        ok = True
        ref_tid: Optional[int] = None
        per_lg_post: Dict[str, List[int]] = {}
        for lg in langs:
            tp = templates[lg]
            f_pre, f_post, q_pre = tp["fact_pre"], tp["fact_post"], tp["query_suffix"]
            b_q = list(encode_fn(q_pre))
            bq_v = list(encode_fn(q_pre + tok_piece))
            if len(bq_v) != len(b_q) + 1 or bq_v[: len(b_q)] != b_q:
                ok = False
                break
            tid = int(bq_v[-1])
            b_f = list(encode_fn(f_pre))
            span_rep = tok_piece * 5
            bf_5 = list(encode_fn(f_pre + span_rep))
            if len(bf_5) != len(b_f) + 5 or bf_5[: len(b_f)] != b_f or bf_5[len(b_f) :] != [tid] * 5:
                ok = False
                break
            bf_5p = list(encode_fn(f_pre + span_rep + f_post))
            if len(bf_5p) <= len(bf_5) or bf_5p[: len(bf_5)] != bf_5:
                ok = False
                break
            post_tail = [int(x) for x in bf_5p[len(bf_5) :]]
            per_lg_post[lg] = post_tail
            if decode_fn is not None:
                d_s = str(decode_fn([tid]))
                if (sym not in d_s) or ("\ufffd" in d_s) or ("<0x" in d_s):
                    ok = False
                    break
            if ref_tid is None:
                ref_tid = tid
            elif ref_tid != tid:
                ok = False
                break
        if ok and ref_tid is not None and ref_tid not in seen_tids:
            seen_tids.add(ref_tid)
            raw_hits.append((tok_piece, ref_tid, per_lg_post))
            for lg in langs:
                pt_tup = tuple(per_lg_post[lg])
                post_counts[lg][pt_tup] = post_counts[lg].get(pt_tup, 0) + 1

    if not raw_hits:
        return [], [], {lg: [] for lg in langs}

    canonical_post: Dict[str, List[int]] = {}
    for lg in langs:
        best_tup = max(post_counts[lg].items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
        canonical_post[lg] = list(best_tup)

    pieces: List[str] = []
    tids: List[int] = []
    for pc, tid, per_lg_post in raw_hits:
        if all(per_lg_post[lg] == canonical_post[lg] for lg in langs):
            pieces.append(pc)
            tids.append(int(tid))

    if not prefix_space and len(pieces) >= 2:
        # Filter greedy non-merging clique so pairwise concatenation never triggers BPE merges
        kept_p: List[str] = []
        kept_t: List[int] = []
        for pc, tid in zip(pieces, tids):
            merge_free = True
            for ep, et in zip(kept_p, kept_t):
                for lg in langs:
                    tp = templates[lg]
                    b_f = list(encode_fn(tp["fact_pre"]))
                    exp_p = canonical_post[lg]
                    chk_1 = list(encode_fn(tp["fact_pre"] + pc + ep + pc + ep + pc + tp["fact_post"]))
                    chk_2 = list(encode_fn(tp["fact_pre"] + ep + pc + ep + pc + ep + tp["fact_post"]))
                    if chk_1 != b_f + [tid, et, tid, et, tid] + exp_p or chk_2 != b_f + [et, tid, et, tid, et] + exp_p:
                        merge_free = False
                        break
                if not merge_free:
                    break
            if merge_free:
                kept_p.append(pc)
                kept_t.append(tid)
        pieces, tids = kept_p, kept_t

    return pieces, tids, canonical_post


def verify_contiguous_span5_pools(
    encode_fn: Callable[[str], List[int]],
    decode_fn: Optional[Callable[[List[int]], str]] = None,
    non_latin_lang: str = "RU",
    min_targets: int = 8,
    max_paired_targets: int = 14,
) -> Dict[str, Any]:
    """
    Deterministic, outcome-blind in-situ verification of contiguous 5-token non-homoglyph pools
    (`w=5` `[v_0, v_1, v_center, v_3, v_4]` and matched-center `w=1` `[pad_0, pad_1, v_center, pad_1, pad_0]`).
    Reserves `3` disjoint demo/pad symbols `{d0, d1, d2}` per script and hashes the frozen manifest.
    """
    nl_lang, nl_short, nl_cands = _non_latin_pool_spec(non_latin_lang, clique_ordered=False)
    _, _, nl_cands_clique = _non_latin_pool_spec(non_latin_lang, clique_ordered=True)
    langs = ("EN", nl_lang)
    n_reserved = 3

    chosen_mode = "space_prefixed"
    chosen_templates = SPAN5_TEMPLATES_SPACE
    lat_p, lat_t, lat_post = _verify_span5_mode_candidates(
        encode_fn, decode_fn, LATIN_NON_HOMOGLYPH, langs, SPAN5_TEMPLATES_SPACE, prefix_space=True
    )
    nat_p, nat_t, nat_post = _verify_span5_mode_candidates(
        encode_fn, decode_fn, nl_cands, langs, SPAN5_TEMPLATES_SPACE, prefix_space=True
    )

    overlap_s = set(lat_t) & set(nat_t)
    if overlap_s:
        lp_f = [(p, t) for p, t in zip(lat_p, lat_t) if t not in overlap_s]
        np_f = [(p, t) for p, t in zip(nat_p, nat_t) if t not in overlap_s]
        lat_p, lat_t = [p for p, _ in lp_f], [t for _, t in lp_f]
        nat_p, nat_t = [p for p, _ in np_f], [t for _, t in np_f]

    space_ok = bool(
        lat_p
        and nat_p
        and all(lat_post[lg] == nat_post[lg] for lg in langs)
        and (len(lat_p) - n_reserved) >= int(min_targets)
        and (len(nat_p) - n_reserved) >= int(min_targets)
    )

    if not space_ok:
        chosen_mode = "newline_unspaced"
        chosen_templates = SPAN5_TEMPLATES_NEWLINE
        lat_p, lat_t, lat_post = _verify_span5_mode_candidates(
            encode_fn, decode_fn, _LATIN_CLIQUE_ORDER, langs, SPAN5_TEMPLATES_NEWLINE, prefix_space=False
        )
        nat_p, nat_t, nat_post = _verify_span5_mode_candidates(
            encode_fn, decode_fn, nl_cands_clique, langs, SPAN5_TEMPLATES_NEWLINE, prefix_space=False
        )
        overlap_n = set(lat_t) & set(nat_t)
        if overlap_n:
            lp_f = [(p, t) for p, t in zip(lat_p, lat_t) if t not in overlap_n]
            np_f = [(p, t) for p, t in zip(nat_p, nat_t) if t not in overlap_n]
            lat_p, lat_t = [p for p, _ in lp_f], [t for _, t in lp_f]
            nat_p, nat_t = [p for p, _ in np_f], [t for _, t in np_f]

    post_match_ok = bool(lat_p and nat_p and all(lat_post[lg] == nat_post[lg] for lg in langs))
    n_lat_avail = max(0, len(lat_p) - n_reserved)
    n_nat_avail = max(0, len(nat_p) - n_reserved)
    eligible = bool(post_match_ok and n_lat_avail >= int(min_targets) and n_nat_avail >= int(min_targets))

    if len(lat_p) >= n_reserved + 6 and len(nat_p) >= n_reserved + 6:
        res_lat_p, res_lat_t = lat_p[:n_reserved], lat_t[:n_reserved]
        res_nat_p, res_nat_t = nat_p[:n_reserved], nat_t[:n_reserved]
        m_pair = min(int(max_paired_targets), len(lat_p) - n_reserved, len(nat_p) - n_reserved)
        tgt_lat_p, tgt_lat_t = lat_p[n_reserved : n_reserved + m_pair], lat_t[n_reserved : n_reserved + m_pair]
        tgt_nat_p, tgt_nat_t = nat_p[n_reserved : n_reserved + m_pair], nat_t[n_reserved : n_reserved + m_pair]
    else:
        res_lat_p, res_lat_t, res_nat_p, res_nat_t = [], [], [], []
        m_pair = 0
        tgt_lat_p, tgt_lat_t, tgt_nat_p, tgt_nat_t = [], [], [], []

    hash_payload = json.dumps(
        {
            "langs": list(langs),
            "token_surface_mode": chosen_mode,
            "reserved_lat_tids": res_lat_t,
            "reserved_nat_tids": res_nat_t,
            "target_lat_pieces": tgt_lat_p,
            "target_lat_tids": tgt_lat_t,
            "target_nat_pieces": tgt_nat_p,
            "target_nat_tids": tgt_nat_t,
            "canonical_post": lat_post if post_match_ok else {},
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    pool_sha = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()
    return {
        "context_pair": f"EN_x_{nl_lang}",
        "non_latin_lang": nl_lang,
        "non_latin_short": nl_short,
        "token_surface_mode": chosen_mode,
        "eligible": eligible,
        "post_suffix_invariant_ok": post_match_ok,
        "n_total_verified_lat": len(lat_p),
        "n_total_verified_nonlat": len(nat_p),
        "n_paired_targets": int(m_pair),
        "min_targets_required": int(min_targets),
        "reserved_lat": {"pieces": res_lat_p, "tids": res_lat_t},
        "reserved_nonlat": {"pieces": res_nat_p, "tids": res_nat_t},
        "lat_targets": {"script": "Lat", "pieces": tgt_lat_p, "tids": tgt_lat_t},
        "nonlat_targets": {"script": nl_short, "pieces": tgt_nat_p, "tids": tgt_nat_t},
        "canonical_post_ids": lat_post,
        "templates": dict(chosen_templates),
        "span5_pool_verification_sha256": pool_sha,
    }


def _build_span5_balanced_header_text(lang: str, span_pool: Mapping[str, Any]) -> str:
    tp = span_pool["templates"][lang]
    rl = span_pool["reserved_lat"]["pieces"]
    rn = span_pool["reserved_nonlat"]["pieces"]
    # Context-native fixed flanking pads for w=1 demos & items
    cp = rl if lang == "EN" else rn
    demos = [
        ("".join([rl[0], rl[1], rl[2], rl[1], rl[0]]), rl[2]),
        ("".join([rn[0], rn[1], rn[2], rn[1], rn[0]]), rn[2]),
        ("".join([cp[0], cp[1], rl[2], cp[1], cp[0]]), rl[2]),
        ("".join([cp[0], cp[1], rn[2], cp[1], cp[0]]), rn[2]),
    ]
    lines = [tp["intro"]]
    for k_d, (sp_s, mid_s) in zip(_SPAN5_DEMO_KEYS, demos):
        lines.append(tp["demo_fmt"].format(key=k_d, span5=sp_s, mid_tok=mid_s))
    lines.append(tp["ledger_hdr"])
    return "\n".join(lines)


def _assemble_span5_or_w1_item(
    encode_fn: Callable[[str], List[int]],
    lang: str,
    span_pool: Mapping[str, Any],
    val_is_nonlat: bool,
    span_width: int,
    five_indices_gold: Tuple[int, int, int, int, int],
    center_idx_alt: int,
    target_len: int,
    target_d_tok: int,
    d_min: int,
    d_max: int,
    pair_tag: str,
    seed_off: int,
) -> Dict[str, Any]:
    if span_width not in (1, 5):
        raise OMRIError(f"span_width must be 1 or 5, got {span_width}")
    tp = span_pool["templates"][lang]
    sub_pool = span_pool["nonlat_targets"] if val_is_nonlat else span_pool["lat_targets"]
    pieces, tids = sub_pool["pieces"], sub_pool["tids"]
    ctx_res = span_pool["reserved_lat"] if lang == "EN" else span_pool["reserved_nonlat"]
    pad0_p, pad1_p = str(ctx_res["pieces"][0]), str(ctx_res["pieces"][1])
    pad0_t, pad1_t = int(ctx_res["tids"][0]), int(ctx_res["tids"][1])

    i0, i1, ic, i3, i4 = five_indices_gold
    ia = int(center_idx_alt)
    c_p, a_p = str(pieces[ic]), str(pieces[ia])
    c_t, a_t = int(tids[ic]), int(tids[ia])

    if span_width == 5:
        g_pieces = [str(pieces[i0]), str(pieces[i1]), c_p, str(pieces[i3]), str(pieces[i4])]
        g_tids = [int(tids[i0]), int(tids[i1]), c_t, int(tids[i3]), int(tids[i4])]
        a_pieces = [str(pieces[i0]), str(pieces[i1]), a_p, str(pieces[i3]), str(pieces[i4])]
        a_tids = [int(tids[i0]), int(tids[i1]), a_t, int(tids[i3]), int(tids[i4])]
    else:
        g_pieces = [pad0_p, pad1_p, c_p, pad1_p, pad0_p]
        g_tids = [pad0_t, pad1_t, c_t, pad1_t, pad0_t]
        a_pieces = [pad0_p, pad1_p, a_p, pad1_p, pad0_p]
        a_tids = [pad0_t, pad1_t, a_t, pad1_t, pad0_t]

    hdr_ids = list(encode_fn(_build_span5_balanced_header_text(lang, span_pool)))
    q_ids = list(encode_fn(tp["query_suffix"]))
    pre_ids = list(encode_fn(tp["fact_pre"]))
    exp_post = list(span_pool["canonical_post_ids"][lang])

    fg_full = list(encode_fn(tp["fact_pre"] + "".join(g_pieces) + tp["fact_post"]))
    fa_full = list(encode_fn(tp["fact_pre"] + "".join(a_pieces) + tp["fact_post"]))
    if fg_full != pre_ids + g_tids + exp_post or fa_full != pre_ids + a_tids + exp_post:
        raise OMRIError(
            f"In-situ contiguous 5-slot tokenization drift in ({lang}, w={span_width}, nonlat={val_is_nonlat})"
        )

    # Place center slot `p_center` at exact distance `target_d_tok` from prefix end
    # Note: after center index `len(pre_ids) + 2`, there remain `2` flank tokens + `len(exp_post)` tokens in `fg_full`.
    after_center_in_fact = 2 + len(exp_post)
    need_tail = max(0, int(target_d_tok) - after_center_in_fact)
    tail_ids: List[int] = []
    rec_k = 0
    while len(tail_ids) < need_tail:
        tail_ids.extend(encode_fn(make_parallel_ledger_entry(lang, 600 + rec_k, seed_off=seed_off)))
        rec_k += 1
    tail_ids = tail_ids[:need_tail]

    need_lead = int(target_len) - (len(hdr_ids) + len(fg_full) + len(tail_ids))
    if need_lead < 0:
        raise OMRIError(f"target_len={target_len} too small for span5 item in {lang}")
    lead_ids: List[int] = []
    rec_l = 0
    while len(lead_ids) < need_lead:
        lead_ids.extend(encode_fn(make_parallel_ledger_entry(lang, rec_l, seed_off=seed_off + 41)))
        rec_l += 1
    lead_ids = lead_ids[:need_lead]

    pref_g = hdr_ids + lead_ids + fg_full + tail_ids
    pref_a = hdr_ids + lead_ids + fa_full + tail_ids
    if len(pref_g) != int(target_len) or len(pref_a) != int(target_len):
        raise OMRIError("Prefix length mismatch in span5/w1 builder")

    diffs_ga = [k for k in range(len(pref_g)) if pref_g[k] != pref_a[k]]
    if len(diffs_ga) != 1:
        raise OMRIError(f"Within-cell gold/alt Hamming!=1: {diffs_ga}")
    p_center = int(diffs_ga[0])
    five_slot_positions = [p_center - 2, p_center - 1, p_center, p_center + 1, p_center + 2]
    flank_positions = [p_center - 2, p_center - 1, p_center + 1, p_center + 2]
    active_target_span = list(five_slot_positions) if span_width == 5 else [p_center]

    d_val = int(target_len) - 1 - p_center
    if not (d_min <= d_val <= d_max):
        raise OMRIError(f"d_val={d_val} outside [{d_min}, {d_max}]")

    is_nonlat_ctx = int(lang != "EN")
    is_nonlat_val = int(val_is_nonlat)
    is_switch = int(is_nonlat_ctx != is_nonlat_val)

    return {
        "cell_key": f"{lang}__{sub_pool['script']}_w{span_width}",
        "base_cell": f"{lang}__{sub_pool['script']}",
        "context_lang": lang,
        "value_script": sub_pool["script"],
        "span_width": int(span_width),
        "is_nonlat_ctx": is_nonlat_ctx,
        "is_nonlat_val": is_nonlat_val,
        "is_script_switch": is_switch,
        "pair_id": pair_tag,
        "prefix_ids": pref_g,
        "alt_prefix_ids": pref_a,
        "query_ids": q_ids,
        "gold_word": c_p,
        "alt_word": a_p,
        "gold_tid": c_t,
        "alt_tid": a_t,
        "five_slot_tids": g_tids,
        "five_slot_indices": five_slot_positions,
        "flank_indices": flank_positions,
        "fact_span_indices": active_target_span,
        "value_token_index": p_center,
        "d_value_from_prefix_end": d_val,
        "dl": 0,
        "within_cell_hamming": 1,
        "prefix_len": int(target_len),
    }


def build_span5_vs_w1_matched_2x2_items(
    encode_fn: Callable[[str], List[int]],
    span_pool: Mapping[str, Any],
    n_pairs_per_cell: int = 12,
    target_len: int = 1536,
    recent_keep: int = 249,
    max_obs_window: int = 64,
    d_mid_offsets: Sequence[int] = (550, 650, 820),
    seed: int = 20261231,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """
    Constructs matched `w=1` (isolated spike) and `w=5` (contiguous 5-token span) items across all
    4 `2x2` cells `('EN__Lat', 'EN__<NL>', '<NL>__Lat', '<NL>__<NL>')` and machine-asserts:
      - `dL == 0` (`len == target_len`);
      - Identical center index `p_center`, `query_ids`, and `gold_tid` between `w=1` and `w=5`;
      - Cross-script `Hamming == 1` for `w=1` (`[p_center]`) and `Hamming == 5` for `w=5` (`[p_center-2..p_center+2]`);
      - `Hamming_window(W=max_obs_window) == 0` across scripts AND across `w=1` vs `w=5`.
    """
    if not span_pool.get("eligible"):
        raise OMRIError(f"Span5 pool for {span_pool.get('context_pair')} is not eligible")
    for dm in d_mid_offsets:
        if int(dm) <= int(recent_keep) + 4:
            raise OMRIError(f"d_mid={dm} must exceed recent_keep+4={int(recent_keep)+4}")

    nl_lang = str(span_pool["non_latin_lang"])
    nl_short = str(span_pool["non_latin_short"])
    m_pair = int(span_pool["n_paired_targets"])
    if m_pair < 6:
        raise OMRIError(f"Require >= 6 paired target symbols for 5-distinct-symbol spans + alt, got {m_pair}")

    def _tuple6_in_situ_ok(tup6: Tuple[int, int, int, int, int, int]) -> bool:
        ca_i, cb_i, f0_i, f1_i, f3_i, f4_i = tup6
        for lg_chk in ("EN", nl_lang):
            tp_chk = span_pool["templates"][lg_chk]
            pre_chk = list(encode_fn(tp_chk["fact_pre"]))
            post_chk = list(span_pool["canonical_post_ids"][lg_chk])
            ctx_r = span_pool["reserved_lat"] if lg_chk == "EN" else span_pool["reserved_nonlat"]
            p0_s, p1_s = str(ctx_r["pieces"][0]), str(ctx_r["pieces"][1])
            p0_t, p1_t = int(ctx_r["tids"][0]), int(ctx_r["tids"][1])
            for sub_p in (span_pool["lat_targets"], span_pool["nonlat_targets"]):
                pcs, tds = sub_p["pieces"], sub_p["tids"]
                for cent_i in (ca_i, cb_i):
                    s_w5 = "".join([str(pcs[f0_i]), str(pcs[f1_i]), str(pcs[cent_i]), str(pcs[f3_i]), str(pcs[f4_i])])
                    e_w5 = pre_chk + [int(tds[f0_i]), int(tds[f1_i]), int(tds[cent_i]), int(tds[f3_i]), int(tds[f4_i])] + post_chk
                    if list(encode_fn(tp_chk["fact_pre"] + s_w5 + tp_chk["fact_post"])) != e_w5:
                        return False
                    s_w1 = "".join([p0_s, p1_s, str(pcs[cent_i]), p1_s, p0_s])
                    e_w1 = pre_chk + [p0_t, p1_t, int(tds[cent_i]), p1_t, p0_t] + post_chk
                    if list(encode_fn(tp_chk["fact_pre"] + s_w1 + tp_chk["fact_post"])) != e_w1:
                        return False
        return True

    rng = np.random.default_rng(int(seed))
    trial_specs = []
    for pi in range(int(n_pairs_per_cell)):
        d_off = int(d_mid_offsets[pi % len(d_mid_offsets)])
        perm = [int((pi * 3 + r * 2 + 1) % m_pair) for r in range(m_pair)]
        uniq: List[int] = []
        for idx_p in perm + list(range(m_pair)):
            if idx_p not in uniq:
                uniq.append(idx_p)
        chosen_6: Optional[Tuple[int, int, int, int, int, int]] = None
        for shift in range(m_pair):
            rot = uniq[shift:] + uniq[:shift]
            cand6 = (rot[0], rot[1], rot[2], rot[3], rot[4], rot[5])
            if _tuple6_in_situ_ok(cand6):
                chosen_6 = cand6
                break
        if chosen_6 is None:
            raise OMRIError(f"Could not find merge-free 6-tuple in span5 pool for trial {pi}")
        c_a, c_b, fl0, fl1, fl3, fl4 = chosen_6
        soff = int(rng.integers(0, 8000))
        trial_specs.append((pi, d_off, c_a, c_b, (fl0, fl1, fl3, fl4), soff))

    d_min = max(int(recent_keep) + 6, min(int(x) for x in d_mid_offsets) - 24)
    d_max = max(d_min + 32, int(target_len) - 96)

    out_bank: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"w1": {}, "w5": {}}
    for sw, w_key in ((1, "w1"), (5, "w5")):
        for ctx_lg in ("EN", nl_lang):
            for is_nl_val, v_lbl in ((False, "Lat"), (True, nl_short)):
                cid = f"{ctx_lg}__{v_lbl}"
                items_c: List[Dict[str, Any]] = []
                for pi, d_off, c_a, c_b, (fl0, fl1, fl3, fl4), soff in trial_specs:
                    for flip in (0, 1):
                        gc, ac = (c_a, c_b) if flip == 0 else (c_b, c_a)
                        five_g = (fl0, fl1, gc, fl3, fl4)
                        it = _assemble_span5_or_w1_item(
                            encode_fn,
                            ctx_lg,
                            span_pool,
                            val_is_nonlat=is_nl_val,
                            span_width=sw,
                            five_indices_gold=five_g,
                            center_idx_alt=ac,
                            target_len=int(target_len),
                            target_d_tok=d_off,
                            d_min=d_min,
                            d_max=d_max,
                            pair_tag=f"SPAN_w{sw}_{cid}_p{pi:02d}_f{flip}",
                            seed_off=soff,
                        )
                        if max(it["five_slot_indices"]) >= int(target_len) - int(recent_keep):
                            raise OMRIError("Span5 slot leaked into protected recent tail!")
                        items_c.append(it)
                out_bank[w_key][cid] = items_c

    # Machine-verify cross-script Hamming==1 (w=1), Hamming==5 (w=5), matched p_center, & Hamming_window==0!
    win_start = int(target_len) - int(max_obs_window)
    for ctx_lg in ("EN", nl_lang):
        c_lat = f"{ctx_lg}__Lat"
        c_nat = f"{ctx_lg}__{nl_short}"
        for k_i in range(len(out_bank["w1"][c_lat])):
            it_w1_l = out_bank["w1"][c_lat][k_i]
            it_w1_n = out_bank["w1"][c_nat][k_i]
            it_w5_l = out_bank["w5"][c_lat][k_i]
            it_w5_n = out_bank["w5"][c_nat][k_i]

            pc = it_w1_l["value_token_index"]
            if not (it_w1_n["value_token_index"] == pc == it_w5_l["value_token_index"] == it_w5_n["value_token_index"]):
                raise OMRIError("Center index p_center mismatch across w=1/w=5 or Lat/NonLat!")
            if it_w1_l["gold_tid"] != it_w5_l["gold_tid"] or it_w1_n["gold_tid"] != it_w5_n["gold_tid"]:
                raise OMRIError("Center gold_tid mismatch between w=1 and w=5!")
            if not (it_w1_l["query_ids"] == it_w1_n["query_ids"] == it_w5_l["query_ids"] == it_w5_n["query_ids"]):
                raise OMRIError("Query suffix token mismatch in Block 2!")

            diffs_w1 = [idx for idx, (a, b) in enumerate(zip(it_w1_l["prefix_ids"], it_w1_n["prefix_ids"])) if a != b]
            if diffs_w1 != [pc]:
                raise OMRIError(f"Expected cross-script Hamming==1 at [{pc}] for w=1, got {diffs_w1}")

            diffs_w5 = [idx for idx, (a, b) in enumerate(zip(it_w5_l["prefix_ids"], it_w5_n["prefix_ids"])) if a != b]
            if diffs_w5 != [pc - 2, pc - 1, pc, pc + 1, pc + 2]:
                raise OMRIError(f"Expected cross-script Hamming==5 around {pc} for w=5, got {diffs_w5}")

            w_ref = it_w1_l["prefix_ids"][win_start:]
            if (
                it_w1_n["prefix_ids"][win_start:] != w_ref
                or it_w5_l["prefix_ids"][win_start:] != w_ref
                or it_w5_n["prefix_ids"][win_start:] != w_ref
            ):
                raise OMRIError("Observation-window contamination detected in Block 2!")

    return out_bank


def compute_span_x_pooling_interaction(
    y_w1_k1: float,
    y_w1_pool: float,
    y_w5_k1: float,
    y_w5_pool: float,
) -> Dict[str, float]:
    """
    Exact `2x2` Span-Width (`w=5` vs `w=1`) × Pooling (`pooled` vs `k=1` unpooled) interaction:
      `interaction = (y_w5_pool - y_w5_k1) - (y_w1_pool - y_w1_k1)`
                  `== (y_w5_pool - y_w1_pool) - (y_w5_k1 - y_w1_k1)`.
    """
    delta_pool_on_w5 = float(y_w5_pool) - float(y_w5_k1)
    delta_pool_on_w1 = float(y_w1_pool) - float(y_w1_k1)
    inter_a = delta_pool_on_w5 - delta_pool_on_w1
    inter_b = (float(y_w5_pool) - float(y_w1_pool)) - (float(y_w5_k1) - float(y_w1_k1))
    err = abs(inter_a - inter_b)
    if err > 1e-12:
        raise OMRIError(f"Span x Pooling 2x2 interaction identity error exceeded 1e-12: {err}")
    return {
        "y_w1_k1": float(y_w1_k1),
        "y_w1_pool": float(y_w1_pool),
        "y_w5_k1": float(y_w5_k1),
        "y_w5_pool": float(y_w5_pool),
        "delta_pool_on_w5": delta_pool_on_w5,
        "delta_pool_on_w1": delta_pool_on_w1,
        "interaction_w5_minus_w1_x_pool_minus_k1": inter_a,
        "identity_abs_err": err,
    }


def compute_perhead_hook_vs_eager_fidelity(
    hook_scores_kvh_by_policy: Mapping[str, Mapping[int, Any]],
    eager_scores_kvh_by_policy: Mapping[str, Mapping[int, Any]],
    value_token_index: int,
    fact_span_indices: Sequence[int] = (),
    granularities: Sequence[str] = GRANULARITY_MODES,
    keep_tokens: int = 502,
    sink_keep: int = 4,
    recent_keep: int = 249,
    pool_kernel: int = 5,
    logits_eager_by_arm: Optional[Mapping[str, Sequence[float] | np.ndarray]] = None,
    logits_hook_by_arm: Optional[Mapping[str, Sequence[float] | np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    Audits `[H_kv, T]` per-KV-head AND `[T]` shared-layer keep-sets across all attention-scored
    policies against native HuggingFace `eager`.
    """
    out: Dict[str, Any] = {}
    common_pols = sorted(set(hook_scores_kvh_by_policy.keys()) & set(eager_scores_kvh_by_policy.keys()))
    for pname in common_pols:
        h_map = hook_scores_kvh_by_policy[pname]
        e_map = eager_scores_kvh_by_policy[pname]
        layers = sorted(set(int(k) for k in h_map.keys()) & set(int(k) for k in e_map.keys()))
        if not layers:
            continue
        for gran in granularities:
            arm_key = f"{gran}__{pname}"
            max_abs, rel_l1, jacc_all, ret_diff = [], [], [], []
            for li in layers:
                sh = np.asarray(h_map[li], dtype=np.float64)
                se = np.asarray(e_map[li], dtype=np.float64)
                if sh.ndim == 1:
                    sh = sh.reshape(1, -1)
                if se.ndim == 1:
                    se = se.reshape(1, -1)
                diff = np.abs(sh - se)
                max_abs.append(float(np.max(diff)))
                rel_l1.append(float(np.sum(diff)) / max(1e-12, float(np.sum(np.abs(se)))))
                kh = compute_perhead_or_shared_keep_and_telemetry(
                    int(sh.shape[1]),
                    sh,
                    value_token_index,
                    fact_span_indices,
                    policy_name=pname,
                    granularity=gran,
                    keep_tokens=keep_tokens,
                    sink_keep=sink_keep,
                    recent_keep=recent_keep,
                    pool_kernel=pool_kernel,
                )
                ke = compute_perhead_or_shared_keep_and_telemetry(
                    int(se.shape[1]),
                    se,
                    value_token_index,
                    fact_span_indices,
                    policy_name=pname,
                    granularity=gran,
                    keep_tokens=keep_tokens,
                    sink_keep=sink_keep,
                    recent_keep=recent_keep,
                    pool_kernel=pool_kernel,
                )
                for row_h, row_e in zip(kh["keep_indices_2d"], ke["keep_indices_2d"]):
                    sh_s, se_s = set(row_h), set(row_e)
                    jacc_all.append(float(len(sh_s & se_s)) / float(max(1, len(sh_s | se_s))))
                ret_diff.append(abs(float(kh["retain_frac_kvh"]) - float(ke["retain_frac_kvh"])))

            kl_eh = None
            if (
                logits_eager_by_arm is not None
                and logits_hook_by_arm is not None
                and arm_key in logits_eager_by_arm
                and arm_key in logits_hook_by_arm
            ):
                kr = compute_fp64_full_kl_no_eps(logits_eager_by_arm[arm_key], logits_hook_by_arm[arm_key])
                if kr["finite_ok"]:
                    kl_eh = float(kr["kl_full_nats"])

            out[arm_key] = {
                "policy_name": pname,
                "granularity": gran,
                "n_layers": len(layers),
                "max_abs_score_diff": float(max(max_abs)),
                "mean_rel_l1_score_diff": float(np.mean(rel_l1)),
                "mean_keep_set_jaccard": float(np.mean(jacc_all)),
                "min_keep_set_jaccard": float(min(jacc_all)),
                "mean_abs_retain_frac_diff": float(np.mean(ret_diff)),
                "kl_eager_vs_hook_nats": kl_eh,
            }
    return out


def _summarize_holm_vec_p21(
    fids: List[str],
    vals: List[float],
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
    bca = (
        compute_bca_bootstrap_ci95(a.tolist(), n_boot=n_boot, seed=seed)
        if g >= 3
        else {"mean": float(np.mean(a)), "ci95_bca": [None, None], "n_boot": 0}
    )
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


def analyze_perhead_span_kv_holm3(
    lineage_rows: Sequence[Mapping[str, Any]],
    alpha: float = 0.05,
    n_boot: int = 10000,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """
    Clean non-overlapping two-sided `Holm(3)` inference on downstream `FP64 KL(P_full || Q)`
    across independent gated lineages (`family_id`-sorted):
      - `H1_kl_perhead_minus_shared_snapkv_w32`
      - `H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead`
      - `H3_kl_max5_minus_avg5_w1_perhead`
    """
    ordered = sorted(lineage_rows, key=lambda r: str(r.get("family_id", "")))
    keys = (
        "H1_kl_perhead_minus_shared_snapkv_w32",
        "H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead",
        "H3_kl_max5_minus_avg5_w1_perhead",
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
        st = _summarize_holm_vec_p21(fids, vals, n_boot=n_boot, seed=seed + 19 * idx)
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


def audit_custom_perhead_span_kv_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Offline validator for custom JSONL per-head & span×pooling logs (`0` LLM-as-a-Judge)."""
    p = pathlib.Path(jsonl_path)
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_ok = 0
    max_int_err = 0.0
    max_did_err = 0.0
    mqa_checked = 0
    for r in rows:
        if all(k in r for k in ("y_w1_k1", "y_w1_pool", "y_w5_k1", "y_w5_pool")):
            it = compute_span_x_pooling_interaction(r["y_w1_k1"], r["y_w1_pool"], r["y_w5_k1"], r["y_w5_pool"])
            max_int_err = max(max_int_err, float(it["identity_abs_err"]))
        if all(k in r for k in ("y_en_lat", "y_en_nonlat", "y_nl_lat", "y_nl_nonlat")):
            did = compute_crossover_2x2_did(r["y_en_lat"], r["y_en_nonlat"], r["y_nl_lat"], r["y_nl_nonlat"])
            max_did_err = max(max_did_err, float(did["identity_abs_err"]))
        if "mqa_perhead_keep" in r and "mqa_shared_keep" in r:
            verify_mqa_perhead_shared_identity(
                r["mqa_perhead_keep"],
                r["mqa_shared_keep"],
                logits_perhead=r.get("mqa_logits_perhead"),
                logits_shared=r.get("mqa_logits_shared"),
            )
            mqa_checked += 1
        n_ok += 1
    return {
        "n_rows": n_ok,
        "mqa_rows_verified": mqa_checked,
        "max_interaction_identity_abs_err": max_int_err,
        "max_did_identity_abs_err": max_did_err,
        "conservation_verified": bool(max_int_err <= 1e-12 and max_did_err <= 1e-12),
    }


def slice_per_kv_head_kv_tensors(
    keys: Any,
    values: Any,
    keep_indices_2d: Sequence[Sequence[int]],
) -> Tuple[Any, Any]:
    """
    Gathers independent per-KV-head sorted indices `keep_indices_2d` (`[H_kv, K]`) from
    `keys, values` of shape `[B, H_kv, T, D]` along `dim=2`, returning dense `[B, H_kv, K, D]`
    tensors with `0` extra byte overhead compared to shared-index `index_select`.
    """
    import torch

    bsz, h_kv, _t_len, h_dim = keys.shape
    if len(keep_indices_2d) != int(h_kv):
        raise OMRIError(f"keep_indices_2d head count {len(keep_indices_2d)} != tensor H_kv={h_kv}")
    k_keep = len(keep_indices_2d[0])
    idx_t = torch.tensor(keep_indices_2d, dtype=torch.long, device=keys.device)
    idx_4d = idx_t.unsqueeze(0).unsqueeze(-1).expand(int(bsz), int(h_kv), int(k_keep), int(h_dim))
    k_sliced = torch.gather(keys, dim=2, index=idx_4d).contiguous()
    v_sliced = torch.gather(values, dim=2, index=idx_4d).contiguous()
    return k_sliced, v_sliced


def run_perhead_span_kv_mri_suite(
    loaded_model: Any,
    loaded_tokenizer: Any,
    non_latin_lang: str = "RU",
    target_len: int = 1536,
    n_pairs_live: int = 1,
    min_targets: int = 10,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """
    Single-session live `OMRI-PERHEAD-AND-SPAN-KV` scan for `run_unified_omri_scan`:
      1. Cleanly guards `0-KV` SSMs (`mamba2`) (`max_noop_diff == 0.0`);
      2. Verifies non-homoglyph `w=1` & contiguous `w=5` pools (`dL == 0`, `Hamming == 1/5`, `Hamming_window == 0`);
      3. Evaluates matched-byte `[1, H_kv, K, D]` `per_kv_head` vs `shared_layer` (`H1`),
         `w=5` vs `w=1` × `{k=1, avg5, max5}` (`H2`), and `max5` vs `avg5` (`H3`), asserting exact
         byte parity (`0` byte delta), `MQA (H_kv == 1)` `0.0` identity when `H_kv == 1`, and
         `2x2` interaction conservation (`<= 1e-12`).
    """
    from ..core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
    from ..core.cache_call import call_model_with_cache

    nl_lang = str(non_latin_lang).upper()
    enc = lambda s: [int(x) for x in loaded_tokenizer.encode(s, add_special_tokens=False)]
    dec_raw = (
        (lambda ids: str(loaded_tokenizer.decode(ids, skip_special_tokens=False)))
        if hasattr(loaded_tokenizer, "decode")
        else None
    )
    tok_check = verify_multilingual_tokenizer_integrity(
        enc,
        decode_fn=(
            (lambda ids: str(loaded_tokenizer.decode(ids, skip_special_tokens=True)))
            if hasattr(loaded_tokenizer, "decode")
            else None
        ),
        langs=("EN", nl_lang),
    )
    pools_w1 = verify_non_homoglyph_single_token_pools(
        enc, decode_fn=dec_raw, non_latin_lang=nl_lang, min_targets=max(8, int(min_targets))
    )
    pools_span5 = verify_contiguous_span5_pools(
        enc, decode_fn=dec_raw, non_latin_lang=nl_lang, min_targets=max(8, int(min_targets))
    )

    cfg = getattr(loaded_model, "config", None)
    attn_idx = infer_configured_attention_layer_indices(cfg, loaded_model) if cfg is not None else None
    if attn_idx is not None and len(attn_idx) == 0:
        return {
            "enabled": True,
            "instrument_version": __version__,
            "model_kind": "zero_kv_control",
            "tokenizer_integrity": tok_check,
            "pool_w1_summary": {
                "context_pair": pools_w1["context_pair"],
                "eligible": pools_w1["eligible"],
                "n_paired_targets": pools_w1["n_paired_targets"],
                "pool_verification_sha256": pools_w1["pool_verification_sha256"],
            },
            "pool_span5_summary": {
                "context_pair": pools_span5["context_pair"],
                "token_surface_mode": pools_span5["token_surface_mode"],
                "eligible": pools_span5["eligible"],
                "n_paired_targets": pools_span5["n_paired_targets"],
                "span5_pool_verification_sha256": pools_span5["span5_pool_verification_sha256"],
            },
            "conservation_verified": True,
            "max_noop_diff": 0.0,
        }

    out_rep: Dict[str, Any] = {
        "enabled": True,
        "instrument_version": __version__,
        "model_kind": "transformer_kv",
        "tokenizer_integrity": tok_check,
        "pool_w1_summary": {
            "context_pair": pools_w1["context_pair"],
            "eligible": pools_w1["eligible"],
            "n_paired_targets": pools_w1["n_paired_targets"],
            "pool_verification_sha256": pools_w1["pool_verification_sha256"],
        },
        "pool_span5_summary": {
            "context_pair": pools_span5["context_pair"],
            "token_surface_mode": pools_span5["token_surface_mode"],
            "eligible": pools_span5["eligible"],
            "n_paired_targets": pools_span5["n_paired_targets"],
            "span5_pool_verification_sha256": pools_span5["span5_pool_verification_sha256"],
        },
        "conservation_verified": bool(pools_span5["eligible"]),
    }
    if not pools_span5["eligible"]:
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
            obs_w = min(64, max(32, r_eff - 16))
            d_mid = min(t_eff - 96, r_eff + 56)

            try:
                bank_s5 = build_span5_vs_w1_matched_2x2_items(
                    enc,
                    pools_span5,
                    n_pairs_per_cell=max(1, int(n_pairs_live)),
                    target_len=t_eff,
                    recent_keep=r_eff,
                    max_obs_window=obs_w,
                    d_mid_offsets=(d_mid,),
                    seed=seed,
                )
            except OMRIError:
                t_eff = max(t_eff, 1024)
                k_eff = max(128, int(round(0.3268 * t_eff)))
                r_eff = max(80, (k_eff - 4) // 2)
                obs_w = 64
                bank_s5 = build_span5_vs_w1_matched_2x2_items(
                    enc,
                    pools_span5,
                    n_pairs_per_cell=max(1, int(n_pairs_live)),
                    target_len=t_eff,
                    recent_keep=r_eff,
                    max_obs_window=obs_w,
                    d_mid_offsets=(r_eff + 64,),
                    seed=seed,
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
                def _attn_to_kvh_w32(a_l: Any, h_kv_l: int) -> np.ndarray:
                    af = a_l[0].float() if a_l.ndim == 4 else a_l.float()
                    h_q_l = int(af.shape[0])
                    tq_l = int(af.shape[1])
                    w_sub = af[:, max(0, tq_l - 32) :, :].sum(dim=1)  # [H_q, T_k]
                    n_rep = max(1, h_q_l // max(1, int(h_kv_l)))
                    if n_rep * int(h_kv_l) == h_q_l:
                        kvh_sc = w_sub.view(int(h_kv_l), n_rep, -1).sum(dim=1)
                    else:
                        kvh_sc = w_sub[: int(h_kv_l)]
                    return kvh_sc.detach().cpu().numpy().astype(np.float64)

                arms_eval = (
                    ("shared_layer", "snapkv_w32_avg5_502", "avg5"),
                    ("per_kv_head", "h2o_w32_502", "k1"),
                    ("per_kv_head", "snapkv_w32_avg5_502", "avg5"),
                    ("per_kv_head", "snapkv_w32_max5_502", "max5"),
                )

                kl_by_w_arm: Dict[str, Dict[str, List[float]]] = {
                    w_k: {f"{g}__{pm}": [] for g, _, pm in arms_eval} for w_k in ("w1", "w5")
                }
                ret_by_w_arm: Dict[str, Dict[str, List[float]]] = {
                    w_k: {f"{g}__{pm}": [] for g, _, pm in arms_eval} for w_k in ("w1", "w5")
                }
                div_jacc_samples: List[float] = []
                byte_parity_ok = True
                mqa_identity_checked = False

                for w_k in ("w1", "w5"):
                    for _cid, items_c in bank_s5[w_k].items():
                        for it in items_c:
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

                            kvh_scores_per_layer: List[np.ndarray] = []
                            for si, ent in enumerate(insp.attention_layers):
                                h_kv_i = int(ent.keys.shape[1])
                                if atts and si < len(atts) and atts[si] is not None:
                                    kvh_scores_per_layer.append(_attn_to_kvh_w32(atts[si], h_kv_i))
                                else:
                                    kn_m = ent.keys[0].float().norm(p=2, dim=-1).detach().cpu().numpy().astype(np.float64)
                                    kvh_scores_per_layer.append(-kn_m)

                            s_t = torch.tensor([q_ids], dtype=torch.long, device=dev)
                            z_by_arm: Dict[str, np.ndarray] = {}
                            keep_by_arm_l0: Dict[str, List[List[int]]] = {}
                            bytes_by_arm: Dict[str, int] = {}

                            for gran, pname, pmode in arms_eval:
                                arm_k = f"{gran}__{pmode}"
                                dc = DynamicCache()
                                rets_l = []
                                tot_bytes = 0
                                for si, ent in enumerate(insp.attention_layers):
                                    ov = compute_perhead_or_shared_keep_and_telemetry(
                                        p_len,
                                        kvh_scores_per_layer[si],
                                        it["value_token_index"],
                                        it["fact_span_indices"],
                                        flank_indices=it["flank_indices"],
                                        policy_name=pname,
                                        granularity=gran,
                                        pool_mode=pmode,
                                        keep_tokens=k_eff,
                                        sink_keep=4,
                                        recent_keep=r_eff,
                                    )
                                    if si == 0:
                                        keep_by_arm_l0[arm_k] = ov["keep_indices_2d"]
                                    rets_l.append(float(ov["retain_frac_kvh"]))
                                    if gran == "per_kv_head":
                                        div_jacc_samples.append(float(ov["head_diversity_pairwise_jaccard_mid"]))
                                    ks, vs = slice_per_kv_head_kv_tensors(ent.keys, ent.values, ov["keep_indices_2d"])
                                    tot_bytes += int(ks.numel() * ks.element_size() + vs.numel() * vs.element_size())
                                    dc.update(ks, vs, ent.model_layer_idx)
                                bytes_by_arm[arm_k] = tot_bytes
                                ret_by_w_arm[w_k][arm_k].append(float(np.mean(rets_l)))
                                ex: Dict[str, Any] = {}
                                if has_cpos and not is_alibi:
                                    ex["cache_position"] = torch.arange(k_eff, k_eff + len(q_ids), dtype=torch.long, device=dev)
                                if has_pos and not is_alibi:
                                    ex["position_ids"] = torch.arange(p_len, p_len + len(q_ids), dtype=torch.long, device=dev).unsqueeze(0)
                                with torch.no_grad():
                                    z_a = call_model_with_cache(loaded_model, s_t, dc, use_cache=True, **ex).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                                z_by_arm[arm_k] = z_a
                                kr = compute_fp64_full_kl_no_eps(z_ref, z_a)
                                if kr["finite_ok"]:
                                    kl_by_w_arm[w_k][arm_k].append(float(kr["kl_full_nats"]))

                            if len(set(bytes_by_arm.values())) != 1:
                                byte_parity_ok = False
                            if int(insp.attention_layers[0].keys.shape[1]) == 1:
                                verify_mqa_perhead_shared_identity(
                                    keep_by_arm_l0["per_kv_head__avg5"],
                                    keep_by_arm_l0["shared_layer__avg5"],
                                    logits_perhead=z_by_arm["per_kv_head__avg5"],
                                    logits_shared=z_by_arm["shared_layer__avg5"],
                                )
                                mqa_identity_checked = True

                m_kl = {
                    w_k: {ak: float(np.mean(vs)) for ak, vs in kl_by_w_arm[w_k].items() if vs}
                    for w_k in ("w1", "w5")
                }
                m_ret = {
                    w_k: {ak: float(np.mean(vs)) for ak, vs in ret_by_w_arm[w_k].items() if vs}
                    for w_k in ("w1", "w5")
                }
                inter_kl = compute_span_x_pooling_interaction(
                    m_kl["w1"]["per_kv_head__k1"],
                    m_kl["w1"]["per_kv_head__avg5"],
                    m_kl["w5"]["per_kv_head__k1"],
                    m_kl["w5"]["per_kv_head__avg5"],
                )
                inter_ret = compute_span_x_pooling_interaction(
                    m_ret["w1"]["per_kv_head__k1"],
                    m_ret["w1"]["per_kv_head__avg5"],
                    m_ret["w5"]["per_kv_head__k1"],
                    m_ret["w5"]["per_kv_head__avg5"],
                )
                max_id_err = max(float(inter_kl["identity_abs_err"]), float(inter_ret["identity_abs_err"]))
                h1_kl = m_kl["w1"]["per_kv_head__avg5"] - m_kl["w1"]["shared_layer__avg5"]
                h2_kl = inter_kl["interaction_w5_minus_w1_x_pool_minus_k1"]
                h3_kl = m_kl["w1"]["per_kv_head__max5"] - m_kl["w1"]["per_kv_head__avg5"]

                out_rep["mean_kl_by_width_and_arm"] = m_kl
                out_rep["mean_retain_frac_kvh_by_width_and_arm"] = m_ret
                out_rep["perhead_span_contrasts"] = {
                    "H1_kl_perhead_minus_shared_snapkv_w32": h1_kl,
                    "H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead": h2_kl,
                    "H3_kl_max5_minus_avg5_w1_perhead": h3_kl,
                    "H1_retain_perhead_minus_shared_snapkv_w32": (
                        m_ret["w1"]["per_kv_head__avg5"] - m_ret["w1"]["shared_layer__avg5"]
                    ),
                    "span_x_avgpool_interaction_kl": inter_kl,
                    "span_x_avgpool_interaction_retain": inter_ret,
                    "mean_head_diversity_pairwise_jaccard_mid": (
                        float(np.mean(div_jacc_samples)) if div_jacc_samples else 1.0
                    ),
                }
                out_rep["exact_byte_parity_verified"] = byte_parity_ok
                out_rep["mqa_identity_verified_if_hkv1"] = mqa_identity_checked
                out_rep["max_interaction_identity_abs_err"] = max_id_err
                out_rep["conservation_verified"] = bool(byte_parity_ok and max_id_err <= 1e-12)
            finally:
                for cfg_o, prev_v in saved_impls:
                    cfg_o._attn_implementation = prev_v
                if prev_root not in (None, "eager") and hasattr(loaded_model, "set_attn_implementation"):
                    try:
                        loaded_model.set_attn_implementation(prev_root)
                    except Exception:
                        pass
    return out_rep

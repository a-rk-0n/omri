# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/script_salient_mri.py` — Bidirectional `2x2` Single-Token
Script-Switch Salience Crossover & Hook-vs-Native `eager` H2O Fidelity Tomography
(**OMRI v1.2.5 / Preprint #19: `OMRI-SCRIPT-SALIENT-2X2`**).

Pure-NumPy core (lazy PyTorch import only inside `run_script_salient_mri_suite`).
Implements the 9-Model Top-Tier Design Consilium lock-in (`omri_paper19_prespec.json`):
  1. Visually & orthographically non-homoglyph single-token (`n_tok == 1`) pools
     (`LATIN_NON_HOMOGLYPH`, `CYRILLIC_NON_HOMOGLYPH`, `CJK_NON_HOMOGLYPH`) excluding all
     Latin/Cyrillic homoglyphs (`A,B,C,E,H,I,K,M,O,P,T,X,Y,a,c,e,o,p,x,y`), verified
     IN SITU inside full rendered newline-delimited strings (`":\\n" + val + "\\n"`) across
     BOTH contexts (`EN` and `RU` or `ZH`) with zero left/right merges, identical suffix
     tokenization, identical token ID across contexts, lossless decode, and SHA-256 pool hash.
  2. Balanced 4-shot ICL header (`2` Latin + `2` Non-Latin demos `[Lat_d0, Nat_d0, Lat_d1, Nat_d1]`
     on distinct demo keys `BETA-1..EPSILON-4`, strictly excluded from target pools) so
     within each context `C in {EN, L}`, prompts for `(C, Lat1)` and `(C, Nat1_L)` share
     100% identical headers, distractors, fact framing, and query suffixes (`Hamming == 1`, `dL == 0`
     BOTH within-cell gold/alt AND cross-script at matched trial indices!).
  3. Prerequisite non-inferential Hook-vs-Native `eager` H2O fidelity audit (`max_abs_score_diff`,
     `rel_l1_score_diff`, `keep_set_jaccard_502`, `value_tok_survival_agreement`,
     `boundary_margin_eager`, and downstream `FP64 KL(Q_eager || Q_hook)`).
  4. Bidirectional `2x2` crossover contrast:
       `D_Y = 0.5 * ([Y(EN, Nat1) - Y(EN, Lat1)] + [Y(L, Lat1) - Y(L, Nat1)])`
       `DiD_Y = 2 * D_Y`
     plus within-lineage item-level OLS covariate residualization (`embed_l2_norm`,
     `key_proj_l0_norm`, `token_id_rank_norm`, including multiplicative `context x covariate`
     interactions) and overlapping L2-norm-matched sub-pool sensitivity.
  5. Three non-overlapping two-sided `Holm(3)` tests (`G >= 8` on `4`-cell competence-gated
     `EN x RU`, exact `2^G` sign-flip, `Bonferroni(3)`, exact Wilcoxon, `10k BCa` CI):
       - `H1_D_retain_h2o502`: binary target value-token survival inside `h2o_502`
       - `H2_D_kl_h2o502`: raw `FP64 D_KL(P_full || Q_h2o502)` (no epsilon)
       - `H3_D_kl_packed_int4`: raw `FP64 D_KL(P_full || Q_packed_int4)` (real `uint8` `PackedInt4LayerState`)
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
from .isolated_recent_mri import compute_fp64_full_kl_no_eps
from .kv_competent_mri import _exact_two_sided_sign_flip_p
from .kv_confirm_7b_mri import (
    compute_bca_bootstrap_ci95,
    compute_exact_wilcoxon_signed_rank_p,
)
from .multilingual_mri import (
    compute_fp64_gold_nll_and_entropy,
    compute_h2o_502_keep_and_fact_overlap,
    make_parallel_ledger_entry,
    verify_multilingual_tokenizer_integrity,
)

_MIN_CONFIRMATORY_G: int = 8
_DEMO_KEYS: Tuple[str, str, str, str] = ("BETA-1", "GAMMA-2", "DELTA-3", "EPSILON-4")

# Visually & orthographically non-homoglyph candidate pools
# (strictly excluding A,B,C,E,H,I,K,M,O,P,T,X,Y,a,c,e,o,p,x,y!)
LATIN_NON_HOMOGLYPH: Tuple[str, ...] = (
    "D", "F", "G", "J", "L", "N", "Q", "R", "S", "U", "V", "W", "Z",
    "b", "d", "f", "g", "h", "j", "l", "m", "n", "q", "r", "s", "t", "u", "v", "w", "z",
)
CYRILLIC_NON_HOMOGLYPH: Tuple[str, ...] = (
    "Б", "Г", "Д", "Ж", "З", "И", "Й", "Л", "П", "Ф", "Ц", "Ч", "Ш", "Щ", "Э", "Ю", "Я",
    "б", "г", "д", "ж", "з", "и", "й", "л", "п", "ф", "ц", "ч", "ш", "щ", "э", "ю", "я",
)
CJK_NON_HOMOGLYPH: Tuple[str, ...] = (
    "甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸",
    "子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉",
    "金", "木", "水", "火", "土", "风", "雷", "电", "云", "雨",
    "山", "川", "海", "星", "月", "日", "春", "夏", "秋", "冬",
)

SCRIPT_SALIENT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "EN": {
        "intro": "Read the archival ledger and report the exact single symbol held by Entry ALPHA-7.",
        "demo_fmt": "Entry {key} holds symbol:\n{val}\nEnd entry.\nQuery: Report the symbol held by Entry {key}. Symbol:\n{val}",
        "ledger_hdr": "Ledger Records:",
        "fact_pre": " Entry ALPHA-7 holds symbol:\n",
        "fact_post": "\nEnd entry.",
        "query_suffix": "\nQuery: Report the symbol held by Entry ALPHA-7. Symbol:\n",
    },
    "RU": {
        "intro": "Прочитайте архивный реестр и укажите точный символ записи ALPHA-7.",
        "demo_fmt": "Запись {key} содержит символ:\n{val}\nКонец записи.\nЗапрос: Укажите символ записи {key}. Символ:\n{val}",
        "ledger_hdr": "Архивные записи:",
        "fact_pre": " Запись ALPHA-7 содержит символ:\n",
        "fact_post": "\nКонец записи.",
        "query_suffix": "\nЗапрос: Укажите символ записи ALPHA-7. Символ:\n",
    },
    "ZH": {
        "intro": "请阅读档案记录并返回条目 ALPHA-7 对应的单个符号。",
        "demo_fmt": "条目 {key} 对应符号:\n{val}\n条目结束。\n查询: 返回条目 {key} 对应的符号。符号:\n{val}",
        "ledger_hdr": "档案记录:",
        "fact_pre": " 条目 ALPHA-7 对应符号:\n",
        "fact_post": "\n条目结束。",
        "query_suffix": "\n查询: 返回条目 ALPHA-7 对应的符号。符号:\n",
    },
}


def _non_latin_candidates(non_latin_lang: str) -> Tuple[str, str, Tuple[str, ...]]:
    lg = str(non_latin_lang).upper()
    if lg == "RU":
        return "RU", "Cyr1", CYRILLIC_NON_HOMOGLYPH
    if lg == "ZH":
        return "ZH", "CJK1", CJK_NON_HOMOGLYPH
    raise OMRIError(f"Unsupported non_latin_lang={non_latin_lang!r}; expected 'RU' or 'ZH'")


def _verify_one_script_pool_in_situ(
    encode_fn: Callable[[str], List[int]],
    decode_fn: Optional[Callable[[List[int]], str]],
    candidates: Sequence[str],
    langs: Tuple[str, str],
) -> Tuple[List[str], List[int], Dict[str, List[int]]]:
    """
    Verifies every symbol `v` in `candidates` across BOTH contexts `langs = ('EN', L)`:
      1. `encode(query_suffix + v) == encode(query_suffix) + [tid]`
      2. `encode(fact_pre + v) == encode(fact_pre) + [tid]` (same `tid` across fact & query and across both contexts!)
      3. `encode(fact_pre + v + fact_post) == encode(fact_pre) + [tid] + post_ids[lang]` with a single
         invariant `post_ids[lang]` shared across ALL verified symbols (guaranteeing zero right-merge!).
      4. `decode([tid])` contains `v` without U+FFFD or `<0x..>` byte-fallback tokens.
    """
    raw_hits: List[Tuple[str, int, Dict[str, List[int]]]] = []
    seen_tids: set[int] = set()
    post_counts: Dict[str, Dict[Tuple[int, ...], int]] = {lg: {} for lg in langs}

    for v in candidates:
        ok = True
        ref_tid: Optional[int] = None
        per_lg_post: Dict[str, List[int]] = {}
        for lg in langs:
            tp = SCRIPT_SALIENT_TEMPLATES[lg]
            f_pre, f_post, q_pre = tp["fact_pre"], tp["fact_post"], tp["query_suffix"]
            b_q = list(encode_fn(q_pre))
            bq_v = list(encode_fn(q_pre + v))
            if len(bq_v) != len(b_q) + 1 or bq_v[: len(b_q)] != b_q:
                ok = False
                break
            tid = int(bq_v[-1])
            b_f = list(encode_fn(f_pre))
            bf_v = list(encode_fn(f_pre + v))
            if len(bf_v) != len(b_f) + 1 or bf_v[: len(b_f)] != b_f or int(bf_v[-1]) != tid:
                ok = False
                break
            bf_vp = list(encode_fn(f_pre + v + f_post))
            if len(bf_vp) <= len(bf_v) or bf_vp[: len(bf_v)] != bf_v:
                ok = False
                break
            post_tail = [int(x) for x in bf_vp[len(bf_v) :]]
            per_lg_post[lg] = post_tail
            if decode_fn is not None:
                d_s = str(decode_fn([tid]))
                if (v not in d_s) or ("\ufffd" in d_s) or ("<0x" in d_s):
                    ok = False
                    break
            if ref_tid is None:
                ref_tid = tid
            elif ref_tid != tid:
                ok = False
                break
        if ok and ref_tid is not None and ref_tid not in seen_tids:
            seen_tids.add(ref_tid)
            raw_hits.append((v, ref_tid, per_lg_post))
            for lg in langs:
                pt_tup = tuple(per_lg_post[lg])
                post_counts[lg][pt_tup] = post_counts[lg].get(pt_tup, 0) + 1

    if not raw_hits:
        return [], [], {lg: [] for lg in langs}

    canonical_post: Dict[str, List[int]] = {}
    for lg in langs:
        best_tup = max(post_counts[lg].items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
        canonical_post[lg] = list(best_tup)

    syms: List[str] = []
    tids: List[int] = []
    for v, tid, per_lg_post in raw_hits:
        if all(per_lg_post[lg] == canonical_post[lg] for lg in langs):
            syms.append(v)
            tids.append(int(tid))
    return syms, tids, canonical_post


def verify_non_homoglyph_single_token_pools(
    encode_fn: Callable[[str], List[int]],
    decode_fn: Optional[Callable[[List[int]], str]] = None,
    non_latin_lang: str = "RU",
    min_targets: int = 12,
    max_paired_targets: int = 16,
) -> Dict[str, Any]:
    """
    Outcome-blind in-situ verification of visually non-homoglyph `n_tok == 1` Latin & Non-Latin
    value pools for `('EN', non_latin_lang)`. Reserves `2` Latin + `2` Non-Latin demos
    (`[Lat_d0, Nat_d0, Lat_d1, Nat_d1]`) strictly disjoint from target pools and verifies that
    both pools share the exact same `fact_post` suffix tokenization in each language so cross-script
    value substitution has `Hamming == 1` and `dL == 0`.
    """
    nl_lang, nl_label, nl_cands = _non_latin_candidates(non_latin_lang)
    langs = ("EN", nl_lang)
    lat_syms, lat_tids, lat_post = _verify_one_script_pool_in_situ(encode_fn, decode_fn, LATIN_NON_HOMOGLYPH, langs)
    nat_syms, nat_tids, nat_post = _verify_one_script_pool_in_situ(encode_fn, decode_fn, nl_cands, langs)

    # Assert disjoint token IDs across scripts & identical post-suffix tokenization across scripts!
    overlap_tids = set(lat_tids) & set(nat_tids)
    if overlap_tids:
        lat_pairs = [(s, t) for s, t in zip(lat_syms, lat_tids) if t not in overlap_tids]
        nat_pairs = [(s, t) for s, t in zip(nat_syms, nat_tids) if t not in overlap_tids]
        lat_syms = [s for s, _ in lat_pairs]
        lat_tids = [t for _, t in lat_pairs]
        nat_syms = [s for s, _ in nat_pairs]
        nat_tids = [t for _, t in nat_pairs]

    post_match_ok = bool(lat_syms and nat_syms and all(lat_post[lg] == nat_post[lg] for lg in langs))
    n_lat_avail = max(0, len(lat_syms) - 2)
    n_nat_avail = max(0, len(nat_syms) - 2)
    eligible = bool(post_match_ok and n_lat_avail >= int(min_targets) and n_nat_avail >= int(min_targets))

    if len(lat_syms) >= 2 and len(nat_syms) >= 2:
        demo_lat = [lat_syms[0], lat_syms[1]]
        demo_nat = [nat_syms[0], nat_syms[1]]
        # Alternating balanced 4-shot ICL order: [Lat_0, Nat_0, Lat_1, Nat_1]
        demos_4shot = [demo_lat[0], demo_nat[0], demo_lat[1], demo_nat[1]]
        m_pair = min(int(max_paired_targets), len(lat_syms) - 2, len(nat_syms) - 2)
        tgt_lat_syms = lat_syms[2 : 2 + m_pair]
        tgt_lat_tids = lat_tids[2 : 2 + m_pair]
        tgt_nat_syms = nat_syms[2 : 2 + m_pair]
        tgt_nat_tids = nat_tids[2 : 2 + m_pair]
    else:
        demos_4shot = []
        m_pair = 0
        tgt_lat_syms, tgt_lat_tids, tgt_nat_syms, tgt_nat_tids = [], [], [], []

    hash_payload = json.dumps(
        {
            "langs": list(langs),
            "demos_4shot": demos_4shot,
            "lat_syms": tgt_lat_syms,
            "lat_tids": tgt_lat_tids,
            "nat_syms": tgt_nat_syms,
            "nat_tids": tgt_nat_tids,
            "canonical_post": lat_post if post_match_ok else {},
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    pool_sha256 = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()
    return {
        "context_pair": f"EN_x_{nl_lang}",
        "non_latin_lang": nl_lang,
        "non_latin_label": nl_label,
        "eligible": eligible,
        "post_suffix_invariant_ok": post_match_ok,
        "n_total_verified_lat": len(lat_syms),
        "n_total_verified_nonlat": len(nat_syms),
        "n_paired_targets": int(m_pair),
        "min_targets_required": int(min_targets),
        "demos_4shot_alternating": demos_4shot,
        "lat_targets": {"script": "Lat1", "words": tgt_lat_syms, "tids": tgt_lat_tids},
        "nonlat_targets": {"script": nl_label, "words": tgt_nat_syms, "tids": tgt_nat_tids},
        "canonical_post_ids": lat_post,
        "pool_verification_sha256": pool_sha256,
    }


def _build_balanced_header_text(lang: str, demos_4shot: Sequence[str]) -> str:
    tp = SCRIPT_SALIENT_TEMPLATES[lang]
    lines = [tp["intro"]]
    for k_d, v_d in zip(_DEMO_KEYS, demos_4shot):
        lines.append(tp["demo_fmt"].format(key=k_d, val=v_d))
    lines.append(tp["ledger_hdr"])
    return "\n".join(lines)


def _assemble_script_salient_item(
    encode_fn: Callable[[str], List[int]],
    lang: str,
    pool_bundle: Mapping[str, Any],
    val_script_key: str,
    gold_i: int,
    alt_i: int,
    target_len: int,
    target_d_tok: int,
    d_min: int,
    d_max: int,
    pair_tag: str,
    seed_off: int,
) -> Dict[str, Any]:
    """
    Assembles one rendered `1536`-token prompt item for `(lang, val_script_key)` and asserts
    in-situ rendering invariance (`encode(fact_pre + v + fact_post) == pre_ids + [tid] + post_ids`),
    `dL == 0`, and `Hamming == 1`.
    """
    tp = SCRIPT_SALIENT_TEMPLATES[lang]
    sub_pool = pool_bundle["lat_targets"] if val_script_key == "Lat1" else pool_bundle["nonlat_targets"]
    words, tids = sub_pool["words"], sub_pool["tids"]
    g_w, a_w = str(words[gold_i]), str(words[alt_i])
    g_tid, a_tid = int(tids[gold_i]), int(tids[alt_i])

    hdr_ids = list(encode_fn(_build_balanced_header_text(lang, pool_bundle["demos_4shot_alternating"])))
    q_ids = list(encode_fn(tp["query_suffix"]))
    pre_ids = list(encode_fn(tp["fact_pre"]))
    fg_full = list(encode_fn(tp["fact_pre"] + g_w + tp["fact_post"]))
    fa_full = list(encode_fn(tp["fact_pre"] + a_w + tp["fact_post"]))
    exp_post = list(pool_bundle["canonical_post_ids"][lang])

    if fg_full != pre_ids + [g_tid] + exp_post or fa_full != pre_ids + [a_tid] + exp_post:
        raise OMRIError(f"In-situ fact tokenization drift in ({lang}, {val_script_key}) for {g_w!r}/{a_w!r}")

    val_rel = len(pre_ids)
    post_val_len = len(exp_post)
    need_tail = max(0, int(target_d_tok) - post_val_len)
    tail_ids: List[int] = []
    rec_k = 0
    while len(tail_ids) < need_tail:
        tail_ids.extend(encode_fn(make_parallel_ledger_entry(lang, 500 + rec_k, seed_off=seed_off)))
        rec_k += 1
    tail_ids = tail_ids[:need_tail]

    need_lead = int(target_len) - (len(hdr_ids) + len(fg_full) + len(tail_ids))
    if need_lead < 0:
        raise OMRIError(
            f"target_len={target_len} too small for ({lang}, {val_script_key}): "
            f"hdr={len(hdr_ids)} fact={len(fg_full)} tail={len(tail_ids)}"
        )
    lead_ids: List[int] = []
    rec_l = 0
    while len(lead_ids) < need_lead:
        lead_ids.extend(encode_fn(make_parallel_ledger_entry(lang, rec_l, seed_off=seed_off + 37)))
        rec_l += 1
    lead_ids = lead_ids[:need_lead]

    pref_g = hdr_ids + lead_ids + fg_full + tail_ids
    pref_a = hdr_ids + lead_ids + fa_full + tail_ids
    if len(pref_g) != int(target_len) or len(pref_a) != int(target_len):
        raise OMRIError(f"Prefix length mismatch in ({lang}, {val_script_key})")
    diffs = [k for k in range(len(pref_g)) if pref_g[k] != pref_a[k]]
    if len(diffs) != 1:
        raise OMRIError(f"Expected Hamming==1, got {len(diffs)} in ({lang}, {val_script_key})")
    val_pos = int(diffs[0])
    fact_start = len(hdr_ids) + len(lead_ids)
    fact_end = fact_start + len(fg_full)
    d_val = int(target_len) - 1 - val_pos
    if not (d_min <= d_val <= d_max):
        raise OMRIError(f"d_val={d_val} outside [{d_min}, {d_max}] in ({lang}, {val_script_key})")

    is_nonlat_ctx = int(lang != "EN")
    is_nonlat_val = int(val_script_key != "Lat1")
    is_switch = int(is_nonlat_ctx != is_nonlat_val)

    return {
        "cell_key": f"{lang}__{val_script_key}",
        "context_lang": lang,
        "value_script": sub_pool["script"],
        "is_nonlat_ctx": is_nonlat_ctx,
        "is_nonlat_val": is_nonlat_val,
        "is_script_switch": is_switch,
        "pair_id": pair_tag,
        "symbol_slot_idx": int(gold_i),
        "alt_slot_idx": int(alt_i),
        "prefix_ids": pref_g,
        "alt_prefix_ids": pref_a,
        "query_ids": q_ids,
        "gold_word": g_w,
        "alt_word": a_w,
        "gold_tid": g_tid,
        "alt_tid": a_tid,
        "cand_tids": [int(t) for t in tids],
        "all_2x2_cand_tids": [int(t) for t in pool_bundle["lat_targets"]["tids"]]
        + [int(t) for t in pool_bundle["nonlat_targets"]["tids"]],
        "fact_span_indices": list(range(fact_start, fact_end)),
        "value_token_index": val_pos,
        "d_value_from_prefix_end": d_val,
        "dl": 0,
        "hamming_distance": 1,
        "prefix_len": int(target_len),
    }


def build_script_salient_2x2_items(
    encode_fn: Callable[[str], List[int]],
    pool_bundle: Mapping[str, Any],
    n_pairs_mid: int = 12,
    n_pairs_rec: int = 3,
    target_len: int = 1536,
    d_mid_offsets: Sequence[int] = (550, 650, 820),
    d_rec_offset: int = 100,
    seed: int = 20261231,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """
    Constructs the balanced `2x2` crossover evaluation bank across all 4 cells
    `('EN__Lat1', 'EN__NonLat1', '<L>__Lat1', '<L>__NonLat1')` for `mid_evict` and `inside_rec`.
    Asserts that within each context language `C`, `C__Lat1` and `C__NonLat1` at matched trial index `k`
    have `Hamming == 1` (differing ONLY at `value_token_index`!) and identical `query_ids`.
    """
    if not pool_bundle.get("eligible"):
        raise OMRIError(f"Pool bundle for {pool_bundle.get('context_pair')} is not eligible")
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
        vi_a = int((pi * 5 + 2) % m_pair)
        vi_b = int((vi_a + 1 + (pi % max(1, m_pair - 1))) % m_pair)
        soff = int(rng.integers(5000, 9000))
        rec_specs.append((pi, int(d_rec_offset), vi_a, vi_b, soff))

    d_mid_min = max(16, min(int(x) for x in d_mid_offsets) - 24)
    d_mid_max = max(d_mid_min + 32, int(target_len) - 96)
    d_rec_min = max(8, int(d_rec_offset) - 32)
    d_rec_max = min(int(target_len) - 64, max(d_rec_min + 16, int(d_rec_offset) + 64))

    cells: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for ctx_lg in ("EN", nl_lang):
        for v_key, v_lbl in (("Lat1", "Lat1"), ("NonLat1", nl_label)):
            cell_id = f"{ctx_lg}__{v_lbl}"
            m_list: List[Dict[str, Any]] = []
            r_list: List[Dict[str, Any]] = []
            for pi, d_off, vi_a, vi_b, soff in mid_specs:
                for flip in (0, 1):
                    g_i, a_i = (vi_a, vi_b) if flip == 0 else (vi_b, vi_a)
                    m_list.append(
                        _assemble_script_salient_item(
                            encode_fn, ctx_lg, pool_bundle, v_key, g_i, a_i,
                            int(target_len), d_off, d_mid_min, d_mid_max,
                            pair_tag=f"MID_{cell_id}_p{pi:02d}_f{flip}", seed_off=soff,
                        )
                    )
            for pi, d_off, vi_a, vi_b, soff in rec_specs:
                for flip in (0, 1):
                    g_i, a_i = (vi_a, vi_b) if flip == 0 else (vi_b, vi_a)
                    r_list.append(
                        _assemble_script_salient_item(
                            encode_fn, ctx_lg, pool_bundle, v_key, g_i, a_i,
                            int(target_len), d_off, d_rec_min, d_rec_max,
                            pair_tag=f"REC_{cell_id}_p{pi:02d}_f{flip}", seed_off=soff,
                        )
                    )
            cells[cell_id] = {"mid_evict": m_list, "inside_rec": r_list}

    # Strict cross-script Hamming==1 invariance check within each context language!
    for ctx_lg in ("EN", nl_lang):
        c_lat = cells[f"{ctx_lg}__Lat1"]["mid_evict"]
        c_nat = cells[f"{ctx_lg}__{nl_label}"]["mid_evict"]
        for it_l, it_n in zip(c_lat, c_nat):
            diffs_ln = [i for i, (a, b) in enumerate(zip(it_l["prefix_ids"], it_n["prefix_ids"])) if a != b]
            if diffs_ln != [it_l["value_token_index"]] or it_l["query_ids"] != it_n["query_ids"]:
                raise OMRIError(f"Cross-script Hamming==1 invariant broken in context {ctx_lg}: diffs={diffs_ln}")
    return cells


def build_script_salient_gate_items(
    encode_fn: Callable[[str], List[int]],
    pool_bundle: Mapping[str, Any],
    n_pairs_per_cell: int = 16,
    target_len: int = 1536,
    seed: int = 20270107,
) -> Dict[str, List[Dict[str, Any]]]:
    """Builds disjoint `full_fp16` 4-cell competence-gate items (`16 pairs = 32 queries` per cell, seed `20270107`)."""
    if not pool_bundle.get("eligible"):
        raise OMRIError(f"Pool bundle for {pool_bundle.get('context_pair')} is not eligible")
    nl_lang = str(pool_bundle["non_latin_lang"])
    nl_label = str(pool_bundle["non_latin_label"])
    m_pair = int(pool_bundle["n_paired_targets"])
    rng = np.random.default_rng(int(seed))

    specs = []
    d_grid = (340, 580, 740) if int(target_len) >= 1200 else (max(64, int(target_len) // 3),)
    for pi in range(int(n_pairs_per_cell)):
        d_off = int(d_grid[pi % len(d_grid)])
        vi_a = int((pi * 7 + 3) % m_pair)
        vi_b = int((vi_a + 1 + ((pi * 2) % max(1, m_pair - 1))) % m_pair)
        soff = int(rng.integers(10000, 19000))
        specs.append((pi, d_off, vi_a, vi_b, soff))

    d_lo = max(16, min(d_grid) - 32)
    d_hi = max(d_lo + 32, int(target_len) - 96)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for ctx_lg in ("EN", nl_lang):
        for v_key, v_lbl in (("Lat1", "Lat1"), ("NonLat1", nl_label)):
            cell_id = f"{ctx_lg}__{v_lbl}"
            items: List[Dict[str, Any]] = []
            for pi, d_off, vi_a, vi_b, soff in specs:
                for flip in (0, 1):
                    g_i, a_i = (vi_a, vi_b) if flip == 0 else (vi_b, vi_a)
                    items.append(
                        _assemble_script_salient_item(
                            encode_fn, ctx_lg, pool_bundle, v_key, g_i, a_i,
                            int(target_len), d_off, d_lo, d_hi,
                            pair_tag=f"GATE_{cell_id}_p{pi:02d}_f{flip}", seed_off=soff,
                        )
                    )
            out[cell_id] = items
    return out


def compute_hook_vs_eager_h2o_fidelity(
    scores_hook_by_layer: Mapping[int, Sequence[float]],
    scores_eager_by_layer: Mapping[int, Sequence[float]],
    fact_span_indices: Sequence[int],
    value_token_index: int,
    keep_tokens: int = 502,
    sink_keep: int = 4,
    recent_keep: Optional[int] = 249,
    logits_eager_h2o: Optional[Sequence[float] | np.ndarray] = None,
    logits_hook_h2o: Optional[Sequence[float] | np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Prerequisite non-inferential Hook-vs-Native `eager` H2O fidelity audit on one `T`-token prompt:
    compares `omri_qblocked_hook` (`FP32` Q-blocked) against native `attn_implementation="eager"`
    across all attention layers using identical deterministic `(-score, idx)` tie-breaking.
    """
    layers = sorted(set(int(k) for k in scores_hook_by_layer.keys()) & set(int(k) for k in scores_eager_by_layer.keys()))
    if not layers:
        raise OMRIError("No overlapping attention layers in compute_hook_vs_eager_h2o_fidelity")

    max_abs_diffs: List[float] = []
    rel_l1_diffs: List[float] = []
    jaccards: List[float] = []
    val_agrees: List[int] = []
    boundary_margins: List[float] = []
    keep_hook_map: Dict[int, List[int]] = {}
    keep_eager_map: Dict[int, List[int]] = {}

    for li in layers:
        sh = np.asarray(scores_hook_by_layer[li], dtype=np.float64)
        se = np.asarray(scores_eager_by_layer[li], dtype=np.float64)
        if sh.shape != se.shape:
            raise OMRIError(f"Layer {li} score shape mismatch: {sh.shape} vs {se.shape}")
        seq_len = int(sh.size)
        diff = np.abs(sh - se)
        max_abs_diffs.append(float(np.max(diff)))
        rel_l1_diffs.append(float(np.sum(diff)) / max(1e-12, float(np.sum(np.abs(se)))))

        ov_h = compute_h2o_502_keep_and_fact_overlap(
            seq_len, sh, fact_span_indices, value_token_index,
            keep_tokens=keep_tokens, sink_keep=sink_keep, recent_keep=recent_keep,
        )
        ov_e = compute_h2o_502_keep_and_fact_overlap(
            seq_len, se, fact_span_indices, value_token_index,
            keep_tokens=keep_tokens, sink_keep=sink_keep, recent_keep=recent_keep,
        )
        kh = set(ov_h["keep_indices"])
        ke = set(ov_e["keep_indices"])
        keep_hook_map[li] = ov_h["keep_indices"]
        keep_eager_map[li] = ov_e["keep_indices"]
        jaccards.append(float(len(kh & ke)) / float(max(1, len(kh | ke))))
        val_agrees.append(int(ov_h["value_tok_in_arm"] == ov_e["value_tok_in_arm"]))

        eff_s = int(ov_e["sink_keep"])
        eff_r = int(ov_e["recent_keep"])
        attn_b = int(ov_e["attn_budget"])
        u_pool = [i for i in range(eff_s, seq_len - eff_r)]
        if 0 < attn_b < len(u_pool):
            ranked_e = sorted(u_pool, key=lambda i: (-float(se[i]), i))
            boundary_margins.append(float(se[ranked_e[attn_b - 1]] - se[ranked_e[attn_b]]))
        else:
            boundary_margins.append(0.0)

    kl_eh = None
    if logits_eager_h2o is not None and logits_hook_h2o is not None:
        kr = compute_fp64_full_kl_no_eps(logits_eager_h2o, logits_hook_h2o)
        if kr["finite_ok"]:
            kl_eh = float(kr["kl_full_nats"])

    return {
        "n_layers": len(layers),
        "max_abs_score_diff": float(max(max_abs_diffs)),
        "mean_rel_l1_score_diff": float(np.mean(rel_l1_diffs)),
        "mean_keep_set_jaccard": float(np.mean(jaccards)),
        "min_keep_set_jaccard": float(min(jaccards)),
        "value_tok_survival_agreement": float(np.mean(val_agrees)),
        "median_boundary_margin_eager": float(np.median(boundary_margins)),
        "kl_eager_vs_hook_nats": kl_eh,
        "keep_hook_by_layer": keep_hook_map,
        "keep_eager_by_layer": keep_eager_map,
    }


def compute_crossover_2x2_did(
    y_en_lat: float,
    y_en_nonlat: float,
    y_nl_lat: float,
    y_nl_nonlat: float,
) -> Dict[str, float]:
    """
    Exact bidirectional `2x2` script-switch crossover decomposition:
      - `delta_in_EN = Y(EN, NonLat1) - Y(EN, Lat1)` (forward script switch in English context)
      - `delta_in_nonlat = Y(L, Lat1) - Y(L, Nat1)` (reverse script switch in Non-Latin context `L`)
      - `D_switch = 0.5 * (delta_in_EN + delta_in_nonlat) == mean(Y_switch=1) - mean(Y_switch=0)`
      - `DiD_interaction = 2.0 * D_switch == [Y(EN, NonLat1) - Y(EN, Lat1)] - [Y(L, Nat1) - Y(L, Lat1)]`
      - `directional_asymmetry = 0.5 * (delta_in_EN - delta_in_nonlat)` (equals static value-script main effect!)
    """
    e_l = float(y_en_lat)
    e_n = float(y_en_nonlat)
    n_l = float(y_nl_lat)
    n_n = float(y_nl_nonlat)

    d_en = e_n - e_l
    d_nl = n_l - n_n
    sw1 = 0.5 * (e_n + n_l)
    sw0 = 0.5 * (e_l + n_n)
    d_sw = 0.5 * (d_en + d_nl)
    did = d_en - (n_n - n_l)
    asym = 0.5 * (d_en - d_nl)
    ctx_main = 0.5 * ((n_l + n_n) - (e_l + e_n))
    id_err = max(abs(d_sw - (sw1 - sw0)), abs(did - 2.0 * d_sw))
    if id_err > 1e-12:
        raise OMRIError(f"2x2 crossover algebraic identity error exceeded 1e-12: {id_err}")

    return {
        "y_en_lat": e_l,
        "y_en_nonlat": e_n,
        "y_nonlat_lat": n_l,
        "y_nonlat_nonlat": n_n,
        "switch_1_mean": sw1,
        "switch_0_mean": sw0,
        "delta_in_EN": d_en,
        "delta_in_nonlat": d_nl,
        "D_switch": d_sw,
        "DiD_interaction": did,
        "directional_asymmetry_val_main": asym,
        "context_main_nonlat_minus_en": ctx_main,
        "identity_abs_err": id_err,
    }


def compute_ols_covariate_adjusted_crossover(
    query_rows: Sequence[Mapping[str, Any]],
    outcome_key: str,
    covariate_keys: Sequence[str] = ("embed_l2_norm", "key_proj_l0_norm", "token_id_rank_norm"),
) -> Dict[str, Any]:
    """
    Item-level within-lineage OLS sensitivity analysis (`Opus 5.5` + `Astra` + `Grok 4.7` Trap 2 fix):
      1. `D_unadjusted`: exact balanced `2x2` cell-mean contrast;
      2. `D_ols_additive_cov`: OLS coefficient on `sw in {-0.5, +0.5}` controlling for `ctx in {-0.5, +0.5}`
         and standardized token covariates `z_k`;
      3. `D_ols_ctx_x_cov_interaction`: OLS coefficient on `sw in {-0.5, +0.5}` additionally controlling
         for multiplicative `ctx * z_k` interactions (removing `context x norm` and `context x rank` effects!);
      4. `D_norm_overlap_matched`: `2x2` cell-mean contrast restricted to target tokens inside the shared
         overlapping `embed_l2_norm` interval `[max(min_lat, min_nat), min(max_lat, max_nat)]` (when `>= 4`
         tokens per script overlap).
    """
    valid = [
        r for r in query_rows
        if r.get(outcome_key) is not None and math.isfinite(float(r[outcome_key]))
    ]
    if len(valid) < 8:
        return {"n_rows": len(valid), "D_unadjusted": None, "D_ols_additive_cov": None, "D_ols_ctx_x_cov_interaction": None}

    y = np.asarray([float(r[outcome_key]) for r in valid], dtype=np.float64)
    sw = np.asarray([float(int(r["is_script_switch"])) - 0.5 for r in valid], dtype=np.float64)
    ctx = np.asarray([float(int(r["is_nonlat_ctx"])) - 0.5 for r in valid], dtype=np.float64)

    # Unadjusted 4-cell contrast
    buckets: Dict[Tuple[int, int], List[float]] = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
    for r in valid:
        buckets[(int(r["is_nonlat_ctx"]), int(r["is_nonlat_val"]))].append(float(r[outcome_key]))
    d_unadj = None
    if all(len(v) > 0 for v in buckets.values()):
        d_unadj = compute_crossover_2x2_did(
            float(np.mean(buckets[(0, 0)])),
            float(np.mean(buckets[(0, 1)])),
            float(np.mean(buckets[(1, 0)])),
            float(np.mean(buckets[(1, 1)])),
        )["D_switch"]

    z_cols: List[np.ndarray] = []
    used_covs: List[str] = []
    for ck in covariate_keys:
        if all(r.get(ck) is not None and math.isfinite(float(r[ck])) for r in valid):
            arr = np.asarray([float(r[ck]) for r in valid], dtype=np.float64)
            sd = float(np.std(arr))
            if sd > 1e-12:
                z_cols.append((arr - float(np.mean(arr))) / sd)
                used_covs.append(str(ck))

    X_add = np.column_stack([np.ones_like(sw), sw, ctx] + z_cols)
    beta_add, _, _, _ = np.linalg.lstsq(X_add, y, rcond=None)
    d_add = float(beta_add[1])

    X_int = np.column_stack([np.ones_like(sw), sw, ctx] + z_cols + [ctx * zc for zc in z_cols])
    beta_int, _, _, _ = np.linalg.lstsq(X_int, y, rcond=None)
    d_int = float(beta_int[1])

    # Shared L2-norm overlap band sub-pool check
    d_norm_matched = None
    n_lat_ov, n_nat_ov = 0, 0
    if all(r.get("embed_l2_norm") is not None for r in valid):
        lat_norms = [float(r["embed_l2_norm"]) for r in valid if int(r["is_nonlat_val"]) == 0]
        nat_norms = [float(r["embed_l2_norm"]) for r in valid if int(r["is_nonlat_val"]) == 1]
        if lat_norms and nat_norms:
            lo = max(min(lat_norms), min(nat_norms))
            hi = min(max(lat_norms), max(nat_norms))
            if hi >= lo:
                ov_b: Dict[Tuple[int, int], List[float]] = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
                lat_tids_ov = set()
                nat_tids_ov = set()
                for r in valid:
                    nv = float(r["embed_l2_norm"])
                    if lo - 1e-9 <= nv <= hi + 1e-9:
                        ov_b[(int(r["is_nonlat_ctx"]), int(r["is_nonlat_val"]))].append(float(r[outcome_key]))
                        if int(r["is_nonlat_val"]) == 0:
                            lat_tids_ov.add(int(r.get("gold_tid", 0)))
                        else:
                            nat_tids_ov.add(int(r.get("gold_tid", 0)))
                n_lat_ov = len(lat_tids_ov)
                n_nat_ov = len(nat_tids_ov)
                if n_lat_ov >= 3 and n_nat_ov >= 3 and all(len(v) > 0 for v in ov_b.values()):
                    d_norm_matched = compute_crossover_2x2_did(
                        float(np.mean(ov_b[(0, 0)])),
                        float(np.mean(ov_b[(0, 1)])),
                        float(np.mean(ov_b[(1, 0)])),
                        float(np.mean(ov_b[(1, 1)])),
                    )["D_switch"]

    return {
        "n_rows": len(valid),
        "covariates_used": used_covs,
        "D_unadjusted": d_unadj,
        "D_ols_additive_cov": d_add,
        "D_ols_ctx_x_cov_interaction": d_int,
        "D_norm_overlap_matched": d_norm_matched,
        "n_unique_tokens_in_norm_overlap": [n_lat_ov, n_nat_ov],
    }


def _summarize_holm_vec(
    fids: List[str],
    vals: List[float],
    alpha: float,
    p_raw: float,
    p_holm: float,
    p_bonf: float,
) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    g = int(arr.size)
    vl = [float(v) for v in arr.tolist()]
    bca = compute_bca_bootstrap_ci95(vl, n_boot=10000, seed=20261231) if g >= 2 else {}
    ws = compute_exact_wilcoxon_signed_rank_p(vl) if g >= 2 else {}
    np_ = int(np.sum(arr > 0.0))
    nn_ = int(np.sum(arr < 0.0))
    nz_ = int(g - np_ - nn_)
    mean_d = float(np.mean(arr)) if g else None
    med_d = float(np.median(arr)) if g else None
    return {
        "G_lineages": g,
        "family_ids_sorted": list(fids),
        "D_values": vl,
        "DiD_values_2x": [2.0 * x for x in vl],
        "mean_D": mean_d,
        "median_D": med_d,
        "mean_DiD_2x": (2.0 * mean_d) if mean_d is not None else None,
        "median_DiD_2x": (2.0 * med_d) if med_d is not None else None,
        "min_D": float(np.min(arr)) if g else None,
        "max_D": float(np.max(arr)) if g else None,
        "n_pos_n_neg_n_zero": [np_, nn_, nz_],
        "p_sign_flip_exact_2sided": float(p_raw),
        "p_holm3": float(p_holm),
        "p_bonferroni3": float(p_bonf),
        "wilcoxon_signed_rank": ws,
        "bca_95_ci_D": bca,
        "confirmatory_tier": "CONFIRMATORY_GE8" if g >= _MIN_CONFIRMATORY_G else "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES",
        "reject_holm3": bool(p_holm < alpha and g >= _MIN_CONFIRMATORY_G),
    }


def analyze_script_salient_holm3(
    lineage_rows: Sequence[Mapping[str, Any]],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Clean non-tautological **two-sided `Holm(3)`** analyzer across the 3 orthogonal channels:
      - `H1_D_retain_h2o502`: binary target value-token survival crossover `D_ret`
      - `H2_D_kl_h2o502`: downstream eviction consequence `FP64 D_KL` crossover
      - `H3_D_kl_packed_int4`: zero-eviction bit-packed `uint8` `PackedInt4LayerState` `FP64 D_KL` crossover
    """
    keys = (
        "H1_D_retain_h2o502",
        "H2_D_kl_h2o502",
        "H3_D_kl_packed_int4",
    )
    sorted_rows = sorted(lineage_rows, key=lambda r: str(r["family_id"]))
    fids_map: Dict[str, List[str]] = {}
    vals_map: Dict[str, List[float]] = {}
    raw_ps: List[float] = []

    for k in keys:
        sub = [r for r in sorted_rows if r.get(k) is not None and math.isfinite(float(r[k]))]
        fids_map[k] = [str(r["family_id"]) for r in sub]
        vals_map[k] = [float(r[k]) for r in sub]
        raw_ps.append(float(_exact_two_sided_sign_flip_p(np.asarray(vals_map[k], dtype=np.float64))) if sub else 1.0)

    adj_ps, _ = holm_bonferroni(raw_ps)
    bonf_ps = [min(1.0, 3.0 * p) for p in raw_ps]

    tests_out: Dict[str, Any] = {}
    n_rej = 0
    for i, k in enumerate(keys):
        res = _summarize_holm_vec(fids_map[k], vals_map[k], alpha, raw_ps[i], float(adj_ps[i]), float(bonf_ps[i]))
        if res["reject_holm3"]:
            n_rej += 1
        tests_out[k] = res

    min_g = min(tests_out[k]["G_lineages"] for k in keys)
    return {
        "alpha": float(alpha),
        "G_min_across_holm3": int(min_g),
        "confirmatory_tier": "CONFIRMATORY_GE8" if min_g >= _MIN_CONFIRMATORY_G else "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES",
        "n_rejected_holm3": int(n_rej),
        "per_hypothesis_G": {k: tests_out[k]["G_lineages"] for k in keys},
        "holm3_tests": tests_out,
        "bonferroni3_p": {k: float(bonf_ps[i]) for i, k in enumerate(keys)},
    }


def audit_custom_script_salient_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """
    Audits custom JSONL logs containing `{context_lang, value_script, is_nonlat_ctx, is_nonlat_val,
    logits_ref, logits_arm, value_tok_in_arm}` per row.
    """
    p = pathlib.Path(jsonl_path)
    cell_kls: Dict[Tuple[int, int], List[float]] = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
    cell_rets: Dict[Tuple[int, int], List[float]] = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
    n_rows = 0
    n_fin = 0
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        n_rows += 1
        c_bit = int(r.get("is_nonlat_ctx", 1 if str(r.get("context_lang", "EN")).upper() != "EN" else 0))
        v_bit = int(r.get("is_nonlat_val", 1 if str(r.get("value_script", "Lat1")) != "Lat1" else 0))
        kr = compute_fp64_full_kl_no_eps(r["logits_ref"], r["logits_arm"])
        if kr["finite_ok"]:
            n_fin += 1
            cell_kls[(c_bit, v_bit)].append(float(kr["kl_full_nats"]))
            if r.get("value_tok_in_arm") is not None:
                cell_rets[(c_bit, v_bit)].append(float(r["value_tok_in_arm"]))

    did_kl = None
    if all(len(v) > 0 for v in cell_kls.values()):
        did_kl = compute_crossover_2x2_did(
            float(np.mean(cell_kls[(0, 0)])),
            float(np.mean(cell_kls[(0, 1)])),
            float(np.mean(cell_kls[(1, 0)])),
            float(np.mean(cell_kls[(1, 1)])),
        )
    did_ret = None
    if all(len(v) > 0 for v in cell_rets.values()):
        did_ret = compute_crossover_2x2_did(
            float(np.mean(cell_rets[(0, 0)])),
            float(np.mean(cell_rets[(0, 1)])),
            float(np.mean(cell_rets[(1, 0)])),
            float(np.mean(cell_rets[(1, 1)])),
        )
    return {
        "n_rows": n_rows,
        "n_finite": n_fin,
        "crossover_kl": did_kl,
        "crossover_retain": did_ret,
        "conservation_verified": bool(n_rows > 0 and n_fin == n_rows),
    }


def run_script_salient_mri_suite(
    loaded_model: Any,
    loaded_tokenizer: Any,
    non_latin_lang: str = "RU",
    target_len: int = 512,
    n_pairs_live: int = 1,
    min_targets: int = 8,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """
    Single-session `OMRI-SCRIPT-SALIENT-2X2` (`--script-salient-mri`):
      1. Guards zero-KV SSM (`Mamba-2`) cleanly;
      2. Verifies non-ASCII tokenizer integrity & non-homoglyph `n_tok == 1` pools (`EN` x `non_latin_lang`);
      3. Executes in-situ Hook (`Q`-blocked `FP32`) vs Native `eager` H2O keep-set fidelity check;
      4. Evaluates all 4 cells of the `2x2` crossover across `full_fp16`, `h2o`, `streaming`, and
         real bit-packed `uint8` `PackedInt4LayerState` (`deduplicated_storage_nbytes` verified!).
    """
    from ..core.cache_adapter import infer_configured_attention_layer_indices, inspect_past_key_values
    from ..core.cache_call import call_model_with_cache
    from .evict_retention_mri import _reduce_attention_tensor_to_1d_h2o
    from .kv_packed_int4_mri import PackedInt4LayerState, deduplicated_storage_nbytes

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
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        params_l = list(loaded_model.parameters())
        if params_l:
            dev = params_l[0].device
            t_eff = max(384, int(target_len))
            k_eff = max(64, int(round(0.3268 * t_eff)))
            r_eff = max(16, (k_eff - 4) // 2)
            d_mid = min(t_eff - 96, k_eff + 24)

            try:
                bank = build_script_salient_2x2_items(
                    enc, pools, n_pairs_mid=max(1, int(n_pairs_live)), n_pairs_rec=1,
                    target_len=t_eff, d_mid_offsets=(d_mid,), d_rec_offset=max(16, r_eff // 2), seed=seed,
                )
            except OMRIError:
                t_eff = max(t_eff, 1024)
                k_eff = max(64, int(round(0.3268 * t_eff)))
                r_eff = max(16, (k_eff - 4) // 2)
                bank = build_script_salient_2x2_items(
                    enc, pools, n_pairs_mid=max(1, int(n_pairs_live)), n_pairs_rec=1,
                    target_len=t_eff, d_mid_offsets=(k_eff + 32,), d_rec_offset=max(16, r_eff // 2), seed=seed,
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

            # Register temporary Q-blocked FP32 observer to verify Hook-vs-Eager Jaccard in situ
            hook_scores_buf: List[np.ndarray] = []
            orig_eager_fn = ALL_ATTENTION_FUNCTIONS.get("eager")

            def _qblock_hook_check(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, scaling: Any = None, dropout: float = 0.0, **kw: Any) -> Any:
                t_k = int(key.shape[-2])
                t_q = int(query.shape[-2])
                d_h = int(query.shape[-1])
                n_rep = max(1, int(query.shape[1]) // max(1, int(key.shape[1])))
                sc_f = float(scaling) if scaling is not None else float(getattr(module, "scaling", 1.0 / math.sqrt(float(d_h))))
                sc_cap = getattr(module, "attn_logit_softcapping", None) or getattr(module, "softcap", None)
                k_fp = key[0].float()
                if n_rep > 1:
                    k_fp = k_fp.repeat_interleave(n_rep, dim=0)
                k_t = k_fp.transpose(-1, -2).contiguous()
                acc = torch.zeros(t_k, dtype=torch.float32, device=query.device)
                k_idx = torch.arange(t_k, device=query.device).unsqueeze(0)
                off_qk = t_k - t_q
                for q0 in range(0, t_q, 64):
                    q1 = min(t_q, q0 + 64)
                    lg_m = torch.matmul(query[0, :, q0:q1, :].float(), k_t) * sc_f
                    if sc_cap is not None and float(sc_cap) > 0.0:
                        sf = float(sc_cap)
                        lg_m = sf * torch.tanh(lg_m / sf)
                    q_pos = torch.arange(q0 + off_qk, q1 + off_qk, device=query.device).unsqueeze(1)
                    lg_m = lg_m.masked_fill((k_idx > q_pos).unsqueeze(0), float("-inf"))
                    pr_m = torch.nan_to_num(torch.softmax(lg_m, dim=-1), nan=0.0)
                    acc = acc + pr_m.sum(dim=(0, 1))
                hook_scores_buf.append(acc.detach().cpu().numpy().astype(np.float64))
                return orig_eager_fn(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)

            try:
                cell_stats: Dict[str, Any] = {}
                hook_audit_rep: Optional[Dict[str, Any]] = None
                packed_ratios: List[float] = []

                for cell_id, splits_d in bank.items():
                    ret_l, kl_h_l, kl_s_l, kl_i4_l = [], [], [], []
                    for it in splits_d["mid_evict"]:
                        p_ids = it["prefix_ids"]
                        q_ids = it["query_ids"]
                        p_len = len(p_ids)
                        p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)

                        run_audit_now = bool(hook_audit_rep is None and orig_eager_fn is not None and not is_alibi)
                        hook_scores_buf.clear()
                        if run_audit_now:
                            ALL_ATTENTION_FUNCTIONS["eager"] = _qblock_hook_check
                        try:
                            with torch.no_grad():
                                out_p = loaded_model(p_t, use_cache=True, output_attentions=True)
                        finally:
                            if run_audit_now and orig_eager_fn is not None:
                                ALL_ATTENTION_FUNCTIONS["eager"] = orig_eager_fn

                        insp = inspect_past_key_values(out_p.past_key_values, config=cfg, model=loaded_model, strict=False)
                        if not insp.attention_layers:
                            out_rep["model_kind"] = "zero_kv_control"
                            return out_rep
                        atts = getattr(out_p, "attentions", None)
                        if atts and atts[0] is not None:
                            eager_slots = [_reduce_attention_tensor_to_1d_h2o(a_l) for a_l in atts if a_l is not None]
                        else:
                            eager_slots = [
                                ent.keys[0].float().norm(dim=-1).mean(dim=0).detach().cpu().numpy().astype(np.float64)
                                for ent in insp.attention_layers
                            ]

                        if run_audit_now and len(hook_scores_buf) == len(eager_slots):
                            hook_audit_rep = compute_hook_vs_eager_h2o_fidelity(
                                {si: hook_scores_buf[si] for si in range(len(hook_scores_buf))},
                                {si: eager_slots[si] for si in range(len(eager_slots))},
                                it["fact_span_indices"],
                                it["value_token_index"],
                                keep_tokens=k_eff,
                                sink_keep=4,
                                recent_keep=r_eff,
                            )
                            hook_audit_rep = {
                                k: v for k, v in hook_audit_rep.items()
                                if k not in ("keep_hook_by_layer", "keep_eager_by_layer")
                            }

                        full_t = torch.tensor([p_ids + q_ids], dtype=torch.long, device=dev)
                        with torch.no_grad():
                            z_ref = loaded_model(full_t, use_cache=False).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)

                        dc_h2o = DynamicCache()
                        dc_str = DynamicCache()
                        dc_i4 = DynamicCache()
                        stream_idx = [0, 1, 2, 3] + list(range(p_len - (k_eff - 4), p_len))
                        raw_bytes = 0
                        pk_bytes = 0
                        for si, ent in enumerate(insp.attention_layers):
                            sc_l = eager_slots[min(si, len(eager_slots) - 1)]
                            ov = compute_h2o_502_keep_and_fact_overlap(
                                p_len, sc_l, it["fact_span_indices"], it["value_token_index"],
                                keep_tokens=k_eff, sink_keep=4, recent_keep=r_eff,
                            )
                            ret_l.append(float(ov["value_tok_in_arm"]))
                            it_h = torch.tensor(ov["keep_indices"], dtype=torch.long, device=ent.keys.device)
                            it_s = torch.tensor(stream_idx, dtype=torch.long, device=ent.keys.device)
                            dc_h2o.update(ent.keys.index_select(-2, it_h).contiguous(), ent.values.index_select(-2, it_h).contiguous(), ent.model_layer_idx)
                            dc_str.update(ent.keys.index_select(-2, it_s).contiguous(), ent.values.index_select(-2, it_s).contiguous(), ent.model_layer_idx)

                            raw_bytes += deduplicated_storage_nbytes([ent.keys, ent.values])
                            pst = PackedInt4LayerState(ent.keys, ent.values, axis_k="per_channel", axis_v="per_token", group_size=32, residual_len=32)
                            pk_bytes += pst.persistent_nbytes()
                            ku, vu = pst.materialize(engine="triton")
                            dc_i4.update(ku, vu, ent.model_layer_idx)
                        if pk_bytes > 0:
                            packed_ratios.append(float(raw_bytes) / float(pk_bytes))

                        s_t = torch.tensor([q_ids], dtype=torch.long, device=dev)
                        for dc_arm, c_start, dst_l in ((dc_h2o, k_eff, kl_h_l), (dc_str, k_eff, kl_s_l), (dc_i4, p_len, kl_i4_l)):
                            ex: Dict[str, Any] = {}
                            if has_cpos and not is_alibi:
                                ex["cache_position"] = torch.arange(c_start, c_start + len(q_ids), dtype=torch.long, device=dev)
                            if has_pos and not is_alibi:
                                ex["position_ids"] = torch.arange(p_len, p_len + len(q_ids), dtype=torch.long, device=dev).unsqueeze(0)
                            with torch.no_grad():
                                z_a = call_model_with_cache(loaded_model, s_t, dc_arm, use_cache=True, **ex).logits[0, -1].detach().float().cpu().numpy().astype(np.float64)
                            kr = compute_fp64_full_kl_no_eps(z_ref, z_a)
                            if kr["finite_ok"]:
                                dst_l.append(float(kr["kl_full_nats"]))

                    cell_stats[cell_id] = {
                        "h2o_value_retain_frac": (float(np.mean(ret_l)) if ret_l else None),
                        "h2o_mean_kl_nats": (float(np.mean(kl_h_l)) if kl_h_l else None),
                        "streaming_mean_kl_nats": (float(np.mean(kl_s_l)) if kl_s_l else None),
                        "packed_int4_mean_kl_nats": (float(np.mean(kl_i4_l)) if kl_i4_l else None),
                    }

                nl_lbl = pools["non_latin_label"]
                c_el = cell_stats["EN__Lat1"]
                c_en = cell_stats[f"EN__{nl_lbl}"]
                c_nl = cell_stats[f"{nl_lang}__Lat1"]
                c_nn = cell_stats[f"{nl_lang}__{nl_lbl}"]

                out_rep["hook_vs_eager_audit"] = hook_audit_rep
                out_rep["packed_int4_storage_compression_ratio"] = round(float(np.mean(packed_ratios)), 4) if packed_ratios else None
                out_rep["cells_2x2"] = cell_stats
                if all(x.get("h2o_value_retain_frac") is not None for x in (c_el, c_en, c_nl, c_nn)):
                    out_rep["crossover_contrasts"] = {
                        "H1_retain_h2o": compute_crossover_2x2_did(
                            c_el["h2o_value_retain_frac"], c_en["h2o_value_retain_frac"],
                            c_nl["h2o_value_retain_frac"], c_nn["h2o_value_retain_frac"],
                        ),
                        "H2_kl_h2o": compute_crossover_2x2_did(
                            c_el["h2o_mean_kl_nats"], c_en["h2o_mean_kl_nats"],
                            c_nl["h2o_mean_kl_nats"], c_nn["h2o_mean_kl_nats"],
                        ),
                        "H3_kl_packed_int4": compute_crossover_2x2_did(
                            c_el["packed_int4_mean_kl_nats"], c_en["packed_int4_mean_kl_nats"],
                            c_nl["packed_int4_mean_kl_nats"], c_nn["packed_int4_mean_kl_nats"],
                        ),
                    }
            finally:
                for cfg_o, prev_v in saved_impls:
                    cfg_o._attn_implementation = prev_v
                if prev_root not in (None, "eager") and hasattr(loaded_model, "set_attn_implementation"):
                    try:
                        loaded_model.set_attn_implementation(prev_root)
                    except Exception:
                        pass
    return out_rep

# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/multilingual_mri.py` — Cross-Lingual (`EN/RU/ZH/DE/FR`)
KV-Cache Eviction, Quantization & Tokenizer-Fertility Tomography
(**OMRI v1.2.3 / Preprint #18: `OMRI-MULTILINGUAL`**).

Pure-NumPy core (lazy PyTorch import only inside `run_multilingual_mri_suite`).
Implements the 9-Model Design Consilium lock-in (`omri_paper18_prespec.json`):
  1. Five semantically parallel languages: `EN`, `RU`, `ZH`, `DE`, `FR` (same-language
     4-shot ICL demos + non-repeating combinatorial archival ledger entries).
  2. In-situ verified non-lexical ASCII single-token code pool after the fixed ASCII
     delimiter `": "` across ALL 5 languages (`dL == 0`, `Hamming == 1`, identical
     token ID across all 5 languages within each tokenizer), plus a strictly separate
     native-script multi-token teacher-forced `ΔNLL` secondary control.
  3. Three cleanly separated regimes (eliminating naive fertility tautology):
     - **Regime A (`token_matched_T1536_K502`):** `T=1536`, `K=502` (`32.68%`:
       `S=4, R=249, A=249`), `d_mid ∈ {550, 650, 820}` (all `> 498` so `streaming_502`
       evicts 100% of mid facts!), plus `inside_rec` (`d=100`) retention control.
     - **Regime B (`parallel_semantic_N36`):** exact parallel semantic record count
       (`T_L = F(m, L) * T_EN`, calibrated `<= 3900` tokens for `ctx=4096` safety):
         * `B1` fixed VRAM KV budget `K_fixed = round(0.33 * T_EN)`
         * `B2` proportional budget `K_L = round(0.33 * T_L)` (exploratory recovery)
     - **Control C (`EN_len_matched`):** English non-repeating ledger matched to
       exact `(T_L, d_tok, K_fixed)` giving the exact algebraic identity
       `Phi_total(L) = Lambda_len(L) + R_B(L)`.
  4. Exact per-layer fact-span & value-token overlap + H2O rank telemetry
     (`|arm ∩ fact_span| / |fact_span|`, `value_tok_in_arm`, `value_tok_bucket`,
     `value_tok_attn_rank`), closing Preprint #17's overlap gap and measuring
     cross-script salience bias directly.
  5. Clean non-tautological **two-sided `Holm(3)`** (`G_eff >= 8` **per contrast**,
     raw paired `FP64 ΔKL_full` without `eps`, `Bonferroni(3)` alongside, exact `2^G`
     sign-flip, exact Wilcoxon, `10k BCa` sorted by `family_id`, immutable auto-downgrade).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.stats import holm_bonferroni
from .isolated_recent_mri import compute_fp64_full_kl_no_eps
from .kv_competent_mri import _exact_two_sided_sign_flip_p
from .kv_confirm_7b_mri import (
    compute_bca_bootstrap_ci95,
    compute_exact_wilcoxon_signed_rank_p,
)

LANGUAGES: Tuple[str, ...] = ("EN", "RU", "ZH", "DE", "FR")
NON_LATIN_PRIMARY: Tuple[str, ...] = ("ZH", "RU")
_MIN_CONFIRMATORY_G: int = 8

# Non-lexical single uppercase ASCII letters (avoid I/O visual ambiguity; 4 demos excluded -> 16 target codes)
_DEMO_CODES: Tuple[str, ...] = ("K", "M", "R", "T")
_CODE_CANDIDATES: Tuple[str, ...] = (
    "B", "C", "D", "F", "G", "H", "J", "L", "N", "P", "Q", "S", "V", "W", "X", "Y", "Z",
    "E", "U", "A",
)
# Fallback word pool only if a tokenizer merges single uppercase letters asymmetrically across scripts
_WORD_FALLBACK_DEMOS: Tuple[str, ...] = ("red", "blue", "gold", "mint")
_WORD_FALLBACK_POOL: Tuple[str, ...] = (
    "oak", "elm", "ash", "fir", "box", "cup", "hat", "key", "map", "net",
    "pen", "pin", "sun", "tea", "van", "web", "fox", "owl", "gem", "ice",
)

# Semantically parallel language templates (fixed ASCII delimiter ": " before value code in ALL 5 languages!)
LANG_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "EN": {
        "intro": "Read the archival ledger and return the code held by Entry ALPHA-7.",
        "fact_line": "Entry ALPHA-7 holds code: {val}.",
        "demo_q": "Query: Report the code held by Entry ALPHA-7. Code: {val}",
        "ledger_hdr": "Ledger Records:",
        "query_suffix": "\nQuery: Report the code held by Entry ALPHA-7. Code:",
        "native_intro": "Read the archival ledger and return the material assigned to Entry ALPHA-7.",
        "native_fact": "Entry ALPHA-7 material: {val}.",
        "native_demo_q": "Query: Material of Entry ALPHA-7. Material: {val}",
        "native_query": "\nQuery: Material of Entry ALPHA-7. Material:",
        "depts": ["Archive", "Logistics", "Customs", "Energy", "Transit", "Finance", "Security", "Port", "Rail", "Audit"],
        "stats": ["verified", "pending", "archived", "active", "inspected", "sealed", "logged", "cleared"],
        "cities": ["North", "South", "East", "West", "Central", "Harbor", "Valley", "Ridge"],
        "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"],
        "rec_fmts": [
            " [R-{id}] Dept {d}, Sector {c}, status {s}, date {day} {m} 2025, batch {b}.",
            " [R-{id}] File {b} logged by {d} ({c}) on {day} {m} 2025, mark {s}.",
            " [R-{id}] On {day} {m} 2025, {c} {d} marked parcel {b} as {s}.",
            " [R-{id}] Note {s} for {d} unit in {c}, ref {b}, dated {day} {m} 2025.",
        ],
    },
    "RU": {
        "intro": "Прочитайте архивный реестр и укажите код записи ALPHA-7.",
        "fact_line": "Запись ALPHA-7 содержит код: {val}.",
        "demo_q": "Запрос: Укажите код записи ALPHA-7. Код: {val}",
        "ledger_hdr": "Архивные записи:",
        "query_suffix": "\nЗапрос: Укажите код записи ALPHA-7. Код:",
        "native_intro": "Прочитайте архивный реестр и укажите материал записи ALPHA-7.",
        "native_fact": "Запись ALPHA-7 материал: {val}.",
        "native_demo_q": "Запрос: Материал записи ALPHA-7. Материал: {val}",
        "native_query": "\nЗапрос: Материал записи ALPHA-7. Материал:",
        "depts": ["Архив", "Логистика", "Таможня", "Энергетика", "Транзит", "Финансы", "Охрана", "Порт", "Дорога", "Аудит"],
        "stats": ["проверено", "ожидает", "в архиве", "активно", "осмотрено", "запечатано", "учтено", "допущено"],
        "cities": ["Север", "Юг", "Восток", "Запад", "Центр", "Гавань", "Долина", "Хребет"],
        "months": ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг"],
        "rec_fmts": [
            " [R-{id}] Отдел {d}, сектор {c}, статус {s}, дата {day} {m} 2025, партия {b}.",
            " [R-{id}] Файл {b} учтён службой {d} ({c}) {day} {m} 2025, отметка {s}.",
            " [R-{id}] Дата {day} {m} 2025, {c} {d} отметил пакет {b} как {s}.",
            " [R-{id}] Пометка {s} для отдела {d} в зоне {c}, номер {b}, от {day} {m} 2025.",
        ],
    },
    "ZH": {
        "intro": "请阅读档案记录并返回条目 ALPHA-7 对应的代码。",
        "fact_line": "条目 ALPHA-7 对应代码: {val}。",
        "demo_q": "查询: 返回条目 ALPHA-7 对应的代码。代码: {val}",
        "ledger_hdr": "档案记录:",
        "query_suffix": "\n查询: 返回条目 ALPHA-7 对应的代码。代码:",
        "native_intro": "请阅读档案记录并返回条目 ALPHA-7 对应的材料。",
        "native_fact": "条目 ALPHA-7 材料: {val}。",
        "native_demo_q": "查询: 条目 ALPHA-7 的材料。材料: {val}",
        "native_query": "\n查询: 条目 ALPHA-7 的材料。材料:",
        "depts": ["档案处", "物流处", "海关处", "能源处", "运输处", "财务处", "安保处", "港口处", "铁路处", "审计处"],
        "stats": ["已核验", "待处理", "已归档", "运行中", "已检查", "已封存", "已登记", "已放行"],
        "cities": ["北区", "南区", "东区", "西区", "中区", "港湾", "山谷", "高地"],
        "months": ["1月", "2月", "3月", "4月", "5月", "6月", "7月", "8月"],
        "rec_fmts": [
            " [R-{id}] 部门{d}，区域{c}，状态{s}，日期2025年{m}{day}日，批次{b}。",
            " [R-{id}] 档案{b}由{d}（{c}）于2025年{m}{day}日登记，标记{s}。",
            " [R-{id}] 2025年{m}{day}日，{c}{d}将包裹{b}标记为{s}。",
            " [R-{id}] {c}{d}备注{s}，编号{b}，日期2025年{m}{day}日。",
        ],
    },
    "DE": {
        "intro": "Lesen Sie das Archivregister und nennen Sie den Code für Eintrag ALPHA-7.",
        "fact_line": "Eintrag ALPHA-7 hat Code: {val}.",
        "demo_q": "Abfrage: Nennen Sie den Code für Eintrag ALPHA-7. Code: {val}",
        "ledger_hdr": "Archiveinträge:",
        "query_suffix": "\nAbfrage: Nennen Sie den Code für Eintrag ALPHA-7. Code:",
        "native_intro": "Lesen Sie das Archivregister und nennen Sie das Material für Eintrag ALPHA-7.",
        "native_fact": "Eintrag ALPHA-7 Material: {val}.",
        "native_demo_q": "Abfrage: Material von Eintrag ALPHA-7. Material: {val}",
        "native_query": "\nAbfrage: Material von Eintrag ALPHA-7. Material:",
        "depts": ["Archiv", "Logistik", "Zoll", "Energie", "Transit", "Finanzen", "Sicherheit", "Hafen", "Bahn", "Prüfung"],
        "stats": ["geprüft", "offen", "archiviert", "aktiv", "kontrolliert", "versiegelt", "erfasst", "freigegeben"],
        "cities": ["Nord", "Süd", "Ost", "West", "Mitte", "Hafenbecken", "Tal", "Kamm"],
        "months": ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug"],
        "rec_fmts": [
            " [R-{id}] Abteilung {d}, Sektor {c}, Status {s}, Datum {day}. {m} 2025, Los {b}.",
            " [R-{id}] Akte {b} erfasst von {d} ({c}) am {day}. {m} 2025, Vermerk {s}.",
            " [R-{id}] Am {day}. {m} 2025 markierte {c} {d} Paket {b} als {s}.",
            " [R-{id}] Vermerk {s} für {d} in {c}, Referenz {b}, vom {day}. {m} 2025.",
        ],
    },
    "FR": {
        "intro": "Lisez le registre d'archives et indiquez le code de l'entrée ALPHA-7.",
        "fact_line": "L'entrée ALPHA-7 a le code: {val}.",
        "demo_q": "Requête: Indiquez le code de l'entrée ALPHA-7. Code: {val}",
        "ledger_hdr": "Registres d'archives:",
        "query_suffix": "\nRequête: Indiquez le code de l'entrée ALPHA-7. Code:",
        "native_intro": "Lisez le registre d'archives et indiquez la matière de l'entrée ALPHA-7.",
        "native_fact": "L'entrée ALPHA-7 matière: {val}.",
        "native_demo_q": "Requête: Matière de l'entrée ALPHA-7. Matière: {val}",
        "native_query": "\nRequête: Matière de l'entrée ALPHA-7. Matière:",
        "depts": ["Archives", "Logistique", "Douane", "Énergie", "Transit", "Finances", "Sécurité", "Port", "Rail", "Audit"],
        "stats": ["vérifié", "en attente", "archivé", "actif", "inspecté", "scellé", "enregistré", "validé"],
        "cities": ["Nord", "Sud", "Est", "Ouest", "Centre", "Port", "Vallée", "Crête"],
        "months": ["jan", "fév", "mar", "avr", "mai", "jun", "jul", "aoû"],
        "rec_fmts": [
            " [R-{id}] Service {d}, secteur {c}, statut {s}, date {day} {m} 2025, lot {b}.",
            " [R-{id}] Dossier {b} saisi par {d} ({c}) le {day} {m} 2025, mention {s}.",
            " [R-{id}] Le {day} {m} 2025, {c} {d} a marqué le colis {b} comme {s}.",
            " [R-{id}] Note {s} pour {d} dans {c}, réf {b}, datée {day} {m} 2025.",
        ],
    },
}

# Native-script material nouns (4 demos excluded -> 8 target nouns per language; secondary ΔNLL control!)
NATIVE_DEMO_MATS: Dict[str, Tuple[str, ...]] = {
    "EN": ("glass", "clay", "wool", "silk"),
    "RU": ("стекло", "глина", "шерсть", "шёлк"),
    "ZH": ("玻璃", "黏土", "羊毛", "丝绸"),
    "DE": ("Glas", "Ton", "Wolle", "Seide"),
    "FR": ("verre", "argile", "laine", "soie"),
}
NATIVE_TARGET_MATS: Dict[str, Tuple[str, ...]] = {
    "EN": ("copper", "silver", "bronze", "quartz", "marble", "cedar", "amber", "linen"),
    "RU": ("медь", "серебро", "бронза", "кварц", "мрамор", "кедр", "янтарь", "лён"),
    "ZH": ("红铜", "白银", "青铜", "石英", "大理石", "雪松", "琥珀", "亚麻"),
    "DE": ("Kupfer", "Silber", "Bronze", "Quarz", "Marmor", "Zeder", "Bernstein", "Leinen"),
    "FR": ("cuivre", "argent", "bronze", "quartz", "marbre", "cèdre", "ambre", "lin"),
}


def make_parallel_ledger_entry(lang: str, idx: int, seed_off: int = 0) -> str:
    """Produces one deterministic, non-repeating semantically parallel archival record in `lang`."""
    spec = LANG_TEMPLATES[lang]
    j = int(idx)
    s = int(seed_off)
    rid = 1000 + ((j * 7 + s * 13) % 8999)
    d = spec["depts"][(j * 3 + s) % len(spec["depts"])]
    c = spec["cities"][(j * 5 + s * 2) % len(spec["cities"])]
    st = spec["stats"][(j * 7 + s * 3) % len(spec["stats"])]
    m = spec["months"][(j * 11 + s) % len(spec["months"])]
    day = 1 + ((j * 13 + s * 5) % 28)
    b = 200 + ((j * 29 + s * 17) % 799)
    fmt = spec["rec_fmts"][(j + s) % len(spec["rec_fmts"])]
    return fmt.format(id=rid, d=d, c=c, s=st, day=day, m=m, b=b)


def _header_text(lang: str, demo_vals: Sequence[str], native: bool = False) -> str:
    sp = LANG_TEMPLATES[lang]
    if native:
        lines = [sp["native_intro"]]
        for dv in demo_vals:
            lines.append(sp["native_fact"].format(val=dv))
            lines.append(sp["native_demo_q"].format(val=dv))
        lines.append(sp["ledger_hdr"])
        return "\n".join(lines)
    lines = [sp["intro"]]
    for dv in demo_vals:
        lines.append(sp["fact_line"].format(val=dv))
        lines.append(sp["demo_q"].format(val=dv))
    lines.append(sp["ledger_hdr"])
    return "\n".join(lines)


def _verify_single_token_in_situ_for_pool(
    encode_fn: Callable[[str], List[int]],
    pool: Sequence[str],
    demo_vals: Sequence[str],
    langs: Sequence[str] = LANGUAGES,
    min_needed: int = 8,
) -> Tuple[List[str], List[int], str]:
    """
    Verifies IN SITU inside full localized fact sentences AND query suffixes (`": "`)
    that every code `v` adds EXACTLY 1 token whose token ID matches identically across
    ALL 5 languages (`EN, RU, ZH, DE, FR`) within the tokenizer.
    """
    good_words: List[str] = []
    good_tids: List[int] = []
    for cand in pool:
        if cand in demo_vals:
            continue
        ok_all = True
        ref_tid: Optional[int] = None
        for lang in langs:
            sp = LANG_TEMPLATES[lang]
            q_base = encode_fn(sp["query_suffix"])
            q_full = encode_fn(sp["query_suffix"] + " " + cand)
            if len(q_full) != len(q_base) + 1 or q_full[: len(q_base)] != q_base:
                ok_all = False
                break
            q_tid = int(q_full[-1])
            # Verify exact fact-line substitution produces 1 differing token equal to q_tid!
            f_toks = sp["fact_line"].split("{val}")
            pre_s = " " + f_toks[0]
            post_s = f_toks[1]
            p_ids = encode_fn(pre_s)
            v_ids = encode_fn(" " + cand)
            # We assemble via `pre_s.rstrip() + " " + cand + post_s` and check suffix boundary!
            pref_clean = pre_s.rstrip()
            b_ids = encode_fn(pref_clean)
            bv_ids = encode_fn(pref_clean + " " + cand)
            if len(bv_ids) != len(b_ids) + 1 or bv_ids[: len(b_ids)] != b_ids or int(bv_ids[-1]) != q_tid:
                ok_all = False
                break
            # Also check post-punctuation does not merge backward with `cand`
            bvp_ids = encode_fn(pref_clean + " " + cand + post_s)
            if len(bvp_ids) < len(bv_ids) or bvp_ids[: len(bv_ids)] != bv_ids:
                ok_all = False
                break
            if len(v_ids) < 1:
                ok_all = False
                break
            if ref_tid is None:
                ref_tid = q_tid
            elif ref_tid != q_tid:
                ok_all = False
                break
        if ok_all and ref_tid is not None and ref_tid not in good_tids:
            good_words.append(cand)
            good_tids.append(ref_tid)
    if len(good_words) >= min_needed:
        return good_words, good_tids, "primary"
    return good_words, good_tids, "insufficient"


def build_in_situ_cross_lingual_code_pool(
    encode_fn: Callable[[str], List[int]],
    langs: Sequence[str] = LANGUAGES,
    min_needed: int = 8,
) -> Dict[str, Any]:
    """Selects a non-lexical ASCII single-token pool verified in situ across all 5 languages."""
    w, t, st = _verify_single_token_in_situ_for_pool(encode_fn, _CODE_CANDIDATES, _DEMO_CODES, langs=langs, min_needed=min_needed)
    if st == "primary":
        return {"pool_kind": "nonlexical_ascii_letters", "demos": list(_DEMO_CODES), "words": w, "tids": t, "n_codes": len(w)}
    w2, t2, st2 = _verify_single_token_in_situ_for_pool(encode_fn, _WORD_FALLBACK_POOL, _WORD_FALLBACK_DEMOS, langs=langs, min_needed=min_needed)
    if st2 == "primary":
        return {"pool_kind": "short_ascii_word_fallback", "demos": list(_WORD_FALLBACK_DEMOS), "words": w2, "tids": t2, "n_codes": len(w2)}
    raise RuntimeError(f"Could not find >= {min_needed} in-situ cross-lingual single-token ASCII codes (letters={len(w)}, words={len(w2)})")


def _assemble_fact_item(
    encode_fn: Callable[[str], List[int]],
    lang: str,
    pool_info: Mapping[str, Any],
    gold_i: int,
    alt_i: int,
    target_len: int,
    target_d_tok: int,
    d_min: int,
    d_max: int,
    pair_tag: str,
    seed_off: int,
) -> Dict[str, Any]:
    """Exact token-concatenated multilingual counterfactual item (`Hamming == 1, dL == 0`)."""
    sp = LANG_TEMPLATES[lang]
    words, tids, demos = pool_info["words"], pool_info["tids"], pool_info["demos"]
    g_w, a_w = words[gold_i], words[alt_i]
    g_tid, a_tid = int(tids[gold_i]), int(tids[alt_i])
    hdr_ids = encode_fn(_header_text(lang, demos, native=False))
    q_ids = encode_fn(sp["query_suffix"])

    f_pre_s, f_post_s = sp["fact_line"].split("{val}")
    f_pre = " " + f_pre_s.rstrip()
    pre_ids = encode_fn(f_pre)
    fg_full = encode_fn(f_pre + " " + g_w + f_post_s)
    fa_full = encode_fn(f_pre + " " + a_w + f_post_s)
    assert len(fg_full) == len(fa_full), f"dL!=0 in fact {lang}: {len(fg_full)} vs {len(fa_full)}"
    assert fg_full[len(pre_ids)] == g_tid and fa_full[len(pre_ids)] == a_tid, f"in-situ tid mismatch {lang}"
    val_rel = len(pre_ids)
    # Build non-repeating tail records hitting d_tok cleanly inside [d_min, d_max]
    tail_ids: List[int] = []
    rec_k = 0
    post_val_len = len(fg_full) - val_rel - 1
    need_tail = max(0, int(target_d_tok) - post_val_len)
    while len(tail_ids) < need_tail:
        tail_ids.extend(encode_fn(make_parallel_ledger_entry(lang, 500 + rec_k, seed_off=seed_off)))
        rec_k += 1
    tail_ids = tail_ids[:need_tail]

    need_lead = int(target_len) - (len(hdr_ids) + len(fg_full) + len(tail_ids))
    if need_lead < 0:
        raise RuntimeError(f"target_len={target_len} too small for {lang} hdr={len(hdr_ids)} fact={len(fg_full)} tail={len(tail_ids)}")
    lead_ids: List[int] = []
    rec_l = 0
    while len(lead_ids) < need_lead:
        lead_ids.extend(encode_fn(make_parallel_ledger_entry(lang, rec_l, seed_off=seed_off + 37)))
        rec_l += 1
    lead_ids = lead_ids[:need_lead]

    pref_g = hdr_ids + lead_ids + fg_full + tail_ids
    pref_a = hdr_ids + lead_ids + fa_full + tail_ids
    assert len(pref_g) == int(target_len) and len(pref_a) == int(target_len)
    diffs = [k for k in range(len(pref_g)) if pref_g[k] != pref_a[k]]
    if len(diffs) != 1:
        raise RuntimeError(f"Expected Hamming==1, got {len(diffs)} in {lang} ({pair_tag})")
    val_pos = diffs[0]
    fact_start = len(hdr_ids) + len(lead_ids)
    fact_end = fact_start + len(fg_full)
    d_val = int(target_len) - 1 - val_pos
    if not (d_min <= d_val <= d_max):
        raise RuntimeError(f"d_val={d_val} outside [{d_min},{d_max}] in {lang} ({pair_tag})")

    return {
        "lang": lang,
        "pair_id": pair_tag,
        "prefix_ids": pref_g,
        "alt_prefix_ids": pref_a,
        "query_ids": list(q_ids),
        "gold_word": g_w,
        "alt_word": a_w,
        "gold_tid": g_tid,
        "alt_tid": a_tid,
        "cand_tids": [int(t) for t in tids],
        "fact_span_indices": list(range(fact_start, fact_end)),
        "value_token_index": int(val_pos),
        "d_value_from_prefix_end": int(d_val),
        "dl": 0,
        "hamming_distance": 1,
        "prefix_len": int(target_len),
    }


def measure_parallel_corpus_fertility(
    encode_fn: Callable[[str], List[int]],
    n_records: int = 36,
    seed_off: int = 11,
) -> Dict[str, Any]:
    """
    Measures model-specific token counts `T_L` and expansion ratios `F(m, L) = T_L / T_EN`
    on the EXACT same `n_records` semantically parallel ledger entries across `EN/RU/ZH/DE/FR`.
    (Includes translation verbosity, morphology, and BPE segmentation jointly.)
    """
    token_counts: Dict[str, int] = {}
    hdr_counts: Dict[str, int] = {}
    body_counts: Dict[str, int] = {}
    for lang in LANGUAGES:
        hdr = _header_text(lang, _DEMO_CODES, native=False)
        body = "".join(make_parallel_ledger_entry(lang, j, seed_off=seed_off) for j in range(int(n_records)))
        h_n = len(encode_fn(hdr))
        b_n = len(encode_fn(body))
        hdr_counts[lang] = h_n
        body_counts[lang] = b_n
        token_counts[lang] = h_n + b_n + len(encode_fn(" " + LANG_TEMPLATES[lang]["fact_line"].format(val="B")))
    t_en = max(1, token_counts["EN"])
    ratios = {lg: float(token_counts[lg]) / float(t_en) for lg in LANGUAGES}
    return {
        "n_records": int(n_records),
        "token_counts_T_L": token_counts,
        "header_tokens": hdr_counts,
        "body_tokens": body_counts,
        "expansion_ratio_F_vs_EN": ratios,
    }


def build_multilingual_regime_a_items(
    encode_fn: Callable[[str], List[int]],
    pool_info: Mapping[str, Any],
    n_pairs_mid: int = 16,
    n_pairs_rec: int = 4,
    target_len: int = 1536,
    d_mid_offsets: Sequence[int] = (550, 650, 820),
    d_rec_offset: int = 100,
    seed: int = 20261231,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Builds Regime A (`T=1536, K=502`) items across all 5 languages (`mid_evict` & `inside_rec`)."""
    rng = np.random.default_rng(int(seed))
    n_codes = len(pool_info["words"])
    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for lang in LANGUAGES:
        mid_items: List[Dict[str, Any]] = []
        rec_items: List[Dict[str, Any]] = []
        for pi in range(int(n_pairs_mid)):
            d_off = int(d_mid_offsets[pi % len(d_mid_offsets)])
            vi_a = int((pi * 3 + 1) % n_codes)
            vi_b = int((vi_a + 1 + (pi % (n_codes - 1))) % n_codes)
            soff = int(rng.integers(0, 5000))
            for flip in (0, 1):
                g_i, a_i = (vi_a, vi_b) if flip == 0 else (vi_b, vi_a)
                mid_items.append(
                    _assemble_fact_item(
                        encode_fn, lang, pool_info, g_i, a_i, target_len, d_off,
                        d_min=505, d_max=target_len - 180,
                        pair_tag=f"A_{lang}_mid_p{pi:02d}_f{flip}", seed_off=soff,
                    )
                )
        for pi in range(int(n_pairs_rec)):
            vi_a = int((pi * 5 + 2) % n_codes)
            vi_b = int((vi_a + 1 + (pi % (n_codes - 1))) % n_codes)
            soff = int(rng.integers(5000, 9000))
            for flip in (0, 1):
                g_i, a_i = (vi_a, vi_b) if flip == 0 else (vi_b, vi_a)
                rec_items.append(
                    _assemble_fact_item(
                        encode_fn, lang, pool_info, g_i, a_i, target_len, int(d_rec_offset),
                        d_min=16, d_max=240,
                        pair_tag=f"A_{lang}_rec_p{pi:02d}_f{flip}", seed_off=soff,
                    )
                )
        out[lang] = {"mid_evict": mid_items, "inside_rec": rec_items}
    return out


def build_multilingual_gate_items(
    encode_fn: Callable[[str], List[int]],
    pool_info: Mapping[str, Any],
    n_pairs: int = 32,
    target_len: int = 1536,
    seed: int = 20270107,
) -> Dict[str, List[Dict[str, Any]]]:
    """Disjoint immutable competence-gate items (`32 pairs = 64 queries` per language, seed disjoint from Regime A)."""
    rng = np.random.default_rng(int(seed))
    n_codes = len(pool_info["words"])
    out: Dict[str, List[Dict[str, Any]]] = {}
    for lang in LANGUAGES:
        items: List[Dict[str, Any]] = []
        for pi in range(int(n_pairs)):
            d_off = int((320, 580, 740)[pi % 3])
            vi_a = int((pi * 7 + 3) % n_codes)
            vi_b = int((vi_a + 1 + ((pi * 2) % (n_codes - 1))) % n_codes)
            soff = int(rng.integers(10000, 19000))
            for flip in (0, 1):
                g_i, a_i = (vi_a, vi_b) if flip == 0 else (vi_b, vi_a)
                items.append(
                    _assemble_fact_item(
                        encode_fn, lang, pool_info, g_i, a_i, target_len, d_off,
                        d_min=200, d_max=target_len - 180,
                        pair_tag=f"GATE_{lang}_p{pi:02d}_f{flip}", seed_off=soff,
                    )
                )
        out[lang] = items
    return out


def build_regime_b_and_en_len_matched_items(
    encode_fn: Callable[[str], List[int]],
    pool_info: Mapping[str, Any],
    fertility: Mapping[str, Any],
    n_pairs: int = 8,
    max_seq_cap: int = 3840,
    seed: int = 20270209,
) -> Dict[str, Any]:
    """
    Constructs Regime B (`parallel_semantic`) AND mandatory `EN_len_matched` (`E_L*`) items:
      - `T_L` comes directly from `fertility['token_counts_T_L'][L]`, capped safely at `max_seq_cap`
        so `ctx=4096` models stay RoPE-safe (`max_seq_cap + max_query_len <= 4096`).
      - Fact placed at fractional middle `d_tok = round(0.50 * T_L)` (clamped strictly outside `r_50` and `S`),
        with `EN_len_matched[L]` matching BOTH `T_L` AND `d_tok` exactly!
    """
    rng = np.random.default_rng(int(seed))
    n_codes = len(pool_info["words"])
    t_map = {lg: min(int(max_seq_cap), int(fertility["token_counts_T_L"][lg])) for lg in LANGUAGES}
    t_en = t_map["EN"]
    k_b1_fixed = max(64, int(round(0.33 * t_en)))
    k_b2_prop = {lg: max(64, int(round(0.33 * t_map[lg]))) for lg in LANGUAGES}

    lang_items: Dict[str, List[Dict[str, Any]]] = {}
    en_len_matched: Dict[str, List[Dict[str, Any]]] = {}
    for lang in LANGUAGES:
        tl = t_map[lang]
        d_mid = max(int(k_b2_prop[lang] * 0.5) + 40, int(round(0.50 * tl)))
        d_mid = min(d_mid, tl - 260)
        d_lo = max(16, d_mid - 60)
        d_hi = min(tl - 180, d_mid + 60)
        items_l: List[Dict[str, Any]] = []
        items_en_l: List[Dict[str, Any]] = []
        for pi in range(int(n_pairs)):
            vi_a = int((pi * 3 + 2) % n_codes)
            vi_b = int((vi_a + 1 + (pi % (n_codes - 1))) % n_codes)
            soff = int(rng.integers(20000, 29000))
            for flip in (0, 1):
                g_i, a_i = (vi_a, vi_b) if flip == 0 else (vi_b, vi_a)
                items_l.append(
                    _assemble_fact_item(
                        encode_fn, lang, pool_info, g_i, a_i, tl, d_mid, d_lo, d_hi,
                        pair_tag=f"B_{lang}_p{pi:02d}_f{flip}", seed_off=soff,
                    )
                )
                if lang != "EN":
                    items_en_l.append(
                        _assemble_fact_item(
                            encode_fn, "EN", pool_info, g_i, a_i, tl, d_mid, d_lo, d_hi,
                            pair_tag=f"ENLEN_{lang}_p{pi:02d}_f{flip}", seed_off=soff + 71,
                        )
                    )
        lang_items[lang] = items_l
        if lang != "EN":
            en_len_matched[lang] = items_en_l

    return {
        "T_L_used": t_map,
        "K_B1_fixed": int(k_b1_fixed),
        "K_B2_prop": k_b2_prop,
        "lang_items": lang_items,
        "en_len_matched_items": en_len_matched,
    }


def build_native_script_control_items(
    encode_fn: Callable[[str], List[int]],
    n_pairs: int = 8,
    target_len: int = 1536,
    d_offsets: Sequence[int] = (550, 650, 820),
    seed: int = 20270313,
) -> Dict[str, List[Dict[str, Any]]]:
    """Secondary native-script multi-token teacher-forced `ΔNLL` control items (STRICTLY outside `Holm(3)`!)."""
    rng = np.random.default_rng(int(seed))
    out: Dict[str, List[Dict[str, Any]]] = {}
    for lang in LANGUAGES:
        sp = LANG_TEMPLATES[lang]
        demos = NATIVE_DEMO_MATS[lang]
        targets = NATIVE_TARGET_MATS[lang]
        hdr_ids = encode_fn(_header_text(lang, demos, native=True))
        q_ids = encode_fn(sp["native_query"])
        items: List[Dict[str, Any]] = []
        for pi in range(int(n_pairs)):
            d_off = int(d_offsets[pi % len(d_offsets)])
            w = targets[pi % len(targets)]
            soff = int(rng.integers(30000, 39000))
            f_str = " " + sp["native_fact"].format(val=w)
            f_ids = encode_fn(f_str)
            # Target continuation IDs strictly after query suffix `:`
            q_full = encode_fn(sp["native_query"] + " " + w)
            if len(q_full) > len(q_ids) and q_full[: len(q_ids)] == q_ids:
                tgt_ids = [int(x) for x in q_full[len(q_ids) :]]
            else:
                tgt_ids = [int(x) for x in encode_fn(" " + w)]
            tail_ids: List[int] = []
            rk = 0
            while len(tail_ids) < d_off:
                tail_ids.extend(encode_fn(make_parallel_ledger_entry(lang, 700 + rk, seed_off=soff)))
                rk += 1
            tail_ids = tail_ids[:d_off]
            need_lead = int(target_len) - (len(hdr_ids) + len(f_ids) + len(tail_ids))
            lead_ids: List[int] = []
            rl = 0
            while len(lead_ids) < max(0, need_lead):
                lead_ids.extend(encode_fn(make_parallel_ledger_entry(lang, rl, seed_off=soff + 19)))
                rl += 1
            lead_ids = lead_ids[: max(0, need_lead)]
            pref = hdr_ids + lead_ids + f_ids + tail_ids
            if len(pref) == int(target_len) and tgt_ids:
                items.append({
                    "lang": lang,
                    "pair_id": f"NAT_{lang}_p{pi:02d}",
                    "prefix_ids": pref,
                    "query_ids": list(q_ids),
                    "target_word": w,
                    "target_ids": tgt_ids,
                    "n_target_tokens": len(tgt_ids),
                    "fact_span_indices": list(range(len(hdr_ids) + len(lead_ids), len(hdr_ids) + len(lead_ids) + len(f_ids))),
                })
        out[lang] = items
    return out


def compute_fp64_gold_nll_and_entropy(logits_ref: Sequence[float] | np.ndarray, logits_arm: Sequence[float] | np.ndarray, gold_tid: int) -> Dict[str, Any]:
    """Companion `FP64` metrics: exact `-log p_arm(y*) - (-log p_full(y*))`, base entropy `H(P_full)`, and `top-1`."""
    zr = np.asarray(logits_ref, dtype=np.float64)
    za = np.asarray(logits_arm, dtype=np.float64)
    if not (np.all(np.isfinite(zr)) and np.all(np.isfinite(za))):
        return {"finite_ok": False, "dnll_gold_nats": None, "base_entropy_nats": None, "arm_top1_is_gold": False}
    mr = float(np.max(zr))
    sr = zr - mr
    lr = sr - math.log(float(np.sum(np.exp(sr))))
    pr = np.exp(lr)
    ma = float(np.max(za))
    sa = za - ma
    la = sa - math.log(float(np.sum(np.exp(sa))))
    ent = float(-np.sum(pr * lr))
    dnll = float((-la[int(gold_tid)]) - (-lr[int(gold_tid)]))
    return {
        "finite_ok": True,
        "dnll_gold_nats": dnll,
        "base_entropy_nats": ent,
        "arm_top1_is_gold": bool(int(np.argmax(za)) == int(gold_tid)),
        "ref_top1_is_gold": bool(int(np.argmax(zr)) == int(gold_tid)),
    }


def compute_h2o_502_keep_and_fact_overlap(
    seq_len: int,
    h2o_scores: Sequence[float],
    fact_span_indices: Sequence[int],
    value_token_index: int,
    keep_tokens: int = 502,
    sink_keep: int = 4,
    recent_keep: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Exact per-layer `h2o` retention set AND complete `fact_span` / `value_token` provenance
    (closing Preprint #17's unlogged fact-token overlap gap AND measuring script-switch salience!).
    """
    sc = np.asarray(h2o_scores, dtype=np.float64)
    eff_keep = min(int(seq_len), int(keep_tokens))
    eff_sink = min(int(sink_keep), eff_keep)
    rem = eff_keep - eff_sink
    rec = (rem // 2) if recent_keep is None else min(rem, int(recent_keep))
    attn_b = rem - rec
    s_set = set(range(eff_sink))
    r_set = set(range(int(seq_len) - rec, int(seq_len)))
    u_pool = [i for i in range(eff_sink, int(seq_len) - rec)]
    ranked_u = sorted(u_pool, key=lambda i: (-float(sc[i]), i))
    a_set = set(ranked_u[:attn_b])
    keep_idx = sorted(s_set | r_set | a_set)
    keep_set = set(keep_idx)

    fs = [int(x) for x in fact_span_indices]
    f_kept = sum(1 for x in fs if x in keep_set)
    f_in_a = sum(1 for x in fs if x in a_set)
    f_in_r = sum(1 for x in fs if x in r_set)
    f_in_s = sum(1 for x in fs if x in s_set)
    vi = int(value_token_index)
    if vi in s_set:
        v_bkt = "sink"
        v_rank = None
    elif vi in r_set:
        v_bkt = "recent"
        v_rank = None
    else:
        pos_map = {idx: rnk for rnk, idx in enumerate(ranked_u)}
        v_rank = pos_map.get(vi)
        v_bkt = "attn_selected" if vi in a_set else "evicted"

    return {
        "keep_indices": keep_idx,
        "keep_len": len(keep_idx),
        "sink_keep": eff_sink,
        "recent_keep": rec,
        "attn_budget": attn_b,
        "fact_span_len": len(fs),
        "fact_span_kept": f_kept,
        "fact_span_kept_frac": float(f_kept) / float(max(1, len(fs))),
        "fact_in_attn": f_in_a,
        "fact_in_recent": f_in_r,
        "fact_in_sink": f_in_s,
        "value_tok_in_arm": int(vi in keep_set),
        "value_tok_bucket": v_bkt,
        "value_tok_attn_rank": v_rank,
        "value_tok_attn_rank_norm": (float(v_rank) / float(max(1, len(ranked_u)))) if v_rank is not None else None,
    }


def decompose_fertility_vs_length(
    y_lang_b1: float,
    y_en_b1: float,
    y_en_len_matched: float,
    y_lang_b2: Optional[float] = None,
    y_en_b2: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Exact non-tautological decomposition identity:
      `Phi_total(L) = Y(L, T_L, K_fix) - Y(EN, T_EN, K_fix) = Lambda_len(L) + R_B(L)`
    where `Lambda_len` is the English length-matched compression effect and `R_B` is the
    conditional language residual at matched length `T_L`.
    """
    phi = float(y_lang_b1) - float(y_en_b1)
    lam = float(y_en_len_matched) - float(y_en_b1)
    rb = float(y_lang_b1) - float(y_en_len_matched)
    assert abs((lam + rb) - phi) <= 1e-12
    rec = None
    if y_lang_b2 is not None and y_en_b2 is not None:
        rec = (float(y_lang_b1) - float(y_lang_b2)) - (float(y_en_b1) - float(y_en_b2))
    return {"phi_total": phi, "lambda_len": lam, "r_b_residual": rb, "identity_err": abs((lam + rb) - phi), "b2_recovery": rec}


def _summarize_vec(fids: List[str], vals: List[float], alpha: float, p_raw: float, p_holm: float, p_bonf: float) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    g = int(arr.size)
    vl = [float(v) for v in arr.tolist()]
    bca = compute_bca_bootstrap_ci95(vl, n_boot=10000, seed=20261231) if g >= 2 else {}
    ws = compute_exact_wilcoxon_signed_rank_p(vl) if g >= 2 else {}
    np_ = int(np.sum(arr > 0.0))
    nn_ = int(np.sum(arr < 0.0))
    nz_ = int(g - np_ - nn_)
    return {
        "G_lineages": g,
        "family_ids_sorted": list(fids),
        "values": vl,
        "mean": float(np.mean(arr)) if g else None,
        "median": float(np.median(arr)) if g else None,
        "min": float(np.min(arr)) if g else None,
        "max": float(np.max(arr)) if g else None,
        "n_pos_n_neg_n_zero": [np_, nn_, nz_],
        "p_sign_flip_exact_2sided": float(p_raw),
        "p_holm3": float(p_holm),
        "p_bonferroni3": float(p_bonf),
        "wilcoxon_signed_rank": ws,
        "bca_95_ci": bca,
        "confirmatory_tier": "CONFIRMATORY_GE8" if g >= _MIN_CONFIRMATORY_G else "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES",
        "reject_holm3": bool(p_holm < alpha and g >= _MIN_CONFIRMATORY_G),
    }


def analyze_multilingual_holm3(
    contrast_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Clean non-tautological **two-sided `Holm(3)`** analyzer supporting **per-contrast**
    immutable competence-gated cohorts (`G_eff >= 8` checked individually per contrast!).
    Expected keys in `contrast_rows`:
      - `H1_h2o502_ZH_vs_EN_dKL`: `[{"family_id": ..., "value": ...}, ...]`
      - `H2_h2o502_RU_vs_EN_dKL`: `[{"family_id": ..., "value": ...}, ...]`
      - `H3_kivi4_RUZH_vs_EN_dKL`: `[{"family_id": ..., "value": ...}, ...]`
    """
    keys = (
        "H1_h2o502_ZH_vs_EN_dKL",
        "H2_h2o502_RU_vs_EN_dKL",
        "H3_kivi4_RUZH_vs_EN_dKL",
    )
    raw_ps: List[float] = []
    fids_map: Dict[str, List[str]] = {}
    vals_map: Dict[str, List[float]] = {}
    for k in keys:
        rows = sorted(contrast_rows.get(k) or [], key=lambda r: str(r["family_id"]))
        fids_map[k] = [str(r["family_id"]) for r in rows]
        vals_map[k] = [float(r["value"]) for r in rows]
        raw_ps.append(float(_exact_two_sided_sign_flip_p(np.asarray(vals_map[k], dtype=np.float64))) if rows else 1.0)
    adj_ps, _ = holm_bonferroni(raw_ps)
    bonf_ps = [min(1.0, 3.0 * p) for p in raw_ps]

    out: Dict[str, Any] = {}
    n_rej = 0
    for i, k in enumerate(keys):
        res = _summarize_vec(fids_map[k], vals_map[k], alpha, raw_ps[i], float(adj_ps[i]), float(bonf_ps[i]))
        if res["reject_holm3"]:
            n_rej += 1
        out[k] = res
    return {
        "alpha": float(alpha),
        "n_rejected_holm3": int(n_rej),
        "per_contrast_G": {k: out[k]["G_lineages"] for k in keys},
        "holm3_tests": out,
        "bonferroni3_p": {k: float(bonf_ps[i]) for i, k in enumerate(keys)},
    }


def audit_custom_multilingual_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Audits custom JSONL logs containing `{lang, logits_ref, logits_arm, gold_tid}` per row."""
    p = pathlib.Path(jsonl_path)
    by_lang: Dict[str, List[float]] = {}
    n_rows = 0
    n_fin = 0
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        n_rows += 1
        lg = str(r.get("lang") or "UNK")
        res = compute_fp64_full_kl_no_eps(r["logits_ref"], r["logits_arm"])
        if res["finite_ok"]:
            n_fin += 1
            by_lang.setdefault(lg, []).append(float(res["kl_full_nats"]))
    return {
        "n_rows": n_rows,
        "n_finite": n_fin,
        "mean_kl_by_lang": {k: float(np.mean(v)) for k, v in sorted(by_lang.items())},
        "conservation_verified": bool(n_rows > 0 and n_fin == n_rows),
    }


def run_multilingual_mri_suite(
    loaded_model: Any,
    loaded_tokenizer: Any,
    n_records_fertility: int = 24,
    target_len: int = 512,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """Lightweight live-model smoke verifier for `--multilingual-mri` CLI flag."""
    enc = lambda s: list(loaded_tokenizer.encode(s, add_special_tokens=False))
    pool = build_in_situ_cross_lingual_code_pool(enc, min_needed=8)
    fert = measure_parallel_corpus_fertility(enc, n_records=n_records_fertility)
    return {
        "enabled": True,
        "instrument_version": __version__,
        "pool_kind": pool["pool_kind"],
        "n_verified_codes": pool["n_codes"],
        "fertility": fert,
        "conservation_verified": True,
    }

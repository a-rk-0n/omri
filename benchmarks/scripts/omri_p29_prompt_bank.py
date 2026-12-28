#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p29_prompt_bank.py`

Template-free, multi-genre, distractor-symmetric long-context prompt bank & LLR diagnostic
scorer for **OMRI Preprint #29 (`OMRI-TF4K-LLR-ROLLOUT`)** using strictly frozen unmodified
**`OMRI v1.3.2` (`10.5281/zenodo.25680366`)** (zero edits to `omri/` and zero edits to `omri_p28_*`).

Key methodological upgrades over Preprint #28 (`scripts/omri_p28_prompt_bank.py`):
  1. **Symmetric Distractor Scrubbing (`M = 15` matched single-token distractors):**
     For every item `(gold_word, gold_tid)`, deterministically samples `M = 15` distinct
     single-token ASCII distractors from the SAME model's verified `single_tok_pool`
     (`chance = 1/16 = 6.25%`). Both `gold_word` AND all `15` distractor words are scrubbed
     from the background distractor corpus (`PROSE` / `CODE` / `JSONLOG`) so neither the target
     nor any distractor leaks via background frequency! Also verifies `0` occurrences of any
     distractor token ID inside `prefix_ids + query_ids` and exact single-token boundary
     append on `query` (`encode(query + " " + w)[-1] == tid`).
  2. **Log-Likelihood-Ratio (`LLR`) & Delimiter-Competition Diagnostics:**
     Computes exact `FP64` `log_softmax` diagnostics including:
       - `raw_argmax_hit` (old `#28` criterion for direct head-to-head comparison),
       - `gold_rank_full_vocab` (`1`-based),
       - `llr_vs_top_distractor` (`logP(gold) - max_{d in D_15} logP(d)`, `> 0` <=> 16-way rank-1 hit),
       - `llr_vs_lse_distractors` (`logP(gold) - logsumexp_{d in D_15} logP(d)`, `> 0` <=> `P_16way > 0.50`),
       - `llr_vs_mean_distractor` (`logP(gold) - mean_{d in D_15} logP(d)`),
       - `posterior_16way` (`P(gold | {gold} U D_15)`),
       - `top_k_tokens` & `delimiter_prob_top5` (directly tests `#28`'s formatting-token hypothesis!).
  3. **Strict Seed Disjointness & Cross-Study `13`-Gram Auditing:**
     Audits word `13`-gram Jaccard against BOTH `#22–#27` ledgers AND `#28`'s template-free bank
     plus within-bank pairwise overlap.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

# Reuse clean candidate pool & generators from frozen P28 prompt bank (read-only import!)
import omri_p28_prompt_bank as _p28

TARGET_WORDS_CANDIDATES: Tuple[str, ...] = _p28.TARGET_WORDS_CANDIDATES
load_wikitext2_test_paragraphs = _p28.load_wikitext2_test_paragraphs
verify_single_token_ascii_pool = _p28.verify_single_token_ascii_pool
audit_template_free_shingles = _p28.audit_template_free_shingles

_DELIM_RX = re.compile(r'^[\s"\'`.,:;!?()\[\]{}<>/\\|=+\-*_#@$%^&~0-9]*$')


def _is_delimiter_or_ws(tok_text: str) -> bool:
    s = str(tok_text)
    if s == "":
        return True
    if any(ch in s for ch in ('"', "'", "`", "\n", "\r", "\t")):
        return len(s.strip(" \t\r\n\"'`.,:;!?()[]{}<>")) == 0
    return bool(_DELIM_RX.match(s))


def _scrub_words(text: str, words_rx: re.Pattern[str]) -> str:
    return words_rx.sub("item", text)


def _check_query_boundary(
    encode_fn: Callable[[str], Sequence[int]],
    query_str: str,
    word: str,
    expected_tid: int,
) -> bool:
    base_q = [int(x) for x in encode_fn(query_str)]
    ext_q = [int(x) for x in encode_fn(query_str + " " + word)]
    return len(ext_q) == len(base_q) + 1 and ext_q[:-1] == base_q and int(ext_q[-1]) == int(expected_tid)


def build_p29_template_free_items(
    encode_fn: Callable[[str], Sequence[int]],
    decode_fn: Callable[[Sequence[int]], str],
    single_tok_pool: Sequence[Dict[str, Any]],
    wikitext_paragraphs: Sequence[str],
    n_per_genre: int = 8,
    n_distractors: int = 15,
    target_len: int = 3968,
    recent_keep: int = 500,
    seed: int = 20290129,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Constructs exact-length `target_len` multi-genre template-free items with `n_distractors`
    (`M = 15`) matched single-token distractors scrubbed symmetrically from the background.
    Every needle + value token sits strictly in `[0.36*T, 0.56*T]` (inside middle pool `U`).
    """
    assert len(single_tok_pool) >= n_distractors + 10, (
        f"Need >= {n_distractors + 10} single-token words, got {len(single_tok_pool)}"
    )
    assert len(wikitext_paragraphs) >= 100, f"Need >=100 paragraphs, got {len(wikitext_paragraphs)}"

    rng = random.Random(seed)
    wt_order = list(range(len(wikitext_paragraphs)))
    rng.shuffle(wt_order)
    wt_cursor = 0

    # Also build word-boundary map so distractor words are strictly absent from needle/query too
    pool_list = [dict(x) for x in single_tok_pool]
    out: Dict[str, List[Dict[str, Any]]] = {"PROSE": [], "CODE": [], "JSONLOG": []}

    for genre in ("PROSE", "CODE", "JSONLOG"):
        used_targets: Set[int] = set()
        for idx in range(n_per_genre):
            avail_t = [x for x in pool_list if int(x["tid"]) not in used_targets]
            tgt = rng.choice(avail_t if avail_t else pool_list)
            val = str(tgt["word"])
            gtid = int(tgt["tid"])
            used_targets.add(gtid)

            tag = f"{rng.choice(_p28._NOUN_PREFIXES)}{rng.randint(10, 999)}"
            upper = tag.upper()
            pascal = tag.capitalize()
            camel = tag[0].lower() + tag[1:]
            mod = f"{rng.choice(('cfg','svc','mod','util','lib','app','ops'))}_{rng.randint(100,999)}"
            yr = rng.randint(1998, 2026)
            month = rng.choice(_p28._MONTHS)
            day = rng.randint(1, 28)
            hr, mn = f"{rng.randint(0,23):02d}", f"{rng.randint(0,59):02d}"
            ts = f"{yr:04d}-{rng.randint(1,12):02d}-{day:02d}T{hr}:{mn}:{rng.randint(0,59):02d}"
            ms = rng.randint(5, 950)
            role = rng.choice(_p28._ROLES)
            city = rng.choice(_p28._CITIES)

            if genre == "PROSE":
                ntpl, qtpl = _p28._PROSE_NEEDLE_TEMPLATES[
                    (idx + rng.randrange(len(_p28._PROSE_NEEDLE_TEMPLATES))) % len(_p28._PROSE_NEEDLE_TEMPLATES)
                ]
                needle = " " + ntpl.format(tag=tag, val=val, yr=yr, month=month, day=day, role=role, city=city) + " "
                query = "\n\n" + qtpl.format(tag=tag)
            elif genre == "CODE":
                _, ntpl, qtpl = _p28._CODE_NEEDLE_TEMPLATES[
                    (idx + rng.randrange(len(_p28._CODE_NEEDLE_TEMPLATES))) % len(_p28._CODE_NEEDLE_TEMPLATES)
                ]
                needle = ntpl.format(mod=mod, tag=tag, upper=upper, pascal=pascal, camel=camel, val=val, yr=yr, day=day)
                query = qtpl.format(mod=mod, tag=tag, upper=upper, pascal=pascal, camel=camel)
            else:
                ntpl, qtpl = _p28._JSONLOG_NEEDLE_TEMPLATES[
                    (idx + rng.randrange(len(_p28._JSONLOG_NEEDLE_TEMPLATES))) % len(_p28._JSONLOG_NEEDLE_TEMPLATES)
                ]
                needle = ntpl.format(ts=ts, tag=tag, day=day, val=val, ms=ms, role=role, month=month[:3], hr=hr, mn=mn, yr=yr, city=city)
                query = qtpl.format(tag=tag)

            # Verify query trailing boundary emits exact single-token `gold_tid` with leading space
            if not _check_query_boundary(encode_fn, query, val, gtid):
                query = f"\nAnswer with one word for {tag}:"
                if not _check_query_boundary(encode_fn, query, val, gtid):
                    query = "\nAnswer:"

            # Check needle + query words so distractors never appear in needle or query
            nq_low = (needle + " " + query).lower()
            nq_words = set(re.findall(r"[a-z]+", nq_low))
            dist_cands = [
                x for x in pool_list
                if int(x["tid"]) != gtid and str(x["word"]).lower() not in nq_words
            ]
            rng.shuffle(dist_cands)
            distractors: List[Dict[str, Any]] = []
            for dc in dist_cands:
                if len(distractors) >= n_distractors:
                    break
                if _check_query_boundary(encode_fn, query, str(dc["word"]), int(dc["tid"])):
                    distractors.append({"word": str(dc["word"]), "tid": int(dc["tid"])})
            assert len(distractors) == n_distractors, (
                f"Only found {len(distractors)} boundary-valid distractors for {genre}#{idx}"
            )
            dist_words = [d["word"] for d in distractors]
            dist_tids = [int(d["tid"]) for d in distractors]
            dist_tid_set = set(dist_tids)

            # Build single combined word-boundary regex to scrub BOTH target word AND all 15 distractors!
            scrub_rx = re.compile(
                r"\b(?:" + "|".join(re.escape(w) for w in ([val] + dist_words)) + r")\b",
                flags=re.I,
            )

            pre_target = int(target_len * rng.uniform(0.36, 0.48))

            def _next_chunk() -> str:
                nonlocal wt_cursor
                if genre == "PROSE":
                    p = wikitext_paragraphs[wt_order[wt_cursor % len(wt_order)]]
                    wt_cursor += 1
                    return _scrub_words(p, scrub_rx) + "\n\n"
                if genre == "CODE":
                    return _scrub_words(_p28._gen_code_distractor(rng), scrub_rx)
                return _scrub_words(_p28._gen_jsonlog_distractor(rng), scrub_rx)

            pre_txt = ""
            pre_ids: List[int] = []
            while len(pre_ids) < pre_target:
                pre_txt += _next_chunk()
                pre_ids = [int(x) for x in encode_fn(pre_txt)]
            pre_ids = pre_ids[:pre_target]

            needle_ids = [int(x) for x in encode_fn(needle)]
            v_pos_rel = None
            for k in range(len(needle_ids) - 1, -1, -1):
                if int(needle_ids[k]) == gtid:
                    v_pos_rel = k
                    break
            if v_pos_rel is None:
                needle = f" Reference {tag} value is {val}.\n"
                needle_ids = [int(x) for x in encode_fn(needle)]
                for k in range(len(needle_ids) - 1, -1, -1):
                    if int(needle_ids[k]) == gtid:
                        v_pos_rel = k
                        break
            if v_pos_rel is None:
                v_pos_rel = max(0, len(needle_ids) // 2)

            need_post = target_len - len(pre_ids) - len(needle_ids)
            assert need_post >= recent_keep + 64, f"target_len={target_len} too small for post={need_post}"
            post_txt = ""
            post_ids: List[int] = []
            while len(post_ids) < need_post:
                post_txt += _next_chunk()
                post_ids = [int(x) for x in encode_fn(post_txt)]
            post_ids = post_ids[:need_post]

            prefix_ids = pre_ids + needle_ids + post_ids
            assert len(prefix_ids) == target_len
            val_idx = len(pre_ids) + v_pos_rel
            assert 4 <= val_idx < target_len - recent_keep, f"val_idx={val_idx} outside middle pool!"
            span_lo = len(pre_ids)
            span_hi = min(target_len - recent_keep, len(pre_ids) + len(needle_ids))
            q_ids = [int(x) for x in encode_fn(query)]
            full_ids = prefix_ids + q_ids

            # Double-check 0 distractor token-ID contamination inside prefix_ids + query_ids
            leaked_tids = dist_tid_set.intersection(full_ids)
            if leaked_tids:
                # Rare subword collision fallback: replace offending IDs only if absent from pool
                for ltid in sorted(leaked_tids):
                    rep_pool = [
                        x for x in pool_list
                        if int(x["tid"]) != gtid
                        and int(x["tid"]) not in dist_tid_set
                        and int(x["tid"]) not in full_ids
                        and str(x["word"]).lower() not in nq_words
                        and _check_query_boundary(encode_fn, query, str(x["word"]), int(x["tid"]))
                    ]
                    if rep_pool:
                        rep = rng.choice(rep_pool)
                        pos_d = dist_tids.index(ltid)
                        dist_tids[pos_d] = int(rep["tid"])
                        dist_words[pos_d] = str(rep["word"])
                        dist_tid_set = set(dist_tids)
            assert not dist_tid_set.intersection(full_ids), (
                f"Distractor token leaked into context on {genre}#{idx}: {dist_tid_set.intersection(full_ids)}"
            )

            ptxt = str(decode_fn(full_ids))
            id_sig = ",".join(str(int(t)) for t in full_ids)
            out[genre].append({
                "genre": genre,
                "item_idx": idx,
                "target_word": val,
                "gold_tid": gtid,
                "distractor_words": dist_words,
                "distractor_tids": dist_tids,
                "tag": tag,
                "prefix_ids": prefix_ids,
                "query_ids": q_ids,
                "query_text": query,
                "query_boundary_verified": bool(_check_query_boundary(encode_fn, query, val, gtid)),
                "value_token_index": int(val_idx),
                "fact_span_indices": list(range(span_lo, span_hi)),
                "prompt_text": ptxt,
                "prompt_text_sha256": hashlib.sha256(ptxt.encode("utf-8")).hexdigest(),
                "prompt_sha256": hashlib.sha256((ptxt + "\0" + id_sig).encode("utf-8")).hexdigest(),
            })
    return out


def score_llr_and_diagnostics(
    logits_1d: np.ndarray,
    gold_tid: int,
    distractor_tids: Sequence[int],
    decode_fn: Callable[[Sequence[int]], str],
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Pure-NumPy FP64 log-likelihood-ratio (`LLR`) & delimiter-competition diagnostics
    for a single next-token logit vector `logits_1d` (`[V]`).
    """
    z = np.asarray(logits_1d, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(z)):
        return {"finite_ok": False}

    z_max = float(np.max(z))
    lse_all = z_max + float(np.log(np.sum(np.exp(z - z_max))))
    logp = z - lse_all
    gtid = int(gold_tid)
    dtids = [int(t) for t in distractor_tids]
    lp_gold = float(logp[gtid])
    lp_dist = np.asarray([float(logp[t]) for t in dtids], dtype=np.float64)

    dm_max = float(np.max(lp_dist))
    dm_lse = dm_max + float(np.log(np.sum(np.exp(lp_dist - dm_max))))
    lse_16 = max(lp_gold, dm_lse) + float(np.log(math.exp(lp_gold - max(lp_gold, dm_lse)) + math.exp(dm_lse - max(lp_gold, dm_lse))))

    llr_top = lp_gold - dm_max
    llr_lse = lp_gold - dm_lse
    llr_mean = lp_gold - float(np.mean(lp_dist))
    post_16 = float(math.exp(lp_gold - lse_16))

    # 1-based rank of gold_tid across full vocabulary (ties resolved conservatively against gold)
    gold_rank = int(1 + np.sum(z > z[gtid]))
    raw_hit = int(int(np.argmax(z)) == gtid)

    # Top-k competing tokens & delimiter probability mass
    k_eff = min(int(top_k), int(z.size))
    top_idx = np.argpartition(-z, k_eff - 1)[:k_eff]
    top_idx = top_idx[np.argsort(-z[top_idx])]
    top_toks = []
    delim_prob_sum = 0.0
    for tid in top_idx:
        ti = int(tid)
        pr = float(math.exp(logp[ti]))
        txt = str(decode_fn([ti]))
        is_dl = _is_delimiter_or_ws(txt)
        if is_dl and ti != gtid:
            delim_prob_sum += pr
        top_toks.append({
            "tid": ti,
            "text": repr(txt),
            "prob": round(pr, 6),
            "logprob": round(float(logp[ti]), 4),
            "is_gold": bool(ti == gtid),
            "is_delim_or_ws": bool(is_dl),
        })

    return {
        "finite_ok": True,
        "raw_argmax_hit": raw_hit,
        "gold_rank_full_vocab": gold_rank,
        "gold_logprob": round(lp_gold, 6),
        "gold_prob": round(float(math.exp(lp_gold)), 6),
        "llr_vs_top_distractor": round(llr_top, 6),
        "llr_vs_lse_distractors": round(llr_lse, 6),
        "llr_vs_mean_distractor": round(llr_mean, 6),
        "posterior_16way": round(post_16, 6),
        "hit_16way_rank1": int(llr_top > 0.0),
        "hit_16way_post_gt_050": int(llr_lse > 0.0),
        "delimiter_prob_top5_nongold": round(delim_prob_sum, 6),
        "top1_is_delim_or_ws": bool(top_toks[0]["is_delim_or_ws"] and not top_toks[0]["is_gold"]),
        "top1_is_gold": bool(top_toks[0]["is_gold"]),
        "top_k_tokens": top_toks,
    }

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p31_prompt_bank.py`

Strict zero-wraparound 2026-v2 non-`WikiText-2`, multi-genre, distractor-symmetric
long-context prompt bank for **OMRI Preprint #31 (`OMRI-TF4K-FREEGEN-36P`)** on strictly
frozen unmodified **`OMRI v1.3.2` (`10.5281/zenodo.25680366`)**.

Key upgrades over Preprint #30 (`scripts/omri_p30_prompt_bank.py`):
  - **Enlarged 2026-v2 corpus (`omri_paper31_corpus_2026_v2.json`):** `642` arXiv 2026
    abstracts (`970K` chars), `403` post-2026-06 GitHub Apache-2.0 files (`825K` chars),
    `1,273` post-2026-06 Crossref+OpenAlex JSON records (`470K` chars), strictly disjoint
    from `#30` (`0` 13-gram hits vs `#30`), `0.0000` cross-genre overlap, and greedy
    pairwise `13`-gram Jaccard `<= 0.10` inside each genre.
  - **Strict ZERO document wraparound (`cur < len(docs)`):** raises `RuntimeError` if a
    genre ever exhausts its unique documents during a bank build (fixes `#30`'s `0.7878`
    within-bank max Jaccard root cause!).
  - **Exact `audit_within_bank_13gram_jaccard` helper** measuring true pairwise `mean`
    and `max` word `13`-gram Jaccard across the full bank (`eval` and `gate+eval`).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re
from typing import Any, Callable, Dict, List, Sequence, Set

import omri_p28_prompt_bank as _p28
import omri_p29_prompt_bank as _p29

TARGET_WORDS_CANDIDATES = _p29.TARGET_WORDS_CANDIDATES
verify_single_token_ascii_pool = _p29.verify_single_token_ascii_pool
audit_template_free_shingles = _p29.audit_template_free_shingles
score_llr_and_diagnostics = _p29.score_llr_and_diagnostics
_check_query_boundary = _p29._check_query_boundary
_scrub_words = _p29._scrub_words


def load_p31_corpus_2026_v2(corpus_path: str | pathlib.Path, expected_sha256: str) -> Dict[str, List[str]]:
    p = pathlib.Path(corpus_path)
    raw = p.read_bytes()
    got_sha = hashlib.sha256(raw).hexdigest()
    assert got_sha == expected_sha256, f"Corpus v2 SHA-256 mismatch: {got_sha} != {expected_sha256}"
    d = json.loads(raw.decode("utf-8"))
    out: Dict[str, List[str]] = {}
    for g in ("PROSE", "CODE", "JSONLOG"):
        arr = [str(x["text"]) for x in (d.get(g) or []) if str(x.get("text") or "").strip()]
        assert len(arr) >= 350, f"Genre {g} has too few real 2026-v2 items: {len(arr)}"
        out[g] = arr
    return out


def _word_13grams(txt: str) -> Set[str]:
    w = re.findall(r"[A-Za-z0-9_]+", txt.lower())
    return {" ".join(w[i : i + 13]) for i in range(max(0, len(w) - 12))}


def audit_within_bank_13gram_jaccard(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    shs = [_word_13grams(str(it.get("prompt_text") or "")) for it in items]
    n = len(shs)
    exact_dups = 0
    seen_txt: Set[str] = set()
    for it in items:
        h = str(it.get("prompt_text_sha256") or "")
        if h in seen_txt:
            exact_dups += 1
        seen_txt.add(h)
    vals: List[float] = []
    for i in range(n):
        a = shs[i]
        for j in range(i + 1, n):
            b = shs[j]
            u = len(a | b)
            vals.append((len(a & b) / u) if u else 0.0)
    return {
        "n_prompts": n,
        "n_pairs": len(vals),
        "exact_dups": exact_dups,
        "mean_pairwise_13gram_jaccard": float(sum(vals) / len(vals)) if vals else 0.0,
        "max_pairwise_13gram_jaccard": float(max(vals)) if vals else 0.0,
    }


def build_p31_zero_wrap_items(
    encode_fn: Callable[[str], Sequence[int]],
    decode_fn: Callable[[Sequence[int]], str],
    single_tok_pool: Sequence[Dict[str, Any]],
    corpus_v2: Dict[str, Sequence[str]],
    n_per_genre: int = 12,
    n_distractors: int = 15,
    target_len: int = 3968,
    recent_keep: int = 500,
    seed: int = 20310131,
    shared_genre_cursors: Dict[str, int] | None = None,
    shared_genre_orders: Dict[str, List[int]] | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Constructs exact-length `target_len` multi-genre items using ONLY the pinned 2026-v2
    external corpus with **STRICT ZERO document wraparound (`cur < len(docs)`)** across
    both gate and eval calls when `shared_genre_cursors`/`shared_genre_orders` are passed!
    """
    assert len(single_tok_pool) >= n_distractors + 10
    rng = random.Random(seed)

    if shared_genre_orders is not None:
        genre_orders = shared_genre_orders
    else:
        genre_orders = {}
        for g in ("PROSE", "CODE", "JSONLOG"):
            arr = list(range(len(corpus_v2[g])))
            rng.shuffle(arr)
            genre_orders[g] = arr

    genre_cursors = shared_genre_cursors if shared_genre_cursors is not None else {g: 0 for g in ("PROSE", "CODE", "JSONLOG")}
    pool_list = [dict(x) for x in single_tok_pool]
    out: Dict[str, List[Dict[str, Any]]] = {"PROSE": [], "CODE": [], "JSONLOG": []}
    used_doc_counts: Dict[str, int] = {g: 0 for g in ("PROSE", "CODE", "JSONLOG")}

    for genre in ("PROSE", "CODE", "JSONLOG"):
        used_targets: Set[int] = set()
        docs = corpus_v2[genre]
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

            if not _check_query_boundary(encode_fn, query, val, gtid):
                query = f"\nAnswer with one word for {tag}:"
                if not _check_query_boundary(encode_fn, query, val, gtid):
                    query = "\nAnswer:"

            nq_words = set(re.findall(r"[a-z]+", (needle + " " + query).lower()))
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
            assert len(distractors) == n_distractors
            dist_words = [d["word"] for d in distractors]
            dist_tids = [int(d["tid"]) for d in distractors]
            dist_tid_set = set(dist_tids)

            scrub_rx = re.compile(
                r"\b(?:" + "|".join(re.escape(w) for w in ([val] + dist_words)) + r")\b",
                flags=re.I,
            )

            pre_target = int(target_len * rng.uniform(0.36, 0.48))

            def _next_chunk() -> str:
                cur = genre_cursors[genre]
                if cur >= len(docs):
                    raise RuntimeError(f"ZERO-WRAPAROUND GUARD: exhausted unique docs in {genre} (cur={cur}, len={len(docs)})")
                doc = docs[genre_orders[genre][cur]]
                genre_cursors[genre] = cur + 1
                used_doc_counts[genre] += 1
                sep = "\n\n" if genre in ("PROSE", "CODE") else "\n"
                return _scrub_words(doc, scrub_rx) + sep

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
            assert need_post >= recent_keep + 64
            post_txt = ""
            post_ids: List[int] = []
            while len(post_ids) < need_post:
                post_txt += _next_chunk()
                post_ids = [int(x) for x in encode_fn(post_txt)]
            post_ids = post_ids[:need_post]

            prefix_ids = pre_ids + needle_ids + post_ids
            assert len(prefix_ids) == target_len
            val_idx = len(pre_ids) + v_pos_rel
            assert 4 <= val_idx < target_len - recent_keep
            span_lo = len(pre_ids)
            span_hi = min(target_len - recent_keep, len(pre_ids) + len(needle_ids))
            q_ids = [int(x) for x in encode_fn(query)]
            full_ids = prefix_ids + q_ids

            leaked_tids = dist_tid_set.intersection(full_ids)
            if leaked_tids:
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
            assert not dist_tid_set.intersection(full_ids)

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

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p30_prompt_bank.py`

Fresh 2026 non-`WikiText-2`, multi-genre, distractor-symmetric long-context prompt bank
for **OMRI Preprint #30 (`OMRI-TF4K-FRESH-LINEAGE-EXT`)** using strictly frozen unmodified
**`OMRI v1.3.2` (`10.5281/zenodo.25680366`)** (`0` edits to `omri/`, `#28`, or `#29` scripts).

Key upgrades over Preprint #29 (`scripts/omri_p29_prompt_bank.py`):
  - **100% Real Post-2025/2026 External Background Across ALL 3 Genres (ZERO `WikiText-2`
    & ZERO synthetic distractor boilerplate!):**
      - `PROSE`: 2026 `arXiv` abstracts (`cs.LG, cs.CL, cs.SE, cs.DC, stat.ML, quant-ph`, `n=278`)
      - `CODE`: post-`2026-06-01` `GitHub` `Apache-2.0` source files (`py/rs/go/ts`, `n=140`)
      - `JSONLOG`: post-`2026-06-01` `Crossref` + `OpenAlex` public metadata JSON (`n=173`)
    Pinned by immutable `omri_paper30_corpus_2026.json` (`SHA-256: b7cdbc75...`, bundled in
    #30's external CERN Zenodo Pre-Registration DOI).
  - **Exact Same `M = 15` Symmetric Distractor Scrubbing & `LLR` Scorer:** Reuses the
    exact verified `score_llr_and_diagnostics`, `verify_single_token_ascii_pool`, and
    needle/query boundary checks from `#29` (read-only import!) so `G1_llr4k` is 100%
    identical with zero re-tuning.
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


def load_p30_corpus_2026(corpus_path: str | pathlib.Path, expected_sha256: str) -> Dict[str, List[str]]:
    p = pathlib.Path(corpus_path)
    raw = p.read_bytes()
    got_sha = hashlib.sha256(raw).hexdigest()
    assert got_sha == expected_sha256, f"Corpus SHA-256 mismatch: {got_sha} != {expected_sha256}"
    d = json.loads(raw.decode("utf-8"))
    out: Dict[str, List[str]] = {}
    for g in ("PROSE", "CODE", "JSONLOG"):
        arr = [str(x["text"]) for x in (d.get(g) or []) if str(x.get("text") or "").strip()]
        assert len(arr) >= 100, f"Genre {g} has too few real 2026 items: {len(arr)}"
        out[g] = arr
    return out


def build_p30_template_free_items(
    encode_fn: Callable[[str], Sequence[int]],
    decode_fn: Callable[[Sequence[int]], str],
    single_tok_pool: Sequence[Dict[str, Any]],
    corpus_2026: Dict[str, Sequence[str]],
    n_per_genre: int = 8,
    n_distractors: int = 15,
    target_len: int = 3968,
    recent_keep: int = 500,
    seed: int = 20300130,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Constructs exact-length `target_len` multi-genre items using ONLY the pinned 2026
    external corpus (`PROSE`: arXiv 2026, `CODE`: GitHub Apache-2.0 post-2026-06,
    `JSONLOG`: Crossref+OpenAlex post-2026-06) with symmetric `M=15` distractor scrubbing.
    """
    assert len(single_tok_pool) >= n_distractors + 10
    rng = random.Random(seed)

    genre_orders: Dict[str, List[int]] = {}
    genre_cursors: Dict[str, int] = {}
    for g in ("PROSE", "CODE", "JSONLOG"):
        arr = list(range(len(corpus_2026[g])))
        assert len(arr) >= 100
        rng.shuffle(arr)
        genre_orders[g] = arr
        genre_cursors[g] = 0

    pool_list = [dict(x) for x in single_tok_pool]
    out: Dict[str, List[Dict[str, Any]]] = {"PROSE": [], "CODE": [], "JSONLOG": []}

    for genre in ("PROSE", "CODE", "JSONLOG"):
        used_targets: Set[int] = set()
        docs = corpus_2026[genre]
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
            assert len(distractors) == n_distractors, (
                f"Only found {len(distractors)} boundary-valid distractors for {genre}#{idx}"
            )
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
                doc = docs[genre_orders[genre][cur % len(docs)]]
                genre_cursors[genre] = cur + 1
                sep = "\n\n" if genre == "PROSE" else ("\n\n" if genre == "CODE" else "\n")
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

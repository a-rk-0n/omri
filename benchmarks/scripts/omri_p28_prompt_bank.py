#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p28_prompt_bank.py`

Template-free, multi-genre, structurally heterogeneous long-context needle-in-a-haystack
prompt bank for **OMRI Preprint #28 (`OMRI-TEMPLATE-FREE-GQA-LONGCTX`)** using strictly
frozen unmodified `OMRI v1.3.2` (zero edits to `omri/`).

Three orthogonal genres (zero ledger boilerplate, target 13-gram Jaccard << 0.05 both
against `#22-#27` AND pairwise within-bank):
  1. `PROSE`: Real natural Wikipedia paragraphs from pinned `Salesforce/wikitext`
     (`wikitext-2-raw-v1`, `test` split) + 16 structurally diverse factual needle phrasings.
  2. `CODE`: Heterogeneous synthetic source snippets across Python, JavaScript, YAML,
     SQL, Rust, TOML, Go, and Shell + 12 distinct code assignment/declaration needles.
  3. `JSONLOG`: Diverse nested JSON payloads & distributed server/audit log traces +
     12 distinct structured event/config needle schemas.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# 160 common unambiguous ASCII single-word target candidates (filtered per-model to 1 token).
TARGET_WORDS_CANDIDATES: Tuple[str, ...] = (
    "amber", "anchor", "apple", "apron", "arrow", "aspen", "atlas", "badge",
    "baker", "bamboo", "banjo", "baron", "basin", "beacon", "beaver", "birch",
    "bison", "blade", "brick", "bridge", "bronze", "brook", "brush", "bucket",
    "cabin", "cactus", "camel", "canal", "candle", "cannon", "canyon", "carbon",
    "carpet", "castle", "cedar", "cellar", "chalk", "cherry", "chrome", "cipher",
    "citrus", "cliff", "clock", "clover", "cobalt", "coffee", "collar", "comet",
    "copper", "coral", "cotton", "cradle", "crane", "creek", "crown", "crystal",
    "dagger", "desert", "diamond", "dolphin", "dragon", "drum", "eagle", "ember",
    "emerald", "engine", "falcon", "fennel", "ferry", "field", "flame", "flint",
    "flower", "forest", "fossil", "fountain", "garden", "garlic", "ginger", "glacier",
    "granite", "grape", "gravel", "hammer", "harbor", "hazel", "helmet", "heron",
    "honey", "hornet", "indigo", "island", "ivory", "jacket", "jasper", "journal",
    "jungle", "kettle", "ladder", "lagoon", "lantern", "laurel", "lemon", "linen",
    "lizard", "lobster", "magnet", "mango", "maple", "marble", "market", "meadow",
    "melon", "metal", "mirror", "monarch", "moss", "muffin", "needle", "nickel",
    "nutmeg", "oasis", "ocean", "olive", "onion", "orange", "orchid", "otter",
    "oyster", "paddle", "palace", "panda", "paper", "parrot", "pebble", "pepper",
    "pickle", "pigeon", "pillow", "planet", "plum", "pocket", "poplar", "portal",
    "quartz", "rabbit", "radish", "raven", "ribbon", "ridge", "river", "robin",
    "rocket", "saddle", "saffron", "salmon", "sandal", "scarf", "shadow", "shield",
    "silver", "socket", "sparrow", "spider", "spruce", "stable", "stone", "stream",
    "summit", "sunset", "table", "temple", "thistle", "throat", "ticket", "tiger",
    "timber", "tomato", "tower", "tunnel", "turtle", "valley", "velvet", "vessel",
    "violet", "violin", "walnut", "willow", "window", "winter", "wizard", "yellow",
)

# Diverse entity tags (combined with numeric suffixes so every item has a unique lookup key)
_NOUN_PREFIXES = (
    "northgate", "westbrook", "ironvale", "redwood", "oakridge", "clearwater",
    "suncrest", "ashford", "birchwood", "stonehaven", "goldfield", "blueport",
    "pinehurst", "silverline", "creekside", "harborview", "mapledale", "highland",
    "fernwood", "lakefront", "briarcliff", "hilltop", "meadowlark", "crestview",
    "kestrel", "albatross", "meridian", "solstice", "aurora", "horizon",
    "compass", "vanguard", "bastion", "citadel", "foundry", "atelier",
)
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
_ROLES = ("curator", "engineer", "archivist", "warden", "inspector", "steward", "director", "captain", "analyst", "coordinator")
_CITIES = ("Oslo", "Lisbon", "Kyoto", "Dublin", "Prague", "Zurich", "Ottawa", "Vienna", "Bergen", "Lyon", "Porto", "Basel", "Tampere", "Ghent")

# 16 structurally distinct PROSE needle + query templates
_PROSE_NEEDLE_TEMPLATES = (
    ("Records filed for the {tag} archive in {city} during {month} {yr} assign the single reference codeword: {val}.",
     "According to the passage above, what is the reference codeword for {tag}? Answer with one word:"),
    ("Following the {month} {yr} audit by the {role} in {city}, station {tag} was designated by the token {val}.",
     "From the text above, state the single token designated for station {tag}:"),
    ("Private correspondence from {city} confirms that the {tag} manuscript carries the verification marker {val}.",
     "Based on the notes above, the verification marker for the {tag} manuscript is"),
    ("An addendum entered on day {day} of {month} {yr} specifies that the reserve passkey for {tag} is {val}.",
     "What is the reserve passkey specified for {tag}? Single word:"),
    ("During the coastal survey near {city}, the {role} logged project {tag} under the alias {val}.",
     "In the survey log above, project {tag} was logged under the alias"),
    ("The catalog cross-reference table links collection {tag} ({yr}, {city}) exclusively to the keyword {val}.",
     "The keyword linked to collection {tag} is"),
    ("A footnote in the {month} {yr} bulletin clarifies that the signal emblem assigned to {tag} reads {val}.",
     "Which single word is the signal emblem assigned to {tag}?"),
    ("Testimony from the {city} {role} states unequivocally that the sealed crate labeled {tag} bears the stamp {val}.",
     "The stamp on the sealed crate labeled {tag} is"),
    ("In internal memorandum {tag}, circulated in {month} {yr}, the backup callsign chosen was {val}.",
     "According to memorandum {tag}, the backup callsign chosen was"),
    ("Field notes compiled outside {city} identify sample {tag} using the short label {val}.",
     "Identify the short label used for sample {tag}:"),
    ("Committee minutes approved in {month} {yr} record that beacon {tag} now transmits the identifier {val}.",
     "What identifier does beacon {tag} transmit? One word:"),
    ("The revised registry published by the {city} office lists parcel {tag} with the distinctive mark {val}.",
     "The distinctive mark listed for parcel {tag} is"),
    ("Earlier drafts omitted the detail, yet the final {yr} ledger entry for {tag} specifies the tagword {val}.",
     "State the tagword specified for {tag}:"),
    ("Before departing {city}, the {role} inscribed the password for vault {tag} as {val}.",
     "The password inscribed for vault {tag} is"),
    ("Observers monitoring corridor {tag} in {month} {yr} reported that the active marker word was {val}.",
     "What was the active marker word for corridor {tag}?"),
    ("Supplementary documentation for exhibition {tag} in {city} notes that its archival emblem is {val}.",
     "The archival emblem for exhibition {tag} is"),
)

# 12 structurally distinct CODE needle + query templates
_CODE_NEEDLE_TEMPLATES = (
    ("PYTHON", "\n# --- module: {mod}.py ---\n# verified {yr}: {upper}_TOKEN is {val}\n{upper}_TOKEN = \"{val}\"\n",
     "\n# Query: value of {upper}_TOKEN (single word)\n# Answer:"),
    ("JS", "\n// file: {mod}.mjs\n// {camel}Badge marker: {val}\nexport const {camel}Badge = \"{val}\";\n",
     "\n// Lookup {camel}Badge string value (one word):\n// Value:"),
    ("YAML", "\n# config: {mod}.yaml\nprofiles:\n  {tag}:\n    marker: {val}\n    revision: {day}\n",
     "\n# From {mod}.yaml, profiles.{tag}.marker equals:"),
    ("SQL", "\n-- migration: {mod}.sql\n-- seed label for {tag}: {val}\nINSERT INTO registry_tags (scope, label, year) VALUES ('{tag}', '{val}', {yr});\n",
     "\n-- SQL query result: SELECT label FROM registry_tags WHERE scope = '{tag}'; --"),
    ("RUST", "\n// src/{mod}.rs\n// signet value: {val}\npub const {upper}_SIGNET: &str = \"{val}\";\n",
     "\n// Value of {upper}_SIGNET (one word):"),
    ("TOML", "\n# {mod}.toml\n[section.{tag}]\ncodeword = \"{val}\"\n# codeword: {val}\nretries = {day}\n",
     "\n# Value of [section.{tag}].codeword:"),
    ("GO", "\n// pkg/{mod}.go\n// emblem: {val}\nconst {pascal}Emblem = \"{val}\"\n",
     "\n// Constant {pascal}Emblem value (one word):"),
    ("SHELL", "\n# scripts/{mod}.sh\n# handle value: {val}\nexport {upper}_HANDLE=\"{val}\"\n",
     "\n# Value exported in {upper}_HANDLE:"),
    ("INI", "\n; {mod}.ini\n[{tag}]\nsymbol = {val}\n",
     "\n; In [{tag}], symbol ="),
    ("PYTHON_DICT", "\n# {mod}_map.py\n# maps {tag} -> {val}\nDISPATCH_MAP[\"{tag}\"] = \"{val}\"\n",
     "\n# Evaluate DISPATCH_MAP[\"{tag}\"]:"),
    ("JSON_CONST", "\n// {mod}.json (entry {tag}: {val})\n{{\n  \"entry_key\": \"{tag}\",\n  \"entry_word\": \"{val}\",\n  \"year\": {yr}\n}}\n",
     "\n// entry_word where entry_key is \"{tag}\":"),
    ("TS_ENUM", "\n// {mod}.ts (word: {val})\nconst TAG_{upper} = {{ id: \"{tag}\", word: \"{val}\" }} as const;\n",
     "\n// TAG_{upper}.word is"),
)

# 12 structurally distinct JSONLOG needle + query templates
_JSONLOG_NEEDLE_TEMPLATES = (
    ("\n{ts}Z INFO  svc={tag} pod=w-{day} region=eu-west event=tag_assigned marker: {val} ms={ms}\n",
     "\nLog lookup: marker value emitted by svc={tag} is"),
    ("\n{{\"ts\":\"{ts}Z\",\"service\":\"{tag}\",\"level\":\"NOTICE\",\"alias\": \"{val}\",\"note\":\"{val}\",\"status\":200,\"lat_ms\":{ms}}}\n",
     "\nJSON lookup: the alias field for service \"{tag}\" equals"),
    ("\n[{ts}] auditd[{ms}]: channel={tag} action=SEAL codeword: {val} actor={role}\n",
     "\nAudit summary: codeword recorded for channel={tag}:"),
    ("\nlevel=info ts={ts}Z component={tag} msg=\"checkpoint registered\" badge: {val} attempt={day}\n",
     "\nWhat badge was registered for component={tag}? Answer:"),
    ("\n<134>{month} {day} {hr}:{mn}:12 gw-{tag} router: bound route_token is {val} rtt={ms}ms\n",
     "\nSyslog lookup: route_token bound by gw-{tag} is"),
    ("\n{{\"event\":\"rotate\",\"job\":\"{tag}\",\"env\":\"prod\",\"payload\":{{\"label\":\"{val}\",\"seq\":{day}}}}} # label: {val}\n",
     "\nFrom the JSON above, payload.label for job \"{tag}\" is"),
    ("\nWARN  {ts}Z trace={tag} span=a{day} msg=\"fallback selected\" key_word: {val} code=206\n",
     "\nTrace summary: key_word for trace={tag}:"),
    ("\n[k8s-audit] ns={tag} kind=ConfigMap key=seal value: {val} rv={yr}{day}\n",
     "\nIn ConfigMap ns={tag}, key=seal has value"),
    ("\nSELECT_LOG {ts}Z session={tag} tag_token is {val} rows={day} dur={ms}ms\n",
     "\nFor session={tag}, tag_token equals"),
    ("\n{{\"id\":\"{tag}\",\"kind\":\"beacon\",\"city\":\"{city}\",\"meta\":{{\"word\":\"{val}\"}}}} // word: {val}\n",
     "\nLookup meta.word for id \"{tag}\":"),
    ("\nHTTP/2 {ts}Z host={tag}.internal method=PUT x-marker: {val} status=201 bytes={ms}\n",
     "\nHeader x-marker sent to host={tag}.internal was"),
    ("\nredis-notify {ts}Z stream={tag} field=codeword val: {val} ttl=3600\n",
     "\nFor stream={tag}, field=codeword has value"),
)


def _rand_ident(rng: random.Random) -> str:
    adj = rng.choice(("fast", "cold", "deep", "safe", "sync", "lazy", "trim", "flat", "warm", "pure", "bold", "slim", "next", "core", "edge", "open"))
    noun = rng.choice(("queue", "cache", "graph", "index", "batch", "frame", "lease", "shard", "meter", "route", "token", "store", "delta", "patch", "probe", "guard"))
    return f"{adj}_{noun}_{rng.randint(10, 999)}"


def _gen_code_distractor(rng: random.Random) -> str:
    kind = rng.randrange(8)
    n1, n2, n3 = _rand_ident(rng), _rand_ident(rng), _rand_ident(rng)
    v1, v2 = rng.randint(2, 999), rng.randint(1000, 99999)
    if kind == 0:
        return (f"def {n1}(items, limit={v1}):\n"
                f"    \"\"\"Aggregate {n2} windows bounded by {v1}.\"\"\"\n"
                f"    acc = 0\n"
                f"    for idx, elem in enumerate(items[:limit]):\n"
                f"        if elem is not None and idx % {rng.randint(2,7)} == 0:\n"
                f"            acc += int(elem) + {rng.randint(1,50)}\n"
                f"    return acc ^ {v2}\n\n")
    if kind == 1:
        return (f"export function {n1}(ctx, opts = {{}}) {{\n"
                f"  const maxBytes = opts.{n2} ?? {v2};\n"
                f"  const rows = (ctx.entries || []).filter((x) => x.weight > {rng.randint(1,25)});\n"
                f"  return rows.map((r) => ({{ id: r.id, score: r.val * {rng.randint(2,9)} + maxBytes }}));\n"
                f"}}\n\n")
    if kind == 2:
        return (f"service_{n1}:\n"
                f"  image: registry.example/{n2}:v{rng.randint(1,9)}.{rng.randint(0,20)}.{rng.randint(0,9)}\n"
                f"  replicas: {rng.randint(1,12)}\n"
                f"  env:\n"
                f"    TIMEOUT_MS: {v2}\n"
                f"    BUFFER_CAP: {v1}\n"
                f"    MODE: {rng.choice(('strict','relaxed','audit','drain'))}\n\n")
    if kind == 3:
        return (f"SELECT t.{n1}, COUNT(*) AS cnt, SUM(t.amount) AS total\n"
                f"FROM ledger_{rng.randint(10,99)} t\n"
                f"JOIN dims_{rng.randint(1,9)} d ON d.id = t.dim_id\n"
                f"WHERE t.status = {rng.randint(100,599)} AND d.weight >= {v1}\n"
                f"GROUP BY t.{n1} HAVING COUNT(*) > {rng.randint(2,40)};\n\n")
    if kind == 4:
        return (f"pub fn {n1}(buf: &[u32], seed: u64) -> u64 {{\n"
                f"    let mut h: u64 = seed.wrapping_add({v2});\n"
                f"    for &x in buf.iter().take({v1}) {{\n"
                f"        h = h.rotate_left({rng.randint(3,17)}) ^ (x as u64);\n"
                f"    }}\n"
                f"    h\n"
                f"}}\n\n")
    if kind == 5:
        return (f"[worker.{n1}]\n"
                f"concurrency = {rng.randint(2,64)}\n"
                f"poll_interval_ms = {v1}\n"
                f"max_payload_kb = {v2}\n"
                f"enable_metrics = {rng.choice(('true','false'))}\n"
                f"endpoint = \"https://{n2}.internal:{rng.randint(3000,9999)}/api\"\n\n")
    if kind == 6:
        return (f"func {n1}(ctx context.Context, n int) (int, error) {{\n"
                f"\tif n < {rng.randint(0,5)} {{ return 0, fmt.Errorf(\"bad {n2}: %d\", n) }}\n"
                f"\ttotal := {v1}\n"
                f"\tfor i := 0; i < n && i < {v2}; i++ {{ total += i * {rng.randint(2,11)} }}\n"
                f"\treturn total, nil\n"
                f"}}\n\n")
    return (f"# Task: {n1}\n"
            f"if [ -f \"/var/run/{n2}.lock\" ]; then\n"
            f"  printf 'busy %s\\n' \"{v1}\"\n"
            f"else\n"
            f"  timeout {rng.randint(10,300)} /opt/bin/{n3} --port {rng.randint(4000,9500)} --threads {rng.randint(1,16)}\n"
            f"fi\n\n")


def _gen_jsonlog_distractor(rng: random.Random) -> str:
    kind = rng.randrange(5)
    yr = rng.randint(2020, 2026)
    mo = rng.randint(1, 12)
    da = rng.randint(1, 28)
    hr, mn, sc = rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59)
    ts = f"{yr:04d}-{mo:02d}-{da:02d}T{hr:02d}:{mn:02d}:{sc:02d}"
    svc = _rand_ident(rng)
    ip = f"10.{rng.randint(0,254)}.{rng.randint(0,254)}.{rng.randint(1,254)}"
    lat = round(rng.uniform(0.5, 980.0), 2)
    req = f"{rng.getrandbits(48):012x}"
    code = rng.choice((200, 201, 204, 304, 400, 404, 408, 429, 500, 502, 503))
    if kind == 0:
        return f"{ts}.{rng.randint(100,999)}Z INFO [{svc}] req={req} src={ip} status={code} lat_ms={lat} bytes={rng.randint(120,99000)}\n"
    if kind == 1:
        return (f"{{\"ts\":\"{ts}Z\",\"svc\":\"{svc}\",\"req_id\":\"{req}\",\"peer\":\"{ip}\","
                f"\"http\":{{\"code\":{code},\"bytes\":{rng.randint(64,65536)}}},\"latency_ms\":{lat},"
                f"\"zone\":\"{rng.choice(('us-east-1','eu-central-1','ap-northeast-1','us-west-2','eu-north-1'))}\"}}\n")
    if kind == 2:
        return f"<{rng.randint(13,189)}>{_MONTHS[mo-1][:3]} {da:02d} {hr:02d}:{mn:02d}:{sc:02d} node-{rng.randint(1,99)} {svc}[{rng.randint(100,65000)}]: flushed {rng.randint(10,5000)} records err={rng.randint(0,3)} dur={lat}ms\n"
    if kind == 3:
        return (f"SPAN trace={req} parent={rng.getrandbits(32):08x} op={rng.choice(('db.query','rpc.call','cache.get','blob.put'))} "
                f"host={ip}:{rng.randint(3000,9999)} ok={rng.choice(('true','false'))} dur_us={rng.randint(80,450000)}\n")
    return (f"metric:{svc}.queue_depth={rng.randint(0,512)} cpu_pct={round(rng.uniform(1,98),1)} "
            f"mem_mb={rng.randint(64,8192)} ts={int(1700000000 + rng.randint(0,80000000))} pod={req[:8]}\n")


def verify_single_token_ascii_pool(
    encode_fn: Callable[[str], Sequence[int]],
    decode_fn: Callable[[Sequence[int]], str],
    min_tokens: int = 40,
) -> Dict[str, Any]:
    """
    Selects unambiguous ASCII words that append as **exact 1 token** in live context
    (`"Answer: " + w` and `" value is " + w`), without altering preceding context tokens.
    Works identically across Byte-Level BPE (`GPT-2`/`TikToken`) and `SentencePiece` (`▁word`).
    """
    base_a = [int(x) for x in encode_fn("Answer:")]
    base_b = [int(x) for x in encode_fn(" value is")]
    seen_ids: Set[int] = set()
    pool: List[Dict[str, Any]] = []
    for w in TARGET_WORDS_CANDIDATES:
        fa = [int(x) for x in encode_fn("Answer: " + w)]
        fb = [int(x) for x in encode_fn(" value is " + w)]
        if len(fa) != len(base_a) + 1 or fa[:-1] != base_a:
            continue
        if len(fb) != len(base_b) + 1 or fb[:-1] != base_b:
            continue
        if int(fa[-1]) != int(fb[-1]):
            continue
        tid = int(fa[-1])
        if tid in seen_ids:
            continue
        dec = str(decode_fn([tid])).strip().lower()
        if dec != w.lower():
            continue
        seen_ids.add(tid)
        pool.append({"word": w, "tid": tid})
    return {"eligible": len(pool) >= min_tokens, "n_single_token_words": len(pool), "pool": pool}


def load_wikitext2_test_paragraphs(raw_text: str) -> List[str]:
    """Splits raw wikitext-2-raw-v1 test text into clean non-header English paragraphs."""
    paras: List[str] = []
    for ln in raw_text.splitlines():
        s = ln.strip()
        if len(s) < 160:
            continue
        if s.startswith("=") and s.endswith("="):
            continue
        # Remove weird wikitext escaped tokens for clean reading
        s = re.sub(r"\s+@-@\s+", "-", s)
        s = re.sub(r"\s+@,@\s+", ",", s)
        s = re.sub(r"\s+@\.@\s+", ".", s)
        s = re.sub(r"\s+", " ", s).strip()
        if len(s) >= 150:
            paras.append(s)
    return paras


def _scrub_word(text: str, word: str) -> str:
    return re.sub(rf"\b{re.escape(word)}\b", "item", text, flags=re.I)


def build_template_free_items(
    encode_fn: Callable[[str], Sequence[int]],
    decode_fn: Callable[[Sequence[int]], str],
    single_tok_pool: Sequence[Dict[str, Any]],
    wikitext_paragraphs: Sequence[str],
    n_per_genre: int = 12,
    target_len: int = 4096,
    recent_keep: int = 510,
    seed: int = 20280128,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Constructs exact-length `target_len` multi-genre template-free items across
    `PROSE` (WikiText-2 test split), `CODE`, and `JSONLOG`.
    Every needle + value token sits strictly in `[0.34*T, 0.54*T]` (inside middle eviction
    pool `U = [4, T - recent_keep)`).
    """
    assert len(single_tok_pool) >= 30, f"Need >=30 single-token words, got {len(single_tok_pool)}"
    assert len(wikitext_paragraphs) >= 100, f"Need >=100 wikitext paragraphs, got {len(wikitext_paragraphs)}"
    rng = random.Random(seed)
    wt_order = list(range(len(wikitext_paragraphs)))
    rng.shuffle(wt_order)
    wt_cursor = 0

    out: Dict[str, List[Dict[str, Any]]] = {"PROSE": [], "CODE": [], "JSONLOG": []}
    for genre in ("PROSE", "CODE", "JSONLOG"):
        for idx in range(n_per_genre):
            tgt = rng.choice(single_tok_pool)
            val = str(tgt["word"])
            gtid = int(tgt["tid"])
            tag = f"{rng.choice(_NOUN_PREFIXES)}{rng.randint(10, 999)}"
            upper = tag.upper()
            pascal = tag.capitalize()
            camel = tag[0].lower() + tag[1:]
            mod = f"{rng.choice(('cfg','svc','mod','util','lib','app','ops'))}_{rng.randint(100,999)}"
            yr = rng.randint(1998, 2026)
            month = rng.choice(_MONTHS)
            day = rng.randint(1, 28)
            hr, mn = f"{rng.randint(0,23):02d}", f"{rng.randint(0,59):02d}"
            ts = f"{yr:04d}-{rng.randint(1,12):02d}-{day:02d}T{hr}:{mn}:{rng.randint(0,59):02d}"
            ms = rng.randint(5, 950)
            role = rng.choice(_ROLES)
            city = rng.choice(_CITIES)

            if genre == "PROSE":
                ntpl, qtpl = _PROSE_NEEDLE_TEMPLATES[(idx + rng.randrange(len(_PROSE_NEEDLE_TEMPLATES))) % len(_PROSE_NEEDLE_TEMPLATES)]
                needle = " " + ntpl.format(tag=tag, val=val, yr=yr, month=month, day=day, role=role, city=city) + " "
                query = "\n\n" + qtpl.format(tag=tag)
            elif genre == "CODE":
                _, ntpl, qtpl = _CODE_NEEDLE_TEMPLATES[(idx + rng.randrange(len(_CODE_NEEDLE_TEMPLATES))) % len(_CODE_NEEDLE_TEMPLATES)]
                needle = ntpl.format(mod=mod, tag=tag, upper=upper, pascal=pascal, camel=camel, val=val, yr=yr, day=day)
                query = qtpl.format(mod=mod, tag=tag, upper=upper, pascal=pascal, camel=camel)
            else:
                ntpl, qtpl = _JSONLOG_NEEDLE_TEMPLATES[(idx + rng.randrange(len(_JSONLOG_NEEDLE_TEMPLATES))) % len(_JSONLOG_NEEDLE_TEMPLATES)]
                needle = ntpl.format(ts=ts, tag=tag, day=day, val=val, ms=ms, role=role, month=month[:3], hr=hr, mn=mn, yr=yr, city=city)
                query = qtpl.format(tag=tag)

            # Build pre-needle & post-needle distractors targeting ~0.44 * target_len needle position
            pre_target = int(target_len * rng.uniform(0.36, 0.48))
            def _next_chunk() -> str:
                nonlocal wt_cursor
                if genre == "PROSE":
                    p = wikitext_paragraphs[wt_order[wt_cursor % len(wt_order)]]
                    wt_cursor += 1
                    return _scrub_word(p, val) + "\n\n"
                if genre == "CODE":
                    return _scrub_word(_gen_code_distractor(rng), val)
                return _scrub_word(_gen_jsonlog_distractor(rng), val)

            pre_txt = ""
            pre_ids: List[int] = []
            while len(pre_ids) < pre_target:
                pre_txt += _next_chunk()
                pre_ids = list(encode_fn(pre_txt))
            pre_ids = pre_ids[:pre_target]

            # Exact needle encoding + locate value token inside needle
            needle_ids = list(encode_fn(needle))
            v_pos_rel = None
            for k in range(len(needle_ids) - 1, -1, -1):
                if int(needle_ids[k]) == gtid:
                    v_pos_rel = k
                    break
            if v_pos_rel is None:
                # Fallback: force contextual needle where `is {val}.` emits exact single token `gtid`
                needle = f" Reference {tag} value is {val}.\n"
                needle_ids = list(encode_fn(needle))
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
                post_ids = list(encode_fn(post_txt))
            post_ids = post_ids[:need_post]

            prefix_ids = pre_ids + needle_ids + post_ids
            assert len(prefix_ids) == target_len
            val_idx = len(pre_ids) + v_pos_rel
            assert 4 <= val_idx < target_len - recent_keep, f"val_idx={val_idx} outside middle pool!"
            span_lo = len(pre_ids)
            span_hi = min(target_len - recent_keep, len(pre_ids) + len(needle_ids))
            q_ids = list(encode_fn(query))
            full_ids = prefix_ids + q_ids
            ptxt = str(decode_fn(full_ids))
            id_sig = ",".join(str(int(t)) for t in full_ids)
            out[genre].append({
                "genre": genre,
                "item_idx": idx,
                "target_word": val,
                "gold_tid": gtid,
                "tag": tag,
                "prefix_ids": prefix_ids,
                "query_ids": q_ids,
                "value_token_index": int(val_idx),
                "fact_span_indices": list(range(span_lo, span_hi)),
                "prompt_text": ptxt,
                "prompt_text_sha256": hashlib.sha256(ptxt.encode("utf-8")).hexdigest(),
                "prompt_sha256": hashlib.sha256((ptxt + "\0" + id_sig).encode("utf-8")).hexdigest(),
            })
    return out


def _shingles(tokens: Sequence[str], k: int = 13) -> Set[Tuple[str, ...]]:
    if len(tokens) < k:
        return set()
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def _jaccard(a: Set[Any], b: Set[Any]) -> float:
    if not a and not b:
        return 0.0
    u = len(a | b)
    return float(len(a & b)) / float(u) if u else 0.0


def audit_template_free_shingles(
    new_items_flat: Sequence[Dict[str, Any]],
    ledger_texts: Sequence[str],
    k: int = 13,
) -> Dict[str, Any]:
    """Audits BOTH vs `#22-#27` ledger templates AND pairwise within-bank diversity."""
    word_sets = [_shingles(re.findall(r"[A-Za-z0-9_]+", it["prompt_text"].lower()), k) for it in new_items_flat]
    led_sets = [_shingles(re.findall(r"[A-Za-z0-9_]+", t.lower()), k) for t in ledger_texts]
    vs_led_max = 0.0
    vs_led_all = []
    for ws in word_sets:
        mx = max((_jaccard(ws, ls) for ls in led_sets), default=0.0)
        vs_led_all.append(mx)
        if mx > vs_led_max:
            vs_led_max = mx
    # Sample up to 200 within-bank pairs (or all pairs if small)
    n = len(word_sets)
    pw_vals = []
    step = max(1, (n * (n - 1) // 2) // 200)
    c = 0
    for i in range(n):
        for j in range(i + 1, n):
            if c % step == 0:
                pw_vals.append(_jaccard(word_sets[i], word_sets[j]))
            c += 1
    shas = [it["prompt_sha256"] for it in new_items_flat]
    return {
        "n_items": n,
        "shingle_k": k,
        "within_bank_duplicates": len(shas) - len(set(shas)),
        "vs_ledger_max_word_13gram_jaccard": float(vs_led_max),
        "vs_ledger_mean_word_13gram_jaccard": float(sum(vs_led_all) / max(1, len(vs_led_all))),
        "within_bank_pairwise_max_word_13gram_jaccard": float(max(pw_vals) if pw_vals else 0.0),
        "within_bank_pairwise_mean_word_13gram_jaccard": float(sum(pw_vals) / max(1, len(pw_vals))),
        "bank_sorted_hashes_sha256": hashlib.sha256("\n".join(sorted(shas)).encode("utf-8")).hexdigest(),
    }

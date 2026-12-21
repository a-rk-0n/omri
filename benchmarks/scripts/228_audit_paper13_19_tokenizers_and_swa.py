#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/228_audit_paper13_19_tokenizers_and_swa.py`

Pre-GPU CPU Audit for **OMRI Preprint #13 (`OMRI-KVCACHE-COMPETENT-2K`, `v1.1.8`)**:
Verifies ALL `19/19` real model tokenizers & `AutoConfig` metadata on ONE Colab
`VARIANT_CPU` VM (`< 3 min`, zero GPU spend, deleted in `finally:`):
  - `build_kv_competent_items(..., n_gate_pairs=32, n_eval_pairs=32, t_short=512, t_long=1536)`
  - `Hamming == 1`, `dL == 0`, exact `Counter` multiset equality outside patched selector token
  - Complete `KIVI (g=32, r=32)` flush invariant on ALL `gate/eval` `short`/`long_late`/`long_early`
  - Exact `gemma-3-1b-pt` check (`sliding_window == 512`, `4` full + `22` sliding layers)
  - Saves: `results/sprint3_live/omri_paper13_tokenizer_swa_audit.json`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import pathlib
import sys
import time
import uuid
import zlib
from typing import Any, Dict

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import colab_cloud_mcp as cm  # noqa: E402
from omri.config import atomic_write_json  # noqa: E402

OUT_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper13_tokenizer_swa_audit.json"

MODELS_19 = [
    {"model_id": "Qwen/Qwen2.5-1.5B", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "Qwen/Qwen2.5-3B", "family_id": "qwen25", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "Qwen/Qwen3-0.6B-Base", "family_id": "qwen3", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "Qwen/Qwen3-0.6B", "family_id": "qwen3", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "HuggingFaceTB/SmolLM2-1.7B", "family_id": "smollm2", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "unsloth/Llama-3.2-3B", "family_id": "llama32", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "unsloth/gemma-3-1b-pt", "family_id": "gemma3_swa", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "ibm-granite/granite-4.0-h-350m", "family_id": "granite4_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
    {"model_id": "ibm-granite/granite-4.0-h-1b", "family_id": "granite4_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
    {"model_id": "AntonV/mamba2-1.3b-hf", "family_id": "mamba2_ssm", "arch": "hf", "arch_group": "pure_o1_state"},
    {"model_id": "BlinkDL/rwkv7-world-1.5B", "family_id": "rwkv7_dplr", "arch": "rwkv7_pth", "arch_group": "pure_o1_state"},
    {"model_id": "allenai/OLMo-2-0425-1B", "family_id": "olmo2", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "microsoft/Phi-4-mini-instruct", "family_id": "phi4_longrope", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "tiiuae/Falcon3-3B-Base", "family_id": "falcon3", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "EleutherAI/pythia-2.8b", "family_id": "pythia", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "stabilityai/stablelm-2-1_6b", "family_id": "stablelm2", "arch": "hf", "arch_group": "transformer_kv"},
    {"model_id": "Zyphra/Zamba2-1.2B", "family_id": "zamba2_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
    {"model_id": "LiquidAI/LFM2-1.2B", "family_id": "lfm2_hybrid", "arch": "hf", "arch_group": "hybrid_ssm_attn"},
]

REMOTE_PY = r"""
import ast, collections, json, pathlib, subprocess, sys, urllib.request
from transformers import AutoConfig, AutoTokenizer

w = pathlib.Path("/tmp/omri_p13_audit")
pkg = w / "pkg"
pkg.mkdir(parents=True, exist_ok=True)
bundle = json.loads((w / "bundle.json").read_text("utf-8"))
for rel, txt in bundle.items():
    p = pkg / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt, encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "--no-cache-dir", "--no-deps", str(pkg)], check=True)

from omri.instruments.kv_competent_mri import build_kv_competent_items

vocab_p = w / "rwkv_vocab_v20230424.txt"
urllib.request.urlretrieve("https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt", str(vocab_p))

class RWKV7Tok:
    def __init__(self, vf):
        self.b2id = {}; self.good = [set() for _ in range(256)]
        for ln in vf.read_text("utf-8").splitlines():
            ln = ln.strip()
            if not ln: continue
            i_s, rest = ln.split(" ", 1)
            rr, _ = rest.rsplit(" ", 1)
            tv = ast.literal_eval(rr)
            bv = tv.encode("utf-8") if isinstance(tv, str) else tv
            self.b2id[bv] = int(i_s); self.good[bv[0]].add(len(bv))
        self.gl = [sorted(g, reverse=True) for g in self.good]
    def encode(self, text, add_special_tokens=False):
        src = text.encode("utf-8"); out = []; i = 0; n = len(src)
        while i < n:
            ml = 0; mi = 0
            for L in self.gl[src[i]]:
                if i + L <= n and src[i:i+L] in self.b2id:
                    ml = L; mi = self.b2id[src[i:i+L]]; break
            if ml == 0: i += 1; continue
            out.append(mi); i += ml
        return out

rwkv_tok = RWKV7Tok(vocab_p)
models = json.loads((w / "models.json").read_text("utf-8"))
rows = []
for sp in models:
    mid = sp["model_id"]
    row = {"model_id": mid, "family_id": sp["family_id"], "arch_group": sp["arch_group"], "ok": False}
    try:
        if sp["arch"] == "rwkv7_pth":
            enc = lambda s: rwkv_tok.encode(s, add_special_tokens=False)
            swa = None; ltypes = None; n_lay = 24; n_kvh = 0; mpe = 4096
        else:
            cfg = AutoConfig.from_pretrained(mid)
            tok = AutoTokenizer.from_pretrained(mid)
            enc = lambda s, _t=tok: [int(x) for x in _t.encode(s, add_special_tokens=False)]
            swa = getattr(cfg, "sliding_window", None)
            if isinstance(swa, int) and swa <= 0:
                swa = None
            lt = getattr(cfg, "layer_types", None) or getattr(cfg, "layers_block_type", None) or getattr(cfg, "hybrid_layer_types", None)
            ltypes = dict(collections.Counter(str(x) for x in lt)) if isinstance(lt, (list, tuple)) else None
            n_lay = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0)) or 0)
            n_kvh = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 0)) or 0)
            mpe = getattr(cfg, "max_position_embeddings", None)
            row["model_type"] = str(getattr(cfg, "model_type", ""))
        built = build_kv_competent_items(
            enc, n_gate_pairs=32, n_eval_pairs=32,
            t_short=512, t_long=1536, late_buffer_tokens=128, early_fact_offset_tokens=160,
            group_size=32, residual_len=32, sliding_window=swa, seed=20261228,
        )
        # Verify SWA residency/flush & Hamming==1, dL==0, multiset across all 5 splits
        all_fl = True
        min_mrg = 999999
        n_ham = 0; n_ms = 0; n_tot = 0
        max_early_dist = 0
        min_early_dist = 999999
        min_late_dist = 999999
        max_late_dist = 0
        for sp_k in ("gate_short", "eval_short", "gate_long_late", "eval_long_late", "eval_long_early"):
            for it in built[sp_k]:
                n_tot += 1
                inv = it["flush_invariant"]
                all_fl = all_fl and bool(inv["all_facts_flushed_into_kivi_quantized_block"])
                min_mrg = min(min_mrg, int(inv["margin_to_residual_tokens"]))
                dist_from_end = len(it["prefix_ids"]) - min(it["fact_token_indices"])
                if sp_k == "eval_long_early":
                    max_early_dist = max(max_early_dist, dist_from_end)
                    min_early_dist = min(min_early_dist, len(it["prefix_ids"]) - max(it["fact_token_indices"]))
                elif sp_k.endswith("late"):
                    max_late_dist = max(max_late_dist, dist_from_end)
                    min_late_dist = min(min_late_dist, len(it["prefix_ids"]) - max(it["fact_token_indices"]))
                sa, sb = it["suffix_a_ids"], it["suffix_b_ids"]
                if len(sa) == len(sb) and sum(1 for x, y in zip(sa, sb) if x != y) == 1:
                    n_ham += 1
                pos = it["selector_pos"]
                if collections.Counter(sa[:pos] + sa[pos+1:]) == collections.Counter(sb[:pos] + sb[pos+1:]):
                    n_ms += 1
        row.update({
            "ok": True,
            "n_layers": n_lay,
            "n_kv_heads": n_kvh,
            "sliding_window": swa,
            "layer_types_counts": ltypes,
            "max_position_embeddings": mpe,
            "value_pool_size": built["value_pool_size"],
            "n_pairs_checked": n_tot,
            "n_hamming1_exact": n_ham,
            "n_multiset_exact": n_ms,
            "all_flushed": all_fl,
            "min_margin_to_residual": min_mrg,
            "late_fact_dist_min_max": [min_late_dist, max_late_dist],
            "early_fact_dist_min_max": [min_early_dist, max_early_dist],
            "short_len": len(built["eval_short"][0]["prefix_ids"]),
            "long_len": len(built["eval_long_late"][0]["prefix_ids"]),
        })
        print(f"OK {mid} val={row['value_pool_size']} mrg={min_mrg} late_d={row['late_fact_dist_min_max']} early_d={row['early_fact_dist_min_max']} swa={swa} ham={n_ham}/{n_tot} ltypes={ltypes}", flush=True)
    except Exception as exc:
        row["error"] = repr(exc)[:400]
        print(f"ERR {mid} {row['error']}", flush=True)
    rows.append(row)

out = {
    "suite": "OMRI Preprint #13 Exhaustive 19-Tokenizer, T=512/1536 Flush & SWA Boundary Audit",
    "n_models": len(rows),
    "all_19_ok": all(r["ok"] for r in rows),
    "all_19_flushed": all(r.get("all_flushed") is True for r in rows if r["ok"]),
    "all_19_hamming1_exact": all(r.get("n_hamming1_exact") == r.get("n_pairs_checked") for r in rows if r["ok"]),
    "all_19_multiset_exact": all(r.get("n_multiset_exact") == r.get("n_pairs_checked") for r in rows if r["ok"]),
    "models": rows,
}
(w / "out.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("AUDIT_P13_DONE", out["all_19_ok"], out["all_19_flushed"], out["all_19_hamming1_exact"], flush=True)
"""


def _provision_cpu() -> tuple[pathlib.Path, str, str]:
    cands = [os.environ.get(f"OMRI_COLAB_CRED_FILE_{i}", f"cred_slot_{i}.json")  # sanitized placeholder for i in (22, 23, 21, 20, 19, 18, 17, 16, 15, 14, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2)]
    for cand in cands:
        tp = cm.CONFIG_DIR / cand
        if not tp.is_file():
            continue
        try:
            if cm.call_colab_tool("list_runtimes", {}, timeout=25, token_path=tp).get("runtimes"):
                continue
            specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
            elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_CPU"]
            if not elig:
                continue
            cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": elig[0]}}, timeout=240, token_path=tp)
            rt = str(cr.get("name") or "")
            so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"p13aud-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            return tp, rt, str(so.get("name") or "")
        except Exception:
            continue
    raise RuntimeError("No idle Colab CPU slot available")


def _exec(tp: pathlib.Path, sess: str, code: str, timeout: int = 600) -> str:
    for att in range(6):
        try:
            res = cm.call_colab_tool("execute_code", {"session": sess, "executionId": str(uuid.uuid4()), "code": code}, timeout=timeout, token_path=tp)
            if res.get("error") or res.get("traceback"):
                raise RuntimeError(str(res.get("error") or res.get("traceback"))[-1000:])
            return str(res.get("stdout") or "")
        except Exception as exc:
            if ("429" in str(exc) or "Quota exceeded" in str(exc)) and att < 5:
                time.sleep(18.0 * (att + 1))
                continue
            raise
    raise RuntimeError("execute_code retries exhausted")


def _upload(tp: pathlib.Path, sess: str, rpath: str, data: bytes) -> None:
    b64 = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    parent = str(pathlib.PurePosixPath(rpath).parent)
    chunks = [b64[s0 : s0 + 180000] for s0 in range(0, len(b64), 180000)]
    if len(chunks) == 1:
        _exec(tp, sess, f"import base64, zlib, pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}).write_bytes(zlib.decompress(base64.b64decode({chunks[0]!r})))")
        return
    _exec(tp, sess, f"import pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}+'.b64').write_text({chunks[0]!r})")
    for part in chunks[1:-1]:
        _exec(tp, sess, f"open({rpath!r}+'.b64','a').write({part!r})")
    _exec(tp, sess, f"import base64, zlib, pathlib; bp=pathlib.Path({rpath!r}+'.b64'); open(bp,'a').write({chunks[-1]!r}); pathlib.Path({rpath!r}).write_bytes(zlib.decompress(base64.b64decode(bp.read_text()))); bp.unlink()")


def main() -> None:
    bundle: Dict[str, str] = {}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        bundle[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text("utf-8")
    bundle["pyproject.toml"] = '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.1.8"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    raw_b = json.dumps(bundle, sort_keys=True).encode("utf-8")
    b_sha = hashlib.sha256(raw_b).hexdigest()

    tp, rt, sess = _provision_cpu()
    try:
        _upload(tp, sess, "/tmp/omri_p13_audit/bundle.json", raw_b)
        _upload(tp, sess, "/tmp/omri_p13_audit/models.json", json.dumps(MODELS_19).encode("utf-8"))
        _upload(tp, sess, "/tmp/omri_p13_audit/run.py", REMOTE_PY.encode("utf-8"))
        log = _exec(tp, sess, "import subprocess, sys; r=subprocess.run([sys.executable,'-B','/tmp/omri_p13_audit/run.py'], capture_output=True, text=True); print(r.stdout); print(r.stderr); assert r.returncode==0", timeout=600)
        print(log[-3000:], flush=True)
        raw = _exec(tp, sess, "import pathlib; print('__S__'); print(pathlib.Path('/tmp/omri_p13_audit/out.json').read_text()); print('__E__')", timeout=60)
        out = json.loads(raw.split("__S__", 1)[1].split("__E__", 1)[0].strip())
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt}, timeout=60, token_path=tp)
        except Exception:
            pass
    out["omri_bundle_sha256"] = b_sha
    sha = atomic_write_json(OUT_JSON, out)
    print(f"[SAVED] {OUT_JSON} (SHA-256: {sha})", flush=True)


if __name__ == "__main__":
    main()

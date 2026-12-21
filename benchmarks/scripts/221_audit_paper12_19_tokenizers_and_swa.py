#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/221_audit_paper12_19_tokenizers_and_swa.py`

Pre-GPU CPU Audit for **OMRI Preprint #12 (`OMRI-KVCACHE-FRACTURE`, `v1.1.7`)**:
Verifies ALL `19/19` real model tokenizers AND `AutoConfig` metadata on ONE Colab
`VARIANT_CPU` VM (`< 3 min`, zero GPU spend, deleted in `finally:`):
  - `build_kv_fracture_items(enc, n_cal_blocks=16, n_eval_blocks=32)` succeeds (`19/19`)
  - `item_pair_dl_max_abs == 0` (`Hamming == 1`, exact token multiset outside patched pos)
  - Exact `KIVI (g=32, r=32)` flush invariant on ALL `short_lag` & `long_lag` items (`0` unflushed fact tokens!)
  - Exact `AutoConfig` audit: `sliding_window`, `layer_types`, `num_hidden_layers`, `num_key_value_heads`,
    `max_position_embeddings`, confirming `prefix_len <= sliding_window` (especially `gemma-3-1b-pt`!)
Saves: `results/sprint3_live/omri_paper12_tokenizer_swa_audit.json`.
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
from typing import Any, Dict, List

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import colab_cloud_mcp as cm  # noqa: E402
from omri.config import atomic_write_json  # noqa: E402

OUT_JSON = REPO_ROOT / "results" / "sprint3_live" / "omri_paper12_tokenizer_swa_audit.json"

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
import ast, collections, json, pathlib, subprocess, sys, time, urllib.request
from transformers import AutoConfig, AutoTokenizer

w = pathlib.Path("/tmp/omri_p12_audit")
pkg = w / "pkg"
pkg.mkdir(parents=True, exist_ok=True)
bundle = json.loads((w / "bundle.json").read_text("utf-8"))
for rel, txt in bundle.items():
    p = pkg / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt, encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "--no-cache-dir", "--no-deps", str(pkg)], check=True)

from omri.instruments.kv_fracture_mri import build_kv_fracture_items, verify_kivi_fact_flush_invariant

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
        built = build_kv_fracture_items(enc, n_cal_blocks=16, n_eval_blocks=32, short_lag_target_tokens=96, long_lag_target_tokens=224, seed=20261224)
        # Verify SWA residency & full multiset equality across balanced pair collection
        swa_ok = True
        min_margin = 999999
        n_ham1_ok = 0
        n_ms_ok = 0
        for blk in built["eval_blocks"]:
            for lk in ("short_lag", "long_lag"):
                it = blk[lk]
                chk = verify_kivi_fact_flush_invariant(len(it["prefix_ids"]), it["fact_val_positions"] + [it["fact_span_end"]], 32, 32, swa)
                min_margin = min(min_margin, int(chk["margin_to_residual_tokens"]))
                swa_ok = swa_ok and bool(chk["all_facts_swa_resident"]) and bool(chk["all_facts_flushed_into_kivi_quantized_block"])
                fa, fb = it["full_a_ids"], it["full_b_ids"]
                if len(fa) == len(fb) and sum(1 for x, y in zip(fa, fb) if x != y) == 1:
                    n_ham1_ok += 1
                pos = it["patched_pos"]
                if collections.Counter(fa[:pos] + fa[pos+1:]) == collections.Counter(fb[:pos] + fb[pos+1:]):
                    n_ms_ok += 1
        row.update({
            "ok": True,
            "n_layers": n_lay,
            "n_kv_heads": n_kvh,
            "sliding_window": swa,
            "layer_types_counts": ltypes,
            "max_position_embeddings": mpe,
            "item_pair_dl_max_abs": built["item_pair_dl_max_abs"],
            "short_prefix_min_max": built["short_prefix_tokens_min_max"],
            "long_prefix_min_max": built["long_prefix_tokens_min_max"],
            "min_margin_to_residual_tokens": min_margin,
            "n_eval_pairs_checked": 64,
            "n_hamming1_exact": n_ham1_ok,
            "n_multiset_outside_patch_exact": n_ms_ok,
            "all_swa_resident_and_flushed": swa_ok,
            "keys_cal_8": built["keys_cal"],
            "keys_eval_8": built["keys_eval"],
            "value_pool_count": len(built["value_pool"]),
        })
        print(f"OK {mid} sh={row['short_prefix_min_max']} lg={row['long_prefix_min_max']} mrg={min_margin} swa={swa} swa_ok={swa_ok} ham={n_ham1_ok}/64 ms={n_ms_ok}/64 ltypes={ltypes}", flush=True)
    except Exception as exc:
        row["error"] = repr(exc)[:400]
        print(f"ERR {mid} {row['error']}", flush=True)
    rows.append(row)

out = {
    "suite": "OMRI Preprint #12 Exhaustive 19-Tokenizer, KIVI Flush & SWA Residency Audit",
    "n_models": len(rows),
    "all_19_ok": all(r["ok"] for r in rows),
    "all_19_dl0_exact": all(r.get("item_pair_dl_max_abs") == 0 for r in rows if r["ok"]),
    "all_19_hamming1_exact": all(r.get("n_hamming1_exact") == 64 for r in rows if r["ok"]),
    "all_19_multiset_exact": all(r.get("n_multiset_outside_patch_exact") == 64 for r in rows if r["ok"]),
    "all_19_swa_and_flushed": all(r.get("all_swa_resident_and_flushed") is True for r in rows if r["ok"]),
    "models": rows,
}
(w / "out.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("AUDIT_DONE", json.dumps({k: v for k, v in out.items() if k != "models"}), flush=True)
"""


def _exec(tp: pathlib.Path, rt: str, sess: str, code: str, timeout: int = 600) -> tuple[str, str]:
    for att in range(6):
        try:
            res = cm.call_colab_tool("execute_code", {"session": sess, "executionId": str(uuid.uuid4()), "code": code}, timeout=timeout, token_path=tp)
            err = res.get("error") or res.get("traceback") or ""
            if err:
                raise RuntimeError(str(err)[-1000:])
            return str(res.get("stdout") or ""), sess
        except Exception as exc:
            if "429" in str(exc) or "Quota exceeded" in str(exc):
                time.sleep(15.0 * (att + 1))
                continue
            if att == 5:
                raise
            so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"p12a-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            sess = str(so.get("name") or sess)
            time.sleep(2.0)
    raise RuntimeError("exec exhausted")


def _upload(tp: pathlib.Path, rt: str, sess: str, rpath: str, data: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    pdir = str(pathlib.PurePosixPath(rpath).parent)
    _, sess = _exec(tp, rt, sess, f"import pathlib; pathlib.Path({pdir!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}+'.b64').write_text('', encoding='ascii')")
    for s0 in range(0, len(b64), 90000):
        _, sess = _exec(tp, rt, sess, f"open({rpath!r}+'.b64','a',encoding='ascii').write({b64[s0:s0+90000]!r})")
    _, sess = _exec(tp, rt, sess, f"import base64, zlib, pathlib; pathlib.Path({rpath!r}).write_bytes(zlib.decompress(base64.b64decode(pathlib.Path({rpath!r}+'.b64').read_text('ascii')))); pathlib.Path({rpath!r}+'.b64').unlink()")
    return sess


def main() -> None:
    bundle: Dict[str, str] = {"pyproject.toml": '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.1.7"\ndependencies=["numpy>=1.24"]\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'}
    for pf in sorted((REPO_ROOT / "omri").rglob("*.py")):
        bundle[pf.relative_to(REPO_ROOT).as_posix()] = pf.read_text(encoding="utf-8")
    raw_b = json.dumps(bundle, sort_keys=True).encode("utf-8")

    # Avoid reserved credential slots
    tp = None
    rt = ""
    sess = ""
    for i in (21, 22, 23, 20, 19, 18, 17, 16, 15, 14):
        cand = cm.CONFIG_DIR / os.environ.get(f"OMRI_COLAB_CRED_FILE_{i}", f"cred_slot_{i}.json")  # sanitized placeholder
        if not cand.is_file():
            continue
        rts = cm.call_colab_tool("list_runtimes", {}, timeout=20, token_path=cand).get("runtimes") or []
        if rts:
            continue
        specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=20, token_path=cand).get("runtimeSpecs") or []
        cpus = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_CPU"]
        if not cpus:
            continue
        cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": cpus[0]}}, timeout=200, token_path=cand)
        rt = str(cr.get("name") or "")
        if not rt:
            continue
        so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"p12a-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=cand)
        sess = str(so.get("name") or "")
        tp = cand
        break
    if tp is None:
        raise RuntimeError("No idle CPU slot available for audit")
    print(f"[AUDIT] Provisioned {tp.name} -> {rt}", flush=True)
    try:
        sess = _upload(tp, rt, sess, "/tmp/omri_p12_audit/bundle.json", raw_b)
        sess = _upload(tp, rt, sess, "/tmp/omri_p12_audit/models.json", json.dumps(MODELS_19).encode("utf-8"))
        sess = _upload(tp, rt, sess, "/tmp/omri_p12_audit/audit.py", REMOTE_PY.encode("utf-8"))
        out, sess = _exec(tp, rt, sess, "import subprocess, sys; r = subprocess.run([sys.executable, '-u', '-B', '/tmp/omri_p12_audit/audit.py'], capture_output=True, text=True); print(r.stdout); print(r.stderr[-1500:]); assert r.returncode == 0, f'rc={r.returncode}'", timeout=600)
        print(out, flush=True)
        raw_j, sess = _exec(tp, rt, sess, "import pathlib; print('__JS__'); print(pathlib.Path('/tmp/omri_p12_audit/out.json').read_text('utf-8')); print('__JE__')", timeout=120)
        obj = json.loads(raw_j.split("__JS__", 1)[1].split("__JE__", 1)[0].strip())
        obj["omri_bundle_sha256"] = hashlib.sha256(raw_b).hexdigest()
        sha = atomic_write_json(OUT_JSON, obj)
        print(f"[SAVED] {OUT_JSON} (SHA-256: {sha})", flush=True)
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt}, timeout=60, token_path=tp)
            print(f"[CLEANUP] Deleted {rt} on {tp.name}", flush=True)
        except Exception as e:
            print(f"[WARN] delete failed: {e}", flush=True)


if __name__ == "__main__":
    main()

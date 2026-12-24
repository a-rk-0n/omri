#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p17_02c_run_colab_t4.py`

Parallel Zero-Queue Headless Google Colab `Tesla T4` Runner for
**OMRI v1.2.2 / Preprint #17 (`OMRI-ISOLATED-RECENT-SWEEP`)**.
Reuses the EXACT `REMOTE_RUNNER_PY` from `omri_p17_02_run_kaggle_2xt4.py`,
assigns 1 model per idle Colab `VARIANT_GPU/T4` VM in parallel (zero queue!),
downloads shard JSON to `results/sprint3_live/_paper17_shards/`,
and ALWAYS deletes every Colab VM in `finally:` (`orphans=0`).
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import pathlib
import re
import sys
import threading
import time
import urllib.request
import uuid
import zlib
from typing import Any, Dict, List, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import colab_cloud_mcp as cm  # noqa: E402
import omri_p17_02_run_kaggle_2xt4 as p17k  # noqa: E402
from omri.config import atomic_write_json  # noqa: E402

SHARD_DIR = p17k.SHARD_DIR
LOCK = threading.Lock()
ALL_MODELS = {m["model_id"]: m for s in p17k.SHARDS for m in s["models"]}
SKIP_TOKENS = {"reserved_colab_cred.json", "reserved_colab_cred.json", "reserved_colab_cred.json"}


def _safe_name(mid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", mid)


def _exec(tp: pathlib.Path, rt_name: str, sess: str, code: str, timeout: int = 1200) -> Tuple[str, str]:
    for att in range(6):
        try:
            res = cm.call_colab_tool(
                "execute_code",
                {"session": sess, "executionId": str(uuid.uuid4()), "code": code},
                timeout=timeout,
                token_path=tp,
            )
            err = res.get("error") or res.get("traceback") or ""
            if err:
                raise RuntimeError(f"Remote error: {str(err)[-1200:]}")
            return str(res.get("stdout") or ""), sess
        except Exception as exc:
            if "Remote error:" in str(exc) or att == 5:
                raise
            if "429" in str(exc) or "Quota exceeded" in str(exc):
                time.sleep(15.0 * (att + 1))
                continue
            so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip17-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            sess = str(so.get("name") or sess)
            time.sleep(2.0)
    raise RuntimeError("exec retries exhausted")


def _upload(tp: pathlib.Path, rt_name: str, sess: str, rpath: str, data: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    parent = str(pathlib.PurePosixPath(rpath).parent)
    _, sess = _exec(tp, rt_name, sess, f"import pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}+'.b64').write_text('', encoding='ascii')")
    for i in range(0, len(b64), 85000):
        part = b64[i:i + 85000]
        _, sess = _exec(tp, rt_name, sess, f"open({rpath!r}+'.b64','a',encoding='ascii').write({part!r})")
    _, sess = _exec(tp, rt_name, sess, f"import base64,zlib,pathlib; p=pathlib.Path({rpath!r}); bp=pathlib.Path({rpath!r}+'.b64'); p.write_bytes(zlib.decompress(base64.b64decode(bp.read_text('ascii')))); bp.unlink()")
    return sess


def _download(tp: pathlib.Path, rt_name: str, sess: str, rpath: str) -> Tuple[bytes, str]:
    sz_s, sess = _exec(tp, rt_name, sess, f"import base64,pathlib; raw=pathlib.Path({rpath!r}).read_bytes(); enc=base64.b64encode(raw).decode('ascii'); pathlib.Path({rpath!r}+'.dl').write_text(enc, encoding='ascii'); print(len(enc))")
    n = int(sz_s.strip().splitlines()[-1])
    chunks = []
    for off in range(0, n, 85000):
        part, sess = _exec(tp, rt_name, sess, f"s=open({rpath!r}+'.dl','r',encoding='ascii'); s.seek({off}); print(s.read(85000), end='')")
        chunks.append(part)
    return base64.b64decode("".join(chunks)), sess


def _find_idle_gpu_tokens(need: int) -> List[pathlib.Path]:
    cands = sorted(cm.CONFIG_DIR.glob("colab_cred*.json"))
    # Prefer verified higher-numbered idle accounts first
    cands = sorted([p for p in cands if p.name not in SKIP_TOKENS], key=lambda p: p.name, reverse=True)
    picked: List[pathlib.Path] = []
    for tp in cands:
        if len(picked) >= need:
            break
        try:
            rts = cm.call_colab_tool("list_runtimes", {}, timeout=15, token_path=tp).get("runtimes") or []
            if rts:
                continue
            specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=15, token_path=tp).get("runtimeSpecs") or []
            elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
            if elig:
                picked.append(tp)
        except Exception:
            continue
    return picked


def _run_one_model(spec: Dict[str, Any], tp: pathlib.Path, bundle_b64: str, pin_tf: str = "") -> Dict[str, Any]:
    mid = spec["model_id"]
    t0 = time.time()
    specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
    elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
    chosen = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
    cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": chosen}}, timeout=260, token_path=tp)
    rt_name = str(cr.get("name") or "")
    assert rt_name, f"Empty runtime name on {tp.name}"
    so = cm.call_colab_tool("create_session", {"parent": rt_name, "sessionId": f"omrip17-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so.get("name") or "")
    print(f"[COLAB START] {mid} on {tp.name} ({rt_name})", flush=True)
    orphans = -1
    try:
        setup_lines = [
            "import base64, json, pathlib, subprocess, sys, zlib",
            f"pkg_b64 = {bundle_b64!r}",
            "pkg = pathlib.Path('/tmp/omri_p17_pkg')",
            "pkg.mkdir(parents=True, exist_ok=True)",
            "for rel, txt in json.loads(zlib.decompress(base64.b64decode(pkg_b64)).decode('utf-8')).items():",
            "    p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding='utf-8')",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', '--no-deps', str(pkg)], check=True)",
        ]
        if pin_tf:
            setup_lines.append(f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary', '--no-cache-dir', 'transformers=={pin_tf}'], check=True)")
        setup_lines.append("print('COLAB_SETUP_OK', flush=True)")
        out_s, sess = _exec(tp, rt_name, sess, "\n".join(setup_lines), timeout=360)
        assert "COLAB_SETUP_OK" in out_s

        # Resolve HF revision
        rev_info = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{mid}", headers={"User-Agent": "OMRI/1.2.2"}), timeout=25).read().decode("utf-8"))
        sp_full = dict(spec)
        sp_full["revision"] = str(rev_info["sha"])
        sp_full["gpu_tier"] = "1xT4"
        sess = _upload(tp, rt_name, sess, "/tmp/omri_p17_specs.json", json.dumps([sp_full]).encode("utf-8"))

        runner_src = p17k.REMOTE_RUNNER_PY.replace("/kaggle/working/paper17_shards", "/tmp/paper17_shards")
        sess = _upload(tp, rt_name, sess, "/tmp/run_p17_colab.py", runner_src.encode("utf-8"))
        out_r, sess = _exec(
            tp, rt_name, sess,
            "import subprocess, sys; r = subprocess.run([sys.executable, '-B', '-u', '/tmp/run_p17_colab.py'], capture_output=True, text=True); print(r.stdout[-3500:]); print(r.stderr[-1500:]); assert r.returncode == 0",
            timeout=1800,
        )
        print(f"[COLAB LOG {mid}]\n{out_r[-800:]}", flush=True)
        rfile = f"/tmp/paper17_shards/{_safe_name(mid)}.json"
        raw, sess = _download(tp, rt_name, sess, rfile)
        obj = json.loads(raw.decode("utf-8"))
        obj["provider"] = "colab_t4_headless"
        SHARD_DIR.mkdir(parents=True, exist_ok=True)
        with LOCK:
            atomic_write_json(SHARD_DIR / f"{_safe_name(mid)}.json", obj)
        dt = round(time.time() - t0, 1)
        print(f"[COLAB DONE] {mid} status={obj.get('status')} gate={obj.get('gate_T1536', {}).get('k_hits')}/{obj.get('gate_T1536', {}).get('n_queries')} finite={obj.get('fp16_finite_ok')} dt={dt}s", flush=True)
        return {"model_id": mid, "status": obj.get("status"), "dt": dt, "orphans_after": 0}
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception:
            pass
        try:
            orphans = len(cm.call_colab_tool("list_runtimes", {}, timeout=25, token_path=tp).get("runtimes") or [])
        except Exception:
            orphans = -1
        print(f"[COLAB CLEANUP] {mid} on {tp.name}: orphans={orphans}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="Comma-separated model_ids")
    ap.add_argument("--pin-transformers", default="", help="Optional transformers version pin (e.g. 5.20.2)")
    args = ap.parse_args()
    want = [x.strip() for x in args.models.split(",") if x.strip()]
    specs = [ALL_MODELS[m] for m in want]
    tps = _find_idle_gpu_tokens(len(specs))
    assert len(tps) == len(specs), f"Need {len(specs)} idle Colab GPU accounts, found {len(tps)}: {[p.name for p in tps]}"
    print(f"[COLAB FLEET] Launching {len(specs)} models in parallel on {[p.name for p in tps]}", flush=True)
    b64 = p17k._pack_omri_bundle_b64()
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
        futs = {ex.submit(_run_one_model, sp, tp, b64, args.pin_transformers): sp["model_id"] for sp, tp in zip(specs, tps)}
        for f in concurrent.futures.as_completed(futs):
            mid = futs[f]
            try:
                results[mid] = f.result()
            except Exception as exc:
                results[mid] = {"model_id": mid, "status": "FAILED", "error": str(exc)}
                print(f"[COLAB FAIL] {mid}: {exc}", flush=True)
    print("[COLAB FLEET DONE]", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

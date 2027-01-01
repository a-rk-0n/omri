#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p36_01b_t4_synth_census.py`

Pre-DOI Synthetic `Tesla T4 (sm_75)` Full `(TILE_N x S x num_warps)` Register/Spill Census
+ Profiler Leaf-Event Pilot (`0` LLM weights!) for **OMRI Preprint #36
(`OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV`, target `OMRI v1.3.6`)**.

Saves: `results/sprint3_live/omri_paper36_t4_synth_census.json`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import pathlib
import sys
import time
import zlib

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO, REPO / "mcp", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import colab_cloud_mcp as cm  # noqa: E402
import omri_v1_2_5_release_all as v125  # noqa: E402
from omri.config import atomic_write_json  # noqa: E402

OUT_JSON = REPO / "results" / "sprint3_live" / "omri_paper36_t4_synth_census.json"
P33_PATH = REPO / "omri" / "instruments" / "ragged_int4_splitk_mri.py"
P34_PATH = REPO / "omri" / "instruments" / "int4_gqa_fused_decode_mri.py"
P35_PATH = REPO / "omri" / "instruments" / "int4_gqa_warpsweep_orderctrl_mri.py"
P36_PATH = REPO / "omri" / "instruments" / "int4_tilen_splitk_g2rev_mri.py"

REMOTE_CENSUS_PY = r'''
import json, pathlib, subprocess, sys, time
import torch, triton
sys.path.insert(0, "/tmp/omri_c36")
from omri.instruments import int4_tilen_splitk_g2rev_mri as t36
from omri.instruments import int4_gqa_fused_decode_mri as gqa34
from omri.instruments import int4_gqa_warpsweep_orderctrl_mri as ws35
from omri.instruments.ragged_int4_splitk_suite import build_fast_ragged_int4_cache

t0 = time.time()
cen = t36.verify_tilen_splitk_census_synth()
cen["gpu_name"] = torch.cuda.get_device_name(0)
cen["sm_cap"] = list(torch.cuda.get_device_capability(0))
cen["torch_version"] = str(torch.__version__)
cen["cuda_version"] = str(torch.version.cuda)
cen["triton_version"] = str(triton.__version__)
cen["census_elapsed_sec"] = round(time.time() - t0, 2)

# Quick 0-LLM-weight timing-gap & profiler leaf-event pilot on (hd=128, G=2) and (hd=256, G=2)!
pilot = {}
bundle = gqa34.get_triton_gqa_fused_kernels()
for label, hkv, hd, g, tn, nw, sv in (
    ("hd128_G2_V11_tn32_nw2_s32", 8, 128, 2, 32, 2, 32),
    ("hd256_G2_V11_tn16_nw4_s32", 4, 256, 2, 16, 4, 32),
):
    hq = hkv * g
    lens = [8192] * hkv
    q = torch.randn((hq, hd), dtype=torch.float16, device="cuda")
    out = torch.empty((hq, hd), dtype=torch.float16, device="cuda")
    ks = [torch.randn((ln, hd), dtype=torch.float16, device="cuda") for ln in lens]
    vs = [torch.randn((ln, hd), dtype=torch.float16, device="cuda") for ln in lens]
    cb = build_fast_ragged_int4_cache([(ks, vs)], axis_k="per_channel", slack_per_head=32, num_splits=sv, max_h_q=hq, poison_slack_nan=False)
    wr = gqa34.CoalescedRaggedInt4KVCache(cb, coal_k=True, drop_orig_k=False)
    for _ in range(5): ws35.launch_coal_with_cfg(bundle, wr, 0, q, out, sv, 2, tn, nw)
    torch.cuda.synchronize()
    mp = torch.cuda.graph_pool_handle()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, pool=mp): ws35.launch_coal_with_cfg(bundle, wr, 0, q, out, sv, 2, tn, nw)
    for _ in range(5): cg.replay()
    torch.cuda.synchronize()
    # Event timing 1x vs 10x
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record(); cg.replay(); e1.record(); torch.cuda.synchronize(); t1_us = e0.elapsed_time(e1) * 1000.0
    e0.record()
    for _ in range(10): cg.replay()
    e1.record(); torch.cuda.synchronize(); t10_us = e0.elapsed_time(e1) * 1000.0
    # Cold L2 flush 64 MiB
    fl = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")
    fl.zero_(); torch.cuda.synchronize()
    e0.record(); cg.replay(); e1.record(); torch.cuda.synchronize(); t1_cold_us = e0.elapsed_time(e1) * 1000.0
    # Leaf profiler events with sync!
    torch.cuda.synchronize()
    e0.record()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as pr:
        for _ in range(5):
            cg.replay()
        torch.cuda.synchronize()
    e1.record(); torch.cuda.synchronize(); ev_prof_on_us = (e0.elapsed_time(e1) * 1000.0) / 5.0
    # Always prefer Chrome trace JSON for exact GPU kernel wall-span & inter-kernel gaps!
    leaf = []
    tr_p = "/tmp/omri_c36/tr.json"
    pr.export_chrome_trace(tr_p)
    cj = json.loads(pathlib.Path(tr_p).read_text("utf-8"))
    for x in cj.get("traceEvents") or []:
        cat = str(x.get("cat") or "").lower()
        if x.get("ph") == "X" and cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            st = float(x["ts"]); dr = float(x["dur"])
            leaf.append({"name": str(x["name"]), "cat": cat, "start_us": st, "end_us": st + dr, "dur_us": dr})
    lsum = t36.summarize_leaf_cuda_profiler_events(leaf, n_replays=5)
    # Key averages comparison (what #35 used!)
    ka_tot = sum(float(getattr(ev, "device_time_total", 0.0) or getattr(ev, "cuda_time_total", 0.0) or 0.0) for ev in pr.key_averages()) / 5.0
    pilot[label] = {
        "t1_warm_us": round(t1_us, 2), "t1_cold_us": round(t1_cold_us, 2),
        "t10_per_rep_us": round(t10_us / 10.0, 2), "ev_prof_on_per_rep_us": round(ev_prof_on_us, 2),
        "p35_key_averages_sum_us": round(ka_tot, 2), "leaf_summary": lsum,
    }
    del cg, wr, cb, fl, q, out, ks, vs
    torch.cuda.empty_cache()

cen["g2_timing_pilot"] = pilot
cen["nvidia_smi_header"] = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,uuid,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active", "--format=csv,noheader,nounits"],
    timeout=10,
).decode("utf-8", errors="replace").strip()
pathlib.Path("/tmp/omri_c36/census.json").write_text(json.dumps(cen), "utf-8")
print("CENSUS36_OK", cen["n_records"], cen["n_spilling"], cen["n_compile_fails"], cen["n_reg255_boundary"], cen["census_elapsed_sec"], flush=True)
'''


def main() -> None:
    p16 = v125._load_mod("p16_c36", REPO / "scripts" / "omri_p16_04_release.py")
    files = {pf.relative_to(REPO).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO / "omri").rglob("*.py"))}
    b_raw = json.dumps(files).encode("utf-8")
    tp, rt_name, sess = p16._provision_colab_vm(want_gpu=True)
    try:
        sess = p16._upload_bytes_colab(tp, rt_name, sess, "/tmp/omri_c36/bundle.json", b_raw)
        up2 = "import json, pathlib; rt=pathlib.Path('/tmp/omri_c36'); d=json.loads((rt/'bundle.json').read_text('utf-8')); [((rt/k).parent.mkdir(parents=True,exist_ok=True),(rt/k).write_text(v,'utf-8')) for k,v in d.items()]; print('UNPACK_OK', len(d))"
        _, sess = p16._exec_colab(tp, rt_name, sess, up2, timeout=120)
        sess = p16._upload_bytes_colab(tp, rt_name, sess, "/tmp/omri_c36/run.py", REMOTE_CENSUS_PY.encode("utf-8"))
        out, sess = p16._exec_colab(tp, rt_name, sess, "import subprocess, sys; r=subprocess.run([sys.executable,'-B','/tmp/omri_c36/run.py'],capture_output=True,text=True); print(r.stdout[-2500:]); print(r.stderr[-1500:]); assert r.returncode==0", timeout=900)
        print(out, flush=True)
        assert "CENSUS36_OK" in out, f"Remote census failed:\n{out[-1500:]}"
        raw, sess = p16._download_bytes_colab(tp, rt_name, sess, "/tmp/omri_c36/census.json")
        cen = json.loads(raw.decode("utf-8"))
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt_name}, timeout=60, token_path=tp)
        except Exception:
            pass
    cen["frozen_p33_sha256"] = hashlib.sha256(P33_PATH.read_bytes()).hexdigest()
    cen["frozen_p34_sha256"] = hashlib.sha256(P34_PATH.read_bytes()).hexdigest()
    cen["frozen_p35_sha256"] = hashlib.sha256(P35_PATH.read_bytes()).hexdigest()
    cen["p36_module_sha256"] = hashlib.sha256(P36_PATH.read_bytes()).hexdigest()
    cen["census_script_sha256"] = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    cen["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(OUT_JSON, cen)
    print(f"[P36 CENSUS SAVED] records={cen['n_records']} spills={cen['n_spilling']} fails={cen['n_compile_fails']} reg255={cen['n_reg255_boundary']}", flush=True)
    print("[PILOT]", json.dumps(cen["g2_timing_pilot"], indent=2), flush=True)
    print("[COMMON_0SPILL_COUNTS]", {k: len(v) for k, v in cen["common_both_arm_0spill_cfgs"].items()}, flush=True)
    print("[COMMON_LT255_COUNTS]", {k: len(v) for k, v in cen["common_both_arm_lt255_cfgs"].items()}, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Targeted T4 runner for the final 2 Paper #13 models:
  1. `EleutherAI/pythia-2.8b` (fresh `DynamicCache` clone bypassing `deepcopy` quirk in `transformers 5.24`)
  2. `microsoft/Phi-4-mini-instruct` (fresh `DynamicCache` + `cache_position=[kept_uni..]` fixing `188 vs 518` mask bug)
Writes shards directly into `results/sprint3_live/_paper13_shards/`.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import pathlib
import re
import sys
import time
import urllib.request
import uuid
import zlib
from typing import Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import colab_cloud_mcp as cm  # noqa: E402
from omri.config import atomic_write_json  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper13_shards"

MODEL_PY = r"""
import collections, gc, inspect, json, os, pathlib, subprocess, sys, time
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(20261228)

w = pathlib.Path("/tmp/omri_p13_last2")
pkg = w / "pkg"
if not (pkg / "omri" / "_version.py").is_file():
    pkg.mkdir(parents=True, exist_ok=True)
    bundle = json.loads((w / "bundle.json").read_text("utf-8"))
    for rel, txt in bundle.items():
        p = pkg / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "--no-cache-dir", "--no-deps", str(pkg)], check=True)

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from omri.core.cache_adapter import inspect_past_key_values
from omri.core.cache_call import call_model_with_cache
from omri.instruments.kv_competent_mri import (
    apply_single_axis_kv_qdq,
    build_kv_competent_items,
    compute_eviction_keep_indices,
    compute_matched_byte_eviction_keep_len,
    score_kv_competent_logits_against_ref,
)
from omri.recipes.kivi_snapkv import audit_eviction_policy_non_degeneracy

spec = json.loads((w / "spec.json").read_text("utf-8"))
mid, fam, rev = spec["model_id"], spec["family_id"], spec["revision"]
dev = torch.device("cuda")
t0 = time.time()
fwd_counter = 0

cfg = AutoConfig.from_pretrained(mid)
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, attn_implementation="eager", low_cpu_mem_usage=True).to(dev).eval()
has_cpos = "cache_position" in inspect.signature(model.forward).parameters
has_pos = "position_ids" in inspect.signature(model.forward).parameters
enc = lambda s: [int(x) for x in tok.encode(s, add_special_tokens=False)]
built = build_kv_competent_items(enc, n_gate_pairs=32, n_eval_pairs=32, t_short=512, t_long=1536, late_buffer_tokens=128, early_fact_offset_tokens=160, group_size=32, residual_len=32, sliding_window=None, seed=20261228)

n_lay = int(getattr(cfg, "num_hidden_layers", 0))
n_kvh = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 0)))
n_qh = int(getattr(cfg, "num_attention_heads", 1))
head_dim = int(getattr(cfg, "head_dim", getattr(cfg, "hidden_size", 0) // max(1, n_qh)))
gqa_ratio = float(n_qh) / float(max(1, n_kvh))
tot_params = int(sum(p.numel() for p in model.parameters()))

def _snapshot_kv(pkv):
    insp = inspect_past_key_values(pkv, config=cfg, model=model)
    return [(e.model_layer_idx, e.keys.detach().clone(), e.values.detach().clone()) for e in insp.attention_layers]

def _build_dc(kv_list, kv_mutator=None):
    dc = DynamicCache()
    for li, k, v in kv_list:
        kn, vn = kv_mutator(li, k, v) if kv_mutator is not None else (k.clone(), v.clone())
        dc.update(kn, vn, li)
    return dc

def _run_suffix(pkv_obj, p_len, suf_ids, attn_mask=None, cache_pos_start=None, tag="native"):
    global fwd_counter
    fwd_counter += 1
    s_t = torch.tensor([list(suf_ids)], dtype=torch.long, device=dev)
    ex = {}
    cs = p_len if cache_pos_start is None else int(cache_pos_start)
    if has_cpos:
        ex["cache_position"] = torch.arange(cs, cs + len(suf_ids), dtype=torch.long, device=dev)
    if has_pos:
        ex["position_ids"] = torch.arange(p_len, p_len + len(suf_ids), dtype=torch.long, device=dev).unsqueeze(0)
    if attn_mask is not None:
        ex["attention_mask"] = attn_mask
    with torch.no_grad():
        out = call_model_with_cache(model, s_t, pkv_obj, use_cache=True, **ex)
    z = out.logits[0, -1, :].detach().float().cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(z)):
        raise RuntimeError(f"Non-finite logits in {tag}")
    return z

def _eval_native(blocks):
    global fwd_counter
    out = []
    for blk in blocks:
        fwd_counter += 1
        with torch.no_grad():
            op = model(torch.tensor([blk["prefix_ids"]], dtype=torch.long, device=dev), use_cache=True)
        kvs = _snapshot_kv(op.past_key_values)
        za = _run_suffix(_build_dc(kvs), len(blk["prefix_ids"]), blk["suffix_a_ids"], tag="gate_a")
        zb = _run_suffix(_build_dc(kvs), len(blk["prefix_ids"]), blk["suffix_b_ids"], tag="gate_b")
        out.append((za, zb))
        del op, kvs
    return out

gsh = score_kv_competent_logits_against_ref(built["gate_short"], gsh_z := _eval_native(built["gate_short"]), gsh_z)
glg = score_kv_competent_logits_against_ref(built["gate_long_late"], glg_z := _eval_native(built["gate_long_late"]), glg_z)
gate_passed = bool(gsh["k_updated"] >= 45 and glg["k_updated"] >= 45)
print(f"  GATE {mid}: short={gsh['k_updated']}/64 long={glg['k_updated']}/64 pass={gate_passed}", flush=True)

def _run_tier(blocks, tier_name, run_all_q=True):
    global fwd_counter
    t_len = len(blocks[0]["prefix_ids"])
    bud = compute_matched_byte_eviction_keep_len(t_len, head_dim=head_dim, bits=4, group_size=32, residual_len=32, fp_elem_bytes=2, num_kv_heads=max(1, n_kvh))
    k_keep = int(bud["keep_tokens"])
    arms_q = (
        [("Q00_kivi4", "per_channel", "per_token", 4, "both"),
         ("Q10_both_tok4", "per_token", "per_token", 4, "both"),
         ("Q01_both_ch4", "per_channel", "per_channel", 4, "both"),
         ("Q11_rev4", "per_token", "per_channel", 4, "both"),
         ("k_only4", "per_channel", "per_token", 4, "k_only"),
         ("v_only4", "per_channel", "per_token", 4, "v_only"),
         ("Q00_kivi2", "per_channel", "per_token", 2, "both")]
        if run_all_q else [("Q00_kivi4", "per_channel", "per_token", 4, "both")]
    )
    ev_list = ("streaming", "h2o", "snapkv") if run_all_q else ("streaming", "snapkv")
    z_store = {"native": [], **{nm: [] for nm, *_ in arms_q}, **{f"evict_{en}": [] for en in ev_list}}
    err_acc = {nm: {"k": [], "v": []} for nm, *_ in arms_q}
    ko_ok = vo_ok = True
    ev_aud = None

    for bi, blk in enumerate(blocks):
        fwd_counter += 1
        with torch.no_grad():
            op = model(torch.tensor([blk["prefix_ids"]], dtype=torch.long, device=dev), use_cache=True, output_attentions=True)
        kvs = _snapshot_kv(op.past_key_values)
        attns = getattr(op, "attentions", None)
        assert attns is not None and len(attns) > 0, f"attentions None on {mid}"
        if bi == 0:
            _, vo, _ = apply_single_axis_kv_qdq(kvs[0][1], kvs[0][2], "per_channel", "per_token", 4, 32, 32, mode="k_only")
            ko, _, _ = apply_single_axis_kv_qdq(kvs[0][1], kvs[0][2], "per_channel", "per_token", 4, 32, 32, mode="v_only")
            ko_ok = bool(torch.equal(vo, kvs[0][2]))
            vo_ok = bool(torch.equal(ko, kvs[0][1]))

        z_store["native"].append((
            _run_suffix(_build_dc(kvs), t_len, blk["suffix_a_ids"], tag=f"{tier_name}:nat_a:{bi}"),
            _run_suffix(_build_dc(kvs), t_len, blk["suffix_b_ids"], tag=f"{tier_name}:nat_b:{bi}"),
        ))
        for nm, ka, va, bits, qmode in arms_q:
            ke_l, ve_l = [], []
            def _mut(_li, k, v, _ka=ka, _va=va, _b=bits, _m=qmode, _ke=ke_l, _ve=ve_l):
                kn, vn, er = apply_single_axis_kv_qdq(k, v, _ka, _va, _b, 32, 32, mode=_m)
                _ke.append(er["k_rel_frob_err"]); _ve.append(er["v_rel_frob_err"])
                return kn, vn
            za = _run_suffix(_build_dc(kvs, _mut), t_len, blk["suffix_a_ids"], tag=f"{tier_name}:{nm}_a:{bi}")
            err_acc[nm]["k"].append(float(np.mean(ke_l))); err_acc[nm]["v"].append(float(np.mean(ve_l)))
            zb = _run_suffix(_build_dc(kvs, lambda _li, k, v, _ka=ka, _va=va, _b=bits, _m=qmode: apply_single_axis_kv_qdq(k, v, _ka, _va, _b, 32, 32, mode=_m)[:2]), t_len, blk["suffix_b_ids"], tag=f"{tier_name}:{nm}_b:{bi}")
            z_store[nm].append((za, zb))

        ev_kept = {en: {} for en in ev_list}
        ev_drop = {en: {} for en in ev_list}
        for li, k_t, _ in kvs:
            kl = int(k_t.shape[-2])
            kk = min(k_keep, kl)
            att_mat = attns[li] if (li < len(attns) and attns[li] is not None) else None
            for en in ev_list:
                k_idx = compute_eviction_keep_indices(en, kl, kk, attn_matrix=att_mat if en != "streaming" else None, sink_keep=4, obs_window=32, pool_kernel=5)
                assert len(k_idx) == kk and max(k_idx) < kl
                ev_kept[en][li] = k_idx
                k_set = set(k_idx)
                ev_drop[en][li] = [ti for ti in range(kl) if ti not in k_set]
        if bi == 0:
            ev_aud = audit_eviction_policy_non_degeneracy(ev_drop["streaming"], ev_drop.get("h2o", ev_drop["snapkv"]), ev_drop.get("snapkv"), seq_len_prev=t_len, keep_budget=k_keep)
            assert not ev_aud["DEGENERATE_BASELINE"], f"DEGENERATE_BASELINE on {mid}"
        suf_len = len(blk["suffix_a_ids"])
        for en in ev_list:
            imap = ev_kept[en]
            def _ev_mut(li_c, k, v, _im=imap):
                it_t = torch.tensor(_im[li_c], dtype=torch.long, device=k.device)
                return k.index_select(-2, it_t).clone(), v.index_select(-2, it_t).clone()
            amask = torch.ones((1, k_keep + suf_len), dtype=torch.long, device=dev)
            za = _run_suffix(_build_dc(kvs, _ev_mut), t_len, blk["suffix_a_ids"], attn_mask=amask, cache_pos_start=k_keep, tag=f"{tier_name}:ev_{en}_a:{bi}")
            zb = _run_suffix(_build_dc(kvs, _ev_mut), t_len, blk["suffix_b_ids"], attn_mask=amask, cache_pos_start=k_keep, tag=f"{tier_name}:ev_{en}_b:{bi}")
            z_store[f"evict_{en}"].append((za, zb))
        del attns, op, kvs

    ref_z = z_store["native"]
    sc_out = {ak: score_kv_competent_logits_against_ref(blocks, zv, ref_z) for ak, zv in z_store.items()}
    err_sum = {nm: {"k_rel_frob_err": float(np.mean(v["k"])), "v_rel_frob_err": float(np.mean(v["v"]))} for nm, v in err_acc.items()}
    return sc_out, err_sum, bud, ev_aud, ko_ok, vo_ok

torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
sc_sh, err_sh, bud_sh, aud_sh, ko1, vo1 = _run_tier(built["eval_short"], "short_512", True)
sc_lg, err_lg, bud_lg, aud_lg, ko2, vo2 = _run_tier(built["eval_long_late"], "long_1536_late", True)
sc_ea, err_ea, bud_ea, aud_ea, _, _ = _run_tier(built["eval_long_early"][:16], "long_1536_early", False)
peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
max_chain = max([v["max_chain_rule_abs_err"] for v in sc_sh.values()] + [v["max_chain_rule_abs_err"] for v in sc_lg.values()] + [v["max_chain_rule_abs_err"] for v in sc_ea.values()])
out = {
    "model_id": mid, "revision": rev, "family_id": fam, "arch": "hf", "arch_group": "transformer_kv",
    "native_dtype": "bfloat16", "n_layers": n_lay, "n_attn_kv_layers": n_lay, "gqa_ratio": round(gqa_ratio, 3),
    "head_dim": head_dim, "n_kv_heads": n_kvh, "sliding_window": None, "layer_types_counts": None,
    "total_parameters": tot_params, "peak_vram_gib": peak_gib, "forward_calls": int(fwd_counter),
    "gate_short": gsh, "gate_long_late": glg, "gate_passed": gate_passed, "max_noop_diff": None,
    "eval_short": sc_sh, "eval_long_late": sc_lg, "eval_long_early": sc_ea,
    "qdq_errors_short": err_sh, "qdq_errors_long_late": err_lg,
    "byte_budgets": {"short_512": bud_sh, "long_1536": bud_lg},
    "eviction_audit": {"short_512": aud_sh, "long_1536_late": aud_lg, "long_1536_early": aud_ea},
    "k_only_v_bitwise_untouched": bool(ko1 and ko2), "v_only_k_bitwise_untouched": bool(vo1 and vo2),
    "max_chain_rule_abs_err": float(max_chain), "elapsed_sec": round(time.time() - t0, 2),
}
(w / "out.json").write_text(json.dumps(out), encoding="utf-8")
print("LAST2_OK", mid, "gate=", gsh["k_updated"], glg["k_updated"], "vram=", peak_gib, "dt=", out["elapsed_sec"], flush=True)
"""


def _exec(tp: pathlib.Path, rt: str, sess: str, code: str, timeout: int = 1800) -> Tuple[str, str]:
    for att in range(6):
        try:
            res = cm.call_colab_tool("execute_code", {"session": sess, "executionId": str(uuid.uuid4()), "code": code}, timeout=timeout, token_path=tp)
            if res.get("error") or res.get("traceback"):
                raise RuntimeError(f"REMOTE_ERR: {str(res.get('error') or res.get('traceback'))[-1200:]}")
            return str(res.get("stdout") or ""), sess
        except Exception as exc:
            if "REMOTE_ERR:" in str(exc):
                raise
            if ("429" in str(exc) or "Quota exceeded" in str(exc)) and att < 5:
                time.sleep(20.0 * (att + 1)); continue
            so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"l2-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
            sess = str(so.get("name") or sess); time.sleep(3.0)
    raise RuntimeError("exec retries exhausted")


def _upload(tp: pathlib.Path, rt: str, sess: str, rpath: str, data: bytes) -> str:
    b64 = base64.b64encode(zlib.compress(data, 9)).decode("ascii")
    parent = str(pathlib.PurePosixPath(rpath).parent)
    chunks = [b64[s0 : s0 + 180000] for s0 in range(0, len(b64), 180000)]
    if len(chunks) == 1:
        _, sess = _exec(tp, rt, sess, f"import base64, zlib, pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}).write_bytes(zlib.decompress(base64.b64decode({chunks[0]!r})))")
        return sess
    _, sess = _exec(tp, rt, sess, f"import pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True); pathlib.Path({rpath!r}+'.b64').write_text({chunks[0]!r})")
    for part in chunks[1:-1]:
        _, sess = _exec(tp, rt, sess, f"open({rpath!r}+'.b64','a').write({part!r})")
    _, sess = _exec(tp, rt, sess, f"import base64, zlib, pathlib; bp=pathlib.Path({rpath!r}+'.b64'); open(bp,'a').write({chunks[-1]!r}); pathlib.Path({rpath!r}).write_bytes(zlib.decompress(base64.b64decode(bp.read_text()))); bp.unlink()")
    return sess


def _run_one(slot: int, mid: str, fam: str, raw_b: bytes) -> None:
    tp = cm.CONFIG_DIR / os.environ.get(f"OMRI_COLAB_CRED_FILE_{slot}", f"cred_slot_{slot}.json")  # sanitized placeholder
    specs = cm.call_colab_tool("list_runtime_specs", {}, timeout=25, token_path=tp).get("runtimeSpecs") or []
    elig = [s["key"] for s in specs if s.get("eligible") and s.get("key", {}).get("variant") == "VARIANT_GPU"]
    ch = next((k for k in elig if "T4" in str(k.get("accelerator", "")).upper()), elig[0])
    cr = cm.call_colab_tool("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": ch}}, timeout=260, token_path=tp)
    rt = str(cr["name"])
    so = cm.call_colab_tool("create_session", {"parent": rt, "sessionId": f"l2-{uuid.uuid4().hex[:8]}"}, timeout=60, token_path=tp)
    sess = str(so["name"])
    print(f"[{mid}] Provisioned T4 (slot {slot}) -> {rt}", flush=True)
    try:
        sess = _upload(tp, rt, sess, "/tmp/omri_p13_last2/bundle.json", raw_b)
        sess = _upload(tp, rt, sess, "/tmp/omri_p13_last2/run.py", MODEL_PY.encode("utf-8"))
        rev = str(json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{mid}", headers={"User-Agent": "OMRI/1.1.8"}), timeout=15).read().decode("utf-8")).get("sha") or "")
        sess = _upload(tp, rt, sess, "/tmp/omri_p13_last2/spec.json", json.dumps({"model_id": mid, "family_id": fam, "revision": rev}).encode("utf-8"))
        log, sess = _exec(tp, rt, sess, "import subprocess, sys; r=subprocess.run([sys.executable,'-B','/tmp/omri_p13_last2/run.py'], capture_output=True, text=True); print(r.stdout[-2000:]); print(r.stderr[-1500:]); raise SystemExit(r.returncode) if r.returncode!=0 else None", timeout=1800)
        print(f"[{mid}] {log.strip()[-500:]}", flush=True)
        assert "LAST2_OK" in log, f"{mid} failed:\n{log[-2000:]}"
        raw_o, sess = _exec(tp, rt, sess, "import pathlib; print('__OUT__'); print(pathlib.Path('/tmp/omri_p13_last2/out.json').read_text()); print('__END__')", timeout=120)
        obj = json.loads(raw_o.split("__OUT__", 1)[1].split("__END__", 1)[0].strip())
        sf = SHARD_DIR / f"{re.sub(r'[^A-Za-z0-9_.-]+', '__', mid)}.json"
        atomic_write_json(sf, obj)
        print(f"[{mid}] Saved {sf.name} (gate={obj['gate_short']['k_updated']}/64,{obj['gate_long_late']['k_updated']}/64 vram={obj['peak_vram_gib']}GiB)", flush=True)
    finally:
        try:
            cm.call_colab_tool("delete_runtime", {"name": rt}, timeout=60, token_path=tp)
        except Exception:
            pass
        print(f"[{mid}] Deleted {rt} (slot {slot})", flush=True)


def main() -> None:
    bundle = {pf.relative_to(REPO_ROOT).as_posix(): pf.read_text("utf-8") for pf in sorted((REPO_ROOT / "omri").rglob("*.py"))}
    bundle["pyproject.toml"] = '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="omri"\nversion="1.1.8"\n[tool.setuptools.packages.find]\ninclude=["omri*"]\n'
    raw_b = json.dumps(bundle, sort_keys=True).encode("utf-8")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(_run_one, 11, "EleutherAI/pythia-2.8b", "pythia", raw_b)
        f2 = ex.submit(_run_one, 10, "microsoft/Phi-4-mini-instruct", "phi4_longrope", raw_b)
        for f in (f1, f2):
            f.result()
    print("[229c DONE]", flush=True)


if __name__ == "__main__":
    main()

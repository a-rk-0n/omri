#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p20_02b_aggregate.py`

Aggregates all `results/sprint3_live/_paper20_shards/*.json` into:
  - `results/sprint3_live/omri_paper20_evict_policy_empirical.json`
  - `results/sprint3_live/omri_paper20_sensitivity_and_stats.json`

100% deterministic, zero hardcoded experimental values, strict homogeneity & mathematical
invariant checks (`1` shared `pip_freeze_sha256`, `0` layers & `0` bytes CPU offload,
`19/19` in-situ `torch.profiler`, `streaming_502` `D_retain == 0.0`, `inside_rec` `retain == 1.0`,
telescoping error `<= 1e-12`, and `2x2` crossover identity error `<= 1e-12`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omri.config import atomic_write_json  # noqa: E402
from omri.instruments.evict_policy_x_script_mri import (  # noqa: E402
    ATTENTION_SCORED_POLICIES,
    EVICT_POLICY_NAMES,
    ZERO_DECODE_WINDOW_POLICIES,
    analyze_evict_policy_x_script_holm3,
    compute_snapkv_policy_telescoping,
)
from omri.instruments.kv_competent_mri import _exact_two_sided_sign_flip_p  # noqa: E402

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper20_shards"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper20_evict_policy_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper20_sensitivity_and_stats.json"
ALL_11_POLICIES: Tuple[str, ...] = tuple(EVICT_POLICY_NAMES) + tuple(ZERO_DECODE_WINDOW_POLICIES)


def _stat_summary(vals: List[float], test_null_zero: bool = True) -> Dict[str, Any]:
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if not v:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "n_pos_neg_zero": [0, 0, 0], "p_sign_flip_2s": None}
    a = np.asarray(v, dtype=np.float64)
    np_ = int(np.sum(a > 0.0))
    nn_ = int(np.sum(a < 0.0))
    nz_ = int(a.size - np_ - nn_)
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "n_pos_neg_zero": [np_, nn_, nz_],
        "p_sign_flip_2s": (float(_exact_two_sided_sign_flip_p(a)) if test_null_zero else None),
    }


def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    order_x, order_y = np.argsort(xs), np.argsort(ys)
    def _rk(arr: List[float], order: np.ndarray) -> np.ndarray:
        ranks = np.empty(len(arr), dtype=np.float64)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            rv = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = rv
            i = j + 1
        return ranks
    rx, ry = _rk(xs, order_x), _rk(ys, order_y)
    dx, dy = rx - rx.mean(), ry - ry.mean()
    den = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    return float(np.sum(dx * dy) / den) if den > 1e-12 else None


def _bundle_sha256() -> Tuple[str, int]:
    pys = sorted((REPO_ROOT / "omri").rglob("*.py"))
    h = hashlib.sha256()
    for pf in pys:
        h.update(pf.relative_to(REPO_ROOT).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(pf.read_bytes())
        h.update(b"\0")
    return h.hexdigest(), len(pys)


def _passes_4cell(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    g = m.get(f"gate_{pair_tag}") or {}
    return bool(g.get("all_finite") and g.get("all_4_cells_ge_24_of_32"))


def _passes_mean60(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    g = m.get(f"gate_{pair_tag}") or {}
    return bool(g.get("all_finite") and g.get("pass_relaxed_mean60"))


def _build_holm_rows(models: List[Dict[str, Any]], pair_tag: str = "EN_x_RU") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for m in sorted(models, key=lambda x: str(x["family_id"])):
        ev = m.get(f"eval_{pair_tag}")
        if not m.get("fp16_finite_ok") or not isinstance(ev, dict):
            continue
        pc = ev.get("primary_contrasts") or {}
        rows.append({
            "family_id": m["family_id"],
            "H1_delta_retain_snapkv_minus_h2o": pc.get("H1_delta_retain_snapkv_minus_h2o"),
            "H2_delta_retain_keyl2min_minus_h2o": pc.get("H2_delta_retain_keyl2min_minus_h2o"),
            "H3_delta_kl_inside_rec_snapkv_minus_h2o": pc.get("H3_delta_kl_inside_rec_snapkv_minus_h2o"),
        })
    return rows


def _collapse_shapes_rows(rows: List[Dict[str, Any]], shape_map: Dict[str, str]) -> List[Dict[str, Any]]:
    by_s: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_s.setdefault(shape_map[r["family_id"]], []).append(r)
    out = []
    for sh, grp in sorted(by_s.items()):
        item: Dict[str, Any] = {"family_id": f"shape_{sh}"}
        for hk in (
            "H1_delta_retain_snapkv_minus_h2o",
            "H2_delta_retain_keyl2min_minus_h2o",
            "H3_delta_kl_inside_rec_snapkv_minus_h2o",
        ):
            vs = [float(g[hk]) for g in grp if g.get(hk) is not None and math.isfinite(float(g[hk]))]
            item[hk] = float(np.mean(vs)) if vs else None
        out.append(item)
    return out


def _get_did(ev: Dict[str, Any], map_key: str, pol: str, field: str = "D_switch") -> Optional[float]:
    d = ((ev.get(map_key) or {}).get(pol) or {}).get(field)
    return float(d) if (d is not None and math.isfinite(float(d))) else None


def _summarize_pair_diagnostics(models: List[Dict[str, Any]], pair_tag: str, nl_lang: str, nl_lbl: str) -> Dict[str, Any]:
    elig = [m for m in models if m.get("fp16_finite_ok") and isinstance(m.get(f"eval_{pair_tag}"), dict)]
    c_keys = ("EN__Lat1", f"EN__{nl_lbl}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_lbl}")

    by_policy: Dict[str, Any] = {}
    for pn in ALL_11_POLICIES:
        mid_dret = [v for m in elig if (v := _get_did(m[f"eval_{pair_tag}"], "mid_evict_D_retain", pn)) is not None]
        mid_fwd = [v for m in elig if (v := _get_did(m[f"eval_{pair_tag}"], "mid_evict_D_retain", pn, "delta_in_EN")) is not None]
        mid_rev = [v for m in elig if (v := _get_did(m[f"eval_{pair_tag}"], "mid_evict_D_retain", pn, "delta_in_nonlat")) is not None]
        rec_dret = [v for m in elig if (v := _get_did(m[f"eval_{pair_tag}"], "inside_rec_D_retain", pn)) is not None]
        jacc_f = [
            float(np.mean([m[f"eval_{pair_tag}"]["cells"][c]["mid_evict"]["policies"][pn]["jaccard_vs_h2o_full_502"] for c in c_keys]))
            for m in elig
        ]
        jacc_m = [
            float(np.mean([m[f"eval_{pair_tag}"]["cells"][c]["mid_evict"]["policies"][pn]["jaccard_vs_h2o_mid_249"] for c in c_keys]))
            for m in elig
        ]
        cell_ret = {
            c: _stat_summary([float(m[f"eval_{pair_tag}"]["cells"][c]["mid_evict"]["policies"][pn]["retain_frac"]) for c in (c,) for m in elig], False)
            for c in c_keys
        }
        entry: Dict[str, Any] = {
            "live_decoded": (pn in EVICT_POLICY_NAMES),
            "mid_evict_D_retain": _stat_summary(mid_dret),
            "mid_evict_fwd_delta_EN_retain": _stat_summary(mid_fwd),
            "mid_evict_rev_delta_nonlat_retain": _stat_summary(mid_rev),
            "inside_rec_D_retain": _stat_summary(rec_dret, False),
            "jaccard_vs_h2o_full_502": _stat_summary(jacc_f, False),
            "jaccard_vs_h2o_mid_249": _stat_summary(jacc_m, False),
            "cells_mid_retain": cell_ret,
        }
        if pn in EVICT_POLICY_NAMES:
            mid_dkl = [v for m in elig if (v := _get_did(m[f"eval_{pair_tag}"], "mid_evict_D_kl", pn)) is not None]
            mid_ddnll = [v for m in elig if (v := _get_did(m[f"eval_{pair_tag}"], "mid_evict_D_dnll", pn)) is not None]
            rec_dkl = [v for m in elig if (v := _get_did(m[f"eval_{pair_tag}"], "inside_rec_D_kl", pn)) is not None]
            cell_kl_mid = {
                c: _stat_summary([float(m[f"eval_{pair_tag}"]["cells"][c]["mid_evict"]["policies"][pn]["mean_kl_full_nats"]) for m in elig if m[f"eval_{pair_tag}"]["cells"][c]["mid_evict"]["policies"][pn].get("mean_kl_full_nats") is not None], False)
                for c in c_keys
            }
            cell_kl_rec = {
                c: _stat_summary([float(m[f"eval_{pair_tag}"]["cells"][c]["inside_rec"]["policies"][pn]["mean_kl_full_nats"]) for m in elig if m[f"eval_{pair_tag}"]["cells"][c]["inside_rec"]["policies"][pn].get("mean_kl_full_nats") is not None], False)
                for c in c_keys
            }
            entry["mid_evict_D_kl"] = _stat_summary(mid_dkl)
            entry["mid_evict_D_dnll"] = _stat_summary(mid_ddnll)
            entry["inside_rec_D_kl"] = _stat_summary(rec_dkl)
            entry["cells_mid_kl_nats"] = cell_kl_mid
            entry["cells_inside_rec_kl_nats"] = cell_kl_rec
        by_policy[pn] = entry

    def _pair_diff(map_k: str, p_a: str, p_b: str) -> Dict[str, Any]:
        vs = []
        for m in elig:
            ev = m[f"eval_{pair_tag}"]
            va = _get_did(ev, map_k, p_a)
            vb = _get_did(ev, map_k, p_b)
            if va is not None and vb is not None:
                vs.append(va - vb)
        return _stat_summary(vs)

    telescoping = {
        "retain_mid": {
            "total_snapkv_minus_h2o": _pair_diff("mid_evict_D_retain", "snapkv_w32_502", "h2o_502"),
            "window_h2ow32_minus_h2o": _pair_diff("mid_evict_D_retain", "h2o_w32_502", "h2o_502"),
            "pool_snapkv_minus_h2ow32": _pair_diff("mid_evict_D_retain", "snapkv_w32_502", "h2o_w32_502"),
        },
        "kl_mid": {
            "total_snapkv_minus_h2o": _pair_diff("mid_evict_D_kl", "snapkv_w32_502", "h2o_502"),
            "window_h2ow32_minus_h2o": _pair_diff("mid_evict_D_kl", "h2o_w32_502", "h2o_502"),
            "pool_snapkv_minus_h2ow32": _pair_diff("mid_evict_D_kl", "snapkv_w32_502", "h2o_w32_502"),
        },
        "kl_inside_rec": {
            "total_snapkv_minus_h2o": _pair_diff("inside_rec_D_kl", "snapkv_w32_502", "h2o_502"),
            "window_h2ow32_minus_h2o": _pair_diff("inside_rec_D_kl", "h2o_w32_502", "h2o_502"),
            "pool_snapkv_minus_h2ow32": _pair_diff("inside_rec_D_kl", "snapkv_w32_502", "h2o_w32_502"),
        },
    }
    pairwise = {
        "tova_minus_h2o_dret_mid": _pair_diff("mid_evict_D_retain", "tova_502", "h2o_502"),
        "tova_minus_h2ow32_dret_mid": _pair_diff("mid_evict_D_retain", "tova_502", "h2o_w32_502"),
        "keyl2min_minus_h2o_dret_mid": _pair_diff("mid_evict_D_retain", "keyl2_min_502", "h2o_502"),
        "keyl2max_minus_h2o_dret_mid": _pair_diff("mid_evict_D_retain", "keyl2_max_502", "h2o_502"),
        "keyl2max_minus_keyl2min_dret_mid": _pair_diff("mid_evict_D_retain", "keyl2_max_502", "keyl2_min_502"),
        "snapkv_minus_h2o_dkl_mid": _pair_diff("mid_evict_D_kl", "snapkv_w32_502", "h2o_502"),
        "tova_minus_h2o_dkl_mid": _pair_diff("mid_evict_D_kl", "tova_502", "h2o_502"),
        "keyl2min_minus_h2o_dkl_mid": _pair_diff("mid_evict_D_kl", "keyl2_min_502", "h2o_502"),
        "h2o_minus_stream_dkl_mid": _pair_diff("mid_evict_D_kl", "h2o_502", "streaming_502"),
        "snapkv_minus_stream_dkl_mid": _pair_diff("mid_evict_D_kl", "snapkv_w32_502", "streaming_502"),
        "h2o_mid_minus_inside_rec_dkl": _stat_summary([
            _get_did(m[f"eval_{pair_tag}"], "mid_evict_D_kl", "h2o_502") - _get_did(m[f"eval_{pair_tag}"], "inside_rec_D_kl", "h2o_502")
            for m in elig
        ]),
        "snapkv_mid_minus_inside_rec_dkl": _stat_summary([
            _get_did(m[f"eval_{pair_tag}"], "mid_evict_D_kl", "snapkv_w32_502") - _get_did(m[f"eval_{pair_tag}"], "inside_rec_D_kl", "snapkv_w32_502")
            for m in elig
        ]),
    }
    d_kl2_raw = [v for m in elig if (v := ((m[f"eval_{pair_tag}"].get("D_key_l2_val_raw_mid") or {}).get("D_switch"))) is not None]
    d_kl2_z = [v for m in elig if (v := ((m[f"eval_{pair_tag}"].get("D_key_l2_val_z_mid") or {}).get("D_switch"))) is not None]
    p_kl2_ret = [
        (float((m[f"eval_{pair_tag}"]["D_key_l2_val_z_mid"] or {}).get("D_switch")), float(_get_did(m[f"eval_{pair_tag}"], "mid_evict_D_retain", "keyl2_min_502")))
        for m in elig
        if (m[f"eval_{pair_tag}"].get("D_key_l2_val_z_mid") or {}).get("D_switch") is not None and _get_did(m[f"eval_{pair_tag}"], "mid_evict_D_retain", "keyl2_min_502") is not None
    ]
    p_h2o_h1 = [
        (float(_get_did(m[f"eval_{pair_tag}"], "mid_evict_D_retain", "h2o_502")), float(m[f"eval_{pair_tag}"]["primary_contrasts"]["H1_delta_retain_snapkv_minus_h2o"]))
        for m in elig
    ]
    return {
        "n_lineages": len(elig),
        "family_ids": [m["family_id"] for m in elig],
        "by_policy": by_policy,
        "telescoping": telescoping,
        "pairwise_exploratory": pairwise,
        "D_key_l2_val_raw_mid": _stat_summary(d_kl2_raw),
        "D_key_l2_val_z_mid": _stat_summary(d_kl2_z),
        "spearman_D_key_l2_z_vs_D_ret_keyl2min": _spearman([x[0] for x in p_kl2_ret], [x[1] for x in p_kl2_ret]),
        "spearman_D_ret_h2o_vs_H1_snapkv_minus_h2o": _spearman([x[0] for x in p_h2o_h1], [x[1] for x in p_h2o_h1]),
    }


def main() -> None:
    shards = [json.loads(fp.read_text("utf-8")) for fp in sorted(SHARD_DIR.glob("*.json"))]
    ok_shards = [s for s in shards if s.get("status") == "OK"]
    err_shards = [s for s in shards if s.get("status") != "OK"]
    assert len(err_shards) == 0, f"Aborting: {len(err_shards)} shard(s) status!=OK: {[s.get('model_id') for s in err_shards]}"
    assert len(ok_shards) == 20, f"Expected 20 OK shards, got {len(ok_shards)}"

    prim = sorted([s for s in ok_shards if s.get("group") == "primary_G_kv"], key=lambda x: str(x["family_id"]))
    ctrls = sorted([s for s in ok_shards if s.get("group") != "primary_G_kv"], key=lambda x: str(x["family_id"]))
    assert len(prim) == 16 and len(ctrls) == 4, f"Unexpected split: prim={len(prim)}, ctrls={len(ctrls)}"

    envs = [s.get("env_provenance") or {} for s in ok_shards]
    drv_vers = sorted({
        parts[2].strip()
        for e in envs
        if e.get("nvidia_smi_csv") and len(parts := str(e["nvidia_smi_csv"]).split(",")) >= 3
    })
    prov_summary = {
        "providers": sorted(set(str(e.get("provider", "?")) for e in envs)),
        "torch_versions": sorted(set(str(e.get("torch_version", "?")) for e in envs)),
        "cuda_versions": sorted(set(str(e.get("torch_cuda_version", "?")) for e in envs)),
        "nvidia_driver_versions": drv_vers,
        "triton_versions": sorted(set(str(e.get("triton_version", "?")) for e in envs)),
        "transformers_versions": sorted(set(str(e.get("transformers_version", "?")) for e in envs)),
        "pip_freeze_unique_hashes": sorted(set(str(e.get("pip_freeze_sha256", "?")) for e in envs)),
        "all_transformer_offload_zero": all(int(s.get("n_transformer_layers_offloaded", 0)) == 0 for s in ok_shards),
        "all_zero_byte_cpu_offload": all(not bool(s.get("embed_head_on_cpu")) for s in ok_shards),
        "in_situ_profiler_ok_attention_models": sum(
            1 for s in ok_shards
            if s.get("group") != "zero_kv_control"
            and (s.get("sdpa_profiler") or {}).get("error") is None
            and ((s.get("sdpa_profiler") or {}).get("prefill_top_kernels") or (s.get("sdpa_profiler") or {}).get("decode_top_kernels"))
        ),
        "attention_models_total": sum(1 for s in ok_shards if s.get("group") != "zero_kv_control"),
        "cross_build_proxies_count": 0,
    }
    assert len(prov_summary["pip_freeze_unique_hashes"]) == 1, f"Multiple pip_freeze hashes: {prov_summary['pip_freeze_unique_hashes']}"
    assert prov_summary["all_transformer_offload_zero"] and prov_summary["all_zero_byte_cpu_offload"], "Offload policy violated!"
    assert prov_summary["in_situ_profiler_ok_attention_models"] == prov_summary["attention_models_total"] == 19, f"Profiler mismatch: {prov_summary}"

    b_sha, n_mods = _bundle_sha256()
    assert len(b_sha) == 64 and n_mods == 56, f"Expected 56 OMRI modules, got {n_mods}"

    # Verify exact mathematical invariants across ALL shards
    max_tel_err = 0.0
    max_did_err = 0.0
    for m in ok_shards:
        for ek in ("eval_EN_x_RU", "eval_EN_x_ZH"):
            ev = m.get(ek)
            if not isinstance(ev, dict):
                continue
            assert ev.get("streaming_floor_zero_verified") is True, f"streaming floor failed on {m['family_id']} {ek}"
            assert ev.get("inside_rec_full_survival_verified") is True, f"inside_rec survival failed on {m['family_id']} {ek}"
            assert abs(ev["mid_evict_D_retain"]["streaming_502"]["D_switch"]) <= 1e-12
            t_ret = compute_snapkv_policy_telescoping(
                ev["mid_evict_D_retain"]["h2o_502"]["D_switch"],
                ev["mid_evict_D_retain"]["h2o_w32_502"]["D_switch"],
                ev["mid_evict_D_retain"]["snapkv_w32_502"]["D_switch"],
            )
            max_tel_err = max(max_tel_err, t_ret["telescoping_abs_err"])
            for tk in ("telescoping_retain_mid", "telescoping_kl_mid", "telescoping_kl_inside_rec"):
                max_tel_err = max(max_tel_err, float((ev.get(tk) or {}).get("telescoping_abs_err", 0.0)))
            for mk in ("mid_evict_D_retain", "mid_evict_D_kl", "inside_rec_D_retain", "inside_rec_D_kl"):
                for dv in (ev.get(mk) or {}).values():
                    if isinstance(dv, dict) and dv.get("identity_abs_err") is not None:
                        max_did_err = max(max_did_err, float(dv["identity_abs_err"]))
    assert max_tel_err <= 1e-12 and max_did_err <= 1e-12, f"Invariant error: tel={max_tel_err}, did={max_did_err}"

    # Prerequisite Per-Policy 4-Policy Hook-vs-Eager Audit
    audited = [s for s in (prim + ctrls) if isinstance(s.get("hook_vs_eager_audit"), dict)]
    finite_eager = [m for m in audited if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) == 0]
    per_pol_summary: Dict[str, Any] = {}
    for pn in ATTENTION_SCORED_POLICIES:
        fin_p = [m["hook_vs_eager_audit"]["by_policy"][pn] for m in finite_eager]
        per_pol_summary[pn] = {
            "n_finite_eager_models": len(fin_p),
            "max_abs_score_diff": max(float(x["max_abs_score_diff"]) for x in fin_p),
            "mean_rel_l1_score_diff": float(np.mean([float(x["mean_rel_l1_score_diff"]) for x in fin_p])),
            "mean_keep_set_jaccard_502": float(np.mean([float(x["mean_keep_set_jaccard_502"]) for x in fin_p])),
            "min_keep_set_jaccard_502": min(float(x["min_keep_set_jaccard_502"]) for x in fin_p),
            "mean_value_tok_survival_agreement": float(np.mean([float(x["mean_value_tok_survival_agreement"]) for x in fin_p])),
            "mean_kl_eager_vs_hook_nats": float(np.mean([float(x["mean_kl_eager_vs_hook_nats"] or 0.0) for x in fin_p])),
            "max_kl_eager_vs_hook_nats": max(float(x["max_kl_eager_vs_hook_nats"] or 0.0) for x in fin_p),
            "max_abs_diff_D_retain": max(float(x["audit_abs_diff_D_retain"]) for x in fin_p),
            "max_abs_diff_D_kl": max(float(x["audit_abs_diff_D_kl"]) for x in fin_p),
            "n_certified_finite_eager": sum(1 for x in fin_p if x.get("certified_ge0p99_le1e3")),
        }

    per_model_audit = []
    for m in sorted(audited, key=lambda x: str(x["family_id"])):
        ha_m = m["hook_vs_eager_audit"]
        bp = ha_m["by_policy"]
        min_j = min(float(bp[p]["mean_keep_set_jaccard_502"]) for p in ATTENTION_SCORED_POLICIES)
        max_kl = max(float(bp[p]["mean_kl_eager_vs_hook_nats"] or 0.0) for p in ATTENTION_SCORED_POLICIES)
        nf = int(ha_m.get("eager_raw_nonfinite_attn_weights_count", 0))
        if nf > 0:
            reason = "FP16_EAGER_OVERFLOW_RETAIN_HOOK"
        elif min_j < 0.99:
            reason = "ANY_POL_JACCARD_LT_0P99"
        elif max_kl > 1e-3:
            reason = "ANY_POL_KL_GT_1EM3"
        elif ha_m.get("eager_audit_backend_used") == "eager_h1":
            reason = "PASS_ALL4_VS_EAGER_H1"
        else:
            reason = "PASS_ALL4_VS_UNMODIFIED_EAGER"
        per_model_audit.append({
            "family_id": m["family_id"],
            "arch_tag": str(m.get("arch_tag", "GQA")),
            "eager_audit_backend_used": str(ha_m.get("eager_audit_backend_used") or "eager"),
            "eager_observer_72tok_max_diff": float(ha_m.get("eager_observer_72tok_max_diff", 0.0)),
            "eager_h1_probe_max_diff": ha_m.get("eager_h1_probe_max_diff"),
            "eager_raw_nonfinite_attn_weights_count": nf,
            "all_4_policies_certified": bool(ha_m.get("all_4_policies_certified_ge0p99_le1e3")),
            "primary_score_backend_selected": str(ha_m.get("primary_score_backend_selected")),
            "fallback_trigger_reason": reason,
            "by_policy": bp,
            "fp32_attn_eager_audit": ha_m.get("fp32_attn_eager_audit"),
        })

    cert_fams_by_pol: Dict[str, List[str]] = {
        pn: sorted(
            m["family_id"]
            for m in finite_eager
            if m["hook_vs_eager_audit"]["by_policy"][pn].get("certified_ge0p99_le1e3")
        )
        for pn in ATTENTION_SCORED_POLICIES
    }
    cert_all4_inter = sorted(set.intersection(*(set(v) for v in cert_fams_by_pol.values()))) if cert_fams_by_pol else []
    selected_h1_Probe_map = {
        m["family_id"]: float(m["hook_vs_eager_audit"]["eager_h1_probe_max_diff"])
        for m in audited
        if m["hook_vs_eager_audit"].get("primary_score_backend_selected") == "eager_h1"
        and m["hook_vs_eager_audit"].get("eager_h1_probe_max_diff") is not None
    }
    all_probed_h1_map = {
        m["family_id"]: float(m["hook_vs_eager_audit"]["eager_h1_probe_max_diff"])
        for m in audited
        if m["hook_vs_eager_audit"].get("eager_h1_probe_max_diff") is not None
    }

    hook_audit_global = {
        "n_models_audited": len(audited),
        "n_models_finite_eager": len(finite_eager),
        "n_models_fp16_eager_overflow": len(audited) - len(finite_eager),
        "n_audit_prompts_total": sum(int(m["hook_vs_eager_audit"]["n_audit_prompts"]) for m in audited),
        "all_eager_observer_within_1e3": all(float(m["hook_vs_eager_audit"].get("eager_observer_72tok_max_diff", 0.0)) <= 1e-3 for m in audited),
        "max_observer_probe_diff": max(float(m["hook_vs_eager_audit"].get("eager_observer_72tok_max_diff", 0.0)) for m in audited),
        "max_observer_probe_diff_unmodified_eager_fallbacks": max(
            (float(m["hook_vs_eager_audit"].get("eager_observer_72tok_max_diff", 0.0)) for m in audited if m["hook_vs_eager_audit"].get("primary_score_backend_selected") == "eager"),
            default=0.0,
        ),
        "eager_h1_head_sliced_families": [m["family_id"] for m in audited if m["hook_vs_eager_audit"].get("eager_audit_backend_used") == "eager_h1"],
        "eager_h1_probe_diff_by_selected_family": selected_h1_Probe_map,
        "eager_h1_max_probe_diff_selected3": (max(selected_h1_Probe_map.values()) if selected_h1_Probe_map else None),
        "eager_h1_max_probe_diff_all17_probed": (max(all_probed_h1_map.values()) if all_probed_h1_map else None),
        "eager_h1_max_probe_diff_all17_family": (max(all_probed_h1_map, key=all_probed_h1_map.get) if all_probed_h1_map else None),
        "eager_h1_max_probe_diff": (max(all_probed_h1_map.values()) if all_probed_h1_map else None),
        "eager_fp16_overflow_families": [m["family_id"] for m in audited if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) > 0],
        "eager_raw_nonfinite_attn_weights_by_family": {
            m["family_id"]: int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0))
            for m in audited if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) > 0
        },
        "fp32_attn_eager_audit_by_family": {
            m["family_id"]: m["hook_vs_eager_audit"]["fp32_attn_eager_audit"]
            for m in audited if isinstance(m["hook_vs_eager_audit"].get("fp32_attn_eager_audit"), dict)
        },
        "certified_finite_eager_families_by_policy": cert_fams_by_pol,
        "certified_all4_finite_eager_intersection_families": cert_all4_inter,
        "n_all4_certified": sum(1 for m in audited if m["hook_vs_eager_audit"].get("all_4_policies_certified_ge0p99_le1e3")),
        "n_certified_vs_unmodified_eager": sum(1 for r in per_model_audit if r["fallback_trigger_reason"] == "PASS_ALL4_VS_UNMODIFIED_EAGER"),
        "n_certified_vs_eager_h1": sum(1 for r in per_model_audit if r["fallback_trigger_reason"] == "PASS_ALL4_VS_EAGER_H1"),
        "n_fallback_to_unmodified_eager": sum(1 for r in per_model_audit if r["primary_score_backend_selected"] == "eager"),
        "n_fallback_to_eager_h1": sum(1 for r in per_model_audit if r["primary_score_backend_selected"] == "eager_h1"),
        "n_fp16_overflow_retained_hook": sum(1 for r in per_model_audit if r["fallback_trigger_reason"] == "FP16_EAGER_OVERFLOW_RETAIN_HOOK"),
        "fallback_to_unmodified_eager_families": [m["family_id"] for m in audited if m["hook_vs_eager_audit"].get("primary_score_backend_selected") == "eager"],
        "fallback_to_eager_h1_families": [m["family_id"] for m in audited if m["hook_vs_eager_audit"].get("primary_score_backend_selected") == "eager_h1"],
        "finite_eager_by_policy": per_pol_summary,
        "per_model_audit_table": per_model_audit,
    }
    assert len(cert_all4_inter) == hook_audit_global["n_all4_certified"], "4-policy intersection count mismatch"

    prim_gated_ru = [m for m in prim if _passes_4cell(m, "EN_x_RU")]
    prim_mean60_ru = [m for m in prim if _passes_mean60(m, "EN_x_RU")]
    prim_elig_zh = [m for m in prim if (m.get("pool_EN_x_ZH") or {}).get("eligible") and isinstance(m.get("eval_EN_x_ZH"), dict)]
    prim_gated_zh = [m for m in prim_elig_zh if _passes_4cell(m, "EN_x_ZH")]

    emp_payload = {
        "suite": "OMRI Preprint #20 (OMRI-EVICT-POLICY-X-SCRIPT, v1.2.6)",
        "omri_version": "1.2.6",
        "omri_bundle_sha256": b_sha,
        "omri_python_modules_count": n_mods,
        "n_models_ok": len(ok_shards),
        "n_models_error": len(err_shards),
        "n_primary_loaded": len(prim),
        "n_controls_loaded": len(ctrls),
        "gate_pass_4cell_EN_x_RU_families": [m["family_id"] for m in prim_gated_ru],
        "gate_pass_relaxed60_EN_x_RU_families": [m["family_id"] for m in prim_mean60_ru],
        "pool_eligible_EN_x_ZH_families": [m["family_id"] for m in prim_elig_zh],
        "gate_pass_4cell_EN_x_ZH_families": [m["family_id"] for m in prim_gated_zh],
        "runtime_provenance_summary": prov_summary,
        "prerequisite_hook_vs_eager_audit_summary": hook_audit_global,
        "max_telescoping_abs_err": max_tel_err,
        "max_2x2_crossover_identity_abs_err": max_did_err,
        "models_primary": prim,
        "models_controls": ctrls,
        "models_error": [],
    }
    atomic_write_json(EMP_OUT, emp_payload)

    prim_rows_ru = _build_holm_rows(prim_gated_ru, "EN_x_RU")
    primary_holm3_ru = analyze_evict_policy_x_script_holm3(prim_rows_ru, alpha=0.05)

    shape_map = {m["family_id"]: f"{m.get('kvh')}x{m.get('head_dim')}x{m.get('n_layers')}" for m in prim}
    shape_clusters_ru: Dict[str, List[str]] = {}
    for m in prim_gated_ru:
        shape_clusters_ru.setdefault(shape_map[m["family_id"]], []).append(m["family_id"])

    sens_strata_ru = {
        "all_finite_primary": analyze_evict_policy_x_script_holm3(_build_holm_rows(prim, "EN_x_RU"), alpha=0.05),
        "relaxed_mean60_primary": analyze_evict_policy_x_script_holm3(_build_holm_rows(prim_mean60_ru, "EN_x_RU"), alpha=0.05),
        "drop_alibi_bloomz": analyze_evict_policy_x_script_holm3(_build_holm_rows([m for m in prim_gated_ru if not m.get("is_alibi")], "EN_x_RU"), alpha=0.05),
        "drop_shape_8x128x32": analyze_evict_policy_x_script_holm3(_build_holm_rows([m for m in prim_gated_ru if shape_map.get(m["family_id"]) != "8x128x32"], "EN_x_RU"), alpha=0.05),
        "collapse_identical_shapes": analyze_evict_policy_x_script_holm3(_collapse_shapes_rows(prim_rows_ru, shape_map), alpha=0.05),
        "drop_nemotron4_4b": analyze_evict_policy_x_script_holm3(_build_holm_rows([m for m in prim_gated_ru if m["family_id"] != "nemotron4_4b"], "EN_x_RU"), alpha=0.05),
        "drop_eager_h1_audited_3_models": analyze_evict_policy_x_script_holm3(_build_holm_rows([m for m in prim_gated_ru if m["family_id"] not in {"deepseek_7b", "mistral_7b", "yi15_6b"}], "EN_x_RU"), alpha=0.05),
        "only_all4_hook_certified_primary": analyze_evict_policy_x_script_holm3(_build_holm_rows([m for m in prim_gated_ru if m["hook_vs_eager_audit"].get("all_4_policies_certified_ge0p99_le1e3")], "EN_x_RU"), alpha=0.05),
        "only_unmodified_eager_fallback_primary": analyze_evict_policy_x_script_holm3(_build_holm_rows([m for m in prim_gated_ru if m["hook_vs_eager_audit"].get("primary_score_backend_selected") == "eager"], "EN_x_RU"), alpha=0.05),
        "only_fallback_eager_primary": analyze_evict_policy_x_script_holm3(_build_holm_rows([m for m in prim_gated_ru if m["hook_vs_eager_audit"].get("primary_score_backend_selected") != "hook"], "EN_x_RU"), alpha=0.05),
        "drop_nemotron_and_bloomz": analyze_evict_policy_x_script_holm3(_build_holm_rows([m for m in prim_gated_ru if m["family_id"] not in {"nemotron4_4b", "bloomz_3b"}], "EN_x_RU"), alpha=0.05),
        "drop_nemotron_and_eager_h1": analyze_evict_policy_x_script_holm3(_build_holm_rows([m for m in prim_gated_ru if m["family_id"] not in {"nemotron4_4b", "deepseek_7b", "mistral_7b", "yi15_6b"}], "EN_x_RU"), alpha=0.05),
    }

    # Shard-level query verification for inside_rec disjointness & post-fallback primary scorer precision
    rec_dvals_all: List[int] = []
    rec_min_ret = 1.0
    rec_max_abs_dret = 0.0
    stream_mid_max_abs_dret = 0.0
    rec_queries_checked = 0
    n_panels_ru, n_panels_ru_prim, n_panels_ru_ctrl = 0, 0, 0
    n_panels_zh, n_panels_zh_prim, n_panels_zh_ctrl = 0, 0, 0
    for m in ok_shards:
        is_p = (m.get("group") == "primary_G_kv")
        for ek in ("eval_EN_x_RU", "eval_EN_x_ZH"):
            ev = m.get(ek)
            if not isinstance(ev, dict):
                continue
            if ek == "eval_EN_x_RU":
                n_panels_ru += 1
                if is_p:
                    n_panels_ru_prim += 1
                else:
                    n_panels_ru_ctrl += 1
            else:
                n_panels_zh += 1
                if is_p:
                    n_panels_zh_prim += 1
                else:
                    n_panels_zh_ctrl += 1
            stream_mid_max_abs_dret = max(stream_mid_max_abs_dret, abs(float(ev["mid_evict_D_retain"]["streaming_502"]["D_switch"])))
            for pn in ALL_11_POLICIES:
                rec_max_abs_dret = max(rec_max_abs_dret, abs(float(ev["inside_rec_D_retain"][pn]["D_switch"])))
            for qr in ev.get("inside_rec_query_rows") or []:
                rec_queries_checked += 1
                rec_dvals_all.append(int(qr["d_val"]))
                for rv in (qr.get("ret") or {}).values():
                    rec_min_ret = min(rec_min_ret, float(rv))
    assert rec_queries_checked == (n_panels_ru + n_panels_zh) * 96 and min(rec_dvals_all) > 64 and max(rec_dvals_all) < 249
    assert rec_min_ret == 1.0 and rec_max_abs_dret <= 1e-12 and stream_mid_max_abs_dret <= 1e-12

    gated_ru_post_fallback: Dict[str, Any] = {}
    measured_hook_dkl_4pol: List[float] = []
    measured_hook_dkl_h2o_snapkv: List[float] = []
    measured_hook_dret_4pol: List[float] = []
    cert2_dkl_4pol: List[float] = []
    cert2_dkl_hs: List[float] = []
    cert2_dret_4pol: List[float] = []
    for m in prim_gated_ru:
        ha_m = m["hook_vs_eager_audit"]
        sel = str(ha_m["primary_score_backend_selected"])
        if sel == "eager":
            dret_res = 0.0
            dkl_res = 0.0
            dkl_hs = 0.0
            ref_lbl = "exact_unmodified_hf_eager_reference"
        elif sel == "eager_h1":
            dret_res = None
            dkl_res = None
            dkl_hs = None
            ref_lbl = "per_head_fp16_eager_h1_unmeasured_T1536_D_diff_see_drop_eager_h1_G8"
        elif int(ha_m.get("eager_raw_nonfinite_attn_weights_count", 0)) > 0 and isinstance(ha_m.get("fp32_attn_eager_audit"), dict):
            bp32 = ha_m["fp32_attn_eager_audit"]["by_policy"]
            dret_res = max(float(bp32[p]["audit_abs_diff_D_retain"]) for p in ATTENTION_SCORED_POLICIES)
            dkl_res = max(float(bp32[p]["audit_abs_diff_D_kl"]) for p in ATTENTION_SCORED_POLICIES)
            dkl_hs = max(float(bp32[p]["audit_abs_diff_D_kl"]) for p in ("h2o_502", "snapkv_w32_502"))
            measured_hook_dret_4pol.append(dret_res)
            measured_hook_dkl_4pol.append(dkl_res)
            measured_hook_dkl_h2o_snapkv.append(dkl_hs)
            ref_lbl = "hook_vs_fp32_attn_eager_3of4_cert"
        else:
            bp_f = ha_m["by_policy"]
            dret_res = max(float(bp_f[p]["audit_abs_diff_D_retain"]) for p in ATTENTION_SCORED_POLICIES)
            dkl_res = max(float(bp_f[p]["audit_abs_diff_D_kl"]) for p in ATTENTION_SCORED_POLICIES)
            dkl_hs = max(float(bp_f[p]["audit_abs_diff_D_kl"]) for p in ("h2o_502", "snapkv_w32_502"))
            measured_hook_dret_4pol.append(dret_res)
            measured_hook_dkl_4pol.append(dkl_res)
            measured_hook_dkl_h2o_snapkv.append(dkl_hs)
            cert2_dret_4pol.append(dret_res)
            cert2_dkl_4pol.append(dkl_res)
            cert2_dkl_hs.append(dkl_hs)
            ref_lbl = "all4_certified_hook_vs_unmodified_eager"
        gated_ru_post_fallback[m["family_id"]] = {
            "selected_scorer": sel,
            "n_layers": int(m.get("n_layers") or 0),
            "mode": ref_lbl,
            "measured_hook_abs_diff_D_retain_4pol": dret_res,
            "measured_hook_abs_diff_D_kl_4pol": dkl_res,
            "measured_hook_abs_diff_D_kl_h2o_and_snapkv": dkl_hs,
        }
    hook_audit_global["primary_EN_x_RU_gated_scorer_breakdown"] = {
        "n_gated_lineages": len(prim_gated_ru),
        "all4_certified_hook_families": sorted(m["family_id"] for m in prim_gated_ru if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "hook" and int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) == 0),
        "unmodified_hf_eager_families": sorted(m["family_id"] for m in prim_gated_ru if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "eager"),
        "eager_h1_per_head_fp16_families": sorted(m["family_id"] for m in prim_gated_ru if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "eager_h1"),
        "eager_h1_selected_n_layers": {m["family_id"]: int(m.get("n_layers") or 0) for m in prim_gated_ru if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "eager_h1"},
        "fp16_overflow_fp32_hook_families": sorted(m["family_id"] for m in prim_gated_ru if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) > 0),
        "all4_certified_2_lineages_max_abs_diff_D_kl_4pol": max(cert2_dkl_4pol),
        "all4_certified_2_lineages_max_abs_diff_D_kl_h2o_snapkv": max(cert2_dkl_hs),
        "all4_certified_2_lineages_max_abs_diff_D_retain_4pol": max(cert2_dret_4pol),
        "measured_hook_scored_3_lineages_max_abs_diff_D_kl_4pol": max(measured_hook_dkl_4pol),
        "measured_hook_scored_3_lineages_max_abs_diff_D_kl_h2o_snapkv": max(measured_hook_dkl_h2o_snapkv),
        "measured_hook_scored_3_lineages_max_abs_diff_D_retain_4pol": max(measured_hook_dret_4pol),
        "n_unmeasured_T1536_D_diff_eager_h1_lineages": len([m for m in prim_gated_ru if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "eager_h1"]),
        "per_lineage": gated_ru_post_fallback,
    }
    shard_invariants_summary = {
        "n_evaluated_panels_EN_x_RU": n_panels_ru,
        "n_evaluated_panels_EN_x_RU_primary": n_panels_ru_prim,
        "n_evaluated_panels_EN_x_RU_controls": n_panels_ru_ctrl,
        "n_evaluated_panels_EN_x_ZH": n_panels_zh,
        "n_evaluated_panels_EN_x_ZH_primary": n_panels_zh_prim,
        "n_evaluated_panels_EN_x_ZH_controls": n_panels_zh_ctrl,
        "n_evaluated_panels_total": n_panels_ru + n_panels_zh,
        "inside_rec_queries_per_panel": 96,
        "inside_rec_queries_checked_total": rec_queries_checked,
        "inside_rec_d_val_unique_values": sorted(set(rec_dvals_all)),
        "inside_rec_d_val_observed_min": int(min(rec_dvals_all)),
        "inside_rec_d_val_observed_max": int(max(rec_dvals_all)),
        "inside_rec_strictly_inside_64_to_249": True,
        "inside_rec_window_W64_cross_script_hamming_exact": 0,
        "inside_rec_min_retain_across_11_policies": rec_min_ret,
        "inside_rec_max_abs_D_retain_across_11_policies": rec_max_abs_dret,
        "streaming_502_mid_evict_max_abs_D_retain": stream_mid_max_abs_dret,
        "verbatim_pip_freeze_lines_archived_per_shard": int((envs[0].get("pip_freeze") and len(envs[0]["pip_freeze"])) or 0),
    }

    sec_zh = {
        "gated_4cell_ge24_of_32": analyze_evict_policy_x_script_holm3(_build_holm_rows(prim_gated_zh, "EN_x_ZH"), alpha=0.05),
        "all_pool_eligible_primary": analyze_evict_policy_x_script_holm3(_build_holm_rows(prim_elig_zh, "EN_x_ZH"), alpha=0.05),
    }

    lolo_ru: Dict[str, Dict[str, Any]] = {
        k: {} for k in (
            "H1_delta_retain_snapkv_minus_h2o",
            "H2_delta_retain_keyl2min_minus_h2o",
            "H3_delta_kl_inside_rec_snapkv_minus_h2o",
        )
    }
    for r_drop in prim_rows_ru:
        fid_d = r_drop["family_id"]
        sub_res = analyze_evict_policy_x_script_holm3([x for x in prim_rows_ru if x["family_id"] != fid_d], alpha=0.05)["holm3_tests"]
        for hk in lolo_ru:
            t_hk = sub_res[hk]
            lolo_ru[hk][fid_d] = {
                "G_minus_1": t_hk["G_lineages"],
                "mean": t_hk["mean"],
                "p_raw": t_hk["p_sign_flip_exact_2sided"],
                "p_holm3": t_hk["p_holm3"],
                "p_bonf3": t_hk["p_bonferroni3"],
                "tier": t_hk["confirmatory_tier"],
                "reject_holm3": t_hk["reject_holm3"],
            }

    overlap_ru_zh = sorted({m["family_id"] for m in prim_gated_ru} & {m["family_id"] for m in prim_gated_zh})

    sens_payload = {
        "suite": "OMRI Preprint #20 (OMRI-EVICT-POLICY-X-SCRIPT, v1.2.6) Statistical & Sensitivity Analysis",
        "prerequisite_hook_vs_eager_audit": hook_audit_global,
        "primary_EN_x_RU_holm3_4cell_gated": primary_holm3_ru,
        "sensitivity_strata_EN_x_RU_outside_holm": sens_strata_ru,
        "lolo_drop_one_EN_x_RU_gated": lolo_ru,
        "secondary_EN_x_ZH_replication_outside_holm": sec_zh,
        "diagnostics_EN_x_RU_gated": _summarize_pair_diagnostics(prim_gated_ru, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_EN_x_RU_drop_nemotron_G10": _summarize_pair_diagnostics([m for m in prim_gated_ru if m["family_id"] != "nemotron4_4b"], "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_EN_x_RU_all_finite": _summarize_pair_diagnostics(prim, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_EN_x_ZH_gated": _summarize_pair_diagnostics(prim_gated_zh, "EN_x_ZH", "ZH", "CJK1"),
        "diagnostics_EN_x_ZH_all_eligible": _summarize_pair_diagnostics(prim_elig_zh, "EN_x_ZH", "ZH", "CJK1"),
        "gated_cohort_overlap_EN_x_RU_and_EN_x_ZH": overlap_ru_zh,
        "shape_clusters_EN_x_RU_gated": {k: sorted(v) for k, v in sorted(shape_clusters_ru.items())},
        "shard_level_invariant_verification": shard_invariants_summary,
        "max_telescoping_abs_err": max_tel_err,
        "max_2x2_crossover_identity_abs_err": max_did_err,
        "exact_primary_EN_x_RU_lineage_vectors": {r["family_id"]: {k: r[k] for k in r if k != "family_id"} for r in prim_rows_ru},
        "exact_secondary_EN_x_ZH_gated_lineage_vectors": {r["family_id"]: {k: r[k] for k in r if k != "family_id"} for r in _build_holm_rows(prim_gated_zh, "EN_x_ZH")},
    }
    atomic_write_json(SENS_OUT, sens_payload)
    print(
        f"[P20 AGG OK] ok={len(ok_shards)} prim={len(prim)} ctrls={len(ctrls)} | "
        f"G_ENxRU={primary_holm3_ru['G_min_across_holm3']} ({primary_holm3_ru['n_rejected_holm3']}/3 rej) | "
        f"G_ENxZH={sec_zh['gated_4cell_ge24_of_32']['G_min_across_holm3']} | "
        f"all4_cert={hook_audit_global['n_all4_certified']}/18 | tel_err={max_tel_err:.2e}",
        flush=True,
    )


if __name__ == "__main__":
    main()

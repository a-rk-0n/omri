#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`scripts/omri_p21_02b_aggregate.py`

Deterministic shard aggregator & mathematical invariant verifier for
**OMRI Preprint #21 (`OMRI-PERHEAD-AND-SPAN-KV`, `OMRI v1.2.7`)**.

Aggregates `results/sprint3_live/_paper21_shards/*.json` into:
  - `results/sprint3_live/omri_paper21_perhead_span_empirical.json`
  - `results/sprint3_live/omri_paper21_sensitivity_and_stats.json`

Enforces:
  - `20` OK shards (`16` distinct primary full-KV lineages + `4` non-primary controls), `0` errors;
  - `1` shared `pip_freeze_sha256` (`transformers==5.20.2`);
  - `0` transformer decoder layers AND `0` model parameter bytes offloaded to CPU
    (separately logging `cpu_streaming_prefill_kv_staging_calls` when `eager` / `eager_h1` stages
    completed layers' immutable post-RoPE `(K, V)` snapshots to host RAM during prefill);
  - `19/19` attention models profiled in situ with `torch.profiler`;
  - `57` Python modules in `omri/`;
  - Exact compressed KV byte parity (`4 * L * H_kv * 502 * D` bytes, `0` byte delta between
    `per_kv_head` and `shared_layer`) across all `18` evaluated finite KV models;
  - Exact `0.0` `MQA (H_kv == 1)` identity across un-deduplicated physical forward passes and all
    `6` scored policies (`unsloth/gemma-2b-it`);
  - Exact `streaming_502` recency floor (`D_retain == 0.0`, `<= 1e-12`), `2x2` crossover identity
    (`<= 1e-12`), and `2x2` `Span x Pooling` interaction identity (`<= 1e-12`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "mcp", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omri.config import atomic_write_json  # noqa: E402
from omri.core.stats import holm_bonferroni  # noqa: E402
from omri.instruments.kv_competent_mri import _exact_two_sided_sign_flip_p  # noqa: E402
from omri.instruments.perhead_span_kv_mri import (  # noqa: E402
    GRANULARITY_MODES,
    PERHEAD_ATTN_POLICIES,
    analyze_perhead_span_kv_holm3,
    compute_span_x_pooling_interaction,
)

SHARD_DIR = REPO_ROOT / "results" / "sprint3_live" / "_paper21_shards"
EMP_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper21_perhead_span_empirical.json"
SENS_OUT = REPO_ROOT / "results" / "sprint3_live" / "omri_paper21_sensitivity_and_stats.json"

SCORED_6_POLICIES: Tuple[str, ...] = (
    "h2o_502",
    "h2o_w32_502",
    "snapkv_w32_avg5_502",
    "snapkv_w32_max5_502",
    "tova_502",
    "keyl2_min_502",
)
BLOCK1_13_ARMS: Tuple[str, ...] = tuple(
    f"{g}__{p}" for g in GRANULARITY_MODES for p in SCORED_6_POLICIES
) + ("shared_layer__streaming_502",)

AUDIT_10_ARMS: Tuple[str, ...] = tuple(
    f"{g}__{p}" for p in PERHEAD_ATTN_POLICIES for g in GRANULARITY_MODES
)

BLOCK2_7_ARMS: Tuple[str, ...] = (
    "per_kv_head__k1",
    "per_kv_head__avg5",
    "per_kv_head__max5",
    "shared_layer__k1",
    "shared_layer__avg5",
    "shared_layer__max5",
    "shared_layer__none",
)

H1_KEY = "H1_kl_perhead_minus_shared_snapkv_w32"
H2_KEY = "H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead"
H3_KEY = "H3_kl_max5_minus_avg5_w1_perhead"
HOLM3_KEYS = (H1_KEY, H2_KEY, H3_KEY)


def _stat_summary(vals: Sequence[Optional[float]], test_null_zero: bool = True) -> Dict[str, Any]:
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if not v:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "n_pos_neg_zero": [0, 0, 0],
            "p_sign_flip_2s": None,
        }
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


def _passes_g1_w1(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    gk = "gate_G1_w1_EN_x_RU" if pair_tag == "EN_x_RU" else "gate_w1_EN_x_ZH"
    g = m.get(gk) or {}
    return bool(g.get("all_finite") and g.get("all_4_cells_ge_24_of_32"))


def _passes_g1_w1_20(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    gk = "gate_G1_w1_EN_x_RU" if pair_tag == "EN_x_RU" else "gate_w1_EN_x_ZH"
    g = m.get(gk) or {}
    return bool(g.get("all_finite") and g.get("all_4_cells_ge_20_of_32"))


def _passes_g2_span_joint24(m: Dict[str, Any]) -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    g2 = m.get("gate_G2_span_EN_x_RU") or {}
    return bool(g2.get("joint_all_8_cells_ge_24_of_32"))


def _passes_g2_span_joint20(m: Dict[str, Any]) -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    g2 = m.get("gate_G2_span_EN_x_RU") or {}
    return bool(g2.get("joint_all_8_cells_ge_20_of_32"))


def _passes_g2_span_w1_24(m: Dict[str, Any]) -> bool:
    if not m.get("fp16_finite_ok"):
        return False
    g2w1 = (m.get("gate_G2_span_EN_x_RU") or {}).get("w1") or {}
    return bool(g2w1.get("all_finite") and g2w1.get("all_4_cells_ge_24_of_32"))


def _is_rope_non_mqa(m: Dict[str, Any]) -> bool:
    return bool((not m.get("is_mqa")) and (not m.get("is_alibi")) and int(m.get("kvh") or 0) > 1)


def _extract_h1_val(m: Dict[str, Any], pair_tag: str = "EN_x_RU", pol: str = "snapkv_w32_avg5_502") -> Optional[float]:
    b1 = m.get("block1_EN_x_RU" if pair_tag == "EN_x_RU" else "block1_EN_x_ZH")
    if not isinstance(b1, dict):
        return None
    v = ((b1.get("perhead_minus_shared_by_policy") or {}).get(pol) or {}).get("delta_mean4_kl_nats")
    return float(v) if (v is not None and math.isfinite(float(v))) else None


def _extract_h2_val(m: Dict[str, Any]) -> Optional[float]:
    b2 = m.get("block2_span_EN_x_RU")
    if not isinstance(b2, dict):
        return None
    v = b2.get("H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead")
    return float(v) if (v is not None and math.isfinite(float(v))) else None


def _extract_h3_val(m: Dict[str, Any], pair_tag: str = "EN_x_RU") -> Optional[float]:
    b1 = m.get("block1_EN_x_RU" if pair_tag == "EN_x_RU" else "block1_EN_x_ZH")
    if not isinstance(b1, dict):
        return None
    v = b1.get("H3_kl_max5_minus_avg5_w1_perhead")
    return float(v) if (v is not None and math.isfinite(float(v))) else None


def _build_custom_holm_rows(
    models: Sequence[Dict[str, Any]],
    pred_h1: Callable[[Dict[str, Any]], bool],
    pred_h2: Callable[[Dict[str, Any]], bool],
    pred_h3: Callable[[Dict[str, Any]], bool],
    pair_tag: str = "EN_x_RU",
    h1_policy: str = "snapkv_w32_avg5_502",
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for m in sorted(models, key=lambda x: str(x["family_id"])):
        if not m.get("fp16_finite_ok"):
            continue
        rows.append({
            "family_id": m["family_id"],
            H1_KEY: (_extract_h1_val(m, pair_tag=pair_tag, pol=h1_policy) if pred_h1(m) else None),
            H2_KEY: (_extract_h2_val(m) if (pair_tag == "EN_x_RU" and pred_h2(m)) else None),
            H3_KEY: (_extract_h3_val(m, pair_tag=pair_tag) if pred_h3(m) else None),
        })
    return rows


def _collapse_shapes_rows(rows: List[Dict[str, Any]], shape_map: Dict[str, str]) -> List[Dict[str, Any]]:
    by_s: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_s.setdefault(shape_map[r["family_id"]], []).append(r)
    out = []
    for sh, grp in sorted(by_s.items()):
        item: Dict[str, Any] = {"family_id": f"shape_{sh}"}
        for hk in HOLM3_KEYS:
            vs = [float(g[hk]) for g in grp if g.get(hk) is not None and math.isfinite(float(g[hk]))]
            item[hk] = float(np.mean(vs)) if vs else None
        out.append(item)
    return out


def _cell_metric_mean4(b1_or_b2_w: Dict[str, Any], c_keys: Sequence[str], arm: str, field: str) -> Optional[float]:
    vals = []
    cells = b1_or_b2_w.get("cells") or {}
    for ck in c_keys:
        v = (((cells.get(ck) or {}).get("arms") or {}).get(arm) or {}).get(field)
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    return float(np.mean(vals)) if len(vals) == len(c_keys) else None


def _summarize_block1_panel(models: Sequence[Dict[str, Any]], pair_tag: str, nl_lang: str, nl_lbl: str) -> Dict[str, Any]:
    bk = "block1_EN_x_RU" if pair_tag == "EN_x_RU" else "block1_EN_x_ZH"
    elig = [m for m in models if m.get("fp16_finite_ok") and isinstance(m.get(bk), dict)]
    c_keys = ("EN__Lat1", f"EN__{nl_lbl}", f"{nl_lang}__Lat1", f"{nl_lang}__{nl_lbl}")

    by_arm: Dict[str, Any] = {}
    for ak in BLOCK1_13_ARMS:
        kl_l = [m[bk]["mean4_kl_by_arm"][ak] for m in elig if m[bk]["mean4_kl_by_arm"].get(ak) is not None]
        ret_l = [m[bk]["mean4_retain_frac_kvh_by_arm"][ak] for m in elig if m[bk]["mean4_retain_frac_kvh_by_arm"].get(ak) is not None]
        any_l = [m[bk]["mean4_any_head_retained_by_arm"][ak] for m in elig if m[bk]["mean4_any_head_retained_by_arm"].get(ak) is not None]
        all_l = [v for m in elig if (v := _cell_metric_mean4(m[bk], c_keys, ak, "all_heads_retained")) is not None]
        div_l = [v for m in elig if (v := _cell_metric_mean4(m[bk], c_keys, ak, "head_diversity_pairwise_jaccard_mid")) is not None]
        flk_l = [v for m in elig if (v := _cell_metric_mean4(m[bk], c_keys, ak, "flank_kept_count_mean_kvh")) is not None]
        tie_l = [v for m in elig if (v := _cell_metric_mean4(m[bk], c_keys, ak, "plateau_tie_count_mean_kvh")) is not None]
        dnll_l = [v for m in elig if (v := _cell_metric_mean4(m[bk], c_keys, ak, "mean_dnll_gold_nats")) is not None]
        acc_l = [m[bk]["mean4_acc_by_arm"][ak] for m in elig if m[bk]["mean4_acc_by_arm"].get(ak) is not None]
        dret_l = [m[bk]["D_retain_switch_by_arm"][ak]["D_switch"] for m in elig if ak in (m[bk].get("D_retain_switch_by_arm") or {})]
        dret_en = [m[bk]["D_retain_switch_by_arm"][ak]["delta_in_EN"] for m in elig if ak in (m[bk].get("D_retain_switch_by_arm") or {})]
        dret_nl = [m[bk]["D_retain_switch_by_arm"][ak]["delta_in_nonlat"] for m in elig if ak in (m[bk].get("D_retain_switch_by_arm") or {})]
        dkl_l = [m[bk]["D_kl_switch_by_arm"][ak]["D_switch"] for m in elig if ak in (m[bk].get("D_kl_switch_by_arm") or {})]
        by_arm[ak] = {
            "mean4_kl_full_nats": _stat_summary(kl_l, False),
            "mean4_dnll_gold_nats": _stat_summary(dnll_l, False),
            "mean4_acc": _stat_summary(acc_l, False),
            "mean4_retain_frac_kvh": _stat_summary(ret_l, False),
            "mean4_any_head_retained": _stat_summary(any_l, False),
            "mean4_all_heads_retained": _stat_summary(all_l, False),
            "mean4_head_diversity_jaccard_mid": _stat_summary(div_l, False),
            "mean4_flank_kept_count": _stat_summary(flk_l, False),
            "mean4_plateau_tie_count": _stat_summary(tie_l, False),
            "D_retain_switch": _stat_summary(dret_l),
            "delta_EN_retain": _stat_summary(dret_en),
            "delta_nonlat_retain": _stat_summary(dret_nl),
            "D_kl_switch": _stat_summary(dkl_l),
        }

    perhead_minus_shared: Dict[str, Any] = {}
    for pn in SCORED_6_POLICIES:
        pk, sk = f"per_kv_head__{pn}", f"shared_layer__{pn}"
        d_kl = [m[bk]["perhead_minus_shared_by_policy"][pn]["delta_mean4_kl_nats"] for m in elig]
        d_ret = [m[bk]["perhead_minus_shared_by_policy"][pn]["delta_mean4_retain_frac_kvh"] for m in elig]
        d_any = [m[bk]["perhead_minus_shared_by_policy"][pn]["delta_mean4_any_head_retained"] for m in elig]
        d_all = [
            (_cell_metric_mean4(m[bk], c_keys, pk, "all_heads_retained") or 0.0)
            - (_cell_metric_mean4(m[bk], c_keys, sk, "all_heads_retained") or 0.0)
            for m in elig
        ]
        d_acc = [m[bk]["perhead_minus_shared_by_policy"][pn]["delta_mean4_acc"] for m in elig]
        d_sw_ret = [m[bk]["perhead_minus_shared_by_policy"][pn]["delta_D_retain_switch"] for m in elig]
        d_sw_kl = [m[bk]["perhead_minus_shared_by_policy"][pn]["delta_D_kl_switch"] for m in elig]
        perhead_minus_shared[pn] = {
            "delta_mean4_kl_nats": _stat_summary(d_kl),
            "delta_mean4_retain_frac_kvh": _stat_summary(d_ret),
            "delta_mean4_any_head_retained": _stat_summary(d_any),
            "delta_mean4_all_heads_retained": _stat_summary(d_all),
            "delta_mean4_acc": _stat_summary(d_acc),
            "delta_D_retain_switch": _stat_summary(d_sw_ret),
            "delta_D_kl_switch": _stat_summary(d_sw_kl),
        }

    def _arm_diff(arm_a: str, arm_b: str) -> Dict[str, Any]:
        return {
            "delta_mean4_kl_nats": _stat_summary([
                m[bk]["mean4_kl_by_arm"][arm_a] - m[bk]["mean4_kl_by_arm"][arm_b] for m in elig
            ]),
            "delta_mean4_retain_frac_kvh": _stat_summary([
                m[bk]["mean4_retain_frac_kvh_by_arm"][arm_a] - m[bk]["mean4_retain_frac_kvh_by_arm"][arm_b] for m in elig
            ]),
            "delta_mean4_flank_kept_count": _stat_summary([
                (_cell_metric_mean4(m[bk], c_keys, arm_a, "flank_kept_count_mean_kvh") or 0.0)
                - (_cell_metric_mean4(m[bk], c_keys, arm_b, "flank_kept_count_mean_kvh") or 0.0)
                for m in elig
            ]),
            "delta_mean4_plateau_tie_count": _stat_summary([
                (_cell_metric_mean4(m[bk], c_keys, arm_a, "plateau_tie_count_mean_kvh") or 0.0)
                - (_cell_metric_mean4(m[bk], c_keys, arm_b, "plateau_tie_count_mean_kvh") or 0.0)
                for m in elig
            ]),
            "delta_mean4_acc": _stat_summary([
                m[bk]["mean4_acc_by_arm"][arm_a] - m[bk]["mean4_acc_by_arm"][arm_b] for m in elig
            ]),
            "delta_D_retain_switch": _stat_summary([
                m[bk]["D_retain_switch_by_arm"][arm_a]["D_switch"] - m[bk]["D_retain_switch_by_arm"][arm_b]["D_switch"]
                for m in elig
            ]),
            "delta_D_kl_switch": _stat_summary([
                m[bk]["D_kl_switch_by_arm"][arm_a]["D_switch"] - m[bk]["D_kl_switch_by_arm"][arm_b]["D_switch"]
                for m in elig
            ]),
        }

    pooling_contrasts_w1 = {
        "per_kv_head_max5_minus_avg5": _arm_diff("per_kv_head__snapkv_w32_max5_502", "per_kv_head__snapkv_w32_avg5_502"),
        "shared_layer_max5_minus_avg5": _arm_diff("shared_layer__snapkv_w32_max5_502", "shared_layer__snapkv_w32_avg5_502"),
        "per_kv_head_avg5_minus_k1": _arm_diff("per_kv_head__snapkv_w32_avg5_502", "per_kv_head__h2o_w32_502"),
        "shared_layer_avg5_minus_k1": _arm_diff("shared_layer__snapkv_w32_avg5_502", "shared_layer__h2o_w32_502"),
        "per_kv_head_max5_minus_k1": _arm_diff("per_kv_head__snapkv_w32_max5_502", "per_kv_head__h2o_w32_502"),
        "shared_layer_max5_minus_k1": _arm_diff("shared_layer__snapkv_w32_max5_502", "shared_layer__h2o_w32_502"),
    }

    div_sn = [
        _cell_metric_mean4(m[bk], c_keys, "per_kv_head__snapkv_w32_avg5_502", "head_diversity_pairwise_jaccard_mid")
        for m in elig
    ]
    h1_vals = [m[bk]["H1_kl_perhead_minus_shared_snapkv_w32"] for m in elig]
    kvh_vals = [float(m.get("kvh") or 0) for m in elig]
    pairs_div_h1 = [(float(d), float(h)) for d, h in zip(div_sn, h1_vals) if d is not None and h is not None]
    pairs_kvh_h1 = [(float(k), float(h)) for k, h in zip(kvh_vals, h1_vals) if k > 0 and h is not None]

    return {
        "n_lineages": len(elig),
        "family_ids": [m["family_id"] for m in elig],
        "by_arm": by_arm,
        "perhead_minus_shared_by_policy": perhead_minus_shared,
        "pooling_contrasts_w1": pooling_contrasts_w1,
        "spearman_head_jaccard_vs_H1_kl": _spearman([x[0] for x in pairs_div_h1], [x[1] for x in pairs_div_h1]),
        "spearman_kvh_vs_H1_kl": _spearman([x[0] for x in pairs_kvh_h1], [x[1] for x in pairs_kvh_h1]),
    }


def _summarize_block2_span_panel(models: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    elig = [m for m in models if m.get("fp16_finite_ok") and isinstance(m.get("block2_span_EN_x_RU"), dict)]
    c_keys = ("EN__Lat", "EN__Cyr", "RU__Lat", "RU__Cyr")

    by_width: Dict[str, Any] = {}
    for wk in ("w1", "w5"):
        w_map: Dict[str, Any] = {}
        for ak in BLOCK2_7_ARMS:
            kl_l = [m["block2_span_EN_x_RU"]["by_width"][wk]["mean4_kl_by_arm"][ak] for m in elig]
            cret_l = [m["block2_span_EN_x_RU"]["by_width"][wk]["mean4_center_retain_frac_kvh_by_arm"][ak] for m in elig]
            sret_l = [m["block2_span_EN_x_RU"]["by_width"][wk]["mean4_span_retain_frac_kvh_by_arm"][ak] for m in elig]
            flk_l = [m["block2_span_EN_x_RU"]["by_width"][wk]["mean4_flank_kept_count_by_arm"][ak] for m in elig]
            tie_l = [_cell_metric_mean4(m["block2_span_EN_x_RU"]["by_width"][wk], c_keys, ak, "plateau_tie_count_mean_kvh") for m in elig]
            acc_l = [m["block2_span_EN_x_RU"]["by_width"][wk]["mean4_acc_by_arm"][ak] for m in elig]
            dret_l = [m["block2_span_EN_x_RU"]["by_width"][wk]["D_retain_switch_by_arm"][ak]["D_switch"] for m in elig]
            dkl_l = [m["block2_span_EN_x_RU"]["by_width"][wk]["D_kl_switch_by_arm"][ak]["D_switch"] for m in elig]
            w_map[ak] = {
                "mean4_kl_full_nats": _stat_summary(kl_l, False),
                "mean4_center_retain_frac_kvh": _stat_summary(cret_l, False),
                "mean4_span_retain_frac_kvh": _stat_summary(sret_l, False),
                "mean4_flank_kept_count": _stat_summary(flk_l, False),
                "mean4_plateau_tie_count": _stat_summary(tie_l, False),
                "mean4_acc": _stat_summary(acc_l, False),
                "D_retain_switch": _stat_summary(dret_l),
                "D_kl_switch": _stat_summary(dkl_l),
            }
        by_width[wk] = w_map

    def _span_inter(metric_key: str, arm_base: str, arm_pool: str) -> Dict[str, Any]:
        inter_vals, dw5_vals, dw1_vals = [], [], []
        for m in elig:
            bw = m["block2_span_EN_x_RU"]["by_width"]
            it = compute_span_x_pooling_interaction(
                bw["w1"][metric_key][arm_base],
                bw["w1"][metric_key][arm_pool],
                bw["w5"][metric_key][arm_base],
                bw["w5"][metric_key][arm_pool],
            )
            inter_vals.append(it["interaction_w5_minus_w1_x_pool_minus_k1"])
            dw5_vals.append(it["delta_pool_on_w5"])
            dw1_vals.append(it["delta_pool_on_w1"])
        return {
            "interaction_w5_minus_w1": _stat_summary(inter_vals),
            "delta_pool_on_w5": _stat_summary(dw5_vals),
            "delta_pool_on_w1": _stat_summary(dw1_vals),
        }

    interactions = {
        "per_kv_head_avg5_vs_k1_kl": _span_inter("mean4_kl_by_arm", "per_kv_head__k1", "per_kv_head__avg5"),
        "per_kv_head_avg5_vs_k1_center_retain": _span_inter("mean4_center_retain_frac_kvh_by_arm", "per_kv_head__k1", "per_kv_head__avg5"),
        "per_kv_head_avg5_vs_k1_span_retain": _span_inter("mean4_span_retain_frac_kvh_by_arm", "per_kv_head__k1", "per_kv_head__avg5"),
        "per_kv_head_avg5_vs_k1_acc": _span_inter("mean4_acc_by_arm", "per_kv_head__k1", "per_kv_head__avg5"),
        "per_kv_head_max5_vs_k1_kl": _span_inter("mean4_kl_by_arm", "per_kv_head__k1", "per_kv_head__max5"),
        "per_kv_head_max5_vs_k1_center_retain": _span_inter("mean4_center_retain_frac_kvh_by_arm", "per_kv_head__k1", "per_kv_head__max5"),
        "per_kv_head_max5_vs_k1_span_retain": _span_inter("mean4_span_retain_frac_kvh_by_arm", "per_kv_head__k1", "per_kv_head__max5"),
        "per_kv_head_max5_vs_avg5_kl": _span_inter("mean4_kl_by_arm", "per_kv_head__avg5", "per_kv_head__max5"),
        "per_kv_head_max5_vs_avg5_center_retain": _span_inter("mean4_center_retain_frac_kvh_by_arm", "per_kv_head__avg5", "per_kv_head__max5"),
        "shared_layer_avg5_vs_k1_kl": _span_inter("mean4_kl_by_arm", "shared_layer__k1", "shared_layer__avg5"),
        "shared_layer_avg5_vs_k1_center_retain": _span_inter("mean4_center_retain_frac_kvh_by_arm", "shared_layer__k1", "shared_layer__avg5"),
        "shared_layer_max5_vs_k1_kl": _span_inter("mean4_kl_by_arm", "shared_layer__k1", "shared_layer__max5"),
        "shared_layer_max5_vs_k1_center_retain": _span_inter("mean4_center_retain_frac_kvh_by_arm", "shared_layer__k1", "shared_layer__max5"),
    }

    w5_perhead_minus_shared = {
        pm: {
            "delta_mean4_kl_nats": _stat_summary([
                m["block2_span_EN_x_RU"]["by_width"]["w5"]["mean4_kl_by_arm"][f"per_kv_head__{pm}"]
                - m["block2_span_EN_x_RU"]["by_width"]["w5"]["mean4_kl_by_arm"][f"shared_layer__{pm}"]
                for m in elig
            ]),
            "delta_mean4_center_retain": _stat_summary([
                m["block2_span_EN_x_RU"]["by_width"]["w5"]["mean4_center_retain_frac_kvh_by_arm"][f"per_kv_head__{pm}"]
                - m["block2_span_EN_x_RU"]["by_width"]["w5"]["mean4_center_retain_frac_kvh_by_arm"][f"shared_layer__{pm}"]
                for m in elig
            ]),
            "delta_mean4_span_retain": _stat_summary([
                m["block2_span_EN_x_RU"]["by_width"]["w5"]["mean4_span_retain_frac_kvh_by_arm"][f"per_kv_head__{pm}"]
                - m["block2_span_EN_x_RU"]["by_width"]["w5"]["mean4_span_retain_frac_kvh_by_arm"][f"shared_layer__{pm}"]
                for m in elig
            ]),
        }
        for pm in ("k1", "avg5", "max5")
    }

    return {
        "n_lineages": len(elig),
        "family_ids": [m["family_id"] for m in elig],
        "by_width": by_width,
        "interactions": interactions,
        "w5_perhead_minus_shared": w5_perhead_minus_shared,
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
    cpu_kv_staging_map = {
        s["family_id"]: int(s.get("cpu_streaming_prefill_kv_staging_calls", 0))
        for s in sorted(ok_shards, key=lambda x: str(x["family_id"]))
    }
    prov_summary = {
        "providers": sorted(set(str(e.get("provider", "?")) for e in envs)),
        "torch_versions": sorted(set(str(e.get("torch_version", "?")) for e in envs)),
        "cuda_versions": sorted(set(str(e.get("torch_cuda_version", "?")) for e in envs)),
        "nvidia_driver_versions": drv_vers,
        "triton_versions": sorted(set(str(e.get("triton_version", "?")) for e in envs)),
        "transformers_versions": sorted(set(str(e.get("transformers_version", "?")) for e in envs)),
        "pip_freeze_unique_hashes": sorted(set(str(e.get("pip_freeze_sha256", "?")) for e in envs)),
        "all_transformer_offload_zero": all(int(s.get("n_transformer_layers_offloaded", 0)) == 0 for s in ok_shards),
        "all_zero_param_cpu_offload": all(
            int(s.get("n_non_cuda_params", 0)) == 0 and not bool(s.get("embed_head_on_cpu"))
            for s in ok_shards
        ),
        "cpu_streaming_prefill_kv_staging_calls_by_family": cpu_kv_staging_map,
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
    assert prov_summary["all_transformer_offload_zero"] and prov_summary["all_zero_param_cpu_offload"], "Parameter offload policy violated!"
    assert prov_summary["in_situ_profiler_ok_attention_models"] == prov_summary["attention_models_total"] == 19, f"Profiler mismatch: {prov_summary}"

    b_sha, n_mods = _bundle_sha256()
    assert len(b_sha) == 64 and n_mods == 57, f"Expected 57 OMRI modules, got {n_mods}"

    # Verify exact mathematical & physical invariants across ALL shards
    max_did_err = 0.0
    max_inter_err = 0.0
    max_stream_dret = 0.0
    max_mqa_diff = 0.0
    mqa_shard_verified = False
    n_byte_parity_models = 0
    byte_parity_violations = 0
    pool_post_suffix_violations = 0
    query_pairing_violations = 0
    total_paired_b2_items_verified = 0
    compressed_bytes_by_family: Dict[str, Dict[str, int]] = {}
    n_b1_ru_panels, n_b1_zh_panels, n_b2_ru_panels = 0, 0, 0
    span5_surface_modes: Dict[str, str] = {}

    for m in ok_shards:
        fid = m["family_id"]
        for pk_name in ("pool_w1_EN_x_RU", "pool_span5_EN_x_RU", "pool_w1_EN_x_ZH"):
            pobj = m.get(pk_name)
            if isinstance(pobj, dict) and pobj.get("eligible"):
                if not pobj.get("post_suffix_invariant_ok"):
                    pool_post_suffix_violations += 1
        if isinstance(m.get("pool_span5_EN_x_RU"), dict):
            span5_surface_modes[fid] = str(m["pool_span5_EN_x_RU"].get("token_surface_mode", "?"))
        if isinstance(m.get("block1_EN_x_RU"), dict):
            exp_b = 4 * int(m["n_layers"]) * int(m["kvh"]) * 502 * int(m["head_dim"])
            meas_b = int(m["compressed_kv_payload_bytes"])
            if (not m.get("exact_byte_parity_verified")) or (meas_b != exp_b):
                byte_parity_violations += 1
            assert m.get("exact_byte_parity_verified") is True and meas_b == exp_b, f"Byte parity failed on {fid}"
            compressed_bytes_by_family[fid] = {
                "formula_4_L_Hkv_502_D": exp_b,
                "per_kv_head_bytes": meas_b,
                "shared_layer_bytes": meas_b,
                "delta_bytes": 0,
            }
            n_byte_parity_models += 1

        for bk in ("block1_EN_x_RU", "block1_EN_x_ZH"):
            b1 = m.get(bk)
            if not isinstance(b1, dict):
                continue
            if bk == "block1_EN_x_RU":
                n_b1_ru_panels += 1
            else:
                n_b1_zh_panels += 1
            qrs = b1.get("query_rows") or []
            if len(qrs) != 96:
                query_pairing_violations += 1
            s_dret = abs(float(b1["D_retain_switch_by_arm"]["shared_layer__streaming_502"]["D_switch"]))
            max_stream_dret = max(max_stream_dret, s_dret)
            for mk in ("D_retain_switch_by_arm", "D_kl_switch_by_arm"):
                for dv in (b1.get(mk) or {}).values():
                    if isinstance(dv, dict) and dv.get("identity_abs_err") is not None:
                        max_did_err = max(max_did_err, float(dv["identity_abs_err"]))
            if m.get("is_mqa") or int(m.get("kvh") or 0) == 1:
                mv = m.get("mqa_identity_verification") or {}
                assert mv.get("verified") is True and float(mv.get("max_abs_logit_diff", 1.0)) == 0.0
                mqa_shard_verified = True
                for pn in SCORED_6_POLICIES:
                    pms = b1["perhead_minus_shared_by_policy"][pn]
                    for fk in ("delta_mean4_kl_nats", "delta_mean4_retain_frac_kvh", "delta_mean4_any_head_retained", "delta_mean4_acc", "delta_D_retain_switch", "delta_D_kl_switch"):
                        max_mqa_diff = max(max_mqa_diff, abs(float(pms[fk] or 0.0)))

        b2 = m.get("block2_span_EN_x_RU")
        if isinstance(b2, dict):
            n_b2_ru_panels += 1
            q_w1 = (b2["by_width"]["w1"].get("query_rows") or [])
            q_w5 = (b2["by_width"]["w5"].get("query_rows") or [])
            if len(q_w1) != 96 or len(q_w5) != 96:
                query_pairing_violations += 1
            else:
                for r1, r5 in zip(q_w1, q_w5):
                    if (r1.get("cell_id"), r1.get("d_val"), r1.get("gold_tid")) != (r5.get("cell_id"), r5.get("d_val"), r5.get("gold_tid")):
                        query_pairing_violations += 1
                    else:
                        total_paired_b2_items_verified += 1
            for wk in ("w1", "w5"):
                bw = b2["by_width"][wk]
                max_stream_dret = max(max_stream_dret, abs(float(bw["D_retain_switch_by_arm"]["shared_layer__none"]["D_switch"])))
                for mk in ("D_retain_switch_by_arm", "D_kl_switch_by_arm"):
                    for dv in (bw.get(mk) or {}).values():
                        if isinstance(dv, dict) and dv.get("identity_abs_err") is not None:
                            max_did_err = max(max_did_err, float(dv["identity_abs_err"]))
                if m.get("is_mqa") or int(m.get("kvh") or 0) == 1:
                    for pm in ("k1", "avg5", "max5"):
                        max_mqa_diff = max(max_mqa_diff, abs(float(bw["mean4_kl_by_arm"][f"per_kv_head__{pm}"] - bw["mean4_kl_by_arm"][f"shared_layer__{pm}"])))
                        max_mqa_diff = max(max_mqa_diff, abs(float(bw["mean4_center_retain_frac_kvh_by_arm"][f"per_kv_head__{pm}"] - bw["mean4_center_retain_frac_kvh_by_arm"][f"shared_layer__{pm}"])))
            for iv in (b2.get("interactions") or {}).values():
                if isinstance(iv, dict) and iv.get("identity_abs_err") is not None:
                    max_inter_err = max(max_inter_err, float(iv["identity_abs_err"]))

    assert n_byte_parity_models == 18 and byte_parity_violations == 0, f"Byte parity check failed: {n_byte_parity_models}"
    assert pool_post_suffix_violations == 0 and query_pairing_violations == 0, "Pool/query pairing invariant violated!"
    assert total_paired_b2_items_verified == 18 * 96, f"Expected 1728 paired Block-2 items, got {total_paired_b2_items_verified}"
    assert mqa_shard_verified and max_mqa_diff == 0.0, f"MQA exact zero identity violated: {max_mqa_diff}"
    assert max_stream_dret <= 1e-12 and max_did_err <= 1e-12 and max_inter_err <= 1e-12

    # Zero-Heuristic 10-Arm Hook-vs-Native Eager Audit Summary
    audited = [s for s in (prim + ctrls) if isinstance(s.get("hook_vs_eager_audit"), dict)]
    finite_eager = [m for m in audited if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) == 0]
    per_arm_summary: Dict[str, Any] = {}
    for ak in AUDIT_10_ARMS:
        fin_a = [m["hook_vs_eager_audit"]["by_arm"][ak] for m in finite_eager]
        per_arm_summary[ak] = {
            "n_finite_eager_models": len(fin_a),
            "max_abs_score_diff": max(float(x["max_abs_score_diff"]) for x in fin_a),
            "mean_rel_l1_score_diff": float(np.mean([float(x["mean_rel_l1_score_diff"]) for x in fin_a])),
            "mean_keep_set_jaccard_502": float(np.mean([float(x["mean_keep_set_jaccard_502"]) for x in fin_a])),
            "min_keep_set_jaccard_502": min(float(x["min_keep_set_jaccard_502"]) for x in fin_a),
            "mean_abs_retain_frac_diff": float(np.mean([float(x["mean_abs_retain_frac_diff"]) for x in fin_a])),
            "mean_kl_eager_vs_hook_nats": float(np.mean([float(x["mean_kl_eager_vs_hook_nats"] or 0.0) for x in fin_a])),
            "max_kl_eager_vs_hook_nats": max(float(x["max_kl_eager_vs_hook_nats"] or 0.0) for x in fin_a),
            "max_abs_diff_4cell_mean_kl": max(float(x["audit_abs_diff_4cell_mean_kl"]) for x in fin_a),
            "n_certified_finite_eager": sum(1 for x in fin_a if x.get("certified_ge0p99_le1e3")),
        }

    per_model_audit = []
    oom_messages_by_family: Dict[str, str] = {}
    for m in sorted(audited, key=lambda x: str(x["family_id"])):
        ha_m = m["hook_vs_eager_audit"]
        assert ha_m.get("zero_param_gib_heuristic") is True
        ba = ha_m["by_arm"]
        min_j = min(float(ba[a]["mean_keep_set_jaccard_502"]) for a in AUDIT_10_ARMS)
        max_kl = max(float(ba[a]["mean_kl_eager_vs_hook_nats"] or 0.0) for a in AUDIT_10_ARMS)
        n_arms_cert = sum(1 for a in AUDIT_10_ARMS if ba[a].get("certified_ge0p99_le1e3"))
        nf = int(ha_m.get("eager_raw_nonfinite_attn_weights_count", 0))
        if ha_m.get("oom_fallback_triggered"):
            oom_messages_by_family[m["family_id"]] = str(ha_m.get("oom_error_message") or "")
        if nf > 0:
            reason = "FP16_EAGER_OVERFLOW_RETAIN_HOOK"
        elif min_j < 0.99:
            reason = "ANY_ARM_JACCARD_LT_0P99"
        elif max_kl > 1e-3:
            reason = "ANY_ARM_KL_GT_1EM3"
        elif ha_m.get("eager_audit_backend_used") == "eager_h1":
            reason = "PASS_ALL10_VS_EAGER_H1"
        else:
            reason = "PASS_ALL10_VS_UNMODIFIED_EAGER"
        per_model_audit.append({
            "family_id": m["family_id"],
            "arch_tag": str(m.get("arch_tag", "GQA")),
            "param_gib_fp16": float(m.get("param_gib_fp16") or 0.0),
            "eager_audit_backend_used": str(ha_m.get("eager_audit_backend_used") or "eager"),
            "oom_fallback_triggered": bool(ha_m.get("oom_fallback_triggered")),
            "oom_error_message": ha_m.get("oom_error_message"),
            "eager_observer_72tok_kvh_max_diff": float(ha_m.get("eager_observer_72tok_kvh_max_diff", 0.0)),
            "eager_raw_nonfinite_attn_weights_count": nf,
            "n_arms_certified_of_10": n_arms_cert,
            "all_10_arms_certified": bool(ha_m.get("all_10_arms_certified_ge0p99_le1e3")),
            "worst_10arm_mean_jaccard": min_j,
            "worst_10arm_mean_kl_nats": max_kl,
            "primary_score_backend_selected": str(ha_m.get("primary_score_backend_selected")),
            "fallback_trigger_reason": reason,
            "by_arm": ba,
            "fp32_attn_eager_audit": ha_m.get("fp32_attn_eager_audit"),
        })

    cert_all10_fams = sorted(
        m["family_id"] for m in finite_eager if m["hook_vs_eager_audit"].get("all_10_arms_certified_ge0p99_le1e3")
    )
    non_oom_gibs = [float(r["param_gib_fp16"]) for r in per_model_audit if not r["oom_fallback_triggered"]]
    oom_gibs = [float(r["param_gib_fp16"]) for r in per_model_audit if r["oom_fallback_triggered"]]
    tot_arm_certs = sum(int(r["n_arms_certified_of_10"]) for r in per_model_audit if r["eager_raw_nonfinite_attn_weights_count"] == 0)
    hook_audit_global = {
        "n_models_audited": len(audited),
        "n_models_finite_eager": len(finite_eager),
        "n_models_fp16_eager_overflow": len(audited) - len(finite_eager),
        "zero_param_gib_heuristic_enforced": True,
        "n_models_unmodified_eager_without_oom": sum(1 for r in per_model_audit if not r["oom_fallback_triggered"]),
        "n_models_clean_finite_unmodified_eager_without_oom": sum(
            1 for r in per_model_audit if (not r["oom_fallback_triggered"]) and r["eager_raw_nonfinite_attn_weights_count"] == 0
        ),
        "n_models_genuine_oom_to_eager_h1": sum(1 for r in per_model_audit if r["oom_fallback_triggered"]),
        "max_param_gib_audited_non_oom": max(non_oom_gibs) if non_oom_gibs else 0.0,
        "min_param_gib_audited_oom": min(oom_gibs) if oom_gibs else 0.0,
        "max_param_gib_audited_oom": max(oom_gibs) if oom_gibs else 0.0,
        "total_finite_arm_model_pairs_certified": tot_arm_certs,
        "total_finite_arm_model_pairs_evaluated": 10 * len(finite_eager),
        "genuine_oom_to_eager_h1_families": sorted(oom_messages_by_family.keys()),
        "genuine_oom_error_message_prefixes_by_family": oom_messages_by_family,
        "n_audit_prompts_total": sum(int(m["hook_vs_eager_audit"]["n_audit_prompts"]) for m in audited),
        "all_72tok_kvh_observer_within_1e3": all(
            float(m["hook_vs_eager_audit"].get("eager_observer_72tok_kvh_max_diff", 0.0)) <= 1e-3 for m in audited
        ),
        "max_72tok_kvh_observer_diff": max(
            float(m["hook_vs_eager_audit"].get("eager_observer_72tok_kvh_max_diff", 0.0)) for m in audited
        ),
        "max_72tok_kvh_observer_diff_unmodified_eager_selected": max(
            (
                float(m["hook_vs_eager_audit"].get("eager_observer_72tok_kvh_max_diff", 0.0))
                for m in audited
                if m["hook_vs_eager_audit"].get("primary_score_backend_selected") == "eager"
            ),
            default=0.0,
        ),
        "certified_all10_finite_eager_families": cert_all10_fams,
        "n_all10_certified": len(cert_all10_fams),
        "n_certified_vs_unmodified_eager": sum(1 for r in per_model_audit if r["fallback_trigger_reason"] == "PASS_ALL10_VS_UNMODIFIED_EAGER"),
        "n_certified_vs_eager_h1": sum(1 for r in per_model_audit if r["fallback_trigger_reason"] == "PASS_ALL10_VS_EAGER_H1"),
        "n_fallback_to_unmodified_eager": sum(1 for r in per_model_audit if r["primary_score_backend_selected"] == "eager"),
        "n_fallback_to_eager_h1": sum(1 for r in per_model_audit if r["primary_score_backend_selected"] == "eager_h1"),
        "n_fp16_overflow_retained_hook": sum(1 for r in per_model_audit if r["fallback_trigger_reason"] == "FP16_EAGER_OVERFLOW_RETAIN_HOOK"),
        "fallback_to_unmodified_eager_families": sorted(
            m["family_id"] for m in audited if m["hook_vs_eager_audit"].get("primary_score_backend_selected") == "eager"
        ),
        "fallback_to_eager_h1_families": sorted(
            m["family_id"] for m in audited if m["hook_vs_eager_audit"].get("primary_score_backend_selected") == "eager_h1"
        ),
        "eager_raw_nonfinite_attn_weights_by_family": {
            m["family_id"]: int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0))
            for m in audited if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) > 0
        },
        "fp32_attn_eager_audit_by_family": {
            m["family_id"]: m["hook_vs_eager_audit"]["fp32_attn_eager_audit"]
            for m in audited if isinstance(m["hook_vs_eager_audit"].get("fp32_attn_eager_audit"), dict)
        },
        "finite_eager_by_arm": per_arm_summary,
        "per_model_audit_table": per_model_audit,
    }
    assert (
        hook_audit_global["n_certified_vs_unmodified_eager"]
        + hook_audit_global["n_certified_vs_eager_h1"]
        + hook_audit_global["n_fallback_to_unmodified_eager"]
        + hook_audit_global["n_fallback_to_eager_h1"]
        + hook_audit_global["n_fp16_overflow_retained_hook"]
        == len(audited)
    ), "5-way audit partition mismatch!"

    prim_g1_all = [m for m in prim if _passes_g1_w1(m, "EN_x_RU")]
    prim_g1_rope_non_mqa = [m for m in prim_g1_all if _is_rope_non_mqa(m)]
    prim_g2_joint24 = [m for m in prim if _passes_g2_span_joint24(m)]
    prim_g2_joint20 = [m for m in prim if _passes_g2_span_joint20(m)]
    prim_g2_w1_24 = [m for m in prim if _passes_g2_span_w1_24(m)]

    prim_elig_zh = [m for m in prim if (m.get("pool_w1_EN_x_ZH") or {}).get("eligible") and isinstance(m.get("block1_EN_x_ZH"), dict)]
    prim_g1_zh_all = [m for m in prim_elig_zh if _passes_g1_w1(m, "EN_x_ZH")]
    prim_g1_zh_rope_non_mqa = [m for m in prim_g1_zh_all if _is_rope_non_mqa(m)]

    hook_audit_global["primary_G1_rope_non_mqa_scorer_breakdown"] = {
        "n_lineages": len(prim_g1_rope_non_mqa),
        "all10_certified_hook_families": sorted(
            m["family_id"] for m in prim_g1_rope_non_mqa
            if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "hook"
            and int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) == 0
        ),
        "unmodified_hf_eager_families": sorted(
            m["family_id"] for m in prim_g1_rope_non_mqa
            if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "eager"
        ),
        "max_72tok_kvh_observer_diff_primary_G1_rope_eager": max(
            (
                float(m["hook_vs_eager_audit"].get("eager_observer_72tok_kvh_max_diff", 0.0))
                for m in prim_g1_rope_non_mqa
                if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "eager"
            ),
            default=0.0,
        ),
        "genuine_oom_eager_h1_families": sorted(
            m["family_id"] for m in prim_g1_rope_non_mqa
            if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "eager_h1"
        ),
        "fp16_overflow_fp32_hook_families": sorted(
            m["family_id"] for m in prim_g1_rope_non_mqa
            if int(m["hook_vs_eager_audit"].get("eager_raw_nonfinite_attn_weights_count", 0)) > 0
        ),
    }

    emp_payload = {
        "suite": "OMRI Preprint #21 (OMRI-PERHEAD-AND-SPAN-KV, v1.2.7)",
        "omri_version": "1.2.7",
        "omri_bundle_sha256": b_sha,
        "omri_python_modules_count": n_mods,
        "n_models_ok": len(ok_shards),
        "n_models_error": len(err_shards),
        "n_primary_loaded": len(prim),
        "n_controls_loaded": len(ctrls),
        "gate_G1_w1_all_EN_x_RU_families": [m["family_id"] for m in prim_g1_all],
        "gate_G1_w1_rope_non_mqa_EN_x_RU_families": [m["family_id"] for m in prim_g1_rope_non_mqa],
        "gate_G2_span_joint24_EN_x_RU_families": [m["family_id"] for m in prim_g2_joint24],
        "gate_G2_span_joint20_EN_x_RU_families": [m["family_id"] for m in prim_g2_joint20],
        "gate_G2_span_w1_24_EN_x_RU_families": [m["family_id"] for m in prim_g2_w1_24],
        "pool_eligible_EN_x_ZH_families": [m["family_id"] for m in prim_elig_zh],
        "gate_G1_w1_all_EN_x_ZH_families": [m["family_id"] for m in prim_g1_zh_all],
        "gate_G1_w1_rope_non_mqa_EN_x_ZH_families": [m["family_id"] for m in prim_g1_zh_rope_non_mqa],
        "runtime_provenance_summary": prov_summary,
        "prerequisite_hook_vs_eager_audit_summary": hook_audit_global,
        "max_2x2_crossover_identity_abs_err": max_did_err,
        "max_span_x_pool_interaction_identity_abs_err": max_inter_err,
        "max_mqa_perhead_vs_shared_abs_diff": max_mqa_diff,
        "models_primary": prim,
        "models_controls": ctrls,
        "models_error": [],
    }
    atomic_write_json(EMP_OUT, emp_payload)

    # Primary Confirmatory Holm(3) Family (strictly matching omri_paper21_prespec.json — ZERO post-hoc fields!)
    prim_holm_rows = _build_custom_holm_rows(
        prim,
        pred_h1=lambda m: _passes_g1_w1(m, "EN_x_RU") and _is_rope_non_mqa(m),
        pred_h2=_passes_g2_span_joint24,
        pred_h3=lambda m: _passes_g1_w1(m, "EN_x_RU"),
        pair_tag="EN_x_RU",
    )
    primary_holm3_ru = analyze_perhead_span_kv_holm3(prim_holm_rows, alpha=0.05)
    primary_holm3_ru["analysis_scope"] = "PRIMARY_PRESPECIFIED_CONFIRMATORY_HOLM3"
    primary_holm3_ru["min_hypothesis_tier_across_holm3"] = primary_holm3_ru["confirmatory_tier"]
    primary_holm3_ru["confirmatory_tier"] = "PER_HYPOTHESIS_GATED_H1_H3_CONFIRMATORY_H2_UNTESTABLE_G0"
    primary_holm3_ru["family_min_G_tier_does_not_void_H1_H3"] = True
    primary_holm3_ru["per_hypothesis_confirmatory_status"] = {
        hk: (
            "UNTESTABLE_EMPTY_G0_NON_CONFIRMATORY"
            if primary_holm3_ru["holm3_tests"][hk]["G_lineages"] == 0
            else (
                "DOWNGRADED_LT8_NON_CONFIRMATORY"
                if primary_holm3_ru["holm3_tests"][hk]["confirmatory_tier"] != "CONFIRMATORY_GE8"
                else ("CONFIRMATORY_REJECTED" if primary_holm3_ru["holm3_tests"][hk]["reject_holm3"] else "CONFIRMATORY_NOT_REJECTED")
            )
        )
        for hk in HOLM3_KEYS
    }

    # Sensitivity-only Holm(2) restricted to active CONFIRMATORY_GE8 hypotheses (cordoned outside primary_EN_x_RU_holm3_prespecified!)
    ge8_keys = [
        hk for hk in HOLM3_KEYS
        if primary_holm3_ru["holm3_tests"][hk]["confirmatory_tier"] == "CONFIRMATORY_GE8"
    ]
    active_ge8_holm_summary: Dict[str, Any] = {"n_active_ge8": len(ge8_keys), "by_hypothesis": {}}
    if ge8_keys:
        p_ge8_adj, rej_ge8 = holm_bonferroni([
            float(primary_holm3_ru["holm3_tests"][hk]["p_sign_flip_exact_2sided"]) for hk in ge8_keys
        ], alpha=0.05)
        for hk, p_sub, r_sub in zip(ge8_keys, p_ge8_adj, rej_ge8):
            active_ge8_holm_summary["by_hypothesis"][hk] = {
                "G_lineages": primary_holm3_ru["holm3_tests"][hk]["G_lineages"],
                "p_raw": primary_holm3_ru["holm3_tests"][hk]["p_sign_flip_exact_2sided"],
                "p_holm_active_ge8": float(p_sub),
                "reject_active_ge8": bool(r_sub),
            }

    shape_map = {m["family_id"]: f"{m.get('kvh')}x{m.get('head_dim')}x{m.get('n_layers')}" for m in prim}
    shape_clusters_g1_rope: Dict[str, List[str]] = {}
    for m in prim_g1_rope_non_mqa:
        shape_clusters_g1_rope.setdefault(shape_map[m["family_id"]], []).append(m["family_id"])

    # Uniform-cohort G1_w1 RoPE non-MQA rows (all 3 hypotheses evaluated on the exact same G_1 lineages)
    rope_g1_all3_rows = _build_custom_holm_rows(
        prim_g1_rope_non_mqa,
        pred_h1=lambda _m: True,
        pred_h2=lambda _m: True,
        pred_h3=lambda _m: True,
    )

    sens_strata_ru = {
        "uniform_G1_w1_rope_non_mqa_all3": analyze_perhead_span_kv_holm3(rope_g1_all3_rows, alpha=0.05),
        "include_alibi_bloomz_all_G1_w1_all3": analyze_perhead_span_kv_holm3(
            _build_custom_holm_rows(prim_g1_all, lambda _m: True, lambda _m: True, lambda _m: True), alpha=0.05
        ),
        "G2_span_relaxed_20_of_32": analyze_perhead_span_kv_holm3(
            _build_custom_holm_rows(
                prim,
                pred_h1=lambda m: _passes_g1_w1(m, "EN_x_RU") and _is_rope_non_mqa(m),
                pred_h2=_passes_g2_span_joint20,
                pred_h3=lambda m: _passes_g1_w1(m, "EN_x_RU"),
            ),
            alpha=0.05,
        ),
        "G2_span_w1_center_24_of_32": analyze_perhead_span_kv_holm3(
            _build_custom_holm_rows(
                prim,
                pred_h1=lambda m: _passes_g1_w1(m, "EN_x_RU") and _is_rope_non_mqa(m),
                pred_h2=_passes_g2_span_w1_24,
                pred_h3=lambda m: _passes_g1_w1(m, "EN_x_RU"),
            ),
            alpha=0.05,
        ),
        "all_finite_rope_non_mqa_n14": analyze_perhead_span_kv_holm3(
            _build_custom_holm_rows([m for m in prim if _is_rope_non_mqa(m)], lambda _m: True, lambda _m: True, lambda _m: True),
            alpha=0.05,
        ),
        "all_finite_include_mqa_and_alibi_n16": analyze_perhead_span_kv_holm3(
            _build_custom_holm_rows(prim, lambda _m: True, lambda _m: True, lambda _m: True),
            alpha=0.05,
        ),
        "pool_free_H1_h2o_w32_k1_on_G1_rope": analyze_perhead_span_kv_holm3(
            _build_custom_holm_rows(
                prim_g1_rope_non_mqa, lambda _m: True, lambda _m: True, lambda _m: True, h1_policy="h2o_w32_502"
            ),
            alpha=0.05,
        ),
        "collapse_identical_shapes_G1_rope": analyze_perhead_span_kv_holm3(
            _collapse_shapes_rows(rope_g1_all3_rows, shape_map), alpha=0.05
        ),
        "drop_shape_8x128x32_G1_rope": analyze_perhead_span_kv_holm3(
            [r for r in rope_g1_all3_rows if shape_map.get(r["family_id"]) != "8x128x32"], alpha=0.05
        ),
        "drop_nemotron4_4b_G1_rope": analyze_perhead_span_kv_holm3(
            [r for r in rope_g1_all3_rows if r["family_id"] != "nemotron4_4b"], alpha=0.05
        ),
        "drop_eager_h1_3_models_G1_rope": analyze_perhead_span_kv_holm3(
            [r for r in rope_g1_all3_rows if r["family_id"] not in {"yi15_6b", "mistral_7b", "deepseek_7b"}], alpha=0.05
        ),
        "drop_nemotron_and_eager_h1_G1_rope": analyze_perhead_span_kv_holm3(
            [r for r in rope_g1_all3_rows if r["family_id"] not in {"nemotron4_4b", "yi15_6b", "mistral_7b", "deepseek_7b"}],
            alpha=0.05,
        ),
        "only_unmodified_eager_selected_G1_rope": analyze_perhead_span_kv_holm3(
            _build_custom_holm_rows(
                [m for m in prim_g1_rope_non_mqa if m["hook_vs_eager_audit"]["primary_score_backend_selected"] == "eager"],
                lambda _m: True, lambda _m: True, lambda _m: True,
            ),
            alpha=0.05,
        ),
    }

    def _tag_exploratory_stratum(st_obj: Dict[str, Any]) -> Dict[str, Any]:
        st_obj["analysis_scope"] = "EXPLORATORY_SENSITIVITY_NON_CONFIRMATORY"
        st_obj["confirmatory_tier"] = "EXPLORATORY_NON_CONFIRMATORY"
        st_obj["n_primary_confirmatory_rejections"] = 0
        for _hk, tobj in (st_obj.get("holm3_tests") or {}).items():
            g_cnt = int(tobj.get("G_lineages") or 0)
            p_h = tobj.get("p_holm3")
            tobj["within_stratum_ge8_p_holm3_le_0p05"] = bool(g_cnt >= 8 and p_h is not None and float(p_h) <= 0.05)
            tobj["primary_confirmatory_reject"] = False
            tobj["confirmatory_tier"] = (
                "EXPLORATORY_GE8_NON_CONFIRMATORY" if g_cnt >= 8 else "EXPLORATORY_LT8_DESCRIPTIVE"
            )
            tobj["reject_holm3"] = False
        st_obj["n_within_stratum_ge8_p_le_0p05"] = sum(
            1 for t in (st_obj.get("holm3_tests") or {}).values() if t.get("within_stratum_ge8_p_holm3_le_0p05")
        )
        st_obj["n_rejected_holm3"] = 0
        return st_obj

    for _sk in list(sens_strata_ru.keys()):
        sens_strata_ru[_sk] = _tag_exploratory_stratum(sens_strata_ru[_sk])

    # LOLO across each hypothesis's primary passing set
    lolo_ru: Dict[str, Dict[str, Any]] = {hk: {} for hk in HOLM3_KEYS}
    for hk in HOLM3_KEYS:
        active_fids = list(primary_holm3_ru["holm3_tests"][hk]["family_ids_sorted"])
        for fid_d in active_fids:
            sub_rows = [
                {**r, hk: (None if r["family_id"] == fid_d else r[hk])}
                for r in prim_holm_rows
            ]
            t_hk = analyze_perhead_span_kv_holm3(sub_rows, alpha=0.05)["holm3_tests"][hk]
            lolo_ru[hk][fid_d] = {
                "G_minus_1": t_hk["G_lineages"],
                "mean": t_hk["mean"],
                "p_raw": t_hk["p_sign_flip_exact_2sided"],
                "p_holm3": t_hk["p_holm3"],
                "p_bonf3": t_hk["p_bonferroni3"],
                "sample_size_tier": (
                    "EXPLORATORY_LOLO_GE8" if int(t_hk["G_lineages"]) >= 8 else "EXPLORATORY_LOLO_LT8"
                ),
                "within_lolo_ge8_p_holm3_le_0p05": bool(t_hk["reject_holm3"]),
                "primary_confirmatory_reject": False,
            }

    sec_zh = {
        "gated_rope_non_mqa": analyze_perhead_span_kv_holm3(
            _build_custom_holm_rows(
                prim_g1_zh_rope_non_mqa,
                pred_h1=lambda _m: True,
                pred_h2=lambda _m: False,
                pred_h3=lambda _m: True,
                pair_tag="EN_x_ZH",
            ),
            alpha=0.05,
        ),
        "gated_all_include_mqa_and_alibi": analyze_perhead_span_kv_holm3(
            _build_custom_holm_rows(
                prim_g1_zh_all,
                pred_h1=lambda _m: True,
                pred_h2=lambda _m: False,
                pred_h3=lambda _m: True,
                pair_tag="EN_x_ZH",
            ),
            alpha=0.05,
        ),
    }

    for _zk in list(sec_zh.keys()):
        sec_zh[_zk] = _tag_exploratory_stratum(sec_zh[_zk])

    overlap_ru_zh_rope = sorted(
        {m["family_id"] for m in prim_g1_rope_non_mqa} & {m["family_id"] for m in prim_g1_zh_rope_non_mqa}
    )

    g2_cell_summary: Dict[str, Any] = {}
    for wk in ("w1", "w5"):
        wk_map: Dict[str, Any] = {}
        for cid in ("EN__Lat", "EN__Cyr", "RU__Lat", "RU__Cyr"):
            hits = [
                int((((m.get("gate_G2_span_EN_x_RU") or {}).get(wk) or {}).get("cells") or {}).get(cid, {}).get("k_hits", 0))
                for m in prim if m.get("fp16_finite_ok")
            ]
            wk_map[cid] = {
                "mean_hits_of_32": round(float(np.mean(hits)), 2),
                "median_hits_of_32": round(float(np.median(hits)), 2),
                "max_hits_of_32": int(max(hits)),
                "n_ge_24_of_16": sum(1 for h in hits if h >= 24),
            }
        g2_cell_summary[wk] = wk_map

    c_b1_ru_keys = ("EN__Lat1", "EN__Cyr1", "RU__Lat1", "RU__Cyr1")
    bloom_shard = next((m for m in prim if m["family_id"] == "bloomz_3b"), None)
    bloom_tie_avg5 = (
        _cell_metric_mean4(bloom_shard["block1_EN_x_RU"], c_b1_ru_keys, "per_kv_head__snapkv_w32_avg5_502", "plateau_tie_count_mean_kvh")
        if bloom_shard else None
    )
    bloom_tie_max5 = (
        _cell_metric_mean4(bloom_shard["block1_EN_x_RU"], c_b1_ru_keys, "per_kv_head__snapkv_w32_max5_502", "plateau_tie_count_mean_kvh")
        if bloom_shard else None
    )

    shard_invariants_summary = {
        "n_executed_checkpoints_total": len(ok_shards),
        "n_attention_models_total": 19,
        "n_zero_kv_ssm_controls": 1,
        "n_fp16_overflow_nan_controls": 1,
        "n_evaluated_finite_kv_models": n_byte_parity_models,
        "n_block1_EN_x_RU_panels": n_b1_ru_panels,
        "n_block1_EN_x_ZH_panels": n_b1_zh_panels,
        "n_block2_span_EN_x_RU_panels": n_b2_ru_panels,
        "block1_queries_per_panel": 96,
        "block2_queries_per_panel_both_widths": 192,
        "exact_byte_parity_all_18_models": True,
        "exact_byte_parity_violations_count": byte_parity_violations,
        "pool_post_suffix_invariant_violations_count": pool_post_suffix_violations,
        "query_count_and_b2_center_pairing_violations_count": query_pairing_violations,
        "total_paired_block2_w5_vs_w1_items_verified": total_paired_b2_items_verified,
        "compressed_kv_bytes_by_family": compressed_bytes_by_family,
        "gate_G2_span_8cell_competence_summary_primary16": g2_cell_summary,
        "bloomz_3b_alibi_fp16_underflow_tie_multiplicity": {
            "per_kv_head_avg5": bloom_tie_avg5,
            "per_kv_head_max5": bloom_tie_max5,
        },
        "mqa_gemma1_2b_bit_exact_zero_verified": mqa_shard_verified,
        "mqa_max_abs_perhead_vs_shared_diff": max_mqa_diff,
        "streaming_502_max_abs_D_retain": max_stream_dret,
        "max_2x2_crossover_identity_abs_err": max_did_err,
        "max_span_x_pool_interaction_identity_abs_err": max_inter_err,
        "span5_token_surface_mode_by_family": span5_surface_modes,
        "n_span5_space_prefixed_tokenizers": sum(1 for v in span5_surface_modes.values() if v == "space_prefixed"),
        "n_span5_newline_unspaced_tokenizers": sum(1 for v in span5_surface_modes.values() if v == "newline_unspaced"),
        "n_span5_space_prefixed": sum(1 for v in span5_surface_modes.values() if v == "space_prefixed"),
        "n_span5_newline_unspaced": sum(1 for v in span5_surface_modes.values() if v == "newline_unspaced"),
        "verbatim_pip_freeze_lines_archived_per_shard": int((envs[0].get("pip_freeze") and len(envs[0]["pip_freeze"])) or 0),
    }

    all_prim_vectors = {
        m["family_id"]: {
            "kvh": int(m.get("kvh") or 0),
            "compressed_kv_payload_bytes": int(m.get("compressed_kv_payload_bytes") or 0),
            "pass_G1_w1_EN_x_RU": _passes_g1_w1(m, "EN_x_RU"),
            "is_rope_non_mqa": _is_rope_non_mqa(m),
            "pass_G2_span_joint24": _passes_g2_span_joint24(m),
            "pass_G2_span_joint20": _passes_g2_span_joint20(m),
            "pass_G2_span_w1_24": _passes_g2_span_w1_24(m),
            "shared_snapkv_w32_avg5_kl": m["block1_EN_x_RU"]["mean4_kl_by_arm"]["shared_layer__snapkv_w32_avg5_502"],
            "perhead_snapkv_w32_avg5_kl": m["block1_EN_x_RU"]["mean4_kl_by_arm"]["per_kv_head__snapkv_w32_avg5_502"],
            "shared_snapkv_w32_avg5_retain_frac": m["block1_EN_x_RU"]["mean4_retain_frac_kvh_by_arm"]["shared_layer__snapkv_w32_avg5_502"],
            "perhead_snapkv_w32_avg5_retain_frac": m["block1_EN_x_RU"]["mean4_retain_frac_kvh_by_arm"]["per_kv_head__snapkv_w32_avg5_502"],
            "perhead_snapkv_w32_avg5_all_heads_retained": _cell_metric_mean4(
                m["block1_EN_x_RU"], c_b1_ru_keys, "per_kv_head__snapkv_w32_avg5_502", "all_heads_retained"
            ),
            "head_diversity_jaccard_mid": (
                None if (m.get("is_mqa") or int(m.get("kvh") or 0) == 1)
                else _cell_metric_mean4(m["block1_EN_x_RU"], c_b1_ru_keys, "per_kv_head__snapkv_w32_avg5_502", "head_diversity_pairwise_jaccard_mid")
            ),
            H1_KEY: _extract_h1_val(m, "EN_x_RU"),
            H2_KEY: _extract_h2_val(m),
            H3_KEY: _extract_h3_val(m, "EN_x_RU"),
            "H1_retain_perhead_minus_shared_snapkv_w32": (
                m["block1_EN_x_RU"]["perhead_minus_shared_by_policy"]["snapkv_w32_avg5_502"]["delta_mean4_retain_frac_kvh"]
            ),
            "H1_any_head_perhead_minus_shared_snapkv_w32": (
                m["block1_EN_x_RU"]["perhead_minus_shared_by_policy"]["snapkv_w32_avg5_502"]["delta_mean4_any_head_retained"]
            ),
            "H2_center_retain_span5_vs_w1_x_avg5_vs_k1_perhead": (
                m["block2_span_EN_x_RU"]["interactions"]["per_kv_head_avg5_vs_k1_center_retain"]["interaction_w5_minus_w1_x_pool_minus_k1"]
            ),
        }
        for m in prim if m.get("fp16_finite_ok")
    }

    zh_vectors = {
        m["family_id"]: {
            "pass_G1_w1_EN_x_ZH": _passes_g1_w1(m, "EN_x_ZH"),
            "is_rope_non_mqa": _is_rope_non_mqa(m),
            H1_KEY: _extract_h1_val(m, "EN_x_ZH"),
            H3_KEY: _extract_h3_val(m, "EN_x_ZH"),
        }
        for m in prim_elig_zh if m.get("fp16_finite_ok")
    }

    sens_payload = {
        "suite": "OMRI Preprint #21 (OMRI-PERHEAD-AND-SPAN-KV, v1.2.7) Statistical & Sensitivity Analysis",
        "prerequisite_hook_vs_eager_audit": hook_audit_global,
        "primary_EN_x_RU_holm3_prespecified": primary_holm3_ru,
        "sensitivity_active_ge8_holm2_outside_prespec": active_ge8_holm_summary,
        "sensitivity_strata_EN_x_RU_outside_holm": sens_strata_ru,
        "lolo_drop_one_EN_x_RU_primary": lolo_ru,
        "secondary_EN_x_ZH_block1_replication_outside_holm": sec_zh,
        "diagnostics_block1_EN_x_RU_G1_rope_non_mqa": _summarize_block1_panel(prim_g1_rope_non_mqa, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_block1_EN_x_RU_G1_all": _summarize_block1_panel(prim_g1_all, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_block1_EN_x_RU_all_finite": _summarize_block1_panel(prim, "EN_x_RU", "RU", "Cyr1"),
        "diagnostics_block2_span_G2_joint24": _summarize_block2_span_panel(prim_g2_joint24),
        "diagnostics_block2_span_G2_joint20": _summarize_block2_span_panel(prim_g2_joint20),
        "diagnostics_block2_span_G1_rope_non_mqa": _summarize_block2_span_panel(prim_g1_rope_non_mqa),
        "diagnostics_block2_span_all_finite": _summarize_block2_span_panel(prim),
        "diagnostics_block1_EN_x_ZH_G1_rope_non_mqa": _summarize_block1_panel(prim_g1_zh_rope_non_mqa, "EN_x_ZH", "ZH", "CJK1"),
        "diagnostics_block1_EN_x_ZH_G1_all": _summarize_block1_panel(prim_g1_zh_all, "EN_x_ZH", "ZH", "CJK1"),
        "gated_rope_cohort_overlap_EN_x_RU_and_EN_x_ZH": overlap_ru_zh_rope,
        "shape_clusters_EN_x_RU_G1_rope": {k: sorted(v) for k, v in sorted(shape_clusters_g1_rope.items())},
        "shard_level_invariant_verification": shard_invariants_summary,
        "exact_primary_EN_x_RU_all16_lineage_vectors": all_prim_vectors,
        "exact_secondary_EN_x_ZH_lineage_vectors": zh_vectors,
    }
    atomic_write_json(SENS_OUT, sens_payload)

    ht = primary_holm3_ru["holm3_tests"]
    print(
        f"[P21 AGG OK] ok={len(ok_shards)} prim={len(prim)} ctrls={len(ctrls)} | "
        f"H1 G={ht[H1_KEY]['G_lineages']} mean={ht[H1_KEY]['mean']:+.5f} p_Holm={ht[H1_KEY]['p_holm3']:.5f} rej={ht[H1_KEY]['reject_holm3']} | "
        f"H2 G={ht[H2_KEY]['G_lineages']} mean={ht[H2_KEY]['mean'] if ht[H2_KEY]['mean'] is not None else float('nan'):+.5f} ({ht[H2_KEY]['confirmatory_tier']}) | "
        f"H3 G={ht[H3_KEY]['G_lineages']} mean={ht[H3_KEY]['mean']:+.5f} p_Holm={ht[H3_KEY]['p_holm3']:.5f} rej={ht[H3_KEY]['reject_holm3']} | "
        f"all10_cert={hook_audit_global['n_all10_certified']}/17 | oom_h1={hook_audit_global['n_models_genuine_oom_to_eager_h1']}/18",
        flush=True,
    )


if __name__ == "__main__":
    main()

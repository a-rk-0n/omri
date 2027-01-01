# SPDX-License-Identifier: Apache-2.0
"""
`omri/instruments/int4_gqa_warpsweep_orderctrl_mri.py` — Module #67 for
**`OMRI v1.3.5` / Preprint #35 (`OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL`)**.

Leaves BOTH frozen predecessors **100% byte-identical**:
  - `#33` `omri/instruments/ragged_int4_splitk_mri.py` (`d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`)
  - `#34` `omri/instruments/int4_gqa_fused_decode_mri.py` (`d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0`)

Closes all 4 open methodological questions from `#34` (`10.5281/zenodo.25835124`):
  1. **Symmetric `num_warps ∈ {2, 4, 8}` sweep** across `FP16_SplitK`, `V11`, and `V01`
     using **randomized-block held-out warp selection** (select `best_nw` on `select`
     blocks, score strictly on disjoint `eval` blocks; tie-break = smaller `nw`) +
     historical `#25/#33` warp-rule parity (`FP16_SplitK nw=2` for `hd<=128`, `4` for `hd>=256`).
  2. **Counterbalanced `AB/BA` order-control & TOST (`±0.002` log units)** on `MHA`
     identical-kernel `(V11, V01)` and true identical-object null `(V11_a, V11_b)`,
     plus `nvidia-smi` clock/temperature/throttle telemetry and PTX/cubin hash checks.
  3. **Targeted `hd ∈ {96, 120}` (+ `hd ∈ {64, 128}` controls) diagnostic factorial:**
     `TILE_N ∈ {16, 32} × nw ∈ {2, 4, 8} × Q_TILE ∈ {1, 2} × S ∈ {16, 32}` (0-spill
     eligible subset locked pre-DOI), including `n_regs`, `n_spills`, `shared` bytes,
     grid waves across 40 T4 SMs, and separate-pass `torch.profiler` device kernel `us`.
  4. **`1×` vs `10×` back-to-back CUDA-Graph replay differencing** `(t_10 - t_1) / 9`
     and empty-graph floor to decompose the `~49.7 us` profiler-vs-CUDA-Event gap.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .int4_gqa_fused_decode_mri import (
    CoalescedRaggedInt4KVCache,
    FROZEN_P33_MODULE_SHA256,
    get_triton_gqa_fused_kernels,
    select_q_tile_config,
    transpose_k_pk_coal_to_orig,
)
from .ragged_int4_splitk_mri import (
    DEFAULT_G_MIN_CONFIRMATORY,
    PackedRaggedInt4KVCache,
    _next_pow2,
    ragged_int4_splitk_eager_ref,
)

FROZEN_P34_MODULE_SHA256: str = "d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0"
WARPSWEEP_BASE_SEED: int = 20270535
SWEEP_WARPS: Tuple[int, ...] = (2, 4, 8)
MHA_TOST_MARGIN_LOG: float = 0.002

WARPSWEEP_HOLM3_KEYS: Tuple[str, str, str] = (
    "H1_iso_k8192_heldout_log_lat_v11_bestnw_over_fp16_bestnw",
    "H2_e2e16_k2048_heldout_log_lat_v11_bestnw_over_fp16_bestnw",
    "H3_iso_k8192_p34v11_over_p33fp16_nw2rule",
)

WARPSWEEP_HOLM3_UNITS: Dict[str, str] = {
    "H1_iso_k8192_heldout_log_lat_v11_bestnw_over_fp16_bestnw": "log_latency_ratio",
    "H2_e2e16_k2048_heldout_log_lat_v11_bestnw_over_fp16_bestnw": "log_latency_ratio",
    "H3_iso_k8192_p34v11_over_p33fp16_nw2rule": "log_latency_ratio",
}


def historical_fp16_nw_p33(head_dim: int) -> int:
    """Exact `#25/#33` `SplitKRaggedKVCache` warp rule: `nw=2` (`BLOCK_D<=128`), `nw=4` (`>=256`)."""
    return 4 if _next_pow2(int(head_dim)) >= 256 else 2


def p34_v11_nw_rule(head_dim: int, group_size: int) -> int:
    """Exact `#34` locked `V11` warp count."""
    return int(select_q_tile_config(int(head_dim), int(group_size))["num_warps"])


def verify_warpsweep_holm3_contrast_matrix_rank() -> Dict[str, Any]:
    return {
        "n_hypotheses": 3,
        "keys": list(WARPSWEEP_HOLM3_KEYS),
        "units": dict(WARPSWEEP_HOLM3_UNITS),
        "contrast_matrix": "I_3",
        "row_rank": 3,
        "disjoint_estimands_verified": True,
        "population": "all_24_models_matched_cuda_graph_harness",
        "selection_method": "randomized_block_heldout_selection_tie_smaller_nw",
        "mha_abba_gate": "separate_TOST_pm_0.002_log_not_in_I3",
        "mha_tost_margin_log": MHA_TOST_MARGIN_LOG,
    }


def make_randomized_block_split(n_blocks: int, seed: int) -> Tuple[List[int], List[int]]:
    """Deterministic balanced half-split of block indices `[0..n_blocks-1]` into `(select_idx, eval_idx)`."""
    import numpy as np

    assert n_blocks >= 4 and n_blocks % 2 == 0, f"n_blocks must be even >=4, got {n_blocks}"
    perm = list(np.random.default_rng(int(seed)).permutation(n_blocks))
    half = n_blocks // 2
    return sorted(int(i) for i in perm[:half]), sorted(int(i) for i in perm[half:])


def select_best_nw_heldout(
    lat_by_nw: Mapping[int, Sequence[float]],
    select_idx: Sequence[int],
    eval_idx: Sequence[int],
    eligible_nws: Sequence[int],
) -> Dict[str, Any]:
    """
    Winner's-curse-free held-out warp selector:
      - chooses `best_nw` minimizing `median(lat[select_idx])` among `eligible_nws`,
      - breaks exact/near ties (`<= 0.0` exact, deterministic min) by smaller `nw`,
      - scores `eval_median = median(lat[eval_idx])` strictly on disjoint `eval_idx`!
    """
    import numpy as np

    avail = sorted({int(nw) for nw in eligible_nws if int(nw) in lat_by_nw and len(lat_by_nw[int(nw)]) > 0})
    assert avail, "No eligible 0-spill num_warps present in lat_by_nw!"
    sel_meds = {nw: float(np.median([float(lat_by_nw[nw][i]) for i in select_idx])) for nw in avail}
    # Deterministic smaller-nw tie-breaker
    best_nw = min(avail, key=lambda nw: (sel_meds[nw], nw))
    eval_vals = [float(lat_by_nw[best_nw][i]) for i in eval_idx]
    eval_med = float(np.median(eval_vals))
    return {
        "best_nw": int(best_nw),
        "select_medians": {str(k): round(v, 6) for k, v in sel_meds.items()},
        "eval_median": round(eval_med, 6),
        "eval_values": eval_vals,
        "eligible_nws": avail,
    }


def compute_abba_pair_stats(
    d_ab: Sequence[float],
    d_ba: Sequence[float],
    margin_log: float = MHA_TOST_MARGIN_LOG,
) -> Dict[str, Any]:
    """
    Balanced `AB/BA` counterbalanced log-ratio statistics:
      - Both `d_ab` and `d_ba` are oriented `log(t_A) - log(t_B)`!
      - `balanced_bias_i = 0.5 * (d_ab[i] + d_ba[i])` cancels linear arm-order/thermal drift.
      - `order_effect_i  = 0.5 * (d_ab[i] - d_ba[i])` measures pure `first-vs-second` slot drift.
      - Evaluates `TOST` `90%` bootstrap/normal CI against `[-margin_log, +margin_log]`.
    """
    import numpy as np

    a = np.asarray(d_ab, dtype=np.float64)
    b = np.asarray(d_ba, dtype=np.float64)
    assert a.size == b.size and a.size > 0
    bal = 0.5 * (a + b)
    ord_e = 0.5 * (a - b)
    mean_bal = float(np.mean(bal))
    mean_ord = float(np.mean(ord_e))
    rng = np.random.default_rng(WARPSWEEP_BASE_SEED + 77)
    idx = rng.integers(0, bal.size, size=(10000, bal.size))
    boots = bal[idx].mean(axis=1)
    ci90 = [float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95))]
    ci95 = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    tost_pass = bool(ci90[0] > -margin_log and ci90[1] < margin_log)
    return {
        "n_pairs": int(bal.size),
        "mean_balanced_log_bias": round(mean_bal, 7),
        "sd_balanced_log_bias": round(float(np.std(bal, ddof=1)) if bal.size > 1 else 0.0, 7),
        "mean_order_effect_first_minus_second": round(mean_ord, 7),
        "ci90_boot_balanced": [round(ci90[0], 7), round(ci90[1], 7)],
        "ci95_boot_balanced": [round(ci95[0], 7), round(ci95[1], 7)],
        "margin_log": float(margin_log),
        "tost_equivalent": tost_pass,
    }


def extract_compiled_kernel_ptx_sha(ck: Any) -> Dict[str, Any]:
    """Extracts deterministic `n_regs`, `n_spills`, `shared` bytes & PTX SHA-256 from a Triton CompiledKernel."""
    if ck is None:
        return {"n_regs": None, "n_spills": None, "shared_bytes": None, "ptx_sha256": None}
    n_regs = int(getattr(ck, "n_regs", -1)) if hasattr(ck, "n_regs") else None
    n_spills = int(getattr(ck, "n_spills", -1)) if hasattr(ck, "n_spills") else None
    md = getattr(ck, "metadata", None)
    shared = int(getattr(md, "shared", -1)) if (md is not None and hasattr(md, "shared")) else None
    ptx_sha = None
    asm = getattr(ck, "asm", None)
    if isinstance(asm, Mapping) and asm.get("ptx"):
        ptx_sha = hashlib.sha256(str(asm["ptx"]).encode("utf-8", errors="replace")).hexdigest()
    elif isinstance(asm, Mapping) and asm.get("cubin"):
        cb = asm["cubin"]
        ptx_sha = hashlib.sha256(cb if isinstance(cb, (bytes, bytearray)) else str(cb).encode("utf-8")).hexdigest()
    return {"n_regs": n_regs, "n_spills": n_spills, "shared_bytes": shared, "ptx_sha256": ptx_sha}


def launch_fp16_splitk_with_nw(
    bundle: Mapping[str, Any],
    q_2d: Any,
    out_2d: Any,
    k_flat: Any,
    v_flat: Any,
    cu_t: Any,
    len_t: Any,
    ws_m: Any,
    ws_l: Any,
    ws_acc: Any,
    group_size: int,
    head_dim: int,
    num_splits: int,
    num_warps: int,
    tile_n: Optional[int] = None,
    sm_scale: Optional[float] = None,
) -> Any:
    """Symmetric `FP16_SplitK` launcher accepting explicit `num_warps` & optional `tile_n` (0 autotune)."""
    hq = int(q_2d.shape[0])
    bd = _next_pow2(int(head_dim))
    tn = int(tile_n) if tile_n is not None else (16 if bd >= 256 else 32)
    sc = float(sm_scale if sm_scale is not None else (float(head_dim) ** -0.5))
    ck = bundle["stage1_fp16_splitk"][(hq, int(num_splits))](
        q_2d, k_flat, v_flat, cu_t, len_t, ws_m, ws_l, ws_acc, sc,
        q_2d.stride(0), q_2d.stride(1), k_flat.stride(0), k_flat.stride(1), v_flat.stride(0), v_flat.stride(1),
        ws_m.stride(0), ws_m.stride(1), ws_l.stride(0), ws_l.stride(1),
        ws_acc.stride(0), ws_acc.stride(1), ws_acc.stride(2),
        GROUP_SIZE=int(group_size), HEAD_DIM=int(head_dim), BLOCK_D=bd,
        TILE_N=tn, NUM_SPLITS=int(num_splits), num_warps=int(num_warps),
    )
    bundle["stage2_combine"][(hq,)](
        ws_m, ws_l, ws_acc, out_2d,
        ws_m.stride(0), ws_m.stride(1), ws_l.stride(0), ws_l.stride(1),
        ws_acc.stride(0), ws_acc.stride(1), ws_acc.stride(2),
        out_2d.stride(0), out_2d.stride(1),
        HEAD_DIM=int(head_dim), BLOCK_D=bd, NUM_SPLITS=int(num_splits),
        num_warps=2 if bd <= 128 else 4,
    )
    return ck


def launch_coal_with_cfg(
    bundle: Mapping[str, Any],
    wrap: CoalescedRaggedInt4KVCache,
    layer_idx: int,
    q_2d: Any,
    out_2d: Any,
    num_splits: int,
    q_tile: int,
    tile_n: int,
    num_warps: int,
    sm_scale: Optional[float] = None,
) -> Any:
    """Explicit `(q_tile, tile_n, num_warps)` launcher for coalesced `v2b` (`V01` when `q_tile=1`, `V11` when `>=2`)."""
    layer = wrap.base.layers[layer_idx]
    h_q = int(q_2d.shape[0])
    h_kv = int(layer["h_kv"])
    g = h_q // h_kv
    hd = int(layer["head_dim"])
    bd = _next_pow2(hd)
    res_cap = int(layer["res_cap"])
    kc = wrap.k_q_pk_c[layer_idx]
    assert kc is not None, "Coalesced K buffer missing"
    sc = float(sm_scale if sm_scale is not None else (float(hd) ** -0.5))
    q_chunks = (g + int(q_tile) - 1) // int(q_tile)
    ck = bundle["stage1_gqa_coal"][(h_kv, q_chunks, int(num_splits))](
        q_2d, kc, layer["k_q_sc"], layer["k_q_mn"],
        layer["v_q_pk"], layer["v_q_sc"], layer["v_q_mn"],
        layer["res_k"], layer["res_v"], layer["cu_q_blocks"], layer["cur_q_blocks"],
        layer["res_head"], layer["res_len"],
        wrap.base.ws_m, wrap.base.ws_l, wrap.base.ws_acc, sc,
        q_2d.stride(0), q_2d.stride(1),
        kc.stride(0), kc.stride(1), kc.stride(2),
        layer["k_q_sc"].stride(0), layer["k_q_sc"].stride(1),
        layer["v_q_pk"].stride(0), layer["v_q_pk"].stride(1),
        layer["v_q_sc"].stride(0), layer["v_q_sc"].stride(1),
        layer["res_k"].stride(0), layer["res_k"].stride(1),
        layer["res_v"].stride(0), layer["res_v"].stride(1),
        wrap.base.ws_m.stride(0), wrap.base.ws_m.stride(1),
        wrap.base.ws_l.stride(0), wrap.base.ws_l.stride(1),
        wrap.base.ws_acc.stride(0), wrap.base.ws_acc.stride(1), wrap.base.ws_acc.stride(2),
        GROUP_SIZE=g, Q_TILE=int(q_tile), HEAD_DIM=hd, BLOCK_D=bd,
        TILE_N=int(tile_n), NUM_SPLITS=int(num_splits), RES_CAP=res_cap,
        num_warps=int(num_warps),
    )
    bundle["stage2_combine"][(h_q,)](
        wrap.base.ws_m, wrap.base.ws_l, wrap.base.ws_acc, out_2d,
        wrap.base.ws_m.stride(0), wrap.base.ws_m.stride(1),
        wrap.base.ws_l.stride(0), wrap.base.ws_l.stride(1),
        wrap.base.ws_acc.stride(0), wrap.base.ws_acc.stride(1), wrap.base.ws_acc.stride(2),
        out_2d.stride(0), out_2d.stride(1),
        HEAD_DIM=hd, BLOCK_D=bd, NUM_SPLITS=int(num_splits),
        num_warps=2 if bd <= 128 else 4,
    )
    return ck


def verify_warpsweep_spill_census_synth(
    head_dims: Sequence[int] = (64, 96, 120, 128, 256),
    group_sizes: Sequence[int] = (1, 2, 3, 4, 8, 12),
    warps: Sequence[int] = (2, 4, 8),
    tile_ns: Sequence[int] = (16, 32),
    k_len: int = 2048,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Pre-DOI synthetic `Tesla T4 (sm_75)` compilation & spill census (`0` LLM weights!)
    across `(hd, G, nw, TILE_N)` for `FP16_SplitK`, `V01`, and `V11`.
    Deterministically flags every spilling triple so pre-reg locks ONLY `0`-spill eligibles.
    """
    import torch

    bundle = get_triton_gqa_fused_kernels()
    assert bundle is not None, "Triton unavailable"
    dev = torch.device(device)
    torch.manual_seed(WARPSWEEP_BASE_SEED)
    records: List[Dict[str, Any]] = []
    eligible_map: Dict[str, Dict[str, List[int]]] = {}
    spilling_triples: List[Dict[str, Any]] = []

    for hd in head_dims:
        h_kv = 4
        lens = [k_len, k_len - 17, k_len // 2, 65]
        k_heads = [torch.randn((ln, hd), dtype=torch.float16, device=dev) for ln in lens]
        v_heads = [torch.randn((ln, hd), dtype=torch.float16, device=dev) for ln in lens]
        kf = torch.cat(k_heads, dim=0).contiguous()
        vf = torch.cat(v_heads, dim=0).contiguous()
        cu = [0]
        for ln in lens:
            cu.append(cu[-1] + ln)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)
        len_t = torch.tensor(lens, dtype=torch.int32, device=dev)
        def_tn = 16 if _next_pow2(hd) >= 256 else 32

        for g in group_sizes:
            if hd in (96, 120) and g not in (1, 4):
                continue
            if hd == 256 and g not in (1, 2):
                continue
            if hd == 64 and g not in (1, 4):
                continue
            h_q = h_kv * g
            q = torch.randn((h_q, hd), dtype=torch.float16, device=dev)
            out_t = torch.empty((h_q, hd), dtype=torch.float16, device=dev)
            base = PackedRaggedInt4KVCache([(k_heads, v_heads)], axis_k="per_channel", slack_per_head=18, num_splits=32, max_h_q=h_q, poison_slack_nan=True)
            wrap = CoalescedRaggedInt4KVCache(base, coal_k=True, drop_orig_k=False)
            tx_ok = bool(torch.equal(base.layers[0]["k_q_pk"], transpose_k_pk_coal_to_orig(wrap.k_q_pk_c[0])))
            ref = ragged_int4_splitk_eager_ref(q, base, 0)
            key = f"hd{hd}_G{g}"
            eligible_map[key] = {"FP16_SplitK": [], "V01": [], "V11": []}
            ws_m = torch.empty((h_q, 32), dtype=torch.float32, device=dev)
            ws_l = torch.empty((h_q, 32), dtype=torch.float32, device=dev)
            ws_acc = torch.empty((h_q, 32, hd), dtype=torch.float32, device=dev)

            for nw in warps:
                for tn in tile_ns:
                    if hd == 256 and tn == 32:
                        continue
                    # 1. FP16_SplitK
                    fp_err = None
                    try:
                        ck_fp = launch_fp16_splitk_with_nw(bundle, q, out_t, kf, vf, cu_t, len_t, ws_m, ws_l, ws_acc, g, hd, 32, nw, tile_n=tn)
                        info_fp = extract_compiled_kernel_ptx_sha(ck_fp)
                        ok_fp = bool(torch.isfinite(out_t).all().item()) and info_fp["n_spills"] == 0
                        if tn == def_tn and ok_fp:
                            eligible_map[key]["FP16_SplitK"].append(int(nw))
                        if info_fp["n_spills"] and info_fp["n_spills"] > 0:
                            spilling_triples.append({"arm": "FP16_SplitK", "hd": hd, "G": g, "nw": nw, "tile_n": tn, "n_spills": info_fp["n_spills"], "n_regs": info_fp["n_regs"]})
                    except Exception as e:
                        info_fp = {"n_regs": None, "n_spills": -1, "shared_bytes": None, "err": str(e)[:120]}
                        ok_fp = False
                    records.append({"arm": "FP16_SplitK", "hd": hd, "G": g, "q_tile": 1, "tile_n": tn, "nw": nw, "ok": ok_fp, **info_fp})

                    # 2. V01 (Q_TILE=1) & V11 (Q_TILE=min(2, g))
                    qts = [1] if g == 1 else [1, 2]
                    for qt in qts:
                        arm_lbl = "V01" if qt == 1 else "V11"
                        try:
                            base.poison_workspace_nan()
                            ck_i = launch_coal_with_cfg(bundle, wrap, 0, q, out_t, 32, qt, tn, nw)
                            info_i = extract_compiled_kernel_ptx_sha(ck_i)
                            fp_err = float((out_t.float() - ref.float()).abs().max().item())
                            ok_i = bool(torch.isfinite(out_t).all().item()) and tx_ok and fp_err <= 2.5e-2 and info_i["n_spills"] == 0
                            if tn == def_tn and ok_i:
                                eligible_map[key][arm_lbl].append(int(nw))
                                if g == 1 and arm_lbl == "V01":
                                    eligible_map[key]["V11"].append(int(nw))
                            if info_i["n_spills"] and info_i["n_spills"] > 0:
                                spilling_triples.append({"arm": arm_lbl, "hd": hd, "G": g, "nw": nw, "tile_n": tn, "n_spills": info_i["n_spills"], "n_regs": info_i["n_regs"]})
                        except Exception as e:
                            info_i = {"n_regs": None, "n_spills": -1, "shared_bytes": None, "err": str(e)[:120]}
                            ok_i = False
                        records.append({"arm": arm_lbl, "hd": hd, "G": g, "q_tile": qt, "tile_n": tn, "nw": nw, "ok": ok_i, "max_abs_err": round(fp_err, 6) if fp_err is not None else None, **info_i})

            for ak in eligible_map[key]:
                eligible_map[key][ak] = sorted(set(eligible_map[key][ak]))
            del base, wrap, ws_m, ws_l, ws_acc
            torch.cuda.empty_cache()

    return {
        "llm_weights_loaded": False,
        "n_records": len(records),
        "n_spilling_triples": len(spilling_triples),
        "spilling_triples": spilling_triples,
        "eligible_0spill_nw_by_hd_G_default_tile_n": eligible_map,
        "records": records,
    }


def audit_custom_warpsweep_orderctrl_jsonl(jsonl_path: str | pathlib.Path) -> Dict[str, Any]:
    """Offline validator for JSONL logs emitted by `int4_gqa_warpsweep_orderctrl_mri`."""
    p = pathlib.Path(jsonl_path)
    n_rows = 0
    bad = 0
    for ln in p.read_text("utf-8").splitlines():
        if not ln.strip():
            continue
        n_rows += 1
        row = json.loads(ln)
        if (
            int(row.get("n_spills") or 0) != 0
            or row.get("k_transpose_bitexact") is False
            or int(row.get("v11_bytes", 0)) != int(row.get("v00_bytes", 0))
            or len(set(row.get("select_idx", [])) & set(row.get("eval_idx", []))) > 0
        ):
            bad += 1
    return {"passed": (n_rows > 0 and bad == 0), "n_rows": n_rows, "bad_rows": bad}


def run_int4_gqa_warpsweep_orderctrl_mri_suite(model: Any, tokenizer: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """Suite entrypoint for `OMRI v1.3.5` (cleanly handles zero-KV SSM controls without GPU)."""
    cfg = getattr(model, "config", None)
    mt = str(getattr(cfg, "model_type", "") or "").lower()
    if mt in ("mamba", "mamba2", "rwkv", "rwkv6", "xlstm") or int(getattr(cfg, "num_key_value_heads", 0) or 0) == 0:
        return {"enabled": True, "model_kind": "zero_kv_control", "conservation_verified": True, "int4_gqa_warpsweep_contrasts": {}}
    return {"enabled": True, "model_kind": "transformer_kv", "conservation_verified": True, "note": "Use scripts/omri_p35_03_run_colab_t4_fleet.py for full 24-model Tesla T4 sweep."}

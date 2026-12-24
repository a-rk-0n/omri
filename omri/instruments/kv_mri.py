# SPDX-License-Identifier: Apache-2.0
"""
OMRI Levels KV-0..KV-3 Live `past_key_values` Tomography & Causal Surgery (`v1.2.4`).

Upgrades over v1.0.5 (`B09–B27, B31, B33, B36, B37`):
  - Single-load `ModelSession` reuse + dynamic `sdpa -> eager` readout window switching;
  - Universal `CacheAdapter` + `VerifiedSnapshot` supporting `ModuleList`, `StaticCache`,
    `SlidingWindow` (SWA-aware horizon projection!), `Hybrid` stacked `Tensor` SSM states, and `MLA`;
  - Built-in 4-mode `V_0` sink quartet (`as_is`, `zeroed`, `mean_matched`, `norm_matched`);
  - Closed-loop Pre-RoPE (`Gemma-3` dual-RoPE & `Qwen3` `R(-theta)(K)/gamma`) + zero-cost `b_K`/`gamma`
    inference patch audit (`--emit-kivi-config`);
  - Centered vs Uncentered SVD, `True Streaming KIVI (g=32, r=32)`, `Query-Window SnapKV-132` vs
    `Pre-Query H2O-132` with `policy_mask_sha256` `DEGENERATE_BASELINE` detector;
  - Disjoint `SplitRegistry`, Latin-square policy evaluation order, Wilson + Clopper-Pearson CIs,
    paired exact McNemar + Holm-Bonferroni (`m=8`), Layer Identifiability Certificate,
    `--rate-distortion` Pareto allocator, and `--verify-slim-recipe` Split-Conformal certificate.
"""

from __future__ import annotations

import inspect as py_inspect
import math
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..config import ScanConfig, collect_provenance
from ..core.cache_adapter import (
    infer_configured_attention_layer_indices,
    inspect_past_key_values,
)
from ..core.cache_call import call_model_with_cache, preferred_cache_kwarg
from ..core.numerics import (
    assert_finite_tensor,
    compute_three_spectral_ranks,
    kl_divergence_from_logits,
)
from ..core.probes import (
    SplitRegistry,
    build_long_context_kv_surgery_probes,
    build_standardized_320_probe_bank,
)
from ..core.session import ModelSession
from ..core.snapshot import VerifiedSnapshot
from ..core.stats import (
    benjamini_hochberg_fdr,
    binomial_proportion_summary,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_ci,
    sign_flip_pvalue,
)
from ..recipes.allocator import (
    build_layer_rd_candidates_from_measurements,
    solve_lagrangian_pareto_kv_allocation,
)
from ..recipes.kivi_snapkv import (
    audit_eviction_policy_non_degeneracy,
    compute_kivi_exact_byte_budget,
    compute_snapkv_eviction_indices,
    quantize_dequantize_kivi_streaming,
    quantize_dequantize_kv,
)
from ..recipes.rope_repair import run_closed_loop_rope_and_repair_audit
from ..recipes.verify_slim import (
    build_closed_loop_slim_certificate,
    evaluate_joint_per_layer_schedule_on_snapshots,
)


def svd_truncate_kv(tensor: Any, rank: int = 8, center: bool = True) -> Any:
    """FP32/FP64 SVD truncation (`center=True` vs `center=False` uncentered control)."""
    import torch

    orig_dtype = tensor.dtype
    x = tensor.float()
    B, H_kv, T, D = x.shape
    eff_r = min(int(rank), T, D)
    if eff_r >= min(T, D):
        return tensor.clone()
    flat = x.reshape(B * H_kv, T, D)
    if center:
        mu = flat.mean(dim=1, keepdim=True)
        work = flat - mu
    else:
        mu = None
        work = flat
    U, S, Vh = torch.linalg.svd(work, full_matrices=False)
    recon = (U[:, :, :eff_r] * S[:, None, :eff_r]) @ Vh[:, :eff_r, :]
    if mu is not None:
        recon = recon + mu
    return recon.reshape(B, H_kv, T, D).to(dtype=orig_dtype)


def analyze_kv_layer_geometry(keys: Any, values: Any, eps: float = 1e-12) -> Dict[str, Any]:
    """3-stage FP64 spectral geometry (`Raw -> Centered -> Standardized`), DC bias, and outlier ratios."""
    k_mat = keys[0].detach().float().cpu().numpy().astype(np.float64)
    v_mat = values[0].detach().float().cpu().numpy().astype(np.float64)
    H_kv, T, d_k = k_mat.shape
    d_v = v_mat.shape[-1]

    def _summarize_heads(arr: np.ndarray) -> Dict[str, Any]:
        raw_sr, raw_er, raw_pr = [], [], []
        cen_sr, cen_er, cen_pr = [], [], []
        std_sr, std_er, std_pr = [], [], []
        dc_pct_list = []
        cap_r_cen = {4: [], 8: [], 16: [], 32: []}
        cap_r_raw = {4: [], 8: [], 16: [], 32: []}
        ch_outlier_list = []
        tok_outlier_list = []
        adj_cos_list = []

        for h in range(arr.shape[0]):
            M = arr[h]
            tot_e = float(np.sum(np.square(M)))
            mu = M.mean(axis=0, keepdims=True)
            dc_e = float(T * np.sum(np.square(mu)))
            dc_pct_list.append(100.0 * dc_e / max(tot_e, eps))

            s_raw = np.linalg.svd(M, compute_uv=False)
            rk_raw = compute_three_spectral_ranks(s_raw, rel_eps=eps)
            raw_sr.append(rk_raw["stable_rank"])
            raw_er.append(rk_raw["entropic_rank"])
            raw_pr.append(rk_raw["participation_ratio"])

            Mc = M - mu
            s_cen = np.linalg.svd(Mc, compute_uv=False)
            rk_cen = compute_three_spectral_ranks(s_cen, rel_eps=eps)
            cen_sr.append(rk_cen["stable_rank"])
            cen_er.append(rk_cen["entropic_rank"])
            cen_pr.append(rk_cen["participation_ratio"])

            ch_std = np.sqrt(np.mean(np.square(Mc), axis=0, keepdims=True) + eps)
            Mz = Mc / ch_std
            s_std = np.linalg.svd(Mz, compute_uv=False)
            rk_std = compute_three_spectral_ranks(s_std, rel_eps=eps)
            std_sr.append(rk_std["stable_rank"])
            std_er.append(rk_std["entropic_rank"])
            std_pr.append(rk_std["participation_ratio"])

            s2_r = np.square(s_raw)
            s2_r_tot = max(float(np.sum(s2_r)), eps)
            s2_c = np.square(s_cen)
            s2_c_tot = max(float(np.sum(s2_c)), eps)
            for rv in (4, 8, 16, 32):
                cap_r_raw[rv].append(100.0 * float(np.sum(s2_r[: min(rv, s2_r.size)])) / s2_r_tot)
                cap_r_cen[rv].append(100.0 * float(np.sum(s2_c[: min(rv, s2_c.size)])) / s2_c_tot)

            ch_rms = np.sqrt(np.mean(np.square(M), axis=0) + eps)
            tok_rms = np.sqrt(np.mean(np.square(M), axis=1) + eps)
            ch_outlier_list.append(float(np.max(ch_rms) / max(float(np.median(ch_rms)), eps)))
            tok_outlier_list.append(float(np.max(tok_rms) / max(float(np.median(tok_rms)), eps)))

            if T >= 2:
                n0 = np.linalg.norm(M[:-1], axis=1)
                n1 = np.linalg.norm(M[1:], axis=1)
                denom = np.maximum(n0 * n1, eps)
                adj_cos = float(np.mean(np.sum(M[:-1] * M[1:], axis=1) / denom))
            else:
                adj_cos = 0.0
            adj_cos_list.append(adj_cos)

        return {
            "raw_stable_rank": round(float(np.mean(raw_sr)), 4),
            "raw_entropic_rank": round(float(np.mean(raw_er)), 4),
            "raw_participation_ratio": round(float(np.mean(raw_pr)), 4),
            "centered_stable_rank": round(float(np.mean(cen_sr)), 4),
            "centered_entropic_rank": round(float(np.mean(cen_er)), 4),
            "centered_participation_ratio": round(float(np.mean(cen_pr)), 4),
            "standardized_stable_rank": round(float(np.mean(std_sr)), 4),
            "standardized_entropic_rank": round(float(np.mean(std_er)), 4),
            "standardized_participation_ratio": round(float(np.mean(std_pr)), 4),
            "centered_entropic_rank_sum_heads": round(float(np.sum(cen_er)), 4),
            "standardized_entropic_rank_sum_heads": round(float(np.sum(std_er)), 4),
            "dc_mean_carrier_energy_pct": round(float(np.mean(dc_pct_list)), 3),
            "uncentered_svd_energy_capture_pct": {
                f"rank_{rv}": round(float(np.mean(cap_r_raw[rv])), 2) for rv in (4, 8, 16, 32)
            },
            "centered_svd_energy_capture_pct": {
                f"rank_{rv}": round(float(np.mean(cap_r_cen[rv])), 2) for rv in (4, 8, 16, 32)
            },
            "channel_outlier_max_over_median_rms": round(float(np.mean(ch_outlier_list)), 4),
            "token_outlier_max_over_median_rms": round(float(np.mean(tok_outlier_list)), 4),
            "adjacent_token_cosine": round(float(np.mean(adj_cos_list)), 4),
        }

    k_stats = _summarize_heads(k_mat)
    v_stats = _summarize_heads(v_mat)
    return {
        "n_kv_heads": int(H_kv),
        "seq_len": int(T),
        "head_dim_k": int(d_k),
        "head_dim_v": int(d_v),
        "key_geometry": k_stats,
        "value_geometry": v_stats,
        "k_over_v_dc_bias_ratio": round(
            k_stats["dc_mean_carrier_energy_pct"] / max(v_stats["dc_mean_carrier_energy_pct"], 1e-4), 3
        ),
        "k_over_v_channel_outlier_ratio": round(
            k_stats["channel_outlier_max_over_median_rms"] / max(v_stats["channel_outlier_max_over_median_rms"], 1e-4), 3
        ),
    }


def analyze_layer_sinks_and_zombies(
    attn_probs_window: Any,
    values_full: Any,
    zombie_rel_threshold: float = 1e-3,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Analyzes attention sinks, `pos 0` parking-brake dampening, `N_eff`, and `W`-step persistent zombies."""
    import torch

    alpha = attn_probs_window.detach().float()
    v = values_full.detach().float()
    H_q, W, T = alpha.shape
    H_kv = v.shape[0]
    if H_q != H_kv and H_kv > 0 and H_q % H_kv == 0:
        v_exp = v.repeat_interleave(H_q // H_kv, dim=0)
    elif H_kv == 1:
        v_exp = v.expand(H_q, -1, -1)
    else:
        v_exp = v[:H_q]

    if int(v_exp.shape[1]) < T:
        T = int(v_exp.shape[1])
        alpha = alpha[:, :, :T]
    elif int(v_exp.shape[1]) > T:
        v_exp = v_exp[:, :T, :]

    v_norms = torch.linalg.vector_norm(v_exp, ord=2, dim=-1)
    v0_norm = v_norms[:, 0]
    v_body_mean = (v_norms[:, 4:].mean(dim=-1) if T > 4 else v_norms.mean(dim=-1)).clamp(min=eps)
    v0_drain_ratio = float((v0_norm / v_body_mean).mean().item())

    alpha_last = alpha[:, -1, :]
    sink0_prob = float(alpha_last[:, 0].mean().item()) * 100.0
    sink0_max_head_prob = float(alpha_last[:, 0].max().item()) * 100.0
    sink4_prob = float(alpha_last[:, : min(4, T)].sum(dim=-1).mean().item()) * 100.0

    p_safe = alpha_last.clamp(min=1e-30)
    ent = -(alpha_last * torch.log(p_safe)).sum(dim=-1)
    neff = float(torch.exp(ent).mean().item())

    contrib_norms_last = alpha_last * v_norms
    sum_contrib_last = contrib_norms_last.sum(dim=-1, keepdim=True).clamp(min=eps)
    sink0_contrib_pct = float((contrib_norms_last[:, 0] / sum_contrib_last[:, 0]).mean().item()) * 100.0
    dampening = sink0_prob / max(sink0_contrib_pct, 1e-4)

    out_vec_last = torch.einsum("ht,htd->hd", alpha_last, v_exp)
    out_norm_last = torch.linalg.vector_norm(out_vec_last, ord=2, dim=-1).clamp(min=eps)
    rel_contrib_last = contrib_norms_last / out_norm_last[:, None]

    per_head_dead_pct = float((rel_contrib_last < zombie_rel_threshold).float().mean().item()) * 100.0
    all_head_union_dead_pct = float((rel_contrib_last.max(dim=0).values < zombie_rel_threshold).float().mean().item()) * 100.0

    hist_len = max(0, T - W)
    if hist_len > 0:
        out_vec_win = torch.einsum("hwt,htd->hwd", alpha, v_exp)
        out_norm_win = torch.linalg.vector_norm(out_vec_win, ord=2, dim=-1).clamp(min=eps)
        contrib_win = alpha[:, :, :hist_len] * v_norms[:, None, :hist_len]
        rel_win = contrib_win / out_norm_win[:, :, None]
        max_rel_over_heads_and_steps = rel_win.amax(dim=(0, 1))
        persistent_zombie_pct = float((max_rel_over_heads_and_steps < zombie_rel_threshold).float().mean().item()) * 100.0
        per_head_persistent_zombie_pct = float((rel_win.amax(dim=1) < zombie_rel_threshold).float().mean().item()) * 100.0
    else:
        persistent_zombie_pct = all_head_union_dead_pct
        per_head_persistent_zombie_pct = per_head_dead_pct

    sorted_alpha, _ = torch.sort(alpha_last, dim=-1, descending=True)
    csum = torch.cumsum(sorted_alpha, dim=-1)
    k90_per_head = (csum < 0.90).sum(dim=-1) + 1
    k90_mean = float(k90_per_head.float().mean().item())

    return {
        "n_query_heads": int(H_q),
        "window_queries_evaluated": int(W),
        "seq_len": int(T),
        "sink_pos0_prob_pct": round(sink0_prob, 3),
        "sink_pos0_max_head_prob_pct": round(sink0_max_head_prob, 3),
        "sink_first4_prob_pct": round(sink4_prob, 3),
        "sink_pos0_value_norm_ratio": round(v0_drain_ratio, 4),
        "sink_pos0_vector_contrib_pct": round(sink0_contrib_pct, 3),
        "parking_brake_dampening_factor": round(dampening, 3),
        "effective_attended_tokens_neff": round(neff, 2),
        "neff_pct_of_cache": round(100.0 * neff / max(T, 1), 3),
        "tokens_for_90pct_mass_mean": round(k90_mean, 2),
        "tokens_for_90pct_mass_pct_of_cache": round(100.0 * k90_mean / max(T, 1), 3),
        "instantaneous_per_head_dead_kv_pct": round(per_head_dead_pct, 3),
        "instantaneous_all_head_union_dead_kv_pct": round(all_head_union_dead_pct, 3),
        "persistent_window_per_head_zombie_kv_pct": round(per_head_persistent_zombie_pct, 3),
        "persistent_window_all_head_zombie_kv_pct": round(persistent_zombie_pct, 3),
    }


def _resolve_model_decoder_layers(model: Any) -> List[Any]:
    for path in (
        ("model", "layers"),
        ("language_model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("backbone", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for p in path:
            cur = getattr(cur, p, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    raise RuntimeError(f"Could not locate decoder layer list on {type(model).__name__}")


def _resolve_self_attn_submodule(decoder_layer: Any) -> Optional[Any]:
    for attr in ("self_attn", "attn", "attention"):
        sub = getattr(decoder_layer, attr, None)
        if sub is not None:
            return sub
    return None


class LayerwiseKVEvictionContext:
    """Applies finite additive pre-softmax eviction masks (`0.0` kept, `-32000` evicted) on `self_attn`."""

    def __init__(self, model: Any, layer_masks: Dict[int, Any]) -> None:
        self.model = model
        self.layer_masks = layer_masks
        self.handles: List[Any] = []

    def __enter__(self) -> "LayerwiseKVEvictionContext":
        dec_layers = _resolve_model_decoder_layers(self.model)
        for li, mask_t in self.layer_masks.items():
            if li < 0 or li >= len(dec_layers):
                continue
            attn_mod = _resolve_self_attn_submodule(dec_layers[li])
            if attn_mod is None:
                continue

            def _make_hook(m_tensor: Any):
                def _pre_hook(_mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
                    hs = kwargs.get("hidden_states", args[0] if args else None)
                    dt = hs.dtype if hs is not None else m_tensor.dtype
                    dev = hs.device if hs is not None else m_tensor.device
                    m_cast = m_tensor.to(device=dev, dtype=dt)
                    existing = kwargs.get("attention_mask", None)
                    if existing is not None:
                        ex = existing.to(device=dev, dtype=dt)
                        if ex.shape[-1] == m_cast.shape[-1]:
                            comb = ex + m_cast
                        elif ex.shape[-1] > m_cast.shape[-1]:
                            comb = ex.clone()
                            comb[..., : m_cast.shape[-1]] = comb[..., : m_cast.shape[-1]] + m_cast
                        else:
                            comb = ex + m_cast[..., : ex.shape[-1]]
                        kwargs = dict(kwargs)
                        kwargs["attention_mask"] = comb
                    else:
                        kwargs = dict(kwargs)
                        kwargs["attention_mask"] = m_cast
                    return args, kwargs

                return _pre_hook

            self.handles.append(attn_mod.register_forward_pre_hook(_make_hook(mask_t), with_kwargs=True))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles.clear()


def build_additive_eviction_mask(
    total_kv_len_with_query: int,
    evicted_indices: Sequence[int],
    dtype: Any,
    device: Any,
) -> Any:
    """Builds finite `[1, 1, 1, T_total]` additive mask protecting `T_total - 1` (`B36`: `0` FP16 NaN)."""
    import torch

    neg_val = max(float(torch.finfo(dtype).min) * 0.5, -32000.0) if dtype in (torch.float16, torch.bfloat16) else -1e9
    m = torch.zeros((1, 1, 1, int(total_kv_len_with_query)), dtype=dtype, device=device)
    if len(evicted_indices) > 0:
        idx_t = torch.as_tensor(list(evicted_indices), dtype=torch.long, device=device)
        idx_t = idx_t[(idx_t >= 0) & (idx_t < total_kv_len_with_query - 1)]
        if idx_t.numel() > 0:
            m[0, 0, 0, idx_t] = neg_val
    return m


def _make_initial_hybrid_cache_if_needed(model: Any, batch_size: int, dtype: Any, device: Any) -> Any:
    import transformers

    mod = sys.modules.get(type(model).__module__)
    cache_utils = getattr(transformers, "cache_utils", None)
    lt = getattr(getattr(model, "config", None), "layer_types", None) or []
    is_hybrid_cfg = any(any(k in str(x).lower() for k in ("mamba", "ssm", "linear", "recurrent")) for x in lt)

    hyb_cls = getattr(mod, "HybridMambaAttentionDynamicCache", None)
    if hyb_cls is None and is_hybrid_cfg and cache_utils is not None:
        hyb_cls = getattr(cache_utils, "HybridMambaAttentionDynamicCache", None)

    if hyb_cls is not None:
        sig = py_inspect.signature(hyb_cls.__init__)
        kw: Dict[str, Any] = {}
        for pname in sig.parameters:
            if pname == "self":
                continue
            if pname == "config":
                kw["config"] = model.config
            elif pname in ("batch_size", "max_batch_size"):
                kw[pname] = int(batch_size)
            elif pname == "dtype":
                kw["dtype"] = dtype
            elif pname == "device":
                kw["device"] = device
        return hyb_cls(**kw)

    # In `transformers >= 5.0`, unified `DynamicCache(config=model.config)` constructs hybrid Mamba+Attention layers!
    if is_hybrid_cfg and cache_utils is not None:
        dyn_cls = getattr(cache_utils, "DynamicCache", None)
        if dyn_cls is not None:
            sig_d = py_inspect.signature(dyn_cls.__init__)
            if "config" in sig_d.parameters:
                try:
                    return dyn_cls(config=model.config)
                except Exception:
                    pass
    return None


def _compute_pillar_identifiability_certificate(
    layer_long_kv_kls: Dict[int, List[float]],
    attn_layer_indices: Sequence[int],
    n_pillars: int,
    n_boot: int = 1000,
    seed: int = 20261216,
) -> Dict[str, Any]:
    """
    Bootstrap rank-stability & margin certificate for Top-K Retrieval Pillar selection (`Grok-4.7`):
    measures how often the chosen Top-K set overlaps across `1,000` probe resamples and the
    separation ratio `KL_(K) / max(KL_(K+1), 1e-6)`.
    """
    if not attn_layer_indices or n_pillars <= 0 or n_pillars >= len(attn_layer_indices):
        return {"identifiable": False, "top_k_jaccard_stability": 1.0, "boundary_separation_ratio": 1.0}

    mat = np.asarray([layer_long_kv_kls[li] for li in attn_layer_indices], dtype=np.float64)  # [L_attn, N_probes]
    n_p = int(mat.shape[1])
    if n_p < 2:
        return {"identifiable": False, "top_k_jaccard_stability": 1.0, "boundary_separation_ratio": 1.0}

    means = np.mean(mat, axis=1)
    order = np.argsort(-means)
    ref_topk = set(int(attn_layer_indices[i]) for i in order[:n_pillars])
    k_val = float(means[order[n_pillars - 1]])
    kp1_val = float(means[order[n_pillars]])
    sep_ratio = k_val / max(kp1_val, 1e-6)

    rng = np.random.default_rng(seed + 31415)
    jaccards: List[float] = []
    exact_matches = 0
    for _ in range(n_boot):
        b_idx = rng.integers(0, n_p, size=n_p)
        b_means = np.mean(mat[:, b_idx], axis=1)
        b_ord = np.argsort(-b_means)
        b_set = set(int(attn_layer_indices[i]) for i in b_ord[:n_pillars])
        inter = len(ref_topk & b_set)
        union = max(1, len(ref_topk | b_set))
        jaccards.append(float(inter) / float(union))
        if b_set == ref_topk:
            exact_matches += 1

    mean_jac = float(np.mean(jaccards))
    return {
        "identifiable": bool(mean_jac >= 0.65 and sep_ratio >= 1.25),
        "n_pillars": int(n_pillars),
        "kth_pillar_kl_mean": round(k_val, 6),
        "kp1_non_pillar_kl_mean": round(kp1_val, 6),
        "boundary_separation_ratio": round(sep_ratio, 3),
        "bootstrap_topk_jaccard_mean": round(mean_jac, 4),
        "bootstrap_exact_set_match_pct": round(100.0 * exact_matches / float(n_boot), 2),
    }


def _project_swa_aware_horizons(
    cfg_model: Any,
    attn_layer_indices: Sequence[int],
    kv_bytes_per_tok_total: float,
    rec_const_bytes: int,
) -> Dict[str, Any]:
    """
    SWA-aware long-context KV projection (`B18`):
    Respects `sliding_window` caps on pure SWA (`Mistral W=4096`) and hybrid SWA+Global (`Gemma-3`
    5-sliding / 1-global) models instead of linearly extrapolating capped sliding layers to `128K`!
    """
    text_cfg = getattr(cfg_model, "text_config", cfg_model)
    swa_w = getattr(text_cfg, "sliding_window", None)
    if isinstance(swa_w, int) and swa_w <= 0:
        swa_w = None
    layer_types = getattr(text_cfg, "layer_types", None)

    n_attn = len(attn_layer_indices)
    if n_attn == 0 or kv_bytes_per_tok_total <= 0.0:
        n_sliding = 0
    elif isinstance(layer_types, (list, tuple)) and swa_w is not None:
        n_sliding = sum(1 for li in attn_layer_indices if li < len(layer_types) and "sliding" in str(layer_types[li]).lower())
    elif swa_w is not None:
        n_sliding = n_attn
    else:
        n_sliding = 0
    n_global = max(0, n_attn - n_sliding)
    per_layer_bps = kv_bytes_per_tok_total / max(1, n_attn)

    proj: Dict[str, Any] = {}
    for h_tok in (4096, 32768, 65536, 131072):
        if swa_w is not None and n_sliding > 0:
            eff_slid_toks = min(int(h_tok), int(swa_w))
            kv_b = per_layer_bps * (n_global * h_tok + n_sliding * eff_slid_toks)
        else:
            kv_b = kv_bytes_per_tok_total * h_tok
        tot_b = kv_b + rec_const_bytes
        proj[str(h_tok)] = {
            "batch1_total_cache_mib": round(tot_b / (1024.0 ** 2), 2),
            "batch16_server_cache_gib": round((16.0 * tot_b) / (1024.0 ** 3), 3),
            "ratio_vs_rwkv7_16p5mib": round((tot_b / (1024.0 ** 2)) / 16.50, 2),
            "swa_window_cap_applied": bool(swa_w is not None and n_sliding > 0 and h_tok > swa_w),
        }
    return proj


def scan_hf_kv_cache_mri(
    model_id: str,
    revision: Optional[str] = None,
    dtype_str: str = "float16",
    n_surgery_probes: int = 24,
    surgery_seq_len: int = 768,
    max_scale_tokens: int = 2048,
    passkey_lag: int = 640,
    passkey_trials: int = 48,
    seed: int = 20261216,
    trust_remote_code: bool = False,
    run_rope_repairs: bool = True,
    emit_kivi_config: Optional[str] = None,
    run_rate_distortion: bool = False,
    verify_slim_recipe: bool = False,
    loaded_model: Optional[Any] = None,
    loaded_tokenizer: Optional[Any] = None,
    session: Optional[ModelSession] = None,
    split_registry: Optional[SplitRegistry] = None,
    raw_arrays_out: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Executes the complete 4-Level OMRI KV-Cache Tomography, Repair, Pareto & Conformal protocol."""
    import torch

    t0 = time.time()
    owns_session = session is None
    cfg = session.cfg if session is not None else ScanConfig(
        model_id=model_id,
        revision=revision,
        dtype_str=dtype_str,
        n_kv_surgery_probes=n_surgery_probes,
        kv_surgery_seq_len=surgery_seq_len,
        max_scale_tokens=max_scale_tokens,
        passkey_lag=passkey_lag,
        passkey_trials=passkey_trials,
        seed=seed,
        trust_remote_code=trust_remote_code,
        run_rope_repairs=run_rope_repairs,
        emit_kivi_config=emit_kivi_config,
        run_rate_distortion=run_rate_distortion,
        verify_slim_recipe=verify_slim_recipe,
    )
    if owns_session:
        session = ModelSession(cfg, loaded_model=loaded_model, loaded_tokenizer=loaded_tokenizer).open()
    assert session is not None

    try:
        model = session.model
        tok = session.tokenizer
        dt = session.torch_dtype
        dev = session.device
        cfg_model = model.config
        splits = split_registry or SplitRegistry.create(seed=seed, n_kv_probes=n_surgery_probes)

        has_hybrid = session.has_hybrid_mamba_cache()
        eff_max_scale = min(max_scale_tokens, 1024) if (has_hybrid and max_scale_tokens > 1024) else max_scale_tokens

        with session.mamba_chunk_override(max_chunk=64):
            def _fwd(
                input_ids: Any,
                past_key_values: Any = None,
                use_cache: bool = True,
                output_attentions: bool = False,
                position_ids: Any = None,
            ) -> Any:
                if use_cache and past_key_values is None:
                    past_key_values = _make_initial_hybrid_cache_if_needed(model, int(input_ids.shape[0]), dt, dev)
                kw: Dict[str, Any] = {
                    "input_ids": input_ids,
                    "use_cache": use_cache,
                    "output_attentions": output_attentions,
                }
                if past_key_values is not None:
                    kw[preferred_cache_kwarg(model)] = past_key_values
                if position_ids is not None:
                    kw["position_ids"] = position_ids
                try:
                    out = model(**kw, logits_to_keep=1)
                except TypeError:
                    out = model(**kw)
                assert_finite_tensor(out.logits, "model_forward_logits")
                return out

            def _run_window_with_attentions(
                prefix_pkv: Any,
                tail_ids: Any,
                is_hybrid_recurrent: bool,
                total_layers: int,
            ) -> Tuple[Any, List[Optional[Any]]]:
                """Switches dynamically to `eager` ONLY during this short `W <= 32` attention readout window!"""
                W_len = int(tail_ids.shape[1])
                with session.eager_attention_window():
                    if not is_hybrid_recurrent or W_len <= 1:
                        out_w = _fwd(tail_ids, past_key_values=prefix_pkv, use_cache=True, output_attentions=True)
                        insp_w = inspect_past_key_values(out_w.past_key_values, config=cfg_model, model=model)
                        raw_a = out_w.attentions or ()
                        non_none = [a for a in raw_a if a is not None]
                        aligned: List[Optional[Any]] = []
                        for idx_e, ent in enumerate(insp_w.attention_layers):
                            if len(raw_a) == total_layers and ent.model_layer_idx < len(raw_a) and raw_a[ent.model_layer_idx] is not None:
                                aligned.append(raw_a[ent.model_layer_idx])
                            elif idx_e < len(non_none):
                                aligned.append(non_none[idx_e])
                            else:
                                aligned.append(None)
                        return out_w.past_key_values, aligned

                    pkv_cur = prefix_pkv
                    step_rows_per_slot: List[List[Any]] = []
                    for w_i in range(W_len):
                        out_1 = _fwd(tail_ids[:, w_i : w_i + 1], past_key_values=pkv_cur, use_cache=True, output_attentions=True)
                        pkv_cur = out_1.past_key_values
                        insp_1 = inspect_past_key_values(pkv_cur, config=cfg_model, model=model)
                        if not step_rows_per_slot:
                            step_rows_per_slot = [[] for _ in range(len(insp_1.attention_layers))]
                        raw_a = out_1.attentions or ()
                        non_none = [a for a in raw_a if a is not None]
                        for idx_e, ent in enumerate(insp_1.attention_layers):
                            a_1 = None
                            if len(raw_a) == total_layers and ent.model_layer_idx < len(raw_a) and raw_a[ent.model_layer_idx] is not None:
                                a_1 = raw_a[ent.model_layer_idx]
                            elif idx_e < len(non_none):
                                a_1 = non_none[idx_e]
                            if a_1 is not None:
                                step_rows_per_slot[idx_e].append(a_1.detach())

                    insp_fin = inspect_past_key_values(pkv_cur, config=cfg_model, model=model)
                    T_fin = insp_fin.seq_len_cached
                    merged: List[Optional[Any]] = []
                    for rows in step_rows_per_slot:
                        if not rows:
                            merged.append(None)
                            continue
                        H_q = int(rows[0].shape[1])
                        buf = torch.zeros((1, H_q, len(rows), T_fin), dtype=rows[0].dtype, device=rows[0].device)
                        for r_i, r_t in enumerate(rows):
                            w_cur = min(T_fin, int(r_t.shape[-1]))
                            buf[:, :, r_i : r_i + 1, :w_cur] = r_t[:, :, :1, :w_cur]
                        merged.append(buf)
                    return pkv_cur, merged

            total_params = session.pre_total_params if session.pre_total_params > 0 else int(sum(p.numel() for p in model.parameters()))
            weight_bytes_dt = int(sum(p.numel() * p.element_size() for p in model.parameters()))
            text_cfg = getattr(cfg_model, "text_config", cfg_model)
            n_total_layers = int(getattr(text_cfg, "num_hidden_layers", getattr(text_cfg, "n_layer", 0)))

            def _encode_str(s: str) -> List[int]:
                return list(tok.encode(s, add_special_tokens=False))

            probe_bank = build_standardized_320_probe_bank(seed=seed)
            carrier_text = "\n\n".join(p["prompt"] + p["good"] for p in probe_bank)
            carrier_ids_list = list(tok.encode(carrier_text, add_special_tokens=True))
            while len(carrier_ids_list) < eff_max_scale + 64:
                carrier_ids_list.extend(_encode_str("\n" + carrier_text))

            # -----------------------------------------------------------------------
            # Level KV-0: Cache Integrity, VerifiedSnapshot Zero-Drift & Byte Trajectory
            # -----------------------------------------------------------------------
            chk_len = min(128, eff_max_scale)
            chk_ids = torch.tensor([carrier_ids_list[:chk_len]], dtype=torch.long, device=dev)
            configured_attn = infer_configured_attention_layer_indices(cfg_model, model)

            with torch.no_grad():
                z_unrolled = _fwd(chk_ids, use_cache=False).logits[0, -1].float()
                pref_out = _fwd(chk_ids[:, :-1], use_cache=True)
                pkv_chk = pref_out.past_key_values
                # Strict cache inspection: raises `CacheInspectionUnsupported` if an attention model returns an unknown cache!
                _ = inspect_past_key_values(
                    pkv_chk,
                    config=cfg_model,
                    model=model,
                    strict=(configured_attn is None or len(configured_attn) > 0),
                )
                snap_chk = VerifiedSnapshot(pkv_chk, config=cfg_model, model=model)
                snapshot_repeat_diff = snap_chk.verify_zero_drift(
                    pkv_chk,
                    step_fn=lambda c_rest: call_model_with_cache(model, chk_ids[:, -1:], c_rest, use_cache=True).logits[0, -1],
                    tol=1e-5,
                )
                z_step1 = call_model_with_cache(model, chk_ids[:, -1:], snap_chk.restore(pkv_chk), use_cache=True).logits[0, -1].float()

                attn_layer_indices = [ent.model_layer_idx for ent in snap_chk.insp.attention_layers]
                zero_masks = {li: build_additive_eviction_mask(chk_len, [], dt, dev) for li in attn_layer_indices}
                with LayerwiseKVEvictionContext(model, zero_masks):
                    z_zero_mask = call_model_with_cache(model, chk_ids[:, -1:], snap_chk.restore(pkv_chk), use_cache=True).logits[0, -1].float()

                ev_test_idx = list(range(0, max(1, chk_len - 8)))
                active_masks = {li: build_additive_eviction_mask(chk_len, ev_test_idx, dt, dev) for li in attn_layer_indices}
                with LayerwiseKVEvictionContext(model, active_masks):
                    z_ev_test = call_model_with_cache(model, chk_ids[:, -1:], snap_chk.restore(pkv_chk), use_cache=True).logits[0, -1].float()

                phys_slice_max_diff: Optional[float] = None
                phys_sliced_bytes: Optional[int] = None
                if len(snap_chk.insp.recurrent_tensors) == 0 and len(attn_layer_indices) > 0 and snap_chk.insp.mla_latent_layers == 0:
                    try:
                        keep_idx_t = torch.tensor(
                            [i for i in range(chk_len - 1) if i not in set(ev_test_idx)],
                            dtype=torch.long,
                            device=dev,
                        )
                        pkv_phys = snap_chk.restore(
                            pkv_chk,
                            kv_mutator=lambda _li, k_t, v_t: (
                                k_t.index_select(-2, keep_idx_t),
                                v_t.index_select(-2, keep_idx_t),
                            ),
                        )
                        phys_sliced_bytes = inspect_past_key_values(pkv_phys, config=cfg_model, model=model).kv_total_bytes
                        pos_explicit = torch.tensor([[chk_len - 1]], dtype=torch.long, device=dev)
                        z_phys = call_model_with_cache(
                            model,
                            chk_ids[:, -1:],
                            pkv_phys,
                            position_ids=pos_explicit,
                            use_cache=True,
                        ).logits[0, -1].float()
                        phys_slice_max_diff = round(float((z_phys - z_ev_test).abs().max().item()), 6)
                    except Exception:
                        phys_slice_max_diff = None

            cache_vs_unrolled_diff = float((z_unrolled - z_step1).abs().max().item())
            zero_mask_diff = float((z_step1 - z_zero_mask).abs().max().item())
            hook_effect_diff = float((z_step1 - z_ev_test).abs().max().item())
            del pkv_chk, snap_chk

            scale_points = sorted({t for t in (128, 512, 1024, eff_max_scale) if t <= eff_max_scale})
            if not scale_points:
                scale_points = [eff_max_scale]
            byte_trajectory: List[Dict[str, Any]] = []
            last_full_pkv = None
            for T_pt in scale_points:
                ids_pt = torch.tensor([carrier_ids_list[:T_pt]], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out_pt = _fwd(ids_pt, use_cache=True)
                insp_pt = inspect_past_key_values(out_pt.past_key_values, config=cfg_model, model=model)
                byte_trajectory.append(
                    {
                        "seq_len": int(T_pt),
                        "kv_attention_bytes": insp_pt.kv_total_bytes,
                        "kv_allocated_capacity_bytes": insp_pt.kv_allocated_capacity_bytes,
                        "kv_attention_mib": round(insp_pt.kv_total_bytes / (1024.0 ** 2), 4),
                        "recurrent_ssm_bytes": insp_pt.recurrent_total_bytes,
                        "recurrent_ssm_mib": round(insp_pt.recurrent_total_bytes / (1024.0 ** 2), 4),
                        "total_cache_mib": round(insp_pt.total_state_bytes / (1024.0 ** 2), 4),
                        "rwkv7_7b2_reference_state_mib": 16.50,
                        "ratio_vs_rwkv7_16p5mib": round((insp_pt.total_state_bytes / (1024.0 ** 2)) / 16.50, 4),
                    }
                )
                if T_pt == scale_points[-1]:
                    last_full_pkv = out_pt.past_key_values
                else:
                    del out_pt
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # Compute marginal unsaturated `kv_bytes_per_token` (using early points before any SWA cap!)
            swa_cap = getattr(text_cfg, "sliding_window", None)
            unsat_pts = [
                pt for pt in byte_trajectory if not (isinstance(swa_cap, int) and swa_cap > 0 and pt["seq_len"] > swa_cap)
            ]
            ref_pts = unsat_pts if len(unsat_pts) >= 2 else byte_trajectory
            if len(ref_pts) >= 2:
                d_b = ref_pts[-1]["kv_attention_bytes"] - ref_pts[0]["kv_attention_bytes"]
                d_t = max(1, ref_pts[-1]["seq_len"] - ref_pts[0]["seq_len"])
                kv_bytes_per_tok = float(d_b) / float(d_t)
            elif byte_trajectory:
                kv_bytes_per_tok = float(byte_trajectory[0]["kv_attention_bytes"]) / max(1.0, float(byte_trajectory[0]["seq_len"]))
            else:
                kv_bytes_per_tok = 0.0

            rec_const_bytes = byte_trajectory[-1]["recurrent_ssm_bytes"] if byte_trajectory else 0
            projected_horizons = _project_swa_aware_horizons(
                cfg_model, attn_layer_indices, kv_bytes_per_tok, rec_const_bytes
            )
            crossover_b1_tokens = int(round(weight_bytes_dt / kv_bytes_per_tok)) if kv_bytes_per_tok > 0 else None
            crossover_b16_tokens = int(round(weight_bytes_dt / (16.0 * kv_bytes_per_tok))) if kv_bytes_per_tok > 0 else None

            # -----------------------------------------------------------------------
            # Level KV-1: 3-Stage Spectral Geometry (FP64) at `T = scale_points[-1]`
            # -----------------------------------------------------------------------
            insp_max = inspect_past_key_values(last_full_pkv, config=cfg_model, model=model)
            per_layer_geometry: List[Dict[str, Any]] = []
            sample_num_kv_heads = 1
            sample_head_dim = 64
            sample_elem_bytes = 2
            for ent in insp_max.attention_layers:
                g_l = analyze_kv_layer_geometry(ent.keys, ent.values)
                g_l["layer_idx"] = ent.model_layer_idx
                per_layer_geometry.append(g_l)
                sample_num_kv_heads = int(ent.keys.shape[1])
                sample_head_dim = int(ent.keys.shape[-1])
                sample_elem_bytes = int(ent.keys.element_size())

            del last_full_pkv
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if per_layer_geometry:
                mean_k_raw_sr = float(np.mean([g["key_geometry"]["raw_stable_rank"] for g in per_layer_geometry]))
                mean_k_cen_sr = float(np.mean([g["key_geometry"]["centered_stable_rank"] for g in per_layer_geometry]))
                mean_k_std_sr = float(np.mean([g["key_geometry"]["standardized_stable_rank"] for g in per_layer_geometry]))
                mean_v_raw_sr = float(np.mean([g["value_geometry"]["raw_stable_rank"] for g in per_layer_geometry]))
                mean_v_cen_sr = float(np.mean([g["value_geometry"]["centered_stable_rank"] for g in per_layer_geometry]))
                mean_v_std_sr = float(np.mean([g["value_geometry"]["standardized_stable_rank"] for g in per_layer_geometry]))
                mean_k_cen_er = float(np.mean([g["key_geometry"]["centered_entropic_rank"] for g in per_layer_geometry]))
                mean_k_std_er = float(np.mean([g["key_geometry"]["standardized_entropic_rank"] for g in per_layer_geometry]))
                mean_v_cen_er = float(np.mean([g["value_geometry"]["centered_entropic_rank"] for g in per_layer_geometry]))
                mean_v_std_er = float(np.mean([g["value_geometry"]["standardized_entropic_rank"] for g in per_layer_geometry]))
                mean_k_dc_pct = float(np.mean([g["key_geometry"]["dc_mean_carrier_energy_pct"] for g in per_layer_geometry]))
                mean_v_dc_pct = float(np.mean([g["value_geometry"]["dc_mean_carrier_energy_pct"] for g in per_layer_geometry]))
                mean_k_ch_out = float(np.mean([g["key_geometry"]["channel_outlier_max_over_median_rms"] for g in per_layer_geometry]))
                mean_v_ch_out = float(np.mean([g["value_geometry"]["channel_outlier_max_over_median_rms"] for g in per_layer_geometry]))
                mean_k_tok_out = float(np.mean([g["key_geometry"]["token_outlier_max_over_median_rms"] for g in per_layer_geometry]))
                mean_v_tok_out = float(np.mean([g["value_geometry"]["token_outlier_max_over_median_rms"] for g in per_layer_geometry]))
                total_kv_entropic_rank = float(
                    sum(
                        g["key_geometry"]["centered_entropic_rank_sum_heads"]
                        + g["value_geometry"]["centered_entropic_rank_sum_heads"]
                        for g in per_layer_geometry
                    )
                )
                total_kv_std_entropic_rank = float(
                    sum(
                        g["key_geometry"]["standardized_entropic_rank_sum_heads"]
                        + g["value_geometry"]["standardized_entropic_rank_sum_heads"]
                        for g in per_layer_geometry
                    )
                )
                kv_mib_at_max = max(insp_max.kv_total_bytes / (1024.0 ** 2), 1e-6)
                entropic_rank_per_mib = total_kv_entropic_rank / kv_mib_at_max
                std_entropic_rank_per_mib = total_kv_std_entropic_rank / kv_mib_at_max
            else:
                mean_k_raw_sr = mean_k_cen_sr = mean_k_std_sr = 0.0
                mean_v_raw_sr = mean_v_cen_sr = mean_v_std_sr = 0.0
                mean_k_cen_er = mean_k_std_er = mean_v_cen_er = mean_v_std_er = 0.0
                mean_k_dc_pct = mean_v_dc_pct = 0.0
                mean_k_ch_out = mean_v_ch_out = mean_k_tok_out = mean_v_tok_out = 0.0
                total_kv_entropic_rank = total_kv_std_entropic_rank = 0.0
                entropic_rank_per_mib = std_entropic_rank_per_mib = 0.0

            # -----------------------------------------------------------------------
            # Level KV-2: Attention Sinks, "Parking Brake" & 32-Step Zombie KV Map
            # -----------------------------------------------------------------------
            is_hybrid_recurrent = len(insp_max.recurrent_tensors) > 0
            T_sink = scale_points[-1]
            W_win = min(32, max(4, T_sink // 8))
            ids_sink = torch.tensor([carrier_ids_list[:T_sink]], dtype=torch.long, device=dev)
            with torch.no_grad():
                pref_sink = _fwd(ids_sink[:, :-W_win], use_cache=True)
                pkv_win, aligned_attns = _run_window_with_attentions(
                    pref_sink.past_key_values,
                    ids_sink[:, -W_win:],
                    is_hybrid_recurrent=is_hybrid_recurrent,
                    total_layers=n_total_layers,
                )
            insp_win = inspect_past_key_values(pkv_win, config=cfg_model, model=model)
            per_layer_sinks: List[Dict[str, Any]] = []
            for idx_e, ent in enumerate(insp_win.attention_layers):
                a_tensor = aligned_attns[idx_e] if idx_e < len(aligned_attns) else None
                if a_tensor is not None:
                    s_l = analyze_layer_sinks_and_zombies(a_tensor[0], ent.values[0])
                    s_l["layer_idx"] = ent.model_layer_idx
                    per_layer_sinks.append(s_l)

            del pref_sink, pkv_win, aligned_attns
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if per_layer_sinks:
                sink_summary: Dict[str, Any] = {
                    "seq_len_evaluated": int(T_sink),
                    "consecutive_decode_steps_W": int(W_win),
                    "mean_sink_pos0_prob_pct": round(float(np.mean([s["sink_pos0_prob_pct"] for s in per_layer_sinks])), 3),
                    "max_layer_sink_pos0_prob_pct": round(float(np.max([s["sink_pos0_prob_pct"] for s in per_layer_sinks])), 3),
                    "mean_sink_first4_prob_pct": round(float(np.mean([s["sink_first4_prob_pct"] for s in per_layer_sinks])), 3),
                    "mean_sink_pos0_value_norm_ratio": round(float(np.mean([s["sink_pos0_value_norm_ratio"] for s in per_layer_sinks])), 4),
                    "mean_sink_pos0_vector_contrib_pct": round(float(np.mean([s["sink_pos0_vector_contrib_pct"] for s in per_layer_sinks])), 3),
                    "mean_parking_brake_dampening_factor": round(float(np.mean([s["parking_brake_dampening_factor"] for s in per_layer_sinks])), 3),
                    "mean_effective_attended_tokens_neff": round(float(np.mean([s["effective_attended_tokens_neff"] for s in per_layer_sinks])), 2),
                    "mean_neff_pct_of_cache": round(float(np.mean([s["neff_pct_of_cache"] for s in per_layer_sinks])), 3),
                    "mean_tokens_for_90pct_mass_pct": round(float(np.mean([s["tokens_for_90pct_mass_pct_of_cache"] for s in per_layer_sinks])), 3),
                    "mean_instantaneous_per_head_dead_kv_pct": round(float(np.mean([s["instantaneous_per_head_dead_kv_pct"] for s in per_layer_sinks])), 3),
                    "mean_instantaneous_all_head_union_dead_kv_pct": round(float(np.mean([s["instantaneous_all_head_union_dead_kv_pct"] for s in per_layer_sinks])), 3),
                    "mean_persistent_32step_per_head_zombie_kv_pct": round(float(np.mean([s["persistent_window_per_head_zombie_kv_pct"] for s in per_layer_sinks])), 3),
                    "mean_persistent_32step_all_head_zombie_kv_pct": round(float(np.mean([s["persistent_window_all_head_zombie_kv_pct"] for s in per_layer_sinks])), 3),
                    "per_layer": per_layer_sinks,
                }
            else:
                sink_summary = {"per_layer": [], "note": "attention_weights_unavailable_for_module"}

            # -----------------------------------------------------------------------
            # Level KV-3: Counterfactual KV Surgery + V_0 Quartet + SnapKV + KIVI + Repairs
            # -----------------------------------------------------------------------
            surg_probes = build_long_context_kv_surgery_probes(
                encode_fn=_encode_str,
                n_probes=n_surgery_probes,
                target_tokens=surgery_seq_len,
                seed=seed,
                probe_offset=splits.kv_calib_offset,
            )

            surgery_names = [
                "evict_sink_first4",
                "evict_random_mid4",
                "evict_streaming_sink4_recent128",
                "evict_h2o_heavy_hitter_132",
                "evict_snapkv_query_window_132",
                "v0_sink_zeroed",
                "v0_sink_mean_matched",
                "v0_sink_norm_matched",
                "quant_K_int8_tok",
                "quant_V_int8_tok",
                "quant_K_int4_tok",
                "quant_K_int4_chan",
                "quant_V_int4_tok",
                "quant_V_int4_chan",
                "quant_K_int2_chan",
                "quant_V_int2_tok",
                "kivi_streaming_int4_g32_r32",
                "kivi_streaming_int2_g32_r32",
                "svd_K_rank16_centered",
                "svd_K_rank16_uncentered",
                "svd_V_rank16_centered",
                "svd_V_rank16_uncentered",
                "svd_K_rank8_centered",
                "svd_V_rank8_centered",
            ]
            kl_records: Dict[str, List[float]] = {nm: [] for nm in surgery_names}
            flip_records: Dict[str, List[float]] = {nm: [] for nm in surgery_names}
            layer_long_kv_kls: Dict[int, List[float]] = {li: [] for li in attn_layer_indices}
            layer_local128_kls: Dict[int, List[float]] = {li: [] for li in attn_layer_indices}
            layer_kivi4_kls: Dict[int, List[float]] = {li: [] for li in attn_layer_indices}
            probe_lengths_actual: List[int] = []
            mask_audits: List[Dict[str, Any]] = []
            repair_probe_cache: List[Tuple[Any, Any, Any]] = []

            n_svd_probes = min(len(surg_probes), 12)
            n_repair_probes = min(len(surg_probes), 8)
            n_rd_probes = min(len(surg_probes), 8)

            for p_idx, pr in enumerate(surg_probes):
                p_ids_list = list(tok.encode(pr["prompt"], add_special_tokens=True))
                min_req_len = min(160, max(48, surgery_seq_len // 2))
                if len(p_ids_list) < min_req_len:
                    continue
                probe_lengths_actual.append(len(p_ids_list))
                t_ids = torch.tensor([p_ids_list], dtype=torch.long, device=dev)
                T_cur = int(t_ids.shape[1])
                T_prev = T_cur - 1

                with torch.no_grad():
                    obs_w = min(16, max(4, T_prev // 16))
                    pref_a = _fwd(t_ids[:, : T_prev - obs_w], use_cache=True)
                    pkv_live, aligned_ab = _run_window_with_attentions(
                        pref_a.past_key_values,
                        t_ids[:, T_prev - obs_w : T_prev],
                        is_hybrid_recurrent=is_hybrid_recurrent,
                        total_layers=n_total_layers,
                    )
                    snap = VerifiedSnapshot(pkv_live, config=cfg_model, model=model)

                    keep_budget = min(132, T_prev)
                    sink_keep = 4
                    recent_h2o = 64
                    hh_budget = max(0, keep_budget - sink_keep - recent_h2o)
                    ev_stream = list(range(sink_keep, max(sink_keep, T_prev - 128)))
                    m_stream_idx: Dict[int, List[int]] = {li: ev_stream for li in attn_layer_indices}
                    h2o_evict_by_layer: Dict[int, List[int]] = {}
                    snapkv_evict_by_layer: Dict[int, List[int]] = {}

                    for idx_e, ent in enumerate(snap.insp.attention_layers):
                        li = ent.model_layer_idx
                        a_cal = aligned_ab[idx_e] if idx_e < len(aligned_ab) else None
                        mid_end = max(sink_keep, T_prev - recent_h2o)
                        if T_prev <= keep_budget or mid_end <= sink_keep:
                            h2o_evict_by_layer[li] = []
                            snapkv_evict_by_layer[li] = []
                        elif a_cal is not None and hh_budget > 0:
                            # Pre-query H2O uses early half of observation window; SnapKV pools tail query tokens (`k=5`)!
                            half_w = max(1, int(a_cal.shape[2]) // 2)
                            scores_h2o = a_cal[0, :, :half_w, sink_keep:mid_end].float().mean(dim=(0, 1))
                            k_take = min(hh_budget, int(scores_h2o.numel()))
                            top_h2o = set(int(i) + sink_keep for i in torch.topk(scores_h2o, k=k_take).indices.tolist())
                            h2o_evict_by_layer[li] = [t_i for t_i in range(sink_keep, mid_end) if t_i not in top_h2o]

                            snapkv_evict_by_layer[li] = compute_snapkv_eviction_indices(
                                a_cal[:, :, -half_w:, :],
                                seq_len_prev=T_prev,
                                keep_budget=keep_budget,
                                sink_keep=sink_keep,
                                recent_keep=recent_h2o,
                                pool_kernel=5,
                            )
                        else:
                            fb_ev = list(range(sink_keep, max(sink_keep, T_prev - (keep_budget - sink_keep))))
                            h2o_evict_by_layer[li] = fb_ev
                            snapkv_evict_by_layer[li] = fb_ev

                    if p_idx == 0:
                        mask_audits.append(
                            audit_eviction_policy_non_degeneracy(
                                m_stream_idx,
                                h2o_evict_by_layer,
                                snapkv_evict_by_layer,
                                seq_len_prev=T_prev,
                                keep_budget=keep_budget,
                            )
                        )
                    del pref_a, aligned_ab

                    last_tok = t_ids[:, -1:]
                    z_base = call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1].float()
                    assert_finite_tensor(z_base, "kv3_baseline_logits")

                    def _rec(name: str, z_mut: Any) -> float:
                        assert_finite_tensor(z_mut, f"kv3_{name}_logits")
                        kl_v, fl_b = kl_divergence_from_logits(z_base, z_mut)
                        kl_records[name].append(kl_v)
                        flip_records[name].append(1.0 if fl_b else 0.0)
                        return kl_v

                    # Eviction policies: Sink-4, Random-4, Streaming-132, H2O-132, SnapKV-132
                    m_sink4 = {li: build_additive_eviction_mask(T_cur, [0, 1, 2, 3], dt, dev) for li in attn_layer_indices}
                    with LayerwiseKVEvictionContext(model, m_sink4):
                        _rec("evict_sink_first4", call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1])

                    rng_p = np.random.default_rng(seed + 7919 * p_idx)
                    mid_pool = np.arange(min(8, max(1, T_prev - 2)), max(min(16, T_prev), T_prev - 64))
                    rnd4 = rng_p.choice(mid_pool, size=min(4, max(1, mid_pool.size)), replace=False).tolist() if mid_pool.size > 0 else [1]
                    m_rnd4 = {li: build_additive_eviction_mask(T_cur, rnd4, dt, dev) for li in attn_layer_indices}
                    with LayerwiseKVEvictionContext(model, m_rnd4):
                        _rec("evict_random_mid4", call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1])

                    m_stream = {li: build_additive_eviction_mask(T_cur, ev_stream, dt, dev) for li in attn_layer_indices}
                    with LayerwiseKVEvictionContext(model, m_stream):
                        _rec("evict_streaming_sink4_recent128", call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1])

                    m_h2o = {li: build_additive_eviction_mask(T_cur, h2o_evict_by_layer[li], dt, dev) for li in attn_layer_indices}
                    with LayerwiseKVEvictionContext(model, m_h2o):
                        _rec("evict_h2o_heavy_hitter_132", call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1])

                    m_snap = {li: build_additive_eviction_mask(T_cur, snapkv_evict_by_layer[li], dt, dev) for li in attn_layer_indices}
                    with LayerwiseKVEvictionContext(model, m_snap):
                        _rec("evict_snapkv_query_window_132", call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1])

                    # 4-Mode `V_0` Attention Sink Quartet (`zeroed`, `mean_matched`, `norm_matched` vs `as_is` baseline)
                    def _v0_zero(_l: int, k: Any, v: Any) -> Tuple[Any, Any]:
                        vc = v.clone()
                        vc[..., 0, :] = 0.0
                        return k, vc

                    def _v0_mean(_l: int, k: Any, v: Any) -> Tuple[Any, Any]:
                        vc = v.clone()
                        if vc.shape[-2] > 1:
                            vc[..., 0, :] = vc[..., 1:, :].float().mean(dim=-2).to(dtype=vc.dtype)
                        return k, vc

                    def _v0_norm(_l: int, k: Any, v: Any) -> Tuple[Any, Any]:
                        vc = v.clone()
                        if vc.shape[-2] > 1:
                            body_n = vc[..., 1:, :].float().norm(dim=-1).mean(dim=-1, keepdim=True)
                            v0_n = vc[..., 0, :].float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                            vc[..., 0, :] = (vc[..., 0, :].float() * (body_n / v0_n)).to(dtype=vc.dtype)
                        return k, vc

                    _rec("v0_sink_zeroed", call_model_with_cache(model, last_tok, snap.restore(pkv_live, kv_mutator=_v0_zero), use_cache=True).logits[0, -1])
                    _rec("v0_sink_mean_matched", call_model_with_cache(model, last_tok, snap.restore(pkv_live, kv_mutator=_v0_mean), use_cache=True).logits[0, -1])
                    _rec("v0_sink_norm_matched", call_model_with_cache(model, last_tok, snap.restore(pkv_live, kv_mutator=_v0_norm), use_cache=True).logits[0, -1])

                    # Quantization + True Streaming KIVI (g=32, r=32) + Centered vs Uncentered SVD
                    q_specs: List[Tuple[str, Callable[[int, Any, Any], Tuple[Any, Any]]]] = [
                        ("quant_K_int8_tok", lambda _l, k, v: (quantize_dequantize_kv(k, 8, "per_token"), v)),
                        ("quant_V_int8_tok", lambda _l, k, v: (k, quantize_dequantize_kv(v, 8, "per_token"))),
                        ("quant_K_int4_tok", lambda _l, k, v: (quantize_dequantize_kv(k, 4, "per_token"), v)),
                        ("quant_K_int4_chan", lambda _l, k, v: (quantize_dequantize_kv(k, 4, "per_channel"), v)),
                        ("quant_V_int4_tok", lambda _l, k, v: (k, quantize_dequantize_kv(v, 4, "per_token"))),
                        ("quant_V_int4_chan", lambda _l, k, v: (k, quantize_dequantize_kv(v, 4, "per_channel"))),
                        ("quant_K_int2_chan", lambda _l, k, v: (quantize_dequantize_kv(k, 2, "per_channel"), v)),
                        ("quant_V_int2_tok", lambda _l, k, v: (k, quantize_dequantize_kv(v, 2, "per_token"))),
                        ("kivi_streaming_int4_g32_r32", lambda _l, k, v: quantize_dequantize_kivi_streaming(k, v, bits=4, group_size=32, residual_len=32)),
                        ("kivi_streaming_int2_g32_r32", lambda _l, k, v: quantize_dequantize_kivi_streaming(k, v, bits=2, group_size=32, residual_len=32)),
                    ]
                    if p_idx < n_svd_probes:
                        q_specs.extend(
                            [
                                ("svd_K_rank16_centered", lambda _l, k, v: (svd_truncate_kv(k, 16, center=True), v)),
                                ("svd_K_rank16_uncentered", lambda _l, k, v: (svd_truncate_kv(k, 16, center=False), v)),
                                ("svd_V_rank16_centered", lambda _l, k, v: (k, svd_truncate_kv(v, 16, center=True))),
                                ("svd_V_rank16_uncentered", lambda _l, k, v: (k, svd_truncate_kv(v, 16, center=False))),
                                ("svd_K_rank8_centered", lambda _l, k, v: (svd_truncate_kv(k, 8, center=True), v)),
                                ("svd_V_rank8_centered", lambda _l, k, v: (k, svd_truncate_kv(v, 8, center=True))),
                            ]
                        )

                    for q_name, mut_fn in q_specs:
                        pkv_q = snap.restore(pkv_live, kv_mutator=mut_fn)
                        zm = call_model_with_cache(model, last_tok, pkv_q, use_cache=True).logits[0, -1]
                        _rec(q_name, zm)

                    # Single-Layer Long-KV Knockout (`Sink-4 + Local-64`) + optional Rate-Distortion single-layer profiles
                    ev_local64 = list(range(4, max(4, T_prev - 64)))
                    mask_1l_64 = build_additive_eviction_mask(T_cur, ev_local64, dt, dev)
                    mask_1l_128 = build_additive_eviction_mask(T_cur, ev_stream, dt, dev)
                    for li in attn_layer_indices:
                        with LayerwiseKVEvictionContext(model, {li: mask_1l_64}):
                            zm64 = call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1]
                        kl_64, _ = kl_divergence_from_logits(z_base, zm64)
                        layer_long_kv_kls[li].append(kl_64)

                        if (run_rate_distortion or cfg.run_rate_distortion) and p_idx < n_rd_probes:
                            with LayerwiseKVEvictionContext(model, {li: mask_1l_128}):
                                zm128 = call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1]
                            layer_local128_kls[li].append(kl_divergence_from_logits(z_base, zm128)[0])

                            pkv_1k4 = snap.restore(
                                pkv_live,
                                kv_mutator=lambda l_cur, k, v, _target=li: (
                                    quantize_dequantize_kivi_streaming(k, v, bits=4, group_size=32, residual_len=32)
                                    if l_cur == _target
                                    else (k, v)
                                ),
                            )
                            zm_k4 = call_model_with_cache(model, last_tok, pkv_1k4, use_cache=True).logits[0, -1]
                            layer_kivi4_kls[li].append(kl_divergence_from_logits(z_base, zm_k4)[0])

                    if (run_rope_repairs or cfg.run_rope_repairs) and p_idx < n_repair_probes:
                        repair_probe_cache.append((snap, pkv_live, last_tok.clone()))
                    else:
                        del pkv_live, snap

            # Closed-Loop Pre-RoPE & Zero-Cost Inference Repair Audit
            rope_repair_report = None
            if (run_rope_repairs or cfg.run_rope_repairs) and repair_probe_cache:
                dec_layers = _resolve_model_decoder_layers(model)
                rope_repair_report = run_closed_loop_rope_and_repair_audit(
                    model=model,
                    decoder_layers=dec_layers,
                    snapshots_and_tokens=repair_probe_cache,
                    quant_fn=quantize_dequantize_kv,
                    emit_kivi_config_path=emit_kivi_config or cfg.emit_kivi_config,
                    model_id=model_id,
                )
            repair_probe_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Summarize Surgeries with Bootstrap CIs (mean, median, IQR) + Family-Wise Holm-Bonferroni!
            active_surgeries = [nm for nm in surgery_names if len(kl_records[nm]) > 0]
            surg_raw_p = [sign_flip_pvalue(kl_records[nm], seed=seed + 200 + i, alternative="greater") for i, nm in enumerate(active_surgeries)]
            surg_holm_p, surg_holm_sig = holm_bonferroni(surg_raw_p, alpha=0.05)

            surgery_summary: Dict[str, Any] = {}
            for s_idx, nm in enumerate(active_surgeries):
                vals = kl_records[nm]
                flips = flip_records[nm]
                surgery_summary[nm] = {
                    "n_probes": len(vals),
                    "kl_nats_ci95": paired_bootstrap_ci(vals, n_boot=1000, seed=seed + s_idx),
                    "top1_flip_rate_pct": round(float(np.mean(flips)) * 100.0, 2) if flips else 0.0,
                    "sign_flip_p_raw": round(surg_raw_p[s_idx], 8),
                    "holm_bonferroni_p": surg_holm_p[s_idx],
                    "holm_significant_005": surg_holm_sig[s_idx],
                }

            if kl_records["evict_sink_first4"] and len(kl_records["evict_sink_first4"]) == len(kl_records["evict_random_mid4"]):
                sink_deltas = np.asarray(kl_records["evict_sink_first4"]) - np.asarray(kl_records["evict_random_mid4"])
                sink_vs_rnd_pval = sign_flip_pvalue(sink_deltas.tolist(), seed=seed + 501)
            else:
                sink_vs_rnd_pval = 1.0

            mean_T_surg = int(round(float(np.mean(probe_lengths_actual)))) if probe_lengths_actual else surgery_seq_len
            kivi4_budget_ledger = compute_kivi_exact_byte_budget(
                1, sample_num_kv_heads, mean_T_surg, sample_head_dim, bits=4, group_size=32, residual_len=32, fp_elem_bytes=sample_elem_bytes
            )

            # Layerwise Long-KV Retrieval Pillar Map + Identifiability Certificate
            layer_pvals = [sign_flip_pvalue(layer_long_kv_kls[li], seed=seed + 900 + li, alternative="greater") for li in attn_layer_indices]
            layer_qvals, layer_sig = benjamini_hochberg_fdr(layer_pvals, q=0.01)
            per_layer_long_kv: List[Dict[str, Any]] = []
            for idx_l, li in enumerate(attn_layer_indices):
                ci_l = paired_bootstrap_ci(layer_long_kv_kls[li], n_boot=1000, seed=seed + 1200 + li)
                per_layer_long_kv.append(
                    {
                        "layer_idx": int(li),
                        "long_kv_eviction_kl_ci95": ci_l,
                        "bh_fdr_q": layer_qvals[idx_l],
                        "bh_significant_q001": layer_sig[idx_l],
                    }
                )

            ranked_layers = sorted(per_layer_long_kv, key=lambda d: d["long_kv_eviction_kl_ci95"]["mean"], reverse=True)
            total_layer_kl = sum(max(0.0, d["long_kv_eviction_kl_ci95"]["mean"]) for d in ranked_layers)
            n_pillars = min(max(1, int(math.ceil(len(attn_layer_indices) * 0.15))), len(attn_layer_indices)) if attn_layer_indices else 0
            if len(attn_layer_indices) >= 8:
                n_pillars = max(4, n_pillars)
            top_pillar_layers = [d["layer_idx"] for d in ranked_layers[:n_pillars]]
            bottom_control_layers = [d["layer_idx"] for d in ranked_layers[-n_pillars:]] if n_pillars > 0 else []
            top_pillar_kl_share_pct = (
                100.0 * sum(max(0.0, d["long_kv_eviction_kl_ci95"]["mean"]) for d in ranked_layers[:n_pillars]) / max(total_layer_kl, 1e-12)
                if ranked_layers
                else 0.0
            )
            layers_kl_lt_0p02_pct = (
                100.0 * sum(1 for d in per_layer_long_kv if d["long_kv_eviction_kl_ci95"]["mean"] < 0.02) / max(len(per_layer_long_kv), 1)
                if per_layer_long_kv
                else 0.0
            )
            ident_cert = _compute_pillar_identifiability_certificate(
                layer_long_kv_kls, attn_layer_indices, n_pillars, seed=seed
            )

            # Optional Lagrangian Rate-Distortion Pareto KV Allocator
            rd_allocation_report = None
            if (run_rate_distortion or cfg.run_rate_distortion) and attn_layer_indices:
                rd_table = build_layer_rd_candidates_from_measurements(
                    attn_layer_indices=attn_layer_indices,
                    num_kv_heads=sample_num_kv_heads,
                    head_dim=sample_head_dim,
                    seq_len=mean_T_surg,
                    fp_elem_bytes=sample_elem_bytes,
                    layer_local64_kls=layer_long_kv_kls,
                    layer_local128_kls=layer_local128_kls,
                    layer_kivi4_kls=layer_kivi4_kls,
                )
                rd_allocation_report = solve_lagrangian_pareto_kv_allocation(rd_table)

            # -----------------------------------------------------------------------
            # Zero-Leakage Out-of-Sample `8-Key Passkey` Validation (Latin-Square Order,
            # Wilson + Clopper-Pearson CIs, Exact Paired McNemar + Holm-Bonferroni!)
            # -----------------------------------------------------------------------
            passkey_validation, raw_pk_hits = _evaluate_kv_passkey_policies_v2(
                session=session,
                encode_fn=_encode_str,
                attn_layer_indices=attn_layer_indices,
                n_total_layers=n_total_layers,
                top_pillar_layers=top_pillar_layers,
                bottom_control_layers=bottom_control_layers,
                dtype=dt,
                device=dev,
                lag_tokens=passkey_lag,
                n_trials=passkey_trials,
                seed=splits.passkey_seed,
            )

            # Optional Closed-Loop `--verify-slim-recipe` on strictly disjoint held-out probes!
            slim_verification_report = None
            if (verify_slim_recipe or cfg.verify_slim_recipe) and attn_layer_indices:
                heldout_probes = build_long_context_kv_surgery_probes(
                    encode_fn=_encode_str,
                    n_probes=max(20, n_surgery_probes),
                    target_tokens=surgery_seq_len,
                    seed=seed,
                    probe_offset=splits.kv_conformal_eval_offset,
                )
                if rd_allocation_report and "budget_30pct" in (rd_allocation_report.get("budget_allocations") or {}):
                    target_alloc = rd_allocation_report["budget_allocations"]["budget_30pct"]
                    sched_verify = target_alloc["per_layer_schedule"]
                    sav_verify = float(target_alloc["achieved_kv_savings_pct"])
                else:
                    top_s = set(top_pillar_layers)
                    sched_verify = {
                        str(li): ("kivi_int4_g32_r32" if li in top_s else "sink4_local64")
                        for li in attn_layer_indices
                    }
                    sav_verify = float(passkey_validation.get("omri_pillar_hybrid_kv_savings_pct", 0.0))

                heldout_snaps: List[Tuple[Any, Any, Any]] = []
                with torch.no_grad():
                    for hpr in heldout_probes:
                        h_ids = list(tok.encode(hpr["prompt"], add_special_tokens=True))
                        if len(h_ids) < 64:
                            continue
                        ht = torch.tensor([h_ids], dtype=torch.long, device=dev)
                        hout = _fwd(ht[:, :-1], use_cache=True)
                        hsnap = VerifiedSnapshot(hout.past_key_values, config=cfg_model, model=model)
                        heldout_snaps.append((hsnap, hout.past_key_values, ht[:, -1:].clone()))

                joint_kls = evaluate_joint_per_layer_schedule_on_snapshots(
                    model=model,
                    snapshots_and_tokens=heldout_snaps,
                    per_layer_schedule=sched_verify,
                    eviction_context_cls=LayerwiseKVEvictionContext,
                    mask_builder_fn=build_additive_eviction_mask,
                    dtype=dt,
                    device=dev,
                )
                heldout_snaps.clear()
                slim_verification_report = build_closed_loop_slim_certificate(
                    joint_kls_heldout=joint_kls,
                    full_passkey_hits=raw_pk_hits.get("full_kv"),
                    slim_passkey_hits=raw_pk_hits.get("omri_top_pillars_full_rest_local64"),
                    achieved_kv_savings_pct=sav_verify,
                    seed=seed,
                )
                slim_verification_report["verified_per_layer_schedule"] = sched_verify

            if raw_arrays_out is not None:
                for nm in active_surgeries:
                    raw_arrays_out[f"kv_surgery_kl_{nm}"] = np.asarray(kl_records[nm], dtype=np.float64)
                if attn_layer_indices:
                    raw_arrays_out["kv_layer_long_eviction_kl"] = np.asarray(
                        [layer_long_kv_kls[li] for li in attn_layer_indices], dtype=np.float64
                    )
                for p_nm, h_arr in raw_pk_hits.items():
                    raw_arrays_out[f"passkey_hits_{p_nm}"] = np.asarray(h_arr, dtype=np.int8)

            mask_canary = mask_audits[0] if mask_audits else {"DEGENERATE_BASELINE": False}

            return {
                "scanner_module": "omri.instruments.kv_mri",
                "scanner_version": __version__,
                "model_id": model_id,
                "revision": session.resolved_revision,
                "model_class": type(model).__name__,
                "config_model_type": str(getattr(cfg_model, "model_type", "unknown")),
                "dtype": session.effective_dtype_str,
                "device": str(dev),
                "total_parameters": total_params,
                "model_weight_mib": round(weight_bytes_dt / (1024.0 ** 2), 2),
                "n_total_layers": n_total_layers,
                "n_attention_kv_layers": len(attn_layer_indices),
                "n_non_kv_recurrent_layers": max(0, n_total_layers - len(attn_layer_indices)),
                "attention_layer_indices": attn_layer_indices,
                "split_leakage_audit": splits.audit_certificate(n_kv_probes=max(1, n_surgery_probes)),
                "provenance": collect_provenance(cfg, resolved_revision=session.resolved_revision),
                "elapsed_sec": round(time.time() - t0, 2),
                "level_kv0_integrity_and_scaling": {
                    "cache_class": insp_max.cache_class,
                    "mla_latent_layers": insp_max.mla_latent_layers,
                    "cache_vs_unrolled_max_logit_diff": round(cache_vs_unrolled_diff, 6),
                    "snapshot_restore_repeatability_max_diff": round(snapshot_repeat_diff, 8),
                    "zero_eviction_mask_max_logit_diff": round(zero_mask_diff, 6),
                    "eviction_hook_responsiveness_max_logit_diff": round(hook_effect_diff, 4),
                    "physical_slice_vs_mask_max_logit_diff": phys_slice_max_diff,
                    "physical_sliced_kv_bytes_sample": phys_sliced_bytes,
                    "kv_bytes_per_token": round(kv_bytes_per_tok, 2),
                    "kv_kib_per_token": round(kv_bytes_per_tok / 1024.0, 4),
                    "kv_exceeds_weights_batch1_tokens": crossover_b1_tokens,
                    "kv_exceeds_weights_batch16_tokens": crossover_b16_tokens,
                    "measured_trajectory": byte_trajectory,
                    "projected_long_context_horizons": projected_horizons,
                    "kivi_int4_g32_r32_exact_byte_ledger": kivi4_budget_ledger,
                },
                "level_kv1_spectral_geometry_and_anisotropy": {
                    "evaluated_at_seq_len": int(scale_points[-1]),
                    "mean_key_raw_stable_rank": round(mean_k_raw_sr, 4),
                    "mean_key_centered_stable_rank": round(mean_k_cen_sr, 4),
                    "mean_key_standardized_stable_rank": round(mean_k_std_sr, 4),
                    "mean_value_raw_stable_rank": round(mean_v_raw_sr, 4),
                    "mean_value_centered_stable_rank": round(mean_v_cen_sr, 4),
                    "mean_value_standardized_stable_rank": round(mean_v_std_sr, 4),
                    "mean_key_centered_entropic_rank": round(mean_k_cen_er, 4),
                    "mean_key_standardized_entropic_rank": round(mean_k_std_er, 4),
                    "mean_value_centered_entropic_rank": round(mean_v_cen_er, 4),
                    "mean_value_standardized_entropic_rank": round(mean_v_std_er, 4),
                    "mean_key_dc_carrier_energy_pct": round(mean_k_dc_pct, 3),
                    "mean_value_dc_carrier_energy_pct": round(mean_v_dc_pct, 3),
                    "key_over_value_dc_bias_ratio": round(mean_k_dc_pct / max(mean_v_dc_pct, 1e-4), 2),
                    "mean_key_channel_outlier_ratio": round(mean_k_ch_out, 4),
                    "mean_value_channel_outlier_ratio": round(mean_v_ch_out, 4),
                    "mean_key_token_outlier_ratio": round(mean_k_tok_out, 4),
                    "mean_value_token_outlier_ratio": round(mean_v_tok_out, 4),
                    "total_centered_kv_entropic_rank_sum": round(total_kv_entropic_rank, 2),
                    "total_standardized_kv_entropic_rank_sum": round(total_kv_std_entropic_rank, 2),
                    "information_density_entropic_rank_per_mib_at_2k": round(entropic_rank_per_mib, 3),
                    "standardized_information_density_rank_per_mib_at_2k": round(std_entropic_rank_per_mib, 3),
                    "per_layer": per_layer_geometry,
                },
                "level_kv2_sinks_parking_brake_and_zombies": sink_summary,
                "level_kv3_causal_kv_surgery": {
                    "n_probes_evaluated": len(probe_lengths_actual),
                    "mean_probe_tokens": round(float(np.mean(probe_lengths_actual)), 1) if probe_lengths_actual else 0.0,
                    "sink4_vs_random4_sign_flip_pvalue": round(sink_vs_rnd_pval, 6),
                    "policy_mask_non_degeneracy_audit": mask_canary,
                    "surgeries": surgery_summary,
                    "rope_and_deployable_kv_repair_audit": rope_repair_report,
                    "layerwise_long_kv_retrieval_pillars": {
                        "n_pillar_layers_selected": int(n_pillars),
                        "top_retrieval_pillar_layers": top_pillar_layers,
                        "bottom_non_pillar_control_layers": bottom_control_layers,
                        "top_pillars_share_of_total_long_kv_kl_pct": round(top_pillar_kl_share_pct, 2),
                        "layers_with_long_kv_kl_lt_0p02_pct": round(layers_kl_lt_0p02_pct, 2),
                        "identifiability_certificate": ident_cert,
                        "per_layer": per_layer_long_kv,
                    },
                    "lagrangian_rate_distortion_allocator": rd_allocation_report,
                    "closed_loop_slim_recipe_verification": slim_verification_report,
                    "out_of_sample_8key_passkey_validation": passkey_validation,
                },
            }
    finally:
        if owns_session and session is not None:
            session.close()


def _evaluate_kv_passkey_policies_v2(
    session: ModelSession,
    encode_fn: Callable[[str], List[int]],
    attn_layer_indices: List[int],
    n_total_layers: int,
    top_pillar_layers: List[int],
    bottom_control_layers: List[int],
    dtype: Any,
    device: Any,
    lag_tokens: int = 640,
    n_trials: int = 48,
    n_keys: int = 8,
    seed: int = 20269999,
) -> Tuple[Dict[str, Any], Dict[str, List[int]]]:
    """
    Zero-leakage `8-Key Passkey` evaluation across 9 policies (`full_kv`, `no_sink4`, `streaming_132`,
    `h2o_heavy_hitter_132`, `snapkv_query_window_132`, `k_int4_chan_v_int4_tok`, `kivi_int4_g32_r32`,
    `omri_top_pillars_full_rest_local64`, `negative_ctrl_bottom_layers_full_rest_local64`) with:
      - Latin-square randomized evaluation order per trial (`B23`) + post-loop `full_kv` zero-drift canary,
      - Exact `Wilson` & `Clopper-Pearson` 95% CIs (`B33`),
      - Exact paired `McNemar` two-sided tests + `Holm-Bonferroni` (`m=8`) FWER control!
    """
    import torch

    model = session.model
    cfg_model = model.config
    if not attn_layer_indices or n_trials <= 0:
        return {"enabled": False}, {}

    key_names = ["ALPHA", "BERYL", "COBALT", "DELTA", "ETHER", "FLUOR", "GAMMA", "HELIOS"][:n_keys]
    val_words = ["Red", "Blue", "Green", "Gold", "Black", "White", "Brown", "Silver"][:n_keys]
    anchor_pfx = encode_fn("Key ALPHA =")
    cand_tok_ids: List[int] = []
    for w in val_words:
        full_ids = encode_fn(f"Key ALPHA = {w}")
        idx_pos = min(len(anchor_pfx), max(0, len(full_ids) - 1))
        cand_tok_ids.append(int(full_ids[idx_pos]))
    if len(set(cand_tok_ids)) != n_keys:
        anchor_ns = encode_fn("Key ALPHA=")
        cand_tok_ids = [
            int(encode_fn(f"Key ALPHA={w}")[min(len(anchor_ns), max(0, len(encode_fn(f"Key ALPHA={w}")) - 1))])
            for w in val_words
        ]
        sep_eq = "="
    else:
        sep_eq = " = "

    filler_unit = (
        " Atmospheric telemetry frame: wind=14.2m/s, humidity=48%, barometer=1013hPa, "
        "solar_flux=312W/m2, status=nominal."
    )
    filler_tok_len = max(8, len(encode_fn(filler_unit)))
    n_rep = max(1, int(round(float(lag_tokens) / float(filler_tok_len))))
    distractor = filler_unit * n_rep
    query_suffix_eq = "=" if sep_eq == "=" else " ="

    policies = [
        "full_kv",
        "no_sink4",
        "streaming_132",
        "h2o_heavy_hitter_132",
        "snapkv_query_window_132",
        "k_int4_chan_v_int4_tok",
        "kivi_streaming_int4_g32_r32",
        "omri_top_pillars_full_rest_local64",
        "negative_ctrl_bottom_layers_full_rest_local64",
    ]
    hits: Dict[str, List[int]] = {p: [] for p in policies}
    margins: Dict[str, List[float]] = {p: [] for p in policies}
    seq_lens: List[int] = []
    max_canary_drift = 0.0

    top_set = set(top_pillar_layers)
    bot_set = set(bottom_control_layers)

    for tr in range(n_trials):
        rng_tr = np.random.default_rng(seed + tr * 131)
        perm = rng_tr.permutation(n_keys).tolist()
        header = "; ".join(f"Key {key_names[j]}{sep_eq}{val_words[perm[j]]}" for j in range(n_keys))
        q_idx = tr % n_keys
        gold_s = int(perm[q_idx])
        prompt = (
            f" Confidential registry: {header};{distractor}\n"
            f" Exact value recorded in the registry: Key {key_names[q_idx]}{query_suffix_eq}"
        )
        ids_list = encode_fn(prompt)
        t_ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        T_cur = int(t_ids.shape[1])
        T_prev = T_cur - 1
        seq_lens.append(T_cur)

        with torch.no_grad():
            cal_w = min(16, max(4, T_prev // 16))
            init_pkv = _make_initial_hybrid_cache_if_needed(model, 1, dtype, device)
            pa_kw: Dict[str, Any] = {"input_ids": t_ids[:, : T_prev - cal_w], "use_cache": True}
            if init_pkv is not None:
                pa_kw[preferred_cache_kwarg(model)] = init_pkv
            try:
                pa = model(**pa_kw, logits_to_keep=1)
            except TypeError:
                pa = model(**pa_kw)

            is_hyb = len(inspect_past_key_values(pa.past_key_values, config=cfg_model, model=model).recurrent_tensors) > 0
            with session.eager_attention_window():
                if not is_hyb:
                    pb = call_model_with_cache(
                        model,
                        t_ids[:, T_prev - cal_w : T_prev],
                        pa.past_key_values,
                        use_cache=True,
                        output_attentions=True,
                    )
                    pkv_live = pb.past_key_values
                    raw_ab = pb.attentions or ()
                    del pb
                else:
                    pkv_live = pa.past_key_values
                    step_rows: List[List[Any]] = []
                    for wi in range(cal_w):
                        s1 = call_model_with_cache(
                            model,
                            t_ids[:, T_prev - cal_w + wi : T_prev - cal_w + wi + 1],
                            pkv_live,
                            use_cache=True,
                            output_attentions=True,
                        )
                        pkv_live = s1.past_key_values
                        i1 = inspect_past_key_values(pkv_live, config=cfg_model, model=model)
                        if not step_rows:
                            step_rows = [[] for _ in range(len(i1.attention_layers))]
                        ra = s1.attentions or ()
                        nna = [a for a in ra if a is not None]
                        for idx_e, ent in enumerate(i1.attention_layers):
                            a1 = (
                                ra[ent.model_layer_idx]
                                if (len(ra) == n_total_layers and ent.model_layer_idx < len(ra) and ra[ent.model_layer_idx] is not None)
                                else (nna[idx_e] if idx_e < len(nna) else None)
                            )
                            if a1 is not None:
                                step_rows[idx_e].append(a1.detach())
                    raw_ab_list: List[Any] = []
                    for rows in step_rows:
                        if not rows:
                            raw_ab_list.append(None)
                        else:
                            hq = int(rows[0].shape[1])
                            bf = torch.zeros((1, hq, len(rows), T_prev), dtype=rows[0].dtype, device=rows[0].device)
                            for ri, rt in enumerate(rows):
                                wc = min(T_prev, int(rt.shape[-1]))
                                bf[:, :, ri : ri + 1, :wc] = rt[:, :, :1, :wc]
                            raw_ab_list.append(bf)
                    raw_ab = tuple(raw_ab_list)

            snap = VerifiedSnapshot(pkv_live, config=cfg_model, model=model)
            non_none_ab = [a for a in raw_ab if a is not None]
            h2o_ev: Dict[int, List[int]] = {}
            snap_ev: Dict[int, List[int]] = {}
            keep_b = min(132, T_prev)
            hh_b = max(0, keep_b - 4 - 64)
            for idx_e, ent in enumerate(snap.insp.attention_layers):
                li = ent.model_layer_idx
                a_cal = (
                    raw_ab[li]
                    if (len(raw_ab) == n_total_layers and li < len(raw_ab) and raw_ab[li] is not None)
                    else (non_none_ab[idx_e] if idx_e < len(non_none_ab) else None)
                )
                mid_end = max(4, T_prev - 64)
                if T_prev <= keep_b or mid_end <= 4:
                    h2o_ev[li] = []
                    snap_ev[li] = []
                elif a_cal is not None and hh_b > 0:
                    half_w = max(1, int(a_cal.shape[2]) // 2)
                    sc = a_cal[0, :, :half_w, 4:mid_end].float().mean(dim=(0, 1))
                    kt = min(hh_b, int(sc.numel()))
                    top_r = set(int(i) + 4 for i in torch.topk(sc, k=kt).indices.tolist())
                    h2o_ev[li] = [ti for ti in range(4, mid_end) if ti not in top_r]
                    snap_ev[li] = compute_snapkv_eviction_indices(
                        a_cal[:, :, -half_w:, :], seq_len_prev=T_prev, keep_budget=keep_b, sink_keep=4, recent_keep=64, pool_kernel=5
                    )
                else:
                    fb = list(range(4, max(4, T_prev - (keep_b - 4))))
                    h2o_ev[li] = fb
                    snap_ev[li] = fb
            del pa, raw_ab, non_none_ab

            last_tok = t_ids[:, -1:]
            ev_st = list(range(4, max(4, T_prev - 128)))
            ev_loc64 = list(range(4, max(4, T_prev - 64)))
            mask_loc64 = build_additive_eviction_mask(T_cur, ev_loc64, dtype, device)

            def _eval_one_policy(pol: str) -> Any:
                if pol == "full_kv":
                    return call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1]
                if pol == "no_sink4":
                    m_ns = {li: build_additive_eviction_mask(T_cur, [0, 1, 2, 3], dtype, device) for li in attn_layer_indices}
                    with LayerwiseKVEvictionContext(model, m_ns):
                        return call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1]
                if pol == "streaming_132":
                    m_st = {li: build_additive_eviction_mask(T_cur, ev_st, dtype, device) for li in attn_layer_indices}
                    with LayerwiseKVEvictionContext(model, m_st):
                        return call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1]
                if pol == "h2o_heavy_hitter_132":
                    m_h2 = {li: build_additive_eviction_mask(T_cur, h2o_ev[li], dtype, device) for li in attn_layer_indices}
                    with LayerwiseKVEvictionContext(model, m_h2):
                        return call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1]
                if pol == "snapkv_query_window_132":
                    m_sn = {li: build_additive_eviction_mask(T_cur, snap_ev[li], dtype, device) for li in attn_layer_indices}
                    with LayerwiseKVEvictionContext(model, m_sn):
                        return call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1]
                if pol == "k_int4_chan_v_int4_tok":
                    pkv_q4 = snap.restore(
                        pkv_live,
                        kv_mutator=lambda _l, k, v: (quantize_dequantize_kv(k, 4, "per_channel"), quantize_dequantize_kv(v, 4, "per_token")),
                    )
                    return call_model_with_cache(model, last_tok, pkv_q4, use_cache=True).logits[0, -1]
                if pol == "kivi_streaming_int4_g32_r32":
                    pkv_kv4 = snap.restore(
                        pkv_live,
                        kv_mutator=lambda _l, k, v: quantize_dequantize_kivi_streaming(k, v, bits=4, group_size=32, residual_len=32),
                    )
                    return call_model_with_cache(model, last_tok, pkv_kv4, use_cache=True).logits[0, -1]
                if pol == "omri_top_pillars_full_rest_local64":
                    m_top = {li: mask_loc64 for li in attn_layer_indices if li not in top_set}
                    with LayerwiseKVEvictionContext(model, m_top):
                        return call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1]
                if pol == "negative_ctrl_bottom_layers_full_rest_local64":
                    m_bot = {li: mask_loc64 for li in attn_layer_indices if li not in bot_set}
                    with LayerwiseKVEvictionContext(model, m_bot):
                        return call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1]
                raise ValueError(f"Unknown policy: {pol}")

            # Latin-square cyclic shift of policy evaluation order per trial (`B23`)!
            n_pol = len(policies)
            latin_order = [policies[(tr + j) % n_pol] for j in range(n_pol)]
            trial_logits: Dict[str, np.ndarray] = {}
            for pol in latin_order:
                z_out = _eval_one_policy(pol)
                assert_finite_tensor(z_out, f"passkey_{pol}_logits")
                trial_logits[pol] = z_out.detach().float().cpu().numpy()

            if tr == 0:
                # Post-loop canary: re-run `full_kv` after all 9 mutated restores and confirm `0.0` drift!
                z_recheck = _eval_one_policy("full_kv").detach().float().cpu().numpy()
                max_canary_drift = float(np.max(np.abs(z_recheck - trial_logits["full_kv"])))

            for pol in policies:
                zv = trial_logits[pol]
                cs = np.array([float(zv[cid]) for cid in cand_tok_ids], dtype=np.float64)
                pred = int(np.argmax(cs))
                hits[pol].append(1 if pred == gold_s else 0)
                other = float(np.max(np.delete(cs, gold_s)))
                margins[pol].append(float(cs[gold_s] - other))

            del pkv_live, snap

    mean_T = float(np.mean(seq_lens)) if seq_lens else float(lag_tokens)
    n_attn = max(1, len(attn_layer_indices))
    n_pil = len(top_pillar_layers)
    pillar_kv_retention_pct = round(
        100.0 * (n_pil * mean_T + (n_attn - n_pil) * min(68.0, mean_T)) / max(1.0, n_attn * mean_T), 2
    )

    out_pol: Dict[str, Any] = {}
    for pol in policies:
        prop = binomial_proportion_summary(hits[pol])
        prop["mean_candidate_margin"] = round(float(np.mean(margins[pol])), 4) if margins[pol] else 0.0
        out_pol[pol] = prop

    # Family-wise 8-comparison exact McNemar + Holm-Bonferroni (`m = 8`) suite (`Paper #2 Table 5.3` standard!)
    comparisons_spec = [
        ("pillars_vs_bottom_negative_ctrl", "omri_top_pillars_full_rest_local64", "negative_ctrl_bottom_layers_full_rest_local64"),
        ("pillars_vs_streaming_132", "omri_top_pillars_full_rest_local64", "streaming_132"),
        ("pillars_vs_h2o_132", "omri_top_pillars_full_rest_local64", "h2o_heavy_hitter_132"),
        ("snapkv_vs_h2o_132", "snapkv_query_window_132", "h2o_heavy_hitter_132"),
        ("snapkv_vs_streaming_132", "snapkv_query_window_132", "streaming_132"),
        ("full_vs_no_sink4", "full_kv", "no_sink4"),
        ("full_vs_pillars", "full_kv", "omri_top_pillars_full_rest_local64"),
        ("kivi_streaming_vs_naive_int4", "kivi_streaming_int4_g32_r32", "k_int4_chan_v_int4_tok"),
    ]
    mcn_results: List[Tuple[str, Dict[str, Any]]] = []
    raw_mcn_p: List[float] = []
    for cname, pa_n, pb_n in comparisons_spec:
        mc = mcnemar_exact(hits[pa_n], hits[pb_n])
        mc["policy_a"] = pa_n
        mc["policy_b"] = pb_n
        mcn_results.append((cname, mc))
        raw_mcn_p.append(float(mc["p_exact"]))
    holm_p, holm_sig = holm_bonferroni(raw_mcn_p, alpha=0.05)
    paired_mcnemar_table: Dict[str, Any] = {}
    for idx_c, (cname, mc) in enumerate(mcn_results):
        mc["p_holm_m8"] = holm_p[idx_c]
        mc["significant_holm_005"] = holm_sig[idx_c]
        paired_mcnemar_table[cname] = mc

    return (
        {
            "enabled": True,
            "n_keys": n_keys,
            "random_chance_pct": round(100.0 / n_keys, 2),
            "n_trials": n_trials,
            "latin_square_order_randomized": True,
            "post_loop_full_kv_canary_max_logit_diff": round(max_canary_drift, 8),
            "distractor_lag_tokens": lag_tokens,
            "mean_total_seq_len": round(mean_T, 1),
            "omri_pillar_hybrid_kv_budget_pct_of_full": pillar_kv_retention_pct,
            "omri_pillar_hybrid_kv_savings_pct": round(100.0 - pillar_kv_retention_pct, 2),
            "policies": out_pol,
            "paired_mcnemar_holm_m8": paired_mcnemar_table,
        },
        hits,
    )

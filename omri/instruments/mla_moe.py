# SPDX-License-Identifier: Apache-2.0
"""
Native `DeepSeek MLA` Latent Tomography & `Sparse MoE` Router MRI (`--mla-moe`).

1. `DeepSeek MLA` (`Multi-Head Latent Attention`, e.g., `DeepSeek-V2 / V3`):
   - Audits compressed latent dimension `kv_lora_rank` (`d_c`, e.g. `512`) vs decoupled RoPE key
     dimension `qk_rope_head_dim` (`d_R`, e.g. `64`) and checks `W^{UK}` / `W^{UV}` matrix-absorption
     inference cache savings vs unabsorbed expansion;
   - Runs Decoupled Counterfactual Perturbation via forward hook on `kv_a_proj_with_mqa`:
       * Perturbing ONLY compressed NoPE latent `c_t^{KV}` (`INT8`, `INT4`) while keeping `k_t^R` exact;
       * Perturbing ONLY decoupled RoPE phase vector `k_t^R` (`INT4 per-channel` vs `INT4 per-token`)
         while keeping `c_t^{KV}` exact — testing the mechanistic dissociation of content vs RoPE phase!

2. `Sparse MoE` Router MRI (`DeepSeekMoE`, `Qwen2MoE/Qwen3MoE`, `Mixtral`, `OLMoE`, `GraniteMoE`):
   - Hooks router gating logits across the stratified 4-domain probe bank (`code_alg`, `math_deduction`,
     `factual_kv`, `multilingual_pivot`) and measures:
       * `expert_load_entropy_norm` (`ELE in [0, 1]`),
       * `router_dominance_gini` (`RDI in [0, 1]`),
       * `dead_experts_pct` (`< 0.1%` of uniform share),
       * `domain_specialization_mi_bits` (`I(Expert; Domain)` in bits),
       * `router_jitter_top1_flip_rate_pct` (`sigma = 0.02 * std(logits)` quantization-jitter sensitivity).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.numerics import kl_divergence_from_logits
from ..core.session import locate_sequence_and_channel_submodules, resolve_hf_backbone_anatomy
from ..recipes.kivi_snapkv import quantize_dequantize_kv


def _gini_coefficient(probs: np.ndarray) -> float:
    p = np.sort(np.maximum(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0))
    n = p.size
    s = float(np.sum(p))
    if n <= 1 or s <= 1e-15:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    g = float((2.0 * np.sum(idx * p)) / (n * s) - (n + 1.0) / n)
    return max(0.0, min(1.0, g))


def detect_mla_and_moe_anatomy(model: Any) -> Dict[str, Any]:
    """Inspects model config & submodules for `DeepSeek MLA` and `Sparse MoE` routers."""
    import torch.nn as nn

    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    anatomy = resolve_hf_backbone_anatomy(model)
    layers = anatomy["layers"]

    kv_lora_rank = getattr(text_cfg, "kv_lora_rank", None)
    qk_rope_dim = getattr(text_cfg, "qk_rope_head_dim", None)
    qk_nope_dim = getattr(text_cfg, "qk_nope_head_dim", None)
    v_head_dim = getattr(text_cfg, "v_head_dim", None)
    n_heads = int(getattr(text_cfg, "num_attention_heads", 0) or 0)

    mla_layers: List[Tuple[int, Any]] = []
    moe_routers: List[Tuple[int, Any, int, int]] = []  # (layer_idx, gate_module, n_experts, top_k)

    cfg_top_k = int(
        getattr(text_cfg, "num_experts_per_tok", getattr(text_cfg, "moe_k", getattr(text_cfg, "top_k", 2))) or 2
    )

    for li, blk in enumerate(layers):
        seq_m, ch_m, _sk, _ck = locate_sequence_and_channel_submodules(blk)
        if seq_m is not None and (hasattr(seq_m, "kv_a_proj_with_mqa") or kv_lora_rank is not None):
            if hasattr(seq_m, "kv_a_proj_with_mqa"):
                mla_layers.append((li, seq_m))

        if ch_m is not None:
            gate_mod = None
            for g_attr in ("gate", "router", " input_linear".strip()):
                cand = getattr(ch_m, g_attr, None)
                # Exclude SwiGLU `gate_proj` whose out_features == intermediate_size (>= hidden_size // 2)
                if cand is not None and g_attr != "gate_proj":
                    w = getattr(cand, "weight", None)
                    if w is not None and w.ndim == 2 and 2 <= int(w.shape[0]) <= 512:
                        gate_mod = cand
                        moe_routers.append((li, gate_mod, int(w.shape[0]), min(cfg_top_k, int(w.shape[0]))))
                        break
                    elif isinstance(cand, nn.Linear) and 2 <= int(cand.out_features) <= 512:
                        moe_routers.append((li, cand, int(cand.out_features), min(cfg_top_k, int(cand.out_features))))
                        break

    mla_ledger: Optional[Dict[str, Any]] = None
    if kv_lora_rank is not None and qk_rope_dim is not None and n_heads > 0:
        dc = int(kv_lora_rank)
        dr = int(qk_rope_dim)
        dv = int(v_head_dim or qk_nope_dim or 128)
        dn = int(qk_nope_dim or dv)
        absorbed_scalars_per_tok = dc + dr
        unabsorbed_mha_scalars_per_tok = n_heads * ((dn + dr) + dv)
        savings_pct = (1.0 - float(absorbed_scalars_per_tok) / max(1.0, float(unabsorbed_mha_scalars_per_tok))) * 100.0
        mla_ledger = {
            "kv_lora_rank_dc": dc,
            "qk_rope_head_dim_dR": dr,
            "qk_nope_head_dim": dn,
            "v_head_dim": dv,
            "num_attention_heads": n_heads,
            "absorbed_cache_scalars_per_layer_token": absorbed_scalars_per_tok,
            "unabsorbed_expanded_mha_scalars_per_layer_token": unabsorbed_mha_scalars_per_tok,
            "w_uk_absorption_kv_vram_savings_pct": round(savings_pct, 2),
        }

    return {
        "has_mla": len(mla_layers) > 0 or mla_ledger is not None,
        "mla_layers": mla_layers,
        "mla_ledger": mla_ledger,
        "has_moe": len(moe_routers) > 0,
        "moe_routers": moe_routers,
    }


def run_mla_and_moe_mri(
    model: Any,
    tokenizer: Any,
    probes: Sequence[Dict[str, str]],
    device: Any,
    seed: int = 20261216,
) -> Dict[str, Any]:
    """Executes `MLA` latent-vs-RoPE dissociation surgery & `Sparse MoE` 4-domain router tomography."""
    import torch

    det = detect_mla_and_moe_anatomy(model)
    if not det["has_mla"] and not det["has_moe"]:
        return {
            "enabled": True,
            "has_mla": False,
            "has_sparse_moe": False,
            "note": "Dense non-MLA model; MLA and Sparse MoE sub-instruments skipped cleanly.",
        }

    pad_id = int(tokenizer.eos_token_id if getattr(tokenizer, "eos_token_id", None) is not None else 0)
    eval_probes = list(probes[: min(64, len(probes))])

    # -----------------------------------------------------------------------
    # Part 1: DeepSeek MLA Compressed Latent (`c_t^{KV}`) vs RoPE (`k_t^R`) Dissociation
    # -----------------------------------------------------------------------
    mla_report: Optional[Dict[str, Any]] = None
    if det["mla_layers"] and det["mla_ledger"] is not None:
        dc = int(det["mla_ledger"]["kv_lora_rank_dc"])
        dr = int(det["mla_ledger"]["qk_rope_head_dim_dR"])
        mla_Sample_p = eval_probes[: min(16, len(eval_probes))]
        kl_ckv_int8: List[float] = []
        kl_ckv_int4: List[float] = []
        kl_kr_int4_tok: List[float] = []
        kl_kr_int4_chan: List[float] = []

        with torch.no_grad():
            for pr in mla_Sample_p:
                ids = tokenizer.encode(pr["prompt"], add_special_tokens=True) or [pad_id]
                t_in = torch.tensor([ids], dtype=torch.long, device=device)
                z_base = model(t_in, use_cache=False).logits[0, -1].float()

                for mode_name, acc_list in (
                    ("ckv_int8", kl_ckv_int8),
                    ("ckv_int4", kl_ckv_int4),
                    ("kr_int4_tok", kl_kr_int4_tok),
                    ("kr_int4_chan", kl_kr_int4_chan),
                ):
                    handles = []
                    for _li, seq_m in det["mla_layers"]:
                        proj_a = getattr(seq_m, "kv_a_proj_with_mqa")

                        def _mk_mla_hook(m_kind: str):
                            def _fn(_m: Any, _inp: Any, out: Any) -> Any:
                                # `out` shape is `[B, T, dc + dr]`
                                if not isinstance(out, torch.Tensor) or out.shape[-1] < dc + dr:
                                    return out
                                c_kv = out[..., :dc]
                                k_pe = out[..., dc : dc + dr]
                                if m_kind == "ckv_int8":
                                    c_kv = quantize_dequantize_kv(c_kv.unsqueeze(1), 8, "per_token").squeeze(1)
                                elif m_kind == "ckv_int4":
                                    c_kv = quantize_dequantize_kv(c_kv.unsqueeze(1), 4, "per_token").squeeze(1)
                                elif m_kind == "kr_int4_tok":
                                    k_pe = quantize_dequantize_kv(k_pe.unsqueeze(1), 4, "per_token").squeeze(1)
                                elif m_kind == "kr_int4_chan":
                                    k_pe = quantize_dequantize_kv(k_pe.unsqueeze(1), 4, "per_channel").squeeze(1)
                                rest = out[..., dc + dr :]
                                return torch.cat([c_kv, k_pe, rest], dim=-1)

                            return _fn

                        handles.append(proj_a.register_forward_hook(_mk_mla_hook(mode_name)))
                    try:
                        z_mut = model(t_in, use_cache=False).logits[0, -1].float()
                    finally:
                        for h in handles:
                            h.remove()
                    kl_v, _ = kl_divergence_from_logits(z_base, z_mut)
                    acc_list.append(kl_v)

        mla_report = {
            "n_mla_layers": len(det["mla_layers"]),
            "architecture_ledger": det["mla_ledger"],
            "n_probes_evaluated": len(mla_Sample_p),
            "cKV_nope_latent_int8_tok_kl_mean": round(float(np.mean(kl_ckv_int8)), 6) if kl_ckv_int8 else 0.0,
            "cKV_nope_latent_int4_tok_kl_mean": round(float(np.mean(kl_ckv_int4)), 6) if kl_ckv_int4 else 0.0,
            "kR_decoupled_rope_int4_tok_kl_mean": round(float(np.mean(kl_kr_int4_tok)), 6) if kl_kr_int4_tok else 0.0,
            "kR_decoupled_rope_int4_chan_kl_mean": round(float(np.mean(kl_kr_int4_chan)), 6) if kl_kr_int4_chan else 0.0,
        }
    elif det["mla_ledger"] is not None:
        mla_report = {"architecture_ledger": det["mla_ledger"]}

    # -----------------------------------------------------------------------
    # Part 2: Sparse MoE Router MRI (`ELE`, `RDI`, Dead Experts, `I(E; D)`, Flip-Rate)
    # -----------------------------------------------------------------------
    moe_report: Optional[Dict[str, Any]] = None
    if det["moe_routers"]:
        domains = ["code_alg", "math_deduction", "factual_kv", "multilingual_pivot"]
        dom_to_idx = {d: i for i, d in enumerate(domains)}
        rng = np.random.default_rng(seed + 4242)

        # Per router layer: counts[domain_idx, expert_idx], margins, flip_flags
        counts_by_layer: Dict[int, np.ndarray] = {}
        margins_by_layer: Dict[int, List[float]] = {}
        flips_by_layer: Dict[int, List[float]] = {}
        meta_by_layer: Dict[int, Tuple[int, int]] = {}

        for li, _gm, n_exp, top_k in det["moe_routers"]:
            counts_by_layer[li] = np.zeros((len(domains), n_exp), dtype=np.float64)
            margins_by_layer[li] = []
            flips_by_layer[li] = []
            meta_by_layer[li] = (n_exp, top_k)

        with torch.no_grad():
            for pr in eval_probes:
                d_idx = dom_to_idx.get(pr.get("domain", "code_alg"), 0)
                ids = tokenizer.encode(pr["prompt"], add_special_tokens=True) or [pad_id]
                t_in = torch.tensor([ids], dtype=torch.long, device=device)
                captured_logits: Dict[int, Any] = {}
                handles = []

                for li, gate_mod, _ne, _tk in det["moe_routers"]:
                    def _mk_gate_cap(layer_id: int):
                        def _fn(_m: Any, inp: Any, out: Any) -> None:
                            t_o = out[0] if isinstance(out, tuple) else out
                            if isinstance(t_o, torch.Tensor) and t_o.ndim >= 2:
                                captured_logits[layer_id] = t_o.detach().float().cpu()
                            elif inp and isinstance(inp[0], torch.Tensor) and hasattr(_m, "weight"):
                                x_in = inp[0].detach().float()
                                w_g = _m.weight.detach().float()
                                if x_in.shape[-1] == w_g.shape[-1]:
                                    captured_logits[layer_id] = (x_in @ w_g.T).cpu()

                        return _fn

                    handles.append(gate_mod.register_forward_hook(_mk_gate_cap(li)))

                try:
                    _ = model(t_in, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()

                for li, lg_t in captured_logits.items():
                    n_exp, top_k = meta_by_layer[li]
                    flat = lg_t.reshape(-1, lg_t.shape[-1]).numpy()
                    if flat.shape[-1] != n_exp or flat.shape[0] == 0:
                        continue
                    # Top-k expert selection across all tokens in probe
                    part_idx = np.argsort(-flat, axis=-1)
                    topk_sel = part_idx[:, :top_k]
                    for e_id in topk_sel.reshape(-1):
                        counts_by_layer[li][d_idx, int(e_id)] += 1.0

                    if n_exp > top_k:
                        kth = flat[np.arange(flat.shape[0]), part_idx[:, top_k - 1]]
                        kp1 = flat[np.arange(flat.shape[0]), part_idx[:, top_k]]
                        margins_by_layer[li].append(float(np.mean(kth - kp1)))

                    # Quantization-scale logit jitter flip-rate (`sigma = 0.02 * std`)
                    row_std = np.maximum(np.std(flat, axis=-1, keepdims=True), 1e-6)
                    noisy = flat + rng.normal(0.0, 0.02, size=flat.shape) * row_std
                    top1_clean = part_idx[:, 0]
                    top1_noisy = np.argmax(noisy, axis=-1)
                    flips_by_layer[li].append(float(np.mean(top1_clean != top1_noisy)) * 100.0)

        per_layer_moe: List[Dict[str, Any]] = []
        for li in sorted(counts_by_layer.keys()):
            n_exp, top_k = meta_by_layer[li]
            mat = counts_by_layer[li]  # [D_dom, E]
            tot = float(np.sum(mat))
            if tot <= 0.0:
                continue
            p_e = np.sum(mat, axis=0) / tot
            p_d = np.sum(mat, axis=1) / tot
            p_de = mat / tot

            # Normalized Expert Load Entropy (ELE in [0, 1])
            nz = p_e[p_e > 1e-15]
            ele = float(-np.sum(nz * np.log(nz)) / max(math.log(n_exp), 1e-12))
            rdi = _gini_coefficient(p_e)
            dead_thresh = 0.001 / float(n_exp)  # < 0.1% of expected uniform load `1 / n_exp`
            dead_cnt = int(np.sum(p_e < dead_thresh))
            dead_pct = 100.0 * float(dead_cnt) / float(n_exp)

            # Mutual information I(Expert; Domain) in bits
            mi_bits = 0.0
            for d_i in range(mat.shape[0]):
                for e_i in range(n_exp):
                    jp = float(p_de[d_i, e_i])
                    denom = float(p_d[d_i] * p_e[e_i])
                    if jp > 1e-15 and denom > 1e-15:
                        mi_bits += jp * math.log2(jp / denom)

            per_layer_moe.append(
                {
                    "layer_idx": int(li),
                    "n_experts": int(n_exp),
                    "top_k": int(top_k),
                    "expert_load_entropy_norm": round(ele, 4),
                    "router_dominance_gini": round(rdi, 4),
                    "dead_experts_count": dead_cnt,
                    "dead_experts_pct": round(dead_pct, 2),
                    "domain_specialization_mi_bits": round(max(0.0, mi_bits), 5),
                    "router_boundary_margin_mean": round(float(np.mean(margins_by_layer[li])), 4) if margins_by_layer[li] else 0.0,
                    "router_2pct_jitter_top1_flip_pct": round(float(np.mean(flips_by_layer[li])), 2) if flips_by_layer[li] else 0.0,
                }
            )

        if per_layer_moe:
            moe_report = {
                "n_moe_layers": len(per_layer_moe),
                "n_probes_evaluated": len(eval_probes),
                "mean_expert_load_entropy_norm": round(float(np.mean([r["expert_load_entropy_norm"] for r in per_layer_moe])), 4),
                "mean_router_dominance_gini": round(float(np.mean([r["router_dominance_gini"] for r in per_layer_moe])), 4),
                "mean_dead_experts_pct": round(float(np.mean([r["dead_experts_pct"] for r in per_layer_moe])), 2),
                "mean_domain_specialization_mi_bits": round(float(np.mean([r["domain_specialization_mi_bits"] for r in per_layer_moe])), 5),
                "mean_router_jitter_top1_flip_pct": round(float(np.mean([r["router_2pct_jitter_top1_flip_pct"] for r in per_layer_moe])), 2),
                "per_layer": per_layer_moe,
            }

    return {
        "enabled": True,
        "has_mla": mla_report is not None,
        "has_sparse_moe": moe_report is not None,
        "mla_latent_tomography": mla_report,
        "sparse_moe_router_mri": moe_report,
    }

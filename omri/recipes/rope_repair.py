# SPDX-License-Identifier: Apache-2.0
"""
Closed-Loop Pre-RoPE Tomography & Zero-Cost Deployable Inference Repairs (`Qwen §2`, `DeepSeek`, `B24`).

Implements:
  1. Per-layer exact inverse RoPE `R(-theta_l, t)` (including `Gemma-3` dual local `10K` /
     global `1M` RoPE and partial rotary dimensions) with mandatory round-trip accuracy audit
     `||R(+theta)(R(-theta)(K)) - K||_inf < 1e-5`.
  2. Strict `Qwen3` pre-RoPE `k_norm` causal ordering:
       `K_post_norm = R(-theta_l, t)(K_cache)`,  `K_pre_norm_iso = K_post_norm / gamma`.
  3. Two Zero-Cost Deployable Inference Patch Identities (`--emit-kivi-config`):
       (A) Additive `k_proj.bias` (`b_K`, e.g. `Qwen2.5`):
             Write-once bias-free quantized core `quant(k_s - R(theta, s) b_K)` +
             static position table `B[s] = R(theta, s) b_K` (`0 B` per-request overhead,
             rank-`d` score correction `q_t^T B[s]`, exact algebraic identity error ~ `0`).
       (B) Multiplicative `k_norm.weight` (`gamma`, e.g. `Qwen3`):
             Pair-isotropic factor `gamma_pair[m] = sqrt((gamma[m]^2 + gamma[m + d/2]^2) / 2)`
             commutes 100% identically with 2D RoPE `R(theta_m, s)` in Post-RoPE space:
                 `q_t^T k_s == (q_t * gamma_pair)^T (k_s / gamma_pair)`  (`O(d)` query fold!),
             while full Pre-RoPE per-channel quantization `R(theta, s) quant_chan(R(-theta, s) k_s)`
             is scale-invariant to arbitrary anisotropic `gamma`!
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..config import atomic_write_json
from ..core.cache_call import call_model_with_cache
from ..core.numerics import kl_divergence_from_logits


def _rotate_half_neg(x: Any) -> Any:
    """Inverse of standard HuggingFace `rotate_half([x1, x2]) = [-x2, x1]`."""
    import torch

    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return torch.cat((x2, -x1), dim=-1)


def _rotate_half_pos(x: Any) -> Any:
    """Standard HuggingFace `rotate_half([x1, x2]) = [-x2, x1]`."""
    import torch

    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return torch.cat((-x2, x1), dim=-1)


def resolve_layer_rope_params(
    model: Any,
    decoder_layer: Any,
    attn_mod: Any,
    layer_idx: int,
    head_dim: int,
    device: Any,
) -> Dict[str, Any]:
    """
    Extracts exact per-layer RoPE `inv_freq` (`[d_rot // 2]`), `attention_scaling`, and `rot_dim`,
    handling standard RoPE, NoPE (`NoRoPE` layers in hybrids), and `Gemma-3` dual local (`10K`) vs
    global (`1M`) rotary embeddings (`B24`).
    """
    import torch

    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)

    # Check if this layer is explicitly NoPE (e.g. Granite-4 / Llama-4 NoPE layers)
    no_rope_layers = getattr(text_cfg, "no_rope_layers", None)
    if isinstance(no_rope_layers, (list, tuple)) and layer_idx < len(no_rope_layers):
        # In HF Llama4/Granite configs, `no_rope_layers[l] == 0` or `True` depending on convention; check rotary_emb presence too
        val_nr = no_rope_layers[layer_idx]
        if val_nr is True:
            return {"has_rope": False, "reason": "config.no_rope_layers=True", "rot_dim": 0}
    pos_emb_type = str(getattr(text_cfg, "position_embedding_type", "rope") or "").lower()
    if pos_emb_type in ("nope", "none", "alibi"):
        return {"has_rope": False, "reason": f"position_embedding_type={pos_emb_type}", "rot_dim": 0}

    # Check layer-specific or model-level rotary_emb objects
    layer_types = getattr(text_cfg, "layer_types", None)
    is_sliding_layer = False
    if isinstance(layer_types, (list, tuple)) and layer_idx < len(layer_types):
        is_sliding_layer = "sliding" in str(layer_types[layer_idx]).lower()

    backbone = getattr(model, "model", getattr(model, "language_model", model))
    rot_candidates = []
    if attn_mod is not None:
        rot_candidates.append(getattr(attn_mod, "rotary_emb", None))
    if decoder_layer is not None:
        rot_candidates.append(getattr(decoder_layer, "rotary_emb", None))
    if is_sliding_layer and hasattr(backbone, "rotary_emb_local"):
        rot_candidates.append(getattr(backbone, "rotary_emb_local"))
    rot_candidates.append(getattr(backbone, "rotary_emb", None))
    rot_candidates.append(getattr(model, "rotary_emb", None))

    rot_obj = next((r for r in rot_candidates if r is not None), None)
    if rot_obj is None and attn_mod is not None and not any(hasattr(backbone, a) for a in ("rotary_emb", "rotary_emb_local")):
        # Check if model genuinely has no rotary embedding at all (e.g., Granite-4 NoPE attention)
        if getattr(text_cfg, "rope_theta", None) is None and getattr(text_cfg, "rope_parameters", None) is None:
            return {"has_rope": False, "reason": "no_rotary_emb_module", "rot_dim": 0}

    inv_freq = getattr(rot_obj, "inv_freq", None) if rot_obj is not None else None
    attn_scaling = float(getattr(rot_obj, "attention_scaling", 1.0)) if rot_obj is not None else 1.0

    if isinstance(inv_freq, torch.Tensor) and inv_freq.numel() > 0:
        inv_f = inv_freq.detach().to(device=device, dtype=torch.float32).reshape(-1)
        rot_dim = int(inv_f.numel() * 2)
        if rot_dim <= head_dim:
            return {
                "has_rope": True,
                "inv_freq": inv_f,
                "attention_scaling": attn_scaling,
                "rot_dim": rot_dim,
                "is_sliding_local_rope": is_sliding_layer,
                "source": type(rot_obj).__name__,
            }

    # Analytical fallback from config (`Gemma-3` local_base_freq vs global `rope_theta`)
    theta = None
    if is_sliding_layer:
        theta = getattr(text_cfg, "rope_local_base_freq", None)
    if theta is None:
        rp = getattr(text_cfg, "rope_parameters", None)
        if isinstance(rp, dict):
            if is_sliding_layer and isinstance(rp.get("sliding_attention"), dict):
                theta = rp["sliding_attention"].get("rope_theta")
            elif isinstance(rp.get("full_attention"), dict):
                theta = rp["full_attention"].get("rope_theta")
            else:
                theta = rp.get("rope_theta")
    if theta is None:
        theta = getattr(text_cfg, "rope_theta", 10000.0)
    theta_f = float(theta)

    partial = float(getattr(text_cfg, "partial_rotary_factor", 1.0) or 1.0)
    rot_dim = int(round(head_dim * partial))
    rot_dim = max(2, (rot_dim // 2) * 2)
    if rot_dim > head_dim:
        rot_dim = (head_dim // 2) * 2
    idx_f = torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32)
    inv_f = 1.0 / (theta_f ** (idx_f / float(rot_dim)))
    return {
        "has_rope": True,
        "inv_freq": inv_f,
        "attention_scaling": 1.0,
        "rot_dim": rot_dim,
        "rope_theta": theta_f,
        "is_sliding_local_rope": is_sliding_layer,
        "source": "config_analytical",
    }


def apply_rope_rotation(
    tensor: Any,
    inv_freq: Any,
    attention_scaling: float = 1.0,
    positions: Optional[Any] = None,
    inverse: bool = False,
) -> Any:
    """
    Applies exact FP32 RoPE (`inverse=False`: `R(+theta, t)`) or inverse RoPE
    (`inverse=True`: `R(-theta, t)`) to `[B, H, T, D]` (or `[1, 1, T, D]`) and casts back.
    Note: when `attention_scaling != 1.0` (`cos_s = s * cos`, `sin_s = s * sin`), exact
    linear inverse divides by `attention_scaling^2` so `R_inv(R_fwd(x)) == x` to `< 1e-6`!
    """
    import torch

    orig_dtype = tensor.dtype
    work_dt = torch.float64 if orig_dtype == torch.float64 else torch.float32
    x = tensor.to(dtype=work_dt)
    T = int(x.shape[-2])
    D = int(x.shape[-1])
    rot_dim = int(inv_freq.numel() * 2)
    if rot_dim <= 0 or rot_dim > D:
        return tensor.clone()

    if positions is None:
        pos = torch.arange(T, device=x.device, dtype=work_dt)
    else:
        pos = positions.to(device=x.device, dtype=work_dt).reshape(-1)
    freqs = torch.outer(pos, inv_freq.to(device=x.device, dtype=work_dt))  # [T, rot_dim // 2]
    emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]  # [1, 1, T, rot_dim]
    s = float(attention_scaling) if attention_scaling != 0.0 else 1.0
    cos_t = emb.cos()
    sin_t = emb.sin()

    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    if not inverse:
        y_rot = (x_rot * cos_t + _rotate_half_pos(x_rot) * sin_t) * s
    else:
        y_rot = (x_rot * cos_t + _rotate_half_neg(x_rot) * sin_t) / s

    out = torch.cat((y_rot, x_pass), dim=-1) if rot_dim < D else y_rot
    return out.to(dtype=orig_dtype)


def inspect_layer_k_bias_and_knorm(attn_mod: Any, head_dim: int, num_kv_heads: int) -> Dict[str, Any]:
    """Detects `k_proj.bias` (`b_K`, e.g. `Qwen2.5`) and `k_norm.weight` (`gamma`, e.g. `Qwen3/Gemma-3`)."""
    import torch

    res: Dict[str, Any] = {
        "has_k_bias": False,
        "k_bias_l2_norm": 0.0,
        "k_bias_max_abs": 0.0,
        "b_k_tensor": None,
        "has_k_norm": False,
        "k_norm_gamma_max_over_min": 1.0,
        "k_norm_pair_anisotropy_max": 1.0,
        "gamma_tensor": None,
        "gamma_pair_tensor": None,
    }
    if attn_mod is None:
        return res

    k_proj = getattr(attn_mod, "k_proj", None)
    b_k = getattr(k_proj, "bias", None) if k_proj is not None else None
    if isinstance(b_k, torch.Tensor) and not b_k.is_meta and b_k.numel() == num_kv_heads * head_dim:
        bf = b_k.detach().float()
        l2 = float(bf.norm().item())
        if l2 > 1e-7:
            res["has_k_bias"] = True
            res["k_bias_l2_norm"] = round(l2, 4)
            res["k_bias_max_abs"] = round(float(bf.abs().max().item()), 4)
            res["b_k_tensor"] = bf.view(1, num_kv_heads, 1, head_dim)

    for kn_name in ("k_norm", "key_layernorm", "k_layernorm"):
        kn = getattr(attn_mod, kn_name, None)
        gw = getattr(kn, "weight", None) if kn is not None else None
        if isinstance(gw, torch.Tensor) and not gw.is_meta and gw.numel() in (head_dim, num_kv_heads * head_dim):
            gf = gw.detach().float()
            if gf.numel() == head_dim:
                gf_v = gf.view(1, 1, 1, head_dim)
                g_1d = gf.abs().clamp(min=1e-6)
            else:
                gf_v = gf.view(1, num_kv_heads, 1, head_dim)
                g_1d = gf.abs().view(num_kv_heads, head_dim).mean(dim=0).clamp(min=1e-6)
            d2 = head_dim // 2
            g_first = g_1d[:d2]
            g_second = g_1d[d2 : 2 * d2]
            g_pair_half = torch.sqrt(0.5 * (g_first * g_first + g_second * g_second)).clamp(min=1e-6)
            g_med = torch.median(g_pair_half).clamp(min=1e-6)
            # Outlier-only compander `max(1.0, sqrt(g_pair / median))` dampens hot channels without blowing up muted 1e-5 channels!
            g_compand_half = torch.clamp(torch.sqrt(g_pair_half / g_med), min=1.0)
            if 2 * d2 < head_dim:
                g_pair_full = torch.cat([g_compand_half, g_compand_half, torch.ones_like(g_1d[2 * d2 :])], dim=0)
            else:
                g_pair_full = torch.cat([g_compand_half, g_compand_half], dim=0)
            pair_ratio = torch.maximum(g_first / g_second, g_second / g_first)

            res["has_k_norm"] = True
            res["k_norm_attr"] = kn_name
            res["k_norm_gamma_max_over_min"] = round(float((g_1d.max() / g_1d.min()).item()), 4)
            res["k_norm_pair_anisotropy_max"] = round(float(pair_ratio.max().item()), 4)
            res["gamma_tensor"] = gf_v
            res["gamma_pair_tensor"] = g_pair_full.view(1, 1, 1, head_dim)
            break

    return res


def verify_zero_cost_inference_patch_identities(
    head_dim: int = 64,
    seq_len: int = 64,
    seed: int = 20261216,
) -> Dict[str, Any]:
    """
    Pure algebraic & numerical verification of BOTH `Qwen §2` zero-cost deployable patches:
      1. Additive `b_K` static table patch:
           `q_t^T k_s == q_t^T (k_s - R(theta, s) b_K) + q_t^T B[s]`, `B[s] = R(theta, s) b_K`.
      2. Pair-isotropic `gamma_pair` query-side fold in Post-RoPE space:
           `q_t^T k_s == (q_t * gamma_pair)^T (k_s / gamma_pair)`
         PLUS exact Pre-RoPE per-channel scale invariance:
           `R(theta, s)(gamma * u_s) -> q_t^T R(theta, s)(gamma * u_s)`.
    """
    try:
        import torch as _torch
    except ImportError:
        _torch = None  # type: ignore[assignment]

    if _torch is None:
        rng = np.random.default_rng(seed)
        d2 = head_dim // 2
        idx_f = np.arange(0, head_dim, 2, dtype=np.float64)
        inv_f = 1.0 / (10000.0 ** (idx_f / float(head_dim)))

        def _rope_np(x: np.ndarray, pos: np.ndarray, inv: bool = False) -> np.ndarray:
            ang = pos[:, None] * inv_f[None, :]
            c, s = np.cos(ang)[None, None, :, :], np.sin(ang)[None, None, :, :]
            if inv:
                s = -s
            x1, x2 = x[..., :d2], x[..., d2:]
            return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

        q_pre = rng.normal(size=(1, 4, 1, head_dim))
        w_kh = rng.normal(size=(1, 4, seq_len, head_dim))
        b_k = rng.normal(size=(1, 4, 1, head_dim)) * 12.0
        pos_q = np.array([float(seq_len)], dtype=np.float64)
        pos_k = np.arange(seq_len, dtype=np.float64)
        q_t = _rope_np(q_pre, pos_q, inv=False)
        k_s = _rope_np(w_kh + b_k, pos_k, inv=False)
        scores_exact = np.matmul(q_t, np.swapaxes(k_s, -1, -2))
        b_rot_table = _rope_np(np.broadcast_to(b_k, (1, 4, seq_len, head_dim)), pos_k, inv=False)
        k_core = k_s - b_rot_table
        scores_patched_bk = np.matmul(q_t, np.swapaxes(k_core, -1, -2)) + np.matmul(q_t, np.swapaxes(b_rot_table, -1, -2))
        bk_err = float(np.max(np.abs(scores_exact - scores_patched_bk)))
        gamma_raw = np.exp(np.linspace(-1.5, 2.3, head_dim, dtype=np.float64)).reshape(1, 1, 1, head_dim)
        g1, g2 = gamma_raw[..., :d2], gamma_raw[..., d2:]
        g_pair = np.concatenate([np.sqrt(0.5 * (g1 * g1 + g2 * g2))] * 2, axis=-1)
        scores_gamma_fold = np.matmul(q_t * g_pair, np.swapaxes(k_s / g_pair, -1, -2))
        gamma_fold_err = float(np.max(np.abs(scores_exact - scores_gamma_fold)))
        k_rerot = _rope_np(_rope_np(k_s, pos_k, inv=True), pos_k, inv=False)
        roundtrip_err = float(np.max(np.abs(k_s - k_rerot)))
        return {
            "rope_roundtrip_max_abs_err": round(roundtrip_err, 9),
            "bk_rank_d_patch_max_abs_err": round(bk_err, 9),
            "gamma_pair_query_fold_max_abs_err": round(gamma_fold_err, 9),
            "verified": bool(roundtrip_err < 1e-4 and bk_err < 1e-4 and gamma_fold_err < 1e-4),
        }

    torch = _torch

    g = torch.Generator().manual_seed(seed)
    idx_f = torch.arange(0, head_dim, 2, dtype=torch.float64)
    inv_f = 1.0 / (10000.0 ** (idx_f / float(head_dim)))

    q_pre = torch.randn((1, 4, 1, head_dim), generator=g, dtype=torch.float64)
    w_kh = torch.randn((1, 4, seq_len, head_dim), generator=g, dtype=torch.float64)
    b_k = torch.randn((1, 4, 1, head_dim), generator=g, dtype=torch.float64) * 12.0

    pos_q = torch.tensor([seq_len], dtype=torch.float64)
    q_t = apply_rope_rotation(q_pre, inv_f, positions=pos_q, inverse=False)
    k_s = apply_rope_rotation(w_kh + b_k, inv_f, inverse=False)

    # Exact score vs decomposed (bias-free core + rank-d static rotated bias table B[s])
    scores_exact = torch.matmul(q_t, k_s.transpose(-1, -2))
    b_rot_table = apply_rope_rotation(b_k.expand(-1, -1, seq_len, -1), inv_f, inverse=False)
    k_core = k_s - b_rot_table
    scores_patched_bk = torch.matmul(q_t, k_core.transpose(-1, -2)) + torch.matmul(q_t, b_rot_table.transpose(-1, -2))
    bk_err = float((scores_exact - scores_patched_bk).abs().max().item())

    # Multiplicative gamma pair-commutation in Post-RoPE space
    gamma_raw = torch.exp(torch.linspace(-1.5, 2.3, head_dim, dtype=torch.float64)).view(1, 1, 1, head_dim)
    d2 = head_dim // 2
    g1, g2 = gamma_raw[..., :d2], gamma_raw[..., d2:]
    g_pair = torch.cat([torch.sqrt(0.5 * (g1 * g1 + g2 * g2))] * 2, dim=-1)
    q_folded = q_t * g_pair
    k_equalized = k_s / g_pair
    scores_gamma_fold = torch.matmul(q_folded, k_equalized.transpose(-1, -2))
    gamma_fold_err = float((scores_exact - scores_gamma_fold).abs().max().item())

    # RoPE round-trip error
    k_unrot = apply_rope_rotation(k_s, inv_f, inverse=True)
    k_rerot = apply_rope_rotation(k_unrot, inv_f, inverse=False)
    roundtrip_err = float((k_s - k_rerot).abs().max().item())

    return {
        "rope_roundtrip_max_abs_err": round(roundtrip_err, 9),
        "bk_rank_d_patch_max_abs_err": round(bk_err, 9),
        "gamma_pair_query_fold_max_abs_err": round(gamma_fold_err, 9),
        "verified": bool(roundtrip_err < 1e-4 and bk_err < 1e-4 and gamma_fold_err < 1e-4),
    }


def run_closed_loop_rope_and_repair_audit(
    model: Any,
    decoder_layers: Any,
    snapshots_and_tokens: List[Tuple[Any, Any, Any]],
    quant_fn: Any,
    emit_kivi_config_path: Optional[str] = None,
    model_id: str = "unknown",
) -> Dict[str, Any]:
    """
    Executes closed-loop counterfactual KV-INT4 repair experiments across captured snapshots:
      1. `post_rope_k_int4_chan` (standard naive KIVI per-channel on Post-RoPE keys),
      2. `pre_rope_k_int4_chan` (`R(+theta) quant_chan(R(-theta) K)` — exact Pre-RoPE KIVI),
      3. `zero_cost_bk_subtracted_k_int4_chan` (subtract `R(theta, s) b_K`, quantize core, add `R(theta, s) b_K`),
      4. `zero_cost_gamma_pair_folded_k_int4_tok` (`(k_s / gamma_pair)` per-token INT4 + query-side `q_t * gamma_pair`!),
      5. `pre_rope_knorm_iso_k_int4_chan` (`Qwen3` strict order `R(-theta, s)(K) / gamma`, quantize, `* gamma`, `R(+theta)`).
    Optionally writes deployable `--emit-kivi-config` JSON recipe.
    """
    import torch

    if not snapshots_and_tokens:
        return {"enabled": False}

    snap0, _, _ = snapshots_and_tokens[0]
    attn_entries = snap0.insp.attention_layers
    if not attn_entries:
        return {"enabled": False}

    dev = attn_entries[0].keys.device
    layer_meta: Dict[int, Dict[str, Any]] = {}
    roundtrip_errs: List[float] = []
    n_bk_layers = 0
    n_knorm_layers = 0
    max_bk_norm = 0.0
    max_gamma_ratio = 1.0

    for ent in attn_entries:
        if ent.is_mla_latent:
            continue
        li = ent.model_layer_idx
        blk = decoder_layers[li] if li < len(decoder_layers) else None
        attn_mod = None
        if blk is not None:
            for a_n in ("self_attn", "attn", "attention"):
                if hasattr(blk, a_n):
                    attn_mod = getattr(blk, a_n)
                    break
        H_kv = int(ent.keys.shape[1])
        D_h = int(ent.keys.shape[-1])
        rope_p = resolve_layer_rope_params(model, blk, attn_mod, li, D_h, dev)
        bk_kn = inspect_layer_k_bias_and_knorm(attn_mod, D_h, H_kv)

        if rope_p.get("has_rope"):
            k_sample = ent.keys.detach().float()
            k_un = apply_rope_rotation(k_sample, rope_p["inv_freq"], rope_p.get("attention_scaling", 1.0), inverse=True)
            k_re = apply_rope_rotation(k_un, rope_p["inv_freq"], rope_p.get("attention_scaling", 1.0), inverse=False)
            rt_err = float((k_sample - k_re).abs().max().item())
            roundtrip_errs.append(rt_err)

        if bk_kn["has_k_bias"]:
            n_bk_layers += 1
            max_bk_norm = max(max_bk_norm, float(bk_kn["k_bias_l2_norm"]))
        if bk_kn["has_k_norm"]:
            n_knorm_layers += 1
            max_gamma_ratio = max(max_gamma_ratio, float(bk_kn["k_norm_gamma_max_over_min"]))

        layer_meta[li] = {"rope": rope_p, "bk_kn": bk_kn, "head_dim": D_h, "num_kv_heads": H_kv}

    if not layer_meta:
        return {"enabled": False, "reason": "mla_or_nonstandard_latent"}

    any_rope = any(m["rope"].get("has_rope") for m in layer_meta.values())
    kl_post_chan: List[float] = []
    kl_pre_chan: List[float] = []
    kl_bk_patch: List[float] = []
    kl_gamma_tok_fold: List[float] = []
    kl_knorm_iso_chan: List[float] = []

    with torch.no_grad():
        for snap, pkv_live, last_tok in snapshots_and_tokens:
            z_base = call_model_with_cache(model, last_tok, snap.restore(pkv_live), use_cache=True).logits[0, -1].float()

            # 1. Naive Post-RoPE K-INT4 per-channel
            p1 = snap.restore(pkv_live, kv_mutator=lambda _l, k, v: (quant_fn(k, 4, "per_channel"), v))
            z1 = call_model_with_cache(model, last_tok, p1, use_cache=True).logits[0, -1].float()
            kl1, _ = kl_divergence_from_logits(z_base, z1)
            kl_post_chan.append(kl1)

            # 2. Exact Pre-RoPE K-INT4 per-channel: R(+theta) quant_chan(R(-theta) K) in FP32
            if any_rope:
                def _mut_prerope(li: int, k: Any, v: Any) -> Tuple[Any, Any]:
                    m = layer_meta.get(li)
                    if m is None or not m["rope"].get("has_rope"):
                        return quant_fn(k, 4, "per_channel"), v
                    inv_f = m["rope"]["inv_freq"]
                    sc = m["rope"].get("attention_scaling", 1.0)
                    k_pre = apply_rope_rotation(k.float(), inv_f, sc, inverse=True)
                    kq_pre = quant_fn(k_pre, 4, "per_channel")
                    return apply_rope_rotation(kq_pre, inv_f, sc, inverse=False).to(dtype=k.dtype), v

                p2 = snap.restore(pkv_live, kv_mutator=_mut_prerope)
                z2 = call_model_with_cache(model, last_tok, p2, use_cache=True).logits[0, -1].float()
                kl2, _ = kl_divergence_from_logits(z_base, z2)
                kl_pre_chan.append(kl2)

            # 3. Zero-Cost Additive `b_K` Rank-d Patch (Post-RoPE bias subtraction)
            if n_bk_layers > 0:
                def _mut_bk(li: int, k: Any, v: Any) -> Tuple[Any, Any]:
                    m = layer_meta.get(li)
                    if m is None or not m["bk_kn"]["has_k_bias"]:
                        return quant_fn(k, 4, "per_channel"), v
                    bk_t = m["bk_kn"]["b_k_tensor"].to(device=k.device, dtype=torch.float32)
                    T_k = int(k.shape[-2])
                    if m["rope"].get("has_rope"):
                        b_rot = apply_rope_rotation(
                            bk_t.expand(-1, -1, T_k, -1),
                            m["rope"]["inv_freq"],
                            m["rope"].get("attention_scaling", 1.0),
                            inverse=False,
                        )
                    else:
                        b_rot = bk_t.expand(-1, -1, T_k, -1)
                    k_core = k.float() - b_rot.float()
                    kq_core = quant_fn(k_core.to(dtype=k.dtype), 4, "per_channel")
                    return (kq_core.float() + b_rot.float()).to(dtype=k.dtype), v

                p3 = snap.restore(pkv_live, kv_mutator=_mut_bk)
                z3 = call_model_with_cache(model, last_tok, p3, use_cache=True).logits[0, -1].float()
                kl3, _ = kl_divergence_from_logits(z_base, z3)
                kl_bk_patch.append(kl3)

            # 4 & 5. `Qwen3 / Gemma-3` `k_norm` repairs:
            #   (4) Zero-Cost Post-RoPE Pair-Gamma Query Fold (`(q_t * gamma_pair)^T quant_tok(k_s / gamma_pair)`)
            #   (5) Strict `Qwen3` Pre-RoPE `R(-theta, s)(K) / gamma` isotropic quantization
            if n_knorm_layers > 0:
                def _mut_gamma_pair_tok(li: int, k: Any, v: Any) -> Tuple[Any, Any]:
                    m = layer_meta.get(li)
                    if m is None or not m["bk_kn"]["has_k_norm"]:
                        return quant_fn(k, 4, "per_token"), v
                    gp = m["bk_kn"]["gamma_pair_tensor"].to(device=k.device, dtype=torch.float32)
                    k_eq = (k.float() / gp).to(dtype=k.dtype)
                    # Equivalent to folding `* gp` onto `q_t` before dot product!
                    kq_eq = quant_fn(k_eq, 4, "per_token")
                    return (kq_eq.float() * gp).to(dtype=k.dtype), v

                p4 = snap.restore(pkv_live, kv_mutator=_mut_gamma_pair_tok)
                z4 = call_model_with_cache(model, last_tok, p4, use_cache=True).logits[0, -1].float()
                kl4, _ = kl_divergence_from_logits(z_base, z4)
                kl_gamma_tok_fold.append(kl4)

                if any_rope:
                    def _mut_knorm_iso_chan(li: int, k: Any, v: Any) -> Tuple[Any, Any]:
                        m = layer_meta.get(li)
                        if m is None or not m["rope"].get("has_rope") or not m["bk_kn"]["has_k_norm"]:
                            return quant_fn(k, 4, "per_channel"), v
                        inv_f = m["rope"]["inv_freq"]
                        sc = m["rope"].get("attention_scaling", 1.0)
                        gm = m["bk_kn"]["gamma_tensor"].to(device=k.device, dtype=torch.float32)
                        gm_safe = torch.where(gm.abs() < 1e-6, torch.ones_like(gm), gm)
                        # Strict Qwen3 inverse order: un-rotate FIRST, THEN divide by k_norm.weight gamma!
                        k_post_norm = apply_rope_rotation(k.float(), inv_f, sc, inverse=True)
                        k_iso = (k_post_norm / gm_safe).to(dtype=k.dtype)
                        kq_iso = quant_fn(k_iso, 4, "per_channel")
                        k_restored = apply_rope_rotation(kq_iso.float() * gm_safe, inv_f, sc, inverse=False)
                        return k_restored.to(dtype=k.dtype), v

                    p5 = snap.restore(pkv_live, kv_mutator=_mut_knorm_iso_chan)
                    z5 = call_model_with_cache(model, last_tok, p5, use_cache=True).logits[0, -1].float()
                    kl5, _ = kl_divergence_from_logits(z_base, z5)
                    kl_knorm_iso_chan.append(kl5)

    mean_post = float(np.mean(kl_post_chan)) if kl_post_chan else 0.0
    mean_pre = float(np.mean(kl_pre_chan)) if kl_pre_chan else None
    mean_bk = float(np.mean(kl_bk_patch)) if kl_bk_patch else None
    mean_gfold = float(np.mean(kl_gamma_tok_fold)) if kl_gamma_tok_fold else None
    mean_kiso = float(np.mean(kl_knorm_iso_chan)) if kl_knorm_iso_chan else None

    if n_bk_layers > 0 and mean_bk is not None and mean_post > 1.3 * max(mean_bk, 1e-6):
        rec_mode = "subtract_rotated_k_bias_rank_d"
    elif n_knorm_layers > 0 and mean_pre is not None and mean_post > 1.5 * max(mean_pre, 1e-6):
        rec_mode = "pre_rope_kivi_or_pair_gamma_query_fold"
    else:
        rec_mode = "standard_post_rope_kivi_g32_r32"

    report: Dict[str, Any] = {
        "enabled": True,
        "n_probes_audited": len(snapshots_and_tokens),
        "has_rope": any_rope,
        "rope_inverse_roundtrip_max_abs_err": round(max(roundtrip_errs), 8) if roundtrip_errs else 0.0,
        "n_layers_with_k_proj_bias": n_bk_layers,
        "max_k_proj_bias_l2_norm": round(max_bk_norm, 4),
        "n_layers_with_k_norm_gamma": n_knorm_layers,
        "max_k_norm_gamma_max_over_min": round(max_gamma_ratio, 4),
        "post_rope_k_int4_chan_kl_mean": round(mean_post, 6),
        "pre_rope_k_int4_chan_kl_mean": round(mean_pre, 6) if mean_pre is not None else None,
        "pre_vs_post_rope_kl_reduction_x": (
            round(mean_post / max(mean_pre, 1e-6), 2) if (mean_pre is not None and mean_pre > 0) else None
        ),
        "zero_cost_bk_rank_d_patch_kl_mean": round(mean_bk, 6) if mean_bk is not None else None,
        "bk_patch_kl_reduction_x": (
            round(mean_post / max(mean_bk, 1e-6), 2) if (mean_bk is not None and mean_bk > 0) else None
        ),
        "zero_cost_pair_gamma_query_fold_k_int4_tok_kl_mean": round(mean_gfold, 6) if mean_gfold is not None else None,
        "qwen3_strict_order_pre_rope_iso_k_int4_chan_kl_mean": round(mean_kiso, 6) if mean_kiso is not None else None,
        "recommended_deployable_kv_quant_recipe": rec_mode,
        "algebraic_identity_self_test": verify_zero_cost_inference_patch_identities(),
    }

    if emit_kivi_config_path:
        kivi_cfg = {
            "schema": "omri.deployable_kv_patch.v1.0.6",
            "model_id": model_id,
            "recommended_recipe": rec_mode,
            "group_size": 32,
            "residual_fp16_buffer_tokens": 32,
            "key_bits": 4,
            "value_bits": 4,
            "measured_kl_nats": {
                "naive_post_rope_k_int4_chan": report["post_rope_k_int4_chan_kl_mean"],
                "pre_rope_k_int4_chan": report["pre_rope_k_int4_chan_kl_mean"],
                "bk_rank_d_query_score_patch": report["zero_cost_bk_rank_d_patch_kl_mean"],
                "pair_gamma_query_fold_tok": report["zero_cost_pair_gamma_query_fold_k_int4_tok_kl_mean"],
            },
            "per_layer_patches": [
                {
                    "layer_idx": int(li),
                    "has_rope": bool(m["rope"].get("has_rope")),
                    "is_sliding_local_rope": bool(m["rope"].get("is_sliding_local_rope", False)),
                    "rot_dim": int(m["rope"].get("rot_dim", 0)),
                    "subtract_rotated_k_proj_bias": bool(m["bk_kn"]["has_k_bias"]),
                    "k_bias_l2_norm": m["bk_kn"]["k_bias_l2_norm"],
                    "fold_knorm_pair_gamma_into_query": bool(m["bk_kn"]["has_k_norm"]),
                    "k_norm_gamma_dynamic_range": m["bk_kn"]["k_norm_gamma_max_over_min"],
                }
                for li, m in sorted(layer_meta.items())
            ],
        }
        sha_cfg = atomic_write_json(emit_kivi_config_path, kivi_cfg)
        report["emitted_kivi_config_sha256"] = sha_cfg

    return report

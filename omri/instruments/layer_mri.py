# SPDX-License-Identifier: Apache-2.0
"""
OMRI Levels 1-5 Layer & Recurrent State MRI Instrument (`omri/instruments/layer_mri.py`, v1.2.4).

Upgrades over v1.0.5 (`B28–B35, B37`):
  - Reuses a single `ModelSession` in VRAM (zero double-load in `omri-unified`);
  - Interleaved stratified 4-domain `SplitRegistry` (`code_alg`, `math_deduction`, `factual_kv`,
    `multilingual_pivot [en,ru,zh,de]`) with cryptographic zero-leakage certificate and no `all_probes[81]` crash;
  - Paired same-probe `Hydra` self-repair ratio (`fin_kl` and `imm_kl` evaluated on the identical
    stratified probe subset — never `320`-probe mean divided by `64`-probe mean);
  - FP64 SVD spectral ranks (relative cutoff), FP64 ridge Tuned Lens with `lambda` CV, FP64 KL,
    unclamped `sign_flip_pvalue`, and template-clustered `paired_bootstrap_ci`;
  - Determinant-exact `RWKV-7 DPLR` secular test `S_t > 1 <=> det(A_t) < 0` + true 2-prefix
    `S_0 = 0` continuation test (`" alpha result"` vs `" omega result"`);
  - `--state-certificate`: runtime SWA composition check + `mamba_chunk_size` (`64 vs 256`) drift audit.
"""

from __future__ import annotations

import ast
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..config import ScanConfig, collect_provenance
from ..core.numerics import (
    compute_three_spectral_ranks,
    kl_divergence_from_logits,
    log_softmax_fp64,
    set_deterministic_environment,
    svdvals_fp32_or_fp64,
)
from ..core.probes import (
    SplitRegistry,
    build_long_context_carrier,
    build_standardized_320_probe_bank,
)
from ..core.session import (
    ModelSession,
    locate_sequence_and_channel_submodules,
    resolve_hf_backbone_anatomy,
)
from ..core.stats import (
    benjamini_hochberg_fdr,
    binomial_proportion_summary,
    paired_bootstrap_ci,
    sign_flip_pvalue,
)
from .dplr import analyze_dplr_transition_batch

DEFAULT_LAGS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3584, 4096, 4352, 4608)


def apply_exact_final_lens(
    h_vec: Any,
    final_norm: Any,
    lm_head: Any,
    softcap: Optional[float] = None,
    logits_scaling: Optional[float] = None,
) -> Any:
    """Architecture-faithful projection from residual state `h_vec` to vocabulary logits."""
    import torch

    x = h_vec
    if final_norm is not None:
        norm_p = next(final_norm.parameters(), None)
        if norm_p is not None:
            norm_dev = norm_p.device
            norm_dt = norm_p.dtype if norm_p.dtype.is_floating_point else x.dtype
            x = final_norm((x if norm_dev.type == "meta" else x.to(norm_dev)).to(dtype=norm_dt))
        else:
            x = final_norm(x)
    head_p = next(lm_head.parameters(), None)
    if head_p is not None:
        head_dev = head_p.device
        head_dt = head_p.dtype if (head_p.dtype.is_floating_point and not hasattr(head_p, "quant_state")) else x.dtype
        logits = lm_head((x if head_dev.type == "meta" else x.to(head_dev)).to(dtype=head_dt)).float()
    else:
        logits = lm_head(x).float()
    if logits_scaling is not None and logits_scaling not in (0.0, 1.0):
        logits = logits / float(logits_scaling)
    if softcap is not None and softcap > 0.0:
        logits = torch.tanh(logits / float(softcap)) * float(softcap)
    return logits


def measure_causal_memory_kernel_hf(
    model: Any,
    tokenizer: Any,
    anatomy: Dict[str, Any],
    max_seq_len: int = 2048,
    span_tokens: int = 4,
    lags: Sequence[int] = DEFAULT_LAGS,
    compute_grad_kernel: bool = True,
) -> Dict[str, Any]:
    """Measures the Unified Causal Memory Kernel `K_KL(Delta)` (in exact FP64) and `K_grad(Delta)`."""
    import torch

    doc_a, doc_b = build_long_context_carrier(target_chars=max(26000, max_seq_len * 18))
    ids_a = tokenizer.encode(doc_a, add_special_tokens=True)
    ids_b = tokenizer.encode(doc_b, add_special_tokens=True)
    T = min(max_seq_len, len(ids_a), len(ids_b))
    if T < 32:
        raise RuntimeError(f"Carrier sequence too short ({T} tokens)")

    first_dev = next((p.device for p in model.parameters() if not p.is_meta), torch.device("cpu"))
    x_a = torch.tensor([ids_a[:T]], dtype=torch.long, device=first_dev)
    x_b = torch.tensor([ids_b[:T]], dtype=torch.long, device=first_dev)
    t_pos = T - 1
    active_lags = [int(d) for d in lags if 1 <= int(d) <= max(1, t_pos - span_tokens - 1)]

    def _fwd_single_last_logit(x_1t: Any) -> Any:
        try:
            return model(x_1t, logits_to_keep=1, use_cache=False).logits[0, -1].detach().float().cpu()
        except TypeError:
            return model(x_1t, use_cache=False).logits[0, -1].detach().float().cpu()

    with torch.no_grad():
        z_base = _fwd_single_last_logit(x_a)
        kl_by_lag: Dict[str, float] = {}
        top1_flip_by_lag: Dict[str, int] = {}

        for d in active_lags:
            x_cf = x_a.clone()
            s0 = max(1, t_pos - d - span_tokens + 1)
            s1 = min(t_pos, s0 + span_tokens)
            x_cf[:, s0:s1] = x_b[:, s0:s1]
            z_cf = _fwd_single_last_logit(x_cf)
            kl_val, flipped = kl_divergence_from_logits(z_base, z_cf)
            kl_by_lag[str(d)] = round(kl_val, 7)
            top1_flip_by_lag[str(d)] = int(flipped)

    grad_by_lag: Dict[str, Any] = {}
    emb_mod = anatomy.get("embed")
    if compute_grad_kernel and emb_mod is not None:
        try:
            T_g = min(T, 384)
            tg_pos = T_g - 1
            with torch.no_grad():
                e0 = emb_mod(x_a[:, :T_g]).detach()
            e_var = e0.clone().requires_grad_(True)

            def _embed_inject_hook(_m: Any, _inp: Any, _out: Any) -> Any:
                return e_var

            h_inj = emb_mod.register_forward_hook(_embed_inject_hook)
            try:
                out_g = model(x_a[:, :T_g], use_cache=False)
                zg = out_g.logits[0, tg_pos].float()
                top_id = int(torch.argmax(zg).item())
                scalar = zg[top_id] - zg.mean()
                scalar.backward()
                g_norms = e_var.grad[0].detach().float().norm(dim=-1).cpu().numpy()
                for d in active_lags:
                    if d < tg_pos:
                        grad_by_lag[str(d)] = round(float(g_norms[tg_pos - d]), 7)
            finally:
                h_inj.remove()
                model.zero_grad(set_to_none=True)
        except Exception as exc:
            grad_by_lag["note"] = f"grad_kernel_skipped: {str(exc)[:120]}"

    nonlocal_lags = [d for d in active_lags if d >= 4]
    weights = np.array([max(kl_by_lag[str(d)], 0.0) for d in nonlocal_lags], dtype=np.float64)
    if float(weights.sum()) > 1e-12:
        cdf = np.cumsum(weights) / float(weights.sum())
        delta_50 = nonlocal_lags[min(int(np.searchsorted(cdf, 0.50)), len(nonlocal_lags) - 1)]
        delta_90 = nonlocal_lags[min(int(np.searchsorted(cdf, 0.90)), len(nonlocal_lags) - 1)]
    else:
        delta_50, delta_90 = 0, 0

    return {
        "sequence_length_tokens": T,
        "patch_span_tokens": span_tokens,
        "K_KL_nats": kl_by_lag,
        "top1_flip": top1_flip_by_lag,
        "K_grad_l2": grad_by_lag,
        "effective_nonlocal_horizon_delta50": int(delta_50),
        "effective_nonlocal_horizon_delta90": int(delta_90),
    }


def fit_and_eval_affine_tuned_lens(
    hidden_calib: List[np.ndarray],
    final_h_calib: np.ndarray,
    hidden_eval: List[np.ndarray],
    target_ids_eval: np.ndarray,
    final_top1_eval: np.ndarray,
    project_logits_fn: Callable[[np.ndarray], np.ndarray],
    ridge_candidates: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
) -> List[Dict[str, Any]]:
    """
    Fits an FP64 SVD ridge-regularized affine residual translator on `hidden_calib`
    with 2-fold internal CV over `ridge_candidates`, and evaluates Raw Lens & Tuned Lens
    on strictly disjoint `hidden_eval` (`SplitRegistry`).
    """
    n_layers = len(hidden_eval)
    y_cal = np.asarray(final_h_calib, dtype=np.float64)
    y_mean = y_cal.mean(axis=0, keepdims=True)
    yc = y_cal - y_mean
    n_cal = y_cal.shape[0]
    half_c = max(4, n_cal // 2)

    results: List[Dict[str, Any]] = []
    for l_i in range(n_layers):
        x_cal = np.asarray(hidden_calib[l_i], dtype=np.float64)
        x_ev = np.asarray(hidden_eval[l_i], dtype=np.float64)
        x_mean = x_cal.mean(axis=0, keepdims=True)
        xc = x_cal - x_mean

        # 2-fold internal CV on calibration split to pick ridge_lambda without touching hidden_eval!
        best_lam = float(ridge_candidates[0])
        if n_cal >= 12 and len(ridge_candidates) > 1:
            xc_tr, xc_va = xc[:half_c], xc[half_c:]
            yc_tr, yc_va = yc[:half_c], yc[half_c:]
            u_tr, s_tr, vt_tr = np.linalg.svd(xc_tr, full_matrices=False)
            r_tr = min(48, s_tr.size)
            ur_t, sr_t, vtr_t = u_tr[:, :r_tr], s_tr[:r_tr], vt_tr[:r_tr, :]
            best_mse = float("inf")
            for lam in ridge_candidates:
                f_t = sr_t / (sr_t * sr_t + float(lam))
                pr_t = (ur_t * f_t[None, :]).T @ yc_tr
                pred_va = (xc_va @ vtr_t.T) @ pr_t
                mse = float(np.mean((pred_va - yc_va) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_lam = float(lam)

        u, s, vt = np.linalg.svd(xc, full_matrices=False)
        r = min(48, s.size)
        ur, sr, vtr = u[:, :r], s[:r], vt[:r, :]
        filt = sr / (sr * sr + best_lam)
        proj_right = (ur * filt[None, :]).T @ yc
        h_tuned = (y_mean + ((x_ev - x_mean) @ vtr.T) @ proj_right).astype(np.float32)

        lg_raw = project_logits_fn(x_ev.astype(np.float32))
        lg_tun = project_logits_fn(h_tuned)
        V = int(lg_raw.shape[1])

        raw_top1 = np.argmax(lg_raw, axis=1)
        tun_top1 = np.argmax(lg_tun, axis=1)
        ar = np.arange(lg_raw.shape[0])
        raw_gt = lg_raw[ar, target_ids_eval]
        tun_gt = lg_tun[ar, target_ids_eval]
        raw_ranks = np.sum(lg_raw > raw_gt[:, None], axis=1)
        tun_ranks = np.sum(lg_tun > tun_gt[:, None], axis=1)

        results.append(
            {
                "layer": l_i + 1,
                "selected_ridge_lambda": best_lam,
                "raw_lens_gt_rank_pct": round(float(np.mean(1.0 - raw_ranks / float(V))) * 100.0, 3),
                "tuned_lens_gt_rank_pct": round(float(np.mean(1.0 - tun_ranks / float(V))) * 100.0, 3),
                "raw_lens_final_top1_agree_pct": round(float(np.mean(raw_top1 == final_top1_eval)) * 100.0, 2),
                "tuned_lens_final_top1_agree_pct": round(float(np.mean(tun_top1 == final_top1_eval)) * 100.0, 2),
            }
        )
    return results


def audit_runtime_swa_and_state_certificate(
    session: ModelSession,
    tokenizer: Any,
    anatomy: Dict[str, Any],
) -> Dict[str, Any]:
    """
    `--state-certificate`:
      1. Runtime-vs-Config `SWA` composition audit: if `sliding_window` (`W`) is configured and small
         enough to test within VRAM, patches token `0..3` at lag `W + 32` and measures Layer-0 hidden
         state diff (`== 0.0` if Layer 0 enforces strict SWA `W`) vs Layer-1+ multi-hop propagation (`> 0`).
      2. Hybrid `Mamba-2` chunk invariance audit: compares `mamba_chunk_size = 64` vs native `256`
         on a 256-token prompt and reports `max_logit_diff` and `kl_divergence_nats`.
    """
    import torch

    model = session.model
    layers = anatomy["layers"]
    first_dev = session.device
    cert: Dict[str, Any] = {"enabled": True}

    # 1. Runtime SWA check
    swa_w = anatomy.get("sliding_window_config")
    if isinstance(swa_w, int) and 16 <= swa_w <= 4608:
        test_len = swa_w + 48
        doc_a, doc_b = build_long_context_carrier(target_chars=max(20000, test_len * 16))
        ia = tokenizer.encode(doc_a, add_special_tokens=True)
        ib = tokenizer.encode(doc_b, add_special_tokens=True)
        if min(len(ia), len(ib)) >= test_len:
            xa = torch.tensor([ia[:test_len]], dtype=torch.long, device=first_dev)
            xb = xa.clone()
            xb[:, 2:6] = torch.tensor([ib[2:6]], dtype=torch.long, device=first_dev)
            with torch.no_grad():
                oa = model(xa, output_hidden_states=True, use_cache=False)
                ob = model(xb, output_hidden_states=True, use_cache=False)
                l0_diff = float((oa.hidden_states[1][0, -1].float() - ob.hidden_states[1][0, -1].float()).abs().max().item())
                l1_diff = (
                    float((oa.hidden_states[2][0, -1].float() - ob.hidden_states[2][0, -1].float()).abs().max().item())
                    if len(layers) >= 2
                    else l0_diff
                )
                kl_fin, _ = kl_divergence_from_logits(oa.logits[0, -1].float(), ob.logits[0, -1].float())
            cert["runtime_swa_composition_audit"] = {
                "configured_sliding_window": int(swa_w),
                "tested_lag_tokens": int(test_len - 6),
                "layer1_single_hop_max_hidden_diff": round(l0_diff, 8),
                "layer2_two_hop_max_hidden_diff": round(l1_diff, 8),
                "final_output_kl_nats": round(kl_fin, 8),
                "layer1_strictly_blind_beyond_window": bool(l0_diff < 1e-6),
                "multihop_receptive_field_active": bool(l1_diff > 1e-5),
            }
    else:
        cert["runtime_swa_composition_audit"] = {"configured_sliding_window": swa_w, "tested": False}

    # 2. Hybrid Mamba-2 chunk-size (`64 vs native 256`) state equivalence audit
    orig_chunk = getattr(model.config, "mamba_chunk_size", None)
    if isinstance(orig_chunk, int) and orig_chunk > 64:
        doc_a, _ = build_long_context_carrier(target_chars=4096)
        ids_c = tokenizer.encode(doc_a, add_special_tokens=True)[:256]
        xc = torch.tensor([ids_c], dtype=torch.long, device=first_dev)
        with torch.no_grad():
            z_native = model(xc, use_cache=False).logits[0, -1].detach().float().cpu()
            with session.mamba_chunk_override(max_chunk=64, record_in_config=False):
                z_c64 = model(xc, use_cache=False).logits[0, -1].detach().float().cpu()
        max_ld = float((z_native - z_c64).abs().max().item())
        kl_c, flip_c = kl_divergence_from_logits(z_native, z_c64)
        cert["mamba_chunk_size_equivalence_audit"] = {
            "native_chunk_size": int(orig_chunk),
            "override_chunk_size": 64,
            "seq_len_tested": len(ids_c),
            "max_abs_logit_diff": round(max_ld, 7),
            "kl_divergence_nats": round(kl_c, 8),
            "top1_token_identical": not flip_c,
        }
    else:
        cert["mamba_chunk_size_equivalence_audit"] = {"applicable": False}

    return cert


def measure_multikey_passkey_curve(
    forward_logits_fn: Callable[[List[str]], List[np.ndarray]],
    encode_token_fn: Callable[[str], List[int]],
    lags: Sequence[int] = (64, 128, 256, 512, 1024, 2048),
    n_trials_per_lag: int = 24,
    n_keys: int = 8,
    seed: int = 20261216,
) -> Dict[str, Any]:
    """Out-of-sample `8-Key` retrieval curve across lags with exact Wilson & Clopper-Pearson CIs."""
    key_names = ["ALPHA", "BERYL", "COBALT", "DELTA", "ETHER", "FLUOR", "GAMMA", "HELIOS"][:n_keys]
    val_words = ["Red", "Blue", "Green", "Gold", "Black", "White", "Brown", "Silver"][:n_keys]

    anchor_pfx = encode_token_fn("Key ALPHA =")
    cand_tok_ids: List[int] = []
    for w in val_words:
        full_ids = encode_token_fn(f"Key ALPHA = {w}")
        idx_pos = min(len(anchor_pfx), max(0, len(full_ids) - 1))
        cand_tok_ids.append(int(full_ids[idx_pos]))
    if len(set(cand_tok_ids)) != n_keys:
        anchor_ns = encode_token_fn("Key ALPHA=")
        cand_tok_ids = [
            int(encode_token_fn(f"Key ALPHA={w}")[min(len(anchor_ns), max(0, len(encode_token_fn(f"Key ALPHA={w}")) - 1))])
            for w in val_words
        ]
        sep_eq = "="
    else:
        sep_eq = " = "

    filler_unit = (
        " System telemetry log: temp=52.3C, pressure=101.4kPa, voltage=12.02V, "
        "current=1.84A, status=nominal."
    )
    filler_tok_len = max(8, len(encode_token_fn(filler_unit)))
    query_eq = "=" if sep_eq == "=" else " ="

    curve: Dict[str, Any] = {}
    for lag_idx, lag in enumerate(lags):
        n_rep = max(1, int(round(float(lag) / float(filler_tok_len))))
        distractor = filler_unit * n_rep
        prompts: List[str] = []
        gold_slots: List[int] = []
        for tr in range(n_trials_per_lag):
            rng = np.random.default_rng(seed + lag_idx * 1000 + tr)
            perm = rng.permutation(n_keys).tolist()
            header = "; ".join(f"Key {key_names[j]}{sep_eq}{val_words[perm[j]]}" for j in range(n_keys))
            q_idx = tr % n_keys
            gold_slots.append(perm[q_idx])
            prompts.append(
                f"Document header: {header};{distractor}\nFinal answer — Key {key_names[q_idx]}{query_eq}"
            )
        logits_list = forward_logits_fn(prompts)
        hits: List[int] = []
        margins: List[float] = []
        for z_vec, gold_s in zip(logits_list, gold_slots):
            cand_scores = np.array([float(z_vec[cid]) for cid in cand_tok_ids], dtype=np.float64)
            pred_s = int(np.argmax(cand_scores))
            hits.append(1 if pred_s == gold_s else 0)
            other_max = float(np.max(np.delete(cand_scores, gold_s)))
            margins.append(float(cand_scores[gold_s] - other_max))
        prop = binomial_proportion_summary(hits)
        prop["mean_candidate_margin"] = round(float(np.mean(margins)), 4)
        curve[str(lag)] = prop

    return {
        "n_competing_keys": n_keys,
        "random_chance_pct": round(100.0 / n_keys, 2),
        "n_trials_per_lag": n_trials_per_lag,
        "by_lag_tokens": curve,
    }


def scan_huggingface_model(
    model_id: str,
    revision: Optional[str] = None,
    dtype_str: str = "float16",
    n_probes: int = 128,
    max_kernel_tokens: int = 2048,
    eval_multikey_retrieval: bool = False,
    offload_dir: str = "/tmp/omri_offload",
    seed: int = 20261216,
    trust_remote_code: bool = False,
    run_state_certificate: bool = False,
    session: Optional[ModelSession] = None,
    split_registry: Optional[SplitRegistry] = None,
    raw_arrays_out: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    Executes the 5-Level Universal Neural MRI Protocol on any HuggingFace CausalLM,
    reusing `session` if provided so `omri-unified` loads the model only ONCE.
    """
    import torch

    t0 = time.time()
    owns_session = session is None
    cfg = session.cfg if session is not None else ScanConfig(
        model_id=model_id,
        revision=revision,
        dtype_str=dtype_str,
        n_layer_probes=n_probes,
        max_kernel_tokens=max_kernel_tokens,
        eval_multikey_curve=eval_multikey_retrieval,
        offload_dir=offload_dir,
        seed=seed,
        trust_remote_code=trust_remote_code,
        run_state_certificate=run_state_certificate,
    )
    if owns_session:
        session = ModelSession(cfg).open()
    assert session is not None and session.anatomy is not None

    try:
        model = session.model
        tok = session.tokenizer
        anatomy = session.anatomy
        layers = anatomy["layers"]
        n_layers = len(layers)
        first_dev = session.device
        svd_dev = first_dev

        def _resolve_real_tensor(root_mod: Any, rel_name: str, param_t: Any) -> Optional[Any]:
            if not param_t.is_meta:
                return param_t.detach()
            parts = rel_name.split(".")
            cur = root_mod
            for idx_p, part in enumerate(parts):
                hk = getattr(cur, "_hf_hook", None)
                wm = getattr(hk, "weights_map", None)
                if wm is not None:
                    rem = ".".join(parts[idx_p:])
                    if rem in wm:
                        return wm[rem].detach()
                if idx_p < len(parts) - 1:
                    cur = getattr(cur, part, None)
                    if cur is None:
                        break
            return None

        # --- Level 1: Byte Ledger & 3 Spectral Ranks per Layer (FP32/FP64 SVD, relative cutoff) ---
        total_params = session.pre_total_params if session.pre_total_params > 0 else sum(int(p.numel()) for p in model.parameters())
        total_bytes_bf16 = total_params * 2
        layer_spectral: List[Dict[str, Any]] = []
        for l_i in range(n_layers):
            blk = layers[l_i]
            seq_m, ch_m, seq_kind, ch_kind = locate_sequence_and_channel_submodules(blk)
            if session.use_nf4_gpu and (l_i in session.pre_seq_ranks or l_i in session.pre_ch_ranks):
                seq_ranks = session.pre_seq_ranks.get(l_i, [])
                ch_ranks = session.pre_ch_ranks.get(l_i, [])
            else:
                seq_ranks = []
                ch_ranks = []
                for sub_m, bucket in ((seq_m, seq_ranks), (ch_m, ch_ranks)):
                    if sub_m is None:
                        continue
                    for p_name, p_t in sub_m.named_parameters():
                        if p_t.ndim == 2 and min(p_t.shape) >= 16 and max(p_t.shape) <= 32768 and not hasattr(p_t, "quant_state"):
                            real_t = _resolve_real_tensor(sub_m, p_name, p_t)
                            if real_t is None:
                                continue
                            sv = svdvals_fp32_or_fp64(real_t.to(svd_dev, dtype=torch.float32))
                            bucket.append(compute_three_spectral_ranks(sv))
                            del real_t
                            if len(bucket) >= 6:
                                break

            def _avg_rank(rows: List[Dict[str, float]], key: str) -> float:
                return round(float(np.mean([r[key] for r in rows])), 3) if rows else 0.0

            layer_spectral.append(
                {
                    "layer": l_i + 1,
                    "seq_kind": seq_kind,
                    "channel_kind": ch_kind,
                    "seq_stable_rank": _avg_rank(seq_ranks, "stable_rank"),
                    "seq_entropic_rank": _avg_rank(seq_ranks, "entropic_rank"),
                    "seq_participation_ratio": _avg_rank(seq_ranks, "participation_ratio"),
                    "ffn_stable_rank": _avg_rank(ch_ranks, "stable_rank"),
                    "ffn_entropic_rank": _avg_rank(ch_ranks, "entropic_rank"),
                    "ffn_participation_ratio": _avg_rank(ch_ranks, "participation_ratio"),
                }
            )

        state_cert = None
        if run_state_certificate or cfg.run_state_certificate:
            state_cert = audit_runtime_swa_and_state_certificate(session, tok, anatomy)

        with session.mamba_chunk_override(max_chunk=64):
            eff_max_k = min(max_kernel_tokens, 1024) if session.has_hybrid_mamba_cache() and max_kernel_tokens > 1024 else max_kernel_tokens
            # --- Level 2: Unified Causal Memory Kernel K_KL(Delta) & K_grad(Delta) ---
            kernel_res = measure_causal_memory_kernel_hf(
                model,
                tok,
                anatomy,
                max_seq_len=eff_max_k,
                compute_grad_kernel=(total_params <= 4_500_000_000 and not session.use_nf4_gpu),
            )

            # --- Levels 3, 4, 5 across Interleaved Stratified SplitRegistry ---
            splits = split_registry or SplitRegistry.create(seed=seed, n_layer_probes=n_probes)
            all_probes = splits.all_layer_probes()
            n_used = len(all_probes)
            cal_split = len(splits.layer_calib_probes)
            template_ids = [p["template_id"] for p in all_probes]

            batch_sz = 16 if total_params >= 5_000_000_000 else 32
            pad_id = int(tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0)

            def _encode_right_padded(texts: Sequence[str]) -> Tuple[Any, Any]:
                enc = [tok.encode(t, add_special_tokens=True) for t in texts]
                enc = [ids if len(ids) > 0 else [pad_id] for ids in enc]
                t_max = max(len(ids) for ids in enc)
                mat = torch.full((len(enc), t_max), pad_id, dtype=torch.long, device=first_dev)
                last_idx = torch.zeros(len(enc), dtype=torch.long, device=first_dev)
                for i_r, ids in enumerate(enc):
                    mat[i_r, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=first_dev)
                    last_idx[i_r] = len(ids) - 1
                return mat, last_idx

            hidden_all: List[List[np.ndarray]] = [[] for _ in range(n_layers)]
            final_h_all: List[np.ndarray] = []
            target_ids_all: List[int] = []
            final_top1_all: List[int] = []
            base_logits_list: List[np.ndarray] = []
            good_trap_ids: List[Tuple[int, int, float]] = []

            donor_blk_deltas: List[List[Any]] = [[] for _ in range(n_layers)]
            donor_seq_deltas: List[List[Any]] = [[] for _ in range(n_layers)]
            donor_ch_deltas: List[List[Any]] = [[] for _ in range(n_layers)]

            ffn_exact_zero_acc = np.zeros(n_layers, dtype=np.float64)
            ffn_contrib_1e3_acc = np.zeros(n_layers, dtype=np.float64)
            ffn_contrib_cnt = np.zeros(n_layers, dtype=np.int64)
            pivot_ratio_by_lang: Dict[str, List[np.ndarray]] = {"ru": [], "zh": [], "de": []}

            with torch.no_grad():
                # Safe B=2 vs B=1 Causal Invariance Self-Check (never hardcodes `all_probes[81]`, `B30`!)
                partner_idx = min(n_used - 1, max(1, 5))
                chk_mat, chk_last = _encode_right_padded([all_probes[0]["prompt"], all_probes[partner_idx]["prompt"]])
                chk_single = torch.tensor([tok.encode(all_probes[0]["prompt"], add_special_tokens=True) or [pad_id]], dtype=torch.long, device=first_dev)
                z_b = model(chk_mat, use_cache=False).logits[0, int(chk_last[0].item())].float().cpu()
                z_s = model(chk_single, use_cache=False).logits[0, -1].float().cpu()
                b32_vs_b1_max_diff = round(float((z_b - z_s).abs().max().item()), 6)

                # Pass 1: Batched Donor Delta Capture
                for b0 in range(0, n_used, batch_sz):
                    b_slice = all_probes[b0 : b0 + batch_sz]
                    B_cur = len(b_slice)
                    d_mat, d_last = _encode_right_padded([p["donor_prompt"] for p in b_slice])
                    b_ar_cpu = torch.arange(B_cur, dtype=torch.long)
                    d_last_cpu = d_last.cpu()

                    blk_d_cur: List[Optional[Any]] = [None] * n_layers
                    seq_d_cur: List[Optional[Any]] = [None] * n_layers
                    ch_d_cur: List[Optional[Any]] = [None] * n_layers
                    handles = []
                    for l_i in range(n_layers):
                        blk = layers[l_i]
                        seq_m, ch_m, _, _ = locate_sequence_and_channel_submodules(blk)

                        def _mk_blk_cap(idx: int):
                            def _fn(_m: Any, args: Any, kwargs: Any, out: Any) -> None:
                                h_in = (args[0] if args else kwargs.get("hidden_states")).detach().float().cpu()
                                h_out = (out[0] if isinstance(out, tuple) else out).detach().float().cpu()
                                blk_d_cur[idx] = h_out[b_ar_cpu, d_last_cpu] - h_in[b_ar_cpu, d_last_cpu]

                            return _fn

                        handles.append(blk.register_forward_hook(_mk_blk_cap(l_i), with_kwargs=True))
                        if seq_m is not None:
                            def _mk_s_cap(idx: int):
                                def _fn(_m: Any, _in: Any, out: Any) -> None:
                                    t_o = (out[0] if isinstance(out, tuple) else out).detach().float().cpu()
                                    seq_d_cur[idx] = t_o[b_ar_cpu, d_last_cpu]

                                return _fn

                            handles.append(seq_m.register_forward_hook(_mk_s_cap(l_i)))
                        if ch_m is not None:
                            def _mk_c_cap(idx: int):
                                def _fn(_m: Any, _in: Any, out: Any) -> None:
                                    t_o = (out[0] if isinstance(out, tuple) else out).detach().float().cpu()
                                    ch_d_cur[idx] = t_o[b_ar_cpu, d_last_cpu]

                                return _fn

                            handles.append(ch_m.register_forward_hook(_mk_c_cap(l_i)))
                    try:
                        _ = model(d_mat, use_cache=False)
                    finally:
                        for h in handles:
                            h.remove()
                    for l_i in range(n_layers):
                        z_fb = torch.zeros((B_cur, anatomy["hidden_size"]), dtype=torch.float32)
                        bd = blk_d_cur[l_i] if blk_d_cur[l_i] is not None else z_fb
                        sd_t = seq_d_cur[l_i] if seq_d_cur[l_i] is not None else z_fb
                        cd_t = ch_d_cur[l_i] if ch_d_cur[l_i] is not None else z_fb
                        for r_i in range(B_cur):
                            donor_blk_deltas[l_i].append(bd[r_i])
                            donor_seq_deltas[l_i].append(sd_t[r_i])
                            donor_ch_deltas[l_i].append(cd_t[r_i])

                mean_blk_delta = [torch.stack(donor_blk_deltas[l_i], dim=0).mean(dim=0) for l_i in range(n_layers)]
                secondary_cutoff = min(n_used, 64)

                # Pass 2: Clean Baseline States, FFN Contribution Sparsity & Multilingual Pivot
                for b0 in range(0, n_used, batch_sz):
                    b_slice = all_probes[b0 : b0 + batch_sz]
                    B_cur = len(b_slice)
                    p_mat, p_last = _encode_right_padded([p["prompt"] for p in b_slice])
                    b_ar_cpu = torch.arange(B_cur, dtype=torch.long)
                    p_last_cpu = p_last.cpu()

                    sp_handles = []
                    if b0 < secondary_cutoff:
                        for l_i in range(n_layers):
                            _, ch_m, _, _ = locate_sequence_and_channel_submodules(layers[l_i])
                            down_proj = getattr(ch_m, "down_proj", None) if ch_m is not None else None
                            if down_proj is None and ch_m is not None and hasattr(ch_m, "shared_experts"):
                                down_proj = getattr(ch_m.shared_experts, "down_proj", None)
                            col_norms = session.pre_down_col_norms.get(l_i)
                            if (
                                col_norms is None
                                and down_proj is not None
                                and hasattr(down_proj, "weight")
                                and down_proj.weight.ndim == 2
                                and not down_proj.weight.is_meta
                                and not hasattr(down_proj.weight, "quant_state")
                                and down_proj.weight.shape[1] > 1
                            ):
                                col_norms = down_proj.weight.detach().float().norm(dim=0)
                            if down_proj is not None and col_norms is not None:
                                def _mk_sp(idx: int, cn: Any):
                                    def _fn(_m: Any, inp: Any, out: Any) -> None:
                                        act_all = inp[0].detach().float()
                                        yo_all = (out[0] if isinstance(out, tuple) else out).detach().float()
                                        if act_all.ndim == 3 and act_all.shape[0] == B_cur:
                                            act = act_all[b_ar_cpu.to(act_all.device), p_last.to(act_all.device)]
                                            y_o = yo_all[b_ar_cpu.to(yo_all.device), p_last.to(yo_all.device)]
                                            denom = y_o.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                                            contrib = (act.abs() * cn.to(act.device)[None, :]) / denom
                                            ffn_exact_zero_acc[idx] += float((act == 0.0).float().mean().item()) * 100.0
                                            ffn_contrib_1e3_acc[idx] += float((contrib < 1e-3).float().mean().item()) * 100.0
                                            ffn_contrib_cnt[idx] += 1

                                    return _fn

                                sp_handles.append(down_proj.register_forward_hook(_mk_sp(l_i, col_norms)))

                    try:
                        out = model(p_mat, output_hidden_states=True, use_cache=False)
                    finally:
                        for h in sp_handles:
                            h.remove()

                    def _last_logits_cpu(lg3: Any, lp_t: Any) -> Any:
                        bd = torch.arange(lg3.shape[0], device=lg3.device)
                        return lg3[bd, lp_t.to(lg3.device)].detach().float().cpu()

                    logits_last_cpu = _last_logits_cpu(out.logits, p_last)
                    for r_i, pr in enumerate(b_slice):
                        t_idx = int(p_last_cpu[r_i].item())
                        z_np = logits_last_cpu[r_i].numpy().astype(np.float64)
                        g_ids = tok.encode(pr["good"], add_special_tokens=False)
                        b_ids = tok.encode(pr["trap"], add_special_tokens=False)
                        gid = int(g_ids[0]) if g_ids else 0
                        bid = int(b_ids[0]) if b_ids else 1
                        base_logits_list.append(z_np)
                        target_ids_all.append(gid)
                        final_top1_all.append(int(np.argmax(z_np)))
                        good_trap_ids.append((gid, bid, float(z_np[gid] - z_np[bid])))

                        for l_i in range(n_layers):
                            h_l = out.hidden_states[l_i + 1][r_i, t_idx].detach().float().cpu().numpy()
                            hidden_all[l_i].append(h_l)
                        final_h_all.append(out.hidden_states[-1][r_i, t_idx].detach().float().cpu().numpy())

                        if pr["domain"] == "multilingual_pivot" and pr["lang"] in pivot_ratio_by_lang:
                            en_ids = tok.encode(pr.get("en_pivot", " yes"), add_special_tokens=False)
                            en_id = int(en_ids[0]) if en_ids else gid
                            hl_stack = torch.stack([out.hidden_states[l_i + 1][r_i, t_idx] for l_i in range(n_layers)], dim=0)
                            lg_l = apply_exact_final_lens(
                                hl_stack,
                                anatomy["final_norm"],
                                anatomy["lm_head"],
                                softcap=anatomy["softcap"],
                                logits_scaling=anatomy["logits_scaling"],
                            ).cpu().numpy()
                            lp_l = log_softmax_fp64(lg_l)
                            pivot_ratio_by_lang[pr["lang"]].append((lp_l[:, en_id] - lp_l[:, gid]).astype(np.float64))

                # Level 3: Affine Tuned Lens on strictly disjoint `[:cal_split]` vs `[cal_split:]`
                def _proj_np(mat_nd: np.ndarray) -> np.ndarray:
                    t_in = torch.from_numpy(mat_nd).to(first_dev, dtype=session.torch_dtype)
                    lg = apply_exact_final_lens(
                        t_in,
                        anatomy["final_norm"],
                        anatomy["lm_head"],
                        softcap=anatomy["softcap"],
                        logits_scaling=anatomy["logits_scaling"],
                    )
                    return lg.detach().cpu().numpy()

                lens_table = fit_and_eval_affine_tuned_lens(
                    hidden_calib=[np.stack(hidden_all[l_i][:cal_split], axis=0) for l_i in range(n_layers)],
                    final_h_calib=np.stack(final_h_all[:cal_split], axis=0),
                    hidden_eval=[np.stack(hidden_all[l_i][cal_split:], axis=0) for l_i in range(n_layers)],
                    target_ids_eval=np.asarray(target_ids_all[cal_split:], dtype=np.int64),
                    final_top1_eval=np.asarray(final_top1_all[cal_split:], dtype=np.int64),
                    project_logits_fn=_proj_np,
                )

                # Level 4: Four-Mode Causal Knockout + Paired Same-Subset Hydra Self-Repair (`B28`)!
                kl_resample_per_layer: List[List[float]] = [[] for _ in range(n_layers)]
                margin_drop_resample: List[List[float]] = [[] for _ in range(n_layers)]
                kl_mean_per_layer: List[List[float]] = [[] for _ in range(n_layers)]
                kl_zero_per_layer: List[List[float]] = [[] for _ in range(n_layers)]
                kl_seq_resample: List[List[float]] = [[] for _ in range(n_layers)]
                kl_ch_resample: List[List[float]] = [[] for _ in range(n_layers)]
                hydra_imm_kl: List[List[float]] = [[] for _ in range(n_layers)]
                hydra_fin_paired_kl: List[List[float]] = [[] for _ in range(n_layers)]

                for b0 in range(0, n_used, batch_sz):
                    b_slice = all_probes[b0 : b0 + batch_sz]
                    B_cur = len(b_slice)
                    p_mat, p_last = _encode_right_padded([p["prompt"] for p in b_slice])
                    run_secondary_modes = b0 < secondary_cutoff

                    for l_i in range(n_layers):
                        blk = layers[l_i]
                        d_batch = torch.stack(donor_blk_deltas[l_i][b0 : b0 + B_cur], dim=0)
                        imm_holder: List[Optional[Any]] = [None]

                        def _mk_resample_blk(dv: Any):
                            def _fn(_m: Any, args: Any, kwargs: Any, out: Any) -> Any:
                                h_in = args[0] if args else kwargs.get("hidden_states")
                                h_out = (out[0] if isinstance(out, tuple) else out).clone()
                                b_dev = torch.arange(B_cur, device=h_out.device)
                                lp_dev = p_last.to(h_out.device)
                                patched = h_in[b_dev, lp_dev, :] + dv.to(h_out.device, dtype=h_out.dtype)
                                h_out[b_dev, lp_dev, :] = patched
                                imm_holder[0] = patched.detach()
                                return (h_out, *out[1:]) if isinstance(out, tuple) else h_out

                            return _fn

                        h_r = blk.register_forward_hook(_mk_resample_blk(d_batch), with_kwargs=True)
                        try:
                            out_r = model(p_mat, use_cache=False).logits
                            bd_r = torch.arange(out_r.shape[0], device=out_r.device)
                            z_r_last = out_r[bd_r, p_last.to(out_r.device)].detach().float().cpu().numpy()
                        finally:
                            h_r.remove()

                        batch_fin_kls: List[float] = []
                        for r_i in range(B_cur):
                            g_idx = b0 + r_i
                            zr = z_r_last[r_i]
                            kl_v, _ = kl_divergence_from_logits(base_logits_list[g_idx], zr)
                            kl_resample_per_layer[l_i].append(kl_v)
                            batch_fin_kls.append(kl_v)
                            gid, bid, bm = good_trap_ids[g_idx]
                            # Raw signed margin drop (unclamped -> unbiased sign-flip p-value, `B31`!)
                            margin_drop_resample[l_i].append(bm - float(zr[gid] - zr[bid]))

                        if run_secondary_modes and imm_holder[0] is not None:
                            h_clean_b = torch.from_numpy(np.stack(hidden_all[l_i][b0 : b0 + B_cur], axis=0)).to(
                                first_dev, dtype=session.torch_dtype
                            )
                            zc_b = apply_exact_final_lens(
                                h_clean_b,
                                anatomy["final_norm"],
                                anatomy["lm_head"],
                                softcap=anatomy["softcap"],
                                logits_scaling=anatomy["logits_scaling"],
                            ).cpu().numpy()
                            zp_b = apply_exact_final_lens(
                                imm_holder[0],
                                anatomy["final_norm"],
                                anatomy["lm_head"],
                                softcap=anatomy["softcap"],
                                logits_scaling=anatomy["logits_scaling"],
                            ).cpu().numpy()
                            for r_i in range(B_cur):
                                kl_imm_1, _ = kl_divergence_from_logits(zc_b[r_i], zp_b[r_i])
                                hydra_imm_kl[l_i].append(kl_imm_1)
                                hydra_fin_paired_kl[l_i].append(batch_fin_kls[r_i])

                            for vec_rep, acc_m in (
                                (mean_blk_delta[l_i][None, :].expand(B_cur, -1), kl_mean_per_layer[l_i]),
                                (torch.zeros((B_cur, anatomy["hidden_size"]), dtype=torch.float32), kl_zero_per_layer[l_i]),
                            ):
                                hm = blk.register_forward_hook(_mk_resample_blk(vec_rep), with_kwargs=True)
                                try:
                                    om = model(p_mat, use_cache=False).logits
                                    zm_last = om[torch.arange(om.shape[0], device=om.device), p_last.to(om.device)].detach().float().cpu().numpy()
                                finally:
                                    hm.remove()
                                for r_i in range(B_cur):
                                    kl_m, _ = kl_divergence_from_logits(base_logits_list[b0 + r_i], zm_last[r_i])
                                    acc_m.append(kl_m)

                            seq_m, ch_m, _, _ = locate_sequence_and_channel_submodules(blk)
                            for sub_m, ds_list, acc_s in (
                                (seq_m, donor_seq_deltas[l_i][b0 : b0 + B_cur], kl_seq_resample[l_i]),
                                (ch_m, donor_ch_deltas[l_i][b0 : b0 + B_cur], kl_ch_resample[l_i]),
                            ):
                                if sub_m is None:
                                    acc_s.extend([0.0] * B_cur)
                                    continue
                                ds_b = torch.stack(ds_list, dim=0)

                                def _mk_sub_res(ds: Any):
                                    def _fn(_m: Any, _in: Any, out: Any) -> Any:
                                        t_o = (out[0] if isinstance(out, tuple) else out).clone()
                                        b_dev = torch.arange(B_cur, device=t_o.device)
                                        lp_dev = p_last.to(t_o.device)
                                        t_o[b_dev, lp_dev, :] = ds.to(t_o.device, dtype=t_o.dtype)
                                        return (t_o, *out[1:]) if isinstance(out, tuple) else t_o

                                    return _fn

                                hs = sub_m.register_forward_hook(_mk_sub_res(ds_b))
                                try:
                                    os_l = model(p_mat, use_cache=False).logits
                                    zs_last = os_l[torch.arange(os_l.shape[0], device=os_l.device), p_last.to(os_l.device)].detach().float().cpu().numpy()
                                finally:
                                    hs.remove()
                                for r_i in range(B_cur):
                                    kl_s, _ = kl_divergence_from_logits(base_logits_list[b0 + r_i], zs_last[r_i])
                                    acc_s.append(kl_s)

            raw_pvals = [sign_flip_pvalue(margin_drop_resample[l_i], seed=seed + l_i) for l_i in range(n_layers)]
            bh_qvals, bh_sig = benjamini_hochberg_fdr(raw_pvals, q=0.01)

            causal_layers: List[Dict[str, Any]] = []
            for l_i in range(n_layers):
                ci_kl = paired_bootstrap_ci(
                    kl_resample_per_layer[l_i], n_boot=1000, seed=seed + l_i, cluster_ids=template_ids
                )
                ci_md = paired_bootstrap_ci(
                    margin_drop_resample[l_i], n_boot=1000, seed=seed + 1000 + l_i, cluster_ids=template_ids
                )
                # Paired Hydra ratio computed strictly on the identical probe subset!
                imm_m = float(np.mean(hydra_imm_kl[l_i])) if hydra_imm_kl[l_i] else 0.0
                fin_paired_m = float(np.mean(hydra_fin_paired_kl[l_i])) if hydra_fin_paired_kl[l_i] else ci_kl["mean"]
                hydra_ratio = round(max(0.0, 1.0 - fin_paired_m / max(imm_m, 1e-6)), 4) if imm_m > 1e-5 else 0.0
                cnt_sp = max(int(ffn_contrib_cnt[l_i]), 1)
                causal_layers.append(
                    {
                        "layer": l_i + 1,
                        "resample_kl_ci95": ci_kl,
                        "resample_margin_drop_ci95": ci_md,
                        "mean_ablation_kl": round(float(np.mean(kl_mean_per_layer[l_i])), 6) if kl_mean_per_layer[l_i] else 0.0,
                        "zero_ablation_kl_ref": round(float(np.mean(kl_zero_per_layer[l_i])), 6) if kl_zero_per_layer[l_i] else 0.0,
                        "seq_mixer_resample_kl": round(float(np.mean(kl_seq_resample[l_i])), 6) if kl_seq_resample[l_i] else 0.0,
                        "channel_mixer_resample_kl": round(float(np.mean(kl_ch_resample[l_i])), 6) if kl_ch_resample[l_i] else 0.0,
                        "hydra_immediate_kl": round(imm_m, 6),
                        "hydra_paired_final_kl": round(fin_paired_m, 6),
                        "hydra_self_repair_ratio": hydra_ratio,
                        "bh_fdr_q": bh_qvals[l_i],
                        "bh_significant_q001": bh_sig[l_i],
                        "ffn_exact_zero_pct": round(float(ffn_exact_zero_acc[l_i] / cnt_sp), 3) if ffn_contrib_cnt[l_i] > 0 else None,
                        "ffn_contrib_lt_1e3_pct": round(float(ffn_contrib_1e3_acc[l_i] / cnt_sp), 3) if ffn_contrib_cnt[l_i] > 0 else None,
                    }
                )

            pivot_summary = {
                lg: [round(float(v), 4) for v in np.mean(np.stack(arrs, axis=0), axis=0)]
                for lg, arrs in pivot_ratio_by_lang.items()
                if arrs
            }

            if raw_arrays_out is not None:
                raw_arrays_out["layer_resample_kl"] = np.asarray(kl_resample_per_layer, dtype=np.float64)
                raw_arrays_out["layer_resample_margin_drop"] = np.asarray(margin_drop_resample, dtype=np.float64)
                raw_arrays_out["layer_hydra_immediate_kl"] = np.asarray(hydra_imm_kl, dtype=np.float64)
                raw_arrays_out["layer_hydra_final_paired_kl"] = np.asarray(hydra_fin_paired_kl, dtype=np.float64)

            multikey_res = None
            if eval_multikey_retrieval:
                with torch.no_grad():
                    def _hf_fwd_list(pr_list: List[str]) -> List[np.ndarray]:
                        outs_np: List[np.ndarray] = []
                        for p_str in pr_list:
                            ids_1 = torch.tensor(
                                [tok.encode(p_str, add_special_tokens=True) or [pad_id]], dtype=torch.long, device=first_dev
                            )
                            try:
                                z1 = model(ids_1, logits_to_keep=1, use_cache=False).logits[0, -1].detach().float().cpu().numpy()
                            except TypeError:
                                z1 = model(ids_1, use_cache=False).logits[0, -1].detach().float().cpu().numpy()
                            outs_np.append(z1)
                        return outs_np

                    multikey_res = measure_multikey_passkey_curve(
                        forward_logits_fn=_hf_fwd_list,
                        encode_token_fn=lambda s: tok.encode(s, add_special_tokens=False) or [0],
                        seed=splits.passkey_seed,
                    )

        return {
            "scanner_module": "omri.instruments.layer_mri",
            "scanner_version": __version__,
            "model_id": model_id,
            "revision": session.resolved_revision,
            "architecture_class": anatomy["arch_name"],
            "n_layers": n_layers,
            "hidden_size": anatomy["hidden_size"],
            "vocab_size": anatomy["vocab_size"],
            "total_parameters": total_params,
            "bf16_weight_bytes": total_bytes_bf16,
            "forward_execution_precision": (
                "nf4_fp16_gpu_resident (Level-1 SVD on exact unquantized BF16->FP32 safetensors)"
                if session.use_nf4_gpu
                else session.effective_dtype_str
            ),
            "sliding_window_config": anatomy["sliding_window_config"],
            "layer_types_config": anatomy["layer_types_config"],
            "n_probes_evaluated": n_used,
            "split_leakage_audit": splits.audit_certificate(),
            "b32_vs_b1_causal_invariance_max_logit_diff": b32_vs_b1_max_diff,
            "state_and_swa_certificate": state_cert,
            "provenance": collect_provenance(cfg, resolved_revision=session.resolved_revision),
            "elapsed_sec": round(time.time() - t0, 2),
            "level1_spectral_ranks": layer_spectral,
            "level2_causal_memory_kernel": kernel_res,
            "level3_raw_and_tuned_lens": lens_table,
            "level3_multilingual_en_pivot_logprob_gap": pivot_summary,
            "level4_5_causal_knockout_and_sparsity": causal_layers,
            "multikey_passkey_retrieval_curve": multikey_res,
        }
    finally:
        if owns_session and session is not None:
            session.close()


def scan_rwkv7_pth_model(
    pth_path: str,
    vocab_path: str,
    model_label: str = "BlinkDL/rwkv7-g1n-7.2b",
    revision: str = "297897094a29",
    n_probes: int = 128,
    max_kernel_tokens: int = 2048,
    eval_multikey_retrieval: bool = False,
    seed: int = 20261216,
    raw_arrays_out: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    Executes the 5-Level Universal Neural MRI + Chapter-1 Dynamical Systems & Determinant-Exact
    Secular DPLR (`S_t > 1 <=> det(A_t) < 0`) Audit directly on an official `RWKV-7` `.pth` checkpoint.
    """
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    set_deterministic_environment(seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    trie: Dict[int, Dict[int, int]] = {0: {}}
    tok_at: Dict[int, int] = {}
    with open(vocab_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            p1, p2 = line.find(" "), line.rfind(" ")
            idx = int(line[:p1])
            raw = ast.literal_eval(line[p1 + 1 : p2])
            bv = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
            u = 0
            for b in bv:
                nxt = trie[u].get(b)
                if nxt is None:
                    nxt = len(trie)
                    trie[u][b] = nxt
                    trie[nxt] = {}
                u = nxt
            tok_at[u] = idx

    def encode_world(text: str, prepend_eot: bool = False) -> List[int]:
        raw = text.encode("utf-8", errors="ignore")
        out: List[int] = [0] if prepend_eot else []
        pos, n = 0, len(raw)
        while pos < n:
            u, best_t, best_e, cur = 0, -1, pos + 1, pos
            while cur < n:
                nxt = trie[u].get(raw[cur])
                if nxt is None:
                    break
                u = nxt
                cur += 1
                t_hit = tok_at.get(u)
                if t_hit is not None:
                    best_t, best_e = t_hit, cur
            if best_t < 0:
                best_t = int(raw[pos]) + 1
            out.append(best_t)
            pos = best_e
        return out

    sd_cpu = torch.load(pth_path, map_location="cpu", weights_only=True, mmap=True)
    layer_ids = sorted({int(k.split(".")[1]) for k in sd_cpu if k.startswith("blocks.")})
    n_layers = len(layer_ids)
    vocab_size, d_model = int(sd_cpu["emb.weight"].shape[0]), int(sd_cpu["emb.weight"].shape[1])
    n_head = d_model // 64
    ffn_dim = int(sd_cpu["blocks.0.ffn.key.weight"].shape[0])
    total_params = sum(int(t.numel()) for t in sd_cpu.values())

    wkv_scalars = n_layers * n_head * 64 * 64
    shift_scalars = n_layers * 2 * d_model
    state_memory_ledger = {
        "wkv_matrix_scalars": wkv_scalars,
        "token_shift_scalars": shift_scalars,
        "v_first_intra_step_scalars": d_model,
        "bf16_total_mib": round((wkv_scalars + shift_scalars) * 2 / (1024.0 ** 2), 4),
        "bf16_wkv_mib": round(wkv_scalars * 2 / (1024.0 ** 2), 4),
        "bf16_shift_mib": round(shift_scalars * 2 / (1024.0 ** 2), 4),
        "fp32_total_mib": round((wkv_scalars + shift_scalars) * 4 / (1024.0 ** 2), 4),
        "c11_arkond_q14_18_total_mib": round((wkv_scalars * 4 + shift_scalars * 8) / (1024.0 ** 2), 4),
        "kv_cache_growth_bytes_per_token": 0,
    }

    emb_w = sd_cpu["emb.weight"].to(torch.float32)
    ln0_w = sd_cpu["blocks.0.ln0.weight"].to(dev, dtype=torch.float32)
    ln0_b = sd_cpu["blocks.0.ln0.bias"].to(dev, dtype=torch.float32)
    ln_out_w = sd_cpu["ln_out.weight"].to(dev, dtype=torch.float32)
    ln_out_b = sd_cpu["ln_out.bias"].to(dev, dtype=torch.float32)
    head_w = sd_cpu["head.weight"].to(torch.float32)

    w_dtype = (
        torch.float16
        if (dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
        else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
    )
    gpu_layer_cutoff = n_layers if total_params <= 4_500_000_000 else 22

    gpu_blocks: List[Dict[str, Any]] = []
    layer_spectral: List[Dict[str, Any]] = []
    mu_outside_01_total = 0
    mu_neg_total = 0
    mu_gt1_total = 0
    mu_count_total = 0
    mu_layer_profiles: List[Dict[str, float]] = []

    for li in layer_ids:
        p = f"blocks.{li}."
        mus = torch.cat(
            [
                sd_cpu[p + "att.x_r"].float().view(-1),
                sd_cpu[p + "att.x_w"].float().view(-1),
                sd_cpu[p + "att.x_k"].float().view(-1),
                sd_cpu[p + "att.x_v"].float().view(-1),
                sd_cpu[p + "att.x_a"].float().view(-1),
                sd_cpu[p + "att.x_g"].float().view(-1),
                sd_cpu[p + "ffn.x_k"].float().view(-1),
            ]
        )
        n_m = int(mus.numel())
        n_neg = int((mus < 0.0).sum().item())
        n_gt1 = int((mus > 1.0).sum().item())
        mu_count_total += n_m
        mu_neg_total += n_neg
        mu_gt1_total += n_gt1
        mu_outside_01_total += n_neg + n_gt1
        mu_layer_profiles.append(
            {
                "layer": li + 1,
                "mu_min": round(float(mus.min().item()), 4),
                "mu_mean": round(float(mus.mean().item()), 4),
                "mu_max": round(float(mus.max().item()), 4),
                "pct_outside_0_1": round(100.0 * (n_neg + n_gt1) / float(n_m), 3),
            }
        )
        del mus

        seq_r = []
        for m in ("att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight"):
            sv = svdvals_fp32_or_fp64(sd_cpu[p + m].to(dev, dtype=torch.float32))
            seq_r.append(compute_three_spectral_ranks(sv))
        ffn_r = []
        for m in ("ffn.key.weight", "ffn.value.weight"):
            sv = svdvals_fp32_or_fp64(sd_cpu[p + m].to(dev, dtype=torch.float32))
            ffn_r.append(compute_three_spectral_ranks(sv))
        layer_spectral.append(
            {
                "layer": li + 1,
                "seq_kind": "rwkv7_dplr_wkv",
                "channel_kind": "relu2_channel_mix",
                "seq_stable_rank": round(float(np.mean([r["stable_rank"] for r in seq_r])), 3),
                "seq_entropic_rank": round(float(np.mean([r["entropic_rank"] for r in seq_r])), 3),
                "seq_participation_ratio": round(float(np.mean([r["participation_ratio"] for r in seq_r])), 3),
                "ffn_stable_rank": round(float(np.mean([r["stable_rank"] for r in ffn_r])), 3),
                "ffn_entropic_rank": round(float(np.mean([r["entropic_rank"] for r in ffn_r])), 3),
                "ffn_participation_ratio": round(float(np.mean([r["participation_ratio"] for r in ffn_r])), 3),
            }
        )

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    for li in layer_ids:
        p = f"blocks.{li}."
        tgt_dev = dev if li < gpu_layer_cutoff else torch.device("cpu")
        bdict: Dict[str, Any] = {}
        for k_sub in (
            "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias",
            "att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g",
            "att.w0", "att.a0", "att.k_k", "att.k_a", "att.r_k",
            "att.ln_x.weight", "att.ln_x.bias", "ffn.x_k",
        ):
            bdict[k_sub] = sd_cpu[p + k_sub].to(tgt_dev, dtype=torch.float32)
        if (p + "att.v0") in sd_cpu:
            bdict["att.v0"] = sd_cpu[p + "att.v0"].to(tgt_dev, dtype=torch.float32)
            bdict["att.v1"] = sd_cpu[p + "att.v1"].to(tgt_dev, dtype=w_dtype)
            bdict["att.v2"] = sd_cpu[p + "att.v2"].to(tgt_dev, dtype=w_dtype)
        for k_mat in (
            "att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight",
            "att.w1", "att.w2", "att.a1", "att.a2", "att.g1", "att.g2",
            "ffn.key.weight", "ffn.value.weight",
        ):
            bdict[k_mat] = sd_cpu[p + k_mat].to(tgt_dev, dtype=w_dtype)
        gpu_blocks.append(bdict)

    del sd_cpu
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    def project_logits_gpu(h_last_f32: Any) -> Any:
        xn = F.layer_norm(h_last_f32, (d_model,), ln_out_w, ln_out_b, eps=1e-5).cpu()
        return torch.matmul(xn, head_w.T)

    def run_rwkv7_forward(
        ids_bt: Any,
        last_pos: Optional[Any] = None,
        ablate_layer: int = -1,
        ablate_mode: str = "none",
        donor_vec: Optional[Any] = None,
        reset_shift_at_last: bool = False,
        freeze_all_wkv_states: bool = False,
        zero_v_first_bus: bool = False,
        preserve_v_first_on_l0_ko: bool = False,
        collect_hidden: bool = False,
        collect_live_operator: bool = False,
    ) -> Dict[str, Any]:
        B, T = ids_bt.shape
        b_ar = torch.arange(B, device=dev, dtype=torch.long)
        lp_idx = last_pos.to(dev, dtype=torch.long) if last_pos is not None else torch.full((B,), T - 1, device=dev, dtype=torch.long)
        x = F.layer_norm(emb_w[ids_bt.cpu()].to(dev, dtype=torch.float32), (d_model,), ln0_w, ln0_b, eps=1e-5)
        v_first: Optional[Any] = None
        h_list: List[np.ndarray] = []
        imm_pert_h: Optional[Any] = None
        op_stats: List[Dict[str, Any]] = []
        ffn_zero_pct: List[float] = []
        ffn_contrib_1e3_pct: List[float] = []

        for li in range(n_layers):
            b_src = gpu_blocks[li]
            b = b_src if li < gpu_layer_cutoff else {k: t.to(dev, non_blocking=True) for k, t in b_src.items()}
            x_in = x
            ln1 = F.layer_norm(x, (d_model,), b["ln1.weight"], b["ln1.bias"], eps=1e-5)
            prev1 = torch.cat([torch.zeros((B, 1, d_model), device=dev, dtype=torch.float32), ln1[:, :-1, :]], dim=1)
            if reset_shift_at_last and T >= 2:
                prev1 = prev1.clone()
                prev1[b_ar, lp_idx, :] = 0.0
            xx = prev1 - ln1

            xr = (ln1 + xx * b["att.x_r"].view(1, 1, -1)).to(w_dtype)
            xw = (ln1 + xx * b["att.x_w"].view(1, 1, -1)).to(w_dtype)
            xk = (ln1 + xx * b["att.x_k"].view(1, 1, -1)).to(w_dtype)
            xv = (ln1 + xx * b["att.x_v"].view(1, 1, -1)).to(w_dtype)
            xa = (ln1 + xx * b["att.x_a"].view(1, 1, -1)).to(w_dtype)
            xg = (ln1 + xx * b["att.x_g"].view(1, 1, -1)).to(w_dtype)

            r = torch.matmul(xr, b["att.receptance.weight"].T).float()
            k = torch.matmul(xk, b["att.key.weight"].T).float()
            vr = torch.matmul(xv, b["att.value.weight"].T).float()

            if li == 0 or v_first is None:
                v_first = vr
                v = vr
            else:
                vg = torch.sigmoid(b["att.v0"].view(1, 1, -1) + torch.matmul(torch.matmul(xv, b["att.v1"]), b["att.v2"]).float())
                vf_src = torch.zeros_like(v_first) if zero_v_first_bus else v_first
                v = vr + (vf_src - vr) * vg

            wp = b["att.w0"].view(1, 1, -1) + torch.matmul(torch.tanh(torch.matmul(xw, b["att.w1"])), b["att.w2"]).float()
            w = -F.softplus(-wp) - 0.5
            a_vec = torch.sigmoid(b["att.a0"].view(1, 1, -1) + torch.matmul(torch.matmul(xa, b["att.a1"]), b["att.a2"]).float())
            g = torch.matmul(torch.sigmoid(torch.matmul(xg, b["att.g1"])), b["att.g2"]).float()

            kk = F.normalize((k * b["att.k_k"].view(1, 1, -1)).view(B, T, n_head, 64), p=2.0, dim=-1, eps=1e-6)
            ks = (k * (1.0 + (a_vec - 1.0) * b["att.k_a"].view(1, 1, -1))).view(B, T, n_head, 64)
            d_dec = torch.exp(-torch.exp(w.view(B, T, n_head, 64)))
            a_h = a_vec.view(B, T, n_head, 64)
            bb = kk * a_h
            rh = r.view(B, T, n_head, 64)
            vh = v.view(B, T, n_head, 64)

            freeze_state = freeze_all_wkv_states or (li == ablate_layer and ablate_mode == "K_state")
            if freeze_state:
                st_h = torch.zeros((B, n_head, 64, 64), device=dev, dtype=torch.float32)
                y_raw = torch.zeros((B, T, n_head, 64), device=dev, dtype=torch.float32)
            else:
                st_h = torch.zeros((B, n_head, 64, 64), device=dev, dtype=torch.float32)
                ys: List[Any] = []
                for t_i in range(T):
                    sa = -torch.matmul(st_h, kk[:, t_i].unsqueeze(-1)).squeeze(-1)
                    st_h = (
                        st_h * d_dec[:, t_i].unsqueeze(-2)
                        + torch.matmul(vh[:, t_i].unsqueeze(-1), ks[:, t_i].unsqueeze(-2))
                        + torch.matmul(sa.unsqueeze(-1), bb[:, t_i].unsqueeze(-2))
                    )
                    ys.append(torch.matmul(st_h, rh[:, t_i].unsqueeze(-1)).squeeze(-1))
                y_raw = torch.stack(ys, dim=1)

            y_gn = F.group_norm(y_raw.reshape(B * T, d_model), n_head, b["att.ln_x.weight"], b["att.ln_x.bias"], eps=64e-5).view(B, T, n_head, 64)
            rk_dot = (rh * ks * b["att.r_k"].view(1, 1, n_head, 64)).sum(dim=-1, keepdim=True)
            y_bonus = rk_dot * vh
            if li == ablate_layer and ablate_mode == "ablate_bonus":
                y_bonus = torch.zeros_like(y_bonus)

            if collect_live_operator:
                with torch.no_grad():
                    dplr_audit = analyze_dplr_transition_batch(d_dec, kk, a_h, max_eig_check_samples=32)
                    w_static = torch.exp(-torch.exp(-F.softplus(-b["att.w0"].view(n_head, 64)) - 0.5))
                    hl_static = float(torch.median(math.log(2.0) / (-torch.log(w_static.clamp(max=0.999999)))).item())
                    hl_dyn = float(torch.median(math.log(2.0) / (-torch.log(d_dec.clamp(max=0.999999)))).item())
                    st_sr_vals = []
                    st_er_vals = []
                    for h_s in range(0, n_head, max(1, n_head // 8)):
                        sv_s = svdvals_fp32_or_fp64(st_h[0, h_s])
                        rk_s = compute_three_spectral_ranks(sv_s)
                        st_sr_vals.append(rk_s["stable_rank"])
                        st_er_vals.append(rk_s["entropic_rank"])
                    head_var = y_raw.var(dim=-1, unbiased=False)
                    gn_floor_frac = float((head_var < 64e-4).float().mean().item())
                    g_gt1_frac = float((g.abs() > 1.0).float().mean().item())
                    b_norm = float(y_bonus[:, -1].norm().item())
                    gn_norm = max(float(y_gn[:, -1].norm().item()), 1e-8)
                    op_stats.append(
                        {
                            "layer": li + 1,
                            "static_w0_median_halflife_tok": round(hl_static, 2),
                            "dynamic_wt_median_halflife_tok": round(hl_dyn, 2),
                            "dynamic_wt_mean": round(float(d_dec.mean().item()), 5),
                            "dynamic_at_iclr_mean": round(float(a_vec.mean().item()), 5),
                            "secular_det_sign_flip_pct": dplr_audit["secular_det_sign_flip_pct"],
                            "negative_directional_mode_pct": dplr_audit["rayleigh_negative_directional_pct"],
                            "secular_vs_eigvals_agreement_pct": dplr_audit["secular_vs_eigvals_agreement_pct"],
                            "henrici_nonnormality_ratio": dplr_audit["henrici_nonnormality_ratio"],
                            "live_state_stable_rank": round(float(np.mean(st_sr_vals)), 3),
                            "live_state_entropic_rank": round(float(np.mean(st_er_vals)), 3),
                            "groupnorm_near_eps_floor_pct": round(100.0 * gn_floor_frac, 3),
                            "gate_abs_gt_1_pct": round(100.0 * g_gt1_frac, 3),
                            "bonus_to_groupnorm_norm_ratio": round(b_norm / gn_norm, 4),
                        }
                    )

            att_y = ((y_gn + y_bonus) * g.view(B, T, n_head, 64)).reshape(B, T, d_model)
            att_out = torch.matmul(att_y.clamp(-65000.0, 65000.0).to(w_dtype), b["att.output.weight"].T).float()
            if li == ablate_layer and ablate_mode == "K_out_att":
                att_out = att_out.clone()
                att_out[b_ar, lp_idx, :] = donor_vec.to(dev) if donor_vec is not None else 0.0
            x = x + att_out

            ln2 = F.layer_norm(x, (d_model,), b["ln2.weight"], b["ln2.bias"], eps=1e-5)
            prev2 = torch.cat([torch.zeros((B, 1, d_model), device=dev, dtype=torch.float32), ln2[:, :-1, :]], dim=1)
            if reset_shift_at_last and T >= 2:
                prev2 = prev2.clone()
                prev2[b_ar, lp_idx, :] = 0.0
            kf = (ln2 + (prev2 - ln2) * b["ffn.x_k"].view(1, 1, -1)).to(w_dtype)
            act2 = F.relu(torch.matmul(kf, b["ffn.key.weight"].T).float()).square()
            ffn_out = torch.matmul(act2.clamp(max=65000.0).to(w_dtype), b["ffn.value.weight"].T).float()

            if collect_live_operator:
                col_n = b["ffn.value.weight"].float().norm(dim=0)
                a_last = act2[0, int(lp_idx[0].item())]
                denom_f = max(float(ffn_out[0, int(lp_idx[0].item())].norm().item()), 1e-8)
                contrib = (a_last * col_n) / denom_f
                ffn_zero_pct.append(round(100.0 * float((a_last == 0.0).float().mean().item()), 3))
                ffn_contrib_1e3_pct.append(round(100.0 * float((contrib < 1e-3).float().mean().item()), 3))

            if li >= gpu_layer_cutoff:
                del b

            if li == ablate_layer and ablate_mode == "K_out_ffn":
                ffn_out = ffn_out.clone()
                ffn_out[b_ar, lp_idx, :] = donor_vec.to(dev) if donor_vec is not None else 0.0
            x = x + ffn_out

            if li == ablate_layer and ablate_mode in ("resample_blk", "mean_blk", "zero_blk"):
                x = x.clone()
                dv = donor_vec.to(dev) if donor_vec is not None else torch.zeros_like(x[b_ar, lp_idx, :])
                x[b_ar, lp_idx, :] = x_in[b_ar, lp_idx, :] + dv
                if li == 0 and not preserve_v_first_on_l0_ko and ablate_mode == "zero_blk":
                    v_first = torch.zeros_like(v_first)
                imm_pert_h = x[b_ar, lp_idx, :].detach().clone()

            if collect_hidden:
                h_list.append(x[b_ar, lp_idx, :].detach().cpu().numpy())

        x_last = x[b_ar, lp_idx, :]
        logits_last = project_logits_gpu(x_last)
        return {
            "logits_last": logits_last,
            "final_h": x_last.detach().cpu().numpy(),
            "hidden_list": h_list,
            "imm_pert_h": imm_pert_h,
            "op_stats": op_stats,
            "ffn_zero_pct": ffn_zero_pct,
            "ffn_contrib_1e3_pct": ffn_contrib_1e3_pct,
        }

    def _encode_rwkv_batch(texts: Sequence[str], prepend_eot: bool = True) -> Tuple[Any, Any]:
        enc = [encode_world(t, prepend_eot=prepend_eot) for t in texts]
        enc = [ids if len(ids) > 0 else [0] for ids in enc]
        t_max = max(len(ids) for ids in enc)
        mat = torch.zeros((len(enc), t_max), dtype=torch.long)
        lpos = torch.zeros(len(enc), dtype=torch.long)
        for r_i, ids in enumerate(enc):
            mat[r_i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            lpos[r_i] = len(ids) - 1
        return mat, lpos

    splits = SplitRegistry.create(seed=seed, n_layer_probes=n_probes)
    all_probes = splits.all_layer_probes()
    n_used = len(all_probes)
    cal_split = len(splits.layer_calib_probes)
    template_ids = [p["template_id"] for p in all_probes]
    batch_sz = 32

    with torch.no_grad():
        partner_idx = min(n_used - 1, max(1, 5))
        chk_m, chk_lp = _encode_rwkv_batch([all_probes[0]["prompt"], all_probes[partner_idx]["prompt"]], prepend_eot=True)
        chk_s = torch.tensor([encode_world(all_probes[0]["prompt"], prepend_eot=True)], dtype=torch.long)
        zb_rw = run_rwkv7_forward(chk_m, last_pos=chk_lp)["logits_last"][0]
        zs_rw = run_rwkv7_forward(chk_s)["logits_last"][0]
        b32_vs_b1_max_diff = round(float((zb_rw - zs_rw).abs().max().item()), 6)

        # True 2-Prefix Constructive Non-Sufficiency Test (`B35`):
        # Both prefixes `[alpha, result]` and `[omega, result]` run with `S_t === 0` across all layers
        # (`freeze_all_wkv_states=True`) and identical current token `" result"`, yet differ via Token-Shift `x_{t-1}`!
        c_pair = torch.tensor(
            [
                [encode_world(" alpha")[0], encode_world(" result")[0]],
                [encode_world(" omega")[0], encode_world(" result")[0]],
            ],
            dtype=torch.long,
        )
        r_alpha = run_rwkv7_forward(c_pair[0:1], freeze_all_wkv_states=True)["logits_last"][0]
        r_omega = run_rwkv7_forward(c_pair[1:2], freeze_all_wkv_states=True)["logits_last"][0]
        two_prefix_s0_shift_kl, _ = kl_divergence_from_logits(r_alpha, r_omega)

        r_c1 = run_rwkv7_forward(c_pair[0:1], reset_shift_at_last=False)["logits_last"][0]
        r_c2 = run_rwkv7_forward(c_pair[0:1], reset_shift_at_last=True)["logits_last"][0]
        single_prefix_reset_kl, _ = kl_divergence_from_logits(r_c1, r_c2)

        shift_reset_kls: List[float] = []
        vfirst_bus_kls: List[float] = []
        l0_full_kls: List[float] = []
        l0_keep_vf_kls: List[float] = []
        eot_with_kls: List[float] = []

        for b0 in range(0, min(64, n_used), batch_sz):
            bs = all_probes[b0 : b0 + batch_sz]
            ids_b, lp_b = _encode_rwkv_batch([p["prompt"] for p in bs], prepend_eot=True)
            z0 = run_rwkv7_forward(ids_b, last_pos=lp_b)["logits_last"].numpy()
            zsh = run_rwkv7_forward(ids_b, last_pos=lp_b, reset_shift_at_last=True)["logits_last"].numpy()
            zvf = run_rwkv7_forward(ids_b, last_pos=lp_b, zero_v_first_bus=True)["logits_last"].numpy()
            zl0a = run_rwkv7_forward(ids_b, last_pos=lp_b, ablate_layer=0, ablate_mode="zero_blk", preserve_v_first_on_l0_ko=False)["logits_last"].numpy()
            zl0k = run_rwkv7_forward(ids_b, last_pos=lp_b, ablate_layer=0, ablate_mode="zero_blk", preserve_v_first_on_l0_ko=True)["logits_last"].numpy()
            ids_ne, lp_ne = _encode_rwkv_batch([p["prompt"] for p in bs], prepend_eot=False)
            zne = run_rwkv7_forward(ids_ne, last_pos=lp_ne)["logits_last"].numpy()

            for ri in range(len(bs)):
                shift_reset_kls.append(kl_divergence_from_logits(z0[ri], zsh[ri])[0])
                vfirst_bus_kls.append(kl_divergence_from_logits(z0[ri], zvf[ri])[0])
                l0_full_kls.append(kl_divergence_from_logits(z0[ri], zl0a[ri])[0])
                l0_keep_vf_kls.append(kl_divergence_from_logits(z0[ri], zl0k[ri])[0])
                eot_with_kls.append(kl_divergence_from_logits(z0[ri], zne[ri])[0])

        doc_a, doc_b = build_long_context_carrier(target_chars=max(26000, max_kernel_tokens * 18))
        ids_a = encode_world(doc_a, prepend_eot=True)
        ids_b = encode_world(doc_b, prepend_eot=True)
        Tk = min(max_kernel_tokens, len(ids_a), len(ids_b))
        xa = torch.tensor([ids_a[:Tk]], dtype=torch.long)
        xb = torch.tensor([ids_b[:Tk]], dtype=torch.long)
        base_long = run_rwkv7_forward(xa, collect_live_operator=True)
        z_long = base_long["logits_last"][0].numpy()
        live_operator_profile = base_long["op_stats"]
        ffn_zero_profile = base_long["ffn_zero_pct"]
        ffn_contrib_profile = base_long["ffn_contrib_1e3_pct"]

        kl_by_lag: Dict[str, float] = {}
        active_lags = [int(d) for d in DEFAULT_LAGS if 1 <= int(d) <= max(1, Tk - 6)]
        for d in active_lags:
            xcf = xa.clone()
            s0 = max(1, (Tk - 1) - d - 3)
            xcf[:, s0 : s0 + 4] = xb[:, s0 : s0 + 4]
            zcf = run_rwkv7_forward(xcf)["logits_last"][0].numpy()
            kl_by_lag[str(d)] = round(kl_divergence_from_logits(z_long, zcf)[0], 7)

        nonlocal_lags = [d for d in active_lags if d >= 4]
        w_lags = np.array([max(kl_by_lag[str(d)], 0.0) for d in nonlocal_lags], dtype=np.float64)
        if float(w_lags.sum()) > 1e-12:
            cdf = np.cumsum(w_lags) / float(w_lags.sum())
            d50 = nonlocal_lags[min(int(np.searchsorted(cdf, 0.50)), len(nonlocal_lags) - 1)]
            d90 = nonlocal_lags[min(int(np.searchsorted(cdf, 0.90)), len(nonlocal_lags) - 1)]
        else:
            d50, d90 = 0, 0

        donor_deltas: List[List[Any]] = [[] for _ in range(n_layers)]
        hidden_all: List[List[np.ndarray]] = [[] for _ in range(n_layers)]
        final_h_all: List[np.ndarray] = []
        base_logits_list: List[np.ndarray] = []
        target_ids_all: List[int] = []
        final_top1_all: List[int] = []
        good_trap_ids: List[Tuple[int, int, float]] = []
        pivot_ratio_by_lang: Dict[str, List[np.ndarray]] = {"ru": [], "zh": [], "de": []}

        for b0 in range(0, n_used, batch_sz):
            bs = all_probes[b0 : b0 + batch_sz]
            B_cur = len(bs)
            d_mat, d_lp = _encode_rwkv_batch([p["donor_prompt"] for p in bs], prepend_eot=True)
            rd = run_rwkv7_forward(d_mat, last_pos=d_lp, collect_hidden=True)
            x0_all = F.layer_norm(emb_w[d_mat.cpu()].to(dev, dtype=torch.float32), (d_model,), ln0_w, ln0_b, eps=1e-5)
            x0_last = x0_all[torch.arange(B_cur, device=dev), d_lp.to(dev)].cpu().numpy()
            prev_h = x0_last
            for li in range(n_layers):
                cur_h = rd["hidden_list"][li]
                diff_h = cur_h - prev_h
                for r_i in range(B_cur):
                    donor_deltas[li].append(torch.from_numpy(diff_h[r_i]).float())
                prev_h = cur_h

        mean_deltas = [torch.stack(donor_deltas[li], dim=0).mean(dim=0) for li in range(n_layers)]

        for b0 in range(0, n_used, batch_sz):
            bs = all_probes[b0 : b0 + batch_sz]
            p_mat, p_lp = _encode_rwkv_batch([p["prompt"] for p in bs], prepend_eot=True)
            rc = run_rwkv7_forward(p_mat, last_pos=p_lp, collect_hidden=True)
            for r_i, pr in enumerate(bs):
                g_ids = encode_world(pr["good"], prepend_eot=False)
                b_ids = encode_world(pr["trap"], prepend_eot=False)
                gid = int(g_ids[0]) if g_ids else 1
                bid = int(b_ids[0]) if b_ids else 2
                z_np = rc["logits_last"][r_i].numpy().astype(np.float64)
                base_logits_list.append(z_np)
                target_ids_all.append(gid)
                final_top1_all.append(int(np.argmax(z_np)))
                good_trap_ids.append((gid, bid, float(z_np[gid] - z_np[bid])))
                for li in range(n_layers):
                    hidden_all[li].append(rc["hidden_list"][li][r_i])
                final_h_all.append(rc["final_h"][r_i])

                if pr["domain"] == "multilingual_pivot" and pr["lang"] in pivot_ratio_by_lang:
                    en_ids = encode_world(pr.get("en_pivot", " yes"), prepend_eot=False)
                    en_id = int(en_ids[0]) if en_ids else gid
                    h_stack = torch.from_numpy(np.stack([rc["hidden_list"][li][r_i] for li in range(n_layers)], axis=0)).to(dev, dtype=torch.float32)
                    lg_stack = project_logits_gpu(h_stack).numpy()
                    lp_stack = log_softmax_fp64(lg_stack)
                    pivot_ratio_by_lang[pr["lang"]].append((lp_stack[:, en_id] - lp_stack[:, gid]).astype(np.float64))

        lens_table = fit_and_eval_affine_tuned_lens(
            hidden_calib=[np.stack(hidden_all[li][:cal_split], axis=0) for li in range(n_layers)],
            final_h_calib=np.stack(final_h_all[:cal_split], axis=0),
            hidden_eval=[np.stack(hidden_all[li][cal_split:], axis=0) for li in range(n_layers)],
            target_ids_eval=np.asarray(target_ids_all[cal_split:], dtype=np.int64),
            final_top1_eval=np.asarray(final_top1_all[cal_split:], dtype=np.int64),
            project_logits_fn=lambda mat: project_logits_gpu(torch.from_numpy(mat).to(dev, dtype=torch.float32)).numpy(),
        )

        kl_res: List[List[float]] = [[] for _ in range(n_layers)]
        md_res: List[List[float]] = [[] for _ in range(n_layers)]
        kl_mean: List[List[float]] = [[] for _ in range(n_layers)]
        kl_zero: List[List[float]] = [[] for _ in range(n_layers)]
        kl_kstate: List[List[float]] = [[] for _ in range(n_layers)]
        kl_kout_att: List[List[float]] = [[] for _ in range(n_layers)]
        kl_kout_ffn: List[List[float]] = [[] for _ in range(n_layers)]
        kl_bonus: List[List[float]] = [[] for _ in range(n_layers)]
        hydra_imm: List[List[float]] = [[] for _ in range(n_layers)]
        hydra_fin_paired: List[List[float]] = [[] for _ in range(n_layers)]

        sec_cutoff = min(n_used, 64)
        for b0 in range(0, n_used, batch_sz):
            bs = all_probes[b0 : b0 + batch_sz]
            B_cur = len(bs)
            p_mat, p_lp = _encode_rwkv_batch([p["prompt"] for p in bs], prepend_eot=True)
            run_sec = b0 < sec_cutoff

            for li in range(n_layers):
                dv_b = torch.stack(donor_deltas[li][b0 : b0 + B_cur], dim=0)
                rr = run_rwkv7_forward(p_mat, last_pos=p_lp, ablate_layer=li, ablate_mode="resample_blk", donor_vec=dv_b)
                zr_np = rr["logits_last"].numpy()
                batch_fin = []
                for r_i in range(B_cur):
                    g_idx = b0 + r_i
                    kl_v, _ = kl_divergence_from_logits(base_logits_list[g_idx], zr_np[r_i])
                    kl_res[li].append(kl_v)
                    batch_fin.append(kl_v)
                    gid, bid, bm = good_trap_ids[g_idx]
                    md_res[li].append(bm - float(zr_np[r_i][gid] - zr_np[r_i][bid]))

                if run_sec and rr["imm_pert_h"] is not None:
                    zc_b = project_logits_gpu(torch.from_numpy(np.stack(hidden_all[li][b0 : b0 + B_cur], axis=0)).to(dev)).numpy()
                    zp_b = project_logits_gpu(rr["imm_pert_h"]).numpy()
                    for r_i in range(B_cur):
                        hydra_imm[li].append(kl_divergence_from_logits(zc_b[r_i], zp_b[r_i])[0])
                        hydra_fin_paired[li].append(batch_fin[r_i])

                    for mode_name, dv_m, acc in (
                        ("mean_blk", mean_deltas[li][None, :].expand(B_cur, -1), kl_mean[li]),
                        ("zero_blk", None, kl_zero[li]),
                        ("K_state", None, kl_kstate[li]),
                        ("K_out_att", None, kl_kout_att[li]),
                        ("K_out_ffn", None, kl_kout_ffn[li]),
                        ("ablate_bonus", None, kl_bonus[li]),
                    ):
                        rm = run_rwkv7_forward(p_mat, last_pos=p_lp, ablate_layer=li, ablate_mode=mode_name, donor_vec=dv_m)
                        zm_np = rm["logits_last"].numpy()
                        for r_i in range(B_cur):
                            acc.append(kl_divergence_from_logits(base_logits_list[b0 + r_i], zm_np[r_i])[0])

    raw_pvals = [sign_flip_pvalue(md_res[li], seed=seed + li) for li in range(n_layers)]
    bh_q, bh_sig = benjamini_hochberg_fdr(raw_pvals, q=0.01)
    causal_layers = []
    for li in range(n_layers):
        ci_kl = paired_bootstrap_ci(kl_res[li], n_boot=1000, seed=seed + li, cluster_ids=template_ids)
        ci_md = paired_bootstrap_ci(md_res[li], n_boot=1000, seed=seed + 1000 + li, cluster_ids=template_ids)
        imm_m = float(np.mean(hydra_imm[li])) if hydra_imm[li] else 0.0
        fin_p = float(np.mean(hydra_fin_paired[li])) if hydra_fin_paired[li] else ci_kl["mean"]
        hydra_r = round(max(0.0, 1.0 - fin_p / max(imm_m, 1e-6)), 4) if imm_m > 1e-5 else 0.0
        causal_layers.append(
            {
                "layer": li + 1,
                "resample_kl_ci95": ci_kl,
                "resample_margin_drop_ci95": ci_md,
                "mean_ablation_kl": round(float(np.mean(kl_mean[li])), 6) if kl_mean[li] else 0.0,
                "zero_ablation_kl_ref": round(float(np.mean(kl_zero[li])), 6) if kl_zero[li] else 0.0,
                "K_state_freeze_kl": round(float(np.mean(kl_kstate[li])), 6) if kl_kstate[li] else 0.0,
                "K_out_timemix_kl": round(float(np.mean(kl_kout_att[li])), 6) if kl_kout_att[li] else 0.0,
                "K_out_channelmix_kl": round(float(np.mean(kl_kout_ffn[li])), 6) if kl_kout_ffn[li] else 0.0,
                "ablate_rk_bonus_kl": round(float(np.mean(kl_bonus[li])), 6) if kl_bonus[li] else 0.0,
                "hydra_immediate_kl": round(imm_m, 6),
                "hydra_paired_final_kl": round(fin_p, 6),
                "hydra_self_repair_ratio": hydra_r,
                "bh_fdr_q": bh_q[li],
                "bh_significant_q001": bh_sig[li],
                "ffn_exact_zero_pct": ffn_zero_profile[li] if li < len(ffn_zero_profile) else None,
                "ffn_contrib_lt_1e3_pct": ffn_contrib_profile[li] if li < len(ffn_contrib_profile) else None,
            }
        )

    if raw_arrays_out is not None:
        raw_arrays_out["rwkv7_layer_resample_kl"] = np.asarray(kl_res, dtype=np.float64)
        raw_arrays_out["rwkv7_layer_margin_drop"] = np.asarray(md_res, dtype=np.float64)

    return {
        "scanner_module": "omri.instruments.layer_mri",
        "scanner_version": __version__,
        "model_id": model_label,
        "revision": revision,
        "architecture_class": "RWKV7_DPLR_TokenShift",
        "n_layers": n_layers,
        "hidden_size": d_model,
        "ffn_dim": ffn_dim,
        "vocab_size": vocab_size,
        "total_parameters": total_params,
        "bf16_weight_bytes": total_params * 2,
        "state_memory_hierarchy": state_memory_ledger,
        "chapter1_sufficient_state_and_bus_audit": {
            "two_prefix_s0_frozen_shift_kl": round(two_prefix_s0_shift_kl, 6),
            "constructive_2token_shift_non_sufficiency_kl": round(single_prefix_reset_kl, 6),
            "mid_sequence_shift_reset_kl_ci95": paired_bootstrap_ci(shift_reset_kls, seed=seed + 11),
            "v_first_bus_only_ablation_kl_ci95": paired_bootstrap_ci(vfirst_bus_kls, seed=seed + 22),
            "layer0_full_knockout_kl_ci95": paired_bootstrap_ci(l0_full_kls, seed=seed + 33),
            "layer0_knockout_preserving_vfirst_kl_ci95": paired_bootstrap_ci(l0_keep_vf_kls, seed=seed + 44),
            "prepend_endoftext_anchor_sensitivity_kl_ci95": paired_bootstrap_ci(eot_with_kls, seed=seed + 55),
            "token_shift_mu_total_channels": mu_count_total,
            "token_shift_mu_negative_channels": mu_neg_total,
            "token_shift_mu_gt1_channels": mu_gt1_total,
            "token_shift_mu_outside_0_1_pct": round(100.0 * mu_outside_01_total / max(mu_count_total, 1), 3),
            "token_shift_mu_per_layer": mu_layer_profiles,
            "live_dplr_operator_At_per_layer": live_operator_profile,
        },
        "n_probes_evaluated": n_used,
        "split_leakage_audit": splits.audit_certificate(),
        "b32_vs_b1_causal_invariance_max_logit_diff": b32_vs_b1_max_diff,
        "provenance": collect_provenance(resolved_revision=revision),
        "elapsed_sec": round(time.time() - t0, 2),
        "level1_spectral_ranks": layer_spectral,
        "level2_causal_memory_kernel": {
            "sequence_length_tokens": Tk,
            "patch_span_tokens": 4,
            "K_KL_nats": kl_by_lag,
            "effective_nonlocal_horizon_delta50": int(d50),
            "effective_nonlocal_horizon_delta90": int(d90),
        },
        "level3_raw_and_tuned_lens": lens_table,
        "level3_multilingual_en_pivot_logprob_gap": {
            lg: [round(float(v), 4) for v in np.mean(np.stack(arrs, axis=0), axis=0)]
            for lg, arrs in pivot_ratio_by_lang.items()
            if arrs
        },
        "level4_5_causal_knockout_and_sparsity": causal_layers,
        "multikey_passkey_retrieval_curve": (
            measure_multikey_passkey_curve(
                forward_logits_fn=lambda prs: [
                    z_row.numpy()
                    for i0 in range(0, len(prs), 2)
                    for z_row in run_rwkv7_forward(*_encode_rwkv_batch(prs[i0 : i0 + 2], prepend_eot=True))["logits_last"]
                ],
                encode_token_fn=lambda s: encode_world(s, prepend_eot=False) or [1],
                seed=splits.passkey_seed,
            )
            if eval_multikey_retrieval
            else None
        ),
    }

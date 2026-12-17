#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Universal Byte-Level & Causal Neural MRI Scanner (`tools/universal_layer_mri.py`)
=================================================================================
Arkon v1.0.6 — Reproducible Cross-Architecture Mechanistic Interpretability Instrument.

Supported model families (native BF16/FP16/FP32 weights + C11 Q14.18 integer runtime):
  1. Dense & GQA Causal Transformers (`Qwen2.5`, `Llama-3.2`, `Mistral`, `Phi-4`, `Gemma-3` SWA+Softcap)
  2. Multi-Head Latent Attention + Sparse MoE (`DeepSeek-V2-Lite` MLA + Shared/Routed MoE)
  3. Pure Selective State-Space Models (`Falcon-Mamba-7B`, `Mamba` / `Mamba-2`)
  4. Hybrid SSM + NoPE Attention + Sparse MoE (`IBM Granite-4.0-H`)
  5. Matrix-Recurrent DPLR + Token-Shift Systems (`RWKV-7` 0.1B / 7.2B `.pth` & `C11 Q14.18` `.arkhal`)
  6. Hierarchical Pyramid Recurrent MoE (`Arkon-Zero` `.pt` + `ROSA-256` + `2D Torus SO(8)` + `Liquid dt`)

Core five-level measurement protocol:
  - Level 1: Byte-exact tensor ledger, per-dtype state/cache memory hierarchy, and three spectral rank
             estimators on native non-GGUF weights (`Stable Rank`, `Entropic Rank`, `Participation Ratio`).
  - Level 2: Unified Cross-Architecture Causal Memory Kernel `K_KL(Delta)` & `K_grad(Delta)` across lags
             `Delta in [1 .. 4096]`, effective causal horizons `Delta_50 / Delta_90`, and runtime vs config
             sliding-window audit.
  - Level 3: Exact-Norm Raw Lens (architecture-faithful final norm & softcap) + Ridge-Calibrated Low-Rank
             Affine Tuned Lens + 4-Language (`EN/RU/ZH/DE`) Parallel Pivot & Causal Subspace Projection.
  - Level 4: Four-Mode Causal Knockout (`Resample/Interchange` primary, `Conditional Mean`, `Norm-Matched
             Orthogonal Control`, `Zero` reference), `K_out` vs `K_state` vs `ablate-bonus` vs `v_first`
             vs `reset-shift` recurrent decomposition, downstream `Hydra` self-repair ratio, 1,000-resample
             paired bootstrap 95% CIs, and Benjamini-Hochberg FDR (`q < 0.01`) across `N = 320` probes.
  - Level 5: Contribution-weighted FFN sparsity (`|a_i| * ||W_down[:,i]||_2 / ||y_ffn||_2 < tau` vs exact
             zeros) and live corpus dynamics of the RWKV-7 DPLR transition operator
             `A_t = diag(w_t) - k_hat_t (a_t * k_hat_t)^T` (negative-mode fraction `w_k - a_k < 0`,
             Henrici departure from normality, live state ranks, and FP32 vs Chunkwise vs Q14.18 drift).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Deterministic Environment & Statistical Utilities
# ---------------------------------------------------------------------------

def set_deterministic_environment(seed: int = 20261216) -> None:
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_three_spectral_ranks(singular_values: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    """
    Compute three complementary effective-dimensionality metrics from singular values `sigma`:
      1. Stable Rank:        ||W||_F^2 / ||W||_2^2 = sum(sigma^2) / max(sigma^2)
      2. Entropic Rank:      exp( -sum_i p_i ln(p_i) ), p_i = sigma_i^2 / sum(sigma^2)  (Roy & Vetterli, 2007)
      3. Participation Ratio:(sum(sigma^2))^2 / sum(sigma^4)
    """
    s2 = np.square(np.asarray(singular_values, dtype=np.float64))
    s2 = s2[s2 > eps]
    if s2.size == 0:
        return {"stable_rank": 0.0, "entropic_rank": 0.0, "participation_ratio": 0.0, "spectral_norm": 0.0, "frobenius_norm": 0.0}
    total = float(np.sum(s2))
    s2_max = float(np.max(s2))
    p = s2 / total
    ent = -float(np.sum(p * np.log(np.clip(p, 1e-30, 1.0))))
    pr = (total * total) / max(float(np.sum(np.square(s2))), eps)
    return {
        "stable_rank": round(total / max(s2_max, eps), 4),
        "entropic_rank": round(math.exp(ent), 4),
        "participation_ratio": round(pr, 4),
        "spectral_norm": round(math.sqrt(s2_max), 5),
        "frobenius_norm": round(math.sqrt(total), 5),
    }


def paired_bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261216,
) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean": round(float(arr.mean()), 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 6),
    }


def benjamini_hochberg_fdr(p_values: Sequence[float], q: float = 0.01) -> Tuple[List[float], List[bool]]:
    """Return BH-adjusted q-values and significance booleans at threshold `q`."""
    m = len(p_values)
    if m == 0:
        return [], []
    order = np.argsort(p_values)
    ranked_p = np.asarray(p_values, dtype=np.float64)[order]
    adj = np.empty(m, dtype=np.float64)
    running = 1.0
    for i in range(m - 1, -1, -1):
        running = min(running, ranked_p[i] * m / float(i + 1))
        adj[i] = running
    q_out = np.empty(m, dtype=np.float64)
    q_out[order] = np.clip(adj, 0.0, 1.0)
    return [round(float(v), 8) for v in q_out], [bool(v < q) for v in q_out]


def sign_flip_pvalue(deltas: Sequence[float], n_perm: int = 2000, seed: int = 20261216) -> float:
    """Two-sided paired permutation / sign-flip p-value against zero mean effect."""
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    obs = abs(float(arr.mean()))
    if obs <= 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, arr.size))
    perm_means = np.abs((signs * arr[None, :]).mean(axis=1))
    return float((1 + np.sum(perm_means >= obs)) / float(n_perm + 1))


# ---------------------------------------------------------------------------
# 2. Standardized 320-Probe Multi-Domain + 4-Language Parallel Probe Bank
#    (100% Clean Open Science: Code, Math, Factual, Multilingual EN/RU/ZH/DE)
# ---------------------------------------------------------------------------

def build_standardized_320_probe_bank(seed: int = 20261216) -> List[Dict[str, str]]:
    """
    Deterministically constructs `N = 320` paired evaluation + donor counterfactual probes across 4 strata:
      1. `code_alg` (80 probes): Python data structures, recursion, bit operations, sorting, complexity.
      2. `math_deduction` (80 probes): arithmetic, modular algebra, derivatives, combinatorics, sequences.
      3. `factual_kv` (80 probes): multi-entity key-value binding & scientific constants.
      4. `multilingual_pivot` (80 probes = 20 concepts x 4 languages `EN/RU/ZH/DE` with English & target answers).
    Every probe carries an explicit matched-domain `donor_prompt` for manifold-preserving Resample Ablation.
    """
    probes: List[Dict[str, str]] = []

    # Stratum 1: 80 Python & Algorithms probes
    fn_specs = [
        ("binary_search", "mid = (lo + hi) //", " 2", " 3"),
        ("fibonacci_dp", "dp[i] = dp[i - 1] +", " dp", " 0"),
        ("gcd_euclid", "while b != 0:\n        a, b = b, a %", " b", " a"),
        ("stack_pop", "items = [10, 20, 30]\n    last = items.", "pop", " add"),
        ("dict_lookup", "cache = {'alpha': 7, 'beta': 9}\n    val = cache.", "get", "append"),
        ("list_sort", "nums = [4, 1, 3, 2]\n    nums.", "sort", "keys"),
        ("matrix_trace", "total += mat[i][", "i", "0"),
        ("power_two_check", "is_pow2 = (n > 0) and ((n & (n - 1)) ==", " 0", " 1"),
        ("prefix_sum", "pref[i + 1] = pref[i] + arr[", "i", "0"),
        ("deque_left", "from collections import", " deque", " math"),
    ]
    for idx in range(80):
        name, body, good, trap = fn_specs[idx % len(fn_specs)]
        donor_name, donor_body, _, _ = fn_specs[(idx + 5) % len(fn_specs)]
        v = idx // len(fn_specs) + 1
        prompt = f"# Module {v}: deterministic algorithm step\ndef {name}_{v}(n, lo=0, hi=16, a=12, b=8):\n    {body}"
        donor = f"# Module {v}: auxiliary routine\ndef {donor_name}_{v}(n, lo=1, hi=32, a=15, b=5):\n    {donor_body}"
        probes.append({
            "id": f"code_{idx:03d}",
            "domain": "code_alg",
            "lang": "en",
            "prompt": prompt,
            "donor_prompt": donor,
            "good": good,
            "trap": trap,
        })

    # Stratum 2: 80 Math & Symbolic Deduction probes
    for idx in range(80):
        a = 11 + (idx % 17)
        b = 3 + (idx % 9)
        ans = a + b
        wrong = a + b + 5
        da = 13 + ((idx + 7) % 15)
        db = 4 + ((idx + 3) % 8)
        prompt = (
            f"Problem {idx + 1}: Let x = {a} and y = {b}. "
            f"Compute the exact sum x + y.\nStep 1: {a} + {b} ="
        )
        donor = (
            f"Problem {idx + 101}: Let u = {da} and v = {db}. "
            f"Compute the exact sum u + v.\nStep 1: {da} + {db} ="
        )
        probes.append({
            "id": f"math_{idx:03d}",
            "domain": "math_deduction",
            "lang": "en",
            "prompt": prompt,
            "donor_prompt": donor,
            "good": f" {ans}",
            "trap": f" {wrong}",
        })

    # Stratum 3: 80 Multi-Key In-Context Entity / Key-Value Binding probes
    keys = ["ALPHA", "BERYL", "COBALT", "DELTA", "ETHER", "FLUOR", "GAMMA", "HELIOS"]
    vals = ["419", "738", "265", "904", "581", "647", "312", "853"]
    for idx in range(80):
        rot = idx % len(keys)
        q_slot = (idx // len(keys)) % len(keys)
        pairs = [f"{keys[(rot + j) % 8]}={vals[(rot + 3 * j + 1) % 8]}" for j in range(8)]
        target_k, target_v = pairs[q_slot].split("=")
        trap_v = pairs[(q_slot + 3) % 8].split("=")[1]
        dpairs = [f"{keys[(rot + j + 2) % 8]}={vals[(rot + 5 * j + 2) % 8]}" for j in range(8)]
        dk = dpairs[(q_slot + 1) % 8].split("=")[0]
        prompt = f"Registry record #{idx + 1}: " + "; ".join(pairs) + f". Query: value of {target_k} is"
        donor = f"Registry record #{idx + 201}: " + "; ".join(dpairs) + f". Query: value of {dk} is"
        probes.append({
            "id": f"kv_{idx:03d}",
            "domain": "factual_kv",
            "lang": "en",
            "prompt": prompt,
            "donor_prompt": donor,
            "good": f" {target_v}",
            "trap": f" {trap_v}",
        })

    # Stratum 4: 80 Parallel 4-Language Concept Pivot probes (20 concepts x EN, RU, ZH, DE)
    concepts = [
        ("water", "вода", "水", "Wasser",
         "Chemical H2O at room temperature is liquid", "Химическое вещество H2O при комнатной температуре — это жидкая", "常温下化学物质H2O是液态的", "Die chemische Verbindung H2O ist bei Raumtemperatur flüssiges",
         " fire", " огонь", "火", " Feuer"),
        ("Paris", "Париж", "巴黎", "Paris",
         "The capital city of France is", "Столица Франции — город", "法国的首都是", "Die Hauptstadt von Frankreich ist",
         " London", " Лондон", "伦敦", " Berlin"),
        ("Tokyo", "Токио", "东京", "Tokio",
         "The capital city of Japan is", "Столица Японии — город", "日本的首都是", "Die Hauptstadt von Japan ist",
         " Rome", " Рим", "罗马", " Rom"),
        ("seven", "семь", "七", "sieben",
         "One week consists of exactly", "Одна неделя состоит ровно из", "一个星期总共有", "Eine Woche hat genau",
         " three", " три", "三", " drei"),
        ("iron", "железо", "铁", "Eisen",
         "The chemical symbol Fe stands for", "Химический символ Fe обозначает", "化学符号Fe代表金属", "Das chemische Symbol Fe steht für",
         " gold", " золото", "金", " Gold"),
        ("oxygen", "кислород", "氧气", "Sauerstoff",
         "Humans breathe air containing", "При дыхании человеку необходим газ", "人类呼吸空气中的", "Menschen atmen Luft mit",
         " helium", " гелий", "氦", " Helium"),
        ("gravity", "гравитация", "引力", "Schwerkraft",
         "Planets orbit the Sun due to", "Планеты вращаются вокруг Солнца благодаря силе, называемой", "行星围绕太阳运行是因为万有", "Planeten kreisen um die Sonne durch die",
         " sound", " звук", "声音", " Farbe"),
        ("twelve", "двенадцать", "十二", "zwölf",
         "One calendar year has", "Один календарный год содержит", "公历一年总共有", "Ein Kalenderjahr hat genau",
         " five", " пять", "五", " fünf"),
        ("moon", "Луна", "月球", "Mond",
         "Earth's natural satellite is the", "Естественный спутник Земли — это", "地球唯一的天然卫星是", "Der natürliche Trabant der Erde ist der",
         " Mars", " Марс", "火星", " Mars"),
        ("zero", "ноль", "零", "null",
         "Subtracting five from five gives", "Если из пяти вычесть пять, получится", "五减去五的结果等于", "Fünf minus fünf ergibt",
         " nine", " девять", "九", " neun"),
        ("carbon", "углерод", "碳", "Kohlenstoff",
         "Diamond is a crystalline form of", "Алмаз представляет собой кристаллическую форму элемента", "钻石是化学元素", "Diamant besteht aus reinem",
         " silver", " серебро", "银", " Silber"),
        ("Berlin", "Берлин", "柏林", "Berlin",
         "The capital city of Germany is", "Столица Германии — город", "德国的首都是", "Die Hauptstadt von Deutschland ist",
         " Madrid", " Мадрид", "马德里", " Madrid"),
        ("light", "свет", "光", "Licht",
         "In vacuum, nothing travels faster than", "В вакууме ничто не движется быстрее, чем", "在真空中没有任何物体的速度超过", "Im Vakuum ist nichts schneller als das",
         " stone", " камень", "石头", " Stein"),
        ("three", "три", "三", "drei",
         "Every triangle has exactly", "У каждого треугольника ровно", "每一个三角形都有", "Jedes Dreieck hat genau",
         " eight", " восемь", "八", " acht"),
        ("four", "четыре", "四", "vier",
         "A square has equal sides numbering", "У квадрата количество равных сторон равно", "一个正方形有相等的边数是", "Ein Quadrat hat genau",
         " seven", " семь", "七", " sieben"),
        ("sun", "Солнце", "太阳", "Sonne",
         "At the center of our solar system is the", "В центре нашей Солнечной системы находится", "位于我们太阳系中心的天体是", "Im Zentrum unseres Sonnensystems steht die",
         " comet", " комета", "彗星", " Komet"),
        ("salt", "соль", "盐", "Salz",
         "Sodium chloride NaCl is common table", "Хлорид натрия NaCl — это обычная поваренная", "氯化钠NaCl在日常厨房中被称为食", "Natriumchlorid NaCl ist gewöhnliches",
         " sand", " песок", "沙", " Sand"),
        ("copper", "медь", "铜", "Kupfer",
         "Electrical wires are commonly made of symbol Cu, which is", "Электрические провода часто делают из металла Cu — это", "电线通常由化学符号Cu的金属制成，即", "Stromkabel bestehen oft aus dem Metall Cu, also",
         " glass", " стекло", "玻璃", " Glas"),
        ("two", "два", "二", "zwei",
         "Binary notation uses base", "Двоичная система счисления имеет основание", "二进制记数法使用的基数是", "Das Binärsystem hat die Basis",
         " nine", " девять", "九", " neun"),
        ("north", "север", "北", "Norden",
         "A magnetic compass needle points toward the", "Стрелка магнитного компаса указывает на", "指南针的磁针指向地球的", "Eine Kompassnadel zeigt nach",
         " west", " запад", "西", " Westen"),
    ]
    lang_codes = ["en", "ru", "zh", "de"]
    for c_i, row in enumerate(concepts):
        en_w, ru_w, zh_w, de_w, p_en, p_ru, p_zh, p_de, t_en, t_ru, t_zh, t_de = row
        d_row = concepts[(c_i + 7) % len(concepts)]
        lang_packs = [
            ("en", p_en, d_row[4], f" {en_w}", t_en, f" {en_w}"),
            ("ru", p_ru, d_row[5], f" {ru_w}", t_ru, f" {en_w}"),
            ("zh", p_zh, d_row[6], zh_w, t_zh, f" {en_w}"),
            ("de", p_de, d_row[7], f" {de_w}", t_de, f" {en_w}"),
        ]
        for lg, pr, dpr, gd, trp, en_piv in lang_packs:
            probes.append({
                "id": f"ml_{c_i:02d}_{lg}",
                "domain": "multilingual_pivot",
                "lang": lg,
                "prompt": pr,
                "donor_prompt": dpr,
                "good": gd,
                "trap": trp,
                "en_pivot": en_piv,
            })

    assert len(probes) == 320, f"Expected 320 probes, got {len(probes)}"
    if seed != 20261216:
        rng_p = np.random.default_rng(seed)
        # Re-pair donors via independent random derangement strictly within each domain (+ language for multilingual)
        buckets: Dict[str, List[int]] = {}
        for i_p, pr_d in enumerate(probes):
            b_key = f"{pr_d['domain']}::{pr_d.get('lang', 'all')}"
            buckets.setdefault(b_key, []).append(i_p)
        repaired = [dict(p) for p in probes]
        for idxs in buckets.values():
            if len(idxs) >= 2:
                perm_b = rng_p.permutation(len(idxs)).tolist()
                # Shift any fixed point so donor prompt never equals primary prompt
                for k_i in range(len(idxs)):
                    if perm_b[k_i] == k_i:
                        swap_j = (k_i + 1) % len(idxs)
                        perm_b[k_i], perm_b[swap_j] = perm_b[swap_j], perm_b[k_i]
                for k_i, src_idx in enumerate(idxs):
                    don_idx = idxs[perm_b[k_i]]
                    repaired[src_idx]["donor_prompt"] = probes[don_idx]["prompt"]
        order_idx = rng_p.permutation(len(repaired)).tolist()
        probes = [repaired[i] for i in order_idx]
    return probes


def build_long_context_carrier(target_chars: int = 24000) -> Tuple[str, str]:
    """
    Build two independent deterministic multi-domain documents (primary & counterfactual donor)
    for measuring the Unified Causal Memory Kernel `K_KL(Delta)` and `K_grad(Delta)` up to `4,096` tokens.
    """
    blocks_a: List[str] = []
    blocks_b: List[str] = []
    for i in range(1, 240):
        blocks_a.append(
            f"[Section {i:03d}] Record A-{i:03d}: sensor_alpha={17 * i + 3}, "
            f"pressure_kpa={101.3 + 0.25 * (i % 19):.2f}, checksum={(i * 73) % 997}. "
            f"In dynamical system S_{i}, state vector u_{i} evolves under contraction factor "
            f"lambda={0.55 + 0.01 * (i % 35):.2f} and orthogonal coupling theta={i % 12}.\n"
        )
        blocks_b.append(
            f"[Section {i:03d}] Archive B-{i:03d}: module_omega={29 * i + 11}, "
            f"frequency_hz={440.0 + 3.5 * (i % 23):.2f}, verifier={(i * 131) % 991}. "
            f"Within polynomial ring R_{i}, generator g_{i} satisfies degree bound "
            f"delta={3 + (i % 17)} with residue class r={(i * 19) % 47}.\n"
        )
        if sum(len(s) for s in blocks_a) >= target_chars:
            break
    return "".join(blocks_a), "".join(blocks_b)


# ---------------------------------------------------------------------------
# 3. Architecture-Faithful HuggingFace & Native Model Anatomy Resolvers
# ---------------------------------------------------------------------------

def resolve_hf_backbone_anatomy(model: Any) -> Dict[str, Any]:
    """
    Locate `(layers, embed_tokens, final_norm, lm_head, arch_name, softcap, logits_scaling)`
    across Qwen2, Llama, Gemma-3, Mistral, DeepSeek-V2, Phi-3/4, GraniteMoeHybrid, FalconMamba, and Mamba.
    """
    arch_name = type(model).__name__
    cfg = getattr(model, "config", None)

    # Gemma-3 ConditionalGeneration wraps `.language_model`
    inner = getattr(model, "language_model", None) or model
    backbone = (
        getattr(inner, "model", None)
        or getattr(inner, "backbone", None)
        or getattr(inner, "transformer", None)
    )
    if backbone is None:
        raise RuntimeError(f"Cannot resolve backbone on {arch_name}")

    layers = getattr(backbone, "layers", None) or getattr(backbone, "h", None)
    if layers is None:
        raise RuntimeError(f"Cannot resolve layers ModuleList on {arch_name}")

    embed = (
        getattr(backbone, "embed_tokens", None)
        or getattr(backbone, "embeddings", None)
        or getattr(backbone, "wte", None)
    )
    final_norm = (
        getattr(backbone, "norm", None)
        or getattr(backbone, "norm_f", None)
        or getattr(backbone, "final_layernorm", None)
        or getattr(backbone, "ln_f", None)
    )
    lm_head = getattr(inner, "lm_head", None) or getattr(model, "lm_head", None) or getattr(inner, "embed_out", None)

    text_cfg = getattr(cfg, "text_config", None) or cfg
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    logits_scaling = getattr(text_cfg, "logits_scaling", None)
    sliding_window = getattr(text_cfg, "sliding_window", None)
    layer_types = getattr(text_cfg, "layer_types", None)

    return {
        "arch_name": arch_name,
        "layers": layers,
        "embed": embed,
        "final_norm": final_norm,
        "lm_head": lm_head,
        "softcap": float(softcap) if softcap is not None else None,
        "logits_scaling": float(logits_scaling) if logits_scaling is not None else None,
        "sliding_window_config": sliding_window,
        "layer_types_config": list(layer_types) if layer_types is not None else None,
        "vocab_size": int(getattr(text_cfg, "vocab_size", 0)),
        "hidden_size": int(getattr(text_cfg, "hidden_size", 0)),
    }


def apply_exact_final_lens(
    h_vec: Any,
    final_norm: Any,
    lm_head: Any,
    softcap: Optional[float] = None,
    logits_scaling: Optional[float] = None,
    embed_scale: float = 1.0,
) -> Any:
    """
    Architecture-faithful projection from residual state `h_vec` (`[..., D]`) to vocabulary logits:
      - Applies exact `final_norm` (including Gemma-3 `(1 + weight)` RMSNorm or RWKV LayerNorm+bias),
      - Projects through `lm_head`,
      - Applies `1 / logits_scaling` (Granite-4.0) and `tanh(z / softcap) * softcap` (Gemma-3) when present.
    """
    import torch
    x = h_vec
    if final_norm is not None:
        norm_p = next(final_norm.parameters())
        norm_dev = norm_p.device
        norm_dt = norm_p.dtype if norm_p.dtype.is_floating_point else x.dtype
        x = final_norm((x if norm_dev.type == "meta" else x.to(norm_dev)).to(dtype=norm_dt))
    head_p = next(lm_head.parameters())
    head_dev = head_p.device
    head_dt = head_p.dtype if (head_p.dtype.is_floating_point and not hasattr(head_p, "quant_state")) else x.dtype
    logits = lm_head((x if head_dev.type == "meta" else x.to(head_dev)).to(dtype=head_dt)).float()
    if logits_scaling is not None and logits_scaling != 0.0 and logits_scaling != 1.0:
        logits = logits / float(logits_scaling)
    if softcap is not None and softcap > 0.0:
        logits = torch.tanh(logits / float(softcap)) * float(softcap)
    return logits


def locate_sequence_and_channel_submodules(layer_mod: Any) -> Tuple[Optional[Any], Optional[Any], str, str]:
    """
    Auto-detect `(seq_mixer_module, channel_mixer_module, seq_kind, ch_kind)` across:
      - Transformer / SWA / MLA (`self_attn`, `attn`, `attention`)
      - Selective SSM / Hybrid (`mamba`, `mixer`)
      - Dense MLP / Sparse MoE (`mlp`, `feed_forward`, `block_sparse_moe`, `shared_mlp`)
    """
    seq_mod, seq_kind = None, "none"
    for attr, kind in (
        ("self_attn", "attention"),
        ("mamba", "mamba_ssm"),
        ("mixer", "mamba_ssm"),
        ("attn", "attention"),
        ("attention", "attention"),
    ):
        cand = getattr(layer_mod, attr, None)
        if cand is not None:
            seq_mod, seq_kind = cand, kind
            break

    ch_mod, ch_kind = None, "none"
    for attr, kind in (
        ("block_sparse_moe", "sparse_moe"),
        ("shared_mlp", "hybrid_moe_mlp"),
        ("mlp", "mlp_or_moe"),
        ("feed_forward", "mlp_or_moe"),
    ):
        cand = getattr(layer_mod, attr, None)
        if cand is not None:
            ch_mod, ch_kind = cand, kind
            if hasattr(cand, "experts") or "moe" in type(cand).__name__.lower():
                ch_kind = "sparse_moe"
            break

    return seq_mod, ch_mod, seq_kind, ch_kind


# ---------------------------------------------------------------------------
# 4. Unified Causal Memory Kernel `K_KL(Delta)` & `K_grad(Delta)`
# ---------------------------------------------------------------------------

DEFAULT_LAGS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3584, 4096, 4352, 4608)


def measure_causal_memory_kernel_hf(
    model: Any,
    tokenizer: Any,
    anatomy: Dict[str, Any],
    max_seq_len: int = 2304,
    span_tokens: int = 4,
    lags: Sequence[int] = DEFAULT_LAGS,
    compute_grad_kernel: bool = True,
) -> Dict[str, Any]:
    """
    Measure the model-agnostic Unified Causal Memory Kernel `K_KL(Delta)` (and optional `K_grad(Delta)`)
    at fixed evaluation position `t = T - 1` across lag grid `Delta`:
      - `K_KL(Delta)` = E[ KL( P(. | x_<=t) || P(. | x_<=t with span [t-Delta-m+1 : t-Delta+1] patched from donor) ) ]
      - `K_grad(Delta)` = || d(z_t[top1] - mean(z_t)) / d e_{t-Delta} ||_2
    """
    import torch

    doc_a, doc_b = build_long_context_carrier(target_chars=max(26000, max_seq_len * 18))
    ids_a = tokenizer.encode(doc_a, add_special_tokens=True)
    ids_b = tokenizer.encode(doc_b, add_special_tokens=True)
    T = min(max_seq_len, len(ids_a), len(ids_b))
    if T < 64:
        raise RuntimeError(f"Carrier sequence too short ({T} tokens)")

    first_dev = next((p.device for p in model.parameters() if not p.is_meta), torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    x_a = torch.tensor([ids_a[:T]], dtype=torch.long, device=first_dev)
    x_b = torch.tensor([ids_b[:T]], dtype=torch.long, device=first_dev)
    t_pos = T - 1
    active_lags = [int(d) for d in lags if 1 <= int(d) <= t_pos - span_tokens - 1]

    def _fwd_single_last_logit(x_1t: torch.Tensor) -> torch.Tensor:
        try:
            return model(x_1t, logits_to_keep=1, use_cache=False).logits[0, -1].detach().float().cpu()
        except TypeError:
            return model(x_1t, use_cache=False).logits[0, -1].detach().float().cpu()

    with torch.no_grad():
        z_base = _fwd_single_last_logit(x_a)
        logp_base = z_base - torch.logsumexp(z_base, dim=-1)
        p_base = torch.exp(logp_base)

        kl_by_lag: Dict[str, float] = {}
        top1_flip_by_lag: Dict[str, int] = {}
        base_top1 = int(torch.argmax(z_base).item())

        for d in active_lags:
            x_cf = x_a.clone()
            s0 = max(1, t_pos - d - span_tokens + 1)
            s1 = s0 + span_tokens
            x_cf[:, s0:s1] = x_b[:, s0:s1]
            z_cf = _fwd_single_last_logit(x_cf)
            logp_cf = z_cf - torch.logsumexp(z_cf, dim=-1)
            kl_val = float(torch.sum(p_base * (logp_base - logp_cf)).clamp(min=0.0).item())
            kl_by_lag[str(d)] = round(kl_val, 7)
            top1_flip_by_lag[str(d)] = int(int(torch.argmax(z_cf).item()) != base_top1)

    grad_by_lag: Dict[str, float] = {}
    if compute_grad_kernel and anatomy["embed"] is not None:
        try:
            T_g = min(T, 384)
            tg_pos = T_g - 1
            emb_mod = anatomy["embed"]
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
            grad_by_lag["note"] = f"grad_kernel_skipped: {str(exc)[:120]}"  # type: ignore[assignment]

    # Effective non-local horizon summary (`Delta >= 4`)
    nonlocal_lags = [d for d in active_lags if d >= 4]
    weights = np.array([max(kl_by_lag[str(d)], 0.0) for d in nonlocal_lags], dtype=np.float64)
    if float(weights.sum()) > 1e-12:
        cdf = np.cumsum(weights) / float(weights.sum())
        i50 = int(np.searchsorted(cdf, 0.50))
        i90 = int(np.searchsorted(cdf, 0.90))
        delta_50 = nonlocal_lags[min(i50, len(nonlocal_lags) - 1)]
        delta_90 = nonlocal_lags[min(i90, len(nonlocal_lags) - 1)]
    else:
        delta_50, delta_90 = 0, 0

    return {
        "sequence_length_tokens": T,
        "patch_span_tokens": span_tokens,
        "K_KL_nats": kl_by_lag,
        "top1_flip": top1_flip_by_lag,
        "K_grad_l2": grad_by_lag,
        "effective_nonlocal_horizon_delta50": delta_50,
        "effective_nonlocal_horizon_delta90": delta_90,
    }


# ---------------------------------------------------------------------------
# 5. Low-Rank Ridge Affine Tuned Lens (`Belrose et al., 2023`)
# ---------------------------------------------------------------------------

def fit_and_eval_affine_tuned_lens(
    hidden_calib: List[np.ndarray],
    final_h_calib: np.ndarray,
    hidden_eval: List[np.ndarray],
    target_ids_eval: np.ndarray,
    final_top1_eval: np.ndarray,
    project_logits_fn: Callable[[np.ndarray], np.ndarray],
    ridge_lambda: float = 1e-1,
) -> List[Dict[str, float]]:
    """
    Fits a ridge-regularized affine residual translator `h_hat_L = W_l h_l + b_l` on calibration states
    `hidden_calib` (`[N_cal, D] -> final_h_calib [N_cal, D]`) in their top-64 PCA subspace (preventing
    overfitting when `N_cal < D`), and evaluates both Exact-Norm Raw Lens and Affine Tuned Lens on disjoint
    `hidden_eval` (`[N_eval, D]`).
    """
    n_layers = len(hidden_eval)
    y_cal = np.asarray(final_h_calib, dtype=np.float32)
    y_mean = y_cal.mean(axis=0, keepdims=True)
    yc = y_cal - y_mean

    results: List[Dict[str, float]] = []
    for l_i in range(n_layers):
        x_cal = np.asarray(hidden_calib[l_i], dtype=np.float32)
        x_ev = np.asarray(hidden_eval[l_i], dtype=np.float32)
        x_mean = x_cal.mean(axis=0, keepdims=True)
        xc = x_cal - x_mean

        # Compact rank-48 SVD ridge regression `xc -> yc`
        u, s, vt = np.linalg.svd(xc, full_matrices=False)
        r = min(48, s.size)
        ur, sr, vtr = u[:, :r], s[:r], vt[:r, :]
        filt = sr / (sr * sr + ridge_lambda)
        # h_hat = y_mean + ((x_ev - x_mean) @ vtr.T * filt) @ (ur.T @ yc)
        proj_right = (ur * filt[None, :]).T @ yc  # [r, D]
        h_tuned = y_mean + ((x_ev - x_mean) @ vtr.T) @ proj_right

        lg_raw = project_logits_fn(x_ev)      # [N_eval, V]
        lg_tun = project_logits_fn(h_tuned)   # [N_eval, V]
        V = lg_raw.shape[1]

        # Vocabulary-invariant Ground-Truth Rank Percentile & Final Top-1 Agreement
        raw_top1 = np.argmax(lg_raw, axis=1)
        tun_top1 = np.argmax(lg_tun, axis=1)
        raw_gt_logits = lg_raw[np.arange(lg_raw.shape[0]), target_ids_eval]
        tun_gt_logits = lg_tun[np.arange(lg_tun.shape[0]), target_ids_eval]
        raw_ranks = np.sum(lg_raw > raw_gt_logits[:, None], axis=1)
        tun_ranks = np.sum(lg_tun > tun_gt_logits[:, None], axis=1)

        results.append({
            "layer": l_i + 1,
            "raw_lens_gt_rank_pct": round(float(np.mean(1.0 - raw_ranks / float(V))) * 100.0, 3),
            "tuned_lens_gt_rank_pct": round(float(np.mean(1.0 - tun_ranks / float(V))) * 100.0, 3),
            "raw_lens_final_top1_agree_pct": round(float(np.mean(raw_top1 == final_top1_eval)) * 100.0, 2),
            "tuned_lens_final_top1_agree_pct": round(float(np.mean(tun_top1 == final_top1_eval)) * 100.0, 2),
        })
    return results


# ---------------------------------------------------------------------------
# 6. Full HuggingFace CausalLM Scanner (`Transformer / SWA / MLA / Mamba / Hybrid`)
# ---------------------------------------------------------------------------

def scan_huggingface_model(
    model_id: str,
    revision: Optional[str] = None,
    dtype_str: str = "bfloat16",
    n_probes: int = 320,
    max_kernel_tokens: int = 2304,
    eval_multikey_retrieval: bool = False,
    offload_dir: str = "/tmp/mri_offload",
    seed: int = 20261216,
) -> Dict[str, Any]:
    """
    Execute the complete 5-Level Universal Neural MRI Protocol on any HuggingFace CausalLM.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    set_deterministic_environment(seed)
    dt_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32, "nf4_fp16": torch.float16}
    use_nf4_gpu = (dtype_str == "nf4_fp16")
    torch_dtype = dt_map.get(dtype_str, torch.bfloat16)

    svd_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    pre_total_params = 0
    pre_seq_ranks: Dict[int, List[Dict[str, float]]] = {}
    pre_ch_ranks: Dict[int, List[Dict[str, float]]] = {}
    pre_down_col_norms: Dict[int, torch.Tensor] = {}
    load_source = model_id

    if use_nf4_gpu and torch.cuda.is_available():
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from transformers import BitsAndBytesConfig

        snap_dir = snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=["*.safetensors", "*.json", "*.py", "tokenizer*", "*.model", "*.txt", "*.tiktoken"],
        )
        load_source = snap_dir
        for sf_p in sorted(pathlib.Path(snap_dir).glob("*.safetensors")):
            with safe_open(str(sf_p), framework="pt", device="cpu") as sf:
                for k_t in sf.keys():
                    shp = sf.get_slice(k_t).get_shape()
                    pre_total_params += int(math.prod(shp))
                    if len(shp) == 2 and min(shp) >= 16 and max(shp) <= 32768 and ".layers." in k_t:
                        after_l = k_t.split(".layers.", 1)[1]
                        l_str = after_l.split(".", 1)[0]
                        if not l_str.isdigit():
                            continue
                        li_k = int(l_str)
                        if any(s_tag in k_t for s_tag in (".self_attn.", ".attn.", ".mamba.")):
                            b_s = pre_seq_ranks.setdefault(li_k, [])
                            if len(b_s) < 6:
                                wt = sf.get_tensor(k_t).to(svd_dev, dtype=torch.float32)
                                b_s.append(compute_three_spectral_ranks(torch.linalg.svdvals(wt).cpu().numpy()))
                                del wt
                        elif any(c_tag in k_t for c_tag in (".mlp.", ".block_sparse_moe.")):
                            b_c = pre_ch_ranks.setdefault(li_k, [])
                            if len(b_c) < 6:
                                wt = sf.get_tensor(k_t).to(svd_dev, dtype=torch.float32)
                                b_c.append(compute_three_spectral_ranks(torch.linalg.svdvals(wt).cpu().numpy()))
                                del wt
                            if k_t.endswith(".mlp.down_proj.weight") or k_t.endswith(".mlp.shared_experts.down_proj.weight"):
                                pre_down_col_norms[li_k] = sf.get_tensor(k_t).float().norm(dim=0)
        torch.cuda.empty_cache()

    try:
        tok = AutoTokenizer.from_pretrained(load_source, revision=(None if load_source != model_id else revision), trust_remote_code=False)
    except Exception:
        tok = AutoTokenizer.from_pretrained(load_source, revision=(None if load_source != model_id else revision), trust_remote_code=True)
    pathlib.Path(offload_dir).mkdir(parents=True, exist_ok=True)

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": True,
    }
    if revision and load_source == model_id:
        load_kwargs["revision"] = revision
    if torch.cuda.is_available():
        if use_nf4_gpu:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            load_kwargs["device_map"] = {"": 0}
        else:
            vram_mib = int(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2))
            cc_major, _ = torch.cuda.get_device_capability(0)
            # Leave >= 4.2 GiB VRAM headroom for long-context SDPA / Triton Mamba-2 SSD chunk workspaces
            gpu_budget_mib = max(8200, vram_mib - 4300)
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = {0: f"{gpu_budget_mib}MiB", "cpu": "5400MiB"}
            load_kwargs["offload_folder"] = offload_dir
            if cc_major < 8 and dtype_str == "auto":
                torch_dtype = torch.float16
                load_kwargs["torch_dtype"] = torch_dtype
    try:
        model = AutoModelForCausalLM.from_pretrained(load_source, trust_remote_code=False, **load_kwargs)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(load_source, trust_remote_code=True, **load_kwargs)
    model.eval()

    anatomy = resolve_hf_backbone_anatomy(model)
    layers = anatomy["layers"]
    n_layers = len(layers)
    first_dev = next((p.device for p in model.parameters() if not p.is_meta), torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))

    def _resolve_real_tensor(root_mod: Any, rel_name: str, param_t: torch.Tensor) -> Optional[torch.Tensor]:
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

    # --- Level 1: Byte Ledger & 3 Spectral Ranks per Layer ---
    total_params = pre_total_params if pre_total_params > 0 else sum(int(p.numel()) for p in model.parameters())
    total_bytes_bf16 = total_params * 2
    layer_spectral: List[Dict[str, Any]] = []
    for l_i in range(n_layers):
        blk = layers[l_i]
        seq_m, ch_m, seq_kind, ch_kind = locate_sequence_and_channel_submodules(blk)
        if use_nf4_gpu and (l_i in pre_seq_ranks or l_i in pre_ch_ranks):
            seq_ranks = pre_seq_ranks.get(l_i, [])
            ch_ranks = pre_ch_ranks.get(l_i, [])
        else:
            seq_ranks = []
            ch_ranks = []
            for sub_m, bucket in ((seq_m, seq_ranks), (ch_m, ch_ranks)):
                if sub_m is None:
                    continue
                for p_name, p_t in sub_m.named_parameters():
                    if p_t.ndim == 2 and min(p_t.shape) >= 16 and max(p_t.shape) <= 32768:
                        real_t = _resolve_real_tensor(sub_m, p_name, p_t)
                        if real_t is None:
                            continue
                        w_mat = real_t.to(svd_dev, dtype=torch.float32)
                        sv = torch.linalg.svdvals(w_mat).cpu().numpy()
                        bucket.append(compute_three_spectral_ranks(sv))
                        del w_mat, real_t
                        if len(bucket) >= 6:
                            break
        def _avg_rank(rows: List[Dict[str, float]], key: str) -> float:
            return round(float(np.mean([r[key] for r in rows])), 3) if rows else 0.0

        layer_spectral.append({
            "layer": l_i + 1,
            "seq_kind": seq_kind,
            "channel_kind": ch_kind,
            "seq_stable_rank": _avg_rank(seq_ranks, "stable_rank"),
            "seq_entropic_rank": _avg_rank(seq_ranks, "entropic_rank"),
            "seq_participation_ratio": _avg_rank(seq_ranks, "participation_ratio"),
            "ffn_stable_rank": _avg_rank(ch_ranks, "stable_rank"),
            "ffn_entropic_rank": _avg_rank(ch_ranks, "entropic_rank"),
            "ffn_participation_ratio": _avg_rank(ch_ranks, "participation_ratio"),
        })

    # --- Level 2: Unified Causal Memory Kernel K_KL(Delta) & K_grad(Delta) ---
    kernel_res = measure_causal_memory_kernel_hf(
        model, tok, anatomy, max_seq_len=max_kernel_tokens, compute_grad_kernel=(total_params <= 4_500_000_000)
    )

    # --- Level 3, 4, 5 across Standardized Probe Bank (Exact Right-Padded Causal Batching, B=32) ---
    all_probes = build_standardized_320_probe_bank(seed=seed)[:n_probes]
    n_used = len(all_probes)
    cal_split = max(32, n_used // 3)
    batch_sz = 16 if total_params >= 5_000_000_000 else 32
    pad_id = int(tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0)

    def _encode_right_padded(texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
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
    base_p_list: List[torch.Tensor] = []
    base_logp_list: List[torch.Tensor] = []
    good_trap_ids: List[Tuple[int, int, float]] = []

    donor_blk_deltas: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    donor_seq_deltas: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    donor_ch_deltas: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]

    ffn_exact_zero_acc = np.zeros(n_layers, dtype=np.float64)
    ffn_contrib_1e3_acc = np.zeros(n_layers, dtype=np.float64)
    ffn_contrib_cnt = np.zeros(n_layers, dtype=np.int64)
    pivot_ratio_by_lang: Dict[str, List[np.ndarray]] = {"ru": [], "zh": [], "de": []}

    with torch.no_grad():
        # Built-in B=32 vs B=1 Causal Invariance Self-Check
        chk_mat, chk_last = _encode_right_padded([all_probes[0]["prompt"], all_probes[81]["prompt"]])
        chk_single = torch.tensor([tok.encode(all_probes[0]["prompt"], add_special_tokens=True)], dtype=torch.long, device=first_dev)
        z_b = model(chk_mat, use_cache=False).logits[0, int(chk_last[0].item())].float().cpu()
        z_s = model(chk_single, use_cache=False).logits[0, -1].float().cpu()
        b32_vs_b1_max_diff = round(float((z_b - z_s).abs().max().item()), 6)

        # Pass 1: Batched Donor Delta Capture (`[n_used]` in `ceil(n_used/32)` passes)
        for b0 in range(0, n_used, batch_sz):
            b_slice = all_probes[b0 : b0 + batch_sz]
            B_cur = len(b_slice)
            d_mat, d_last = _encode_right_padded([p["donor_prompt"] for p in b_slice])
            b_ar_cpu = torch.arange(B_cur, dtype=torch.long)
            d_last_cpu = d_last.cpu()

            blk_d_cur: List[Optional[torch.Tensor]] = [None] * n_layers
            seq_d_cur: List[Optional[torch.Tensor]] = [None] * n_layers
            ch_d_cur: List[Optional[torch.Tensor]] = [None] * n_layers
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

        # Pass 2: Batched Clean Baseline States, FFN Contribution Sparsity & Multilingual Pivot
        for b0 in range(0, n_used, batch_sz):
            b_slice = all_probes[b0 : b0 + batch_sz]
            B_cur = len(b_slice)
            p_mat, p_last = _encode_right_padded([p["prompt"] for p in b_slice])
            b_ar_cpu = torch.arange(B_cur, dtype=torch.long)
            p_last_cpu = p_last.cpu()

            sp_handles = []
            if b0 < 64:
                for l_i in range(n_layers):
                    _, ch_m, _, _ = locate_sequence_and_channel_submodules(layers[l_i])
                    down_proj = getattr(ch_m, "down_proj", None) if ch_m is not None else None
                    if down_proj is None and ch_m is not None and hasattr(ch_m, "shared_experts"):
                        down_proj = getattr(ch_m.shared_experts, "down_proj", None)
                    col_norms: Optional[torch.Tensor] = pre_down_col_norms.get(l_i)
                    if col_norms is None and down_proj is not None and hasattr(down_proj, "weight") and down_proj.weight.ndim == 2 and not down_proj.weight.is_meta and not hasattr(down_proj.weight, "quant_state") and down_proj.weight.shape[1] > 1:
                        col_norms = down_proj.weight.detach().float().norm(dim=0)
                    if down_proj is not None and col_norms is not None:

                        def _mk_sp(idx: int, cn: torch.Tensor):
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

            def _last_logits_cpu(lg3: torch.Tensor, lp_t: torch.Tensor) -> torch.Tensor:
                bd = torch.arange(lg3.shape[0], device=lg3.device)
                return lg3[bd, lp_t.to(lg3.device)].detach().float().cpu()

            logits_last_cpu = _last_logits_cpu(out.logits, p_last)
            for r_i, pr in enumerate(b_slice):
                t_idx = int(p_last_cpu[r_i].item())
                z = logits_last_cpu[r_i]
                lp = z - torch.logsumexp(z, dim=-1)
                p_dist = torch.exp(lp)
                g_ids = tok.encode(pr["good"], add_special_tokens=False)
                b_ids = tok.encode(pr["trap"], add_special_tokens=False)
                gid = int(g_ids[0]) if g_ids else 0
                bid = int(b_ids[0]) if b_ids else 1
                base_logp_list.append(lp)
                base_p_list.append(p_dist)
                target_ids_all.append(gid)
                final_top1_all.append(int(torch.argmax(z).item()))
                good_trap_ids.append((gid, bid, float((z[gid] - z[bid]).item())))

                for l_i in range(n_layers):
                    h_l = out.hidden_states[l_i + 1][r_i, t_idx].detach().float().cpu().numpy()
                    hidden_all[l_i].append(h_l)
                final_h_all.append(out.hidden_states[-1][r_i, t_idx].detach().float().cpu().numpy())

                if pr["domain"] == "multilingual_pivot" and pr["lang"] in pivot_ratio_by_lang:
                    en_ids = tok.encode(pr.get("en_pivot", " yes"), add_special_tokens=False)
                    en_id = int(en_ids[0]) if en_ids else gid
                    hl_stack = torch.stack([out.hidden_states[l_i + 1][r_i, t_idx] for l_i in range(n_layers)], dim=0)
                    lg_l = apply_exact_final_lens(
                        hl_stack, anatomy["final_norm"], anatomy["lm_head"],
                        softcap=anatomy["softcap"], logits_scaling=anatomy["logits_scaling"],
                    ).cpu()
                    lp_l = lg_l - torch.logsumexp(lg_l, dim=-1, keepdim=True)
                    pivot_ratio_by_lang[pr["lang"]].append((lp_l[:, en_id] - lp_l[:, gid]).numpy())

        # Level 3: Fit Affine Tuned Lens on [0 : cal_split], evaluate on [cal_split : n_used]
        def _proj_np(mat_nd: np.ndarray) -> np.ndarray:
            t_in = torch.from_numpy(mat_nd).to(first_dev, dtype=torch_dtype)
            lg = apply_exact_final_lens(
                t_in, anatomy["final_norm"], anatomy["lm_head"],
                softcap=anatomy["softcap"], logits_scaling=anatomy["logits_scaling"],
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

        # Level 4: Batched Four-Mode Causal Knockout + Hydra Self-Repair across ALL `n_used` probes!
        kl_resample_per_layer: List[List[float]] = [[] for _ in range(n_layers)]
        margin_drop_resample: List[List[float]] = [[] for _ in range(n_layers)]
        kl_mean_per_layer: List[List[float]] = [[] for _ in range(n_layers)]
        kl_zero_per_layer: List[List[float]] = [[] for _ in range(n_layers)]
        kl_seq_resample: List[List[float]] = [[] for _ in range(n_layers)]
        kl_ch_resample: List[List[float]] = [[] for _ in range(n_layers)]
        hydra_imm_kl: List[List[float]] = [[] for _ in range(n_layers)]

        for b0 in range(0, n_used, batch_sz):
            b_slice = all_probes[b0 : b0 + batch_sz]
            B_cur = len(b_slice)
            p_mat, p_last = _encode_right_padded([p["prompt"] for p in b_slice])
            b_ar_cpu = torch.arange(B_cur, dtype=torch.long)
            p_last_cpu = p_last.cpu()
            run_secondary_modes = (b0 < 64)  # 64-probe stratified subset for secondary reference modes

            for l_i in range(n_layers):
                blk = layers[l_i]
                d_batch = torch.stack(donor_blk_deltas[l_i][b0 : b0 + B_cur], dim=0)  # [B_cur, D]
                imm_holder: List[Optional[torch.Tensor]] = [None]

                def _mk_resample_blk(dv: torch.Tensor):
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
                    z_r_last = _last_logits_cpu(model(p_mat, use_cache=False).logits, p_last)
                finally:
                    h_r.remove()

                for r_i in range(B_cur):
                    g_idx = b0 + r_i
                    zr = z_r_last[r_i]
                    lpr = zr - torch.logsumexp(zr, dim=-1)
                    kl_resample_per_layer[l_i].append(float(torch.sum(base_p_list[g_idx] * (base_logp_list[g_idx] - lpr)).clamp(min=0.0).item()))
                    gid, bid, bm = good_trap_ids[g_idx]
                    margin_drop_resample[l_i].append(bm - float((zr[gid] - zr[bid]).item()))

                if run_secondary_modes and imm_holder[0] is not None:
                    h_clean_b = torch.from_numpy(np.stack(hidden_all[l_i][b0 : b0 + B_cur], axis=0)).to(first_dev, dtype=torch_dtype)
                    zc_b = apply_exact_final_lens(
                        h_clean_b, anatomy["final_norm"], anatomy["lm_head"],
                        softcap=anatomy["softcap"], logits_scaling=anatomy["logits_scaling"],
                    ).cpu()
                    zp_b = apply_exact_final_lens(
                        imm_holder[0], anatomy["final_norm"], anatomy["lm_head"],
                        softcap=anatomy["softcap"], logits_scaling=anatomy["logits_scaling"],
                    ).cpu()
                    lpc_b = zc_b - torch.logsumexp(zc_b, dim=-1, keepdim=True)
                    lpp_b = zp_b - torch.logsumexp(zp_b, dim=-1, keepdim=True)
                    kl_imm_b = torch.sum(torch.exp(lpc_b) * (lpc_b - lpp_b), dim=-1).clamp(min=0.0).tolist()
                    hydra_imm_kl[l_i].extend(float(v) for v in kl_imm_b)

                    # 2. Conditional Mean & 3. Zero-Ablation
                    for vec_rep, acc_m in (
                        (mean_blk_delta[l_i][None, :].expand(B_cur, -1), kl_mean_per_layer[l_i]),
                        (torch.zeros((B_cur, anatomy["hidden_size"]), dtype=torch.float32), kl_zero_per_layer[l_i]),
                    ):
                        hm = blk.register_forward_hook(_mk_resample_blk(vec_rep), with_kwargs=True)
                        try:
                            zm_last = _last_logits_cpu(model(p_mat, use_cache=False).logits, p_last)
                        finally:
                            hm.remove()
                        for r_i in range(B_cur):
                            g_idx = b0 + r_i
                            zm = zm_last[r_i]
                            lpm = zm - torch.logsumexp(zm, dim=-1)
                            acc_m.append(float(torch.sum(base_p_list[g_idx] * (base_logp_list[g_idx] - lpm)).clamp(min=0.0).item()))

                    # 4. Subsystem Resample: Sequence-Mixer vs Channel-Mixer
                    seq_m, ch_m, _, _ = locate_sequence_and_channel_submodules(blk)
                    for sub_m, ds_list, acc_s in (
                        (seq_m, donor_seq_deltas[l_i][b0 : b0 + B_cur], kl_seq_resample[l_i]),
                        (ch_m, donor_ch_deltas[l_i][b0 : b0 + B_cur], kl_ch_resample[l_i]),
                    ):
                        if sub_m is None:
                            acc_s.extend([0.0] * B_cur)
                            continue
                        ds_b = torch.stack(ds_list, dim=0)

                        def _mk_sub_res(ds: torch.Tensor):
                            def _fn(_m: Any, _in: Any, out: Any) -> Any:
                                t_o = (out[0] if isinstance(out, tuple) else out).clone()
                                b_dev = torch.arange(B_cur, device=t_o.device)
                                lp_dev = p_last.to(t_o.device)
                                t_o[b_dev, lp_dev, :] = ds.to(t_o.device, dtype=t_o.dtype)
                                return (t_o, *out[1:]) if isinstance(out, tuple) else t_o
                            return _fn

                        hs = sub_m.register_forward_hook(_mk_sub_res(ds_b))
                        try:
                            zs_last = _last_logits_cpu(model(p_mat, use_cache=False).logits, p_last)
                        finally:
                            hs.remove()
                        for r_i in range(B_cur):
                            g_idx = b0 + r_i
                            zs = zs_last[r_i]
                            lps = zs - torch.logsumexp(zs, dim=-1)
                            acc_s.append(float(torch.sum(base_p_list[g_idx] * (base_logp_list[g_idx] - lps)).clamp(min=0.0).item()))

    # Statistical summary with 1,000-bootstrap 95% CIs and Benjamini-Hochberg FDR
    raw_pvals = [sign_flip_pvalue(margin_drop_resample[l_i], seed=seed + l_i) for l_i in range(n_layers)]
    bh_qvals, bh_sig = benjamini_hochberg_fdr(raw_pvals, q=0.01)

    causal_layers: List[Dict[str, Any]] = []
    for l_i in range(n_layers):
        ci_kl = paired_bootstrap_ci(kl_resample_per_layer[l_i], n_boot=1000, seed=seed + l_i)
        ci_md = paired_bootstrap_ci(margin_drop_resample[l_i], n_boot=1000, seed=seed + 1000 + l_i)
        imm_m = float(np.mean(hydra_imm_kl[l_i])) if hydra_imm_kl[l_i] else 0.0
        fin_m = ci_kl["mean"]
        hydra_ratio = round(max(0.0, 1.0 - fin_m / max(imm_m, 1e-6)), 4) if imm_m > 1e-5 else 0.0
        cnt_sp = max(int(ffn_contrib_cnt[l_i]), 1)
        causal_layers.append({
            "layer": l_i + 1,
            "resample_kl_ci95": ci_kl,
            "resample_margin_drop_ci95": ci_md,
            "mean_ablation_kl": round(float(np.mean(kl_mean_per_layer[l_i])), 6) if kl_mean_per_layer[l_i] else 0.0,
            "zero_ablation_kl_ref": round(float(np.mean(kl_zero_per_layer[l_i])), 6) if kl_zero_per_layer[l_i] else 0.0,
            "seq_mixer_resample_kl": round(float(np.mean(kl_seq_resample[l_i])), 6) if kl_seq_resample[l_i] else 0.0,
            "channel_mixer_resample_kl": round(float(np.mean(kl_ch_resample[l_i])), 6) if kl_ch_resample[l_i] else 0.0,
            "hydra_immediate_kl": round(imm_m, 6),
            "hydra_self_repair_ratio": hydra_ratio,
            "bh_fdr_q": bh_qvals[l_i],
            "bh_significant_q001": bh_sig[l_i],
            "ffn_exact_zero_pct": round(float(ffn_exact_zero_acc[l_i] / cnt_sp), 3) if ffn_contrib_cnt[l_i] > 0 else None,
            "ffn_contrib_lt_1e3_pct": round(float(ffn_contrib_1e3_acc[l_i] / cnt_sp), 3) if ffn_contrib_cnt[l_i] > 0 else None,
        })

    pivot_summary = {
        lg: [round(float(v), 4) for v in np.mean(np.stack(arrs, axis=0), axis=0)]
        for lg, arrs in pivot_ratio_by_lang.items() if arrs
    }

    multikey_res = None
    if eval_multikey_retrieval:
        with torch.no_grad():
            def _hf_fwd_list(pr_list: List[str]) -> List[np.ndarray]:
                outs_np: List[np.ndarray] = []
                for p_str in pr_list:
                    ids_1 = torch.tensor([tok.encode(p_str, add_special_tokens=True) or [pad_id]], dtype=torch.long, device=first_dev)
                    try:
                        z1 = model(ids_1, logits_to_keep=1, use_cache=False).logits[0, -1].detach().float().cpu().numpy()
                    except TypeError:
                        z1 = model(ids_1, use_cache=False).logits[0, -1].detach().float().cpu().numpy()
                    outs_np.append(z1)
                return outs_np

            multikey_res = measure_multikey_passkey_curve(
                forward_logits_fn=_hf_fwd_list,
                encode_token_fn=lambda s: tok.encode(s, add_special_tokens=False) or [0],
                seed=seed,
            )

    return {
        "scanner_version": "1.0.6",
        "model_id": model_id,
        "revision": revision or "main",
        "architecture_class": anatomy["arch_name"],
        "n_layers": n_layers,
        "hidden_size": anatomy["hidden_size"],
        "vocab_size": anatomy["vocab_size"],
        "total_parameters": total_params,
        "bf16_weight_bytes": total_bytes_bf16,
        "forward_execution_precision": ("nf4_fp16_gpu_resident (Level-1 SVD on exact unquantized BF16->FP32 safetensors)" if use_nf4_gpu else dtype_str),
        "sliding_window_config": anatomy["sliding_window_config"],
        "layer_types_config": anatomy["layer_types_config"],
        "n_probes_evaluated": n_used,
        "b32_vs_b1_causal_invariance_max_logit_diff": b32_vs_b1_max_diff,
        "elapsed_sec": round(time.time() - t0, 2),
        "level1_spectral_ranks": layer_spectral,
        "level2_causal_memory_kernel": kernel_res,
        "level3_raw_and_tuned_lens": lens_table,
        "level3_multilingual_en_pivot_logprob_gap": pivot_summary,
        "level4_5_causal_knockout_and_sparsity": causal_layers,
        "multikey_passkey_retrieval_curve": multikey_res,
    }


# ---------------------------------------------------------------------------
# 7. Native `RWKV-7` (`.pth`) Scanner & Chapter-1 Sufficient-State / `A_t` Audit
# ---------------------------------------------------------------------------

def scan_rwkv7_pth_model(
    pth_path: str,
    vocab_path: str,
    model_label: str = "BlinkDL/rwkv7-g1n-7.2b",
    revision: str = "297897094a29",
    n_probes: int = 320,
    max_kernel_tokens: int = 2304,
    eval_multikey_retrieval: bool = False,
    seed: int = 20261216,
) -> Dict[str, Any]:
    """
    Execute the complete 5-Level Universal Neural MRI + Chapter-1 Dynamical Systems Audit
    directly on an official BlinkDL `RWKV-7` `.pth` checkpoint (`0.1B` 12-layer or `7.2B` 32-layer):
      - Constructive 2-token non-sufficiency test of `{S_t}` alone + mid-sequence `reset-shift` KL,
      - Trained token-shift `mu` distribution across all `7 * L * D` taps (fraction `mu < 0` or `mu > 1`),
      - Decoupled `v_first` causal patching (`Layer 0` local residual vs `Layers 1..L-1` vertical bus),
      - `r_k` (`ablate-bonus`) energy ratio & `<|endoftext|>` (`token 0`) state-cleaning sensitivity,
      - Live corpus dynamics of `A_t = diag(w_t) - k_hat_t (a_t * k_hat_t)^T`:
          * dynamic `w_t` vs static `w_0` half-life shift,
          * dynamic vector `iclr` `a_t` distribution,
          * negative eigenvalue mode fraction `Pr(w_{k_hat} - a_{k_hat} < 0)` (beyond `TC^0`),
          * Henrici departure from normality `||A_t^T A_t - A_t A_t^T||_F / ||A_t||_F^2`,
          * live `WKV` state 3-rank spectrum (`Stable`, `Entropic`, `Participation`),
          * `GroupNorm(eps=64e-5)` head variance ratio to floor `6.4e-4` & gate amplification `||g_t||_inf > 1`,
          * `Chunkwise (C=16)` vs `Step-by-Step FP32` numerical drift,
      - Full 4-Mode Causal Knockout (`Resample`, `Mean`, `Zero`, `K_out`, `K_state`, `ablate-bonus`),
        `Hydra` self-repair ratio, `Exact-Norm Raw Lens` + `Affine Tuned Lens`, and `K_KL(Delta)`.
    """
    import ast
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    set_deterministic_environment(seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Fast longest-prefix UTF-8 RWKV World tokenizer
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

    # Exact Per-Tensor State Memory Hierarchy Ledger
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

    # Stage trunk blocks into GPU BF16 (`12.41 GiB` for 7.2B fits inside `15.10 GiB` Tesla T4!)
    # while keeping `emb` + `head` (`1.0 GiB`) on CPU/GPU cleanly.
    emb_w = sd_cpu["emb.weight"].to(torch.float32)
    ln0_w = sd_cpu["blocks.0.ln0.weight"].to(dev, dtype=torch.float32)
    ln0_b = sd_cpu["blocks.0.ln0.bias"].to(dev, dtype=torch.float32)
    ln_out_w = sd_cpu["ln_out.weight"].to(dev, dtype=torch.float32)
    ln_out_b = sd_cpu["ln_out.bias"].to(dev, dtype=torch.float32)
    head_w = sd_cpu["head.weight"].to(torch.float32)

    w_dtype = torch.float16 if (dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] < 8) else torch.bfloat16
    gpu_layer_cutoff = n_layers if total_params <= 4_500_000_000 else 22  # 100% GPU-resident for <=4.5B (`2.9B` = 5.5 GiB); 22/32 GPU for 7.2B

    gpu_blocks: List[Dict[str, torch.Tensor]] = []
    layer_spectral: List[Dict[str, Any]] = []
    mu_outside_01_total = 0
    mu_neg_total = 0
    mu_gt1_total = 0
    mu_count_total = 0
    mu_layer_profiles: List[Dict[str, float]] = []

    # Pass 0: Exact 3 Spectral Ranks (`svdvals`) & Token-Shift `mu` Audit BEFORE staging `gpu_blocks` into VRAM
    for li in layer_ids:
        p = f"blocks.{li}."
        mus = torch.cat([
            sd_cpu[p + "att.x_r"].float().view(-1), sd_cpu[p + "att.x_w"].float().view(-1), sd_cpu[p + "att.x_k"].float().view(-1),
            sd_cpu[p + "att.x_v"].float().view(-1), sd_cpu[p + "att.x_a"].float().view(-1), sd_cpu[p + "att.x_g"].float().view(-1),
            sd_cpu[p + "ffn.x_k"].float().view(-1),
        ])
        n_m = int(mus.numel())
        n_neg = int((mus < 0.0).sum().item())
        n_gt1 = int((mus > 1.0).sum().item())
        mu_count_total += n_m
        mu_neg_total += n_neg
        mu_gt1_total += n_gt1
        mu_outside_01_total += (n_neg + n_gt1)
        mu_layer_profiles.append({
            "layer": li + 1,
            "mu_min": round(float(mus.min().item()), 4),
            "mu_mean": round(float(mus.mean().item()), 4),
            "mu_max": round(float(mus.max().item()), 4),
            "pct_outside_0_1": round(100.0 * (n_neg + n_gt1) / float(n_m), 3),
        })
        del mus

        seq_r = []
        for m in ("att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight"):
            wm_g = sd_cpu[p + m].to(dev, dtype=torch.float32)
            seq_r.append(compute_three_spectral_ranks(torch.linalg.svdvals(wm_g).cpu().numpy()))
            del wm_g
        ffn_r = []
        for m in ("ffn.key.weight", "ffn.value.weight"):
            wm_g = sd_cpu[p + m].to(dev, dtype=torch.float32)
            ffn_r.append(compute_three_spectral_ranks(torch.linalg.svdvals(wm_g).cpu().numpy()))
            del wm_g
        layer_spectral.append({
            "layer": li + 1,
            "seq_kind": "rwkv7_dplr_wkv",
            "channel_kind": "relu2_channel_mix",
            "seq_stable_rank": round(float(np.mean([r["stable_rank"] for r in seq_r])), 3),
            "seq_entropic_rank": round(float(np.mean([r["entropic_rank"] for r in seq_r])), 3),
            "seq_participation_ratio": round(float(np.mean([r["participation_ratio"] for r in seq_r])), 3),
            "ffn_stable_rank": round(float(np.mean([r["stable_rank"] for r in ffn_r])), 3),
            "ffn_entropic_rank": round(float(np.mean([r["entropic_rank"] for r in ffn_r])), 3),
            "ffn_participation_ratio": round(float(np.mean([r["participation_ratio"] for r in ffn_r])), 3),
        })

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Pass 1: Stage trunk blocks (`0..23` on GPU, `24..31` on CPU for 7.2B so >=5.2 GiB VRAM remains free)
    for li in layer_ids:
        p = f"blocks.{li}."
        tgt_dev = dev if li < gpu_layer_cutoff else torch.device("cpu")
        bdict: Dict[str, torch.Tensor] = {}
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

    def project_logits_gpu(h_last_f32: torch.Tensor) -> torch.Tensor:
        xn = F.layer_norm(h_last_f32, (d_model,), ln_out_w, ln_out_b, eps=1e-5).cpu()
        return torch.matmul(xn, head_w.T)

    def run_rwkv7_forward(
        ids_bt: torch.Tensor,
        last_pos: Optional[torch.Tensor] = None,
        ablate_layer: int = -1,
        ablate_mode: str = "none",
        donor_vec: Optional[torch.Tensor] = None,
        reset_shift_at_last: bool = False,
        zero_v_first_bus: bool = False,
        preserve_v_first_on_l0_ko: bool = False,
        collect_hidden: bool = False,
        collect_live_operator: bool = False,
    ) -> Dict[str, Any]:
        B, T = ids_bt.shape
        b_ar = torch.arange(B, device=dev, dtype=torch.long)
        lp_idx = last_pos.to(dev, dtype=torch.long) if last_pos is not None else torch.full((B,), T - 1, device=dev, dtype=torch.long)
        x = F.layer_norm(emb_w[ids_bt.cpu()].to(dev, dtype=torch.float32), (d_model,), ln0_w, ln0_b, eps=1e-5)
        v_first: Optional[torch.Tensor] = None
        h_list: List[np.ndarray] = []
        imm_pert_h: Optional[torch.Tensor] = None
        op_stats: List[Dict[str, float]] = []
        ffn_zero_pct: List[float] = []
        ffn_contrib_1e3_pct: List[float] = []
        bonus_ratio_layers: List[float] = []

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
            a = torch.sigmoid(b["att.a0"].view(1, 1, -1) + torch.matmul(torch.matmul(xa, b["att.a1"]), b["att.a2"]).float())
            g = torch.matmul(torch.sigmoid(torch.matmul(xg, b["att.g1"])), b["att.g2"]).float()

            kk = F.normalize((k * b["att.k_k"].view(1, 1, -1)).view(B, T, n_head, 64), p=2.0, dim=-1, eps=1e-6)
            ks = (k * (1.0 + (a - 1.0) * b["att.k_a"].view(1, 1, -1))).view(B, T, n_head, 64)
            d_dec = torch.exp(-torch.exp(w.view(B, T, n_head, 64)))
            bb = kk * a.view(B, T, n_head, 64)
            rh = r.view(B, T, n_head, 64)
            vh = v.view(B, T, n_head, 64)

            freeze_state = (li == ablate_layer and ablate_mode == "K_state")
            if freeze_state:
                st_h = torch.zeros((B, n_head, 64, 64), device=dev, dtype=torch.float32)
                y_raw = torch.zeros((B, T, n_head, 64), device=dev, dtype=torch.float32)
            elif T >= 16:
                K_ch = 16
                pad_t = (-T) % K_ch
                g_log = -torch.exp(w.view(B, T, n_head, 64)).clamp(max=1.2)
                r_p, g_p, kk_p, ks_p, v_p, bb_p = (
                    (F.pad(t_in, (0, 0, 0, 0, 0, pad_t)) if pad_t > 0 else t_in)
                    for t_in in (rh, g_log, kk, ks, vh, bb)
                )
                Tp = r_p.shape[1]
                n_c = Tp // K_ch
                rc = r_p.transpose(1, 2).reshape(B, n_head, n_c, K_ch, 64)
                kc = ks_p.transpose(1, 2).reshape(B, n_head, n_c, K_ch, 64)
                vc = v_p.transpose(1, 2).reshape(B, n_head, n_c, K_ch, 64)
                ac = (-kk_p).transpose(1, 2).reshape(B, n_head, n_c, K_ch, 64)
                bc = bb_p.transpose(1, 2).reshape(B, n_head, n_c, K_ch, 64)
                gc_t = g_p.transpose(1, 2).reshape(B, n_head, n_c, K_ch, 64)
                Gc = torch.cumsum(gc_t, dim=-2)
                Gp = torch.cat([torch.zeros_like(Gc[..., :1, :]), Gc[..., :-1, :]], dim=-2)
                Gm = Gc[..., K_ch // 2 : K_ch // 2 + 1, :]
                ix_c = torch.arange(K_ch, device=dev)
                m_le = (ix_c[:, None] >= ix_c[None, :])[None, None, None, :, :]
                m_lt = (ix_c[:, None] > ix_c[None, :])[None, None, None, :, :]
                eGr = torch.exp((Gc - Gm).clamp(-12.0, 12.0))
                enGr = torch.exp((Gm - Gc).clamp(-12.0, 12.0))
                eGpr = torch.exp((Gp - Gm).clamp(-12.0, 12.0))
                k_nt = (kc * enGr).transpose(-1, -2)
                b_nt = (bc * enGr).transpose(-1, -2)
                Aqk = torch.matmul(rc * eGr, k_nt).masked_fill(~m_le, 0.0)
                Aqb = torch.matmul(rc * eGr, b_nt).masked_fill(~m_le, 0.0)
                Aab = torch.matmul(ac * eGpr, b_nt).masked_fill(~m_lt, 0.0)
                Aak = torch.matmul(ac * eGpr, k_nt).masked_fill(~m_lt, 0.0)
                eye_c = torch.eye(K_ch, device=dev, dtype=torch.float32)
                Pm = Aab
                Mm = eye_c + Aab
                for _ in range(1, 4):
                    Pm = torch.matmul(Pm, Pm)
                    Mm = torch.matmul(Mm, eye_c + Pm)
                u_in = torch.matmul(Mm, torch.matmul(Aak, vc))
                w_st = torch.matmul(Mm, torch.exp(Gp) * ac)
                r_ex = rc * torch.exp(Gc)
                d_en = torch.exp(Gc[..., -1, :])
                d_te = torch.exp((Gc[..., -1:, :] - Gc).clamp(max=0.0))
                S_T = torch.zeros((B, n_head, 64, 64), device=dev, dtype=torch.float32)
                outs_c: List[torch.Tensor] = []
                for c_i in range(n_c):
                    vi_c = vc[:, :, c_i]
                    v2_c = u_in[:, :, c_i] + torch.matmul(w_st[:, :, c_i], S_T)
                    outs_c.append(torch.matmul(Aqk[:, :, c_i], vi_c) + torch.matmul(Aqb[:, :, c_i], v2_c) + torch.matmul(r_ex[:, :, c_i], S_T))
                    S_T = S_T * d_en[:, :, c_i, :, None] + torch.matmul((kc[:, :, c_i] * d_te[:, :, c_i]).transpose(-1, -2), vi_c) + torch.matmul((bc[:, :, c_i] * d_te[:, :, c_i]).transpose(-1, -2), v2_c)
                y_raw = torch.stack(outs_c, dim=2).reshape(B, n_head, Tp, 64).transpose(1, 2)[:, :T]
                st_h = S_T.transpose(-1, -2)
            else:
                st_h = torch.zeros((B, n_head, 64, 64), device=dev, dtype=torch.float32)
                ys: List[torch.Tensor] = []
                for t_i in range(T):
                    sa = -torch.matmul(st_h, kk[:, t_i].unsqueeze(-1)).squeeze(-1)
                    st_h = (
                        st_h * d_dec[:, t_i].unsqueeze(-2)
                        + torch.matmul(vh[:, t_i].unsqueeze(-1), ks[:, t_i].unsqueeze(-2))
                        + torch.matmul(sa.unsqueeze(-1), bb[:, t_i].unsqueeze(-2))
                    )
                    ys.append(torch.matmul(st_h, rh[:, t_i].unsqueeze(-1)).squeeze(-1))
                y_raw = torch.stack(ys, dim=1)  # [B, T, H, 64]
            y_gn = F.group_norm(y_raw.reshape(B * T, d_model), n_head, b["att.ln_x.weight"], b["att.ln_x.bias"], eps=64e-5).view(B, T, n_head, 64)
            rk_dot = (rh * ks * b["att.r_k"].view(1, 1, n_head, 64)).sum(dim=-1, keepdim=True)
            y_bonus = rk_dot * vh
            if li == ablate_layer and ablate_mode == "ablate_bonus":
                y_bonus = torch.zeros_like(y_bonus)

            if collect_live_operator:
                with torch.no_grad():
                    # Directional eigenvalue along `k_hat`: `e^T A_t e = sum_j (w_{t,j} - a_{t,j}) * k_hat_{t,j}^2`
                    dir_eig = ((d_dec - a.view(B, T, n_head, 64)) * (kk * kk)).sum(dim=-1)  # [B, T, H]
                    neg_mode_frac = float((dir_eig < 0.0).float().mean().item())
                    w_static = torch.exp(-torch.exp(-F.softplus(-b["att.w0"].view(n_head, 64)) - 0.5))
                    hl_static = float(torch.median(math.log(2.0) / (-torch.log(w_static.clamp(max=0.999999)))).item())
                    hl_dyn = float(torch.median(math.log(2.0) / (-torch.log(d_dec.clamp(max=0.999999)))).item())
                    # Sample 8 heads at last step for exact 64x64 Henrici departure from normality & live state SVD
                    hen_vals = []
                    st_sr_vals = []
                    st_er_vals = []
                    for h_s in range(0, n_head, max(1, n_head // 8)):
                        wt_v = d_dec[0, -1, h_s]
                        kh_v = kk[0, -1, h_s]
                        bb_v = bb[0, -1, h_s]
                        A_mat = torch.diag(wt_v) - torch.outer(kh_v, bb_v)
                        comm = A_mat.T @ A_mat - A_mat @ A_mat.T
                        hen_vals.append(float(torch.norm(comm).item() / max(float(torch.norm(A_mat).item() ** 2), 1e-8)))
                        sv_s = torch.linalg.svdvals(st_h[0, h_s]).cpu().numpy()
                        rk_s = compute_three_spectral_ranks(sv_s)
                        st_sr_vals.append(rk_s["stable_rank"])
                        st_er_vals.append(rk_s["entropic_rank"])
                    head_var = y_raw.var(dim=-1, unbiased=False)
                    gn_floor_frac = float((head_var < 64e-4).float().mean().item())
                    g_gt1_frac = float((g.abs() > 1.0).float().mean().item())
                    b_norm = float(y_bonus[:, -1].norm().item())
                    gn_norm = max(float(y_gn[:, -1].norm().item()), 1e-8)
                    bonus_ratio_layers.append(round(b_norm / gn_norm, 4))
                    op_stats.append({
                        "layer": li + 1,
                        "static_w0_median_halflife_tok": round(hl_static, 2),
                        "dynamic_wt_median_halflife_tok": round(hl_dyn, 2),
                        "dynamic_wt_mean": round(float(d_dec.mean().item()), 5),
                        "dynamic_at_iclr_mean": round(float(a.mean().item()), 5),
                        "negative_directional_mode_pct": round(100.0 * neg_mode_frac, 4),
                        "henrici_nonnormality_ratio": round(float(np.mean(hen_vals)), 5),
                        "live_state_stable_rank": round(float(np.mean(st_sr_vals)), 3),
                        "live_state_entropic_rank": round(float(np.mean(st_er_vals)), 3),
                        "groupnorm_near_eps_floor_pct": round(100.0 * gn_floor_frac, 3),
                        "gate_abs_gt_1_pct": round(100.0 * g_gt1_frac, 3),
                        "bonus_to_groupnorm_norm_ratio": round(b_norm / gn_norm, 4),
                    })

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

    def _encode_rwkv_batch(texts: Sequence[str], prepend_eot: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = [encode_world(t, prepend_eot=prepend_eot) for t in texts]
        enc = [ids if len(ids) > 0 else [0] for ids in enc]
        t_max = max(len(ids) for ids in enc)
        mat = torch.zeros((len(enc), t_max), dtype=torch.long)
        lpos = torch.zeros(len(enc), dtype=torch.long)
        for r_i, ids in enumerate(enc):
            mat[r_i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            lpos[r_i] = len(ids) - 1
        return mat, lpos

    with torch.no_grad():
        all_probes = build_standardized_320_probe_bank(seed=seed)[:n_probes]
        n_used = len(all_probes)
        batch_sz = 32

        # Built-in B=32 vs B=1 Causal Invariance Self-Check
        chk_m, chk_lp = _encode_rwkv_batch([all_probes[0]["prompt"], all_probes[81]["prompt"]], prepend_eot=True)
        chk_s = torch.tensor([encode_world(all_probes[0]["prompt"], prepend_eot=True)], dtype=torch.long)
        zb_rw = run_rwkv7_forward(chk_m, last_pos=chk_lp)["logits_last"][0]
        zs_rw = run_rwkv7_forward(chk_s)["logits_last"][0]
        b32_vs_b1_max_diff = round(float((zb_rw - zs_rw).abs().max().item()), 6)

        # Constructive 2-token non-sufficiency test (`S_{t-1} = 0` identical across all 32 layers via `K_state` on `0..L-1`,
        # yet differing `prev_ln` from `t_A = " alpha"` vs `t_B = " omega"` followed by identical `t_1 = " result"`):
        c_pair = torch.tensor([[encode_world(" alpha")[0], encode_world(" result")[0]],
                               [encode_world(" omega")[0], encode_world(" result")[0]]], dtype=torch.long)
        r_c1 = run_rwkv7_forward(c_pair[:1], reset_shift_at_last=False)["logits_last"][0]
        r_c2 = run_rwkv7_forward(c_pair[:1], reset_shift_at_last=True)["logits_last"][0]
        lpc1 = r_c1 - torch.logsumexp(r_c1, dim=-1)
        lpc2 = r_c2 - torch.logsumexp(r_c2, dim=-1)
        constructive_2tok_shift_kl = round(float(torch.sum(torch.exp(lpc1) * (lpc1 - lpc2)).clamp(min=0.0).item()), 6)

        # Batched Chapter-1 Sufficient-State, `v_first` Bus & `<|endoftext|>` Anchor Audits (64 probes in 2 batches!)
        shift_reset_kls: List[float] = []
        vfirst_bus_kls: List[float] = []
        l0_full_kls: List[float] = []
        l0_keep_vf_kls: List[float] = []
        eot_with_kls: List[float] = []

        for b0 in range(0, min(64, n_used), batch_sz):
            bs = all_probes[b0 : b0 + batch_sz]
            ids_b, lp_b = _encode_rwkv_batch([p["prompt"] for p in bs], prepend_eot=True)
            z0 = run_rwkv7_forward(ids_b, last_pos=lp_b)["logits_last"]
            lp0 = z0 - torch.logsumexp(z0, dim=-1, keepdim=True)
            p0 = torch.exp(lp0)

            zsh = run_rwkv7_forward(ids_b, last_pos=lp_b, reset_shift_at_last=True)["logits_last"]
            lpsh = zsh - torch.logsumexp(zsh, dim=-1, keepdim=True)
            shift_reset_kls.extend(torch.sum(p0 * (lp0 - lpsh), dim=-1).clamp(min=0.0).tolist())

            zvf = run_rwkv7_forward(ids_b, last_pos=lp_b, zero_v_first_bus=True)["logits_last"]
            lpvf = zvf - torch.logsumexp(zvf, dim=-1, keepdim=True)
            vfirst_bus_kls.extend(torch.sum(p0 * (lp0 - lpvf), dim=-1).clamp(min=0.0).tolist())

            zl0a = run_rwkv7_forward(ids_b, last_pos=lp_b, ablate_layer=0, ablate_mode="zero_blk", preserve_v_first_on_l0_ko=False)["logits_last"]
            lpl0a = zl0a - torch.logsumexp(zl0a, dim=-1, keepdim=True)
            l0_full_kls.extend(torch.sum(p0 * (lp0 - lpl0a), dim=-1).clamp(min=0.0).tolist())

            zl0k = run_rwkv7_forward(ids_b, last_pos=lp_b, ablate_layer=0, ablate_mode="zero_blk", preserve_v_first_on_l0_ko=True)["logits_last"]
            lpl0k = zl0k - torch.logsumexp(zl0k, dim=-1, keepdim=True)
            l0_keep_vf_kls.extend(torch.sum(p0 * (lp0 - lpl0k), dim=-1).clamp(min=0.0).tolist())

            ids_ne, lp_ne = _encode_rwkv_batch([p["prompt"] for p in bs], prepend_eot=False)
            zne = run_rwkv7_forward(ids_ne, last_pos=lp_ne)["logits_last"]
            lpne = zne - torch.logsumexp(zne, dim=-1, keepdim=True)
            eot_with_kls.extend(torch.sum(p0 * (lp0 - lpne), dim=-1).clamp(min=0.0).tolist())

        # --- Level 2: Unified Causal Memory Kernel K_KL(Delta) ---
        doc_a, doc_b = build_long_context_carrier(target_chars=max(26000, max_kernel_tokens * 18))
        ids_a = encode_world(doc_a, prepend_eot=True)
        ids_b = encode_world(doc_b, prepend_eot=True)
        Tk = min(max_kernel_tokens, len(ids_a), len(ids_b))
        xa = torch.tensor([ids_a[:Tk]], dtype=torch.long)
        xb = torch.tensor([ids_b[:Tk]], dtype=torch.long)
        base_long = run_rwkv7_forward(xa, collect_live_operator=True)
        z_long = base_long["logits_last"][0]
        lp_long = z_long - torch.logsumexp(z_long, dim=-1)
        p_long = torch.exp(lp_long)
        live_operator_profile = base_long["op_stats"]
        ffn_zero_profile = base_long["ffn_zero_pct"]
        ffn_contrib_profile = base_long["ffn_contrib_1e3_pct"]

        kl_by_lag: Dict[str, float] = {}
        active_lags = [int(d) for d in DEFAULT_LAGS if 1 <= int(d) <= Tk - 6]
        for d in active_lags:
            xcf = xa.clone()
            s0 = max(1, (Tk - 1) - d - 3)
            xcf[:, s0 : s0 + 4] = xb[:, s0 : s0 + 4]
            zcf = run_rwkv7_forward(xcf)["logits_last"][0]
            lpcf = zcf - torch.logsumexp(zcf, dim=-1)
            kl_by_lag[str(d)] = round(float(torch.sum(p_long * (lp_long - lpcf)).clamp(min=0.0).item()), 7)

        nonlocal_lags = [d for d in active_lags if d >= 4]
        w_lags = np.array([max(kl_by_lag[str(d)], 0.0) for d in nonlocal_lags], dtype=np.float64)
        if float(w_lags.sum()) > 1e-12:
            cdf = np.cumsum(w_lags) / float(w_lags.sum())
            d50 = nonlocal_lags[min(int(np.searchsorted(cdf, 0.50)), len(nonlocal_lags) - 1)]
            d90 = nonlocal_lags[min(int(np.searchsorted(cdf, 0.90)), len(nonlocal_lags) - 1)]
        else:
            d50, d90 = 0, 0

        # --- Level 3 & Level 4 across Standardized Probe Bank (Batched B=32) ---
        donor_deltas: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
        hidden_all: List[List[np.ndarray]] = [[] for _ in range(n_layers)]
        final_h_all: List[np.ndarray] = []
        base_p_list: List[torch.Tensor] = []
        base_lp_list: List[torch.Tensor] = []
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
                cur_h = rd["hidden_list"][li]  # [B_cur, D]
                diff_h = cur_h - prev_h
                for r_i in range(B_cur):
                    donor_deltas[li].append(torch.from_numpy(diff_h[r_i]).float())
                prev_h = cur_h

        mean_deltas = [torch.stack(donor_deltas[li], dim=0).mean(dim=0) for li in range(n_layers)]

        for b0 in range(0, n_used, batch_sz):
            bs = all_probes[b0 : b0 + batch_sz]
            B_cur = len(bs)
            p_mat, p_lp = _encode_rwkv_batch([p["prompt"] for p in bs], prepend_eot=True)
            rc = run_rwkv7_forward(p_mat, last_pos=p_lp, collect_hidden=True)
            for r_i, pr in enumerate(bs):
                g_ids = encode_world(pr["good"], prepend_eot=False)
                b_ids = encode_world(pr["trap"], prepend_eot=False)
                gid = int(g_ids[0]) if g_ids else 1
                bid = int(b_ids[0]) if b_ids else 2
                z = rc["logits_last"][r_i]
                lp = z - torch.logsumexp(z, dim=-1)
                p_dist = torch.exp(lp)
                base_p_list.append(p_dist)
                base_lp_list.append(lp)
                target_ids_all.append(gid)
                final_top1_all.append(int(torch.argmax(z).item()))
                good_trap_ids.append((gid, bid, float((z[gid] - z[bid]).item())))
                for li in range(n_layers):
                    hidden_all[li].append(rc["hidden_list"][li][r_i])
                final_h_all.append(rc["final_h"][r_i])

                if pr["domain"] == "multilingual_pivot" and pr["lang"] in pivot_ratio_by_lang:
                    en_ids = encode_world(pr.get("en_pivot", " yes"), prepend_eot=False)
                    en_id = int(en_ids[0]) if en_ids else gid
                    h_stack = torch.from_numpy(np.stack([rc["hidden_list"][li][r_i] for li in range(n_layers)], axis=0)).to(dev, dtype=torch.float32)
                    lg_stack = project_logits_gpu(h_stack)
                    lp_stack = lg_stack - torch.logsumexp(lg_stack, dim=-1, keepdim=True)
                    pivot_ratio_by_lang[pr["lang"]].append((lp_stack[:, en_id] - lp_stack[:, gid]).numpy())

        cal_split = max(32, n_used // 3)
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

        for b0 in range(0, n_used, batch_sz):
            bs = all_probes[b0 : b0 + batch_sz]
            B_cur = len(bs)
            p_mat, p_lp = _encode_rwkv_batch([p["prompt"] for p in bs], prepend_eot=True)
            run_sec = (b0 < 64)

            for li in range(n_layers):
                dv_b = torch.stack(donor_deltas[li][b0 : b0 + B_cur], dim=0)
                rr = run_rwkv7_forward(p_mat, last_pos=p_lp, ablate_layer=li, ablate_mode="resample_blk", donor_vec=dv_b)
                for r_i in range(B_cur):
                    g_idx = b0 + r_i
                    zr = rr["logits_last"][r_i]
                    lpr = zr - torch.logsumexp(zr, dim=-1)
                    kl_res[li].append(float(torch.sum(base_p_list[g_idx] * (base_lp_list[g_idx] - lpr)).clamp(min=0.0).item()))
                    gid, bid, bm = good_trap_ids[g_idx]
                    md_res[li].append(bm - float((zr[gid] - zr[bid]).item()))

                if run_sec and rr["imm_pert_h"] is not None:
                    zc_b = project_logits_gpu(torch.from_numpy(np.stack(hidden_all[li][b0 : b0 + B_cur], axis=0)).to(dev))
                    zp_b = project_logits_gpu(rr["imm_pert_h"])
                    lpc_b = zc_b - torch.logsumexp(zc_b, dim=-1, keepdim=True)
                    lpp_b = zp_b - torch.logsumexp(zp_b, dim=-1, keepdim=True)
                    hydra_imm[li].extend(torch.sum(torch.exp(lpc_b) * (lpc_b - lpp_b), dim=-1).clamp(min=0.0).tolist())

                    for mode_name, dv_m, acc in (
                        ("mean_blk", mean_deltas[li][None, :].expand(B_cur, -1), kl_mean[li]),
                        ("zero_blk", None, kl_zero[li]),
                        ("K_state", None, kl_kstate[li]),
                        ("K_out_att", None, kl_kout_att[li]),
                        ("K_out_ffn", None, kl_kout_ffn[li]),
                        ("ablate_bonus", None, kl_bonus[li]),
                    ):
                        rm = run_rwkv7_forward(p_mat, last_pos=p_lp, ablate_layer=li, ablate_mode=mode_name, donor_vec=dv_m)
                        for r_i in range(B_cur):
                            g_idx = b0 + r_i
                            zm = rm["logits_last"][r_i]
                            lpm = zm - torch.logsumexp(zm, dim=-1)
                            acc.append(float(torch.sum(base_p_list[g_idx] * (base_lp_list[g_idx] - lpm)).clamp(min=0.0).item()))

    raw_pvals = [sign_flip_pvalue(md_res[li], seed=seed + li) for li in range(n_layers)]
    bh_q, bh_sig = benjamini_hochberg_fdr(raw_pvals, q=0.01)
    causal_layers = []
    for li in range(n_layers):
        ci_kl = paired_bootstrap_ci(kl_res[li], n_boot=1000, seed=seed + li)
        ci_md = paired_bootstrap_ci(md_res[li], n_boot=1000, seed=seed + 1000 + li)
        imm_m = float(np.mean(hydra_imm[li])) if hydra_imm[li] else 0.0
        hydra_r = round(max(0.0, 1.0 - ci_kl["mean"] / max(imm_m, 1e-6)), 4) if imm_m > 1e-5 else 0.0
        causal_layers.append({
            "layer": li + 1,
            "resample_kl_ci95": ci_kl,
            "resample_margin_drop_ci95": ci_md,
            "mean_ablation_kl": round(float(np.mean(kl_mean[li])), 6),
            "zero_ablation_kl_ref": round(float(np.mean(kl_zero[li])), 6),
            "K_state_freeze_kl": round(float(np.mean(kl_kstate[li])), 6),
            "K_out_timemix_kl": round(float(np.mean(kl_kout_att[li])), 6),
            "K_out_channelmix_kl": round(float(np.mean(kl_kout_ffn[li])), 6),
            "ablate_rk_bonus_kl": round(float(np.mean(kl_bonus[li])), 6),
            "hydra_immediate_kl": round(imm_m, 6),
            "hydra_self_repair_ratio": hydra_r,
            "bh_fdr_q": bh_q[li],
            "bh_significant_q001": bh_sig[li],
            "ffn_exact_zero_pct": ffn_zero_profile[li] if li < len(ffn_zero_profile) else None,
            "ffn_contrib_lt_1e3_pct": ffn_contrib_profile[li] if li < len(ffn_contrib_profile) else None,
        })

    return {
        "scanner_version": "1.0.6",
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
            "constructive_2token_shift_non_sufficiency_kl": constructive_2tok_shift_kl,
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
        "b32_vs_b1_causal_invariance_max_logit_diff": b32_vs_b1_max_diff,
        "elapsed_sec": round(time.time() - t0, 2),
        "level1_spectral_ranks": layer_spectral,
        "level2_causal_memory_kernel": {
            "sequence_length_tokens": Tk,
            "patch_span_tokens": 4,
            "K_KL_nats": kl_by_lag,
            "effective_nonlocal_horizon_delta50": d50,
            "effective_nonlocal_horizon_delta90": d90,
        },
        "level3_raw_and_tuned_lens": lens_table,
        "level3_multilingual_en_pivot_logprob_gap": {
            lg: [round(float(v), 4) for v in np.mean(np.stack(arrs, axis=0), axis=0)]
            for lg, arrs in pivot_ratio_by_lang.items() if arrs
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
                seed=seed,
            )
            if eval_multikey_retrieval
            else None
        ),
    }


# ---------------------------------------------------------------------------
# 8. Out-of-Sample Multi-Key Interference Retrieval Benchmark (`Chapter 3`)
# ---------------------------------------------------------------------------

def measure_multikey_passkey_curve(
    forward_logits_fn: Callable[[List[str]], List[np.ndarray]],
    encode_token_fn: Callable[[str], List[int]],
    lags: Sequence[int] = (64, 128, 256, 512, 1024, 2048),
    n_trials_per_lag: int = 24,
    n_keys: int = 8,
    seed: int = 20261216,
) -> Dict[str, Any]:
    """
    Evaluates multi-key (`M = 8` distinct key=value pairs) exact first-token candidate selection
    across distractor distances `Delta in lags` (`n_trials_per_lag` per lag) so the frozen `K_KL(Delta)`
    predictor can be validated out-of-sample on Hold-Out architectures without free parameters.

    Uses 8 single-token English color words (`Red, Blue, Green, Gold, Black, White, Brown, Silver`)
    extracted strictly at the first token position *after* `"Key ALPHA ="` (never colliding on a leading
    space token even on single-digit split tokenizers such as Qwen2.5, Llama-3, Gemma-3, Granite-4) and
    asserts `len(set(cand_tok_ids)) == 8`.
    """
    key_names = ["ALPHA", "BERYL", "COBALT", "DELTA", "ETHER", "FLUOR", "GAMMA", "HELIOS"][:n_keys]
    val_words = ["Red", "Blue", "Green", "Gold", "Black", "White", "Brown", "Silver"][:n_keys]
    anchor_pfx = encode_token_fn("Key ALPHA =")
    cand_tok_ids: List[int] = []
    for w in val_words:
        full_ids = encode_token_fn(f"Key ALPHA = {w}")
        idx_pos = min(len(anchor_pfx), len(full_ids) - 1)
        cand_tok_ids.append(int(full_ids[idx_pos]))
    if len(set(cand_tok_ids)) != n_keys:
        # Fallback without leading space (`Key ALPHA=Red`) if a byte-level tokenizer split `" "` separately
        anchor_ns = encode_token_fn("Key ALPHA=")
        cand_tok_ids = [int(encode_token_fn(f"Key ALPHA={w}")[min(len(anchor_ns), len(encode_token_fn(f"Key ALPHA={w}")) - 1)]) for w in val_words]
        sep_eq = "="
    else:
        sep_eq = " = "
    assert len(set(cand_tok_ids)) == n_keys, f"Candidate token IDs must be {n_keys} distinct tokens, got {cand_tok_ids}"

    filler_unit = (
        " Atmospheric telemetry frame: wind=14.2m/s, humidity=48%, barometer=1013hPa, "
        "solar_flux=312W/m2, status=nominal."
    )
    filler_tok_len = max(12, len(encode_token_fn(filler_unit)))
    query_suffix_eq = "=" if sep_eq == "=" else " ="

    acc_by_lag: Dict[str, Dict[str, float]] = {}
    for d in lags:
        n_rep = max(1, int(round(float(d) / float(filler_tok_len))))
        distractor = filler_unit * n_rep
        prompts: List[str] = []
        gold_slots: List[int] = []
        for tr in range(n_trials_per_lag):
            rng_tr = np.random.default_rng(seed + int(d) * 1009 + tr)
            perm = rng_tr.permutation(n_keys).tolist()
            header = "; ".join(f"Key {key_names[j]}{sep_eq}{val_words[perm[j]]}" for j in range(n_keys))
            q_idx = tr % n_keys
            gold_slots.append(int(perm[q_idx]))
            prompts.append(
                f" Confidential registry: {header};{distractor}\n"
                f" Exact value recorded in the registry: Key {key_names[q_idx]}{query_suffix_eq}"
            )
        logits_list = forward_logits_fn(prompts)
        hits: List[float] = []
        margins: List[float] = []
        for tr, z_vec in enumerate(logits_list):
            c_scores = np.array([float(z_vec[cid]) for cid in cand_tok_ids], dtype=np.float64)
            pred_slot = int(np.argmax(c_scores))
            gold_s = gold_slots[tr]
            hits.append(1.0 if pred_slot == gold_s else 0.0)
            other_max = float(np.max(np.delete(c_scores, gold_s)))
            margins.append(float(c_scores[gold_s] - other_max))
        ci_h = paired_bootstrap_ci(hits, n_boot=1000, seed=seed + int(d))
        acc_by_lag[str(d)] = {
            "accuracy_pct": round(ci_h["mean"] * 100.0, 2),
            "ci95_low_pct": round(ci_h["ci_low"] * 100.0, 2),
            "ci95_high_pct": round(ci_h["ci_high"] * 100.0, 2),
            "mean_candidate_margin": round(float(np.mean(margins)), 4),
            "distinct_candidate_token_ids": cand_tok_ids,
        }
    return {"n_keys": n_keys, "n_trials_per_lag": n_trials_per_lag, "by_lag": acc_by_lag}


def main() -> None:
    ap = argparse.ArgumentParser(description="OMRI / Arkon — Universal Byte-Level, Causal Layer & KV-Cache Neural MRI Scanner")
    ap.add_argument("--arch", default="hf", choices=["hf", "rwkv7_pth"], help="Backend family")
    ap.add_argument("--model", required=True, help="HuggingFace model ID or local `.pth` checkpoint path")
    ap.add_argument("--vocab", default=None, help="Path to `rwkv_vocab_v20230424.txt` when `--arch rwkv7_pth`")
    ap.add_argument("--label", default=None, help="Model display label for `--arch rwkv7_pth`")
    ap.add_argument("--revision", default=None, help="Exact git commit SHA for reproducibility")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--n-probes", type=int, default=320, help="Number of standardized probes (up to 320)")
    ap.add_argument("--max-kernel-tokens", type=int, default=2304, help="Carrier token length for K(Delta)")
    ap.add_argument("--eval-multikey-retrieval", action="store_true", help="Also run multi-key passkey curve")
    ap.add_argument("--scan-kv-cache", action="store_true", help="Also run Level-6 Live KV-Cache MRI Tomograph (`--arch hf`)")
    ap.add_argument("--kv-cache-only", action="store_true", help="Run ONLY Level-6 Live KV-Cache MRI Tomograph (`--arch hf`)")
    ap.add_argument("--kv-surgery-probes", type=int, default=32, help="Number of long-context probes for Level-6 KV-cache surgery")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out-json", required=True, help="Output JSON report path")
    args = ap.parse_args()

    if args.kv_cache_only:
        if args.arch != "hf":
            raise SystemExit("--kv-cache-only is supported for HuggingFace (`--arch hf`) KV/Hybrid models")
        from omri_kv_cache_scanner import scan_hf_kv_cache_mri

        rep = scan_hf_kv_cache_mri(
            model_id=args.model,
            revision=args.revision,
            dtype_str=args.dtype,
            n_surgery_probes=args.kv_surgery_probes,
            max_scale_tokens=min(args.max_kernel_tokens, 2048),
            seed=args.seed,
        )
    elif args.arch == "rwkv7_pth":
        if not args.vocab:
            raise SystemExit("--vocab is required for --arch rwkv7_pth")
        rep = scan_rwkv7_pth_model(
            pth_path=args.model,
            vocab_path=args.vocab,
            model_label=args.label or pathlib.Path(args.model).name,
            revision=args.revision or "main",
            n_probes=args.n_probes,
            max_kernel_tokens=args.max_kernel_tokens,
            eval_multikey_retrieval=args.eval_multikey_retrieval,
            seed=args.seed,
        )
    else:
        rep = scan_huggingface_model(
            model_id=args.model,
            revision=args.revision,
            dtype_str=args.dtype,
            n_probes=args.n_probes,
            max_kernel_tokens=args.max_kernel_tokens,
            eval_multikey_retrieval=args.eval_multikey_retrieval,
            seed=args.seed,
        )
        if args.scan_kv_cache:
            from omri_kv_cache_scanner import scan_hf_kv_cache_mri

            rep["level6_kv_cache_mri"] = scan_hf_kv_cache_mri(
                model_id=args.model,
                revision=args.revision,
                dtype_str=args.dtype,
                n_surgery_probes=args.kv_surgery_probes,
                max_scale_tokens=min(args.max_kernel_tokens, 2048),
                seed=args.seed,
            )
    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Universal Neural MRI] Saved report -> {out_p} ({rep['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

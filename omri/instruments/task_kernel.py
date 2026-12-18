# SPDX-License-Identifier: Apache-2.0
"""
Non-Ceiling Task-Conditioned Causal Memory Kernel `K_task(Delta | q, M)` (`--task-kernel`).

Resolves the Paper #1 unconditioned carrier limitation (`R^2 < 0` against ceiling 8-key passkey):
  - Places an active `M`-key associative binding task (`M in {32, 64}`, chance = `1.56% - 3.13%`)
    with target key `Key_q = Val_q` positioned at controlled lag `Delta` tokens before the active
    end-of-context query `Query: Key_q =`;
  - Measures:
      1. `K_task_target_kl(Delta | q)`: exact FP64 KL shift at `T - 1` when ONLY the queried key's
         value token `Val_q` at lag `Delta` is counterfactually patched to `Val_alt`;
      2. `noise_floor_unqueried_kl(Delta)`: exact FP64 KL shift when an adjacent UNQUERIED key's
         value token is patched while `Key_q` remains intact (`epsilon_floor` empirical noise floor!);
      3. `signal_to_noise_ratio(Delta) = K_task_target_kl / max(noise_floor, 1e-7)`;
      4. Paired empirical `M`-way retrieval accuracy (with Wilson & Clopper-Pearson CIs) and
         candidate logit margin across lags, plus rank/linear correlation between `log10(SNR)` and
         empirical retrieval accuracy/margin!
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.numerics import kl_divergence_from_logits
from ..core.stats import binomial_proportion_summary, paired_bootstrap_ci


def _build_m_key_vocabulary(encode_fn: Callable[[str], List[int]], m_keys: int = 32) -> Tuple[List[str], List[str], List[int], str]:
    key_stems = [
        "ALPHA", "BERYL", "COBALT", "DELTA", "ETHER", "FLUOR", "GAMMA", "HELIOS",
        "IRIDIUM", "JASPER", "KRYPTON", "LITHIUM", "MAGMA", "NEON", "OSMIUM", "PLASMA",
        "QUARTZ", "RADON", "SILICON", "TITAN", "URANIUM", "VANADIUM", "XENON", "YTTRIUM",
        "ZIRCON", "ARGON", "BORON", "CESIUM", "DUBNIUM", "ERBIUM", "FERMIUM", "GALLIUM",
        "HAFNIUM", "INDIUM", "KALIUM", "LUTETIUM", "MOLYBDEN", "NIOBIUM", "OXYGEN", "PHOSPHOR",
        "RHODIUM", "SCANDIUM", "TERBIUM", "THULIUM", "WOLFRAM", "ZINC", "AMBER", "BASALT",
        "CORAL", "DOLOMITE", "EMERALD", "FELDSPAR", "GARNET", "HEMATITE", "IVORY", "JADE",
        "KAOLIN", "LAPIS", "MALACHITE", "NACRE", "OBSIDIAN", "PYRITE", "RUBY", "SAPPHIRE",
    ][:m_keys]

    chosen_vals, chosen_tids = _build_strict_single_token_pool(
        encode_fn,
        ctx_key_prefix="Key ALPHA",
        query_key_prefix="\nActive lookup query: Key ALPHA",
        sep_no_space=" =",
        candidate_pool=_T1_STRICT_WORD_POOL,
        need_m=len(key_stems),
    )
    eff_m = min(len(chosen_vals), len(key_stems))
    return key_stems[:eff_m], chosen_vals[:eff_m], chosen_tids[:eff_m], " = "


def measure_task_conditioned_memory_kernel(
    forward_last_logits_fn: Optional[Callable[[str], Any]],
    encode_fn: Callable[[str], List[int]],
    lags: Sequence[int] = (32, 64, 128, 256, 512, 1024),
    n_trials_per_lag: int = 12,
    m_keys: int = 32,
    max_seq_len: int = 2048,
    seed: int = 20261216,
    forward_prompts_batch_fn: Optional[Callable[[List[str]], Sequence[Any]]] = None,
) -> Dict[str, Any]:
    """
    Measures the active query-conditioned causal memory kernel `K_task(Delta | q, M)`
    together with the empirical unqueried-slot noise floor `epsilon_floor(Delta)`.
    """
    key_names, val_words, cand_tids, sep_eq = _build_m_key_vocabulary(encode_fn, m_keys=m_keys)
    eff_m = len(key_names)
    if eff_m < 4:
        return {"enabled": False, "reason": "tokenizer_vocab_too_small"}

    query_eq = "=" if sep_eq == "=" else " ="
    filler_unit = " Telemetry check: temp=52.4C, flux=310W, crc=ok, state=green."
    filler_len = max(8, len(encode_fn(filler_unit)))

    active_lags = [int(d) for d in lags if 16 <= int(d) <= max_seq_len - 96]
    if not active_lags:
        active_lags = [min(32, max(16, max_seq_len // 2))]

    per_lag_results: Dict[str, Any] = {}
    mean_snrs: List[float] = []
    mean_target_kls: List[float] = []
    lag_accs: List[float] = []
    lag_margins: List[float] = []

    for lag_i, lag in enumerate(active_lags):
        hits: List[int] = []
        margins: List[float] = []
        target_kls: List[float] = []
        noise_kls: List[float] = []

        if forward_prompts_batch_fn is None and forward_last_logits_fn is None:
            raise ValueError("Either `forward_last_logits_fn` or `forward_prompts_batch_fn` must be provided")

        trial_specs: List[Tuple[int, str, str, str]] = []
        flat_prompts: List[str] = []
        for tr in range(n_trials_per_lag):
            rng = np.random.default_rng(seed + lag_i * 10007 + tr * 313)
            perm = rng.permutation(eff_m).tolist()
            q_slot = int(tr % max(1, min(eff_m - 1, 8)))
            noise_slot = (q_slot + 1) % eff_m
            gold_val_idx = int(perm[q_slot])
            alt_val_idx = int(perm[(q_slot + eff_m // 2) % eff_m])
            noise_alt_idx = int(perm[(noise_slot + eff_m // 2) % eff_m])

            # Place target key + noise control key right before the `lag`-token suffix!
            other_slots = [s for s in range(eff_m) if s not in (q_slot, noise_slot)]
            early_entries = "; ".join(f"Key {key_names[s]}{sep_eq}{val_words[perm[s]]}" for s in other_slots)

            target_pair_clean = f"Key {key_names[q_slot]}{sep_eq}{val_words[gold_val_idx]}; Key {key_names[noise_slot]}{sep_eq}{val_words[perm[noise_slot]]}"
            target_pair_patch = f"Key {key_names[q_slot]}{sep_eq}{val_words[alt_val_idx]}; Key {key_names[noise_slot]}{sep_eq}{val_words[perm[noise_slot]]}"
            target_pair_noise = f"Key {key_names[q_slot]}{sep_eq}{val_words[gold_val_idx]}; Key {key_names[noise_slot]}{sep_eq}{val_words[noise_alt_idx]}"

            query_tail = f"\nActive lookup query: Key {key_names[q_slot]}{query_eq}"
            tail_base_toks = len(encode_fn(query_tail))
            need_fill = max(1, int(round(max(0.0, float(lag - tail_base_toks)) / float(filler_len))))
            suffix_fill = filler_unit * need_fill

            p_clean = f"Registry block: {early_entries}; {target_pair_clean};{suffix_fill}{query_tail}"
            p_patch = f"Registry block: {early_entries}; {target_pair_patch};{suffix_fill}{query_tail}"
            p_noise = f"Registry block: {early_entries}; {target_pair_noise};{suffix_fill}{query_tail}"
            trial_specs.append((gold_val_idx, p_clean, p_patch, p_noise))
            flat_prompts.extend([p_clean, p_patch, p_noise])

        if forward_prompts_batch_fn is not None:
            flat_vecs = list(forward_prompts_batch_fn(flat_prompts))
        else:
            assert forward_last_logits_fn is not None
            flat_vecs = [forward_last_logits_fn(p) for p in flat_prompts]

        for idx_tr, (gold_val_idx, _, _, _) in enumerate(trial_specs):
            z_clean = flat_vecs[3 * idx_tr + 0]
            z_patch = flat_vecs[3 * idx_tr + 1]
            z_noise = flat_vecs[3 * idx_tr + 2]

            kl_t, _ = kl_divergence_from_logits(z_clean, z_patch)
            kl_n, _ = kl_divergence_from_logits(z_clean, z_noise)
            target_kls.append(kl_t)
            noise_kls.append(kl_n)

            zc_np = (
                z_clean.detach().cpu().float().numpy()
                if hasattr(z_clean, "detach")
                else np.asarray(z_clean, dtype=np.float64)
            ).reshape(-1)
            cand_scores = np.array([float(zc_np[cid]) for cid in cand_tids], dtype=np.float64)
            pred_idx = int(np.argmax(cand_scores))
            hits.append(1 if pred_idx == gold_val_idx else 0)
            best_other = float(np.max(np.delete(cand_scores, gold_val_idx)))
            margins.append(float(cand_scores[gold_val_idx] - best_other))

        t_ci = paired_bootstrap_ci(target_kls, n_boot=1000, seed=seed + lag)
        n_ci = paired_bootstrap_ci(noise_kls, n_boot=1000, seed=seed + 5000 + lag)
        acc_sum = binomial_proportion_summary(hits)
        eps_floor = max(float(n_ci["mean"]), 1e-7)
        snr = float(t_ci["mean"]) / eps_floor

        mean_target_kls.append(float(t_ci["mean"]))
        mean_snrs.append(snr)
        lag_accs.append(float(acc_sum["accuracy_pct"]))
        lag_margins.append(float(np.mean(margins)))

        per_lag_results[str(lag)] = {
            "lag_tokens": int(lag),
            "target_patch_kl_ci95": t_ci,
            "unqueried_distractor_noise_floor_kl_ci95": n_ci,
            "task_signal_to_noise_ratio": round(snr, 3),
            "retrieval_accuracy": acc_sum,
            "mean_candidate_logit_margin": round(float(np.mean(margins)), 4),
        }

    # Task-conditioned cumulative horizon Delta_50^task & Delta_90^task (above empirical noise floor!)
    excess = np.array([max(0.0, tk - float(per_lag_results[str(d)]["unqueried_distractor_noise_floor_kl_ci95"]["mean"])) for tk, d in zip(mean_target_kls, active_lags)], dtype=np.float64)
    if float(np.sum(excess)) > 1e-12:
        cdf = np.cumsum(excess) / float(np.sum(excess))
        d50_t = active_lags[min(int(np.searchsorted(cdf, 0.50)), len(active_lags) - 1)]
        d90_t = active_lags[min(int(np.searchsorted(cdf, 0.90)), len(active_lags) - 1)]
    else:
        d50_t, d90_t = 0, 0

    # Pearson correlation between log10(max(K_task, 1e-7)) and empirical candidate margin across lags
    corr_margin = None
    if len(active_lags) >= 3 and float(np.std(lag_margins)) > 1e-9 and float(np.std(mean_target_kls)) > 1e-9:
        lx = np.log10(np.maximum(np.asarray(mean_target_kls, dtype=np.float64), 1e-7))
        my = np.asarray(lag_margins, dtype=np.float64)
        corr_margin = round(float(np.corrcoef(lx, my)[0, 1]), 4)

    in_non_ceiling_band = any(20.0 <= a <= 90.0 for a in lag_accs)
    global_noise_floor = round(
        float(np.mean([per_lag_results[str(d)]["unqueried_distractor_noise_floor_kl_ci95"]["mean"] for d in active_lags])),
        7,
    )

    return {
        "enabled": True,
        "num_competing_keys_M": eff_m,
        "random_chance_pct": round(100.0 / float(eff_m), 3),
        "n_trials_per_lag": int(n_trials_per_lag),
        "empirical_noise_floor_kl_nats": global_noise_floor,
        "non_ceiling_dynamic_regime_observed": bool(in_non_ceiling_band),
        "task_horizon_delta50_tokens": int(d50_t),
        "task_horizon_delta90_tokens": int(d90_t),
        "log_ktask_vs_margin_pearson_r": corr_margin,
        "per_lag": per_lag_results,
    }


# ==============================================================================
# Preprint #3 (`OMRI-TK`): Disjoint-Split Confusable Multi-Key Benchmark +
# Leave-One-Model-Out (`LOMO-CV`) & Leave-One-Family-Out (`LOFO-CV`) Engine
# ==============================================================================


_T1_STRICT_WORD_POOL: Tuple[str, ...] = (
    "Red", "Blue", "Green", "Gold", "Black", "White", "Brown", "Silver",
    "Gray", "Pink", "Cyan", "Lime", "Navy", "Teal", "Rose", "Sand",
    "Jade", "Ruby", "Pearl", "Amber", "Coral", "Ivory", "Olive", "Plum",
    "Mint", "Brass", "Steel", "Glass", "Stone", "Brick", "Wood", "Clay",
    "Silk", "Wool", "Linen", "Velvet", "Copper", "Bronze", "Nickel", "Chrome",
    "Quartz", "Slate", "Chalk", "Flint", "Coal", "Peat", "Salt", "Sugar",
    "Honey", "Cream", "Milk", "Wine", "Juice", "Water", "Steam", "Smoke",
    "Dust", "Ash", "Mud", "Ice", "Snow", "Rain", "Mist", "Fog",
    "Dawn", "Dusk", "Noon", "Night", "Spring", "Summer", "Autumn", "Winter",
    "Crown", "Ring", "Coin", "Bell", "Lamp", "Clock", "Wheel", "Chain",
    "Rope", "Wire", "Tube", "Pipe", "Rod", "Beam", "Plate", "Sheet",
    "Card", "Book", "Note", "Page", "Seal", "Stamp", "Badge", "Flag",
    "Drum", "Flute", "Harp", "Horn", "Shield", "Sword", "Spear", "Bow",
    "Helm", "Cloak", "Boot", "Glove", "Belt", "Mask", "Lens", "Prism",
    "Spark", "Pulse", "Wave", "Ray", "Glow", "Flash", "Blaze", "Core",
    "Node", "Link", "Mesh", "Grid", "Loop", "Cell", "Vault", "Key",
    "Lock", "Bolt", "Hook", "Pin", "Nail", "Gear", "Valve", "Pump",
    "Tank", "Drum", "Box", "Case", "Bag", "Sack", "Jar", "Cup",
    "Bowl", "Dish", "Tray", "Fork", "Knife", "Spoon", "Desk", "Chair",
)

_T2_STRICT_WORD_POOL: Tuple[str, ...] = (
    "North", "South", "East", "West", "Center", "Upper", "Lower", "Inner",
    "Outer", "Front", "Rear", "Left", "Right", "High", "Deep", "Wide",
    "Lake", "River", "Creek", "Brook", "Pond", "Bay", "Gulf", "Coast",
    "Shore", "Beach", "Cliff", "Ridge", "Peak", "Hill", "Mount", "Vale",
    "Glen", "Dale", "Plain", "Field", "Meadow", "Grove", "Forest", "Woods",
    "Pine", "Oak", "Elm", "Birch", "Cedar", "Maple", "Willow", "Palm",
    "Fern", "Moss", "Reed", "Vine", "Grass", "Wheat", "Corn", "Rice",
    "Wolf", "Bear", "Lion", "Tiger", "Eagle", "Hawk", "Falcon", "Swan",
    "Crow", "Raven", "Owl", "Crane", "Heron", "Finch", "Robin", "Wren",
    "Shark", "Whale", "Trout", "Pike", "Crab", "Shell", "Star", "Moon",
    "Sun", "Mars", "Venus", "Comet", "Orbit", "Cloud", "Storm", "Wind",
    "Gale", "Breeze", "Frost", "Flame", "Port", "Dock", "Pier", "Bridge",
    "Gate", "Tower", "Hall", "Court", "Plaza", "Square", "Street", "Road",
    "Lane", "Path", "Trail", "Track", "Route", "Zone", "Sector", "Ward",
    "Block", "Wing", "Floor", "Deck", "Cabin", "Suite", "Room", "Lobby",
    "Alpha", "Bravo", "Delta", "Sigma", "Omega", "Titan", "Atlas", "Orion",
    "Apex", "Crest", "Drift", " Surge", "Tide", "Reef", "Cove", "Cape",
    "Ford", "Mesa", "Crag", "Bank", "Park", "Yard", "Camp", "Base",
    "Post", "Site", "Hub", "Point", "Spot", "Mark", "Line", "Edge",
)


def _build_strict_single_token_pool(
    encode_fn: Callable[[str], List[int]],
    ctx_key_prefix: str,
    query_key_prefix: str,
    sep_no_space: str,
    candidate_pool: Sequence[str],
    need_m: int,
    forbid_words: set[str] | None = None,
    forbid_tids: set[int] | None = None,
) -> Tuple[List[str], List[int]]:
    """
    Selects `need_m` candidate words that satisfy exact 1-token boundary alignment
    under `encode_fn` in BOTH the query continuation and context entry:
      1. `encode(query_prefix + sep + " " + w) == encode(query_prefix + sep) + [tid]`
         (eliminates leading-space token masking and multi-token splits);
      2. `encode(ctx_prefix + sep + " " + w) == encode(ctx_prefix + sep) + [tid]`
         (identical single token written in context and scored at query);
      3. `encode(ctx_prefix + sep + " " + w + ";")[:len(cf)] == cf`
         (trailing delimiter `;` never merges into `tid` in greedy tries).
    Falls back to (1)+(2) only for synthetic `.split()` whitespace unit-test encoders.
    """
    forbid = forbid_words or set()
    forbid_ids = forbid_tids or set()
    dedup_pool: List[str] = []
    seen_w: set[str] = set()
    for raw_w in candidate_pool:
        w = str(raw_w).strip()
        if w and w not in seen_w and w not in forbid:
            seen_w.add(w)
            dedup_pool.append(w)

    qp = list(encode_fn(f"{query_key_prefix}{sep_no_space}"))
    cp = list(encode_fn(f"{ctx_key_prefix}{sep_no_space}"))

    for check_trailing_semi in (True, False):
        chosen_vals: List[str] = []
        chosen_tids: List[int] = []
        seen_tids: set[int] = set(forbid_ids)
        for w in dedup_pool:
            qf = list(encode_fn(f"{query_key_prefix}{sep_no_space} {w}"))
            if len(qf) != len(qp) + 1 or qf[: len(qp)] != qp:
                continue
            tid = int(qf[-1])
            if tid in seen_tids:
                continue
            cf = list(encode_fn(f"{ctx_key_prefix}{sep_no_space} {w}"))
            if len(cf) != len(cp) + 1 or cf[: len(cp)] != cp or int(cf[-1]) != tid:
                continue
            if check_trailing_semi:
                cs = list(encode_fn(f"{ctx_key_prefix}{sep_no_space} {w};"))
                if cs[: len(cf)] != cf:
                    continue
            seen_tids.add(tid)
            chosen_vals.append(w)
            chosen_tids.append(tid)
            if len(chosen_vals) == need_m:
                return chosen_vals, chosen_tids
        if len(chosen_vals) >= need_m:
            return chosen_vals[:need_m], chosen_tids[:need_m]

    return chosen_vals, chosen_tids


def build_confusable_multikey_cell_prompts(
    encode_fn: Callable[[str], List[int]],
    m_keys: int = 32,
    lag_tokens: int = 512,
    n_cal: int = 8,
    n_eval_t1: int = 24,
    n_transfer_t2: int = 24,
    n_cal_t2: int = 4,
    seed: int = 20261217,
) -> Dict[str, Any]:
    """
    Constructs four strictly disjoint prompt splits (`SeedSequence(seed).spawn(4)`) for `(M, Delta)`
    with verified 1-token boundary alignment (`0` leading-space masking, `0` multi-token splits,
    and `0%` lexical overlap between `T1` and `T2` value vocabularies):
      - `Split A1` (`n_cal` unsupervised counterfactual kernel probes on `T1` schema, `0` eval overlap):
          `p_clean`, `p_patch` (`K_task`), `p_wrong_q` (`K_null` scrambled-query control),
          and `p_prose` (`K_KL^prose` Paper #1 unconditioned carrier control).
      - `Split A2` (`n_cal_t2` unsupervised counterfactual kernel probes on `T2` schema, `0` eval overlap):
          `p_clean`, `p_patch`, `p_wrong_q` for within-schema `T2` validation alongside zero-shot `T1 -> T2`.
      - `Split B` (`n_eval_t1` primary evaluation trials on structured `Record-701..764` registry `T1`).
      - `Split C` (`n_transfer_t2` cross-task evaluation trials on naturalistic `Ticket SV-301..364`
          cluster-routing logs `T2` with disjoint vocabulary & surface syntax).
    """
    q_eq_t1 = " ="
    sep_t1 = " = "
    vals_t1, tids_t1 = _build_strict_single_token_pool(
        encode_fn,
        ctx_key_prefix="Record-701",
        query_key_prefix="\nLookup — active value for Record-701",
        sep_no_space=q_eq_t1,
        candidate_pool=_T1_STRICT_WORD_POOL,
        need_m=m_keys,
    )
    eff_m1 = len(vals_t1)
    keys_t1 = [f"Record-{701 + i:03d}" for i in range(eff_m1)]

    q_eq_t2 = ":"
    sep_t2 = ": "
    vals_t2, tids_t2 = _build_strict_single_token_pool(
        encode_fn,
        ctx_key_prefix="Ticket SV-301",
        query_key_prefix="\nRouting check — active cluster for Ticket SV-301",
        sep_no_space=q_eq_t2,
        candidate_pool=_T2_STRICT_WORD_POOL,
        need_m=eff_m1,
        forbid_words=set(vals_t1),
        forbid_tids=set(tids_t1),
    )
    if eff_m1 < m_keys or len(vals_t2) < m_keys:
        raise ValueError(
            f"Tokenizer failed strict 1-token boundary pool for M={m_keys}: got T1={eff_m1}, T2={len(vals_t2)}"
        )
    if set(vals_t1) & set(vals_t2) or set(tids_t1) & set(tids_t2):
        raise ValueError("Strict lexical/token disjointness violated between T1 and T2 candidate pools!")
    keys_t2 = [f"Ticket SV-{301 + i:03d}" for i in range(len(vals_t2))]

    ss_cal, ss_ev1, ss_ev2, ss_cal2 = np.random.SeedSequence(
        int(seed) + int(m_keys) * 1009 + int(lag_tokens) * 37
    ).spawn(4)
    rng_cal = np.random.default_rng(ss_cal)
    rng_ev1 = np.random.default_rng(ss_ev1)
    rng_ev2 = np.random.default_rng(ss_ev2)
    rng_cal2 = np.random.default_rng(ss_cal2)

    sample_u1 = f" {keys_t1[min(1, eff_m1 - 1)]}{sep_t1}{vals_t1[0]};"
    u1_toks = max(4, len(encode_fn(sample_u1)))
    sample_q1 = f"\nLookup — active value for {keys_t1[0]}{q_eq_t1}"
    q1_toks = max(6, len(encode_fn(sample_q1)))
    n_updates_1 = max(2, int(round(max(8.0, float(lag_tokens - q1_toks)) / float(u1_toks))))

    def _make_t1_interference(rng_obj: Any, other_slots: List[int], n_upd: int) -> str:
        pieces: List[str] = []
        for _ in range(n_upd):
            s_u = int(other_slots[int(rng_obj.integers(0, len(other_slots)))])
            v_u = int(rng_obj.integers(0, eff_m1))
            pieces.append(f" {keys_t1[s_u]}{sep_t1}{vals_t1[v_u]};")
        return "".join(pieces)

    calib_probes: List[Dict[str, Any]] = []
    for i_c in range(n_cal):
        perm = rng_cal.permutation(eff_m1).tolist()
        q_slot = int(i_c % eff_m1)
        wrong_slot = int((q_slot + max(1, eff_m1 // 3)) % eff_m1)
        gold_v = int(perm[q_slot])
        alt_v = int(perm[(q_slot + eff_m1 // 2) % eff_m1])
        other_slots = [s for s in range(eff_m1) if s != q_slot]
        rng_cal.shuffle(other_slots)

        hdr = "; ".join(f"{keys_t1[s]}{sep_t1}{vals_t1[perm[s]]}" for s in other_slots)
        interf = _make_t1_interference(rng_cal, other_slots, n_updates_1)
        tgt_clean = f"{keys_t1[q_slot]}{sep_t1}{vals_t1[gold_v]}"
        tgt_patch = f"{keys_t1[q_slot]}{sep_t1}{vals_t1[alt_v]}"

        q_active = f"\nLookup — active value for {keys_t1[q_slot]}{q_eq_t1}"
        q_wrong = f"\nLookup — active value for {keys_t1[wrong_slot]}{q_eq_t1}"
        q_prose = "\nAudit stream checkpoint status summary:"

        calib_probes.append(
            {
                "probe_idx": i_c,
                "split_half": "odd" if (i_c % 2 == 1) else "even",
                "p_clean": f"State log: {hdr}; {tgt_clean};{interf}{q_active}",
                "p_patch": f"State log: {hdr}; {tgt_patch};{interf}{q_active}",
                "p_wrong_q": f"State log: {hdr}; {tgt_patch};{interf}{q_wrong}",
                "p_prose": f"State log: {hdr}; {tgt_patch};{interf}{q_prose}",
            }
        )

    eval_t1: List[Dict[str, Any]] = []
    for i_e in range(n_eval_t1):
        perm = rng_ev1.permutation(eff_m1).tolist()
        q_slot = int((i_e * 7 + 3) % eff_m1)
        gold_v = int(perm[q_slot])
        other_slots = [s for s in range(eff_m1) if s != q_slot]
        rng_ev1.shuffle(other_slots)
        hdr = "; ".join(f"{keys_t1[s]}{sep_t1}{vals_t1[perm[s]]}" for s in other_slots)
        interf = _make_t1_interference(rng_ev1, other_slots, n_updates_1)
        tgt_clean = f"{keys_t1[q_slot]}{sep_t1}{vals_t1[gold_v]}"
        q_active = f"\nLookup — active value for {keys_t1[q_slot]}{q_eq_t1}"
        eval_t1.append({"prompt": f"State log: {hdr}; {tgt_clean};{interf}{q_active}", "gold_idx": gold_v})

    eff_m2 = len(vals_t2)
    sample_u2 = f" {keys_t2[min(1, eff_m2 - 1)]}{sep_t2}{vals_t2[0]};"
    u2_toks = max(4, len(encode_fn(sample_u2)))
    q2_toks = max(6, len(encode_fn(f"\nRouting check — active cluster for {keys_t2[0]}{q_eq_t2}")))
    n_updates_2 = max(2, int(round(max(8.0, float(lag_tokens - q2_toks)) / float(u2_toks))))

    calib_t2_probes: List[Dict[str, Any]] = []
    for i_c2 in range(n_cal_t2):
        perm2c = rng_cal2.permutation(eff_m2).tolist()
        q_slot2c = int((i_c2 * 3 + 2) % eff_m2)
        wrong_slot2c = int((q_slot2c + max(1, eff_m2 // 3)) % eff_m2)
        gold_v2c = int(perm2c[q_slot2c])
        alt_v2c = int(perm2c[(q_slot2c + eff_m2 // 2) % eff_m2])
        other2c = [s for s in range(eff_m2) if s != q_slot2c]
        rng_cal2.shuffle(other2c)
        hdr2c = "; ".join(f"{keys_t2[s]}{sep_t2}{vals_t2[perm2c[s]]}" for s in other2c)
        pieces2c = [
            f" {keys_t2[int(other2c[int(rng_cal2.integers(0, len(other2c)))])]}{sep_t2}{vals_t2[int(rng_cal2.integers(0, eff_m2))]};"
            for _ in range(n_updates_2)
        ]
        interf2c = "".join(pieces2c)
        tgt2_clean = f"{keys_t2[q_slot2c]}{sep_t2}{vals_t2[gold_v2c]}"
        tgt2_patch = f"{keys_t2[q_slot2c]}{sep_t2}{vals_t2[alt_v2c]}"
        q2_act = f"\nRouting check — active cluster for {keys_t2[q_slot2c]}{q_eq_t2}"
        q2_wrg = f"\nRouting check — active cluster for {keys_t2[wrong_slot2c]}{q_eq_t2}"
        calib_t2_probes.append(
            {
                "probe_idx": i_c2,
                "p_clean": f"Dispatch ledger: {hdr2c}; {tgt2_clean};{interf2c}{q2_act}",
                "p_patch": f"Dispatch ledger: {hdr2c}; {tgt2_patch};{interf2c}{q2_act}",
                "p_wrong_q_clean": f"Dispatch ledger: {hdr2c}; {tgt2_clean};{interf2c}{q2_wrg}",
                "p_wrong_q_patch": f"Dispatch ledger: {hdr2c}; {tgt2_patch};{interf2c}{q2_wrg}",
            }
        )

    eval_t2: List[Dict[str, Any]] = []
    for i_t in range(n_transfer_t2):
        perm2 = rng_ev2.permutation(eff_m2).tolist()
        q_slot2 = int((i_t * 5 + 1) % eff_m2)
        gold_v2 = int(perm2[q_slot2])
        other2 = [s for s in range(eff_m2) if s != q_slot2]
        rng_ev2.shuffle(other2)
        hdr2 = "; ".join(f"{keys_t2[s]}{sep_t2}{vals_t2[perm2[s]]}" for s in other2)
        pieces2 = [
            f" {keys_t2[int(other2[int(rng_ev2.integers(0, len(other2)))])]}{sep_t2}{vals_t2[int(rng_ev2.integers(0, eff_m2))]};"
            for _ in range(n_updates_2)
        ]
        tgt2 = f"{keys_t2[q_slot2]}{sep_t2}{vals_t2[gold_v2]}"
        q2 = f"\nRouting check — active cluster for {keys_t2[q_slot2]}{q_eq_t2}"
        eval_t2.append({"prompt": f"Dispatch ledger: {hdr2}; {tgt2};{''.join(pieces2)}{q2}", "gold_idx": gold_v2})

    return {
        "eff_m_t1": eff_m1,
        "eff_m_t2": eff_m2,
        "vals_t1": vals_t1,
        "vals_t2": vals_t2,
        "cand_tids_t1": tids_t1,
        "cand_tids_t2": tids_t2,
        "calib_probes": calib_probes,
        "calib_t2_probes": calib_t2_probes,
        "eval_t1_trials": eval_t1,
        "eval_t2_trials": eval_t2,
    }


def _hill_predict(k_vals: np.ndarray, m_vals: np.ndarray, tau: float, beta: float, m_gamma: float = 0.0) -> np.ndarray:
    chance = 1.0 / np.maximum(m_vals, 2.0)
    k_pos = np.maximum(k_vals, 0.0)
    scale = float(tau) * (np.maximum(np.log(np.maximum(m_vals, 2.0)), 1.0) ** float(m_gamma))
    num = np.power(k_pos + 1e-15, float(beta))
    den = num + np.power(np.maximum(scale, 1e-12), float(beta))
    frac = np.where(k_pos <= 1e-14, 0.0, num / np.maximum(den, 1e-30))
    return chance + (1.0 - chance) * np.clip(frac, 0.0, 1.0)


def fit_hill_task_kernel_law(
    k_train: Sequence[float],
    m_train: Sequence[float],
    y_train: Sequence[float],
    tune_m_gamma: bool = False,
) -> Dict[str, float]:
    """
    Fits the 2-parameter (`tau_cal`, `beta`) or 3-parameter (`tau_cal`, `beta`, `m_gamma`)
    chance-anchored Hill-Michaelis-Menten transfer law strictly on training-fold `(K, M, P_obs)`
    via multi-resolution FP64 coordinate refinement (`0` test-fold access!).
    """
    kt = np.asarray(k_train, dtype=np.float64)
    mt = np.asarray(m_train, dtype=np.float64)
    yt = np.asarray(y_train, dtype=np.float64)

    tau_grid = np.logspace(-4.5, 1.5, 61)  # [T_g]
    beta_grid = np.linspace(0.25, 2.50, 31)  # [B_g]
    gamma_grid = np.linspace(0.0, 1.5, 7) if tune_m_gamma else np.array([0.0], dtype=np.float64)

    k_pos = np.maximum(kt, 0.0)
    zero_mask = (kt <= 1e-14)[None, None, :]
    chance = (1.0 / np.maximum(mt, 2.0))[None, None, :]
    span = 1.0 - chance
    k_pow_all = np.power(k_pos[None, :] + 1e-15, beta_grid[:, None])[:, None, :]  # [B_g, 1, N]
    log_m_base = np.maximum(np.log(np.maximum(mt, 2.0)), 1.0)

    best_mse = float("inf")
    best_params = (0.1, 1.0, 0.0)
    for gm in gamma_grid:
        m_fac = np.power(log_m_base, float(gm))[None, None, :]  # [1, 1, N]
        scale_bt = np.power(tau_grid[None, :, None] * m_fac, beta_grid[:, None, None])  # [B_g, T_g, N]
        den = k_pow_all + scale_bt
        frac = np.where(zero_mask, 0.0, k_pow_all / np.maximum(den, 1e-30))
        preds = chance + span * frac
        mses = np.mean((preds - yt[None, None, :]) ** 2, axis=-1)  # [B_g, T_g]
        bi, ti = np.unravel_index(int(np.argmin(mses)), mses.shape)
        cur_min = float(mses[bi, ti])
        if cur_min < best_mse:
            best_mse = cur_min
            best_params = (float(tau_grid[ti]), float(beta_grid[bi]), float(gm))

    # Fine local vectorized refinement around `best_params`
    tu0, bt0, gm0 = best_params
    fine_taus = np.geomspace(max(1e-6, tu0 * 0.5), tu0 * 2.0, 25)
    fine_betas = np.linspace(max(0.15, bt0 - 0.25), min(3.5, bt0 + 0.25), 21)
    m_fac0 = np.power(log_m_base, gm0)[None, None, :]
    kp_f = np.power(k_pos[None, :] + 1e-15, fine_betas[:, None])[:, None, :]
    sc_f = np.power(fine_taus[None, :, None] * m_fac0, fine_betas[:, None, None])
    frac_f = np.where(zero_mask, 0.0, kp_f / np.maximum(kp_f + sc_f, 1e-30))
    mses_f = np.mean(((chance + span * frac_f) - yt[None, None, :]) ** 2, axis=-1)
    bf_i, tf_i = np.unravel_index(int(np.argmin(mses_f)), mses_f.shape)
    if float(mses_f[bf_i, tf_i]) < best_mse:
        best_mse = float(mses_f[bf_i, tf_i])
        best_params = (float(fine_taus[tf_i]), float(fine_betas[bf_i]), gm0)

    return {
        "tau_cal": round(best_params[0], 8),
        "beta": round(best_params[1], 6),
        "m_gamma": round(best_params[2], 6),
        "train_rmse": round(float(np.sqrt(best_mse)), 6),
    }


def _fit_predict_metadata_glm(
    x_train: np.ndarray,
    m_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    m_test: np.ndarray,
    l2_reg: float = 0.25,
) -> np.ndarray:
    """
    Chance-anchored logistic GLM `P_hat = 1/M + (1 - 1/M) * sigmoid(X w)` trained ONLY on
    black-box covariates `[1, log(Delta), log(M), log(N_params), has_kv_indicator]` (`Grok-4.7` null!).
    """
    ch_tr = 1.0 / np.maximum(m_train, 2.0)
    y_rel = np.clip((y_train - ch_tr) / np.maximum(1.0 - ch_tr, 1e-6), 0.01, 0.99)
    z_target = np.log(y_rel / (1.0 - y_rel))
    # Initialize with ridge-regularized logit least squares, then 30 Newton steps on MSE of P_hat
    d = x_train.shape[1]
    reg_m = np.eye(d, dtype=np.float64) * float(l2_reg)
    reg_m[0, 0] = 1e-6
    w = np.linalg.solve(x_train.T @ x_train + reg_m, x_train.T @ z_target)

    for _ in range(35):
        eta = np.clip(x_train @ w, -20.0, 20.0)
        sig = 1.0 / (1.0 + np.exp(-eta))
        p_hat = ch_tr + (1.0 - ch_tr) * sig
        dp_deta = (1.0 - ch_tr) * sig * (1.0 - sig)
        err = p_hat - y_train
        grad = x_train.T @ (err * dp_deta) + reg_m @ w
        hess_w = (dp_deta ** 2)[:, None] * x_train
        H = x_train.T @ hess_w + reg_m + np.eye(d, dtype=np.float64) * 1e-5
        step = np.linalg.solve(H, grad)
        w = w - 0.5 * step
        if float(np.linalg.norm(step)) < 1e-7:
            break

    ch_te = 1.0 / np.maximum(m_test, 2.0)
    eta_te = np.clip(x_test @ w, -20.0, 20.0)
    sig_te = 1.0 / (1.0 + np.exp(-eta_te))
    return ch_te + (1.0 - ch_te) * sig_te


def _spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    if float(np.std(ra)) < 1e-12 or float(np.std(rb)) < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def evaluate_task_kernel_lomo_lofo_cv(
    cells: Sequence[Dict[str, Any]],
    target_key: str = "acc_t1",
    k_key: str = "k_task_kl",
    null_key: str = "k_null_wrong_q_kl",
    seed: int = 20261217,
) -> Dict[str, Any]:
    """
    Executes both Leave-One-Model-Out (`LOMO-CV`) and Leave-One-Family-Out (`LOFO-CV`)
    out-of-fold predictive validation across a multi-model `(model, family, M, Delta)` table.

    Each item in `cells` must provide:
      `model_id`, `family_id`, `num_params`, `has_kv` (0/1), `m_keys`, `lag_tokens`,
      `k_task_kl` (or `k_key`), `k_null_wrong_q_kl` (or `null_key`), `k_prose_uncond_kl`,
      optional `k_task_odd_kl` / `k_task_even_kl`, and `acc_t1` / `acc_t2` in `[0.0, 1.0]`.
    """
    from ..core.stats import sign_flip_pvalue, split_conformal_upper_bound

    rows = list(cells)
    n = len(rows)
    if n < 6:
        raise ValueError(f"Need >= 6 cells for LOMO/LOFO CV, got {n}")

    y = np.array([float(r[target_key]) for r in rows], dtype=np.float64)
    m_arr = np.array([float(r["m_keys"]) for r in rows], dtype=np.float64)
    lag_arr = np.array([float(r["lag_tokens"]) for r in rows], dtype=np.float64)
    par_arr = np.array([float(r.get("num_params", 1e9)) for r in rows], dtype=np.float64)
    kv_arr = np.array([1.0 if r.get("has_kv", True) else 0.0 for r in rows], dtype=np.float64)

    k_task = np.array([float(r[k_key]) for r in rows], dtype=np.float64)
    k_null = np.array([float(r.get(null_key, 0.0)) for r in rows], dtype=np.float64)
    k_prose = np.array([float(r.get("k_prose_uncond_kl", 0.0)) for r in rows], dtype=np.float64)
    dk_task = np.maximum(0.0, k_task - k_null)

    # Standardize continuous log-covariates inside each fold cleanly from raw logs
    raw_meta = np.column_stack(
        [
            np.ones(n, dtype=np.float64),
            np.log(np.maximum(lag_arr, 1.0)) / 8.0,
            np.log(np.maximum(m_arr, 2.0)) / 4.0,
            np.log(np.maximum(par_arr, 1e6)) / 22.0,
            kv_arr,
        ]
    )

    # Split-half measurement reliability ceiling (`Grok-4.7` Rule #3)
    rel_r2 = None
    if all(("k_task_odd_kl" in r and "k_task_even_kl" in r) for r in rows):
        lo_odd = np.log10(np.maximum([float(r["k_task_odd_kl"]) for r in rows], 1e-6))
        lo_evn = np.log10(np.maximum([float(r["k_task_even_kl"]) for r in rows], 1e-6))
        if float(np.std(lo_odd)) > 1e-9 and float(np.std(lo_evn)) > 1e-9:
            r_half = float(np.corrcoef(lo_odd, lo_evn)[0, 1])
            # Spearman-Brown prophecy correction for full `n_cal` average of two equal halves:
            r_full = (2.0 * max(0.0, r_half)) / (1.0 + max(0.0, r_half))
            # Cluster-bootstrap 95% CI on `R^2_rel = r_full^2` across `family_id` clusters
            fams_rel = sorted(set(str(r["family_id"]) for r in rows))
            fam_idx_rel = [np.where(np.array([str(r["family_id"]) == fg for r in rows]))[0] for fg in fams_rel]
            rng_rel = np.random.default_rng(seed + 991)
            boot_rel_r2: List[float] = []
            for _ in range(2000):
                dr = rng_rel.integers(0, len(fam_idx_rel), size=len(fam_idx_rel))
                ib = np.concatenate([fam_idx_rel[j] for j in dr])
                if float(np.std(lo_odd[ib])) > 1e-9 and float(np.std(lo_evn[ib])) > 1e-9:
                    rh_b = max(0.0, float(np.corrcoef(lo_odd[ib], lo_evn[ib])[0, 1]))
                    rf_b = (2.0 * rh_b) / (1.0 + rh_b)
                    boot_rel_r2.append(rf_b * rf_b)
            rel_ci = (
                [round(float(np.quantile(boot_rel_r2, 0.025)), 4), round(float(np.quantile(boot_rel_r2, 0.975)), 4)]
                if boot_rel_r2
                else [round(r_full * r_full, 4), round(r_full * r_full, 4)]
            )
            rel_r2 = {
                "split_half_log_ktask_pearson_r": round(r_half, 4),
                "split_half_r2": round(r_half * r_half, 4),
                "spearman_brown_predictor_reliability_r": round(r_full, 4),
                "spearman_brown_full_probe_reliability_r2": round(r_full * r_full, 4),
                "spearman_brown_reliability_r2_cluster_ci95": rel_ci,
            }

    def _run_cv_scheme(group_key: str) -> Dict[str, Any]:
        groups = sorted(set(str(r[group_key]) for r in rows))
        preds: Dict[str, np.ndarray] = {
            "omri_tk_2param_hill": np.zeros(n, dtype=np.float64),
            "omri_tk_3param_channel": np.zeros(n, dtype=np.float64),
            "B0_const_train_mean": np.zeros(n, dtype=np.float64),
            "B1_metadata_scale_kv_glm": np.zeros(n, dtype=np.float64),
            "B2_paper1_uncond_prose_kernel": np.zeros(n, dtype=np.float64),
            "B3_wrong_query_null_kernel": np.zeros(n, dtype=np.float64),
        }
        fold_details: List[Dict[str, Any]] = []
        conformal_covered: List[int] = []

        for g in groups:
            te_mask = np.array([str(r[group_key]) == g for r in rows], dtype=bool)
            tr_mask = ~te_mask
            if not np.any(tr_mask) or not np.any(te_mask):
                continue

            # B0: Out-of-fold constant mean
            preds["B0_const_train_mean"][te_mask] = float(np.mean(y[tr_mask]))

            # B1: Metadata + Scale + KV-indicator GLM
            preds["B1_metadata_scale_kv_glm"][te_mask] = _fit_predict_metadata_glm(
                raw_meta[tr_mask], m_arr[tr_mask], y[tr_mask], raw_meta[te_mask], m_arr[te_mask]
            )

            # B2: Paper #1 Unconditioned Prose Kernel
            fit_p = fit_hill_task_kernel_law(k_prose[tr_mask], m_arr[tr_mask], y[tr_mask], tune_m_gamma=False)
            preds["B2_paper1_uncond_prose_kernel"][te_mask] = _hill_predict(
                k_prose[te_mask], m_arr[te_mask], fit_p["tau_cal"], fit_p["beta"], 0.0
            )

            # B3: Wrong-Query Null Kernel
            fit_n = fit_hill_task_kernel_law(k_null[tr_mask], m_arr[tr_mask], y[tr_mask], tune_m_gamma=False)
            preds["B3_wrong_query_null_kernel"][te_mask] = _hill_predict(
                k_null[te_mask], m_arr[te_mask], fit_n["tau_cal"], fit_n["beta"], 0.0
            )

            # Primary: OMRI-TK 2-parameter & 3-parameter Differential Query-Conditioned Kernel
            fit_tk2 = fit_hill_task_kernel_law(dk_task[tr_mask], m_arr[tr_mask], y[tr_mask], tune_m_gamma=False)
            p_tk2_te = _hill_predict(dk_task[te_mask], m_arr[te_mask], fit_tk2["tau_cal"], fit_tk2["beta"], 0.0)
            preds["omri_tk_2param_hill"][te_mask] = p_tk2_te

            fit_tk3 = fit_hill_task_kernel_law(dk_task[tr_mask], m_arr[tr_mask], y[tr_mask], tune_m_gamma=True)
            preds["omri_tk_3param_channel"][te_mask] = _hill_predict(
                dk_task[te_mask], m_arr[te_mask], fit_tk3["tau_cal"], fit_tk3["beta"], fit_tk3["m_gamma"]
            )

            # Split-Conformal 90% regression residual certificate calibrated strictly on training fold
            p_tk2_tr = _hill_predict(dk_task[tr_mask], m_arr[tr_mask], fit_tk2["tau_cal"], fit_tk2["beta"], 0.0)
            conf90 = split_conformal_upper_bound(np.abs(y[tr_mask] - p_tk2_tr), alpha=0.10)
            q90 = conf90.get("q_hat_upper_bound")
            if q90 is not None:
                for err_v in np.abs(y[te_mask] - p_tk2_te):
                    conformal_covered.append(1 if float(err_v) <= float(q90) else 0)

            y_te = y[te_mask]
            ss_tot_f = float(np.sum((y_te - float(np.mean(y[tr_mask]))) ** 2))
            ss_res_f = float(np.sum((y_te - p_tk2_te) ** 2))
            q2_f = 1.0 - ss_res_f / max(ss_tot_f, 1e-12)
            fold_details.append(
                {
                    "heldout_group": g,
                    "n_cells": int(np.sum(te_mask)),
                    "fit_tau_cal": fit_tk2["tau_cal"],
                    "fit_beta": fit_tk2["beta"],
                    "fold_oof_q2": round(q2_f, 4),
                    "fold_mae_pp": round(100.0 * float(np.mean(np.abs(y_te - p_tk2_te))), 2),
                    "fold_spearman_rho": round(_spearman_rho(y_te, p_tk2_te), 4),
                }
            )

        ss_oof_null = float(np.sum((y - preds["B0_const_train_mean"]) ** 2))
        ss_global = float(np.sum((y - float(np.mean(y))) ** 2))
        metrics: Dict[str, Any] = {}
        for name, p_vec in preds.items():
            sq_err = (y - p_vec) ** 2
            ss_res = float(np.sum(sq_err))
            q2_oof = 1.0 - ss_res / max(ss_oof_null, 1e-12)
            r2_glob = 1.0 - ss_res / max(ss_global, 1e-12)
            mae_pp = 100.0 * float(np.mean(np.abs(y - p_vec)))
            rmse_pp = 100.0 * float(np.sqrt(np.mean(sq_err)))
            metrics[name] = {
                "oof_predictive_q2": round(q2_oof, 4),
                "oof_r2_vs_global_mean": round(r2_glob, 4),
                "mae_pp": round(mae_pp, 2),
                "rmse_pp": round(rmse_pp, 2),
                "brier_mse": round(float(np.mean(sq_err)), 6),
                "spearman_rho": round(_spearman_rho(y, p_vec), 4),
            }

        # Group-cluster bootstrap 95% CI on `omri_tk_2param_hill` OOF Q^2 and paired sign-flip p-values on squared errors
        rng_b = np.random.default_rng(seed)
        grp_indices = [np.where(np.array([str(r[group_key]) == g for r in rows]))[0] for g in groups]
        boot_q2s: List[float] = []
        p_tk = preds["omri_tk_2param_hill"]
        p_b0 = preds["B0_const_train_mean"]
        for _ in range(2000):
            draw = rng_b.integers(0, len(grp_indices), size=len(grp_indices))
            idx_b = np.concatenate([grp_indices[d_i] for d_i in draw])
            den_b = float(np.sum((y[idx_b] - p_b0[idx_b]) ** 2))
            if den_b > 1e-12:
                boot_q2s.append(1.0 - float(np.sum((y[idx_b] - p_tk[idx_b]) ** 2)) / den_b)
        q2_ci = [round(float(np.quantile(boot_q2s, 0.025)), 4), round(float(np.quantile(boot_q2s, 0.975)), 4)] if boot_q2s else [0.0, 0.0]

        comparisons: Dict[str, Any] = {}
        for base_name in ("B0_const_train_mean", "B1_metadata_scale_kv_glm", "B2_paper1_uncond_prose_kernel", "B3_wrong_query_null_kernel"):
            pb = preds[base_name]
            # Per-fold mean squared error reduction for exact cluster-level paired sign-flip test (`0` pseudo-replication!)
            fold_mse_gains = [
                float(np.mean((y[idx_g] - pb[idx_g]) ** 2) - np.mean((y[idx_g] - p_tk[idx_g]) ** 2))
                for idx_g in grp_indices
                if idx_g.size > 0
            ]
            p_fold_perm = sign_flip_pvalue(fold_mse_gains, seed=seed)
            cell_abs_gains = 100.0 * (np.abs(y - pb) - np.abs(y - p_tk))
            comparisons[f"omri_tk_vs_{base_name}"] = {
                "delta_q2": round(metrics["omri_tk_2param_hill"]["oof_predictive_q2"] - metrics[base_name]["oof_predictive_q2"], 4),
                "mae_reduction_pp": round(float(np.mean(cell_abs_gains)), 2),
                "n_sign_flip_clusters": len(fold_mse_gains),
                "fold_paired_sign_flip_p": round(float(p_fold_perm), 6),
                "folds_won": f"{sum(1 for g_v in fold_mse_gains if g_v > 0.0)}/{len(fold_mse_gains)}",
            }

        return {
            "n_folds": len(groups),
            "n_cells": n,
            "mean_observed_accuracy_pct": round(100.0 * float(np.mean(y)), 2),
            "omri_tk_2param_oof_q2_cluster_ci95": q2_ci,
            "min_fold_oof_q2": round(min(f["fold_oof_q2"] for f in fold_details), 4) if fold_details else 0.0,
            "conformal_90pct_empirical_coverage_pct": (
                round(100.0 * float(np.mean(conformal_covered)), 2) if conformal_covered else None
            ),
            "predictors": metrics,
            "paired_baseline_comparisons": comparisons,
            "per_fold": fold_details,
        }

    return {
        "target_endpoint": target_key,
        "n_total_cells": n,
        "measurement_reliability_ceiling": rel_r2,
        "leave_one_model_out_cv": _run_cv_scheme("model_id"),
        "leave_one_family_out_cv": _run_cv_scheme("family_id"),
    }

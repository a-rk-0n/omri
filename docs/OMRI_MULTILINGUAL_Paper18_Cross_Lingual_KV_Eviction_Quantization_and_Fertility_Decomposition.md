# OMRI Preprint #18 (`OMRI-MULTILINGUAL`): Cross-Lingual KV-Cache Eviction, Tokenizer-Fertility Decomposition, and Exploratory Script-Associated Attention-Rank Differences on `Tesla T4 (sm_75)`

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Software Suite:** `OMRI (Open LLM MRI) v1.2.3` (`54` Python modules, `Apache-2.0`; dataset/manuscript `CC-BY-4.0`)  
**Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) (previous `v1.2.2` software: [`10.5281/zenodo.25584617`](https://doi.org/10.5281/zenodo.25584617), Preprint #17: [`10.5281/zenodo.25584636`](https://doi.org/10.5281/zenodo.25584636))  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status & Pre-Registration Disclosure:** This document is a **self-deposited scientific preprint** archived on CERN Zenodo and has **not** undergone external academic journal or conference peer review (automated multi-vendor LLM Consilium panels audit arithmetic and internal consistency only and do not independently authenticate raw GPU execution, timestamps, or peer review). Protocol `OMRI_PAPER18_MULTILINGUAL_V123` (`prespec SHA-256: 6817b5d449943d3e...`) was locked **locally** before target-model GPU execution and is **not** registered on an external third-party registry (e.g., OSF); local locks are not independently timestamp-verified without an external anchor. All **`19` completed models** ran on single-provider headless Google Colab **`Tesla T4 (sm_75)`** containers (`torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`, pinned `transformers 5.20.2`, **`1` shared `pip_freeze_sha256`**, **`0` transformer layers offloaded**, host-RAM `embed_head_on_cpu`: none (`0` bytes offloaded), **`18/18` attention models profiled in situ**, **`0` cross-build profiler proxies**). Note: `torch 2.14.1+cu130` / `CUDA 13.0` / `triton 3.8.0` / `transformers 5.20.2` reflects the live Colab environment snapshot archived verbatim in `pip_freeze` inside the deposit JSON. `kivi_int4` in this paper is **simulated `fake_qdq`** (per-channel `K` / per-token `V`, `group=32`, `res=32`) probing **numerical sensitivity only** — it provides **zero** VRAM memory savings, and latency/memory are not measured here (see Preprint `#16` for real bit-packed `uint8` `PackedInt4`).

---

## Abstract

Cross-lingual KV-cache eviction benchmarks frequently insert ASCII codes or identifiers inside non-Latin prompts (`RU`, `ZH`) and compare fixed-token budgets across languages. Using **`omri.instruments.multilingual_mri`** (`OMRI v1.2.3`), we evaluate **`19` open-weight models** (`15` primary full-KV lineages + `4` non-primary controls: two `SWA` models [`gemma2_2b_swa`, non-binding `starcoder2_3b_swa`], one hybrid-SWA `nonfinite_fp16_control` [`gemma3_4b_swa`], and one zero-KV `mamba2-2.7b-hf` SSM control; non-peer-reviewed CERN Zenodo preprint deposit, local non-OSF prespec) across **`5` languages (`EN`, `RU`, `ZH`, `DE`, `FR`)** on a uniform single-provider headless Colab `Tesla T4 (sm_75)` fleet (`1` shared `pip_freeze_sha256`, `18/18` in-situ `torch.profiler` traces, `0` transformer layers offloaded).

Under the **primary ASCII-code probe (`Regime A`: token-matched `T=1536, K=502 [32.68%], S=4, R=249, A=249, d_mid ∈ {550,650,820} > 498`, single uppercase ASCII letter verified in situ after fixed `": "`)** with raw paired **`FP64 ΔKL_full` (no epsilon)** and per-contrast `full_fp16 >= 48/64` finite competence gates, **`0/3` primary `Holm(3)` hypotheses reject `H0`**:
- **`H1` (`ZH - EN`, `h2o_502`, `G=6`, `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES`):** mean **`-0.302240`** nats, median **`-0.394902`** nats (`2 pos / 4 neg`), `p_raw=0.250000`, **`p_Holm(3)=0.500000`**.
- **`H2` (`RU - EN`, `h2o_502`, `G=9`, `CONFIRMATORY_GE8` [nominal; `G_shape=7` descriptive; true `G_eff` unknown] — FAIL TO REJECT):** mean **`-0.384016`** nats, median **`-0.133649`** nats (`3 pos / 6 neg`), `p_raw=0.132812`, **`p_Holm(3)=0.398438`**, Wilcoxon `p=0.2500`. **Independence & CI caveats:** collapsing the `3` lineages sharing `(8,128,32)` drops `H2` to `G_shape=7` (`DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES`, `p_Holm=0.2344`); descriptive `10k BCa 95% CI [-0.8741, -0.0092]` is discordant with exact tests at `G=9` (and similarly ungated `all_finite` `H2` `G=15` gives `p_raw=0.0462`, `p_Holm=0.1386`, `BCa [-0.8647, -0.0727]`) and must **not** be cited as significance.
- **`H3` (`mean(RU,ZH) - EN`, `kivi_int4 fake_qdq`, `G=6`, `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES`):** mean **`0.001376`** nats, median **`0.002177`** nats (`5 pos / 1 neg`), `p_raw=0.281250`, **`p_Holm(3)=0.500000`** *(`O(10^-3)` nats numerical sensitivity gap; equivalence not tested)*.

In **exploratory, post-hoc, uncorrected telemetry (strictly outside `Holm(3)`)**, out-of-script ASCII value tokens inside Cyrillic (`RU`) and Hanzi (`ZH`) show higher `h2o_502` retention and stronger normalized H2O attention rank (lower numeric rank) than in `EN` — both on the **gated** rosters (`H2` `G=9`: `+10.5 pp`, `Δrank=-0.0405`; `H1` `G=6`: `+13.2 pp`, `Δrank=-0.0448`) and in ungated `n=15` means (Table 5b; selected per-lineage vectors in Appendix C). This association is **compatible with a script-switch salience hypothesis**, but is **not causally isolated**: H2O selects directly on attention scores (algorithmic coupling), pure-recency **`streaming_502`** (uncorrected, post-hoc; measures posterior degradation after guaranteed eviction of the original value-token KV entry — indirect information may persist in retained contextualized states) shows a different sign under a different arm/estimand (`RU +1.198` nats, `ZH +0.692` nats vs `EN`), and the **native-script multi-token noun control** (`ΔNLL/tok`, unequal estimand and cross-roster `n=14` for `RU`/`ZH` vs `n=15` for `EN/DE/FR`) shows a different descriptive ordering (`RU +3.167`, `ZH +2.334`, `DE +2.683`, `FR +2.978` vs `EN +1.382`) confounded by target token count, morphology, and training mix. In **`Regime B` (`N=36` parallel semantic records)**, the accounting identity `Phi_total = Lambda_len + R_B` holds by construction (`max err = 4.441e-16`), and **exploratory, uncorrected, non-equal-resource** proportional allocation (`K_B2 = max(64, round(0.33·T_L))` vs fixed `K_B1 = max(64, round(0.33·T_EN))`, allocating more tokens for observed gated cases where `F > 1`, across `4` languages without multiplicity control) is associated with lower KL on `9/9` `RU` (`+0.450` nats, floor permutation `p_perm=0.0039`) and `6/6` `ZH` (`+0.258` nats, floor permutation `p_perm=0.0312`) gated lineages.

---

## 1. Operational Definitions, Notation & Disclosures

1. **In-Situ Non-Lexical ASCII Code Pool (`dL = 0, Hamming = 1`):** From the `26` uppercase ASCII letters, `4` serve as 4-shot demo codes (`K, M, R, T`) and `2` visually ambiguous letters (`I, O`) are excluded, leaving **`20` candidate codes**. Each code is verified **in situ** inside full localized fact sentences and query suffixes after fixed ASCII delimiter `": "` so every counterfactual pair yields identical sequence length (`ΔL = 0`), `Hamming = 1`, and identical gold token ID across all `5` languages (`EN, RU, ZH, DE, FR`).
2. **Regime A (`T=1536, K=502 [32.68%]`):** `S = {0,1,2,3}` (`4` sinks), `R` = last `249` prefix tokens, `A` = top `249` tokens in `U = [4, T-249)` (`1,283` tokens) ranked by static **prefix-only** `FP32` Q-blocked (`q_block=128` for `T<=2048`, `256` for `T>2048`) H2O score `s_l(j) = Σ_h Σ_{q=j}^{T-1} α_{l,h,q,j}` captured inside custom `omri_p18_hook` dispatch (strictly **no query-token lookahead**; fused `SDPA` does not return attention matrices, so scoring re-runs prefill through the Q-blocked `FP32` hook, then switches back to native `sdpa`/`eager` for arm suffix decode). Deterministic tie-breaking uses `(-score, idx)`; normalized rank is `rank / (|U| - 1) ∈ [0, 1]` (`0` = highest attention score, `1` = lowest). `mid_evict` places value tokens at `d_mid ∈ {550, 650, 820}` (all `> 498`, guaranteeing `streaming_502 = S(4) + last 498` evicts the value token across all languages; note `fact_span` spans `[value_pos - pre, value_pos + post]`, with `d_val >= 550 > 498`). `inside_rec` (`d = 100 < 249`) is a retention control. `mid_evict` pools **`32` queries** (`16` counterfactual pairs cycled across `d_mid ∈ {550, 650, 820}` as `6/5/5` pairs = `12/10/10` queries, unweighted mean across all `32` queries); `inside_rec` separately evaluates **`8` queries** (`4` pairs) at `d = 100`. Note: standalone hook-vs-native prefill numerical agreement was not separately benchmarked in this sweep. `kivi_int4` applies simulated `fake_qdq` (per-channel `K` / per-token `V`, `g=32`, `res=32`) with flushed-fact assertions verified on `mid_evict`; **it does not alter VRAM usage and does not measure latency or memory**.
3. **KL Estimand & Aggregation:** `D_KL(P_full || Q_arm)` is evaluated over the **full vocabulary `V`** by casting reference and arm final-position logits to `FP32` then computing shifted log-softmax in **`FP64` with zero epsilon**, averaged unweighted across queries within each lineage to form one paired lineage contrast `x_g`. Accuracy (`top-1 Acc%`) uses denominator `n_queries = 32` per stratum (`64` on the gate).
4. **Regime B (`N=36` Parallel Records + `EN_len_matched` Control):** All `5` languages encode the same `36` parallel records, yielding `F(m, L) = T_L / T_EN`. Outcome `Y(L, T, K)` is the lineage mean `FP64 D_KL(P_full || Q_H2O(K))` over `8` counterfactual pairs (`16` queries) with budget split `sink = 4`, `recent = (K - 4) // 2`, `attn = K - 4 - recent` (static prefix-only H2O scoring). Fixed budget `K_B1 = max(64, round(0.33·T_EN))` and proportional control `K_B2_L = max(64, round(0.33·T_L))` define `Recovery_B2(L) = Y(L, T_L, K_B1) - Y(L, T_L, K_B2_L)` (positive = proportional budget lowers KL), paired with an English non-repeating ledger `EN_len_L` matching exact `(T_L, d_tok, K_B1)` for every `L ≠ EN`, satisfying the **accounting identity by construction** (not an empirical causal validation; max rounding error across shards `4.441e-16`, `= 2^-51`):
   $$\Phi_{\text{total}}(L) = \underbrace{Y(\text{EN\_len}_L, T_L, K_{B1}) - Y(\text{EN}, T_{\text{EN}}, K_{B1})}_{\Lambda_{\text{len}}(L)} + \underbrace{Y(L, T_L, K_{B1}) - Y(\text{EN\_len}_L, T_L, K_{B1})}_{R_B(L)}$$
   Because `EN_len_L` changes ledger content as well as token length, `Lambda_len` is a **length-matched English control contrast** (not an isolated causal length effect), and `R_B` absorbs residual cross-lingual differences (translation verbosity, morphology, script-switch salience, pretraining exposure — **never** a "pure tokenizer" effect).
5. **Native-Script Multi-Token Control (Strictly Outside `Holm(3)`):** Separate bank of concrete native-script material nouns (`8` targets, `4` demos excluded), scored strictly via exact `FP64` teacher-forced summed and per-token `ΔNLL = NLL_arm - NLL_full`. (`RU`/`ZH` `n=14` because `deepseek_7b` had `n_items=0` in `build_native_script_control_items` after the `len(pref)==1536` check)
6. **Per-Contrast Competence Gates & Clean `Holm(3)`:** Disjoint `32`-pair (`64`-query) `full_fp16` gate per language precedes eviction/quantization. Lineage `m` enters `H1` iff `EN ≥ 48/64` & `ZH ≥ 48/64`, `H2` iff `EN ≥ 48/64` & `RU ≥ 48/64`, `H3` iff `EN, RU, ZH ≥ 48/64` (all logits finite). All three contrasts remain inside the `m=3` `Holm(3)` family (conservatively penalizing `H2` by `×3` even though `H1`/`H3` are `G < 8` descriptive). Exact `p_raw` / `p_perm` denotes the **two-sided magnitude-weighted `2^G` permutation sign-flip test of the mean** (distinct from an unweighted binomial sign test; e.g., `8/9` positive gives unweighted `0.0391` vs permutation `0.0195`). Holm step-down monotonicity sets `H2: 3 × 0.1328125 = 0.3984375`, `H1: max(0.3984375, 2 × 0.25) = 0.500000`, and `H3: max(0.500000, 1 × 0.28125) = 0.500000`. Auto-downgrade `G < 8 → DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` applies identically to primary, sensitivity, and LOLO tables.
7. **Glossary:** `T` = prefix length in tokens; `K` = retained KV-cache tokens; `S` = sink block; `R` = recent window; `A` = H2O attention-selected block; `U` = candidate eviction pool; `d_mid` = distance from prefix end to target value token; `F(m, L)` = tokenizer token-count ratio `T_L / T_EN`; `G` = gate-passing primary lineage count; `val_kept` = fraction of `(query, layer)` instances where H2O retains the target value token; `norm_rank` = normalized H2O attention rank within `U`.
8. **Artifact Provenance (exact 64-hex SHA-256):**
   - `prespec`: `6817b5d449943d3e4df4fa0d09b4ac35653ed426d472fe76c3c0e941d8193237`
   - `design_consilium`: `5fd496595205257493272c9af6e4b5dc219a28535e9ea8f635d2ee03018a12c4`
   - `empirical`: `9ba82410e1db47d7db2d242d0633b4048c7366f39db4d07336fc17f9ea9c0c5e`
   - `sensitivity`: `1a5fcedd9bab7f65e7b999c51b841925d6e61dc8416139f3c8e1c74511cf1b75`
   - `omri_bundle` (`54` modules): `04f21c9cb3d61ec01b2b341c322e20d85db501d1e755e164f6fab4d8377a413b`
   - `pip_freeze_sha256` (`1` shared across all `19` shards; full `706`-package list archived inside `empirical` JSON; note identical pip fingerprints do not prove bit-identical OS containers or deterministic GPU kernels): `af7a171412084a998eb0d3079465f1b33d413ccfe4a894c70d93d7c87da9a436`

---

## 2. Cohort, Competence Gate, Fertility & Regime A Results

### Table 1. Full Cohort (`19` OK Models: `15` Primary + `4` Controls), GPU Placement, Fertility & Per-Language Gate (`≥48/64 ✓`)

| Lineage (`model_id`) | Group | (`h_kv`, `d`, `L`) | VRAM MiB / Offload | Pool (`n`) | `F_RU` | `F_ZH` | `F_DE` | `F_FR` | Gate `EN` | `RU` | `ZH` | `DE` | `FR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloomz_3b` (`bigscience/bloomz-3b`) | `primary_G_kv [ALiBi]` | (32,80,30) | 7099 / 0 | `nonlexical_ascii_letters` (20) | 1.95 | 1.18 | 1.34 | 1.09 | 52/64✓ | 29/64✗ | 30/64✗ | 13/64✗ | 12/64✗ |
| `danube3_4b` (`h2oai/h2o-danube3-4b-chat`) | `primary_G_kv` | (8,120,24) | 8009 / 0 | `nonlexical_ascii_letters` (20) | 1.40 | 1.24 | 1.20 | 1.17 | 57/64✓ | 64/64✓ | 47/64✗ | 59/64✓ | 56/64✓ |
| `deepseek_7b` (`deepseek-ai/deepseek-llm-7b-chat`) | `primary_G_kv` | (32,128,30) | 14152 / 0 | `nonlexical_ascii_letters` (20) | 0.59 | 0.57 | 1.29 | 1.21 | 59/64✓ | 4/64✗ | 4/64✗ | 17/64✗ | 13/64✗ |
| `falcon3_3b` (`tiiuae/Falcon3-3B-Instruct`) | `primary_G_kv` | (4,256,22) | 6735 / 0 | `nonlexical_ascii_letters` (20) | 2.14 | 1.56 | 1.29 | 1.12 | 64/64✓ | 64/64✓ | 62/64✓ | 64/64✓ | 58/64✓ |
| `granite31_2b` (`ibm-granite/granite-3.1-2b-instruct`) | `primary_G_kv` | (8,64,40) | 5363 / 0 | `nonlexical_ascii_letters` (20) | 1.55 | 1.15 | 1.23 | 1.20 | 45/64✗ | 54/64✓ | 64/64✓ | 64/64✓ | 63/64✓ |
| `llama32_3b` (`unsloth/Llama-3.2-3B-Instruct`) | `primary_G_kv` | (8,128,28) | 6476 / 0 | `nonlexical_ascii_letters` (20) | 1.38 | 1.23 | 1.27 | 1.23 | 64/64✓ | 55/64✓ | 60/64✓ | 62/64✓ | 63/64✓ |
| `mistral_7b` (`unsloth/mistral-7b-instruct-v0.3`) | `primary_G_kv` | (8,128,32) | 14364 / 0 | `nonlexical_ascii_letters` (20) | 1.39 | 1.24 | 1.20 | 1.17 | 64/64✓ | 64/64✓ | 64/64✓ | 64/64✓ | 64/64✓ |
| `nemotron4_4b` (`nvidia/Nemotron-Mini-4B-Instruct`) | `primary_G_kv` | (8,128,32) | 8374 / 0 | `nonlexical_ascii_letters` (20) | 1.21 | 1.15 | 1.06 | 1.08 | 60/64✓ | 61/64✓ | 62/64✓ | 64/64✓ | 61/64✓ |
| `olmo2_1b` (`allenai/OLMo-2-0425-1B-Instruct`) | `primary_G_kv` | (16,128,16) | 3185 / 0 | `nonlexical_ascii_letters` (20) | 1.68 | 1.35 | 1.27 | 1.24 | 53/64✓ | 29/64✗ | 42/64✗ | 55/64✓ | 57/64✓ |
| `phi4_mini` (`microsoft/Phi-4-mini-instruct`) | `primary_G_kv` | (8,128,32) | 7704 / 0 | `nonlexical_ascii_letters` (20) | 1.26 | 1.21 | 1.15 | 1.13 | 64/64✓ | 64/64✓ | 64/64✓ | 64/64✓ | 64/64✓ |
| `qwen3_4b` (`Qwen/Qwen3-4B`) | `primary_G_kv` | (8,128,36) | 8177 / 0 | `nonlexical_ascii_letters` (20) | 1.37 | 1.14 | 1.22 | 1.18 | 64/64✓ | 64/64✓ | 64/64✓ | 64/64✓ | 61/64✓ |
| `sarashina22_3b` (`sbintuitions/sarashina2.2-3b-instruct-v0.1`) | `primary_G_kv [SP†]` | (8,160,32) | 6894 / 0 | `nonlexical_ascii_letters` (20) | 1.49 | 1.31 | 1.23 | 1.23 | 62/64✓ | 28/64✗ | 6/64✗ | 29/64✗ | 26/64✗ |
| `smollm3_3b` (`HuggingFaceTB/SmolLM3-3B`) | `primary_G_kv` | (4,128,36) | 6108 / 0 | `nonlexical_ascii_letters` (20) | 1.38 | 1.23 | 1.27 | 1.23 | 62/64✓ | 64/64✓ | 44/64✗ | 59/64✓ | 58/64✓ |
| `stablelm3_3b` (`stabilityai/stablelm-zephyr-3b`) | `primary_G_kv` | (32,80,32) | 6140 / 0 | `nonlexical_ascii_letters` (20) | 1.85 | 1.80 | 1.38 | 1.29 | 42/64✗ | 42/64✗ | 38/64✗ | 13/64✗ | 45/64✗ |
| `yi15_6b` (`01-ai/Yi-1.5-6B-Chat`) | `primary_G_kv` | (4,128,32) | 11998 / 0 | `nonlexical_ascii_letters` (20) | 1.53 | 1.11 | 1.33 | 1.27 | 58/64✓ | 53/64✓ | 45/64✗ | 45/64✗ | 58/64✓ |
| `gemma2_2b_swa` (`unsloth/gemma-2-2b-it`) | `swa_control` | (4,256,26) | 5351 / 0 | `nonlexical_ascii_letters` (20) | 1.22 | 1.12 | 1.10 | 1.09 | 21/64✗ | 27/64✗ | 61/64✓ | 63/64✓ | 53/64✓ |
| `gemma3_4b_swa` (`unsloth/gemma-3-4b-it`) | `nonfinite_fp16_control [NaN‡]` | (4,256,34)* | 8541 / 0 | `nonlexical_ascii_letters` (20) | 1.20 | 1.12 | 1.12 | 1.11 | 0/64✗ | 0/64✗ | 0/64✗ | 0/64✗ | 0/64✗ |
| `mamba2_0kv` (`AntonV/mamba2-2.7b-hf`) | `zero_kv_control` | zero-KV (SSM) | 5457 / 0 | — | — | — | — | — | — | — | — | — | — |
| `starcoder2_3b_swa` (`bigcode/starcoder2-3b`) | `swa_control [non-bind]` | (2,128,30) | 6192 / 0 | `nonlexical_ascii_letters` (20) | 1.56 | 1.15 | 1.23 | 1.20 | 63/64✓ | 64/64✓ | 51/64✓ | 48/64✓ | 56/64✓ |

*Notes: `VRAM MiB / Offload` = peak allocated CUDA MiB / transformer decoder layers offloaded (`0` on every completed model; `0` host-RAM embedding/head fallbacks; comparative arm-level VRAM savings are **not** measured here). `F_L = T_L / T_EN` on the `N=36` parallel corpus (`deepseek_7b` yields `F_RU=711/1215 ≈ 0.59` [`0.5852`] and `F_ZH=690/1215 ≈ 0.57` [`0.5679`] — it is **excluded** by competence gating from all Table 6 gated cells). `[SP†]` `sarashina22_3b` loaded via pre-installed `sentencepiece==0.2.3` (`0` pip changes, exact `get_piece_size() == cfg.vocab_size` parity) because `transformers 5.20.2` misroutes its binary `tokenizer.model` to `TikTokenConverter`. `[non-bind]` `starcoder2_3b_swa` has `SWA=4096 > T=1536`, so sliding-window truncation does not bind at `T=1536`. `[NaN‡]` `gemma3_4b_swa` is a hybrid-SWA KV model serving as the **`nonfinite_fp16_control`** (`(4,256,34)*` = config geometry; Table 7 profiler trace confirms attention kernels ran before producing non-finite outputs on `sm_75 FP16`, exact overflow sub-op not isolated); **only `mamba2_0kv` is a zero-KV SSM control**. Note that per-contrast gating selects competent lineages (`danube3_4b` fails `ZH` at `47/64`, one query below cutoff), so conclusions apply strictly to gate-passing models.*

### Table 2. Regime A (`T=1536, K=502 [32.68%], d_mid ∈ {550,650,820} > 498`) — Mean `FP64 KL_full` in nats (post-eviction `mid_evict` `top-1 Acc%`, `n=32`, rounded 3 d.p.)

| Lineage | `H2O_502` `EN` / `RU` / `ZH` (`Acc%`) | `H2O_502` `DE` / `FR` | `Stream_502` `EN` / `RU` / `ZH` | `KIVI_INT4` `EN` / `RU` / `ZH` | `H1` (`ZH-EN`) | `H2` (`RU-EN`) | `H3` (`KIVI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloomz_3b` | 2.688 (0%) / 1.156 (0%) / 1.122 (0%) | 0.883 (0%) / 0.590 (0%) | 5.480 (0%) / 6.102 (0%) / 7.871 (0%) | 0.009 (44%) / 0.003 (12%) / 0.014 (3%) | -1.566 | -1.531 | -0.0009 |
| `danube3_4b` | 0.259 (6%) / 0.578 (44%) / 0.738 (0%) | 0.835 (22%) / 0.600 (25%) | 2.682 (0%) / 3.179 (0%) / 3.173 (0%) | 0.011 (94%) / 0.003 (100%) / 0.007 (75%) | 0.479 | 0.319 | -0.0061 |
| `deepseek_7b` | 0.830 (84%) / 0.587 (9%) / 0.161 (3%) | 0.566 (16%) / 0.507 (12%) | 3.195 (0%) / 4.694 (0%) / 6.902 (0%) | 0.042 (88%) / 0.015 (9%) / 0.038 (3%) | -0.669 | -0.243 | -0.0160 |
| `falcon3_3b` | 1.897 (25%) / 1.172 (69%) / 0.849 (56%) | 1.704 (19%) / 1.032 (31%) | 5.027 (0%) / 7.174 (0%) / 5.000 (0%) | 0.009 (100%) / 0.006 (100%) / 0.004 (100%) | -1.048 | -0.725 | -0.0040 |
| `granite31_2b` | 0.438 (0%) / 0.452 (9%) / 0.710 (31%) | 0.159 (75%) / 0.517 (53%) | 3.949 (0%) / 5.331 (0%) / 3.718 (0%) | 0.022 (44%) / 0.009 (66%) / 0.021 (100%) | 0.272 | 0.014 | -0.0075 |
| `llama32_3b` | 0.428 (72%) / 0.295 (56%) / 0.165 (91%) | 0.518 (53%) / 0.270 (56%) | 3.780 (0%) / 3.207 (0%) / 4.739 (0%) | 0.006 (100%) / 0.007 (88%) / 0.009 (94%) | -0.263 | -0.134 | 0.0024 |
| `mistral_7b` | 2.100 (34%) / 0.440 (88%) / 1.530 (22%) | 1.173 (56%) / 1.628 (34%) | 3.784 (0%) / 6.239 (0%) / 4.025 (0%) | 0.002 (100%) / 0.003 (100%) / 0.005 (100%) | -0.570 | -1.659 | 0.0019 |
| `nemotron4_4b` | 0.541 (47%) / 0.900 (34%) / 0.623 (3%) | 1.150 (6%) / 1.789 (0%) | 4.613 (0%) / 5.089 (0%) / 5.435 (0%) | 0.005 (94%) / 0.013 (97%) / 0.005 (94%) | 0.082 | 0.359 | 0.0037 |
| `olmo2_1b` | 2.039 (9%) / 0.422 (0%) / 0.421 (0%) | 2.629 (0%) / 1.530 (0%) | 3.411 (0%) / 3.308 (0%) / 3.602 (0%) | 0.004 (88%) / 0.017 (28%) / 0.007 (44%) | -1.617 | -1.616 | 0.0082 |
| `phi4_mini` | 0.018 (100%) / 0.200 (100%) / 0.529 (75%) | 0.053 (100%) / 0.223 (100%) | 3.306 (0%) / 4.768 (0%) / 4.483 (0%) | 0.005 (100%) / 0.005 (100%) / 0.011 (100%) | 0.511 | 0.182 | 0.0031 |
| `qwen3_4b` | 2.670 (16%) / 1.647 (16%) / 2.143 (28%) | 2.043 (16%) / 2.388 (0%) | 5.420 (0%) / 6.738 (0%) / 6.399 (0%) | 0.001 (100%) / 0.004 (100%) / 0.000 (100%) | -0.527 | -1.023 | 0.0011 |
| `sarashina22_3b` | 1.639 (22%) / 0.535 (6%) / 0.380 (0%) | 1.004 (19%) / 0.617 (3%) | 4.151 (0%) / 5.657 (0%) / 5.236 (0%) | 0.017 (97%) / 0.012 (9%) / 0.010 (12%) | -1.259 | -1.104 | -0.0059 |
| `smollm3_3b` | 1.537 (0%) / 0.782 (9%) / 0.471 (0%) | 1.050 (0%) / 0.581 (0%) | 4.733 (0%) / 4.997 (0%) / 5.094 (0%) | 0.011 (88%) / 0.005 (100%) / 0.009 (81%) | -1.066 | -0.754 | -0.0044 |
| `stablelm3_3b` | 0.797 (41%) / 1.800 (3%) / 2.371 (0%) | 0.461 (0%) / 0.937 (9%) | 5.795 (0%) / 10.635 (0%) / 13.074 (0%) | 0.052 (59%) / 0.101 (69%) / 0.014 (53%) | 1.574 | 1.003 | 0.0054 |
| `yi15_6b` | 0.485 (44%) / 0.464 (6%) / 0.264 (44%) | 0.467 (12%) / 0.272 (28%) | 3.433 (0%) / 6.169 (0%) / 4.330 (0%) | 0.011 (88%) / 0.007 (56%) / 0.043 (44%) | -0.221 | -0.021 | 0.0143 |
| `gemma2_2b_swa` | 0.297 (12%) / 0.234 (47%) / 0.291 (78%) | 0.719 (69%) / 0.285 (41%) | 4.883 (0%) / 4.158 (0%) / 7.573 (0%) | 0.011 (9%) / 0.008 (38%) / 0.005 (97%) | -0.006 | -0.062 | -0.0044 |
| `starcoder2_3b_swa` | 1.087 (3%) / 0.289 (25%) / 0.510 (3%) | 0.796 (0%) / 0.302 (0%) | 3.269 (0%) / 2.664 (0%) / 1.878 (0%) | 0.005 (100%) / 0.003 (94%) / 0.003 (91%) | -0.578 | -0.798 | -0.0026 |

*Note: `kivi_int4` is simulated `fake_qdq` numerical sensitivity only (**does not alter VRAM usage; latency/memory are not measured here**). All `Acc%` values (including `KIVI_INT4`) are post-eviction `mid_evict` accuracy (`n=32`, distinct from the `n=64` gate). Values are rounded to `3 d.p.`, so visual differences may differ by `~0.001` from Table 3 / Appendix B `6 d.p.` JSON vectors.*

---

## 3. Clean `Holm(3)` Inference & Exploratory Sensitivity Strata

### Table 3. Primary `Holm(3)` Family (Per-Contrast Immutable `48/64` Finite Gate; Raw Paired `FP64 ΔKL_full`, No Epsilon)

| Hypothesis (Raw Paired `FP64 ΔKL_full`, nats, no `eps`) | `G` | Tier | Mean | Median | `pos/neg/tie` | `p_raw` (`2^G`) | `p_Holm(3)` | `p_Bonf(3)` | Wilcoxon `p_2s` (`W+`/`W-`/`W_min`) | `10k BCa 95% CI`† | Decision (`α=0.05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1` `ZH - EN` (`h2o_502`) | 6 | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` | -0.302240 | -0.394902 | 2/4/0 | 0.250000 | **0.500000** | 0.750000 | 0.218750 (`4/17/4`) | `[-0.6708, 0.1307]` | **DESCRIPTIVE (`G<8`)** |
| `H2` `RU - EN` (`h2o_502`) | 9 | `CONFIRMATORY_GE8` | -0.384016 | -0.133649 | 3/6/0 | 0.132812 | **0.398438** | 0.398438 | 0.250000 (`12/33/12`) | `[-0.8741, -0.0092]` | **FAIL TO REJECT** |
| `H3` `mean(RU,ZH) - EN` (`kivi_int4`) | 6 | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` | 0.001376 | 0.002177 | 5/1/0 | 0.281250 | **0.500000** | 0.843750 | 0.437500 (`15/6/6`) | `[-0.0020, 0.0027]` | **DESCRIPTIVE (`G<8`)** |

*†`BCa 95% CI` intervals (`10,000` resamples, `family_id`-sorted, `PCG64 seed=20261231`) are **descriptive companions** and must **not** be cited as significance: `BCa` coverage is unreliable at small `G` (`H2` `G=9` `BCa [-0.8741, -0.0092]` is discordant with exact `2^G` permutation `p_raw=0.132812` / `p_Holm=0.398438` and Wilcoxon `p=0.250000`; similarly `drop_shape_8x128x32` `H1` at `G=3` gives `BCa [-1.0477, -0.3509]` at `p_raw=0.25`). Exact sign-flip validity assumes **independent lineage-level sign symmetry under `H0`** (not merely zero population mean). `G < 8` enforces `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` (`H1`/`H3` cannot be confirmatory in this cohort). `W_min = min(W+, W-)`; Wilcoxon ties handled via standard mid-rank convention (`0` ties observed in primary contrasts). `FAIL TO REJECT` ≠ equivalence (`TOST` was not prespecified). Shared `(h_kv, d, L) = (8, 128, 32)` geometry across `3` passing lineages (`mistral_7b`, `nemotron4_4b`, `phi4_mini`) — as well as shared pretraining corpora — challenges strict lineage independence (nominal prespecified lineage count `G=9`; geometry-cluster sensitivity `G_shape=7` descriptive; true effective independent sample size `G_eff` unknown).*

### Table 4. Sensitivity Strata (STRICTLY EXPLORATORY — Outside Primary `Holm(3)`)

| Stratum (EXPLORATORY / Outside Primary `Holm(3)`) | Roster Note | `H1` `G` / mean (`p_Holm`) | `H2` `G` / mean (`p_Holm`) | `H3` `G` / mean (`p_Holm`) |
| :--- | :---: | :---: | :---: | :---: |
| `all_finite_primary` | ungated (`H2` `p_raw=0.0462`) | 15 / -0.3924 (`0.2135`) | 15 / -0.4623 (`0.1386`) | 15 / -0.0003 (`0.8750`) |
| `gate_ge_36_of_64_exploratory` | relaxed `>=36/64` | 12 / -0.1993 (`1.0000`) | 11 / -0.2217 (`1.0000`) | 11 / 0.0009 (`1.0000`) |
| `full_gpu_no_cpu_emb_only` | no-op (identical to primary) | 6 / -0.3022 (`0.5000`) | 9 / -0.3840 (`0.3984`) | 6 / 0.0014 (`0.5000`) |
| `drop_alibi_bloomz` | no-op (identical to primary) | 6 / -0.3022 (`0.5000`) | 9 / -0.3840 (`0.3984`) | 6 / 0.0014 (`0.5000`) |
| `drop_shape_8x128x32` | min 2-s `p=0.25` at `G=3` | 3 / -0.6125 (`0.5000`) | 6 / -0.3896 (`0.4688`) | 3 / -0.0001 (`1.0000`) |
| `collapse_identical_shapes` | clustered by `(h_kv,d,L)` | 4 / -0.4574 (`0.5000`) | 7 / -0.3872 (`0.2344`) | 4 / 0.0006 (`0.7500`) |
| `companion_dNLL_gold_gated` | single-tok `ΔNLL_gold` | 6 / -0.3240 (`0.6250`) | 9 / -0.4699 (`0.4688`) | 6 / -0.0028 (`0.7812`) |

*Note: Every row in Table 4 is strictly exploratory and carries zero confirmatory weight. `full_gpu_no_cpu_emb_only` and `drop_alibi_bloomz` are **no-ops** (identical roster to primary: `0` models used host-RAM embeddings and `bloomz_3b` already failed `RU`/`ZH` gates). In ungated `all_finite_primary` (`G=15`), `H2` shows an uncorrected nominal `p_raw=0.0462` (`p_Holm=0.1386`, not rejected). Note `drop_shape_8x128x32` has `G=3` on `H1`/`H3` (minimum attainable two-sided permutation `p = 0.25`).*

---

## 4. Exploratory Telemetry: Script-Associated H2O Rank/Retention Patterns & Parallel Fertility Decomposition

*All analyses in §4 are **strictly exploratory, post-hoc, uncorrected, and outside the primary `Holm(3)` family**. Because `H2O_502` selects tokens directly using attention scores, the rank–retention relationship is partly algorithmically coupled rather than independent causal validation.*

### Table 5a. Matched Gated-Roster Telemetry (`H1` `G=6`, `H2` `G=9`): Paired Attention-Rank, Retention, Correlations & Matched Estimand Comparison

| Paired Gated Contrast (`48/64` finite, Exploratory) | `G` | `EN` vs `L` `val_kept` | Paired `Δval_kept` (`p_perm`) | `EN` vs `L` `norm_rank` | Paired `Δrank` (`p_perm`) | `ρ(Δval_kept, ΔKL)`* | `ρ(Δrank, ΔKL)`* | `Δ(Stream-H2O)` (`p_perm`) | Matched-Roster, Different-Estimand: `ASCII ΔNLL` vs `Native ΔNLL/tok` (`L-EN`, `n`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1` (`ZH - EN`) | 6 | `49.8%` vs `62.9%` | **`+13.2 pp`** (`0.0312`) | `0.2464` vs `0.2016` | **`-0.0448`** (`0.0312`) | `-0.600` | `0.600` | `+0.994` (`0.0312`) | `-0.324` vs `+1.280` (`n=6`) |
| `H2` (`RU - EN`) | 9 | `48.4%` vs `58.9%` | **`+10.5 pp`** (`0.0469`) | `0.2465` vs `0.2061` | **`-0.0405`** (`0.0273`) | `-0.483` | `0.417` | `+1.582` (`0.0195`) | `-0.470` vs `+1.708` (`n=9`) |

*Note: On the exact same gated lineages entering Table 3, out-of-script ASCII value tokens exhibit higher `H2O_502` retention (`RU-EN +10.5 pp`, `ZH-EN +13.2 pp`; `Δ` computed from unrounded values — `62.9 - 49.8` displays `13.1` at `1 d.p.`) and stronger normalized attention rank (`lower = higher attention`: `RU-EN -0.0405`, `ZH-EN -0.0448`). Selected per-lineage inputs appear in Appendix C (confirming that gated `H2` `RU` mean `58.9%` and ungated `n=15` `RU` mean `58.9%` coincide to `1 d.p.` numerically from distinct rosters; this numerical coincidence is **not** evidence that gating is non-informative). Tables 5a and 5b are **not combinable into one effect size**. `*`Spearman `ρ` values at `n=6`/`n=9` are uncorrected, coarse (`~0.03` granularity at `n=6`), and collinear across rank and retention (hypothesis-generating only). `Δ(Stream-H2O)` measures posterior degradation after guaranteed eviction of the original value-token KV entry (`d_mid > 498`; indirect information may persist in retained contextualized states) minus `H2O_502`, so it is compatible with—but does not independently prove—attention rescue.*

### Table 5b. Ungated Exploratory Overview (`n=15` Primary; Native `RU/ZH` `n=14`)

| Language (Ungated Exploratory, `n=15` except Native `RU/ZH` `n=14`) | `H2O_502` `fact_span` | `H2O_502` `val_kept` (`n=15`) | `norm_rank` (`n=15`) | `base_H` (nats) | `inside_rec` `H2O` | `Stream_502 - EN` (gated `G`) | Matched `ASCII ΔNLL_gold` (`n`) | Native `n_tok` (`n`) | Native `H2O ΔNLL/tok` (`pos/n`) | Native `KIVI ΔNLL/tok` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EN`** | `35.5%` | `44.5%` | `0.2652` | 1.478 | 0.476 | 0 (ref) | `1.860` (`15`) | 1.27 (`15`) | `1.382` (`14/15`) | -0.0015 |
| **`RU`** | `33.0%` | `58.9%` | `0.2054` | 1.566 | 0.470 | `+1.198` (`p=0.0195`, `G=9`) | `1.490` (`14`) | 3.20 (`14`) | `3.167` (`14/14`) | 0.0133 |
| **`ZH`** | `37.0%` | `61.8%` | `0.1993` | 1.496 | 0.386 | `+0.692` (`p=0.0625`, `G=6`) | `1.804` (`14`) | 3.67 (`14`) | `2.334` (`14/14`) | 0.0048 |
| **`DE`** | `34.5%` | `41.8%` | `0.2833` | 1.445 | 0.345 | `+0.810` (`p=0.1094`, `G=9`) | `1.765` (`15`) | 1.99 (`15`) | `2.683` (`15/15`) | -0.0094 |
| **`FR`** | `28.3%` | `45.0%` | `0.2704` | 1.778 | 0.399 | `+0.119` (`p=0.7012`, `G=10`) | `1.718` (`15`) | 1.80 (`15`) | `2.978` (`15/15`) | 0.0414 |

*Note: All rows in Table 5b except `Stream_502 - EN` (gated `G`) are ungated exploratory averages (`n=15` primary; `n=14` for `RU`/`ZH` native-script). `base_H` = mean `FP64` Shannon entropy (nats) of the uncompressed `full_fp16` next-token distribution; `fact_span` = mean fraction of tokenized fact-sentence tokens retained by `H2O_502`; `inside_rec H2O` = mean `FP64 KL_full` (nats) when `d=100 < 249`. Arithmetic native `H2O ΔNLL/tok` differences vs `EN` (`RU-EN = +1.785`, `ZH-EN = +0.952`, `DE-EN = +1.301`, `FR-EN = +1.596` nats/tok) show a **different descriptive cross-language ordering** than ASCII `KL_full` — **not** an identified reversal — because target token length (`n_tok`), morphology, metric (`multi-tok ΔNLL/tok` vs `1-tok KL_full`), and cohort membership (`n=14`) all change simultaneously (Latin multi-token `DE`/`FR` are likewise elevated).*

### Table 6. `Regime B` Parallel Semantic Decomposition (`Phi_total = Lambda_len + R_B`, `max err = 4.441e-16`) & Realized Budgets (Outside `Holm(3)`)

| Language | Gated `G` | `Phi_total` (`G`) | `Lambda_len` (`G`) | `R_B` (`G`) | `B2` recov. [budget-confounded] (`G`, `pos/neg`, `p_perm`*) | Mean `T_L` / `K_B1` / `K_B2_L` (`n=15`) | `F(m,L)` mean `[min, max]` (`n=15`) | `ρ(F, Phi)` / `ρ(F, R_B)` (`n=15`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RU`** | 9 | -0.361 | -0.073 | -0.288 | `0.450` (9/0, `0.0039`) | 1752 / 394 / 578 | 1.477 `[0.59, 2.14]` | `-0.159` / `-0.458` |
| **`ZH`** | 6 | -0.362 | 0.140 | -0.502 | `0.258` (6/0, `0.0312`) | 1463 / 394 / 483 | 1.231 `[0.57, 1.80]` | `0.021` / `-0.418` |
| **`DE`** | 9 | -0.035 | 0.099 | -0.134 | `0.283` (7/2, `0.0352`) | 1486 / 394 / 490 | 1.248 `[1.06, 1.38]` | `-0.165` / `-0.219` |
| **`FR`** | 10 | -0.319 | -0.090 | -0.228 | `0.173` (8/2, `0.0078`) | 1421 / 394 / 469 | 1.190 `[1.08, 1.29]` | `-0.193` / `-0.225` |

*Note: Denominators are explicitly noted in column headers (`Phi_total`, `Lambda_len`, `R_B`, and `B2 recov.` use gated `G`; `T_L`, `K_B1`, `K_B2_L`, `F(m,L)`, and Spearman `ρ` use all `15` finite primary lineages — exploratory and unadjusted). `p_perm*` = exact two-sided magnitude-weighted `2^G` permutation p-value (`9/9` gives minimum `2/512 = 0.0039`, `6/6` gives `2/64 = 0.0312`). For the observed gated lineages where `K_B2_L > K_B1`, positive `B2` recovery reflects extra token budget rather than equal-resource superiority. Non-monotonic negative `b2_recovery` among **gated** lineages with `K_B2 > K_B1` (`F > 1`): DE: `phi4_mini` (`F=1.15, K_B1=348→K_B2=402, recov=-0.035`), `smollm3_3b` (`F=1.27, K_B1=345→K_B2=438, recov=-0.083`); FR: `nemotron4_4b` (`F=1.08, K_B1=430→K_B2=465, recov=-0.006`), `phi4_mini` (`F=1.13, K_B1=348→K_B2=394, recov=-0.032`). Spearman `ρ` at `n=15` with multiple confounders is hypothesis-generating only.*

---

## 5. Uniform Single-Provider `Tesla T4 (sm_75)` Provenance

### Table 7. Per-Model Environment Build, `pip_freeze` Hash, Device Map & In-Situ `torch.profiler` CUDA Kernels

| Model (`family_id`) | Provider / GPU | `torch` / `triton` / `tf` | `pip_freeze` (`SHA[:10]`) | `hf_device_map` | Unforced In-Situ `torch.profiler` Top Attention/GEMM CUDA Kernel (Prefill `P`, Decode `D`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `bloomz_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `eager` (in-situ) · P: `void (anonymous namespace)::softmax_warp_forward<c10::… (74684µs, n=30)` · D: `void (anonymous namespace)::softmax_warp_forward<c10::… (226µs, n=30)` |
| `danube3_4b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (55715µs, n=24)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (1524µs, n=24)` |
| `deepseek_7b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (81255µs, n=30)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (1815µs, n=30)` |
| `falcon3_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTorchMemE… (52734µs, n=22)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTorchMemE… (1818µs, n=22)` |
| `granite31_2b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_64x64_rf_sm75(PyTorchMemEffA… (44809µs, n=40)` · D: `fmha_cutlassF_f16_aligned_64x64_rf_sm75(PyTorchMemEffA… (2771µs, n=40)` |
| `llama32_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (48262µs, n=28)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (1438µs, n=28)` |
| `mistral_7b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (85733µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (2122µs, n=32)` |
| `nemotron4_4b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (45850µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (1785µs, n=32)` |
| `olmo2_1b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (15651µs, n=16)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (832µs, n=16)` |
| `phi4_mini` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (51221µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (1646µs, n=32)` |
| `qwen3_4b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (69847µs, n=36)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (2069µs, n=36)` |
| `sarashina22_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTorchMemE… (89776µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTorchMemE… (2321µs, n=32)` |
| `smollm3_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (38501µs, n=36)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (1510µs, n=36)` |
| `stablelm3_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (60250µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (1592µs, n=32)` |
| `yi15_6b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (73917µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (1954µs, n=32)` |
| `gemma2_2b_swa` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `eager` (in-situ) · P: `void (anonymous namespace)::softmax_warp_forward<c10::… (16319µs, n=26)` · D: `void (anonymous namespace)::softmax_warp_forward<c10::… (125µs, n=26)` |
| `gemma3_4b_swa` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTorchMemE… (83090µs, n=34)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTorchMemE… (2455µs, n=34)` |
| `mamba2_0kv` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | N/A (zero-KV SSM no-op) |
| `starcoder2_3b_swa` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`af7a171412`) | `0` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (48872µs, n=30)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorchMemEff… (1583µs, n=30)` |

*Note: `18/18` attention models were profiled **in situ** during their primary benchmark run on `colab_1xt4` (`torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`, `transformers 5.20.2`) hosts with matching reported software fingerprints (`1` shared `pip_freeze_sha256` across all `19` OK shards; `0` cross-build proxies; `0` transformer layers offloaded). On `gemma3_4b_swa`, the profiler trace confirms SDPA attention kernels executed before non-finite FP16 outputs occurred. Matching package fingerprints and kernel traces do **not** guarantee bit-identical containers or deterministic GPU execution. Full untruncated `pip_freeze` lists (`706` packages) and kernel traces are archived in `omri_paper18_multilingual_empirical.json`.*

---

## 6. Limitations, Controls & Threats to Validity

1. **Confounding of Script-Switch Salience, Target Length & Algorithmic Coupling:** `Regime A` achieves exact `ΔL=0, Hamming=1` single-token parity via ASCII codes after `": "`, which is associated with higher `H2O_502` retention in `RU`/`ZH` vs `EN` (partly coupled to H2O's attention-score selection). Native-script teacher-forced `ΔNLL/tok` removes script-switching but introduces multi-token target-length differences (`EN 1.27`, `DE 1.99`, `FR 1.80`, `RU 3.20`, `ZH 3.67` tokens — exact Table 5b values). Testing causal script salience requires holding **both** native script and single-token target ID counts fixed (or performing within-sentence script swaps under matched tokenizers).
2. **Per-Contrast Power, Shape Clustering & Selection:** `H1` and `H3` fall below `G=8` and downgrade to descriptive status; `H2` (`G=9`) retains `CONFIRMATORY_GE8` conditional on lineage independence/sign symmetry, though `3` lineages share `(8,128,32)` (shape collapse reduces `H2` to `G=7`). Competence gating restricts findings to models passing `>=48/64` in each language. `H3` (`kivi_int4`) tests `fake_qdq` numerical sensitivity only, with no equivalence margin (`TOST`).
3. **Hardware & Benchmark Scope:** Single-fact needle retrieval (`T=1536`, `Regime B <= 3840`) on `FP16 Tesla T4 (sm_75)` does not establish cross-hardware robustness (`BF16`, Hopper/Blackwell FlashAttention-3), long-context `≥32K`, multi-hop QA, free-form generation, or fused quantization-eviction latency/VRAM.
4. **Controls:** `gemma3_4b_swa` (`0/64` `EN`, `fp16_finite_ok=False`) serves as the `nonfinite_fp16_control` (non-finite outputs observed on `sm_75 FP16`). `mamba2_0kv` is the sole zero-KV SSM control (`max_noop_diff=0.0`, `noop_kl_nats=0.0`). `gemma2_2b_swa` (`eager` softcap) and `starcoder2_3b_swa` (`SWA=4096`, non-binding at `T=1536`) are non-primary SWA controls.
5. **Governance & Peer-Review Status:** Local internal SHA-pinned prespec (`NOT` OSF; not independently timestamp-anchored). Self-deposited CERN Zenodo preprint; **not** peer-reviewed.

---

## References

1. Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.* NeurIPS 2023.
2. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks (StreamingLLM).* ICLR 2024.
3. Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024.
4. Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics, 6(2), 65-70.
5. Efron, B. (1987). *Better Bootstrap Confidence Intervals (BCa).* Journal of the American Statistical Association, 82(397), 171-185.

---

## Appendix A. Leave-One-Lineage-Out (`LOLO`) Robustness by Contrast (Exploratory)

| Contrast | Dropped `family_id` | `G-1` | Mean | `p_raw` | `p_Holm(3)`* | `p_Bonf(3)` | Tier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1` | `falcon3_3b` | 5 | -0.15315 | `0.500000` | `0.562500` | `1.000000` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H1` | `llama32_3b` | 5 | -0.31009 | `0.375000` | `0.562500` | `1.000000` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H1` | `mistral_7b` | 5 | -0.24871 | `0.437500` | `0.562500` | `1.000000` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H1` | `nemotron4_4b` | 5 | -0.37918 | `0.187500` | `0.398438` | `0.562500` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H1` | `phi4_mini` | 5 | -0.46498 | `0.125000` | `0.375000` | `0.375000` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H1` | `qwen3_4b` | 5 | -0.25733 | `0.437500` | `0.562500` | `1.000000` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H2` | `danube3_4b` | 8 | -0.47193 | `0.101562` | `0.304688` | `0.304688` | `CONFIRMATORY_GE8` |
| `H2` | `falcon3_3b` | 8 | -0.34139 | `0.242188` | `0.726562` | `0.726562` | `CONFIRMATORY_GE8` |
| `H2` | `llama32_3b` | 8 | -0.41531 | `0.148438` | `0.445312` | `0.445312` | `CONFIRMATORY_GE8` |
| `H2` | `mistral_7b` | 8 | -0.22460 | `0.265625` | `0.750000` | `0.796875` | `CONFIRMATORY_GE8` |
| `H2` | `nemotron4_4b` | 8 | -0.47694 | `0.101562` | `0.304688` | `0.304688` | `CONFIRMATORY_GE8` |
| `H2` | `phi4_mini` | 8 | -0.45471 | `0.101562` | `0.304688` | `0.304688` | `CONFIRMATORY_GE8` |
| `H2` | `qwen3_4b` | 8 | -0.30418 | `0.265625` | `0.750000` | `0.796875` | `CONFIRMATORY_GE8` |
| `H2` | `smollm3_3b` | 8 | -0.33773 | `0.250000` | `0.750000` | `0.750000` | `CONFIRMATORY_GE8` |
| `H2` | `yi15_6b` | 8 | -0.42935 | `0.140625` | `0.421875` | `0.421875` | `CONFIRMATORY_GE8` |
| `H3` | `falcon3_3b` | 5 | 0.00245 | `0.062500` | `0.187500` | `0.187500` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H3` | `llama32_3b` | 5 | 0.00117 | `0.437500` | `0.500000` | `1.000000` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H3` | `mistral_7b` | 5 | 0.00126 | `0.437500` | `0.500000` | `1.000000` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H3` | `nemotron4_4b` | 5 | 0.00091 | `0.500000` | `0.500000` | `1.000000` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H3` | `phi4_mini` | 5 | 0.00104 | `0.500000` | `0.500000` | `1.000000` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |
| `H3` | `qwen3_4b` | 5 | 0.00143 | `0.375000` | `0.500000` | `1.000000` | `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` |

*Note: `*p_Holm(3)` recomputes `Holm(3)` after dropping one lineage from that single contrast while holding the other two primary raw p-values fixed. On `H3`, `falcon3_3b` is the sole negative lineage; removing it produces `5/5` unanimous positive contrasts (`p_raw = 0.0625`, `p_Holm = 0.1875`), while **every** leave-one-lineage-out mean remains positive (`+0.00091` to `+0.00245`). Dropping the shared `(8,128,32)` geometry (`Table 4`) changes the `H3` mean to `-0.0001`, so shape sensitivity rather than single-lineage deletion drives mean-direction instability.*

## Appendix B. Rounded Primary Lineage Vectors (`6 d.p.`, `family_id`-Sorted; `H1-H3` `Regime A` Only; full precision in JSON)

| `family_id` | `H1_h2o502_ZH_vs_EN_dKL` | `H2_h2o502_RU_vs_EN_dKL` | `H3_kivi4_RUZH_vs_EN_dKL` |
| :--- | :---: | :---: | :---: |
| `danube3_4b` | — (gate) | `0.319313` | — (gate) |
| `falcon3_3b` | `-1.047694` | `-0.724993` | `-0.003973` |
| `llama32_3b` | `-0.263007` | `-0.133649` | `0.002418` |
| `mistral_7b` | `-0.569866` | `-1.659374` | `0.001936` |
| `nemotron4_4b` | `0.082468` | `0.359359` | `0.003693` |
| `phi4_mini` | `0.511457` | `0.181575` | `0.003064` |
| `qwen3_4b` | `-0.526796` | `-1.022733` | `0.001116` |
| `smollm3_3b` | — (gate) | `-0.754312` | — (gate) |
| `yi15_6b` | — (gate) | `-0.021330` | — (gate) |

*Note: `DE`/`FR` are outside the primary `Holm(3)` family and therefore omitted here.*

## Appendix C. Selected Per-Lineage Inputs Underlying Tables 5a–6 (`n=15` Primary; full-precision complete vectors in deposited JSON)

| `family_id` | Gate `RU`/`ZH` | `EN`/`RU`/`ZH` `val_kept` (`%`) | `EN`/`RU`/`ZH` `norm_rank` | `b2_recov` `RU`/`ZH`/`DE`/`FR` |
| :--- | :---: | :---: | :---: | :---: |
| `bloomz_3b` | `✗/✗` | `19.2 / 51.0 / 30.1` | `0.3560 / 0.2557 / 0.3236` | `0.036 / 0.053 / 0.110 / 0.053` |
| `danube3_4b` | `✓/✗` | `28.5 / 48.2 / 52.9` | `0.2925 / 0.2238 / 0.2029` | `0.174 / 0.101 / 0.041 / 0.092` |
| `deepseek_7b` | `✗/✗` | `54.8 / 88.1 / 89.2` | `0.2473 / 0.0973 / 0.0878` | `-0.587 / -0.333 / 1.021 / 0.371` |
| `falcon3_3b` | `✓/✓` | `45.0 / 56.2 / 68.2` | `0.2770 / 0.2232 / 0.2077` | `0.519 / 0.219 / 0.910 / 0.235` |
| `granite31_2b` | `✗/✗` | `61.3 / 75.0 / 85.5` | `0.1790 / 0.1491 / 0.1011` | `0.256 / -0.194 / 0.258 / 1.216` |
| `llama32_3b` | `✓/✓` | `46.3 / 73.1 / 77.0` | `0.2779 / 0.1900 / 0.1795` | `0.035 / 0.049 / 0.151 / 0.144` |
| `mistral_7b` | `✓/✓` | `25.8 / 51.5 / 35.9` | `0.3220 / 0.2416 / 0.2907` | `0.323 / 0.254 / 0.058 / 0.584` |
| `nemotron4_4b` | `✓/✓` | `61.5 / 46.5 / 62.7` | `0.2050 / 0.2412 / 0.1902` | `0.500 / 0.327 / 0.331 / -0.006` |
| `olmo2_1b` | `✗/✗` | `16.2 / 21.3 / 23.0` | `0.4069 / 0.3356 / 0.3187` | `0.399 / 0.016 / 0.871 / 0.097` |
| `phi4_mini` | `✓/✓` | `75.0 / 77.4 / 75.6` | `0.1631 / 0.1540 / 0.1390` | `0.039 / 0.052 / -0.035 / -0.032` |
| `qwen3_4b` | `✓/✓` | `44.9 / 49.7 / 58.1` | `0.2336 / 0.2156 / 0.2024` | `1.605 / 0.649 / 0.304 / 0.322` |
| `sarashina22_3b` | `✗/✗` | `32.1 / 61.0 / 68.2` | `0.2966 / 0.1887 / 0.1697` | `0.279 / 0.278 / 0.730 / 0.181` |
| `smollm3_3b` | `✓/✗` | `43.9 / 59.2 / 64.2` | `0.2561 / 0.1956 / 0.1914` | `0.330 / -0.001 / -0.083 / 0.089` |
| `stablelm3_3b` | `✗/✗` | `48.1 / 57.3 / 62.3` | `0.2737 / 0.2006 / 0.2187` | `-1.050 / 0.452 / 0.504 / 0.096` |
| `yi15_6b` | `✓/✗` | `64.6 / 68.0 / 73.4` | `0.1916 / 0.1697 / 0.1666` | `0.527 / -0.062 / -0.028 / 0.200` |

---

*Released with `OMRI v1.2.3` (`Apache-2.0` software, `CC-BY-4.0` paper/data). Motto: `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`.*

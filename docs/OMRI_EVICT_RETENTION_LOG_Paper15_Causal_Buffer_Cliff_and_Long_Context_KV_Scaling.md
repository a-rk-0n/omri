# OMRI Preprint #15 (`OMRI-EVICT-RETENTION-LOG`, `v1.2.0`): Policy-Buffer Boundary Tomography, Per-Layer Retention Conservation Logging, and Long-Context `K`-Axis Scaling (`512`–`16,384` Tokens)

> **Author:** Mike Mantush ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
> **Date:** `2026-12-23 UTC` · **Software:** `OMRI (Open LLM MRI) v1.2.0` (`Apache-2.0`) · **Manuscript / Data License:** `CC-BY-4.0`  
> **Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*  
> **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Previous Version (`v1.1.9`, Preprint #14):** [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404)  
> **Pre-Specification SHA-256 (64 hex):** `e673075f7a5c6f3212ae3456566f0a2861fc2e21db806a13c3a2aabd298cfde9`  
> **Empirical Ledger SHA-256 (64 hex):** `92041bcebe696fd4eeb795a51b848d83a572917a4b073cdfc5b6ab1113568b41`  
> **Sensitivity Stats SHA-256 (64 hex):** `e972065f873cf63a2931a6c99648320033889c662f22c6e156d6ffc78ce45c35`  
> **Rounding Policy:** All probabilities, primary means/medians, BCa endpoints, and Appendix B lineage vectors are printed to 6 decimal places (IEEE-754 ties-to-even).

> **Publication Status Disclosure:** This is a **self-deposited scientific preprint**. Automated multi-vendor adversarial LLM reviews and clean-room hardware CI gates (`23/23` unit tests, `4/4` GitHub Actions matrix, clean-room Colab `T4` verification) were used strictly for bug, arithmetic, and reporting audit and do **not** constitute external academic journal or conference peer review. Exact `2^G` magnitude-weighted sign-flip permutation *p*-values are **exact conditional on analysis-unit independence, sign-symmetry under the null, and competence-gate selection**.

---

## Abstract

Preprint #14 (`OMRI-KVCACHE-CONFIRM-7B`) left two open gaps: (i) its recent-buffer hypothesis for `H2O` / `SnapKV` vs `StreamingLLM` lacked logged per-query token-retention counts and a fixed-`T` buffer-boundary intervention, and (ii) it ran a cross-version `transformers` split (`internlm3` on `4.49.0` vs `5.20.2`) capped at `T = 1,536`. Here we execute **`OMRI-EVICT-RETENTION-LOG`** (`OMRI v1.2.0`) across **17 model-level analysis units** (`13` primary `G_kv` Transformers, `2` hybrids, `2` zero-KV `O(1)` engineering no-op controls; **`internlm3` dropped** to enforce single-version `5.20.2`; **`45,697`** deterministic `2×15 GB Tesla T4` `bfloat16` forward calls; global `max_chain_rule_abs_err = 1.776e-14`). Three engineering upgrades underpin this release: (1) a `transformers 5.x` `"linear_attention"` exclusion fix in `omri/core/cache_adapter.py`, verified live on `mamba2-2.7b-hf` (`inferred_attn_layer_count = 0`, `max_noop_diff = 0.0`); (2) a custom `Q`-blocked exact `FP32` attention scorer (`omri_qblock_v120`) with logit softcapping and SWA masking, validated by `q_block = 128 vs 512` `100.0%` top-k agreement (`max |Δscore| ∈ [3.81e-06, 3.05e-05]`) across **`13/13`** `transformer_kv` models and end-to-end `cached/full` top-1 agreement (`max |Δlogit| ∈ [0.125, 0.750]`) across **`15/15`** attention-bearing models; and (3) provenance-tracked retention conservation (`sink + recent + attn_sel + outside_swa + evicted == fact_total_count`) verified across **`450`** `(model × zone × policy)` cells (`0` violations). **Primary inference tier: `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` (`G_kv_comp = 7 < 8`; `0` primary confirmatory rejections: both `H1` and `H2` carry `reject_holm2 = False` and neither supports a confirmatory causal claim — `H1` crosses the nominal `Holm(2)` floor `p_Holm(2) = 0.031250 < 0.05` [`2/128` minimum attainable at `G = 7`] but is suppressed to descriptive status by the pre-registered `G < 8` rule, whereas `H2` independently fails `p_Holm(2) = 0.140625`).** Using clean **`Holm(2)`** (`Bonferroni(2)` alongside, **zero** manipulation checks inside Holm), **`H1`** (fixed `T = 1,536, keep = 502`, pure Template A `Hamming = 1, dL = 0`, comparing `H2O-75%` [`sink=4, recent=373, attn=125`] vs `H2O-50%` [`sink=4, recent=249, attn=249`]) yields a large, sign-consistent (`7/0/0`) **descriptive policy-reallocation effect**: mean `DiD =` **`+79.687500 pp`** (median **`+78.125000 pp`**, `k_2s = 2/128`, `p_raw = 0.015625`, `p_Holm(2) = 0.031250`, `p_Bonf(2) = 0.031250`), with primary `G = 7` value-token retention on `between_50_75` rising from `0.052–0.205` (`0.052–0.182` across the 6 non-SWA-architecture lineages; `0.205` on `gemma2_swa`, SWA inactive at `T = 1,536`) to `1.000` (note `H2O-75%` simultaneously reallocates `+124` tokens to `recent` and `-124` from `attn_selected`, alongside mean `outside_75` accuracy shift `-7.59 pp`; secondary `SnapKV` `DiD`, strictly outside `Holm(2)`, is `+10.044643 pp` with `BCa 95% CI` including `0`). Conversely, **`H2`** (3-point OLS slope of `ln((KL_Q10 + 1e-12)/(KL_Q00 + 1e-12))` vs `log2(T / 512)` on `T ∈ {512, 1536, 4096}`) yields mean **`+0.231581`** (median **`+0.108896`**, `p_raw = 0.140625`, `p_Holm(2) = 0.140625`), remaining statistically **inconclusive** across heterogeneous, non-monotonic trajectories (exploratory `T = 16,384` deep-probes on `3` models × `6` pairs are summarized in Section 5).

---

## 1. Protocol, Upgrades, Positional Integrity & Disclosures

### 1.1 Internal Pre-Specification & Clean `Holm(2)` Rule
Protocol `OMRI_PAPER15_EVICT_RETENTION_LOG_V120` (`SHA-256: e673075f7a5c6f32...`) was locked locally before executing any Paper #15 GPU forward pass (**NOT** an external OSF/AsPredicted timestamped registration). Per the internal design review (`omri_paper15_design_consilium.json`, used purely for experimental design, not external validation):
- **Observed `Phi-4` & `H2` split sizes:** In `scripts/241`, disjoint calibration gates use `n_gate_pairs = 24` (`n = 48` queries), while `H2` uses `n_eval_pairs = 16` (`n = 32` queries) at `T ≤ 4,096`, `n_eval_pairs = 12` (`n = 24` queries) at `T = 8,192`, and `n_eval_pairs = 6` (`n = 12` queries) at `T = 16,384`.
- **Single-version stack:** `internlm/internlm3-8b-instruct` (`4.49.0` in #14) was dropped; all `17` models ran under unified PyPI `transformers==5.20.2` (fixed integer seed `20261230` is an arbitrary PRNG label shared with the `OMRI` test suite).
- **Zero manipulation checks in `Holm(2)`:** All engineering gates (`q128 vs q512`, `cached/full` top-1 agreement, `0-KV` `max_noop_diff == 0.0`, `"linear_attention"` exclusion, retention conservation) live strictly outside `Holm(2)`.
- **Auto-downgrade rule:** Primary `G_kv_comp` requires strict all-3-length competence (`native Acc >= 70.0%` on disjoint `n = 48` calibration splits at `T = 512`, `T = 1,536`, **and** `T = 4,096`). Whenever `min(G_H1, G_H2) < 8`, `analyze_evict_retention_holm2` forces `confirmatory_tier = "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES"` and sets `reject_holm2 = False` **regardless of `α = 0.05`**. Observed status: **`DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` (`G_kv_comp = 7`, `0` primary rejections)**. Sensitivity strata in Table 3 **cannot** rescue primary confirmatory status.
- **Template A & `1`-token zone guard bands (`Hamming = 1, dL = 0`):** Single-needle two-record selector-revision prompt (`A: val_a`, `B: val_b`, neutral archival filler; `suffix_a = "Active: A\nAnswer:"` vs `suffix_b = "Active: B\nAnswer:"`, tokenizer-asserted `Hamming == 1` and `dL == 0` on every model). At fixed `T = 1,536, keep = 502`, `h2o_50` uses `(sink=4, recent=249 [offsets 0..248], attn=249)` and `h2o_75` uses `(sink=4, recent=373 [offsets 0..372], attn=125)`. Exact non-overlapping zones include **intentional `1`-token guard bands** excluding `offset = 249` and `offset = 373`:
  - `inside_50_{a,b}`: `d_fact_oldest <= 248` (inside both buffers),
  - `between_50_75_{a,b}`: `250 <= d_fact_newest <= d_fact_oldest <= 372` (evictable under `h2o_50`, protected under `h2o_75`),
  - `outside_75_{a,b}` (descriptive control): `d_fact_newest >= 374` (evictable under both).
- **`H1` DiD Estimand & Identification Assumptions:** `DiD_i = [Acc(between_50_75) - Acc(inside_50)]_{h2o_75} - [Acc(between_50_75) - Acc(inside_50)]_{h2o_50}` (64 queries per zone pair; granularity `1.5625 pp`). **Important caveat:** because `keep = 502` is fixed, switching `h2o_50 → h2o_75` changes *both* `recent` (`+124`) and `attn_selected` (`-124`) simultaneously — identifying a **controlled policy-reallocation effect**, not an isolated single-variable recent-buffer intervention. Furthermore, `inside_50` hits the `100.0%` ceiling on `qwen3`, `llama31`, `falcon3`, and `glm4`, and `outside_75` drops under `h2o_75` on `glm4` (`26.6% → 4.7%`) and `granite3_kv` (`39.1% → 23.4%`), reflecting the `-124` loss in heavy-hitter attention budget (violating strict parallel-trends invariance across zones).

### 1.2 Hardware, `Q`-Blocked Scorer, Original RoPE `position_ids` & Bugs Fixed
- **`Tesla T4 (sm_75)` non-Tensor-Core BF16:** `2×15 GB` T4 GPUs lack native BF16 Tensor Cores; `bfloat16` avoids `eager+fp16` `NaN` overflow at `T >= 495` via slower fallback kernels (wall-clock latencies in our shard runs ranged from `~2,063 s` on `granite-4.0-h-micro` to `~8,911 s` on `Zamba2-7B-Instruct`, with `T = 16,384` `Q`-blocked prefills taking `~111 s/prefill`). All KL, chain-rule, and permutation math runs in `FP64`. No throughput claims are made.
- **Analytical packed-byte parity (not real INT4 VRAM):** Quantization arms apply `bfloat16` fake-QDQ (`KIVI` `Q00`: per-channel `K`, per-token `V`, `g = 32, r = 32`; `Q10`: per-token `K`, per-token `V`); eviction `keep_tokens` match the analytical packed-byte budget equation from live residency `L_live(l)` (`byte_slack = 0` on all reported geometries).
- **Exact original RoPE `position_ids` on evicted suffixes:** In `scripts/241` (`_run_suffix` / `_run_evicted_suffix`), every suffix forward explicitly passes **`position_ids = arange(p_len, p_len + suf_len)`** (preserving original logical RoPE positions of the query tokens relative to the retained keys, never resetting to compressed cache length!). `cache_position` is set to `arange(ku, ku + suf_len)` for uniform evicted caches, or omitted (`omit_cpos=True`) with explicit per-layer-type 4D additive causal masks (`am_dict`) when heterogeneous SWA cache lengths occur (e.g., `gemma-2` at `T >= 4,096`, `gemma-3` at `T >= 1,536`).
- **Scorer validation scope & precision:** `omri_qblock_v120` computes exact `FP32` causal/SWA-masked attention probabilities in query blocks (with logit softcapping when configured) strictly during prefill scoring, then reverts to native `sdpa`/`eager` for all gate and suffix calls (avoiding the `transformers 5.x` blind `is_causal=True` suffix bug discovered during early debugging, which had caused `max_err = 13.03` on discarded `s4 v1` shards). All **`13/13` `transformer_kv`** models were checked at `T = 512`, layer `0`, comparing `q_block = 128` vs unblocked single-block `q_block = 512` (`FP32`): `100.0%` top-`k` (`k = 182`) set overlap, `max |Δscore| ∈ [3.81e-06, 3.05e-05]`. Note both hybrids (`granite-4.0-h-micro`, `Zamba2-7B-Instruct`) were checked via end-to-end `cached/full` top-1 agreement only, not `q128 vs q512`.
- **Additional bugs caught & fixed pre-aggregation:** `Zamba2-7B-Instruct`'s shared-attention `module.layer_idx` differed from `inspect_past_key_values().model_layer_idx`, caught by retention conservation (`0.0 != 1.0`) and fixed via forward-call-order `seq_list` remapping with fail-fast `assert ki is not None` and `sum == 1.0` (`Zamba2 v14` discarded, `v17` cleanly re-collected). Replacing dynamic `type(...)` classes in `_CPUSnap` with `SimpleNamespace` + per-block `gc.collect()` eliminated a `28.5 GiB` CPU RAM leak on `gemma-2-9b-it`.

---

## 2. Cohort, Disjoint Competence Gates & Preflight Parity Ledger (Table 1)

| Model ID | Lineage | Group | `L_tot/L_kv` | `SWA` | `max_ctx` | Gate (`512,1536,4096`) | All-3 Gate | E2E `cached/full` (`max \|Δz\|`) | `q128 vs q512` | Max Chain Err | Fwd Calls | VRAM (`GiB`) | HF SHA |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-8B` | `qwen3` | `transformer_kv` | `36/36` | `None` | `40960` | `48/48, 48/48, 48/48` | PASS | `0.438` (top-1) | `100.0%` (`1.53e-05`) | `1.421e-14` | `3,069` | `27.63` | `b968826d9c` |
| `Qwen/Qwen2.5-7B-Instruct` | `qwen25` | `transformer_kv` | `28/28` | `None` | `32768` | `28/48, 14/48, 26/48` | FAIL | `0.625` (top-1) | `100.0%` (`1.53e-05`) | `1.776e-14` | `2,991` | `23.13` | `a09a35458c` |
| `unsloth/Meta-Llama-3.1-8B-Instruct` | `llama31` | `transformer_kv` | `32/32` | `None` | `131072` | `48/48, 47/48, 43/48` | PASS | `0.320` (top-1) | `100.0%` (`3.05e-05`) | `1.066e-14` | `3,069` | `26.03` | `a2856192dd` |
| `unsloth/mistral-7b-instruct-v0.3` | `mistral` | `transformer_kv` | `32/32` | `None` | `32768` | `33/48, 19/48, 18/48` | FAIL | `0.750` (top-1) | `100.0%` (`3.05e-05`) | `7.105e-15` | `2,991` | `23.97` | `60b99dcbc7` |
| `tiiuae/Falcon3-7B-Instruct` | `falcon3` | `transformer_kv` | `28/28` | `None` | `32768` | `48/48, 46/48, 48/48` | PASS | `0.250` (top-1) | `100.0%` (`7.63e-06`) | `8.882e-15` | `3,069` | `23.66` | `1e57a0ecd1` |
| `allenai/OLMo-2-1124-7B-Instruct` | `olmo2` | `transformer_kv` | `32/32` | `None` | `4096` | `40/48, 29/48, 32/48` | FAIL | `0.250` (top-1) | `100.0%` (`3.05e-05`) | `7.105e-15` | `2,763` | `25.80` | `470b1fba1a` |
| `unsloth/gemma-2-9b-it` | `gemma2_swa` | `transformer_kv` | `42/42` | `4096` | `8192` | `46/48, 47/48, 46/48` | PASS | `0.750` (top-1) | `100.0%` (`1.53e-05`) | `1.066e-14` | `2,991` | `21.61` | `fc7d4737cd` |
| `01-ai/Yi-1.5-9B-Chat` | `yi15` | `transformer_kv` | `48/48` | `None` | `4096` | `47/48, 43/48, 46/48` | PASS | `0.449` (top-1) | `100.0%` (`1.53e-05`) | `7.105e-15` | `2,763` | `26.77` | `1a0fc698cf` |
| `ibm-granite/granite-3.1-8b-instruct` | `granite3_kv` | `transformer_kv` | `40/40` | `None` | `131072` | `41/48, 39/48, 37/48` | PASS | `0.219` (top-1) | `100.0%` (`1.53e-05`) | `5.329e-15` | `2,991` | `25.82` | `4009206d5f` |
| `microsoft/Phi-4-mini-instruct` | `phi4` | `transformer_kv` | `32/32` | `262144 (inactive)` | `131072` | `36/48, 34/48, 0/48` | FAIL | `0.500` (top-1) | `100.0%` (`7.63e-06`) | `1.066e-14` | `2,991` | `15.27` | `cfbefacb99` |
| `zai-org/GLM-4-9B-0414` | `glm4` | `transformer_kv` | `40/40` | `None` | `32768` | `48/48, 48/48, 48/48` | PASS | `0.305` (top-1) | `100.0%` (`1.53e-05`) | `1.066e-14` | `2,991` | `20.32` | `645b848249` |
| `HuggingFaceTB/SmolLM3-3B` | `smollm3` | `transformer_kv` | `36/36` | `None` | `65536` | `36/48, 24/48, 30/48` | FAIL | `0.406` (top-1) | `100.0%` (`7.63e-06`) | `7.105e-15` | `2,991` | `11.09` | `fcdab60028` |
| `unsloth/gemma-3-4b-it` | `gemma3_swa` | `transformer_kv` | `34/34` | `1024` | `131072` | `8/48, 18/48, 22/48` | FAIL | `0.125` (top-1) | `100.0%` (`3.81e-06`) | `1.599e-14` | `4,215` | `12.38` | `bf46152c47` |
| `ibm-granite/granite-4.0-h-micro` | `granite4_hyb` | `hybrid_ssm_attn` | `40/4` | `None` | `131072` | `46/48, 40/48, 45/48` | PASS | `0.438` (top-1) | E2E only | `1.421e-14` | `2,762` | `15.61` | `d5f01a3ea7` |
| `Zyphra/Zamba2-7B-Instruct` | `zamba2_hyb` | `hybrid_ssm_attn` | `81/13` | `None` | `4096` | `32/48, 20/48, 19/48` | FAIL | `0.125` (top-1) | E2E only | `7.105e-15` | `2,762` | `20.78` | `3146688c52` |
| `AntonV/mamba2-2.7b-hf` | `mamba2_0kv` | `pure_o1_state` | `64/0` | `None` | `4096` | `5/32, 4/32, 8/32` | FAIL | `0-KV` | `0-KV` | `0.000e+00` | `144` | `10.88` | `ef54270738` |
| `BlinkDL/rwkv-7-world` | `rwkv7_0kv` | `pure_o1_state` | `32/0` | `None` | `4096` | `24/32, 22/32, 21/32` | FAIL | `0-KV` | `0-KV` | `0.000e+00` | `144` | `11.47` | `2c0ebae3b3` |

*Total forward calls: **`45,697`** (sum of `Fwd Calls` column); global `max_chain_rule_abs_err = 1.776e-14`; max combined `2×15 GB` VRAM: **`27.63 GiB`**; retention conservation verified across **`450`** = `15 × 6 × 5` `(model × zone × policy)` cells (`max |sum - 1.0| = 0.000e+00`, `0` violations; per-layer integer assertions ran live inside `compute_fact_retention_telemetry`). Zero-KV models (`mamba2`, `rwkv7`) are **engineering no-op controls** with gate denominator `n = 32` (vs `n = 48` for Transformer/hybrid models) and are excluded from primary testing. `L_tot/L_kv` denotes total transformer/SSM blocks vs attention-KV layers.*

---

## 3. Primary `Holm(2)` Analysis & Sensitivity Strata (Tables 2 & 3)

**Primary Tier: `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` (`G_kv_comp = 7`).** Exact `2^7 = 128` two-sided magnitude-weighted sign-flip (`|S*| >= |S_obs| - tol`, `tol = 1e-12 · max(1, Σ|x_i|)`; confirmed **zero** tie-boundary flips: `H1 k=2/2`, `H2 k=18/18` [`16` strict `>`], `SnapKV k=22/22` [`20` strict `>`]), exact paired Wilcoxon signed-rank (`W = min(W+, W-)`; **note: Wilcoxon and sign-flip share the same paired observations and are NOT independent confirmations — both attain minimum possible `p = 2/128 = 0.015625` for `H1` at `G = 7`**), and `10,000`-resample BCa `95%` CI (`np.random.default_rng(20261230)` on `family_id`-sorted vectors, pure-NumPy jackknife acceleration, `z0 = Φ⁻¹(P(θ* < θ))` with `[1/(2B), 1-1/(2B)]` clipping, linear quantile interpolation). **Important caution:** drawing `7` observations with replacement from `7` yields only **`C(13, 7) = 1,716`** distinct multisets, so **BCa CIs are strictly descriptive and may exhibit substantial undercoverage at small `G`** (`H2` BCa `[0.042121, 0.495239]` excludes `0` despite `p = 0.140625`, whereas `SnapKV` BCa `[-0.223214, 21.651786]` **includes `0`**); exact permutation/Wilcoxon *p*-values govern inference. **`H1`** crosses nominal `p_Holm(2) = 0.031250 < 0.05` but carries `reject_holm2 = False` strictly due to the pre-specified `G < 8` downgrade rule; **`H2`** independently fails the nominal threshold (`p_Holm(2) = 0.140625`).

| Hypothesis | `G` | Mean | Median | `+/−/tie` | Exact `2^G` Sign-Flip | `p_Holm(2)` | `p_Bonf(2)` | Wilcoxon (`W`, `W+`, `W-`, `p_2s`) | `BCa 95% CI` (desc.) | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1`: policy-reallocation `DiD` *(key: `H1_causal_buffer_cliff_DiD`)* | `7` | `79.687500` | `78.125000` | `7/0/0` | `2/128` (`p=0.015625`) | `0.031250` | `0.031250` | `W=0.0` (`W+=28.0, W-=0.0`, `p=0.015625`) | `[70.312500, 87.500000]` | `DESCRIPTIVE (G<8; reject=False)` |
| `H2`: `K`-axis `ln(Q10/Q00)` slope *(key: `H2_K_axis_log_ratio_slope`)* | `7` | `0.231581` | `0.108896` | `5/2/0` | `18/128` (`p=0.140625`) | `0.140625` | `0.281250` | `W=5.0` (`W+=23.0, W-=5.0`, `p=0.156250`) | `[0.042121, 0.495239]` | `DESCRIPTIVE (G<8; reject=False)` |

### Table 3 — Sensitivity Strata (Strictly Non-Primary; Outside Primary `Holm(2)`)

> *Governance rule:* **Sensitivity strata below cannot rescue primary confirmatory status.** Machine-generated `analyze_evict_retention_holm2` eligibility flags (`CONFIRMATORY_GE8` when `G >= 8`) are shown transparently alongside the governing `EXPLORATORY_SENSITIVITY` label.

| Stratum | `G` | Governing Role / Script Flag | `H1` (`DiD`, `pp`) | `H2` (OLS slope vs `log2(T/512)`) |
| :--- | :---: | :---: | :---: | :---: |
| Primary `G_kv_comp` (all-3 gate PASS) | `7` | PRIMARY — descriptive (`G=7<8`, `0` rejections) | `+79.687500 pp` (`p_raw=0.015625`, `p_H=0.031250`, `p_B=0.031250`) | `+0.231581` (`p_raw=0.140625`, `p_H=0.140625`, `p_B=0.281250`) |
| Merged-Qwen (`qwen25+qwen3` -> 1; **vacuous: `qwen25` gate-FAIL**) | `7` | NOT CONFIRMATORY — degenerate duplicate of primary | `+79.687500 pp` (`p_raw=0.015625`, `p_H=0.031250`, `p_B=0.031250`) | `+0.231581` (`p_raw=0.140625`, `p_H=0.140625`, `p_B=0.281250`) |
| Ex-`Falcon3-7B-Instruct` (pre-declared anomaly) | `6` | NOT CONFIRMATORY — `EXPLORATORY_SENSITIVITY` (`G=6<8`) | `+78.125000 pp` (`p_raw=0.031250`, `p_H=0.062500`, `p_B=0.062500`) | `+0.252029` (`p_raw=0.218750`, `p_H=0.218750`, `p_B=0.437500`) |
| All `G_kv = 13` (un-gated; includes gate-FAIL models) | `13` | NOT CONFIRMATORY — `EXPLORATORY_SENSITIVITY` (ungated) | `+57.211538 pp` (`p_raw=0.000488`, `p_H=0.000977`, `p_B=0.000977`) | `+0.190862` (`p_raw=0.030762`, `p_H=0.030762`, `p_B=0.061523`) |
| `G_kv + G_hyb` competent (adds hybrid `granite-4.0-h-micro`) | `8` | NOT CONFIRMATORY — `EXPLORATORY_SENSITIVITY` (mixed arch) | `+74.023438 pp` (`p_raw=0.007812`, `p_H=0.015625`, `p_B=0.015625`) | `+0.186841` (`p_raw=0.187500`, `p_H=0.187500`, `p_B=0.375000`) |

*Note on `SnapKV 75 vs 50 DiD` (outside Holm, `G_kv_comp = 7`):* mean **`+10.044643 pp`**, median **`+6.250000 pp`**, `5/2/0`, `22/128` (`p=0.171875`), descriptive `BCa 95% CI = [-0.223214, 21.651786]` (**includes `0`**; exact sign-flip *p* governs).

---

## 4. `H1` Buffer-Boundary Tomography & Retention Conservation (Tables 4 & 4b)

*Cross-reference:* `val_ret` in Table 4 tracks the **2 updated/stale value tokens only** (`mean_val_retained_frac`), whereas Table 4b tracks the **full multi-token fact span** (`sink + recent + attn_sel + outside_swa + evicted == 1.0000`, measured at **`T = 1,536`**, where `gemma2_swa`'s `SWA = 4096` is inactive so `outside_swa = 0.0000` is exact).

| Model ID | Gate | `in_50` (`h50/h75`) | `between_50_75` (`h50/h75`) | `val_ret` `between` (`h50/h75`) | `outside_75` (`h50/h75`) | `H2O DiD` (`pp`) | `SnapKV DiD` (`pp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-8B` | `PASS` | `100.0%/100.0%` | `1.6%/96.9%` | `0.053/1.000` | `6.2%/0.0%` | `+95.3125` | `+15.6250` |
| `Qwen/Qwen2.5-7B-Instruct` | `FAIL` | `31.2%/31.2%` | `6.2%/35.9%` | `0.068/1.000` | `9.4%/3.1%` | `+29.6875` | `+7.8125` |
| `unsloth/Meta-Llama-3.1-8B-Instruct` | `PASS` | `100.0%/100.0%` | `4.7%/95.3%` | `0.081/1.000` | `3.1%/4.7%` | `+90.6250` | `+34.3750` |
| `unsloth/mistral-7b-instruct-v0.3` | `FAIL` | `18.8%/15.6%` | `1.6%/25.0%` | `0.055/1.000` | `3.1%/0.0%` | `+26.5625` | `-3.1250` |
| `tiiuae/Falcon3-7B-Instruct` | `PASS` | `100.0%/100.0%` | `9.4%/98.4%` | `0.052/1.000` | `4.7%/0.0%` | `+89.0625` | `+25.0000` |
| `allenai/OLMo-2-1124-7B-Instruct` | `FAIL` | `90.6%/92.2%` | `3.1%/39.1%` | `0.020/1.000` | `4.7%/0.0%` | `+34.3750` | `+15.6250` |
| `unsloth/gemma-2-9b-it` | `PASS` | `85.9%/84.4%` | `4.7%/79.7%` | `0.205/1.000` | `3.1%/3.1%` | `+76.5625` | `-9.3750` |
| `01-ai/Yi-1.5-9B-Chat` | `PASS` | `73.4%/71.9%` | `4.7%/67.2%` | `0.069/1.000` | `6.2%/0.0%` | `+64.0625` | `+1.5625` |
| `ibm-granite/granite-3.1-8b-instruct` | `PASS` | `95.3%/95.3%` | `26.6%/90.6%` | `0.182/1.000` | `39.1%/23.4%` | `+64.0625` | `-3.1250` |
| `microsoft/Phi-4-mini-instruct` | `FAIL` | `50.0%/48.4%` | `4.7%/37.5%` | `0.119/1.000` | `3.1%/3.1%` | `+34.3750` | `+9.3750` |
| `zai-org/GLM-4-9B-0414` | `PASS` | `100.0%/100.0%` | `18.8%/96.9%` | `0.092/1.000` | `26.6%/4.7%` | `+78.1250` | `+6.2500` |
| `HuggingFaceTB/SmolLM3-3B` | `FAIL` | `65.6%/65.6%` | `1.6%/82.8%` | `0.195/1.000` | `4.7%/0.0%` | `+81.2500` | `+35.9375` |
| `unsloth/gemma-3-4b-it` | `FAIL` | `59.4%/79.7%` | `3.1%/3.1%` | `0.319/0.326` | `3.1%/0.0%` | `-20.3125` | `+10.9375` |
| `ibm-granite/granite-4.0-h-micro` | `PASS` | `70.3%/67.2%` | `6.2%/37.5%` | `0.000/1.000` | `3.1%/3.1%` | `+34.3750` | `+9.3750` |
| `Zyphra/Zamba2-7B-Instruct` | `FAIL` | `4.7%/4.7%` | `0.0%/9.4%` | `0.001/1.000` | `0.0%/0.0%` | `+9.3750` | `+0.0000` |
| **Primary `G_kv_comp = 7` Mean** | `PASS` | — | — | — | — | **`+79.687500`** | **`+10.044643`** |

*Ceiling & Placebo-Zone DiD Diagnostics (`G_kv_comp = 7`, descriptive, outside Holm):*
- Simple `between_50_75` contrast (`h2o_75 − h2o_50`, no inside-zone subtraction): mean **`+79.241071 pp`**, `k_2s = 2/128` (`p_raw = 0.015625`); the large effect persists without `inside_50` subtraction (subtracting the `-0.446429 pp` `inside_50` contrast increases the `DiD` estimate by only `0.446429 pp`, to `+79.687500 pp`).
- `outside_75` zone contrast (`h2o_75 − h2o_50`, also affected by treatment — not an unaffected placebo): simple mean **`-7.589286 pp`**, `DiD` mean **`-7.142857 pp`** (`k_2s = 8/128`, `p_raw = 0.062500`), consistent with the `-124` loss of heavy-hitter attention budget outside the recent buffer (e.g., `GLM-4: -21.88 pp`, `Granite-3.1: -15.62 pp`).

*Note on gate-FAIL SWA-capped `gemma-3-4b-it` (`L_live = 1,023`, `keep = 363` on `29/34` sliding layers):* on `between_50_75`, accuracy is flat `3.1% → 3.1%` (`val_ret = 0.319 → 0.326`), while `DiD = -20.31 pp` arises arithmetically from `inside_50` shifting `59.4% → 79.7%` — on `inside_50_b` (**separate zone from Table 4's `between_50_75` `val_ret`!**), `h2o_50 = 25.0%` vs `h2o_75 = 59.4%` with `val_ret = 1.000` under both policies, consistent with effects beyond value-token retention alone. Note `outside_swa = 0.0000` on `gemma-3` at `T = 1,536` because `between_50_75` / `outside_75` facts sit at offsets `250..460 < L_live = 1,023` (inside the cropped window, though evicted by `keep = 363`: `between_50_75_a` `h2o_50` `attn=0.1565, ev=0.8435`; `h2o_75` `rec=0.1471, attn=0.0735, ev=0.7794`).

### Table 4b — Mean All-Fact-Span Provenance Conservation on `between_50_75` (`T = 1,536`, `G_kv_comp = 7`)

| Lineage | Policy | `sink` | `recent` | `attn_sel` | `outside_swa` | `evicted` | Sum |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `falcon3` | `h2o_50` | `0.0000` | `0.0000` | `0.0307` | `0.0000` | `0.9693` | `1.0000` |
| `falcon3` | `h2o_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `falcon3` | `snapkv_50` | `0.0000` | `0.0000` | `0.8101` | `0.0000` | `0.1899` | `1.0000` |
| `falcon3` | `snapkv_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `falcon3` | `streaming` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `gemma2_swa` | `h2o_50` | `0.0000` | `0.0000` | `0.0802` | `0.0000` | `0.9198` | `1.0000` |
| `gemma2_swa` | `h2o_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `gemma2_swa` | `snapkv_50` | `0.0000` | `0.0000` | `0.9049` | `0.0000` | `0.0951` | `1.0000` |
| `gemma2_swa` | `snapkv_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `gemma2_swa` | `streaming` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `glm4` | `h2o_50` | `0.0000` | `0.0000` | `0.0832` | `0.0000` | `0.9168` | `1.0000` |
| `glm4` | `h2o_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `glm4` | `snapkv_50` | `0.0000` | `0.0000` | `0.8430` | `0.0000` | `0.1570` | `1.0000` |
| `glm4` | `snapkv_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `glm4` | `streaming` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `granite3_kv` | `h2o_50` | `0.0000` | `0.0000` | `0.0854` | `0.0000` | `0.9146` | `1.0000` |
| `granite3_kv` | `h2o_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `granite3_kv` | `snapkv_50` | `0.0000` | `0.0000` | `0.7966` | `0.0000` | `0.2034` | `1.0000` |
| `granite3_kv` | `snapkv_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `granite3_kv` | `streaming` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `llama31` | `h2o_50` | `0.0000` | `0.0000` | `0.0294` | `0.0000` | `0.9706` | `1.0000` |
| `llama31` | `h2o_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `llama31` | `snapkv_50` | `0.0000` | `0.0000` | `0.6024` | `0.0000` | `0.3976` | `1.0000` |
| `llama31` | `snapkv_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `llama31` | `streaming` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `qwen3` | `h2o_50` | `0.0000` | `0.0000` | `0.0469` | `0.0000` | `0.9531` | `1.0000` |
| `qwen3` | `h2o_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `qwen3` | `snapkv_50` | `0.0000` | `0.0000` | `0.8604` | `0.0000` | `0.1396` | `1.0000` |
| `qwen3` | `snapkv_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `qwen3` | `streaming` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `yi15` | `h2o_50` | `0.0000` | `0.0000` | `0.0282` | `0.0000` | `0.9718` | `1.0000` |
| `yi15` | `h2o_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `yi15` | `snapkv_50` | `0.0000` | `0.0000` | `0.8299` | `0.0000` | `0.1701` | `1.0000` |
| `yi15` | `snapkv_75` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `yi15` | `streaming` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |

*Schema note: Raw shard JSON fields retain the legacy key prefix `mean_val_in_*_frac` (`scripts/241`), while their values record exact all-fact-span token fractions (`fact_in_*_count / fact_total_count`) conserving to `1.0000` identically (`max |sum - 1.0| = 0.000e+00` across all `450` cells of `15` attention-bearing models; full per-model records archived in `omri_paper15_evict_retention_empirical.json`). Value-token-only retention appears separately as `mean_val_retained_frac` (Table 4). `SnapKV-50%` retains `0.60–0.90` of `between_50_75` fact-span tokens via its observation-window pooling, potentially contributing to its smaller `DiD` vs `H2O-50%`.*

### Descriptive Retention–Accuracy Association (No Causal Mediation Claim; No *p*-Values Implied)

| Slice | `n` (`lineage × policy × zone`, clustered) | Spearman `ρ` (`ΔAcc_pp` vs `1 - val_ret`) |
| :--- | :---: | :---: |
| `pooled (5 policies × 6 zones)` | `210` | `-0.786679` |
| `h2o_50` | `42` | `-0.872447` |
| `h2o_75` | `42` | `-0.874575` |
| `snapkv_50` | `42` | `-0.681854` |
| `snapkv_75` | `42` | `-0.602907` |
| `streaming` | `42` | `-0.623676` |

*Lineage-level (`n = 7` units) check on `between_50_75` using the **same sign convention** (`ΔAcc = Acc_h75 − Acc_h50` vs `Δevicted = (1 − val_ret_h75) − (1 − val_ret_h50)`): Spearman `ρ =` **`-0.464286`** (exact negative mirror of `ρ_retained = +0.464286` because `Δevicted = −Δretained`; note `n = 210` rows above pool across zones and policies and must not be read as `210` independent observations).*

---

## 5. `H2` Long-Context `K`-Axis Scaling (`512 → 16,384`) & `E1` Active-SWA (`gemma-2-9b-it`)

*Metric definition:* `Q00` = `KIVI INT4` (`per-channel K, per-token V, g=32, r=32`, `bfloat16` fake-QDQ); `Q10` = `per-token K, per-token V INT4`. KL direction is full-vocabulary `FP64` `KL(P_native || Q_arm)` in nats. Each cell displays **`ratio × (KL_Q00, KL_Q10)`** computed from unrounded `FP64` means before display rounding (`4 d.p.` for `T ≤ 8,192`; `6 d.p.` for exploratory `T = 16,384`; e.g., `Falcon3 T=512` ratio `8.22×` comes from unrounded means, and exact OLS inputs appear in Appendix B to `6 d.p.`). `OLS Slope β` regresses `ln((KL_Q10 + 1e-12) / (KL_Q00 + 1e-12))` on `log2(T / 512)` over `T ∈ {512, 1536, 4096}` (`T = 8,192` and `16,384` are excluded from `β`).

| Model ID | Gate | `T=512` `Q10/Q00` (`KL_Q00, KL_Q10`) | `T=1536` `Q10/Q00` (`KL_Q00, KL_Q10`) | `T=4096` `Q10/Q00` (`KL_Q00, KL_Q10`) | `T=8192` `Q10/Q00` (`KL_Q00, KL_Q10`) | `T=16384` `Q10/Q00` (`KL_Q00, KL_Q10`) | OLS Slope `β` (`512..4096`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-8B` | `PASS` | `0.11×` (`0.0172, 0.0018`) | `46.95×` (`0.0098, 0.4588`) | `0.41×` (`0.0990, 0.0410`) | `52.51×` (`0.0071, 0.3744`) | `0.07×` (`0.002180, 0.000145`) | `+0.521481` |
| `Qwen/Qwen2.5-7B-Instruct` | `FAIL` | `49.71×` (`0.1205, 5.9902`) | `16.51×` (`0.2076, 3.4274`) | `21.55×` (`0.1516, 3.2672`) | `100.64×` (`0.1286, 12.9439`) | — | `-0.286893` |
| `unsloth/Meta-Llama-3.1-8B-Instruct` | `PASS` | `3.90×` (`0.0080, 0.0312`) | `1.84×` (`0.0151, 0.0278`) | `3.49×` (`0.0123, 0.0429`) | `5.54×` (`0.0124, 0.0689`) | `1.38×` (`0.025437, 0.035210`) | `-0.045456` |
| `unsloth/mistral-7b-instruct-v0.3` | `FAIL` | `1.09×` (`0.0757, 0.0821`) | `2.92×` (`0.0281, 0.0819`) | `1.30×` (`0.0559, 0.0728`) | `4.19×` (`0.0432, 0.1811`) | — | `+0.072101` |
| `tiiuae/Falcon3-7B-Instruct` | `PASS` | `8.22×` (`0.0003, 0.0027`) | `1.90×` (`0.0018, 0.0034`) | `12.13×` (`0.0006, 0.0073`) | `2.76×` (`0.0007, 0.0020`) | `0.89×` (`0.001766, 0.001563`) | `+0.108896` |
| `allenai/OLMo-2-1124-7B-Instruct` | `FAIL` | `1.81×` (`0.0227, 0.0413`) | `4.90×` (`0.0061, 0.0298`) | `2.56×` (`0.0080, 0.0204`) | — | — | `+0.124355` |
| `unsloth/gemma-2-9b-it` | `PASS` | `3.18×` (`0.0013, 0.0042`) | `1.47×` (`0.0027, 0.0040`) | `3.52×` (`0.0029, 0.0103`) | `3.06×` (`0.0048, 0.0146`) | — | `+0.024046` |
| `01-ai/Yi-1.5-9B-Chat` | `PASS` | `2.26×` (`0.0154, 0.0347`) | `3.77×` (`0.0130, 0.0489`) | `1.67×` (`0.0179, 0.0300`) | — | — | `-0.091907` |
| `ibm-granite/granite-3.1-8b-instruct` | `PASS` | `5.64×` (`0.0097, 0.0549`) | `3.84×` (`0.0128, 0.0491`) | `16.36×` (`0.0078, 0.1284`) | `4.60×` (`0.0171, 0.0785`) | — | `+0.342884` |
| `microsoft/Phi-4-mini-instruct` | `FAIL` | `0.96×` (`0.0215, 0.0206`) | `2.85×` (`0.0128, 0.0365`) | `3.41×` (`0.0132, 0.0449`) | `1.13×` (`0.0665, 0.0751`) | — | `+0.429312` |
| `zai-org/GLM-4-9B-0414` | `PASS` | `3.32×` (`0.0020, 0.0067`) | `22.73×` (`0.0003, 0.0075`) | `31.68×` (`0.0003, 0.0092`) | `30.48×` (`0.0011, 0.0325`) | — | `+0.761124` |
| `HuggingFaceTB/SmolLM3-3B` | `FAIL` | `1.71×` (`0.0432, 0.0739`) | `2.85×` (`0.2344, 0.6680`) | `5.31×` (`0.0259, 0.1376`) | `4.02×` (`0.0470, 0.1893`) | — | `+0.376351` |
| `unsloth/gemma-3-4b-it` | `FAIL` | `6.49×` (`0.0473, 0.3073`) | `9.56×` (`0.0281, 0.2691`) | `9.96×` (`0.0343, 0.3413`) | `1.73×` (`0.0595, 0.1032`) | — | `+0.144918` |
| `ibm-granite/granite-4.0-h-micro` | `PASS` | `20.13×` (`0.0086, 0.1721`) | `13.29×` (`0.0134, 0.1778`) | `13.89×` (`0.0088, 0.1228`) | — | — | `-0.126342` |
| `Zyphra/Zamba2-7B-Instruct` | `FAIL` | `1.29×` (`0.0064, 0.0083`) | `2.22×` (`0.0059, 0.0132`) | `2.55×` (`0.0058, 0.0149`) | — | — | `+0.228891` |

- **`E1` Active-SWA Residency Check (`unsloth/gemma-2-9b-it`, `SWA = 4096`, `max_ctx = 8192`):**
  - `T = 1,536` (SWA inactive): `lens = [1536]`, `keep = [502]`, `sliding/full = 0/42`; `Q00 = 0.002728`, `Q10 = 0.004020`.
  - `T = 4,096` (**SWA ALREADY ACTIVE inside primary `H2` ladder!**): `lens = [4095, 4096]`, `keep = [1302, 1323]`, `sliding/full = 21/21`; `Q00 = 0.002921`, `Q10 = 0.010287`. Excluding `gemma2_swa` from `H2` (`LOLO`) gives `β = +0.266170` (`p_raw = 0.156250`, conclusion unchanged).
  - `T = 8,192` (**boundary `T == max_ctx`**): `lens = [4095, 8192]`, `keep = [1323, 2582]`, `sliding/full = 21/21`; `Q00 = 0.004762`, `Q10 = 0.014565` (Appendix C explains the `1323 vs 1302` `21`-token byte-budget rounding at `L = 4095 vs 4096`).
- **Exploratory `T = 16,384` Deep-Probe (`3 models × 6 pairs = 18 prefixes / 36 queries`):** `Qwen/Qwen3-8B`: `Q00=0.002180`, `Q10=0.000145`, `ratio=0.0664×`; `unsloth/Meta-Llama-3.1-8B-Instruct`: `Q00=0.025437`, `Q10=0.035210`, `ratio=1.3842×`; `tiiuae/Falcon3-7B-Instruct`: `Q00=0.001766`, `Q10=0.001563`, `ratio=0.8851×` *(ratios computed from unrounded `FP64` means before 6-d.p. display rounding)*. Small `n` and tiny KL magnitudes (`Qwen3-8B`: denominator `Q00 = 0.002180`, numerator `Q10 = 0.000145`) preclude inferential claims from these ratios.
- **`Phi-4-mini-instruct` Boundary Note:** `Phi-4-mini-instruct` scores `0/48` (`k_stale = 0`) at `T = 4,096` (also `0/32` on `H2 T = 4,096`) and `12/24` (`50.0%`, `k_stale = 0`) on `H2 T = 8,192`, consistent with a LongRoPE scaling boundary effect near `T = 4,096` under `transformers 5.20.2` (not investigated mechanistically here) (Wilson 95% CI `[31.4%, 68.6%]`). *(Note `H2 T=4,096` uses `n = 32` queries [`16 pairs`], `H2 T=8,192` uses `n = 24` [`12 pairs`], and the gate uses `n = 48` [`24 pairs`].)*

---

## 6. Zero-KV Engineering No-Op Controls (`G_0kv = 2`) & Pre-Declared `LOLO`

| Model ID | `inferred_attn_layers` | `linear_exclusion_ok` | `max_noop_diff` | Gate (`512, 1536, 4096`, **`n = 32`**) |
| :--- | :---: | :---: | :---: | :---: |
| `AntonV/mamba2-2.7b-hf` | `0` | `True` | `0.0` | `5/32`, `4/32`, `8/32` |
| `BlinkDL/rwkv-7-world` | `0` | `True` | `0.0` | `24/32`, `22/32`, `21/32` |

*Both zero-KV models serve strictly as engineering no-op & `"linear_attention"` exclusion controls (not behavioral competence controls; note gate `n = 32` vs `n = 48` in Table 1).*

### Pre-Declared `LOLO` on `G_kv_comp = 7` (Including With/Without `Falcon3`)

| Dropped Lineage | `H1` Mean `DiD` (`pp`) | `H1` `p_raw` | `H1` `p_Holm(2)` | `H2` Mean Slope `β` | `H2` `p_raw` | `H2` `p_Holm(2)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `falcon3` | `+78.125000 pp` | `0.031250` | `0.062500` | `+0.252029` | `0.218750` | `0.218750` |
| `gemma2_swa` | `+80.208333 pp` | `0.031250` | `0.062500` | `+0.266170` | `0.156250` | `0.156250` |
| `glm4` | `+79.947917 pp` | `0.031250` | `0.062500` | `+0.143324` | `0.281250` | `0.281250` |
| `granite3_kv` | `+82.291667 pp` | `0.031250` | `0.062500` | `+0.213031` | `0.281250` | `0.281250` |
| `llama31` | `+77.864583 pp` | `0.031250` | `0.062500` | `+0.277754` | `0.093750` | `0.093750` |
| `qwen3` | `+77.083333 pp` | `0.031250` | `0.062500` | `+0.183264` | `0.281250` | `0.281250` |
| `yi15` | `+82.291667 pp` | `0.031250` | `0.062500` | `+0.285496` | `0.093750` | `0.093750` |

*Structural note:* Because all `7/7` primary `H1` effects are strictly positive, every `G = 6` leave-one-out subset keeps maximal sign alignment and identically yields `k_2s = 2/64 = 0.031250` (`p_Holm(2) = 0.062500`).

---

## 7. Limitations & Threats to Validity

1. **Downgraded Tier & Zero Primary Rejections:** Only `7/13` primary `G_kv` models passed the strict all-3-length gate (`DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES`). `H1` and `H2` both carry `reject_holm2 = False`; sensitivity strata in Table 3 (`all_13_kv`, `kv_plus_hybrid_comp`) cannot rescue primary confirmation.
2. **Confounded Two-Budget Reallocation & Zone Assumptions:** `H2O-50% → H2O-75%` simultaneously increases `recent` (`249 → 373`) and decreases `attn_selected` (`249 → 125`). Ceiling effects (`inside_50 = 100%`) and `outside_75` drops (`GLM-4`, `Granite-3.1`) limit causal parallel-trends claims.
3. **Model-Level Dependence & Small-`G` BCa:** Although drawn from distinct organizations, open-weight Transformers share pretraining corpora, prompt templates, and architectural kinship (`Falcon3`, `Llama`, `Yi`, etc.), so `17` models are **analysis units**, not guaranteed i.i.d. draws. At `G = 7`, BCa CIs are strictly descriptive and **may exhibit substantial undercoverage at small `G`**; exact `2^7 = 128` sign-flip & Wilcoxon tests (`W+ = 28, W- = 0` for `H1`, which share the same paired observations and are **not** independent confirmations) govern inference.
4. **`H2` Non-Monotonicity, `gemma-2` SWA-at-`4096`, & `T = 16,384` `n`:** Three-point OLS slopes summarize strongly non-monotonic trajectories (`Qwen3-8B` swings `-2.24, +3.85, -0.88`). `gemma-2-9b-it` already activates SWA at `T = 4,096` inside the primary `H2` ladder and hits `max_ctx` at `T = 8,192`. Exploratory `T = 16,384` probes (`3 × 6 = 18` prefixes / `36` queries) forbid universal scaling extrapolation.
5. **BF16 Fake-QDQ, `sm_75` Hardware, Local Prespec & Template A Only:** Analytical packed-byte budgets reflect no real INT4 CUDA VRAM savings; `T4` lacks native BF16 Tensor Cores; prespecification is locally SHA-pinned (**not** OSF/AsPredicted); Template A only (`Hamming = 1, dL = 0`).

---

## Appendix B — Exact 6-d.p. Lineage Vectors (`G_kv_comp = 7`)

Generated directly from `omri_paper15_sensitivity_and_stats.json -> primary_G_kv_comp.exact_lineage_vectors` (sorted by `family_id` so `primary` and degenerate `merged_qwen` share identical RNG order and bit-identical BCa CIs). Displayed 6-d.p. means reproduce Table 2 identically within `<= 1.5e-6`.

| Lineage | Model ID | `H1`: `H2O DiD` (`pp`) | `SnapKV DiD` (`pp`) | `ln(Q10/Q00)` `512` | `ln(Q10/Q00)` `1536` | `ln(Q10/Q00)` `4096` | `H2`: Slope `β` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `falcon3` | `tiiuae/Falcon3-7B-Instruct` | `+89.062500` | `+25.000000` | `+2.106304` | `+0.640521` | `+2.496051` | `+0.108896` |
| `gemma2_swa` | `unsloth/gemma-2-9b-it` | `+76.562500` | `-9.375000` | `+1.155663` | `+0.387577` | `+1.258830` | `+0.024046` |
| `glm4` | `zai-org/GLM-4-9B-0414` | `+78.125000` | `+6.250000` | `+1.199800` | `+3.123559` | `+3.455561` | `+0.761124` |
| `granite3_kv` | `ibm-granite/granite-3.1-8b-instruct` | `+64.062500` | `-3.125000` | `+1.730616` | `+1.345634` | `+2.795000` | `+0.342884` |
| `llama31` | `unsloth/Meta-Llama-3.1-8B-Instruct` | `+90.625000` | `+34.375000` | `+1.359810` | `+0.608274` | `+1.249594` | `-0.045456` |
| `qwen3` | `Qwen/Qwen3-8B` | `+95.312500` | `+15.625000` | `-2.242362` | `+3.849049` | `-0.880551` | `+0.521481` |
| `yi15` | `01-ai/Yi-1.5-9B-Chat` | `+64.062500` | `+1.562500` | `+0.813844` | `+1.326610` | `+0.512780` | `-0.091907` |

## Appendix C — Exact `L_live = 4095 vs 4096` Byte-Budget Rounding (`gemma-2-9b-it`)

In `compute_kivi_quantized_prefix_len` (`H = 8, D = 256, elem = 2 B, g = 32, r = 32`, `bytes_per_token = 8,192 B`), `t_quant = 32 · floor((L - 32) / 32)` leaves `r_keep = L - t_quant` unquantized BF16 tokens. Intuitively, a `1`-token shorter `L_live = 4,095` drops one quantized group and leaves a **31-token larger unquantized BF16 residual tail**, slightly raising the matched analytical byte budget:
- `L_live = 4,096`: `t_quant = 4,064`, `r_keep = 32` → `kivi_bytes = 10,665,984 B` → **`keep_tokens = 1,302`** (`byte_slack = 0`).
- `L_live = 4,095`: `t_quant = 4,032`, `r_keep = 63` → `kivi_bytes = 10,838,016 B` (`+172,032 B = 21 × 8,192 B`) → **`keep_tokens = 1,323`** (`byte_slack = 0`).

---

## 8. Installation, Reproduction & References

```bash
pip install "omri[scan]==1.2.0"
python -B -m unittest -v tests/test_omri_suite.py  # 23/23 OK
omri --model Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --evict-retention-mri --out mri.json
# Archived under benchmarks/ in GitHub/GitLab/Hugging Face/Zenodo:
#   benchmarks/scripts/241_run_paper15_17models_kaggle_2xt4.py  (unified transformers==5.20.2)
#   benchmarks/scripts/241b_aggregate_and_stats_paper15.py
#   benchmarks/results/omri_paper15_{prespec,evict_retention_empirical,sensitivity_and_stats}.json
```

**References:**
1. Mantush, M. (2026), *OMRI Preprint #14 (`OMRI-KVCACHE-CONFIRM-7B`, `v1.1.9`)*, Zenodo `10.5281/zenodo.25509404`.
2. Liu, Z. et al. (2024), *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, ICML 2024.
3. Zhang, Z. et al. (2023), *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs*, NeurIPS 2023.
4. Li, Y. et al. (2024), *SnapKV: LLM Knows What You are Looking For Before Generation*, NeurIPS 2024.
5. Xiao, G. et al. (2024), *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024.
6. Dao, T. & Gu, A. (2024), *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)*, ICML 2024.
7. Peng, B. et al. (2025), *RWKV-7 "Goose" with Expressive Dynamic State Evolution* (arXiv preprint `2503.14456`).
8. Gemma Team (2024), *Gemma 2: Improving Open Language Models at a Practical Size* (`arXiv:2408.00118`, `sliding_window = 4096`).
9. Gemma Team (2025), *Gemma 3 Technical Report* (`arXiv:2503.19786`, `sliding_window = 1024`).
10. Qwen Team (2025), *Qwen3 Technical Report* (`arXiv:2505.09388`) & *Qwen2.5 Technical Report* (`arXiv:2412.15115`).
11. Meta AI (2024), *The Llama 3 Herd of Models* (`arXiv:2407.21783`).
12. Holm, S. (1979), *A Simple Sequentially Rejective Multiple Test Procedure*, Scand. J. Statist. 6(2):65–70; Wilcoxon, F. (1945), *Individual Comparisons by Ranking Methods*, Biometrics Bull. 1(6):80–83; Efron, B. (1987), *Better Bootstrap Confidence Intervals*, JASA 82(397):171–185; Phipson, B. & Smyth, G. K. (2010), *Permutation P-Values Should Never Be Zero*, SAGMB 9(1).
13. Archived Repository & Data URL: `https://github.com/a-rk-on/omri` (`benchmarks/results/omri_paper15_*.json`, `benchmarks/scripts/241*.py`; Concept DOI `10.5281/zenodo.25320884`).

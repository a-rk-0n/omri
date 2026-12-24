# OMRI Preprint #14 (`OMRI-KVCACHE-CONFIRM-7B`, `v1.1.9`): Single-Axis KV-Cache Quantization Factorial, Layer-Residency-Aware Analytical Byte Matching, and Dual-Template Overwrite Tomography (`2.57B–8.83B` Cohort; `G_kv = 12` Mostly `6.86B–8.83B`)

> **Author:** Mike Mantush ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
> **Date:** `2026-12-22 UTC` · **Software:** `OMRI (Open LLM MRI) v1.1.9` (`Apache-2.0`) · **Manuscript / Data License:** `CC-BY-4.0`  
> **Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*  
> **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Previous Version (`v1.1.8`, Preprint #13):** [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056)  
> **Pre-Specification SHA-256:** `9a4de8a692f32b5901c61a0f9bc13837ee764c1dd66292afabc2f2fe87fa3c27` · **Empirical Ledger SHA-256:** `15c142c2ac66d382cc29307d3a499dc60197dfc5e8a8c09ef5e8e15231f82d16` · **Sensitivity Stats SHA-256:** `404e30827e49ea33434b01e50f5c3f09f1cc01666c3f84c58022d47fcde09a2a`  
> **Rounding Policy:** All probabilities and raw vectors are reported to 6 decimal places (Python `round` / IEEE-754 ties-to-even; e.g., `3 * 2/256 = 0.0234375 -> 0.023438`).

> **Publication Status Disclosure:** This is a **self-deposited scientific preprint**. Automated multi-vendor adversarial LLM checks and clean-room CI tests (`22/22` unit tests, `4/4` GitHub Actions matrix) were used strictly for bug/arithmetic/reporting review and do **not** constitute external academic peer review. Exact `2^G` permutation *p*-values are **exact conditional on lineage independence and sign-symmetry** under the null (including conditional on competence-gate selection).

---

## Abstract

Sub-4B testing in Preprint #13 (`OMRI-KVCACHE-COMPETENT-2K`) failed to reach a confirmatory lineage count (`1/19` passed dual-length gating), confounded `FP32` with `SWA=512` on `gemma-3-1b-pt`, hit a `D=80` fallback on `pythia-2.8b`, and omitted `H2O` on `EARLY`. Here we execute **`OMRI-KVCACHE-CONFIRM-7B`** (`OMRI v1.1.9`) across **19 open-weight models (`2.57B–8.83B` measured total parameters; `G = 17` lineages: `G_kv = 12` primary Transformer lineages, `2` paired base checkpoints, `3` hybrid SSM/Conv-Attn models, and `2` zero-KV `O(1)` controls)** on Kaggle `2x Tesla T4` (`bfloat16` non-Tensor-Core eager; `87,347` forward calls, `max_chain_rule_abs_err = 1.421e-14`). Methodological changes comprise layer-residency-aware analytical packed-byte budget matching (BF16 fake-QDQ vs live evicted BF16 cache), dual templates (Template A `Hamming=1, dL=0`; Template B pre-GPU deviation `Hamming=2` swap, `Counter`-equal, `dL=0`) pooled to `128` queries/length, `H2O` evaluated on `EARLY`, and a prespecified `Holm(3)` (`α = 0.05`) family on additive-smoothed log-KL ratios across the **`8/12` primary `G_kv` lineages** passing `>= 90/128 (70.3125%)` at both `512L` and `1536L` (`11/19` models total; `Qwen3-8B-Base` excluded from `G = 8` to prevent pseudo-replication). **Results:** `H1 (Q10/Q00 @ 1536L)` yields geometric mean **`2.256x`** (`7/8` positive, `Falcon3 = 0.68x`, `k_2s = 4/256`, `p_raw = 0.015625`, `p_Holm(3) = 0.023438`, `Bonferroni(3) = 0.046875`, Wilcoxon `W = 1.0`) — the primary directional quantization-axis result, which survives `8/8` leave-one-lineage-out deletions under `Holm(3)` (`p_Holm(3) = 0.046875`, only `0.003125` below `0.05`) but fails `7/8` deletions under `Bonferroni(3)` (`0.09375`). Engineered eviction manipulation checks `H2 (H2O/Q00 @ 512L)` (Template A-only **`685.44x`**, pooled `1,126.57x`) and `H3 (SnapKV/Q00 @ 1536E)` (`183.48x`) sit at the `2/256` floor. At `1536L`, `H2O` and `SnapKV` show small observed KL differences relative to `Q00` (not equivalence; policy-buffer hypothesis pending retention logs). **Dual-criterion `TOST`** on logit margin `S_nats` and `Acc_pp` (not log-KL endpoints) yields **equivalence not established** (`Acc_pp` equivalent vs `±3.0 pp`; `S_nats` inconclusive vs `±0.10 nats`). Both `G_0kv = 2` controls exhibit exact `0.0` drift.

---

## 1. Protocol, Analytical Byte Equations, Hardware & Disclosures

### 1.1 Internal Pre-Specification & Template B Deviation Timing
Protocol `OMRI_PAPER14_KVCACHE_CONFIRM_7B_V119` (`SHA-256: 9a4de8a692f32b59...`) was locked locally before executing any GPU forward pass on any cohort model (NOT an OSF/AsPredicted third-party timestamped registration). The **prespecified downgrade rule** automatically downgrades `Holm(3)` to descriptive if `G_kv_comp < 7`; `G = 7` is the mathematical rejectability floor (`2/128 = 0.015625 < 0.05/3 = 0.016667`), while `G >= 8` is the prespecified confirmatory tier (`2/256 = 0.0078125`; rejectability is not a statistical power guarantee). **Protocol deviation disclosure:** prespec prose wrote `Hamming==1` for Template B; during code construction *prior to any GPU forward pass*, `build_kv_chronological_update_items` was implemented as a balanced two-slot positional swap (`SET X: V_old ... UPDATE X: V_new` ↔ `SET X: V_new ... UPDATE X: V_old`, giving **`Hamming = 2`**, exact `Counter` multiset equality, and **`dL = 0`**). Because Template B hits near-ceiling (`64/64` on several `7B–9B` models) and yields larger `H2` ratios than Template A (`11,743x` vs `685x`, **a 17× spread whose cause is unexplained without a matched Template B difficulty calibration**), **Table 3 reports Template A-only, Template B-only, and tautological `Gate A >= 45/64` checks explicitly**. Pooling sums per-query `KL` across `A+B` (128 queries) **before** taking `log()`, so pooled log-ratios are not the arithmetic mean of separate template log-ratios.

### 1.2 Arm Definitions (Complete `2×2` Single-Axis Factorial + Eviction Controls)

| Arm | `K` Quantization (`[0:t_quant)`) | `V` Quantization (`[0:t_quant)`) | Bits / Group / Tail | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `native` | None (live `bfloat16`) | None (live `bfloat16`) | 16 / — / — | Exact reference snapshot |
| `Q00_kivi4` | Per-channel (`g=32` along `T`) | Per-token (`g=32` along `D`) | 4 / 32 / `r_keep=32` | Standard `KIVI-INT4` orientation |
| `Q10_both_tok4` | **Per-token** (`g=32` along `D`) | Per-token (`g=32` along `D`) | 4 / 32 / `r_keep=32` | Flips `K`-axis only (`H1 = log(Q10/Q00)`) |
| `Q01_both_ch4` | Per-channel (`g=32` along `T`) | **Per-channel** (`g=32` along `T`) | 4 / 32 / `r_keep=32` | Flips `V`-axis only |
| `Q11_rev4` | **Per-token** | **Per-channel** | 4 / 32 / `r_keep=32` | Both axes reversed |
| `k_only4` / `v_only4` | Per-channel / **Bitwise untouched** | **Bitwise untouched** / Per-token | 4 / 32 / `r_keep=32` | Verified via `torch.equal` |
| `Q00_kivi2` | Per-channel (`g=32`) | Per-token (`g=32`) | **2** / 32 / `r_keep=32` | Low-bit stress arm |
| `evict_streaming` | Live eviction (`sink=4` + recent) | Same | Live `bfloat16` | Matched analytical packed-byte budget |
| `evict_h2o` | `sink=4` + cumulative attn heavy-hitters + half-recent | Same | Live `bfloat16` | Eager causal attn sum over `[sink, mid_end)` — **run on ALL 3 tiers incl. `EARLY`** |
| `evict_snapkv` | `sink=4` + trailing `w_obs=32` pooled (`avg_pool1d(k=5)`) | Same | Live `bfloat16` | Preserves original RoPE `position_ids` |

### 1.3 Layer-Residency-Aware Analytical Packed-Byte Equations (NOT Physical INT4 VRAM)
Because quantization arms apply **`bfloat16` fake-QDQ** rather than packed 4-bit CUDA storage, all eviction budgets represent **analytical packed-byte budgets** computed per KV layer `l` from the layer's actual live cached length `L_live(l)` (`min(T, SWA_l)` or `1023 = SWA - 1` under `transformers 5.20.2` `DynamicSlidingWindowLayer`):
- `bpt(l) = 2 * H_kv(l) * D(l) * b_native` (`b_native = 2` bytes for `bfloat16`);
- `t_quant = ((L_live - r_keep) // g) * g`, `r_actual = L_live - t_quant` (incomplete trailing block stays in native `bfloat16`);
- `B_kivi(l) = 2 * H_kv(l) * t_quant * D(l) * (bits / 8) + 2 * (2 * H_kv(l) * (t_quant * D(l) / g) * b_native) + r_actual * bpt(l)` (payload + native-dtype `(scale, zero_point)` metadata + native tail);
- `keep_tokens(l) = min(L_live(l), B_kivi(l) // bpt(l))`, `evict_bytes(l) = keep_tokens(l) * bpt(l)`, `slack(l) = B_kivi(l) - evict_bytes(l)`.
For `bits = 4`, `g = 32`, `r_keep = 32`, `b_native = 2`, the per-quantized-token ratio is `(4/8 + 2*2/32) / 2 = 0.3125 = 5/16`. Whenever `L_live = 1536` (`t_quant = 1504`), `1504 * 5/16 = 470` exactly, giving `keep = 470 + 32 = 502` and **`slack = 0 B`**. For `gemma-3-4b-it` sliding layers (`L_live = 1023`), `t_quant = 960` (`r_actual = 63`), `960 * 5/16 = 300` exactly, giving `keep = 300 + 63 = 363` and **`slack = 0 B`**. For `L_live = 512` (`t_quant = 480`), `480 * 5/16 = 150`, giving `keep = 150 + 32 = 182` and **`slack = 0 B`**. Hence `Max Slack = 0 B` across all `17` KV-bearing models follows algebraically from exact `5/16` divisibility (`t_quant` is a multiple of `32`, hence divisible by `16`), assuming the analytical metadata equation above (note: unbilled `int32` eviction index metadata slightly favors eviction). **Note:** `g_v = 32` is the per-token grouping factor along head dimension `D` (`g` if `D % g == 0`, else `D`).

### 1.4 Hardware, `sm_75` BF16 Disclosure & Architectural Verification
- **`Tesla T4 (sm_75)` non-TC BF16:** `T4` (`2x15 GB`) lacks native BF16 Tensor Cores; `bfloat16` avoids the `transformers` `eager+fp16` `NaN` overflow caught in Preprint #13 (`T >= 495`) via slower fallback kernels. Zero claims of Tensor-Core throughput are made. All KL/chain-rule/permutation math runs in `FP64`. Determinism: fixed seeds (`20261228` Template A, `20261229` Template B), `allow_tf32=False`, greedy `argmax`.
- **`Zyphra/Zamba2-7B-Instruct` config-vs-live verification:** Its pinned `config.json` (`3146688c5286...`) declares legacy/alternate field **`kv_channels = 112`** alongside **`attention_head_dim = 224`**, **`attention_hidden_size = 7168`**, **`num_attention_heads = 32`**, **`num_key_value_heads = 32`** (`7168 / 32 = 224`, the actual layer projection width). The live cached KV tensors across all `13` hybrid attention layers measured shape **`[1, 32, 1536, 224]`** (`D = 224`, divisible by `32` -> `per_token_grouping_gv = [32]`, `model_physical_kivi_bytes = 187,113,472 B`, `slack = 0 B`). No `g_v = 112` fallback was triggered.
- **`unsloth/gemma-3-4b-it` (`4.30B` total incl. vision tower; `bfloat16`, `SWA=1024`):** Separates SWA from FP32 (`L_live = [1023, 1536]`, `keep = [363, 502]`, `slack = 0 B`), **but failed the competence gate (`79, 78/128`)** so it enters sensitivity rows only, not primary `G_kv_comp = 8`.
- **`unsloth/gemma-2-9b-it` (`SWA=4096` inactive at `T <= 1536`):** Full-attention + `attn_logit_softcapping = 50.0`, passed (`127, 127/128`, VRAM `24.61 GiB`).
- **`EleutherAI/pythia-6.9b` (`6.86B`):** `D = 128` (zero `D=80` fallback), failed gate (`46, 47/128`).
- **Measured notable parameter counts:** `01-ai/Yi-1.5-9B-Chat = 8.83B`, `Zyphra/Zamba2-7B-Instruct = 7.36B`, `ibm-granite/granite-4.0-h-micro = 3.19B`, `BlinkDL/rwkv-7-world = 2.95B`, `AntonV/mamba2-2.7b-hf = 2.70B`, `LiquidAI/LFM2-2.6B = 2.57B`.
- **OOM Mitigation Disclosure:** On `48`-layer models (`internlm3-8b-instruct`, `Yi-1.5-9B-Chat`), `accelerate`'s `post_forward` flooded `cuda:0` with `output_attentions` copies (`144 MiB` OOM). Inline `self_attn` hooks **avoiding centralized `cuda:0` attention materialization** computed identical `H2O`/`SnapKV`/`Streaming` keep-indices on each layer's own GPU and returned `None` (verified exact match against the live byte plan; `evict_identity_max_abs_diff = 0.0`). `internlm3-8b-instruct` used `transformers==4.49.0` due to upstream `LossKwargs` removal in `transformers 5.20.2` (cross-version comparability caveat noted in Section 8).

---

## 2. Cohort, Competence Gates & Analytical Byte Plan Ledger (Table 1)

*Competence criterion: each model's pooled `A+B` query count (sum of the `/64` Template A and `/64` Template B counts) must reach **`>= 90` out of `128` (`70.3125%` of queries)** at **both** `512 LATE` and `1536 LATE`. Using this rule, **`11/19` (`57.9%`)** models passed total: **`8/12` primary `G_kv` lineages**, **`1/2` paired base** (`Qwen3-8B-Base` PASS, **excluded from `G = 8` to prevent `qwen3` pseudo-replication**; `Qwen2.5-7B` FAIL), **`1/3` hybrid** (`granite-4.0-h-micro`), and **`1/2` zero-KV control** (`RWKV-7 2.9B`). Lineage collapse: `19` models map to `G_total = 17` lineages because `qwen25` and `qwen3` each pair one instruct `primary_rep` with one `paired_base`. Note: `Qwen2.5-7B-Instruct` (`86/128` at `1536L`, `Q10 = 4.98`) and `mistral-7b-instruct-v0.3` (`84/128` at `1536L`) passed `512L` (`116`, `103`) but missed `1536L` by `4` and `6` queries respectively and are excluded from primary `G_kv_comp = 8` (outcome-correlated gate selection caveat in Section 8).*

| Model ID | Lineage | Group | Role | `L/L_kv` | `D` | `SWA` | Gate A (`512,1536`/64) | Gate B (`512,1536`/64) | Pooled (`512,1536`/128) | Gate (`>=90` both) | `L_live`→`keep@1536` | Max Slack | VRAM (`GiB`) | HF SHA |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-7B-Instruct` | `qwen25` | `transformer_kv` | `primary_rep` | `28/28` | `128` | `None` | `52,22` | `64,64` | `116,86` | FAIL | `1536`→`502` | `0 B` | `21.02` | `a09a35458c` |
| `Qwen/Qwen2.5-7B` | `qwen25` | `transformer_kv` | `paired_base` | `28/28` | `128` | `None` | `4,0` | `57,62` | `61,62` | FAIL | `1536`→`502` | `0 B` | `21.02` | `d149729398` |
| `Qwen/Qwen3-8B` | `qwen3` | `transformer_kv` | `primary_rep` | `36/36` | `128` | `None` | `62,62` | `64,64` | `126,126` | PASS | `1536`→`502` | `0 B` | `25.09` | `b968826d9c` |
| `Qwen/Qwen3-8B-Base` | `qwen3` | `transformer_kv` | `paired_base` | `36/36` | `128` | `None` | `64,64` | `64,64` | `128,128` | PASS | `1536`→`502` | `0 B` | `25.09` | `49e3418fbb` |
| `unsloth/Meta-Llama-3.1-8B-Instruct` | `llama31` | `transformer_kv` | `primary_rep` | `32/32` | `128` | `None` | `61,62` | `64,64` | `125,126` | PASS | `1536`→`502` | `0 B` | `23.80` | `a2856192dd` |
| `unsloth/mistral-7b-instruct-v0.3` | `mistral` | `transformer_kv` | `primary_rep` | `32/32` | `128` | `None` | `43,20` | `60,64` | `103,84` | FAIL | `1536`→`502` | `0 B` | `22.07` | `60b99dcbc7` |
| `tiiuae/Falcon3-7B-Instruct` | `falcon3` | `transformer_kv` | `primary_rep` | `28/28` | `256` | `None` | `64,64` | `64,64` | `128,128` | PASS | `1536`→`502` | `0 B` | `17.74` | `1e57a0ecd1` |
| `allenai/OLMo-2-1124-7B-Instruct` | `olmo2` | `transformer_kv` | `primary_rep` | `32/32` | `128` | `None` | `51,46` | `57,63` | `108,109` | PASS | `1536`→`502` | `0 B` | `23.79` | `470b1fba1a` |
| `unsloth/gemma-2-9b-it` | `gemma2_swa` | `transformer_kv` | `primary_rep_softcap_full_at_1536` | `42/42` | `256` | `4096` | `63,63` | `64,64` | `127,127` | PASS | `1536`→`502` | `0 B` | `24.61` | `fc7d4737cd` |
| `unsloth/gemma-3-4b-it` | `gemma3_swa` | `transformer_kv` | `primary_rep_bf16_swa1024_active` | `34/34` | `256` | `1024` | `17,15` | `62,63` | `79,78` | FAIL | `1023/1536`→`363/502` | `0 B` | `11.59` | `bf46152c47` |
| `internlm/internlm3-8b-instruct` | `internlm3` | `transformer_kv` | `primary_rep_gqa16` | `48/48` | `128` | `None` | `47,46` | `64,64` | `111,110` | PASS | `1536`→`502` | `0 B` | `18.17` | `28c99415ad` |
| `01-ai/Yi-1.5-9B-Chat` | `yi15` | `transformer_kv` | `primary_rep` | `48/48` | `128` | `None` | `63,61` | `64,64` | `127,125` | PASS | `1536`→`502` | `0 B` | `18.38` | `1a0fc698cf` |
| `ibm-granite/granite-3.1-8b-instruct` | `granite3_kv` | `transformer_kv` | `primary_rep` | `40/40` | `128` | `None` | `57,61` | `64,64` | `121,125` | PASS | `1536`→`502` | `0 B` | `25.82` | `4009206d5f` |
| `EleutherAI/pythia-6.9b` | `pythia` | `transformer_kv` | `primary_rep_d128_base` | `32/32` | `128` | `None` | `29,35` | `17,12` | `46,47` | FAIL | `1536`→`502` | `0 B` | `24.01` | `c0e3eee36d` |
| `ibm-granite/granite-4.0-h-micro` | `granite4_hyb` | `hybrid_ssm_attn` | `hybrid_rep` | `40/4` | `64` | `None` | `62,58` | `61,62` | `123,120` | PASS | `1536`→`502` | `0 B` | `8.42` | `d5f01a3ea7` |
| `Zyphra/Zamba2-7B-Instruct` | `zamba2_hyb` | `hybrid_ssm_attn` | `hybrid_rep` | `81/13` | `224` | `None` | `50,19` | `64,42` | `114,61` | FAIL | `1536`→`502` | `0 B` | `19.54` | `3146688c52` |
| `LiquidAI/LFM2-2.6B` | `lfm2_hyb` | `hybrid_ssm_attn` | `hybrid_rep` | `30/8` | `64` | `None` | `4,8` | `40,62` | `44,70` | FAIL | `1536`→`502` | `0 B` | `7.79` | `36ed799f70` |
| `AntonV/mamba2-2.7b-hf` | `mamba2_0kv` | `pure_o1_state` | `zero_kv_control` | `64/0` | `64` | `None` | `9,12` | `51,49` | `60,61` | FAIL | `0-KV`→`0-KV` | `0 B` | `7.22` | `ef54270738` |
| `BlinkDL/rwkv-7-world` | `rwkv7_0kv` | `pure_o1_state` | `zero_kv_control` | `32/0` | `64` | `None` | `48,42` | `54,58` | `102,100` | PASS | `0-KV`→`0-KV` | `0 B` | `10.79` | `2c0ebae3b3` |

*Total forward calls: **`87,347`**; global `max_chain_rule_abs_err = 1.421e-14`; max total VRAM **combined across both `15 GB` T4 GPUs**: **`25.823 GiB`** (`25.82` rounded to 2 d.p. in Table 1).*

---

## 3. Primary `Holm(3)` Log-Ratio Analysis (`G_kv_comp = 8`, Table 2)

Prespecified endpoints (JSON keys in `omri_paper14_prespec.json` -> `confirmatory_family_holm3.hypotheses`): `H1_K_axis_log_ratio_1536_late` (**primary directional quantization-axis claim; `internlm3-8b-instruct` in `G=8` ran `transformers==4.49.0` vs `5.20.2` for the other `7`**), `H2_H2O_vs_Q00_log_ratio_512_late`, and `H3_SnapKV_vs_Q00_log_ratio_1536_early` (**engineered eviction manipulation checks**: eviction policies produce large observed KL increases in these placement conditions, so `2/256` floor *p*-values confirm the perturbation rather than quantifying serving degradation). **Exact additive-smoothing formula:** `log((mean_KL_arm + ε) / (mean_KL_Q00 + ε))` with `ε = 1e-12` applied to each lineage's pooled `A+B` **mean** `KL` (`KL(P_native || P_arm)` in `FP64` nats; NOT `max(KL, ε)` and NOT per-query). Rationale for log-ratio transform: *intended* variance stabilization for multiplicative scaling across lineages (does not assert proven homoscedasticity). Exact two-sided magnitude-weighted sign-flip (`2^8 = 256` flips of observed signed lineage values, inclusive tail `k_2s` counting assignments with `|S*| >= |S_obs| - tol`), exact paired Wilcoxon signed-rank (`W_stat = min(W+, W-)`), and **monotone cumulative-max `Holm(3)` step-down** (thresholds `0.05/3 = 0.016667`, `0.05/2 = 0.025`, `0.05`; raw step-down products `(3×0.0078125 = 0.0234375, 2×0.0078125 = 0.015625, 1×0.015625 = 0.015625)` → monotone max `(0.023438, 0.023438, 0.023438)`). **`BCa 95% CI` spec:** `n_boot = 10,000`, `seed = 20261229`, lineage resampling (`G = 8`, discrete support of at most `6,435` multisets), jackknife acceleration, linear quantile (`np.quantile`); **do not treat `G = 8` intervals as calibrated coverage**.

| Hypothesis | `G` | Mean `log(r)` | Med `log(r)` | Geom. Ratio | `+/- / tie` | Exact `2^8` Sign-Flip | `p_Holm(3)` | Wilcoxon `W` (`p_2s`) | `BCa 95% CI` | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1_K_axis_log_ratio_1536_late` | `8` | `0.813387` | `0.667060` | `2.256x` | `7/1/0` | `4/256` (`p=0.015625`) | `0.023438` | `1.0` (`p=0.015625`) | `[0.3485, 1.4336]` | `REJECT` |
| `H2_H2O_vs_Q00_log_ratio_512_late` | `8` | `7.026932` | `6.704630` | `1126.569x` | `8/0/0` | `2/256` (`p=0.007812`) | `0.023438` | `0.0` (`p=0.007812`) | `[6.4056, 7.9388]` | `REJECT` |
| `H3_SnapKV_vs_Q00_log_ratio_1536_early` | `8` | `5.212076` | `5.019188` | `183.475x` | `8/0/0` | `2/256` (`p=0.007812`) | `0.023438` | `0.0` (`p=0.007812`) | `[4.6582, 5.7580]` | `REJECT` |

*Note on `H1` robustness, family composition & additive-smoothing `ε` sensitivity:* `H1` is tested **last** in `Holm(3)` against `α = 0.05` (because `H2` and `H3` are engineered eviction manipulation checks occupying steps 1–2 at `2/256`, **`H1`'s `G = 7` leave-one-out robustness is Holm-specific**). At `G = 8`, `H1` passes both `Holm(3)` (`0.023438`) and `Bonferroni(3)` (`3 × 0.015625 = 0.046875`); its `4/256` tail comprises two complementary pairs (`Ø`, `{Falcon3}`, and their sign mirrors), with `Falcon3` anomalous at `Q10 = 0.00167 < Q00 = 0.00246` (`0.68x`). **Leave-one-lineage-out (`G = 7`):** deleting any of the `7` positive lineages yields `k_2s = 4/128` (`p_raw = 0.031250`, **`p_Holm(3) = 0.046875`, REJECT only `0.003125` below `0.05` — FAILS `Bonferroni(3) = 0.093750`**); deleting `Falcon3` gives `2/128` (`p_raw = 0.015625`, `p_Holm(3) = 0.046875`, REJECT). **Additive-smoothing `ε` sensitivity (computed from unrounded pooled-mean inputs, `G_kv_comp = 8`):** `ε=1e-12` → `H1=2.256x, H2=1126.57x, H3=183.47x`; `ε=1e-6` → `H1=2.255x, H2=1126.18x, H3=183.45x`; `ε=1e-4` → `H1=2.244x, H2=1089.84x, H3=181.15x` (`~3.26%` shift on `H2` from `KL + ε` smoothing). **`H2` amplification stems from small `Q00 @ 512L` denominators (`0.000669–0.045805` nats, Appendix B; NOT `ε = 1e-12`, and NOT Table 5's `1536L` values `0.002–0.012`).** Because Template B (`11,743x`) hits ceiling, **`Template A-only H2 = 685.44x`** is the conservative headline eviction magnitude.

**Dual-Criterion Intersection-Union `TOST` (`Q00_kivi4` vs `native` at `1536 LATE`; tests logit margin `S_nats = logit(V_stale) - logit(V_updated)` and `Acc_pp`, *NOT* the `Holm(3)` log-KL endpoints; margins `±0.10 nats` / `±3.0 pp`):** Requires **BOTH** the paired-`t` `90%` CI (`df=7, t=1.8946`) strictly inside `±margin` **AND** exact one-sided `2^8` magnitude-weighted sign-flip `p_TOST < 0.05` (conditional on sign-symmetry of **margin-shifted contrasts** `d ± margin` at the null boundaries; distinct from inverting a single exact test). Overall JSON verdict `INCONCLUSIVE_OR_NON_EQUIVALENT` means **equivalence not established (non-equivalence not demonstrated either)**:
- **`Acc_pp` (`±3.0 pp`, `0.78125 pp` grid, note `G=8` margin is heuristic):** mean **`-0.879 pp`**, `t-CI90 = [-2.046968, 0.289156]`, `p_TOST_lower = 0.011719`, `p_TOST_upper = 0.003906` (`overall p_TOST = 0.011719`) → **`EQUIVALENT`**.
- **`S_nats` (`±0.10 nats`, averaged over 128 pooled queries/lineage):** mean **`0.0466 nats`**, `t-CI90 = [-0.019677, 0.112946]`, `p_TOST_lower = 0.007812`, `p_TOST_upper = 0.085938` (`overall p_TOST = 0.085938`) → **`INCONCLUSIVE`** (fails **both** the paired-`t` upper margin `+0.10` **and** exact permutation `p_upper = 22/256 = 0.085938 >= 0.05`).

---

## 4. Sensitivity Matrix (Table 3 — Non-Primary Rows Are Sensitivities!)

*Note: `G_kv_comp_merged_qwen` equals `G = 8` (identical to primary) because `Qwen2.5-7B-Instruct` (`86/128` at `1536L`) failed the gate; family-overlap sensitivity is therefore shown on **`G_kv_all_merged_qwen` (`12 → 11`)**. **Important:** Both `Gate A≥45/64 dual` rows select the **exact same 8 primary lineages** (`zero new membership vs Primary / Template A`) and therefore provide **zero independent anti-ceiling confirmation**. Template A/B and `G=12/11/9` rows are **correlated sensitivities reusing the same 8 lineages**, not independent replications.*

| Stratum / Template | Role | `G` | `H1 Q10/Q00 @ 1536L` | `H2 H2O/Q00 @ 512L` | `H3 SnapKV/Q00 @ 1536E` | Rejected |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Primary `G_kv_comp` (pooled `A+B`) | Primary | `8` | `2.26x` (`p_H=0.023438`) | `1126.57x` (`p_H=0.023438`) | `183.47x` (`p_H=0.023438`) | `3/3` |
| Template A only (`G_kv_comp`) | Sensitivity (#13 cont.) | `8` | `2.27x` (`p_H=0.023438`) | `685.44x` (`p_H=0.023438`) | `130.37x` (`p_H=0.023438`) | `3/3` |
| Template B only (`G_kv_comp`, `Hamming=2`) | Sensitivity (dev.) | `8` | `2.88x` (`p_H=0.023438`) | `11742.97x` (`p_H=0.023438`) | `423.15x` (`p_H=0.023438`) | `3/3` |
| Gate A≥45/64 dual (`A`-only, **identical 8-lineage set**) | Tautological copy | `8` | `2.27x` (`p_H=0.023438`) | `685.44x` (`p_H=0.023438`) | `130.37x` (`p_H=0.023438`) | `3/3` |
| Gate A≥45/64 dual (`A+B`, **identical 8-lineage set**) | Tautological copy | `8` | `2.26x` (`p_H=0.023438`) | `1126.57x` (`p_H=0.023438`) | `183.47x` (`p_H=0.023438`) | `3/3` |
| All primary `G_kv=12` (incl. 4 FAIL, shares primary 8) | Sens. (un-gated, corr.) | `12` | `3.61x` (`p_H=0.001465`) | `546.70x` (`p_H=0.001465`) | `129.07x` (`p_H=0.001465`) | `3/3` |
| Merged-Qwen `G_kv_all` (`qwen25+3`→1, shares 8) | Sens. (overlap, corr.) | `11` | `3.26x` (`p_H=0.002930`) | `545.98x` (`p_H=0.002930`) | `134.87x` (`p_H=0.002930`) | `3/3` |
| `G_kv+hyb` competent (pooled `A+B`, shares 8) | Sens. (+hybrid, corr.) | `9` | `2.85x` (`p_H=0.011719`) | `1094.75x` (`p_H=0.011719`) | `186.60x` (`p_H=0.011719`) | `3/3` |

---

## 5. Multi-Tier Contrasts & Policy-Buffer Hypothesis (`G_kv_comp = 8`, Table 4)

**Policy-Buffer Hypothesis (NOT Causally Verified Without Logged Fact-Retention Counts):** In `omri/instruments/kv_competent_mri.py` (`sink_keep = 4`, `late_buffer_tokens = 128` **minimum** neutral trailing filler — not an upper bound on fact-to-query distance), the guaranteed recent-token buffers differ sharply by policy and tier:
- **`512 LATE` (`keep = 182`):** `StreamingLLM` retains **`178`** trailing tokens (`keep - 4`), while `H2O` (`⌊(keep-4)/2⌋`) and `SnapKV` (`max(32, ⌊(keep-4)/2⌋)`) retain only **`89`** trailing tokens (`< 128`), exposing late-placed facts to heavy-hitter/pooled-window eviction (`H2O -87.30 pp`, `SnapKV -60.64 pp`, vs `Streaming -10.35 pp`).
- **`1536 LATE` (`keep = 502`):** `StreamingLLM` retains **`498`** trailing tokens; `H2O` and `SnapKV` retain **`249`** trailing tokens plus `249` attention-selected slots. Only **in this `1536 LATE` regime** are observed `KL` differences vs `Q00` small (**not** claimed equivalent: `H2O` arithmetic mean `ΔKL = +0.00003` [`+0.000024` unrounded] driven by `OLMo-2 ΔKL = +0.02390`, `KL_H2O < KL_Q00` on `7/8` lineages, `log-ratio = -0.461`, `52/256` (`p=0.203125`); `SnapKV` `log-ratio = -0.415`, `70/256` (`p=0.273438`); `Streaming ΔKL = +0.09369`, driven by **`OLMo-2 ΔKL = +0.51251`** [raw `0.51938`] and **`Yi-1.5 ΔKL = +0.16431`** [raw `0.17582`]).
- **`1536 EARLY` (`keep = 502`):** facts sit near offset `~160` (far outside the trailing `249`/`498` buffer), and `H2O` / `SnapKV` / `Streaming` all exhibit large KL increases (`H2O` measured on `1536 EARLY`).
*Caveat:* Per-query fact-token offsets and empirical fact-retention rates were **not** logged inside the 19 saved shards, so the mechanism above remains a **code-consistent hypothesis**. All probabilities in Table 4 below are **exploratory, unadjusted**.

| Tier | Contrast | `G` | Mean `ΔKL` | Med `ΔKL` | Exact `2^8` (`k_2s/256`, unadj.) | Mean `ΔAcc` | Mean `log-ratio` (`k_2s/256`, unadj.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `short_512` | `Q10_minus_Q00` | `8` | `0.03675` | `0.01198` | `6/256` (`p=0.023438`) | `0.39 pp` | `0.996` (`4/256` (`p=0.015625`)) |
| `short_512` | `Q01_minus_Q00` | `8` | `0.00532` | `0.00438` | `6/256` (`p=0.023438`) | `0.98 pp` | `0.289` (`48/256` (`p=0.187500`)) |
| `short_512` | `k_only_minus_v_only` | `8` | `0.00573` | `0.00388` | `2/256` (`p=0.007812`) | `-1.27 pp` | `1.342` (`2/256` (`p=0.007812`)) |
| `short_512` | `H2O_minus_Q00` | `8` | `6.49086` | `6.39977` | `2/256` (`p=0.007812`) | `-87.30 pp` | `7.027` (`2/256` (`p=0.007812`)) |
| `short_512` | `SnapKV_minus_Q00` | `8` | `3.45894` | `3.27160` | `2/256` (`p=0.007812`) | `-60.64 pp` | `6.408` (`2/256` (`p=0.007812`)) |
| `short_512` | `Streaming_minus_Q00` | `8` | `0.55341` | `0.53170` | `2/256` (`p=0.007812`) | `-10.35 pp` | `4.286` (`2/256` (`p=0.007812`)) |
| `short_512` | `Q00_kivi2_minus_Q00` | `8` | `0.19371` | `0.12124` | `2/256` (`p=0.007812`) | `-5.18 pp` | N/A |
| `long_1536_late` | `Q10_minus_Q00` | `8` | `0.01734` | `0.00684` | `4/256` (`p=0.015625`) | `-0.98 pp` | `0.813` (`4/256` (`p=0.015625`)) |
| `long_1536_late` | `Q01_minus_Q00` | `8` | `0.00536` | `0.00544` | `12/256` (`p=0.046875`) | `-0.29 pp` | `0.386` (`18/256` (`p=0.070312`)) |
| `long_1536_late` | `k_only_minus_v_only` | `8` | `0.00433` | `0.00496` | `2/256` (`p=0.007812`) | `-0.59 pp` | `1.456` (`2/256` (`p=0.007812`)) |
| `long_1536_late` | `H2O_minus_Q00` | `8` | `0.00003` | `-0.00168` | `256/256` (`p=1.000000`) | `1.07 pp` | `-0.461` (`52/256` (`p=0.203125`)) |
| `long_1536_late` | `SnapKV_minus_Q00` | `8` | `-0.00002` | `-0.00108` | `256/256` (`p=1.000000`) | `1.37 pp` | `-0.415` (`70/256` (`p=0.273438`)) |
| `long_1536_late` | `Streaming_minus_Q00` | `8` | `0.09369` | `0.00806` | `22/256` (`p=0.085938`) | `-4.39 pp` | `1.254` (`36/256` (`p=0.140625`)) |
| `long_1536_late` | `Q00_kivi2_minus_Q00` | `8` | `0.16297` | `0.14083` | `2/256` (`p=0.007812`) | `-1.46 pp` | N/A |
| `long_1536_early` | `Q10_minus_Q00` | `8` | `0.01860` | `0.02102` | `2/256` (`p=0.007812`) | `0.00 pp` | `1.126` (`2/256` (`p=0.007812`)) |
| `long_1536_early` | `Q01_minus_Q00` | `8` | `0.00863` | `0.00445` | `2/256` (`p=0.007812`) | `-0.39 pp` | `0.464` (`2/256` (`p=0.007812`)) |
| `long_1536_early` | `k_only_minus_v_only` | `8` | `0.00583` | `0.00379` | `2/256` (`p=0.007812`) | `-0.78 pp` | `1.130` (`2/256` (`p=0.007812`)) |
| `long_1536_early` | `H2O_minus_Q00` | `8` | `0.71190` | `0.66288` | `2/256` (`p=0.007812`) | `-20.41 pp` | `4.198` (`2/256` (`p=0.007812`)) |
| `long_1536_early` | `SnapKV_minus_Q00` | `8` | `1.98366` | `1.78601` | `2/256` (`p=0.007812`) | `-33.79 pp` | `5.212` (`2/256` (`p=0.007812`)) |
| `long_1536_early` | `Streaming_minus_Q00` | `8` | `11.11994` | `10.55610` | `2/256` (`p=0.007812`) | `-63.18 pp` | `7.073` (`2/256` (`p=0.007812`)) |
| `long_1536_early` | `Q00_kivi2_minus_Q00` | `8` | `0.28482` | `0.19070` | `2/256` (`p=0.007812`) | `-4.98 pp` | N/A |

*Note: `256/256 (p=1.000000)` entries on `1536L` `H2O`/`SnapKV` `ΔKL` mean all `256` enumerated sign assignments yielded `|S*| >= |S_obs|` within numerical tolerance (i.e., the observed signed sum is the minimum attainable `|S|` among all `2^8` assignments — NOT a floating-point tie-tolerance collapse, and NOT proof of no effect; consult the exploratory unadjusted log-ratio tests `p=0.203125` / `0.273438`).*

**Non-Confirmatory Descriptive `K`-Axis Share (`1536 LATE`, pooled `A+B`; includes failed-gate models):** Median `KL(k_only4) / (KL(k_only4) + KL(v_only4))` is **`76.39%`** across `G_kv = 12` (**`81.03%`** across `G_kv_comp = 8`; median `KL_Q10/KL_Q00 = 1.949x`). `k_only4 > v_only4` holds on **`17/17`** attention-bearing models (descriptive summary, NOT part of `Holm(3)`).

---

## 6. Per-Model `long_1536_late` Pooled `A+B` KL Ledger (Table 5)

| Model ID | Role | Gate | `Q00` | `Q10` | `Q01` | `Q11` | `k_only4` | `v_only4` | `K%` | `H2O` | `SnapKV` | `Stream` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-7B-Instruct` | `primary_rep` | `FAIL` | `0.10280` | `4.97592` | `0.13212` | `4.97610` | `0.06445` | `0.02657` | `70.8%` | `0.04028` | `0.03426` | `0.05196` |
| `Qwen/Qwen2.5-7B` | `paired_base` | `FAIL` | `0.01927` | `0.78418` | `0.01894` | `0.85865` | `0.01562` | `0.00628` | `71.3%` | `0.00733` | `0.00857` | `0.02963` |
| `Qwen/Qwen3-8B` | `primary_rep` | `PASS` | `0.00875` | `0.09049` | `0.02104` | `0.16034` | `0.00743` | `0.00048` | `93.9%` | `0.00287` | `0.01018` | `0.01058` |
| `Qwen/Qwen3-8B-Base` | `paired_base` | `PASS` | `0.00348` | `0.01267` | `0.00459` | `0.01560` | `0.00330` | `0.00212` | `60.9%` | `0.00229` | `0.00307` | `0.00841` |
| `unsloth/Meta-Llama-3.1-8B-Instruct` | `primary_rep` | `PASS` | `0.00605` | `0.01192` | `0.00671` | `0.01193` | `0.00475` | `0.00106` | `81.8%` | `0.00257` | `0.00515` | `0.02033` |
| `unsloth/mistral-7b-instruct-v0.3` | `primary_rep` | `FAIL` | `0.01255` | `0.06442` | `0.05838` | `0.10909` | `0.01347` | `0.00421` | `76.2%` | `0.01306` | `0.01108` | `0.01622` |
| `tiiuae/Falcon3-7B-Instruct` | `primary_rep` | `PASS` | `0.00246` | `0.00167` | `0.00153` | `0.00169` | `0.00148` | `0.00034` | `81.5%` | `0.00115` | `0.00087` | `0.00073` |
| `allenai/OLMo-2-1124-7B-Instruct` | `primary_rep` | `PASS` | `0.00688` | `0.01467` | `0.01946` | `0.01390` | `0.00554` | `0.00369` | `60.0%` | `0.03078` | `0.02243` | `0.51938` |
| `unsloth/gemma-2-9b-it` | `primary_rep_softcap_full_at_1536` | `PASS` | `0.00233` | `0.00356` | `0.00227` | `0.00434` | `0.00172` | `0.00059` | `74.4%` | `0.00159` | `0.00109` | `0.06337` |
| `unsloth/gemma-3-4b-it` | `primary_rep_bf16_swa1024_active` | `FAIL` | `0.01503` | `0.11597` | `0.01506` | `0.11549` | `0.01463` | `0.00796` | `64.8%` | `0.03618` | `0.01669` | `0.68454` |
| `internlm/internlm3-8b-instruct` | `primary_rep_gqa16` | `PASS` | `0.00842` | `0.01346` | `0.01302` | `0.01915` | `0.00799` | `0.00125` | `86.4%` | `0.00738` | `0.00769` | `0.00412` |
| `01-ai/Yi-1.5-9B-Chat` | `primary_rep` | `PASS` | `0.01152` | `0.02219` | `0.01897` | `0.02153` | `0.00990` | `0.00302` | `76.6%` | `0.00232` | `0.00131` | `0.17582` |
| `ibm-granite/granite-3.1-8b-instruct` | `primary_rep` | `PASS` | `0.00712` | `0.03428` | `0.01339` | `0.03680` | `0.00821` | `0.00198` | `80.5%` | `0.00506` | `0.00465` | `0.00869` |
| `EleutherAI/pythia-6.9b` | `primary_rep_d128_base` | `FAIL` | `0.18033` | `0.68991` | `0.13827` | `0.67185` | `0.16212` | `0.15902` | `50.5%` | `0.14151` | `0.17572` | `0.18877` |
| `ibm-granite/granite-4.0-h-micro` | `hybrid_rep` | `PASS` | `0.00777` | `0.14336` | `0.00770` | `0.14775` | `0.00629` | `0.00122` | `83.8%` | `0.00349` | `0.00404` | `0.00665` |
| `Zyphra/Zamba2-7B-Instruct` | `hybrid_rep` | `FAIL` | `0.00686` | `0.01331` | `0.00540` | `0.01147` | `0.00496` | `0.00216` | `69.7%` | `0.00309` | `0.00541` | `0.01773` |
| `LiquidAI/LFM2-2.6B` | `hybrid_rep` | `FAIL` | `0.03318` | `0.03517` | `0.03124` | `0.02624` | `0.03276` | `0.00517` | `86.4%` | `0.09616` | `0.11505` | `0.08625` |

---

## 7. Zero-KV Controls (`G_0kv = 2`, Table 6) & Ordinary `LOFO-CV` (`λ = 1.0`)

| Model ID | `L` | `L_kv` | `max_noop_diff` | Gate `512` | Gate `1536` | Eval Native `Acc@1536L` (disjoint) | HF SHA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AntonV/mamba2-2.7b-hf` | `64` | `0` | `0.0` | `60/128` | `61/128` (`47.66%`) | `58/128` (`45.31%`) | `ef54270738` |
| `BlinkDL/rwkv-7-world` | `32` | `0` | `0.0` | `102/128` | `100/128` (`78.12%`) | `103/128` (`80.47%`) | `2c0ebae3b3` |

### Ordinary Leave-One-Family-Out Cross-Validation (`LOFO-CV`, `G_kv = 12`, Target `KL_Q00 @ 1536 LATE`, In-Fold Standardized Ridge `λ = 1.0`)
*Features are standardized (`mu, sd`) **strictly inside each training fold** (`_fit_ridge`). `Q^2_OOF = 1 - SSE / Σ(y_i - ȳ_{-i})^2` (leave-one-out training-mean denominator, so `B0_train_mean` yields `0.0000` by definition). **Important:** Across the 12 OOF folds, `ŷ_i = ȳ_{-i} = (12ȳ - y_i)/11` is a strictly decreasing affine function of `y_i` (NOT constant across folds), so pooled Spearman **`rho = -1.0000` is a mathematical LOO construction artifact**, carrying zero predictive signal. Correlations are reported descriptively (no analytical CI for dependent OOF predictions).*

| Predictor | `λ` | `Q^2_OOF` | `MAE` | Spearman `rho` | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `B0_train_mean` | — | `0.0000` | `0.04040` | `-1.0000` (LOO artifact) | LOO training mean (`Q^2=0` by def.; affine decreasing in `y_i`) |
| `B1_native_margin_S` | `1.0` | `-0.2866` | `0.04840` | `-0.1538` | Non-predictive (`Q^2 < 0`) |
| `B2_log_params_gqa` | `1.0` | `-1.2287` | `0.05660` | `-0.4685` | Non-predictive (`Q^2 < 0`) |
| `B3_native_KV_qdq_err` | `1.0` | `-40.9314` | `0.14730` | `0.0420` | Unstable at `n=12` (worst: `granite3_kv` `pred=-1.25479` vs `y=0.00712`) |

---

## 8. Limitations & Reproducibility Boundaries

1. **BF16 Fake-QDQ vs Packed INT4 Storage:** Budgets match analytical packed-byte equations (Section 1.3), not actual GPU VRAM allocation of fused INT4 kernels.
2. **Non-Tensor-Core BF16 on `sm_75`:** Latencies reflect `T4` fallback BF16 kernels and do not characterize `A100`/`H100`/`TPU v5e` serving speeds.
3. **Synthetic Twin Tasks (`T <= 1536`):** Tests factual binding & chronological overwrite only — not open-ended generation, code synthesis, or `32K–128K` retrieval.
4. **Template Deviation & Ceiling:** Template B (`Hamming=2`, Counter-equal, `dL=0`) hit ceiling on several models and showed larger `H2`/`H3` magnitudes than Template A; both templates reject `3/3` **when analyzed separately on the same 8 lineages (correlated sensitivities, not independent replications)**.
5. **Independence, Gate Selection & Sign-Symmetry:** Exact `2^G` sign-flip *p*-values require independent, sign-symmetric lineage contrasts conditional on gate selection. Note outcome-correlated gate selection (`Qwen2.5-7B-Instruct` missed `1536L` at `86/128` with `Q10 = 4.98`, excluded from `G = 8`) and shared pretraining/architecture traits across families. `gemma-3-4b-it` failed the gate, leaving active SWA analytical parity outside the primary `G = 8` test.
6. **Local Pre-Specification & Version Split:** SHA-pinned locally before `#14` GPU execution (not an external OSF/AsPredicted timestamped registration; no third-party git commit timestamp backs the pre-GPU `Hamming=2` edit). `internlm3-8b-instruct` ran under `transformers==4.49.0` (vs `5.20.2` for the other 18 shards), and `gemma-3-4b-it`'s `L_live = 1023 = SWA - 1` cache cap is specific to `transformers 5.20.2` `DynamicSlidingWindowLayer` semantics.
7. **Unlogged Fact-Retention Counts:** Per-query fact-token offsets and algorithm retention fractions were not stored in the 19 saved shards, so Section 5's `89` vs `249` buffer-size explanation remains a hypothesis.

---

## Appendix B — Rounded Lineage Vectors (`G_kv_comp = 8`, Pooled `A+B`, 6 d.p.)

Generated directly from the unrounded empirical ledger (`omri_paper14_sensitivity_and_stats.json -> exact_lineage_vectors.primary_G_kv_comp_8`). Every displayed column uses 6 d.p., so reported means, medians, `k_2s/256`, Wilcoxon `W`, and `TOST` means in Section 3 reproduce within 6-d.p. rounding (`<= 5e-7`). Note: `Falcon3-7B-Instruct` `H2` `exp(9.235390) = 10,253.7x` (`10,253.7x` unrounded; `Q00@512L = 0.000669`).

| Lineage | Model ID | `Q00 @ 512L` | `H1`: `log(Q10/Q00)` `1536L` | `H2`: `log(H2O/Q00)` `512L` | `H3`: `log(SnapKV/Q00)` `1536E` | `ΔS` `Q00` `1536L` | `ΔAcc` `Q00` `1536L` (`pp`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `falcon3` | `tiiuae/Falcon3-7B-Instruct` | `0.000669` | `-0.386989` | `+9.235390` | `+4.876409` | `+0.133331` | `+0.000000` |
| `gemma2_swa` | `unsloth/gemma-2-9b-it` | `0.002298` | `+0.424286` | `+8.019848` | `+6.210392` | `+0.057617` | `-0.781250` |
| `granite3_kv` | `ibm-granite/granite-3.1-8b-instruct` | `0.006035` | `+1.572248` | `+6.335125` | `+5.957081` | `-0.008789` | `-0.781250` |
| `internlm3` | `internlm/internlm3-8b-instruct` | `0.006047` | `+0.469251` | `+6.682017` | `+5.161966` | `-0.001953` | `-4.687500` |
| `llama31` | `unsloth/Meta-Llama-3.1-8B-Instruct` | `0.004101` | `+0.678313` | `+7.278291` | `+3.957955` | `-0.105469` | `+0.781250` |
| `olmo2` | `allenai/OLMo-2-1124-7B-Instruct` | `0.011837` | `+0.758238` | `+6.393901` | `+4.579135` | `+0.174316` | `+0.781250` |
| `qwen3` | `Qwen/Qwen3-8B` | `0.045805` | `+2.335944` | `+5.543643` | `+6.274771` | `-0.026367` | `-0.781250` |
| `yi15` | `01-ai/Yi-1.5-9B-Chat` | `0.006228` | `+0.655807` | `+6.727243` | `+4.678898` | `+0.150391` | `-1.562500` |

---

## 9. Installation, Smoke Test, Aggregate Reproduction & References

```bash
pip install "omri[scan]==1.1.9"
python -B -m unittest -v tests/test_omri_suite.py  # 22/22 OK
omri --model Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --kv-confirm-mri --out mri.json  # single-model smoke test
# Full 19-model aggregation & checksums (archived under benchmarks/ in GitHub/HF/Zenodo):
#   benchmarks/scripts/234_run_paper14_19models_kaggle_2xt4.py  (transformers==5.20.2; internlm3==4.49.0)
#   benchmarks/scripts/234b_aggregate_and_stats_paper14.py
#   benchmarks/results/omri_paper14_{prespec,kv_confirm_7b_empirical,sensitivity_and_stats}.json
```

**References:** Liu et al. (2024), *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*; Zhang et al. (2023), *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs*; Li et al. (2024), *SnapKV: LLM Knows What You are Looking For Before Generation*; Xiao et al. (2024), *Efficient Streaming Language Models with Attention Sinks*.

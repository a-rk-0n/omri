# Внешний пакет аудита для 9-модельного топ-консилиума (Препринт №12: `OMRI-KVCACHE-FRACTURE`, `OMRI v1.1.7`, Round 4 Final Publication Edition)

> Девиз: `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`  
> Статус: самодепонируемый препринт CERN Zenodo (НЕ академическое рецензирование).

## SHA-256 артефактов
- `omri_paper12_kv_fracture_empirical.json`: `33b909117e439f66b9a83f439010c151464aedf2ce449372b649fd936b01a8ae`
- `omri_paper12_tokenizer_swa_audit.json`: `43c0d52b944db8dc3175c3f0ec81627f928a0a51618d0f8af10312c75d980dbd`
- `omri_paper12_sensitivity_and_stats.json`: `0219e899c61c6ec23f2bef0de703775428c9ec0ec7a578a1882d40334d868cf1`
- `omri_paper12_design_consilium.json`: `25dbf9b5500d6568866d3c0236e4c675f7801156deffe59bd041dd811f38e565`
- `omri_bundle_sha256`: `0208cba99fefb1fe82f87ba3a60a71b3ea39374c76b531794a42d80edff08418`

## Полный текст рукописи (Markdown)
# OMRI-KVCACHE-FRACTURE: Live KV-Cache vs. Weight Quantization Under Exact Two-Stage State Revision

> **Core Scientific Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`  
> **Author:** Mike Mantush ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research (isolated `OMRI` track; `0` modifications to `Arkon` repositories)  
> **Software Release:** `OMRI v1.1.7` (`48` Python modules, `20/20` unit tests, Apache-2.0) · **Preprint Series:** #12 (`CC-BY-4.0`)  
> **Archive:** CERN Zenodo Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) (version DOI minted at CI-green `v1.1.7` deposit)  
> **Publication Status Disclosure:** This document is a **self-deposited scientific preprint** accompanied by reproducible code, frozen SHA-256 empirical ledgers, and multi-model adversarial LLM Consilium logs. Automated LLM Consilium reviews do **not** constitute external academic journal or conference peer review.

---

## Abstract

We introduce **`OMRI-KVCACHE-FRACTURE`** (`omri.instruments.kv_fracture_mri`), a pure-`NumPy` core causal tomography instrument isolating live attention **KV-cache quantization** (`KIVI g=32, r=32`, `INT4` confirmatory; `INT8`, `INT2`, wrong-axis `K`/`V`, and exploratory `RWKV-7` `WKV` state quantization) against **weight quantization** (`NF4 g=64`) and their **double-quantization interaction (`A×C`)** on matched two-stage `prefill → clone → QDQ → suffix` state-revision prompts. Across **`19` pinned open-weight models collapsed into `15` disjoint architecture lineages** (`G_kv = 10` pure KV Transformers / `13` models, `G_hyb = 3` hybrid SSM/conv + attention / `4` models, and `G_0kv = 2` pure `O(1)` recurrent controls; Table 5 maps every lineage and Table 6 lists abbreviated 10-hex commit identifiers and forward-eval counts) totaling **`24,332` deterministic `NVIDIA Tesla T4` evaluations** (`0` sampling, `CUBLAS_WORKSPACE_CONFIG=:4096:8`), every item pair satisfies exact `Hamming == 1`, `dL == 0` selector parity with exact multiset equality outside the patched position (`1,216/1,216` eval pairs verified across all `19` real tokenizers), complete `KIVI` flush (`0` fact tokens in the native rolling residual tail; `≥39`-token safety margin; `100%` sliding-window residency including `gemma-3-1b-pt`† `sliding_window=512`, native `FP32`), zero cache-mutation aliasing, exact `0.0` weight-restore drift, exact `0.0` KV no-op drift on `G_0kv=2`, and `FP64` disjoint subspace `KL` chain-rule error `≤ 7.105×10⁻¹⁵` nats.

**Confirmatory results (`Class III` negative findings — internally pre-specified, Design-Consilium-logged & SHA-pinned, no third-party OSF/AsPredicted timestamp; `Holm(6)`, 1-sided positive, no equivalence margin):** **`0/6`** directional hypotheses (`{H1(A), H2(A×B), H3(A×C)} × {G_kv=10, G_kv+hyb=13}`) rejected (all `p_Holm6 = 1.000000`). At flushed prefixes (`120–124` short / `248–252` long prefix tokens) in a low-accuracy raw-completion prompt regime (model-level `k_o > 70%` in `8/13` `G_kv` models; `qwen25 × 3`, `qwen3 × 2`), `KIVI-INT4` exhibits a small observed mean shift in stale-vs-updated log-odds `S = log P(V_stale) − log P(V_updated)` (`G_kv`: `4n/6p/0t`, mean `−0.000474` nats; simple effects `ΔS_KIVI4@native = +0.006951`, `ΔS_KIVI4@NF4 = −0.007900`), alongside nonzero full-vocabulary distributional drift across `17` attention-bearing models: **`0.00190–0.01996` nats (`short_lag`, `Zamba2-1.2B` to `LFM2-1.2B`)** and **`0.00203–0.02704` nats (`long_lag`, `Zamba2-1.2B` to `gemma-3-1b-pt`†)**; combined `0.00190–0.02704` nats (`G_kv`: `0.00324–0.01846` short / `0.00349–0.02704` long). `KIVI-INT8` stays within `0.00002–0.00013` (`short_lag`, max `0.000129`) and `0.00002–0.00010` (`long_lag`, max `0.000103`). Because no TOST equivalence margin was pre-registered and pointwise `t_9` CIs span `±0.012` nats on `S`, non-rejection does *not* establish equivalence or invariance in retrieval-competent regimes.

**`EXPLORATORY / POST-HOC` observations (NOT confirmatory `Holm(6)` rejections):** (i) **Post-hoc `A×C` contrast vs. `ΔKL_K4` (distinct scales, no mechanistic claim):** across the `6` contrasts selected after inspecting outcomes (Table 2B; `G_kv ⊂ G_kv+hyb` overlap), `DiD(A×C) = ΔS_KIVI4@NF4 − ΔS_KIVI4@native` is negative in `10/10` `G_kv` lineages (mean `−0.014851` nats; Yates `int_A×C = −0.007425`, `p_t = 0.005308`, `p_H7(t) = 0.037159`, exact two-sided `p_flip = 0.001953`, `p_H7(flip) = 0.013672`) and `12/13` `G_kv+hyb` lineages (mean `−0.012628`, `p_flip = 0.001709`, selected `p_Holm6 = 0.010254`). On full-vocab `KL_full` (a different scale), `ΔKL_KIVI4 = KL_KIVI4@NF4 − KL_KIVI4@native` is `+0.001148` nats (`8/10` positive, `p_flip = 0.041016`, **`p_H7(flip) = 0.246094`, NOT Holm-significant in Yates**) on `G_kv` and `+0.001238` (`10/13` positive, `p_flip = 0.017334`) on `G_kv+hyb`. (ii) **Joint axis reversal & bit-width (`17` attention-bearing models):** jointly reversing `KIVI`'s axis (`K` per-token, `V` per-channel) lowers mean `V` relative Frobenius error by `1.88×` (`0.0854 → 0.0455`) while raising mean `K` error by `3.58×` (`0.0273 → 0.0977`), inflating `KL_full` by median **`6.19×` (`short_lag`, `[1.26×, 376.61×]`) / `6.21×` (`long_lag`, `[1.67×, 598.65×]`)** — peaking at **`296.04×` / `598.65×` (`6.6169` nats long, `Qwen2.5-1.5B-Instruct`)**, `376.61×` / `584.22×` (`Qwen2.5-1.5B`), and `137.11×` / `140.36×` (`pythia-2.8b`; `10/10` `G_kv` lineages worse, `p_flip = 0.001953`, median gap `+0.04067` nats vs. outlier-dominated mean `+0.40725`). `KIVI-INT2` inflates `KL_full` (`short_lag`) by median `27.53×` (`native`, max `0.6255` nats on `LFM2-1.2B`; long max `0.5338` on `gemma-3-1b-pt`†) / `28.67×` (`NF4`, `[18.44×, 47.56×]`).

**Floor caveat & `LOFO-CV` / Conformal summary:** On the raw `Query: Key ->` prompt, `16/19` models select an argmax token in `V_other` on `≥32/64` (`≥50%`) queries (`0/19` reach `70%` top-1 updated accuracy; max `26/64 = 40.625%`), and **model-level** (`n = 13`) `G_kv` mean `V_other` probability mass is `0.7799` (`0.7629` under `INT2`); thus exploratory `INT2` short-lag `k_u/64` deltas (`+4.51 pp`, `7p/2n/1t`) are not interpreted as compression gains. `LOFO-CV` (`λ = 0.01`, ordinary `n_fit = 9 / 12`) rejected **`0/12`** baseline comparisons in each of `3` separate suites (`6` baselines × `2` targets per suite, descriptive). Inner nested split-conformal at `α = 0.20` (`80%` nominal target — *not* an established distribution-free guarantee under purposive heterogeneous lineage selection; `n_cal = 5`, `rank = 5 = n_cal`, max residual) yielded **`8/10, 8/10`** (`G_kv`, native `K/V` error), **`8/10, 7/10`** (`G_kv`, `cal` subspace `KL`), and **`11/13, 11/13`** (`G_kv+hyb`, native `K/V` error); given negative `Q²` and non-independent LOFO folds, these counts are descriptive, *not* validation of predictive utility. `α = 0.10` (`rank = 6 > 5`) is flagged `is_vacuous = True`.

---

## 1. Pre-Registration, Protocol & Class I Invariants

Preprint #12 was unanimously selected (`9/9`, `VOTE: B`) by a 9-model multi-vendor Design Consilium (`results/sprint3_live/omri_paper12_design_consilium.json`, `SHA-256: 25dbf9b5500d6568866d3c0236e4c675f7801156deffe59bd041dd811f38e565`). The design enforces:

1. **Two-Stage Execution & Exact KIVI Flush Invariant (`verify_kivi_fact_flush_invariant`):**  
   Each item executes `prefill(prefix_ids, use_cache=True) → VerifiedSnapshot (deep copy) → QDQ(K, V on [0, t_quant)) → forward(suffix_ids, cache_position)`. Because streaming `KIVI (g=32, r=32)` retains `r_keep = r + ((T_p − r) mod g) ≤ 63` unquantized tail tokens, every prefix appends neutral filler (`Log: ok. ok. ...`, avoiding double-newline BPE merges), yielding `prefix_len ∈ [120, 124]` (`short_lag`) and `[248, 252]` (`long_lag`) tokens with **`0` within-model length spread (`min == max` on `19/19` models)** and **`min_margin_to_residual_tokens ≥ 39`**. Every fact value token lies strictly inside `[0, t_quant)` (`all_swa_resident_and_flushed_global = true`), including `unsloth/gemma-3-1b-pt`† (`sliding_window=512`, `22` sliding + `4` full attention layers, native `FP32`).

2. **Symmetric Two-Record `Hamming == 1`, `dL == 0` Selector Pairs:**  
   Each prefix binds two keys with swapped value roles (`State A: v0; State B: v1; Update A: v1; Update B: v0`, counterbalanced `AB`/`BA`). Both queries share the *exact same quantized prefix KV cache* and differ only at the single-token query selector (`Query: A ->` vs `Query: B ->`), satisfying `dL == 0`, `Hamming == 1`, and exact `Counter` multiset equality outside the patched position (`1,216/1,216` eval pairs audited on all `19` real tokenizers, `SHA-256: 43c0d52b944db8dc3175c3f0ec81627f928a0a51618d0f8af10312c75d980dbd`).

3. **Theorem 1 (Exact `FP64` Disjoint Subspace `KL` Chain Rule):**  
   For strictly disjoint single-token subspaces `V = V_updated ⊔ V_stale ⊔ V_other` (zero top-k truncation, zero ε-smoothing), `decompose_kv_fracture_subspace_kl` enforces:
   $$D_{\mathrm{KL}}(P \Vert Q) = D_{\mathrm{KL}}(\pi_P \Vert \pi_Q) + \sum_{g \in \{\text{upd}, \text{stale}, \text{o}\}} \pi_P(g)\, D_{\mathrm{KL}}\!\left(P(\cdot\mid g)\,\Vert\,Q(\cdot\mid g)\right)$$
   Observed global maximum absolute residual across `24,332` evaluations: **`7.105e-15` nats** (`≤ 10⁻¹³`).

4. **Stratified, Nested Pooling Architecture:**  
   `G_kv = 10` lineages (`13` models, pure KV Transformers); `G_hyb = 3` lineages (`4` models: **hybrid SSM / convolution + attention** — `granite-4.0-h-{350m,1b}` `4/32, 4/40` SSM+attn, `Zamba2-1.2B` `6/38` SSM+attn, and `LFM2-1.2B` `6/16` conv+attn; confirmatory KV quantization touches attention K/V layers *only*); `G_kv+hyb = 13` lineages (`17` attention-bearing models, *shares* all `10` pure-KV lineages with `G_kv`); `G_0kv = 2` (`mamba2-1.3b-hf` `48` selective SSM layers, `rwkv7-world-1.5B` `24` DPLR layers — exact `0.0`-drift KV no-op gates, never pooled into KV-effect denominators). `qwen25` and `qwen3` are separated as distinct pretraining/architecture generations (distinct QK-norm/tokenizer configs); Section 9 reports a merged-Qwen sensitivity check (`G_kv = 9`, `G_kv+hyb = 12`). Table 5 gives the complete `19 → 15` crosswalk.

5. **Simulated Packed Bytes vs. Fake-`QDQ` Allocation ("Exact KIVI" Scope):**  
   Here "exact `KIVI` (`g=32, r=32`)" denotes our implemented two-stage `QDQ`/flush convention (per-channel asymmetric `K`, per-token asymmetric `V`, residual tail `r_keep`), *not* bit-for-bit kernel parity with an external streaming Triton/CUDA implementation. GPU probes execute fake-quantize-dequantize (`QDQ`) in native dtype (`FP16` on `18/19`, `FP32` on `gemma-3-1b-pt`†) to isolate numerical error. Exact packed `KIVI (g=32, r=32)` memory formulas (`compute_kivi_exact_byte_budget`, `H_kv=4, D=128`, including `FP16` scale/ZP metadata and rolling residual `r_keep`):
   - `T = 121` (`t_quant=64, r_keep=57`): `INT8 = 12.2975` b/e (`23.14%` saved), `INT4 = 10.1818` b/e (`36.36%` saved), `INT2 = 9.1240` b/e (`42.98%` saved).
   - `T = 249` (`t_quant=192, r_keep=57`): `INT4 = 7.5181` b/e (`53.01%` saved), `INT2 = 5.9759` b/e (`62.65%` saved).
   - `T = 1024` (`t_quant=992, r_keep=32`, asymptotic reference): `INT4 = 5.3438` b/e (`66.60%` saved).

6. **Statistical Test Definitions (Magnitude-Weighted Sign-Flip ≠ Binomial Sign Test):**  
   - **Confirmatory `Holm(6)` (Table 2A):** exact paired **magnitude-weighted sign-flip permutation test** (NOT the unweighted binomial sign test $\sum \binom{G}{k}/2^G$!) enumerating all `2^G` sign assignments $(\pm 1)^G \odot d$ on lineage-averaged differences (`one-sided positive`, `H1: mean > 0`), Holm-adjusted across `m = 6`. Exact finite-sample validity requires the **symmetry/randomization null** (joint invariance of the difference vector under independent lineage sign reversals under `H0`), which is stronger than a mere zero-mean null; independent model-lineage selection is not randomized, so shared ancestry may weaken sign invariance.  
   - **Yates `2³` ANOVA (Table 3, exploratory):** `SD` is the sample standard deviation (`ddof = 1`) across the `G_kv = 10` lineage-level effect values; `95% CI = mean ± t_9 · SD / √10` (`t_9 = 2.262157`, *nominal pointwise Student interval* — exact finite-sample coverage requires normal i.i.d. lineage effects); `SS%` is the share of the sum of squared *family-mean Yates effect magnitudes* `Σ_e E_e²` (not total model-level variance). Both **2-sided `Student-t` `p_t (2s)` / `p_H7(t)`** (matching `omri.instruments.factorial_anova`) AND **2-sided exact magnitude-weighted sign-flip `p_flip (2s)` / `p_H7(flip)`** (computed from unrounded family arrays) are shown side-by-side.  
   - **Rounding disclosure & pre-registration boundary:** The `VOTE: B` hypothesis family and stratification were chosen by the Design Consilium prior to GPU runs; supplementary sensitivity analyses (Table 2B, Merged-Qwen, `λ = 100`) are documented retrospectively. All means/SDs/DiDs are computed in `FP64` and displayed rounded to `6` decimals; thus `2 × (−0.007425) = −0.014850` differs by `1e-6` from unrounded `2 × (−0.0074255) = −0.014851`. Displayed ratios (e.g., `296.04×` from unrounded `3.555795 / 0.012011 = 296.0449×` vs. rounded `3.5558 / 0.01201 = 296.07×`) use unrounded `FP64` numerators and denominators.

---

## 2. Verification Invariants & Hardware Ledger

| Global Invariant | Observed Value | Requirement | Status |
| :--- | :---: | :---: | :---: |
| Completed Models / Total Disjoint Lineages | `19` models / `G = 15` (`G_kv=10, G_hyb=3, G_0kv=2`) | `G ≥ 15` lineages | PASS |
| Total Deterministic Forward Evals (`Tesla T4`) | `24,332` (`17×1,382 + 324 + 514`) | `0` sampling | PASS |
| `max \|dL\|` Item-Pair Token Length Diff | `0` | `== 0` | PASS |
| `max` Subspace `KL` Chain-Rule Error (`FP64`) | `7.105e-15` nats | `≤ 1e-13` | PASS |
| `max` Weight-Restore Abs Drift (`NF4 g=64`) | `0.0` | `== 0.0` | PASS |
| `max` KV No-Op Diff on `G_0kv=2` | `0.0` | `== 0.0` | PASS |
| Cache-Mutation Aliasing Hashes Preserved | `True` (`19/19`) | `True` | PASS |
| All Facts Flushed & SWA-Resident | `True` (`19/19`) | `True` | PASS |
| Max Two-Stage vs. Monolithic Logit Diff (`Split Diff`)* | `0.0625` (`granite-4.0-h-350m`, FP16; `gemma-3`† FP32 `4.2e-05`) | `< 0.1` FP16 | PASS |

*\*`Split Diff` is the single-item max `|z_split − z_mono|` across each model's full output vocabulary. Both `kvfp16` and `kivi*` arms execute the matched two-stage path (eliminating a systematic single-vs-two-stage implementation offset), though nonlinear quantization-dependent floating-point rounding differences between arms remain theoretically possible; no cross-dtype replication was run on the `18` `FP16` models.*

---

## 3. Table 1A — Short-Lag Per-Model Empirical Ledger (`prefix ∈ [120,124]`, `64` Queries / Model)

> Exact integer argmax counts `k_u/k_s/k_o` (`updated` / `stale` / `other`; `k_other_value = 0` on all `19 × 20` cells means no value token from the *other* candidate key pool ever won argmax; `k_u + k_s + k_o = 64`). `†` = native `FP32` weights (`gemma-3-1b-pt`; remaining `18/19` ran in `FP16`). `WA` = wrong-axis `4`-bit (`K` per-token / `V` per-channel). `Split Diff` = item-0 max `|z_split − z_mono|` (native dtype, rounded to `4` decimals; `gemma-3-1b-pt`† raw value `4.2e-05`).

| # | Model | Lineage | Str. | Attn/L | GQA | `k_u/k_s/k_o` | `KL` `INT8` | `KL` `KIVI4` | `KL` `INT2` (`×K4`) | `KL` `WA` (`×K4`) | `Split Diff` |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `Qwen/Qwen2.5-1.5B` | `qwen25` | KV | `28/28` | 6.0 | 13/6/45 | 0.00005 | 0.00746 | 0.2054 (27.53×) | 2.8099 (376.61×) | 0.0195 |
| 2 | `Qwen/Qwen2.5-1.5B-Instruct` | `qwen25` | KV | `28/28` | 6.0 | 26/22/16 | 0.00008 | 0.01201 | 0.3120 (25.98×) | 3.5558 (296.04×) | 0.0391 |
| 3 | `Qwen/Qwen2.5-3B` | `qwen25` | KV | `36/36` | 8.0 | 13/14/37 | 0.00004 | 0.00728 | 0.2342 (32.15×) | 0.0973 (13.36×) | 0.0178 |
| 4 | `Qwen/Qwen3-0.6B-Base` | `qwen3` | KV | `28/28` | 2.0 | 6/2/56 | 0.00005 | 0.00994 | 0.3548 (35.69×) | 0.2395 (24.09×) | 0.0312 |
| 5 | `Qwen/Qwen3-0.6B` | `qwen3` | KV | `28/28` | 2.0 | 2/13/49 | 0.00007 | 0.01846 | 0.4643 (25.15×) | 0.4245 (23.00×) | 0.0391 |
| 6 | `HuggingFaceTB/SmolLM2-1.7B` | `smollm2` | KV | `24/24` | 1.0 | 2/2/60 | 0.00004 | 0.00821 | 0.2487 (30.30×) | 0.0508 (6.19×) | 0.0273 |
| 7 | `unsloth/Llama-3.2-3B` | `llama32` | KV | `28/28` | 3.0 | 10/7/47 | 0.00003 | 0.00487 | 0.1410 (28.97×) | 0.0412 (8.46×) | 0.0117 |
| 8 | `unsloth/gemma-3-1b-pt†` | `gemma3_swa` | KV | `26/26` | 4.0 | 16/11/37 | 0.00006 | 0.00895 | 0.2818 (31.48×) | 0.0396 (4.42×) | 0.0000 |
| 9 | `ibm-granite/granite-4.0-h-350m` | `granite4_hybrid` | Hyb | `4/32` | 3.0 | 11/4/49 | 0.00008 | 0.01192 | 0.2377 (19.93×) | 0.0534 (4.48×) | 0.0625 |
| 10 | `ibm-granite/granite-4.0-h-1b` | `granite4_hybrid` | Hyb | `4/40` | 3.0 | 11/5/48 | 0.00013 | 0.01233 | 0.2915 (23.65×) | 0.0285 (2.31×) | 0.0469 |
| 11 | `AntonV/mamba2-1.3b-hf` | `mamba2_ssm` | 0-KV | `0/48` | 0.0 | 8/11/45 | 0.00000 | 0.00000 | 0.0000 (—) | 0.0000 (—) | 0.0469 |
| 12 | `BlinkDL/rwkv7-world-1.5B` | `rwkv7_dplr` | 0-KV | `0/24` | 0.0 | 1/2/61 | 0.00000 | 0.00000 | 0.0000 (—) | 0.0000 (—) | 0.0312 |
| 13 | `allenai/OLMo-2-0425-1B` | `olmo2` | KV | `16/16` | 1.0 | 1/0/63 | 0.00003 | 0.00675 | 0.1715 (25.42×) | 0.0460 (6.82×) | 0.0234 |
| 14 | `microsoft/Phi-4-mini-instruct` | `phi4_longrope` | KV | `32/32` | 3.0 | 12/6/46 | 0.00008 | 0.00659 | 0.1609 (24.41×) | 0.0331 (5.03×) | 0.0312 |
| 15 | `tiiuae/Falcon3-3B-Base` | `falcon3` | KV | `22/22` | 3.0 | 10/5/49 | 0.00002 | 0.00324 | 0.0928 (28.60×) | 0.0091 (2.81×) | 0.0156 |
| 16 | `EleutherAI/pythia-2.8b` | `pythia` | KV | `32/32` | 1.0 | 19/16/29 | 0.00009 | 0.00351 | 0.1106 (31.48×) | 0.4819 (137.11×) | 0.0469 |
| 17 | `stabilityai/stablelm-2-1_6b` | `stablelm2` | KV | `24/24` | 1.0 | 10/12/42 | 0.00003 | 0.00634 | 0.1613 (25.46×) | 0.0385 (6.07×) | 0.0234 |
| 18 | `Zyphra/Zamba2-1.2B` | `zamba2_hybrid` | Hyb | `6/38` | 1.0 | 26/20/18 | 0.00002 | 0.00190 | 0.0444 (23.34×) | 0.0062 (3.27×) | 0.0195 |
| 19 | `LiquidAI/LFM2-1.2B` | `lfm2_hybrid` | Hyb | `6/16` | 4.0 | 0/1/63 | 0.00011 | 0.01996 | 0.6255 (31.33×) | 0.0253 (1.26×) | 0.0352 |

### Table 1B — Long-Lag `KL`, Across-Lag `A×C` / `ΔKL_K4`, Floor Diagnostics & `K/V` Frobenius Errors

> `AxC DiD_S` and `ΔKL_K4 = KL_KIVI4@NF4 − KL_KIVI4@native` average equally across `short_lag` and `long_lag` (model-level values; Table 5 shows exact lineage-level averages). `unres_other%` = `100 × k_o / 64` at `short_lag` (argmax frequency, *distinct* from `mass_other` probability mass). `K` / `V` errors = mean relative Frobenius `QDQ` error (`KIVI4 / WA`) across attention layers (`N/A` on `G_0kv` models, which possess zero attention KV caches). Hybrid (`G_hyb = 3`) and `0-KV` (`G_0kv = 2`) rows are descriptive only — do *not* interpret small-`n` cells inferentially.

| # | Model | `KL` `KIVI4` (L) | `KL` `INT2` (L) | `KL` `WA` (L, `×K4`) | `AxC DiD_S` | `ΔKL_K4` | `unres_other%` | `mass_other` (`native→INT2`) | `K` err (`K4/WA`) | `V` err (`K4/WA`) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `Qwen/Qwen2.5-1.5B` | 0.00835 | 0.2140 | 4.8794 (584.22×) | -0.02649 | +0.00147 | 70.3% | 0.7369 → 0.6788 | 0.0279/0.0960 | 0.0862/0.0438 |
| 2 | `Qwen/Qwen2.5-1.5B-Instruct` | 0.01105 | 0.2975 | 6.6169 (598.65×) | -0.00140 | +0.00127 | 25.0% | 0.5775 → 0.5528 | 0.0281/0.0960 | 0.0859/0.0440 |
| 3 | `Qwen/Qwen2.5-3B` | 0.00716 | 0.2652 | 0.2582 (36.03×) | +0.01257 | +0.00120 | 57.8% | 0.7550 → 0.7767 | 0.0302/0.0956 | 0.0858/0.0450 |
| 4 | `Qwen/Qwen3-0.6B-Base` | 0.00984 | 0.2117 | 0.2227 (22.62×) | -0.03039 | +0.00208 | 87.5% | 0.8715 → 0.8112 | 0.0247/0.1071 | 0.0856/0.0487 |
| 5 | `Qwen/Qwen3-0.6B` | 0.02084 | 0.4747 | 0.5431 (26.07×) | +0.02753 | -0.00364 | 76.6% | 0.8430 → 0.7542 | 0.0255/0.1069 | 0.0851/0.0488 |
| 6 | `HuggingFaceTB/SmolLM2-1.7B` | 0.00756 | 0.1908 | 0.0519 (6.87×) | -0.01857 | +0.00555 | 93.8% | 0.9197 → 0.8696 | 0.0277/0.1053 | 0.0831/0.0441 |
| 7 | `unsloth/Llama-3.2-3B` | 0.00616 | 0.1453 | 0.0450 (7.31×) | -0.01807 | +0.00072 | 73.4% | 0.8270 → 0.8470 | 0.0328/0.0960 | 0.0849/0.0491 |
| 8 | `unsloth/gemma-3-1b-pt†` | 0.02704 | 0.5338 | 0.0777 (2.87×) | -0.04673 | +0.00176 | 57.8% | 0.6403 → 0.6263 | 0.0321/0.0984 | 0.0887/0.0438 |
| 9 | `ibm-granite/granite-4.0-h-350m` | 0.01529 | 0.2845 | 0.0558 (3.65×) | -0.02722 | +0.00217 | 76.6% | 0.7934 → 0.6713 | 0.0173/0.0890 | 0.0853/0.0375 |
| 10 | `ibm-granite/granite-4.0-h-1b` | 0.01017 | 0.2963 | 0.0329 (3.24×) | -0.01123 | -0.00035 | 75.0% | 0.7075 → 0.6066 | 0.0212/0.1018 | 0.0861/0.0435 |
| 11 | `AntonV/mamba2-1.3b-hf` | 0.00000 | 0.0000 | 0.0000 (—) | +0.00000 | +0.00000 | 70.3% | 0.8145 → 0.8145 | N/A | N/A |
| 12 | `BlinkDL/rwkv7-world-1.5B` | 0.00000 | 0.0000 | 0.0000 (—) | +0.00000 | +0.00000 | 95.3% | 0.9026 → 0.9026 | N/A | N/A |
| 13 | `allenai/OLMo-2-0425-1B` | 0.00808 | 0.2103 | 0.0502 (6.21×) | -0.00625 | -0.00074 | 98.4% | 0.8952 → 0.8701 | 0.0360/0.1003 | 0.0850/0.0620 |
| 14 | `microsoft/Phi-4-mini-instruct` | 0.00658 | 0.2124 | 0.0310 (4.71×) | -0.00513 | +0.00197 | 71.9% | 0.6445 → 0.6870 | 0.0328/0.0978 | 0.0809/0.0439 |
| 15 | `tiiuae/Falcon3-3B-Base` | 0.00356 | 0.0944 | 0.0080 (2.25×) | -0.01587 | +0.00084 | 76.6% | 0.8019 → 0.7612 | 0.0293/0.0911 | 0.0847/0.0466 |
| 16 | `EleutherAI/pythia-2.8b` | 0.00349 | 0.1293 | 0.4893 (140.36×) | -0.01685 | +0.00016 | 45.3% | 0.7823 → 0.8598 | 0.0141/0.0939 | 0.0968/0.0417 |
| 17 | `stabilityai/stablelm-2-1_6b` | 0.00447 | 0.1873 | 0.0270 (6.04×) | -0.01451 | +0.00068 | 65.6% | 0.8437 → 0.8235 | 0.0250/0.0969 | 0.0834/0.0457 |
| 18 | `Zyphra/Zamba2-1.2B` | 0.00203 | 0.0441 | 0.0057 (2.80×) | +0.00604 | -0.00042 | 28.1% | 0.8088 → 0.8175 | 0.0257/0.1028 | 0.0805/0.0390 |
| 19 | `LiquidAI/LFM2-1.2B` | 0.00853 | 0.4974 | 0.0142 (1.67×) | -0.00247 | +0.00413 | 98.4% | 0.9867 → 0.9745 | 0.0328/0.0866 | 0.0845/0.0461 |

*(Argmax vs. Probability-Mass Audit — **model-level** counts; inferential strata in Tables 2–5 collapse to `G_kv = 10` lineages: `16/19` models have `k_o ≥ 32/64` (`≥50%`; exceptions: `Qwen2.5-1.5B-Instruct` `16/64`, `pythia-2.8b` `29/64`, `Zamba2-1.2B` `18/64`). Across `13` `G_kv` models (`qwen25 × 3`, `qwen3 × 2`), `8/13` exceed `70%` `k_o`, and argmax `k_o` sums to `576/832` (`69.23%`), whereas model-level mean `mass_other` probability mass is `0.7799` (`native`) → `0.7629` (`INT2`). `0/19` models reach `70%` top-1 updated accuracy; max `k_u/64` is `26/64 = 40.625%`.)*

---

## 4. Table 2A — Internally Pre-Specified Confirmatory `Holm(6)` (1-Sided Positive Sign-Flip Permutation)

| Hypothesis (`m = 6` Confirmatory Family) | `n_neg/n_pos/n_tie` | Mean (nats) | Raw `p` (1-s +) | `p_Holm6` | Reject? |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `G_kv:H1_A_INT4_increases_S_stale` | 4n/6p/0t | -0.000474 | 0.537109 | 1.000000 | False |
| `G_kv:H2_AxB_long_lag_amplifies_INT4_DiD` | 6n/4p/0t | +0.000309 | 0.466797 | 1.000000 | False |
| `G_kv:H3_AxC_NF4_amplifies_INT4_DiD` | 10n/0p/0t | -0.014851 | 1.000000 | 1.000000 | False |
| `G_kv+hyb:H1_A_INT4_increases_S_stale` | 6n/7p/0t | +0.000123 | 0.488037 | 1.000000 | False |
| `G_kv+hyb:H2_AxB_long_lag_amplifies_INT4_DiD` | 6n/7p/0t | +0.000551 | 0.417480 | 1.000000 | False |
| `G_kv+hyb:H3_AxC_NF4_amplifies_INT4_DiD` | 12n/1p/0t | -0.012628 | 0.999268 | 1.000000 | False |

*(Exact magnitude-weighted `2^G` sign-flip counts verifying Table 2A: `G_kv:H1` = `550/1024` = `0.537109`; `G_kv+hyb:H1` = `3998/8192` = `0.488037` — unweighted binomial sign counts do NOT apply! Simple effects underlying `H1` and `H3` on `G_kv=10` — directly verifiable from Table 5: `ΔS_KIVI4@native` mean `+0.006951` nats (`4n/6p/0t`); `ΔS_KIVI4@NF4` mean `-0.007900` nats (`5n/5p/0t`); `H1 = (mean_native + mean_NF4)/2 = −0.000474`; `DiD(A×C) = mean_NF4 − mean_native = −0.014851`.)*

### Table 2B — Separately Walled-Off `POST-HOC / EXPLORATORY` Two-Sided `Holm(6)`

> **WARNING (Non-Confirmatory — No FWER Guarantee):** Holm-adjusted values are **descriptive adjustments over the six reported contrasts. Because selection followed outcome inspection, no formal post-selection FWER guarantee is claimed.** Moreover, `G_kv ⊂ G_kv+hyb` overlap on `10` lineages and `4` rows share the monotonicity cap `0.010254` (exact magnitude-weighted two-sided sign-flip `G_kv+hyb:AxC` has **`14/8192` = `0.001709`**, i.e. `7` lower-tail + `7` upper-tail extreme flips, *not* binomial `28/8192`; `6 × 14/8192 = 0.010254` lifts `G_kv` `5 × 2/1024 = 0.009766` up to `0.010254`; `0.017334 × 2 = 0.034668`; last-ranked `0.041016`). Never cite these `4` rows as independent confirmations.

| Exploratory Contrast (2-Sided Magnitude-Weighted Sign-Flip) | `n_neg/n_pos/n_tie` | Mean (nats) | Raw `p` (2-s) | `p_Holm6` (post-hoc) | Status |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `G_kv:AxC_S_DiD_two_sided` | 10n/0p/0t | -0.014851 | 0.00195312 | 0.010254 | descriptive-only |
| `G_kv+hyb:AxC_S_DiD_two_sided` | 12n/1p/0t | -0.012628 | 0.00170898 | 0.010254 | descriptive-only |
| `G_kv:dKL_KIVI4_NF4_minus_FP16` | 2n/8p/0t | +0.001148 | 0.0410156 | 0.041016 | descriptive-only |
| `G_kv+hyb:dKL_KIVI4_NF4_minus_FP16` | 3n/10p/0t | +0.001238 | 0.017334 | 0.034668 | descriptive-only |
| `G_kv:KL_wrong_axis_minus_KIVI4` | 0n/10p/0t | +0.407252 (med `+0.04067`) | 0.00195312 | 0.010254 | descriptive-only |
| `G_kv:KL_KIVI2_minus_KIVI4` | 0n/10p/0t | +0.208588 | 0.00195312 | 0.010254 | descriptive-only |

**Summary of exploratory axis & bit-width findings (`17` attention-bearing models):**  
`KIVI-INT2` inflates `KL_full` (`short_lag`) by median **`27.53×`** (`[19.93×, 35.69×]`, `native`; **`28.67×`**, `[18.44×, 47.56×]` at `NF4`, see Table 6), peaking at `0.6255` nats (`short_lag`, `LiquidAI/LFM2-1.2B`, `6/16` attn) and `0.5338` (`long_lag`, `gemma-3-1b-pt`†). At identical `4`-bit budgets, jointly reversing `KIVI`'s axis (`K` per-token, `V` per-channel) produces **`1.88×` lower** mean `V` relative Frobenius error (`0.0854 → 0.0455`) and **`3.58×` higher** mean `K` relative Frobenius error (`0.0273 → 0.0977`), inflating `KL_full` by median **`6.19×`** (`short_lag`, `[1.26×, 376.61×]`) / **`6.21×`** (`long_lag`, `[1.67×, 598.65×]`), peaking at **`296.04×` / `598.65×` (`Qwen2.5-1.5B-Instruct`, `6.6169` nats long)**, `376.61×` / `584.22×` (`Qwen2.5-1.5B`), and `137.11×` / `140.36×` (`pythia-2.8b`). Note that arithmetic mean gap `KL_WA − KL_K4` on `G_kv` (**`+0.40725` nats**) is outlier-dominated (`qwen25` contributes `3.02736`, `74.3%` of the total sum); the **`G_kv` median gap is `+0.04067` nats** (ratios vs. absolute gaps summarize distinct quantities). Because both axes flip jointly, isolated single-axis ablations are required to separate `K`-only from `V`-only effects.

---

## 5. Table 3 — `EXPLORATORY` Orthogonal `2³` Yates Cube (`G_kv = 10` Pure KV Lineages)

> **All Table 3 rows are exploratory.** `SD` = sample SD (`ddof=1`); `95% t_9 CI = mean ± t_9 · SD / √10` (`t_9 = 2.262157`, *nominal pointwise Student interval*, exact finite-sample coverage requires normal i.i.d. lineage effects; not multiplicity-adjusted). `SS%` = share of `Σ_e E_e²` (squared family-mean Yates effects; high `SS%` on an effect whose CI spans zero describes family means only). Both `p_t (2s)` and exact magnitude-weighted `p_flip (2s)` are **two-sided**. Exact sign-flip validity assumes **joint invariance under independent lineage sign reversals** under `H0`. **`*KL_full_vs_ref` structural degeneracy:** Because all four native-`KV` cells (`A=0`) satisfy `KL ≡ 0` identically, (a) `main_A` compares strictly non-negative `KL(P_ref ‖ P_KIVI4) > 0` against zero (confirming nonzero perturbation, not excess error!), and (b) `main_B ≡ int_A×B`, `main_C ≡ int_A×C` (`= 0.5 × ΔKL_K4`), and `int_B×C ≡ int_A×B×C`, leaving only **`4` distinct tests** (`p_H4(flip)`). Full `8-cell × 10-lineage` observations (`B`, `AB`, `BC`, `ABC`) reside in `omri_paper12_kv_fracture_empirical.json`.

| Response | Yates Effect | Mean | `SD` | `95% t_9 CI` (nominal pt.) | Neg/10 | `SS%` | `p_t` (2s) | `p_H7(t)` | `p_flip` (2s) | `p_H7(flip)` | `p_H4(flip)` |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `stale_dominance_S` | Main A (KIVI4 − Native) | -0.000474 | 0.016434 | [-0.012231, +0.011282] | 4/10 | 0.00% | 0.929267 | 1.000000 | 0.927734 | 1.000000 | — |
| `stale_dominance_S` | Main B (Long − Short Lag) | +0.064151 | 0.176062 | [-0.061795, +0.190098] | 4/10 | 85.58% | 0.278910 | 1.000000 | 0.248047 | 0.992188 | — |
| `stale_dominance_S` | Main C (NF4 − Native W) | -0.018686 | 0.095338 | [-0.086886, +0.049515] | 5/10 | 7.26% | 0.550768 | 1.000000 | 0.546875 | 1.000000 | — |
| `stale_dominance_S` | Int A × B | +0.000155 | 0.007430 | [-0.005160, +0.005470] | 6/10 | 0.00% | 0.948940 | 1.000000 | 0.933594 | 1.000000 | — |
| `stale_dominance_S` | Int A × C | -0.007425 | 0.006431 | [-0.012026, -0.002825] | 10/10 | 1.15% | 0.005308 | 0.037159 | 0.001953 | 0.013672 | — |
| `stale_dominance_S` | Int B × C | +0.016787 | 0.020692 | [+0.001986, +0.031589] | 2/10 | 5.86% | 0.030406 | 0.182439 | 0.029297 | 0.175781 | — |
| `stale_dominance_S` | Int A × B × C | -0.002692 | 0.006295 | [-0.007195, +0.001811] | 9/10 | 0.15% | 0.209224 | 1.000000 | 0.195312 | 0.976562 | — |
| `KL_full_vs_ref*` | Main A (KIVI4 − Native) | +0.008709 | 0.004844 | [+0.005244, +0.012174] | 0/10 | 97.89% | 0.000300 | 0.002098 | 0.001953 | 0.013672 | 0.007812 |
| `KL_full_vs_ref*` | Main B (Long − Short Lag) | +0.000420 | 0.001142 | [-0.000397, +0.001237] | 4/10 | 0.23% | 0.274883 | 1.000000 | 0.253906 | 1.000000 | 0.507812 |
| `KL_full_vs_ref*` | Main C (NF4 − Native W) | +0.000574 | 0.000901 | [-0.000071, +0.001218] | 2/10 | 0.42% | 0.074778 | 0.448665 | 0.041016 | 0.246094 | 0.123047 |
| `KL_full_vs_ref*` | Int A × B | +0.000420 | 0.001142 | [-0.000397, +0.001237] | 4/10 | 0.23% | 0.274883 | 1.000000 | 0.253906 | 1.000000 | dup. |
| `KL_full_vs_ref*` | Int A × C | +0.000574 | 0.000901 | [-0.000071, +0.001218] | 2/10 | 0.42% | 0.074778 | 0.448665 | 0.041016 | 0.246094 | dup. |
| `KL_full_vs_ref*` | Int B × C | -0.000557 | 0.001784 | [-0.001834, +0.000719] | 5/10 | 0.40% | 0.349024 | 1.000000 | 0.451172 | 1.000000 | 0.507812 |
| `KL_full_vs_ref*` | Int A × B × C | -0.000557 | 0.001784 | [-0.001834, +0.000719] | 5/10 | 0.40% | 0.349024 | 1.000000 | 0.451172 | 1.000000 | dup. |

---

## 6. Table 4 — Family-Held-Out `LOFO-CV` (`λ = 0.01`) & True Nested Split-Conformal (`α = 0.20`)

> **Exact design (`3` separate suites, NOT one `36`-test family):** Each suite evaluates `6` baselines (`B0`–`B5`, all columns show **ordinary LOFO `Q²_OOF`**, identical across the first two `G_kv` suites because baselines exclude challenger features!) × `2` targets (`ΔS_INT4`, `DiD_AxC`) = **`12` paired lineage-level MAE comparisons per suite** (`Joint Holm(12)` computed *within each suite*, explaining distinct `min p_H12` values `0.8203 / 0.1172 / 1.0000`). **Because overlapping training folds induce dependence across held-out losses, all `Joint Holm(12)` values are descriptive only.** **Baselines:** `B0` = intercept-only training mean (`Q² ≡ 0.0000`); `B1` = `log(params)`; `B2` = `GQA ratio`; `B3` = native margin `S`; `B4` = `native` calibration **selector-patch** `KL(P_A ‖ P_B)` (contrasting selector A vs. B logits on native weights — distinct from Table 3's `A=0` reference `KL(P_ref ‖ P_ref) ≡ 0`); `B5` = calibration `KIVI-INT4` `KL_full`. **`cal KL_u/KL_s` feature definition (NOT singleton conditional KL `0`):** `target_block_kl_upd_nats = kl_within_w["upd"] + KL_Bernoulli(π_P(upd) ‖ π_Q(upd))` (and analogously for `stale`), which is strictly nonzero whenever `KIVI-INT4` shifts updated/stale probability mass. **Ordinary LOFO (`Q²_OOF`, `MAE`) vs. Nested Conformal (Coverage, `2·q̂`):** `Q²_OOF = 1 − Σ(y_i − ŷ_i)² / Σ(y_i − ȳ_{tr(i)})²` and `MAE` come from ordinary LOFO fits (`n_fit = 9` on `G_kv`, `n_fit = 12` on `G_kv+hyb`), with Ridge features standardized (`mu, sd`) strictly inside each training fold. Separately, nested split-conformal coverage and **mean** `2·q̂` widths use inner rotating splits (`rot = fi % (G−1)`: `n_fit_inner = 4` on `G_kv` or `7` on `G_kv+hyb`, `n_cal = 5`). At `α = 0.20`, `rank = ⌈6 × 0.80⌉ = 5 = n_cal` (the **maximum** calibration residual!); `80%` is a **nominal target, not an established distribution-free coverage guarantee** for purposively selected, architecturally heterogeneous lineages (exchangeability does not automatically hold). At `α = 0.10`, `rank = 6 > 5`, flagged `is_vacuous = True` (infinite bound) across all `3` suites. **Warning:** Negative `Q²` values (`−13.04`, `−2.65` reflect `λ = 0.01` overfitting variance on `n_fit = 9 / 12`; retrospective exploratory `λ = 100` on `G_kv`, `ΔS_INT4` yields `Q² = +0.0269 / MAE = 0.0120` for `native_kv_err` and `Q² = −0.0198 / MAE = 0.0127` for `cal_subspace_kl`), max-residual quantiles (`rank = n_cal`), and overlapping non-independent LOFO calibration folds mean **`8/10, 7/10, 11/13` must NOT be cited as validation of predictive utility or independent coverage trials.**

| Stratum & Challenger (`λ = 0.01`) | Target | Chal. `Q²` (`MAE`) | `B0 Q²` | `B1 Q²` | `B2 Q²` | `B3 Q²` | `B4 Q²` | `B5 Q²` | Cov. (`80%` nom.) | `2·q̂` | `Joint Holm(12)` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| G_kv (4-fit/5-cal), K/V QDQ err | `ΔS_INT4` | -1.2302 (0.0162) | +0.0000 | +0.1335 | -2.7378 | +0.0065 | -0.2171 | +0.1605 | 8/10 (80.0%) | 0.0803 | 0/12 (min `p_H12=0.8203`) |
| G_kv (4-fit/5-cal), K/V QDQ err | `DiD_AxC` | -0.3913 (0.0187) | +0.0000 | -0.5286 | -0.9010 | +0.2831 | -0.3764 | +0.1206 | 8/10 (80.0%) | 0.1676 | 0/12 (min `p_H12=0.8203`) |
| G_kv (4-fit/5-cal), cal KL_u/KL_s | `ΔS_INT4` | -2.6537 (0.0207) | +0.0000 | +0.1335 | -2.7378 | +0.0065 | -0.2171 | +0.1605 | 8/10 (80.0%) | 0.1936 | 0/12 (min `p_H12=0.1172`) |
| G_kv (4-fit/5-cal), cal KL_u/KL_s | `DiD_AxC` | -13.0436 (0.0352) | +0.0000 | -0.5286 | -0.9010 | +0.2831 | -0.3764 | +0.1206 | 7/10 (70.0%) | 0.1228 | 0/12 (min `p_H12=0.1172`) |
| G_kv+hyb (7-fit/5-cal), K/V QDQ err | `ΔS_INT4` | -0.9507 (0.0155) | +0.0000 | +0.2592 | -0.4438 | -0.2231 | -0.2082 | -0.9008 | 11/13 (84.6%) | 0.0727 | 0/12 (min `p_H12=1.0000`) |
| G_kv+hyb (7-fit/5-cal), K/V QDQ err | `DiD_AxC` | -0.5257 (0.0170) | +0.0000 | -0.1273 | -0.4995 | +0.3060 | -0.1914 | -0.0170 | 11/13 (84.6%) | 0.1077 | 0/12 (min `p_H12=1.0000`) |

---

## 7. Table 5 — Complete `G = 15` Lineage Crosswalk & Family-Level Contrasts

> Equal-weight within-lineage means (`short_lag` and `long_lag` averaged equally). This table enables exact hand-verification of **`H1`, `H3`, `ΔS@native`, `ΔS@NF4`, `ΔKL_K4`, `KL_WA−K4`, and `KL_K2−K4`** counts and means in Tables 2A/2B; exact `B`, `AB`, `BC`, and `ABC` Yates contrasts in Table 3 require the archived `8-cell × 10-lineage` cube inside `omri_paper12_kv_fracture_empirical.json`.

| Lineage ID | Stratum | `n` | Member Models | `ΔS_K4@native` | `ΔS_K4@NF4` | `AxC DiD_S` | `ΔKL_K4` | `KL_WA−K4` | `KL_K2−K4` |
| :--- | :-: | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `falcon3` | G_kv | 1 | `Falcon3-3B-Base` | -0.004151 | -0.020020 | -0.015869 | +0.000839 | +0.00515 | +0.09020 |
| `gemma3_swa` | G_kv | 1 | `gemma-3-1b-pt` | -0.004194 | -0.050923 | -0.046729 | +0.001764 | +0.04066 | +0.38983 |
| `granite4_hybrid` | G_hyb | 2 | `granite-4.0-h-350m, granite-4.0-h-1b` | +0.025268 | +0.006042 | -0.019226 | +0.000908 | +0.03023 | +0.26508 |
| `lfm2_hybrid` | G_hyb | 1 | `LFM2-1.2B` | -0.004011 | -0.006483 | -0.002472 | +0.004127 | +0.00550 | +0.54721 |
| `llama32` | G_kv | 1 | `Llama-3.2-3B` | -0.006470 | -0.024536 | -0.018066 | +0.000725 | +0.03759 | +0.13766 |
| `mamba2_ssm` | G_0kv | 1 | `mamba2-1.3b-hf` | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.00000 | +0.00000 |
| `olmo2` | G_kv | 1 | `OLMo-2-0425-1B` | +0.009736 | +0.003487 | -0.006249 | -0.000736 | +0.04068 | +0.18348 |
| `phi4_longrope` | G_kv | 1 | `Phi-4-mini-instruct` | -0.015625 | -0.020753 | -0.005128 | +0.001970 | +0.02548 | +0.18006 |
| `pythia` | G_kv | 1 | `pythia-2.8b` | +0.013184 | -0.003663 | -0.016846 | +0.000161 | +0.48211 | +0.11646 |
| `qwen25` | G_kv | 3 | `Qwen2.5-1.5B, Qwen2.5-1.5B-Instruct, Qwen2.5-3B` | +0.011129 | +0.006022 | -0.005107 | +0.001313 | +3.02736 | +0.24583 |
| `qwen3` | G_kv | 2 | `Qwen3-0.6B-Base, Qwen3-0.6B` | +0.017242 | +0.015808 | -0.001434 | -0.000784 | +0.34267 | +0.36160 |
| `rwkv7_dplr` | G_0kv | 1 | `rwkv7-world-1.5B` | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.00000 | +0.00000 |
| `smollm2` | G_kv | 1 | `SmolLM2-1.7B` | +0.029053 | +0.010483 | -0.018570 | +0.005549 | +0.04349 | +0.21187 |
| `stablelm2` | G_kv | 1 | `stablelm-2-1_6b` | +0.019607 | +0.005097 | -0.014511 | +0.000676 | +0.02732 | +0.16889 |
| `zamba2_hybrid` | G_hyb | 1 | `Zamba2-1.2B` | -0.007080 | -0.001038 | +0.006042 | -0.000415 | +0.00399 | +0.04225 |

---

## 8. Exploratory `RWKV-7` Recurrent `WKV` Matrix-State Quantization (Segregated from `G_kv`)

On pure `O(1)` `BlinkDL/rwkv7-world-1.5B` (`0/24` KV layers), the confirmatory KV arm is an exact `0.0`-drift no-op (`max_noop_kv_diff = 0.0`). Separately (never pooled into `G_kv` or Holm tests), per-row asymmetric fake-`QDQ` of the `WKV` `[B, H, 64, 64]` matrix state yielded:
- `wkv_state_int4`: `KL_full = 0.00714` (`short`) / `0.00731` (`long`), `S: +0.04625 → +0.04121` (`short`) / `+0.07074 → +0.05707` (`long`), `chain_err ≤ 5.534×10⁻¹⁶`.
- `wkv_state_int2`: `KL_full = 0.14045` (`short`, `19.67×` `INT4`) / `0.11301` (`long`, `15.45×`), `unres_other` `81.25%` (`k_upd = 5/64`, `k_stale = 7/64`, `k_o = 52/64` at short). Because baseline `mass_other > 90%`, no competence-equivalence claim is made against `G_kv`.

---

## 9. Limitations, Threats to Validity & Class III Failure Boundaries

1. **Formatting-floor regime & `V_other` semantics:** `16/19` models select an argmax token in `V_other` on `≥32/64` queries (`8/13` `G_kv` models exceed `70%` `k_o`; `0/19` reach `70%` top-1 accuracy; `G_kv` mean `mass_other = 0.7799 → 0.7629` under `INT2`). Exploratory `INT2` short-lag `k_u/64` deltas (`+4.51 pp`, `7p/2n/1t`, Table 6) co-occur with that `−0.0170` shift in `mass_other` and are **not** interpreted as retrieval gains. Note algebraically that the global softmax denominator `Z` cancels out inside `S = log P(V_stale) − log P(V_updated)`; the floor caveat reflects **empirical low-SNR task insensitivity**, not algebraic attenuation by `mass_other`. Follow-up work should evaluate few-shot / chat-templated prompts at `T = 2K–8K`.
2. **Short flushed prefixes (`120–252` tokens) & absent equivalence margin:** Small observed mean shifts under `KIVI-INT4` here do *not* extrapolate to `T = 4K–128K`, nor do non-rejections establish equivalence without a pre-registered TOST margin.
3. **Joint axis reversal:** Flipping both `K` and `V` axes simultaneously cannot separate `K`-only from `V`-only contributions; isolated single-axis ablations are required.
4. **Fake-`QDQ` vs. fused serving kernels:** Experiments measure numerical perturbation, not packed latency or kernel-level rounding in `vLLM` / `llama.cpp` / `FlashAttention`.
5. **Small `G_hyb = 3` / `G_0kv = 2`, non-independent strata, conditional exchangeability & Merged-Qwen sensitivity:** `G_kv` and `G_kv+hyb` share all `10` pure-KV lineages; exact sign-flip validity assumes the symmetry/randomization null (not merely zero mean); LOFO conformal folds share calibration data. Collapsing `qwen25` and `qwen3` into a single lineage (`G_kv = 9`, `G_kv+hyb = 12`) leaves every conclusion unchanged: `H1` (`G_kv=9`) `mean = -0.001922`, `p_pos = 0.636719` (`326/512`); `H1` (`G_kv+hyb=12`) `mean = -0.000912`, `p_pos = 0.582764` (`2387/4096`); exploratory `AxC DiD_S` (`G_kv=9`) `mean = -0.016138`, `p_2s = 0.003906` (`2/512`, `9/9` neg.); `AxC DiD_S` (`G_kv+hyb=12`) `mean = -0.013408`, `p_2s = 0.002930` (`12/4096`).
6. **Single-dtype exception & `v1.1.7` hygiene:** `unsloth/gemma-3-1b-pt`† ran in native `FP32` (`Split Diff = 4.2e-05`); `18/19` ran in `FP16`. `OMRI v1.1.7` adds opt-in neutral kwargs (`YATES_ABSTENTION_GENERIC_FACTOR_NAMES`, `precision_eval_key`, `precision_ref_key`) to `abstention_mri.py` without altering `v1.1.6` defaults.
7. **Evidentiary scope:** Pre-registration chronology and full raw JSON files reside in the archived CERN Zenodo bundle and repository (`benchmarks/results/`); SHA-256 digests certify integrity only when verified against those downloaded files.

---

## 10. Appendix Table 6 — Abbreviated Revisions, Forward-Eval Reconciliation, `NF4` `KL` & `INT2` `k_u/64` Counts

> Reconciles **`17 × 1,382 + 324 + 514 = 24,332`** **model forward-call invocations** (tracked by `fwd_counter`, including shared prefix prefills, cached suffix passes, calibration probes, and split-vs-monolithic verification checks — hence exceeding `20 × 64 = 1,280` suffix scores per attention model): each attention-bearing model executes `1,382` forward calls; `mamba2-1.3b-hf` executes `324` calls (skipping redundant KV-quantization arms after exact `0.0` drift verification); `rwkv7-world-1.5B` executes `514` calls (`324` base + `190` cached-prefix exploratory `WKV` matrix-state quantization suffix calls, segregated in Section 8). `1,216` selector pairs = `19` models × (`32` short-lag + `32` long-lag) paired `A/B` queries sharing quantized prefix caches (`64` query rows per model). `Rev. (10-hex)` lists abbreviated HuggingFace commit identifiers (full 40-hex SHAs live in `omri_paper12_kv_fracture_empirical.json`). `KL2 (NF4, S)` displays **absolute `KL_INT2` under `NF4` weights** with the ratio `KL2(NF4,S)/KL4(NF4,S)` in parentheses (median `28.67×`); independent re-derivation of `KL4(NF4,S)`/`KL2(NF4,S)` requires the archived JSON cube rather than Tables 1A/1B alone. Paired `native → KIVI-INT2` `k_u/64` counts yield `G_kv` short-lag lineage mean `+4.51 pp` (`7p/2n/1t`).

| # | Model | Rev. (10-hex) | Fwd Evals | `KL4` (`NF4`, S) | `KL2` (`NF4`, S, `×K4`) | `k_u/64` S (`nat→K2`) | `k_u/64` L (`nat→K2`) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `Qwen/Qwen2.5-1.5B` | `8faed761d4` | 1382 | 0.00943 | 0.2372 (25.15×) | 13→18 | 15→17 |
| 2 | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e` | 1382 | 0.01299 | 0.4021 (30.95×) | 26→27 | 27→28 |
| 3 | `Qwen/Qwen2.5-3B` | `3aab1f1954` | 1382 | 0.00822 | 0.3910 (47.56×) | 13→17 | 13→13 |
| 4 | `Qwen/Qwen3-0.6B-Base` | `da87bfb608` | 1382 | 0.01078 | 0.3083 (28.61×) | 6→13 | 4→9 |
| 5 | `Qwen/Qwen3-0.6B` | `c1899de289` | 1382 | 0.01876 | 0.4106 (21.89×) | 2→14 | 7→10 |
| 6 | `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12` | 1382 | 0.01279 | 0.2793 (21.83×) | 2→8 | 4→10 |
| 7 | `unsloth/Llama-3.2-3B` | `d4446454d8` | 1382 | 0.00645 | 0.1849 (28.67×) | 10→7 | 6→6 |
| 8 | `unsloth/gemma-3-1b-pt†` | `34a98bf3ea` | 1382 | 0.02162 | 0.4608 (21.31×) | 16→21 | 17→18 |
| 9 | `ibm-granite/granite-4.0-h-350m` | `3b17b717b8` | 1382 | 0.01308 | 0.3797 (29.03×) | 11→17 | 10→15 |
| 10 | `ibm-granite/granite-4.0-h-1b` | `d18cca4c12` | 1382 | 0.01113 | 0.4205 (37.80×) | 11→23 | 6→16 |
| 11 | `AntonV/mamba2-1.3b-hf` | `703e19a43f` | 324 | 0.00000 | 0.0000 (—) | 8→8 | 8→8 |
| 12 | `BlinkDL/rwkv7-world-1.5B` | `2c0ebae3b3` | 514 | 0.00000 | 0.0000 (—) | 1→1 | 1→1 |
| 13 | `allenai/OLMo-2-0425-1B` | `a1847dff35` | 1382 | 0.00734 | 0.1354 (18.44×) | 1→5 | 3→4 |
| 14 | `microsoft/Phi-4-mini-instruct` | `cfbefacb99` | 1382 | 0.00733 | 0.2125 (29.00×) | 12→12 | 11→5 |
| 15 | `tiiuae/Falcon3-3B-Base` | `092c29e311` | 1382 | 0.00418 | 0.1009 (24.15×) | 10→16 | 11→16 |
| 16 | `EleutherAI/pythia-2.8b` | `2a259cdd96` | 1382 | 0.00359 | 0.1361 (37.90×) | 19→13 | 17→11 |
| 17 | `stabilityai/stablelm-2-1_6b` | `f499ead74c` | 1382 | 0.00592 | 0.2560 (43.26×) | 10→14 | 12→16 |
| 18 | `Zyphra/Zamba2-1.2B` | `6b05bf29d1` | 1382 | 0.00158 | 0.0638 (40.31×) | 26→24 | 28→26 |
| 19 | `LiquidAI/LFM2-1.2B` | `40f3da0d01` | 1382 | 0.01865 | 0.4634 (24.85×) | 0→2 | 0→0 |

---

## 11. Cryptographic Provenance, Reproducibility & Key References

- **Empirical Ledger (`results/sprint3_live/omri_paper12_kv_fracture_empirical.json`):** `SHA-256: 33b909117e439f66b9a83f439010c151464aedf2ce449372b649fd936b01a8ae`
- **19-Tokenizer & SWA Audit (`results/sprint3_live/omri_paper12_tokenizer_swa_audit.json`):** `SHA-256: 43c0d52b944db8dc3175c3f0ec81627f928a0a51618d0f8af10312c75d980dbd`
- **Supplementary Sensitivity Ledger (`results/sprint3_live/omri_paper12_sensitivity_and_stats.json`):** `SHA-256: 0219e899c61c6ec23f2bef0de703775428c9ec0ec7a578a1882d40334d868cf1`
- **Design Consilium (`results/sprint3_live/omri_paper12_design_consilium.json`):** `SHA-256: 25dbf9b5500d6568866d3c0236e4c675f7801156deffe59bd041dd811f38e565`
- **Packaged `omri` Bundle:** `SHA-256: 0208cba99fefb1fe82f87ba3a60a71b3ea39374c76b531794a42d80edff08418`
- **CLI Reproduction:** `pip install "omri[scan]==1.1.7"` · `omri --model Qwen/Qwen2.5-1.5B --kv-fracture-mri --out mri.json` · Unit suite: `python -B -m unittest -v tests/test_omri_v1_0_6.py` (`20/20 OK`; historical filename retains sequential tests `1–20` for `v1.1.7`).
- **Key References:** Liu et al. (2024), *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache* (ICML 2024); Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs* (`NF4`, NeurIPS 2023); Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure* (Scand. J. Stat. 6:65–70); Vovk, Gammerman & Shafer (2005) / Lei et al. (2018), *Distribution-Free Predictive Inference for Regression* (JASA 113:1094–1111).


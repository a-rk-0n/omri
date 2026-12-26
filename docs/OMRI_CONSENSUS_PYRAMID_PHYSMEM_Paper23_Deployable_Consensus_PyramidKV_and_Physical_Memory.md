# OMRI Preprint #23 (`OMRI-CONSENSUS-PYRAMID-PHYSMEM`): Deployable Zero-Oracle Head-Layer Consensus vs. PyramidKV-Inspired Funnel vs. Physical-Byte-Matched `Ada-KV` and Stratum-Matched Cross-Head Coupling Tomography on `Tesla T4 (sm_75)`

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Software Suite:** `OMRI (Open LLM MRI) v1.2.9` (`59` Python modules, `26` instrument modules, `25` binary CI gates, `32/32` canonical tests, `Apache-2.0`; dataset/manuscript `CC-BY-4.0`)  
**Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) *(previous `v1.2.8` software archive: [`10.5281/zenodo.25650157`](https://doi.org/10.5281/zenodo.25650157); separate standalone Preprint #22 record: [`10.5281/zenodo.25650166`](https://doi.org/10.5281/zenodo.25650166))*  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status, Local Pre-Registration & Hardware Provenance Disclosure:** This manuscript is **prepared for self-deposit as a scientific preprint on CERN Zenodo** and has **not** undergone external academic journal or conference peer review. Multi-model LLM consilium reviews document internal arithmetic and methodological audits only and are **not** academic peer review, timestamp authentication, or independent proof of scientific validity. Protocol `OMRI_PAPER23_CONSENSUS_PYRAMID_PHYSMEM_V129` (`prespec 64-hex SHA-256: 6bc89f4e9d39d82ad11f264c67c739ed077159669c47dbd90487d446c4d331ed`, locked after a `9–0` unanimous 9-model design consilium `SHA-256: f3700522e9962065...`) was frozen **locally** before any GPU forward pass; it is **not** registered on OSF, so its freeze timestamp is not externally verifiable. All **`23` executed checkpoints** (`18` primary continuity lineages from Preprint `#22` + `1` prospectively screened sensitivity expansion `EleutherAI/pythia-2.8b-deduped` + `4` controls = `22` attention models [`21` evaluated finite KV models + `1` prespecified `FP16`-`NaN` control `gemma3_4b_swa`] + `1` zero-KV `SSM` control `mamba2_0kv`) ran on homogeneous single-provider headless Google Colab **`Tesla T4 (sm_75)`** containers (`torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`, pinned `transformers 5.20.2`, **`1` shared `pip_freeze_sha256` `1be4bd082f3c0047...`**, **`0` layers and `0 B` model parameters offloaded to CPU**, **`22/22` attention models profiled in situ**) on a **separately seeded prompt bank (`seed = 20270123`, reducing prompt-level reuse risk vs. Preprint `#22`'s `20261231`; exact realization disjointness was not independently established)**.

---

## Abstract

Preprint `#22` (`OMRI-HEAD-SYNC-VS-ADAKV`, `10.5281/zenodo.25650166`) established that switching background eviction from synchronized (`shared_layer_502`) to independent per-head selection drives most of the per-KV-head `KL_full` penalty at fixed logical active bytes, while leaving three practical and mechanistic questions unresolved: (1) **Deployable `100%` Zero-Oracle Confirmatory Ranking (`0` Oracle Arms in `Holm(3)`):** on a fresh held-out prompt bank (`seed = 20270123`), does dense `[1, H_kv, 502, D]` **`consensus_lam05_w32_avg5_502`** (`1.000×` active & padded bytes, `0` custom mask) match or outperform ragged **`adakv_w32_avg5_a25_502`** (`1.000×` active / `1.699×` rectangular bytes), does `Ada-KV` beat a layer-synchronized baseline granted **identical rectangular physical bytes** (`shared_layer_padded_matched`, $M_\ell = \max_m K^{\text{Ada}}_{\ell, m}$, **`1.699×` active tokens vs. `Ada-KV`'s `1.000×` — byte-fair, not information-fair**), and does a **PyramidKV-inspired symmetric integer linear funnel** (`pyramid_kv_shared_502`, Cai et al. 2024 style, *not* claimed as an exact reproduction) improve over uniform `shared_layer_502`? (2) **Stratum-Matched Cross-Head Coupling & Observational Telemetry:** inside a strictly cordoned **Block-2 `mechanistic_oracle_diagnostic`** excluded from `Holm(3)` and deployable rankings, does `5×5` `(shared s_tilde_S quantile × query-distance quantile)` proportional-quota randomized `sync_stratum_rand_bg_502` outperform `desync_stratum_rand_bg_502` at `0.0` target-retention difference, and how do *observational* `|Δlog Z_l|` and post-$W_O$ cross-head coherence `R_coh` co-vary across arms? (3) **Exploratory Amortized `32`-Token Suffix-Forward Timing (`DynamicCache`):** what are the in-situ parallel suffix-forward step times of these five deployable policies on `Tesla T4 (sm_75)` (explicitly scoped to HuggingFace `DynamicCache`, *not* sequential autoregressive decode or paged `FlashInfer`/`vLLM` kernels)?

We implement **`omri.instruments.consensus_pyramid_mri`** (`OMRI v1.2.9`, `59` Python modules, `26` instruments, `25` binary CI gates, `32/32` canonical tests) and verify `0` active-byte violations, `0` `shared_layer_padded_matched` physical-byte violations, `0` PyramidKV exact-sum violations, `0` Block-2 target-pinning violations, `0` 4D ragged mask violations across all `21/21` evaluated KV models, and `0.0` bit-exact `MQA (H_kv=1)` identity on `gemma1_2b`. Across the prespecified **`G = 10` `G1_w1` RoPE `H_kv > 1` continuity lineages** (`EN × RU`, **fresh seed `20270123`**, **`0` oracle arms in `Holm(3)`**, exact `2^G` two-sided paired sign-flip):
- **`H1` (`consensus_lam05 - adakv_a25`):** mean **`-0.687366` nats** (median **`+0.074129` nats**, opposite sign; `5/5/0` pos/neg/tie; mean pulled negative by `granite33_2b`; `p_raw = 0.349609`, **`p_Holm(3) = 0.349609`**, `p_Bonf(3) = 1.000000`, **FAIL TO REJECT H0** — underpowered for heavy-tailed lineage effects; no equivalence claimed).
- **`H2` (`adakv_a25 - shared_layer_padded_matched`):** mean **`+3.703285` nats** (median `+2.585269`, `10/0/0`, `p_raw = 0.001953`, **`p_Holm(3) = 0.005859`**, `p_Bonf(3) = 0.005859`, **REJECT H0** — byte-fair, not information-fair, hence uninformative about `Ada-KV`'s allocation policy independent of capacity).
- **`H3` (`pyramid_kv_shared - shared_layer_502`):** mean **`+1.453351` nats** (median `+1.565120`, `10/0/0`, `p_raw = 0.001953`, **`p_Holm(3) = 0.005859`**, `p_Bonf(3) = 0.005859`, **REJECT H0**).

---

## 1. Prespecified Design, Physical Byte Identities & Block Cordon

### 1.1 Block 1 (`role = "deployable_zero_oracle"`, `10` Arms, `0` Access to $i^\star_q$)
- **Evaluation Bank, Competence Gate & Metric Conventions:** Each `2×2` panel (`EN × RU` primary: `EN__Lat1, EN__Cyr1, RU__Lat1, RU__Cyr1`; `EN × ZH` secondary: `EN__Lat1, EN__CJK1, ZH__Lat1, ZH__CJK1`) first runs `32` full-cache retrieval gate prompts/cell (`128`/panel; `G1_w1` `✓` requires all `4` cells `>= 24/32` = `75.0%`; `~` = `20..23/32` min cell; `✗` = `< 20/32` min cell), then evaluates all arms on `24` balanced middle-fact prompts/cell × `4` cells = `96` teacher-forced queries (`T = 1536`, candidate pool `U = [4, 1287)`, offsets `d_mid ∈ {550, 650, 820}`, target index $i^\star_q < 1038$). Primary outcome `FP64` $D_{\text{KL}}(P_{\text{full}} \parallel Q)$ (no `ε`-smoothing, averaged over `24`/cell then `4` cells; lower is better) and gold-token `ΔNLL_gold` compare truncated caches against the full-`1536`-cache distribution. Exact `2^G` two-sided paired sign-flip tests evaluate `P(|mean(s · d)| >= |mean(d)|)` over all $2^G$ sign vectors `s ∈ {-1,+1}^G` (NOT the magnitude-free binomial sign test, which yields `p = 1.000000` for `H1`'s `5/5/0` split), valid under **joint invariance under arbitrary coordinatewise sign flips of lineage means under $H_0$** (shared open-weight pretraining corpora threaten this assumption, so inference is delimited strictly to the evaluated panel). Prespecification explicitly authorized `eager_fp32_attn` fallback solely on unmodified `FP16` pre-softmax overflow (`nemotron4_4b` inside primary `G=10`, `pythia_2p8b` in expansion; `G=9` unmodified `FP16` `eager`-only sensitivity confirms robustness). All displayed `FP64` values use IEEE-754 round-half-to-even formatting (higher-precision values archived in JSON; e.g., `consensus_lam025` acc `0.19374999999999998` formats as `19.37%`). "Zero-oracle" means zero runtime access to query index $i^\star_q$ or gold label (static attention salience from prefix observation window `W = 32` is deployable).
- **Baseline & Consensus Sweep (`[1, H_kv, 502, D]`, `1.000×` active & padded bytes, `0` custom mask):** `shared_layer_502`, `per_kv_head_502`, `streaming_502` (`[0..3] ∪ [1038..1535]`), and scale-invariant mean-normalized `consensus_lam{025,05,075}_w32_avg5_502`: define `AvgPool1D` (`kernel=5, pad=2`) salience $\tilde{s}^{(\ell, P)}_m$ over `U = [4, 1287)` (shared $\tilde{s}^{(\ell, S)} = \sum_m \tilde{s}^{(\ell, P)}_m$), mean-normalizer $N(x) = x / \text{mean}_U(x)$ (`0` if $\text{mean}_U(x) \le 10^{-15}$), $\hat{s}_m = N(\tilde{s}^{(\ell, P)}_m)$, and second-pass mean-normalized consensus $\bar{s} = N(\frac{1}{H_{kv}}\sum_m \hat{s}_m)$; each head selects top-$A=249$ of $(1-\lambda)\hat{s}_m + \lambda\bar{s}$ with deterministic tie-break `(-score, u)` (`λ = 0.50` tested in `H1`, `λ = 0.25/0.75` exploratory).
- **PyramidKV-Inspired Symmetric Integer Linear Funnel (`pyramid_kv_shared_502`, `pyramid_kv_perhead_502`):** *Inspired by Cai et al. (2024), **not** claimed as an exact reproduction of original PyramidKV.* For zero-indexed layer $\ell \in [0, L-1]$ and $L > 1$ (`502` if $L = 1$):
  $$K_\ell = 502 + \operatorname{trunc}_0\!\left(249 \cdot \frac{L - 1 - 2\ell}{L - 1}\right), \qquad S = 4,\; R = 249,\; A_\ell = K_\ell - 253,$$
  where $\operatorname{trunc}_0(x) = \lfloor x \rfloor$ for $x \ge 0$ and $\lceil x \rceil$ for $x < 0$ (signed integer division toward zero). Because $\operatorname{trunc}_0$ is odd ($\operatorname{trunc}_0(-x) = -\operatorname{trunc}_0(x)$), mirrored layers satisfy $K_\ell + K_{L-1-\ell} = 502 + 502 = 1004$ identically for every even or odd $L$ (for odd $L$, center layer $\ell=(L-1)/2$ yields `502`; e.g., $L=32$: `K_0=751, K_31=253, sum=16064=502*32`), guaranteeing `253 <= K_l <= 751 < 1536`, discretionary slots `0 <= A_l <= 498`, and exact sum $\sum_\ell K_\ell = 502 L$ with zero rounding repair. Variable-$K_\ell$ suffix forwards attach per-layer causal masks `[1, H_q, L_suf, K_l + L_suf]` via `register_forward_pre_hook` (plus per-layer `alibi` slopes on `bloomz_3b`), verified in situ per shard (`poison_pad_max_diff <= 1e-3`, `extrapad37_kl_nats <= 1e-3`).
- **Physical-Byte-Matched Synchronized Baseline (`shared_layer_padded_matched`) & Ada-KV-Style Arm:** `adakv_w32_avg5_a25_502` is an **Ada-KV-style** implementation (Feng et al. 2024 style, using `W = 32` `avg_pool1d(k=5)` salience and floor safeguard `A_min = floor(0.25·249) = 62`, with remaining `187·H_kv` slots allocated globally from the residual pool; *not* claimed as an exact reproduction of every hyperparameter in Feng et al. 2024). For each prompt and layer $\ell$, `shared_layer_padded_matched` receives *only* the integer budget $M_\ell = \max_m K^{\text{Ada}}_{\ell, m}$ (`0` access to $i^\star_q$ or selected identities) and retains `S = 4, R = 249, A = M_l - 253` using layer-shared scores $\tilde{s}^{(\ell, S)}$. Its **own** rectangular/active ratio is `1.000×` (every head stores $M_\ell$ active tokens), while its `Active / Nominal-502` AND `Rectangular / Nominal-502` ratios equal `Ada-KV`'s `Rectangular / Own Active` ratio (`mean 1.699×` across `G=10`, range `1.000×..2.379×` across `21` models), giving exact rectangular physical-byte parity $4\sum_\ell H_{kv,\ell} D_\ell M_\ell = \text{PaddedBytes}(\text{Ada-KV}_{\alpha=0.25})$ (`0` violations across `21/21` models; per-model active bytes and `Ada-KV` `Rect./Nom-502` ratios appear in Table 1 and Table 4).

### 1.2 Strictly Cordoned Block 2 (`role = "mechanistic_oracle_diagnostic"`, Excluded from `Holm(3)` & Rankings)
- **`sync_stratum_rand_bg_502` vs. `desync_stratum_rand_bg_502`:** On `6` prompts/cell (`24` prompts/panel), partitions $U \setminus \{i^\star_q\}$ into `5×5` `(shared s_tilde_S quantile × query-distance quantile)` strata using a frozen sequential proportional-quota length-`249` draw sequence. `sync` applies one common within-stratum permutation across heads; `desync` draws independent within-stratum permutations per KV head; head $m$ consumes the first $b_{\ell, m} = 249 - z^{(P)}_{\ell, m}$ draws and restores $i^\star_q$ iff $z^{(P)}_{\ell, m} = 1$ (exact `0.0` target-retention diff). Seeds `[42, 1337, 2027]` are averaged *within query* (never treated as independent observations).
- **Observational Telemetry (`Δlog Z_l` & Post-$W_O$ `R_coh`):** Relative to reference `shared_layer_502` log-sum-exp denominator $\log Z_\ell$, logs mean signed and absolute `Δlog Z_l` averaged across layers, query heads, and prompts, plus bias-excluded post-$W_O$ cross-head coherence $R_{\text{coh}} = \|\sum_h o_h\|_2 / \sum_h \|o_h\|_2$ (`0.0` when denominator $\le 10^{-12}$) across `5` arms. **Both metrics are strictly observational correlates and do NOT establish causal mediation.**

### 1.3 Provenance Digests (`64-Hex SHA-256`)
- `prespec`: `6bc89f4e9d39d82ad11f264c67c739ed077159669c47dbd90487d446c4d331ed` · `design_consilium`: `f3700522e99620658757a57bf00f0dc79b1aa77dcb6cf58f4ee37e80f5f96303`
- `empirical`: `f43c57a30ba1f685089d4d442044500f9b871317da1c92ce988ef726b6e0a26c` · `sensitivity`: `341dd9701b799a43db2872de8616e3bb83de768218ec4ddfcaab5d795b416b5b`
- `omri_bundle` (`59` modules): `99e0c28b35abca743f61e56ed0a0342e0c717fb757fc828cd8b99b9c2e260ac4` · `pip_freeze_sha256` (`1` shared): `1be4bd082f3c00474056b76be4fba93ffc956e26ed4000438c01dc1b5c6a72a2`

---

## 2. Full `23`-Model Cohort, Physical-Byte Verification & Competence Gates

### Table 1. Executed `23`-Model Cohort (`18` Continuity + `1` Expansion `pythia_2p8b` + `4` Controls)

| Lineage (`model_id`) | Group (`arch_tag`) | (`H_q`, `H_kv`, `D`, `L`) | Logical Active Bytes (`0`-Δ) / `Ada-KV` `Rect./Own-Active` (`Padded-Matched Δ`) | Pyramid Sum / Stratum Δ | 4D Ragged (`poison_Δ`, `pad37_KL`) | `G1_w1 EN×RU` `/32` | `G1_w1 EN×ZH` `/32` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloomz_3b` (`bigscience/bloomz-3b`) | `primary_G_kv [MHA_ALiBi]` | (32,32,80,30) | `147.07 MiB` / `2.379×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=2.0e-04`) | 28/31/29/27 (`✓`) | 31/29/32/32 (`✓`) |
| `danube3_4b` (`h2oai/h2o-danube3-4b-chat`) | `primary_G_kv [GQA]` | (32,8,120,24) | `44.12 MiB` / `1.637×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=5.7e-06`) | 31/32/32/31 (`✓`) | 32/32/32/32 (`✓`) |
| `deepseek_7b` (`deepseek-ai/deepseek-llm-7b-chat`) | `primary_G_kv [MHA]` | (32,32,128,30) | `235.31 MiB` / `2.161×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=1.7e-05`) | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `falcon3_3b` (`tiiuae/Falcon3-3B-Instruct`) | `primary_G_kv [GQA]` | (12,4,256,22) | `43.14 MiB` / `1.374×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=2.4e-10`) | 0/0/10/16 (`✗`) | 0/5/3/13 (`✗`) |
| `gemma1_2b` (`unsloth/gemma-2b-it`) | `primary_G_kv [MQA]` | (8,1,256,18) | `8.82 MiB` / `1.000×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=1.4e-04`) | 31/19/32/20 (`✗`) | 32/30/27/21 (`~`) |
| `granite33_2b` (`ibm-granite/granite-3.3-2b-instruct`) | `primary_G_kv [GQA]` | (32,8,64,40) | `39.22 MiB` / `1.603×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=2.8e-05`) | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `llama32_3b` (`unsloth/Llama-3.2-3B-Instruct`) | `primary_G_kv [GQA]` | (24,8,128,28) | `54.91 MiB` / `1.677×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=4.6e-06`) | 32/32/17/32 (`✗`) | 32/32/32/32 (`✓`) |
| `mistral_7b` (`unsloth/mistral-7b-instruct-v0.3`) | `primary_G_kv [GQA]` | (32,8,128,32) | `62.75 MiB` / `1.554×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=7.3e-06`) | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `nemotron4_4b` (`nvidia/Nemotron-Mini-4B-Instruct`) | `primary_G_kv [GQA]` | (24,8,128,32) | `62.75 MiB` / `1.610×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=3.9e-05`) | 32/31/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `olmo2_1b` (`allenai/OLMo-2-0425-1B-Instruct`) | `primary_G_kv [MHA]` | (16,16,128,16) | `62.75 MiB` / `1.846×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=2.5e-05`) | 32/32/31/2 (`✗`) | 32/32/30/11 (`✗`) |
| `phi4_mini` (`microsoft/Phi-4-mini-instruct`) | `primary_G_kv [GQA]` | (24,8,128,32) | `62.75 MiB` / `1.665×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=5.8e-06`) | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `qwen3_4b` (`Qwen/Qwen3-4B`) | `primary_G_kv [GQA]` | (32,8,128,36) | `70.59 MiB` / `1.600×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=2.2e-05`) | 32/23/32/32 (`~`) | 32/32/32/32 (`✓`) |
| `redpajama_3b` (`togethercomputer/RedPajama-INCITE-Instruct-3B-v1`) | `primary_G_kv [MHA]` | (32,32,80,32) | `156.88 MiB` / `2.285×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=1.9e-05`) | 32/28/30/0 (`✗`) | — |
| `sarashina22_3b` (`sbintuitions/sarashina2.2-3b-instruct-v0.1`) | `primary_G_kv [GQA]` | (16,8,160,32) | `78.44 MiB` / `1.662×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=1.6e-06`) | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `smollm3_3b` (`HuggingFaceTB/SmolLM3-3B`) | `primary_G_kv [GQA]` | (16,4,128,36) | `35.30 MiB` / `1.403×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=3.8e-05`) | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `stablelm3_3b` (`stabilityai/stablelm-zephyr-3b`) | `primary_G_kv [MHA]` | (32,32,80,32) | `156.88 MiB` / `2.305×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=6.4e-07`) | 31/32/32/31 (`✓`) | — |
| `tinyllama_1p1b` (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`) | `primary_G_kv [GQA]` | (32,4,64,22) | `10.79 MiB` / `1.438×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=5.2e-06`) | 3/0/16/6 (`✗`) | 3/2/12/3 (`✗`) |
| `yi15_6b` (`01-ai/Yi-1.5-6B-Chat`) | `primary_G_kv [GQA]` | (32,4,128,32) | `31.38 MiB` / `1.393×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=1.2e-05`) | 32/32/32/31 (`✓`) | 32/32/32/32 (`✓`) |
| `pythia_2p8b` (`EleutherAI/pythia-2.8b-deduped`) | `sensitivity_expansion [MHA_GPTNeoX]` | (32,32,80,32) | `156.88 MiB` / `2.128×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=3.8e-04`) | 32/30/32/32 (`✓`) | — |
| `gemma2_2b_swa` (`unsloth/gemma-2-2b-it`) | `swa_control [GQA_Softcap_SWA]` | (8,4,256,26) | `50.98 MiB` / `1.374×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=3.8e-05`) | 32/32/32/32 (`✓`) | 32/27/32/32 (`✓`) |
| `gemma3_4b_swa` (`unsloth/gemma-3-4b-it`) | `nonfinite_fp16_control [GQA_Softcap_SWA] [NaN‡]` | (8,4,256,34)* | — | — | — | 0/0/0/0 (`✗`) | — |
| `mamba2_0kv` (`AntonV/mamba2-2.7b-hf`) | `zero_kv_control [SSM_ZeroKV]` | zero-KV (SSM) | — | — | — | — | — |
| `starcoder2_3b_swa` (`bigcode/starcoder2-3b`) | `swa_control [GQA_SWA]` | (24,2,128,30) | `14.71 MiB` / `1.156×` (`0-Δ ✓`) | `✓` / `0.0 ✓` | `✓` (`p=0.0e+00`, `kl=8.2e-06`) | 30/29/31/32 (`✓`) | 32/32/30/29 (`✓`) |

*Notes: `*` on `gemma3_4b_swa` denotes hybrid local/global sliding-window layers; `‡` marks the prespecified `FP16` non-finite overflow control (`0/0/0/0` hits); `EN × ZH` `—` (`redpajama_3b`, `stablelm3_3b`, `pythia_2p8b`) denotes tokenizers ineligible for the single-token non-homoglyph CJK pool. `G1_w1` slash-separated cell counts are ordered `EN__Lat1/EN__Cyr1/RU__Lat1/RU__Cyr1` (`EN × RU`) and `EN__Lat1/EN__CJK1/ZH__Lat1/ZH__CJK1` (`EN × ZH`): `✓` = all 4 cells `>= 24/32` (`75.0%`), `~` = min cell `20..23/32`, `✗` = min cell `< 20/32`. Exact `23`-model cohort partition: `18` primary continuity (`10` `G1_w1` RoPE `H_kv > 1` + `1` `G1_w1` ALiBi `bloomz_3b` + `1` MQA `gemma1_2b` + `6` non-`G1` RoPE) + `1` sensitivity expansion (`pythia_2p8b`) + `2` finite SWA controls (`gemma2_2b_swa`, `starcoder2_3b_swa`) + `1` `FP16`-`NaN` control (`gemma3_4b_swa`) + `1` zero-KV SSM control (`mamba2_0kv`). `EleutherAI/pythia-2.8b-deduped` (`GPTNeoXForCausalLM`, `MHA H_kv=32, D=80, L=32`, The Pile deduped) passed `G1_w1` (`True`) using scorer backend **`eager_fp32_attn`** triggered by `2,416,409,088` raw `FP16` non-finite attention weights in unmodified `eager` (similarly, `nemotron4_4b` triggered `eager_fp32_attn` with `7,024,386,048` raw non-finite weights). `MQA (H_kv=1)` control `gemma1_2b` (`EN × RU` `G1_w1` `✗` under fresh seed `20270123`) verified exact `0.0` uniform-path logit differences across `8` checks (`consensus == shared`, `pyramid_perhead == pyramid_shared`, and `sync_stratum == desync_stratum`; `mqa_bit_exact_verified = True`).*

---

## 3. Primary `100%` Deployable Confirmatory `Holm(3)` (`0` Oracle Arms) & Block-1 Results

### Table 2. Prespecified `EN × RU` `Holm(3)` Family (Fresh Seed `20270123`, Exact `2^G` Two-Sided Paired Sign-Flip, `G_min = 10`)

| Prespecified Deployable Hypothesis (`EN × RU`, Fresh Seed `20270123`, Downstream `FP64 KL_full` nats, `<0` = First Arm Better) | `G` | Tier | Mean `ΔKL` (nats) | Median `ΔKL` (nats) | `SD` | `pos/neg/tie` | `p_raw` (`2^G`) | `p_Holm(3)` | `p_Bonf(3)` | Desc. Wilcoxon `p_2s` (**NOT INFERENTIAL**) | Desc. `10k BCa 95% CI` (**NOT INFERENTIAL**) | Decision (`α=0.05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1`: `consensus_lam05 - adakv_a25` (dense `1.000×` vs ragged `1.000×` active / `1.699×` mean rectangular) | 10 | `CONFIRMATORY_GE10` | `-0.687366` | `+0.074129` | `1.8094` | 5/5/0 | `0.349609` | **`0.349609`** | `1.000000` | `0.556641` | `[-2.20686, +0.10280]` | **FAIL TO REJECT H0** |
| `H2`: `adakv_a25 - shared_layer_padded_matched` (equal rectangular bytes `M_l`) | 10 | `CONFIRMATORY_GE10` | `+3.703285` | `+2.585269` | `2.3344` | 10/0/0 | `0.001953` | **`0.005859`** | `0.005859` | `0.001953` | `[+2.64421, +5.57075]` | **REJECT H0** |
| `H3`: `pyramid_kv_shared - shared_layer_502` (symmetric funnel vs uniform `1.000×` bytes) | 10 | `CONFIRMATORY_GE10` | `+1.453351` | `+1.565120` | `0.9142` | 10/0/0 | `0.001953` | **`0.005859`** | `0.005859` | `0.001953` | `[+0.90709, +1.96859]` | **REJECT H0** |

*Notes: Primary cohort (`G = 10` `G1_w1` RoPE `H_kv > 1` continuity lineages: `danube3_4b, deepseek_7b, granite33_2b, mistral_7b, nemotron4_4b, phi4_mini, sarashina22_3b, smollm3_3b, stablelm3_3b, yi15_6b`; unmodified `FP16` `eager` subset `G_eager_only = 9`). Exact zero-drop Wilcoxon signed-rank and `10k BCa 95% CI` are strictly descriptive companions (**`NOT INFERENTIAL`**). Contrast matrix row rank = `3`; `0` oracle arms enter `Holm(3)`.*

### Table 3. Block-1 Deployable Zero-Oracle `10`-Arm Summary (`EN × RU` Primary `G = 10`, Three Explicit Memory Ratios)

| Block-1 Deployable Zero-Oracle Arm (`role='deployable_zero_oracle'`, `0` access to `i*_q`, `G=10` mean) | `Active / Nom-502` | `Rect. / Nom-502` | `Rect. / Own Active` | Mean `KL_full` (nats) | Mean `ΔNLL_gold` (nats) | Mean `4-Cell Acc` (`%`) | `retain_frac_kvh` (`%`) | Head-Set Jaccard (non-MQA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`shared_layer_502`** | `1.000×` | `1.000×` | `1.000×` | `2.6349` | `+2.7921` | `48.23%` | `78.56%` | `1.000` |
| **`per_kv_head_502`** | `1.000×` | `1.000×` | `1.000×` | `5.6886` | `+5.9455` | `9.06%` | `63.46%` | `0.333` |
| **`consensus_lam025_w32_avg5_502`** | `1.000×` | `1.000×` | `1.000×` | `4.7474` | `+4.9706` | `19.37%` | `73.05%` | `0.449` |
| **`consensus_lam05_w32_avg5_502`** | `1.000×` | `1.000×` | `1.000×` | `3.7516` | `+3.9420` | `31.25%` | `77.99%` | `0.583` |
| **`consensus_lam075_w32_avg5_502`** | `1.000×` | `1.000×` | `1.000×` | `2.7462` | `+2.9060` | `46.35%` | `80.96%` | `0.752` |
| **`pyramid_kv_shared_502`** | `1.000×` | `1.000×` | `1.000×` | `4.0883` | `+4.3222` | `35.21%` | `68.45%` | `1.000` |
| **`pyramid_kv_perhead_502`** | `1.000×` | `1.000×` | `1.000×` | `6.6607` | `+6.9470` | `7.19%` | `56.40%` | `0.356` |
| **`adakv_w32_avg5_a25_502`** | `1.000×` | `1.699×` | `1.699×` | `4.4390` | `+4.6565` | `24.17%` | `57.37%` | `0.247` |
| **`shared_layer_padded_matched`** | `1.699×` | `1.699×` | `1.000×` | `0.7357` | `+0.8102` | `81.67%` | `91.71%` | `1.000` |
| **`streaming_502`** | `1.000×` | `1.000×` | `1.000×` | `11.2449` | `+11.6257` | `0.00%` | `0.00%` | `1.000` |

*Key Empirical Synthesis (`Tables 2–3`):*
1. **Dense `Consensus` vs. Ragged `Ada-KV` (`H1`, Non-Rejection ≠ Equivalence; Opposite-Sign Mean/Median):** `consensus_lam05_w32_avg5_502` (`1.000×` active & rectangular bytes, `0` custom mask) achieves mean `KL_full = 3.7516` (`31.25%` acc, `77.99%` target retention) vs. `adakv_w32_avg5_a25_502` (`1.000×` active / `1.699×` mean rectangular bytes across `G=10`) at `4.4390` (`24.17%` acc, `57.37%` ret). Crucially, `H1` exhibits **opposite-sign mean vs. median** (mean **`-0.6874`**, **median `+0.0741`**, `5/5/0`, `p_Holm(3) = 0.3496`, **fail to reject — no equivalence claimed**), because `granite33_2b` (`-4.7892`) and `yi15_6b` (`-2.9635`) pull the mean negative (LOLO mean range `-0.8373 .. -0.2316`). Exploratorily, increasing consensus weight to `λ = 0.75` (`consensus_lam075_w32_avg5_502`, `1.000×` bytes, Jaccard `0.752`) gives `KL_full = 2.7462` (`46.35%` acc, `80.96%` ret), only `+0.1113` nats from `shared_layer_502` (`p_raw = 0.6953`).
2. **Equal Rectangular Physical Footprint (`H2`, `10/10` Positive; Holm Rejection & Algebraic Decomposition):** At identical rectangular `DynamicCache` footprint (`1.699×` nominal `502` bytes; `shared_layer_padded_matched` own `Rect./Active = 1.000×`, matched mean peak VRAM `8691.3 MiB` vs. `8691.3 MiB`, `+80.1 MiB` over `shared_layer_502` — peak allocated VRAM is dominated by model weights rather than KV cache), `shared_layer_padded_matched` retains `M_l >= K^{Ada}_{l,m}` active tokens per layer (higher active capacity — **byte-fair, not information-fair**), reaching `KL_full = 0.7357` nats (`81.67%` acc, `91.71%` ret) vs. `Ada-KV`'s `4.4390` nats (**`H2 = +3.7033`**, median `+2.5853`, `10/0/0`, `p_Holm(3) = 0.005859`). Algebraically (tautological restatement via `shared_layer_502`, NOT a variance decomposition or causal attribution), **`H2 = (Ada-KV − Shared_502) − (PaddedMatched − Shared_502) = +1.8041 − (-1.8992) = +3.7033` nats** (`48.7%` observed equal-active-budget policy difference vs. `51.3%` extra synchronized capacity inside `M_l`).
3. **Symmetric Integer PyramidKV-Inspired Funnel (`H3`, `10/10` Positive; Holm Rejection; Associational Scope):** At exact `1.000×` active & rectangular bytes, `pyramid_kv_shared_502` (`K_0=751` down to `K_{L-1}=253`, fixed `S=4, R=249`) yields `KL_full = 4.0883` (`35.21%` acc, `68.45%` ret) vs. uniform `shared_layer_502` `2.6349` (`48.23%` acc, `78.56%` ret; **`H3 = +1.4534`**, `10/0/0`, `p_Holm(3) = 0.005859`). On **`EN × RU`** across all `21` evaluated finite KV models (Table 4), only sensitivity expansion `pythia_2p8b` (`-0.1886`, `eager_fp32_attn`) and SWA control `starcoder2_3b_swa` (`-0.0578`) have negative `H3` (note `MQA` `gemma1_2b` collapses identically only on head-allocation contrasts `H1=H2=0.0`, not layer-schedule `H3`; on exploratory `EN × ZH`, min `H3` is `-0.3474` on `phi4_mini`). Because `H3` compares two complete schedules, this finding is associational and consistent with (rather than causally isolating) upper-layer budget compression hurting structured `T = 1536` retrieval.

### Table 4. Per-Lineage Deployable Vectors (`21/21` Evaluated Finite KV Models: `18` Primary Continuity + `1` Expansion + `2` Finite SWA Controls)

| `family_id` (`Group` / `G1` / `Eager`) | `H1` `Cons05-Ada25` | `H2` `Ada25-PadMat` | `H3` `PyrS-SS` | `Ada25` `Rect/Nom` | `SS` `KL` | `PP` `KL` | `Cons025` / `05` / `075` `KL` | `PyrS` / `PyrP` `KL` | `Ada25` / `PadMat` `KL` | `[B2 ORACLE-ONLY; UNRANKED]` `Sync-Desync` `ΔKL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloomz_3b` (`prim/G1/Eag`) | **`+1.1863`** | **`+2.4344`** | **`+0.7032`** | `2.379×` | `8.206` | `7.589` | `8.087` / `8.452` / `8.246` | `8.910` / `7.686` | `7.265` / `4.831` | `+0.0943` |
| `danube3_4b` (`prim/G1/Eag`) | **`-0.0346`** | **`+2.2111`** | **`+2.5671`** | `1.637×` | `3.806` | `5.330` | `4.871` / `4.235` / `3.766` | `6.373` / `6.245` | `4.270` / `2.059` | `-0.6977` |
| `deepseek_7b` (`prim/G1/Eag`) | **`+0.5799`** | **`+5.1724`** | **`+1.4360`** | `2.161×` | `3.493` | `6.988` | `6.199` / `5.819` / `4.400` | `4.929` / `7.631` | `5.239` / `0.066` | `+1.4031` |
| `falcon3_3b` (`prim/ng/Eag`) | **`+0.5377`** | **`+0.6845`** | **`+0.7335`** | `1.374×` | `2.665` | `2.559` | `2.437` / `2.735` / `2.735` | `3.399` / `3.503` | `2.198` / `1.513` | `+0.4225` |
| `gemma1_2b` (`prim/ng/Eag`) | **`+0.0000`** | **`+0.0000`** | **`+5.9508`** | `1.000×` | `6.277` | `6.277` | `6.277` / `6.277` / `6.277` | `12.228` / `12.228` | `6.277` / `6.277` | `+0.0000` |
| `gemma2_2b_swa` (`SWA/G1/Eag`) | **`-1.2335`** | **`+3.5065`** | **`+3.1202`** | `1.374×` | `4.477` | `7.841` | `6.667` / `5.491` / `4.801` | `7.598` / `9.348` | `6.724` / `3.218` | `-0.3268` |
| `granite33_2b` (`prim/G1/Eag`) | **`-4.7892`** | **`+9.0806`** | **`+0.9196`** | `1.603×` | `2.509` | `9.490` | `8.245` / `4.967` / `2.645` | `3.429` / `10.845` | `9.756` / `0.675` | `+0.2207` |
| `llama32_3b` (`prim/ng/Eag`) | **`-1.9413`** | **`+3.4145`** | **`+1.3794`** | `1.677×` | `1.494` | `5.307` | `3.344` / `1.964` / `1.114` | `2.873` / `6.082` | `3.906` / `0.491` | `+0.1971` |
| `mistral_7b` (`prim/G1/Eag`) | **`+0.6619`** | **`+2.4774`** | **`+1.9782`** | `1.554×` | `1.058` | `4.002` | `3.788` / `3.242` / `2.369` | `3.036` / `4.649` | `2.580` / `0.103` | `+0.1530` |
| `nemotron4_4b` (`prim/G1/fp32`) | **`+0.5207`** | **`+2.6932`** | **`+2.2827`** | `1.610×` | `3.228` | `5.149` | `4.740` / `3.929` / `3.502` | `5.511` / `6.431` | `3.408` / `0.715` | `+0.3643` |
| `olmo2_1b` (`prim/ng/Eag`) | **`-0.8441`** | **`+4.6797`** | **`+3.1291`** | `1.846×` | `3.105` | `6.103` | `5.587` / `4.850` / `3.888` | `6.235` / `7.442` | `5.694` / `1.015` | `-0.3486` |
| `phi4_mini` (`prim/G1/Eag`) | **`-0.8573`** | **`+1.2439`** | **`+0.0867`** | `1.665×` | `0.254` | `3.031` | `1.366` / `0.508` / `0.365` | `0.340` / `2.747` | `1.366` / `0.122` | `+0.2227` |
| `pythia_2p8b` (`exp/G1/fp32`) | **`+0.3898`** | **`+3.5167`** | **`-0.1886`** | `2.128×` | `3.765` | `4.894` | `4.848` / `4.529` / `4.097` | `3.576` / `4.671` | `4.139` / `0.623` | `+0.0602` |
| `qwen3_4b` (`prim/ng/Eag`) | **`-2.3110`** | **`+4.0906`** | **`+3.5572`** | `1.600×` | `4.036` | `7.638` | `5.798` / `4.510` / `3.837` | `7.593` / `8.527` | `6.821` / `2.730` | `+0.5432` |
| `redpajama_3b` (`prim/ng/Eag`) | **`-0.0711`** | **`+2.9644`** | **`+0.2161`** | `2.285×` | `4.054` | `5.832` | `5.769` / `5.612` / `4.948` | `4.270` / `5.708` | `5.683` / `2.719` | `+0.3787` |
| `sarashina22_3b` (`prim/G1/Eag`) | **`+0.1829`** | **`+5.4093`** | **`+2.5773`** | `1.662×` | `6.359` | `8.864` | `7.759` / `6.794` / `5.083` | `8.937` / `9.932` | `6.611` / `1.202` | `+0.2932` |
| `smollm3_3b` (`prim/G1/Eag`) | **`-0.6532`** | **`+2.1843`** | **`+0.4273`** | `1.403×` | `3.609` | `5.012` | `4.075` / `3.450` / `2.487` | `4.036` / `6.090` | `4.103` / `1.919` | `+0.1591` |
| `stablelm3_3b` (`prim/G1/Eag`) | **`+0.4788`** | **`+2.3865`** | **`+1.6942`** | `2.305×` | `0.951` | `3.745` | `3.640` / `3.003` / `1.973` | `2.645` / `6.524` | `2.524` / `0.137` | `+0.7002` |
| `starcoder2_3b_swa` (`SWA/G1/Eag`) | **`-0.0469`** | **`+0.0600`** | **`-0.0578`** | `1.156×` | `2.379` | `2.319` | `2.311` / `2.159` / `2.312` | `2.321` / `2.524` | `2.206` / `2.146` | `+0.2324` |
| `tinyllama_1p1b` (`prim/ng/Eag`) | **`-0.2177`** | **`+0.3753`** | **`+0.8312`** | `1.438×` | `3.082` | `3.897` | `3.778` / `3.039` / `2.694` | `3.913` / `4.121` | `3.257` / `2.882` | `-0.1772` |
| `yi15_6b` (`prim/G1/Eag`) | **`-2.9635`** | **`+4.1742`** | **`+0.5644`** | `1.393×` | `1.083` | `5.274` | `2.790` / `1.569` / `0.872` | `1.648` / `5.513` | `4.533` / `0.359` | `+0.0176` |

---

## 4. Sensitivity Strata, Secondary Deployable Contrasts & `EN × ZH` Check (Outside `Holm(3)`)

### Table 5a. Multiplicity-Uncontrolled Exploratory Sensitivity Strata (**Non-Confirmatory, Within-Stratum `Holm(3)`**)

| Exploratory Sensitivity Stratum (**Non-Confirmatory, Outside Primary `Holm(3)`**) | `G` | `H1` `Cons05-Ada25` (`p_Holm`, Flag) | `H2` `Ada25-PadMat` (`p_Holm`, Flag) | `H3` `PyrS-SS` (`p_Holm`, Flag) |
| :--- | :---: | :---: | :---: | :---: |
| `with_pythia_2p8b_G1_rope` | `11` | `-0.5894` (`0.3896`, `EXPL-NS`) | `+3.6863` (`0.0029`, `EXPL-p<=.05`) | `+1.3041` (`0.0059`, `EXPL-p<=.05`) |
| `only_unmodified_eager_G1_rope` | `9` | `-0.8216` (`0.2852`, `EXPL-NS`) | `+3.8155` (`0.0117`, `EXPL-p<=.05`) | `+1.3612` (`0.0117`, `EXPL-p<=.05`) |
| `include_alibi_bloomz_G1_non_mqa` | `11` | `-0.5170` (`0.4307`, `EXPL-NS`) | `+3.5879` (`0.0029`, `EXPL-p<=.05`) | `+1.3852` (`0.0029`, `EXPL-p<=.05`) |
| `collapse_identical_shapes_G1_rope` | `8` | `-0.8863` (`0.3750`, `EXPL-NS`) | `+4.0946` (`0.0234`, `EXPL-p<=.05`) | `+1.4544` (`0.0234`, `EXPL-p<=.05`) |
| `all_finite_primary_rope_non_mqa` | `16` | `-0.7326` (`0.0745`, `EXPL-NS`) | `+3.3276` (`9.16e-05`, `EXPL-p<=.05`) | `+1.5237` (`9.16e-05`, `EXPL-p<=.05`) |
| `EN_x_ZH_overlapping_G1_rope` | `11` | `-1.4417` (`0.0381`, `EXPL-p<=.05`) | `+4.2144` (`0.0029`, `EXPL-p<=.05`) | `+1.7287` (`0.0059`, `EXPL-p<=.05`) |

*Key sensitivity checks (multiplicity-uncontrolled across **`72` displayed cohort-by-contrast exploratory KL test instances**: `18` [6 strata × 3] Table 5a + `22` [11 primary + 11 `EN × ZH`] Table 5b + `30` Appendix A + `2` Table 6a [`G=10` & `G=9`], before JSON-only outcomes; `0` confirmatory claims even when `EXPL-p<=.05`): Note `all_finite_primary_rope_non_mqa` (`G=16`) denotes continuity-cohort membership and includes `6` lineages failing `G1_w1`. Adding `pythia_2p8b` (`with_pythia_2p8b_G1_rope`, `G=11`): `H1=-0.5894` (`p=0.3896`), `H2=+3.6863` (`p=0.0029`), `H3=+1.3041` (`p=0.0059`). Single-backend unmodified `FP16` `eager` (`G_eager_only=9`): `H1=-0.8216`, `H2=+3.8155`, `H3=+1.3612`. Notably, on overlapping exploratory **`EN × ZH`** (`G=11`, **sharing `9` RoPE lineages** with `EN × RU` [`EN×RU`-only: `stablelm3_3b`; `EN×ZH`-only: `llama32_3b, qwen3_4b`; `12` distinct lineages total]), **`H1` reaches `-1.4417` nats (`median=-0.9784`, `3/8/0`, exploratory `p_Holm=0.0381`, `BCa 95% CI [-2.9146, -0.4661]` NOT INFERENTIAL)** — same negative mean direction as `EN × RU` (`-0.6874`), differing only in within-stratum threshold status across overlapping non-identical cohorts (not confirmatory evidence of consensus superiority). `EXPL-NS` never implies statistical equivalence.*

### Table 5b. Secondary Deployable Contrasts (`λ` Sweep, `PyramidKV` Per-Head, `Padded-Matched vs. Shared`, `EN × ZH`)

| Secondary Deployable Contrast (**Exploratory, Outside `Holm(3)`**) | `EN × RU` Primary (`G=10`) `ΔKL` (`pos/neg/tie`, `p_raw`) | `EN × RU` Eager-Only (`G=9`) `ΔKL` | `EN × ZH` Overlap (`G=11`) `ΔKL` (`p_raw`) |
| :--- | :---: | :---: | :---: |
| `consensus_lam05 - per_kv_head_502` | **`-1.9370`** (`0/10/0`, `0.0020`) | `-2.0166` | `-2.8971` (`9.77e-04`) |
| `consensus_lam05 - shared_layer_502` | **`+1.1167`** (`9/1/0`, `0.0039`) | `+1.1629` | `+1.1397` (`0.0049`) |
| `consensus_lam025 - shared_layer_502` | **`+2.1125`** (`10/0/0`, `0.0020`) | `+2.1792` | `+2.5732` (`9.77e-04`) |
| `consensus_lam075 - shared_layer_502` | **`+0.1113`** (`6/4/0`, `0.6953`) | `+0.0932` | `+0.1318` (`0.6348`) |
| `consensus_lam025 - consensus_lam05` | **`+0.9958`** (`10/0/0`, `0.0020`) | `+1.0163` | `+1.4335` (`9.77e-04`) |
| `consensus_lam075 - consensus_lam05` | **`-1.0054`** (`0/10/0`, `0.0020`) | `-1.0697` | `-1.0079` (`9.77e-04`) |
| `pyramid_kv_perhead - pyramid_kv_shared` | **`+2.5724`** (`9/1/0`, `0.0039`) | `+2.7560` | `+3.3513` (`9.77e-04`) |
| `pyramid_kv_perhead - shared_layer_502` | **`+4.0258`** (`10/0/0`, `0.0020`) | `+4.1172` | `+5.0800` (`9.77e-04`) |
| `shared_layer_padded_matched - shared_layer_502` | **`-1.8992`** (`0/10/0`, `0.0020`) | `-1.8310` | `-1.6330` (`9.77e-04`) |
| `adakv_a25 - shared_layer_502` | **`+1.8041`** (`10/0/0`, `0.0020`) | `+1.9845` | `+2.5814` (`9.77e-04`) |
| `adakv_a25 - per_kv_head_502` | **`-1.2496`** (`1/9/0`, `0.0039`) | `-1.1950` | `-1.4554` (`0.0020`) |

---

## 5. Strictly Cordoned Block-2 Diagnostic & Observational Telemetry (Excluded from `Holm(3)`)

### Table 6a. `5×5` Stratum-Matched `sync_stratum_rand_bg_502` vs. `desync_stratum_rand_bg_502` (`G = 10`, `0.0` Target-Retention Δ)

| Cordoned Block-2 Diagnostic Arm (**`role='mechanistic_oracle_diagnostic'`, EXCLUDED from `Holm(3)` & Deployable Rankings**) | Mean `KL_full` (nats) | Mean `Jaccard` (non-MQA) | Mean `Own-Head Mid Mass` | Mean `Shared-Salience Bg` | Mean `Bg Distance` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sync_stratum_rand_bg_502` | `4.5212` | `0.9971` | `0.2036` | `0.3045` | `891.7` |
| `desync_stratum_rand_bg_502` | `4.2376` | `0.1087` | `0.1949` | `0.2877` | `890.2` |

*Stratum-matched exploratory diagnostic (`sync - desync`; **NOT** pre-registered as a directional hypothesis, excluded from `Holm(3)`): Primary `G=10` mean `ΔKL = +0.2836` nats (**median `+0.2217`**, `pos/neg/tie = 9/1/0`, lone negative `danube3_4b` `-0.6977`; exploratory unadjusted `p_signflip = 0.1270`, target-retention diff max `= 0.00e+00`). Unmodified-`eager` `G=9` mean `ΔKL = +0.2747` nats (`p_signflip = 0.1992`). Even though residual own-head middle mass (`0.2036` vs. `0.1949`) and shared salience (`0.3045` vs. `0.2877`) were slightly higher for `sync`, random stratum-matched synchronization showed no detectable advantage (exploratory) over independent per-head draws (`p = 0.1270`). Because no direct Top-A vs. random-stratum interaction contrast was tested, this is suggestive of—rather than proving—salience-regime sensitivity. Identified estimand: effect of randomized cross-head selection coupling conditional on shared `(s_tilde_S, distance)` strata.*

### Table 6b. Observational Per-Layer `Δlog Z_l` and Post-$W_O$ Coherence `R_coh` (**NOT Causal Mediation**)

| Observational Telemetry Arm (**STRICTLY OBSERVATIONAL, NOT Causal Mediation**, `G=10`) | Mean Signed `Δlog Z_l` | Mean `abs(Δlog Z_l)` | Mean / Median Post-`W_O` `R_coh` (no bias; `eager-only` mean) |
| :--- | :---: | :---: | :---: |
| `shared_layer_502` | `+0.0000` | `0.0000` | `0.2645` / `0.2436` (`eager=0.2407`) |
| `per_kv_head_502` | `-0.0254` | `0.2493` | `0.2614` / `0.2419` (`eager=0.2377`) |
| `sync_bg_perhead_target_502` *(oracle-only)* | `-0.0047` | `0.0745` | `0.2641` / `0.2433` (`eager=0.2402`) |
| `sync_stratum_rand_bg_502` | `-0.4037` | `0.5982` | `0.2587` / `0.2417` (`eager=0.2361`) |
| `desync_stratum_rand_bg_502` | `-0.3604` | `0.5683` | `0.2579` / `0.2394` (`eager=0.2351`) |

*Note on `R_coh` backend heterogeneity: `nemotron4_4b` (`eager_fp32_attn`) exhibits `R_coh = 0.4790` on `shared_layer_502`, lifting the `G=10` mean above the `G=9` unmodified `FP16` `eager`-only mean shown in parentheses.*

---

## 6. Exploratory In-Situ CUDA Amortized Suffix-Forward Timing (`HuggingFace DynamicCache`, **NOT** Paged `FlashInfer`/`vLLM`)

### Table 7. Parallel `32`-Token Suffix-Forward Timing (`10` Warmup + `30` Randomized Interleaved Replays, Observation Hooks Detached, No `empty_cache()` Inside Timing; Quality = `eager`/`eager_fp32_attn`, Timing = `19/21 SDPA`, `2/21 eager`; Purely Descriptive, Not Statistically Tested)

| Timed Arm (`HuggingFace DynamicCache`, `T4 sm_75`, **NOT Paged `FlashInfer`/`vLLM`**, `n=10` Primary `G1`) | Median `ms/forward` (parallel 32-tok suffix) | Amortized `ms/token` (`÷32`) | Median `IQR ms` | Mean Peak Alloc `MiB` |
| :--- | :---: | :---: | :---: | :---: |
| **`shared_layer_502`** | `58.03` (`mean=63.50`) | `1.813` | `2.45` | `8611.2` |
| **`consensus_lam05_w32_avg5_502`** | `57.87` (`mean=63.55`) | `1.809` | `4.70` | `8611.2` |
| **`pyramid_kv_shared_502`** | `55.61` (`mean=62.21`) | `1.738` | `1.89` | `8611.5` |
| **`adakv_w32_avg5_a25_502`** | `58.11` (`mean=64.18`) | `1.816` | `1.38` | `8691.3` |
| **`shared_layer_padded_matched`** | `56.45` (`mean=63.97`) | `1.764` | `2.39` | `8691.3` |

*Timing Protocol & Backend Distinction (`Table 7` summarizes `G = 10` primary `G1` lineages; separate `cuda_decode_latency_all_21_kv` records all `21` finite KV models with median `ms/forward`: `shared=51.14`, `consensus05=50.85`, `pyramid=50.28`, `adakv=51.98`, `padded_matched=52.01`): Each replay runs **one parallel `32`-token teacher-forced suffix forward** (`logits_to_keep=1` where supported; `ms/token = ms/forward ÷ 32` is **amortized suffix-forward time**, NOT sequential token-by-token autoregressive decode; Table 7 reports the median of per-lineage `ms/token`, computed before rounding). Quality scoring (Tables 2–6) uses unmodified `eager` (`FP16`, or `eager_fp32_attn` on `nemotron4_4b` / `pythia_2p8b`), whereas timing runs each model's default forward backend (`sdpa` for `19/21` KV models; `eager` for `bloomz_3b` and `gemma2_2b_swa`). Block-2 observation hooks are detached; per-layer causal-mask pre-hooks remain active for variable-`K_l`/ragged arms (`pyramid_kv_shared_502`, `adakv_w32_avg5_a25_502`, `shared_layer_padded_matched`). KV selection and CPU→GPU cache restoration run outside `cuda.Event` brackets; mask injection and cache append run inside. **Exploratory latency ratios (`median` of per-lineage ratios; values `<1` = faster vs. `shared_layer_502`; no formal hypothesis test; many lineages show IQRs comparable to or exceeding arm gaps):** `Ada-KV / Shared = 1.016×` (`mean=1.010×`), `Consensus λ=0.5 / Shared = 1.001×` (`mean=1.001×`), `PyramidKV Shared / Shared = 0.978×` (`mean=0.977×`), `Padded-Matched / Shared = 0.997×` (`mean=1.006×`). **Scope Warning:** timings must NOT be extrapolated to paged custom CUDA kernels (`FlashInfer`, `vLLM`, `SGLang`).*

---

## 7. Hardware & Software Provenance

### Table 8. Per-Model Build, Runtime (`s`), `pip_freeze`, Tokenizer, Offload, Scorer & `torch.profiler` Kernels

| `family_id` | Provider / GPU (`Elapsed s`) | `torch` / `triton` / `tf` | Pkgs (`pip_freeze` `SHA[:10]`) | `Tok Backend` | Param Offload | Scorer | In-Situ `torch.profiler` Top Kernels (`P`, `D`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `bloomz_3b` | `colab_1xt4` / `sm_75` (`3589s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `eager` (in-situ) · P: `void (anonymous namespace)::softmax_warp_for… (75704µs, n=30)` · D: `void (anonymous namespace)::softmax_warp_for… (233µs, n=30)` |
| `danube3_4b` | `colab_1xt4` / `sm_75` (`1315s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (54570µs, n=24)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1726µs, n=24)` |
| `deepseek_7b` | `colab_1xt4` / `sm_75` (`4496s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `tokenizers.Tokenizer(tokenizer.json)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (66633µs, n=30)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1947µs, n=30)` |
| `falcon3_3b` | `colab_1xt4` / `sm_75` (`830s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(P… (55298µs, n=22)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(P… (1721µs, n=22)` |
| `gemma1_2b` | `colab_1xt4` / `sm_75` (`404s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(P… (29767µs, n=18)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(P… (1265µs, n=18)` |
| `granite33_2b` | `colab_1xt4` / `sm_75` (`1583s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_64x64_rf_sm75(PyTo… (39083µs, n=40)` · D: `fmha_cutlassF_f16_aligned_64x64_rf_sm75(PyTo… (2033µs, n=40)` |
| `llama32_3b` | `colab_1xt4` / `sm_75` (`1353s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (49373µs, n=28)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1672µs, n=28)` |
| `mistral_7b` | `colab_1xt4` / `sm_75` (`2187s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (83927µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (2290µs, n=32)` |
| `nemotron4_4b` | `colab_1xt4` / `sm_75` (`1724s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager_fp32_attn` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (50532µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1644µs, n=32)` |
| `olmo2_1b` | `colab_1xt4` / `sm_75` (`1145s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (16038µs, n=16)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (789µs, n=16)` |
| `phi4_mini` | `colab_1xt4` / `sm_75` (`1442s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (46957µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1637µs, n=32)` |
| `qwen3_4b` | `colab_1xt4` / `sm_75` (`2104s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (96586µs, n=36)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (2109µs, n=36)` |
| `redpajama_3b` | `colab_1xt4` / `sm_75` (`2230s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (63048µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1601µs, n=32)` |
| `sarashina22_3b` | `colab_1xt4` / `sm_75` (`1570s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `SentencePieceProcessor(tokenizer.model)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(P… (75305µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(P… (2145µs, n=32)` |
| `smollm3_3b` | `colab_1xt4` / `sm_75` (`1055s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (39058µs, n=36)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1526µs, n=36)` |
| `stablelm3_3b` | `colab_1xt4` / `sm_75` (`2321s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (61078µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1679µs, n=32)` |
| `tinyllama_1p1b` | `colab_1xt4` / `sm_75` (`608s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_64x64_rf_sm75(PyTo… (20243µs, n=22)` · D: `fmha_cutlassF_f16_aligned_64x64_rf_sm75(PyTo… (1133µs, n=22)` |
| `yi15_6b` | `colab_1xt4` / `sm_75` (`1440s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (70131µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1919µs, n=32)` |
| `pythia_2p8b` | `colab_1xt4` / `sm_75` (`2497s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager_fp32_attn` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (56111µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1801µs, n=32)` |
| `gemma2_2b_swa` | `colab_1xt4` / `sm_75` (`992s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `eager` (in-situ) · P: `void (anonymous namespace)::softmax_warp_for… (16539µs, n=26)` · D: `void (anonymous namespace)::softmax_warp_for… (111µs, n=26)` |
| `gemma3_4b_swa` | `colab_1xt4` / `sm_75` (`207s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | N/A | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(P… (86177µs, n=34)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(P… (2460µs, n=34)` |
| `mamba2_0kv` | `colab_1xt4` / `sm_75` (`58s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | N/A | N/A (zero-KV SSM) |
| `starcoder2_3b_swa` | `colab_1xt4` / `sm_75` (`889s`) | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`1be4bd082f`) | `AutoTokenizer(fast)` | `0 B` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (49546µs, n=30)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyT… (1525µs, n=30)` |

---

## 8. Limitations, Threats to Validity & Governance

1. **Physical Rectangular Memory vs. Truly Paged Ragged Kernels:** `shared_layer_padded_matched` equalizes rectangular `DynamicCache` tensor bytes ($4\sum_\ell H_{kv,\ell} D_\ell M_\ell$), *not* active information count or custom paged-block allocators (`FlashInfer`/`vLLM`). Findings on `H1`/`H2` apply to rectangular dense KV caches without custom ragged compaction kernels.
2. **PyramidKV-Inspired Schedule Scope:** Our signed-truncation linear funnel `K_l = 502 + trunc_0(249*(L-1-2*l)/(L-1))` fixes `S=4, R_l=249` and isolates layerwise discretionary-budget redistribution; it is **not** claimed as an exact reproduction of Cai et al. (2024)'s original pooling/layer-ratio hyperparameters.
3. **Observational Block-2 Telemetry & Stratum-Matched Scope:** `Δlog Z_l` and post-$W_O$ `R_coh` are strictly observational correlates, not causal mediation. Block-2 `sync` vs. `desync` identifies randomized cross-head coupling conditional on shared `(s_tilde_S, distance)` strata, and is strictly excluded from `Holm(3)` and deployable rankings.
4. **Fresh Prompt Seed vs. Fixed Lineages, Prospective Deposit Status & Repo Isolation:** Re-sampling prompts with fresh seed `20270123` reduces prompt-level reuse risk for `consensus_lam05`, though distinct seeds alone do not establish disjoint prompt realizations and continuity cohort lineages overlap Preprint `#22` (sensitivity expansion `pythia_2p8b` tested separately). Shared open-weight pretraining corpora threaten exact `2^G` sign-flip exchangeability; `BCa`/`Wilcoxon` are **`NOT INFERENTIAL`**; non-rejection never implies equivalence; pre-specification is locally SHA-pinned (not OSF); this manuscript is **prepared for self-deposit on CERN Zenodo as a non-peer-reviewed preprint**; and **`OMRI v1.2.9` / Preprint `#23` perform `0` touches to external Arkon repositories (`a-rk-on/arkon`, `a-rk-0n/arkon`, `#product-arkon`)**.

---

## References

1. Feng, Y. et al. (2024). *Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference.* arXiv:2407.11550.
2. Cai, Z. et al. (2024). *PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling.* arXiv:2406.02069.
3. Li, Y. et al. (2024). *SnapKV: LLM Knows What You are Looking for Before Generation.* NeurIPS 2024 (`arXiv:2404.14469`).
4. Xiao, G. et al. (2024). *Efficient Streaming Language Models with Attention Sinks.* ICLR 2024.
5. Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics, 6(2), 65–70.
6. Mantush, M. (2026). *OMRI Preprint #22 (`OMRI-HEAD-SYNC-VS-ADAKV`).* CERN Zenodo (`10.5281/zenodo.25650166`).

---

## Appendix A. Leave-One-Lineage-Out (`LOLO`) Robustness (`EN × RU` Primary `Holm(3)`, Exploratory Within-Fold `Holm(3)`)

| Hypothesis | Dropped `family_id` | `G - 1` | Mean `ΔKL` | `p_raw` | `p_Holm(3)` | `p_<=0.05` (Exploratory) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `H1` | `danube3_4b` | 9 | `-0.759891` | `0.355469` | `0.355469` | `NO` |
| `H1` | `deepseek_7b` | 9 | `-0.828172` | `0.285156` | `0.285156` | `NO` |
| `H1` | `granite33_2b` | 9 | `-0.231604` | `0.699219` | `0.699219` | `NO` |
| `H1` | `mistral_7b` | 9 | `-0.837290` | `0.281250` | `0.281250` | `NO` |
| `H1` | `nemotron4_4b` | 9 | `-0.821592` | `0.285156` | `0.285156` | `NO` |
| `H1` | `phi4_mini` | 9 | `-0.668489` | `0.449219` | `0.449219` | `NO` |
| `H1` | `sarashina22_3b` | 9 | `-0.784063` | `0.335938` | `0.335938` | `NO` |
| `H1` | `smollm3_3b` | 9 | `-0.691162` | `0.417969` | `0.417969` | `NO` |
| `H1` | `stablelm3_3b` | 9 | `-0.816935` | `0.289062` | `0.289062` | `NO` |
| `H1` | `yi15_6b` | 9 | `-0.434465` | `0.699219` | `0.699219` | `NO` |
| `H2` | `danube3_4b` | 9 | `+3.869086` | `0.003906` | `0.011719` | `YES` |
| `H2` | `deepseek_7b` | 9 | `+3.540052` | `0.003906` | `0.011719` | `YES` |
| `H2` | `granite33_2b` | 9 | `+3.105800` | `0.003906` | `0.011719` | `YES` |
| `H2` | `mistral_7b` | 9 | `+3.839498` | `0.003906` | `0.011719` | `YES` |
| `H2` | `nemotron4_4b` | 9 | `+3.815519` | `0.003906` | `0.011719` | `YES` |
| `H2` | `phi4_mini` | 9 | `+3.976553` | `0.003906` | `0.011719` | `YES` |
| `H2` | `sarashina22_3b` | 9 | `+3.513725` | `0.003906` | `0.011719` | `YES` |
| `H2` | `smollm3_3b` | 9 | `+3.872062` | `0.003906` | `0.011719` | `YES` |
| `H2` | `stablelm3_3b` | 9 | `+3.849594` | `0.003906` | `0.011719` | `YES` |
| `H2` | `yi15_6b` | 9 | `+3.650959` | `0.003906` | `0.011719` | `YES` |
| `H3` | `danube3_4b` | 9 | `+1.329604` | `0.003906` | `0.011719` | `YES` |
| `H3` | `deepseek_7b` | 9 | `+1.455275` | `0.003906` | `0.011719` | `YES` |
| `H3` | `granite33_2b` | 9 | `+1.512662` | `0.003906` | `0.011719` | `YES` |
| `H3` | `mistral_7b` | 9 | `+1.395033` | `0.003906` | `0.011719` | `YES` |
| `H3` | `nemotron4_4b` | 9 | `+1.361196` | `0.003906` | `0.011719` | `YES` |
| `H3` | `phi4_mini` | 9 | `+1.605206` | `0.003906` | `0.011719` | `YES` |
| `H3` | `sarashina22_3b` | 9 | `+1.328467` | `0.003906` | `0.011719` | `YES` |
| `H3` | `smollm3_3b` | 9 | `+1.567360` | `0.003906` | `0.011719` | `YES` |
| `H3` | `stablelm3_3b` | 9 | `+1.426590` | `0.003906` | `0.011719` | `YES` |
| `H3` | `yi15_6b` | 9 | `+1.552119` | `0.003906` | `0.011719` | `YES` |

---

*Released with `OMRI v1.2.9` (`Apache-2.0` software, `CC-BY-4.0` paper/data; Preprint #23).*

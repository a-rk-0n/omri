# OMRI Preprint #26 (`OMRI-LONGCTX-SPLITK-LAM75-CROSSOVER`): Externally Pre-Registered 2D Long-Context Split-K Crossover Map, Prospective `λ = 0.75` Consensus `32`-Step Rollout Tomography & Out-of-Sample `2×2` PyramidKV DiD Replication on `Tesla T4 (sm_75)`

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Software Suite:** `OMRI (Open LLM MRI) v1.3.2` (`62` Python modules, `29` instrument modules, `28` binary CI gates, `35/35` canonical tests, `Apache-2.0`; manuscript/dataset `CC-BY-4.0`; sequential project release numbering `1.3.1 → 1.3.2` — note conventional SemVer 2.0.0 would classify the new additive instrument as minor `1.4.0`)  
**External Pre-Registration DOI (Published *Strictly Before* Any GPU Forward Pass):** [`10.5281/zenodo.25675222`](https://doi.org/10.5281/zenodo.25675222) (Concept [`10.5281/zenodo.25675221`](https://doi.org/10.5281/zenodo.25675221), immutable UTC timestamp **`2026-12-27T03:49:15Z`**, `prespec SHA-256: d8d383e641494abb3aa0f0c696f96c4ed53b040bfd83ed88b6591b5ef6ee4068`, `prereg_timestamp_violations = 0` across all `22/22` shards launching in `[2026-12-27T03:52:39Z, 2026-12-27T06:50:11Z]`)  
**Concept DOI (software, latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) *(previous `v1.3.1`: [`10.5281/zenodo.25673285`](https://doi.org/10.5281/zenodo.25673285); Preprint #25: [`10.5281/zenodo.25673298`](https://doi.org/10.5281/zenodo.25673298))*  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status & Hardware Provenance Disclosure:** Self-deposited CERN Zenodo scientific preprint; **not** peer-reviewed by an academic journal or conference. Multi-model LLM consilium reviews document internal arithmetic/methodological audits only. Unlike Preprints `#22–#25` (locally frozen), this study's protocol was **externally published on CERN Zenodo ([`10.5281/zenodo.25675222`](https://doi.org/10.5281/zenodo.25675222), `2026-12-27T03:49:15Z`)** *before* launching any Colab `Tesla T4` GPU job (`0` shards launched beforehand). All **`22` prespecified pinned checkpoints** (`22` `OK`, `0` `EXCL-OOM`: none (`0` checkpoints OOMed)) ran on homogeneous free-tier Google Colab **`1× Tesla T4 (sm_75, 14.56 GiB, NO FlashAttention-2)`** containers (`torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`, pinned `transformers 5.20.2`, **`1` shared `pip_freeze_sha256` `a8937d91e161baf4...`**, **`0` layers / `0 B` CPU offload**, **`EN × RU` ONLY uniformly across all `22/22` models** — `EN × ZH` omitted uniformly to eliminate hardware-conditioned selection bias) using fresh held-out base seed **`20270426`** (seeds used: `20270426`, `0/96` historical collisions vs `#22/#23/#24/#25` and `0/96` within-bank duplicates).

---

## Abstract

Preprint `#25` (`10.5281/zenodo.25673298`, `v1.3.1`) left three concrete scientific and systems questions open: (i) whether two-stage Split-K ragged Flash-Decoding (`S = 8`) flips faster than 1-CTA fused-append beyond short `K_mean = 502`; (ii) whether `consensus_lam075_w32_avg5_502` outperforms `adakv_w32_avg5_a25_502` in a **prospective, externally pre-registered** multi-step test without peeking at `#23/#24`'s exploratory results; and (iii) whether `#25`'s pooling-dependent `2×2` PyramidKV `(Direction × Split)` DiD rejection (`+0.760143` nats, `p_Holm = 0.012039`) replicates on a fresh held-out seed.

We introduce **`omri.instruments.longctx_splitk_mri`** (`OMRI v1.3.2`, `62` Python modules, `29` instruments, `28` binary CI gates, `35/35` tests), patch the Stage-2 Triton eager `0/0` lane (`den_safe = tl.where(l_tot > 0.0, l_tot, 1.0)`), and pass **`22/22` `K = 500, S = 16` checks (`0` violations: `20/20` Triton JIT shards, of which `19/20` exercise trailing empty splits and `17/20` additionally exercise an all-empty `k_len = 0` row, plus `2/2` eager-fallback controls `bloomz_3b`, `gemma2_2b_swa`)**. We deploy **independent per-model permutation seeds** (`(20270426 ^ int(SHA256(f"{family_id}::{model_id}")[:16], 16)) & 0xFFFFFFFF`), collect **separate-pass untimed custom Triton `torch.profiler` traces**, double the rollout horizon to **`32` teacher-forced steps (`24 × 32 = 768` steps/arm, right-censored Kaplan-Meier `S_T(31) = P(T ≥ 32)`)**, and verify **`4`-cell Lemma 1 parity checks (`4/96` prompts/model)**.

On the **externally pre-registered rank-3 zero-oracle `Holm(3)`** (`G = 17` `G1_w1` RoPE `H_kv > 1` lineages [`5` non-primary checkpoints listed in §1.1 / Table 1], `row_rank = 3`, descending singular values `σ = (2.0000, 1.4142, 1.4142)` [row norms `‖H1‖=√2, ‖H2‖=2, ‖H3‖=√2`], `G_min = 14`, exact `2^G` two-sided paired sign-flip; heterogeneous units disclosed explicitly — **`1` null result + `2` rejections [`2/3`]**):
- **`H1` (`KL_roll32(consensus_lam075) - KL_roll32(adakv_a25)`, `nats`, `24×32` steps/arm):** mean **`-0.074218` nats** (median `-0.097447`, `6/11/0`, `p_raw = 0.080017`, **`p_Holm(3) = 0.080017`**, **FAIL TO REJECT H0**; descriptive `10k BCa 95% CI [-0.1567, -0.0056]` excludes `0` due to differing procedure assumptions — not positive evidence; fragile `2/17` LOLO `≤ 0.05`; note one exploratory Table 6 slice, `only_unmodified_fp16_eager` `G=15`, reaches nominal `p_Holm = 0.0352`, `EXPL-UNCORR-LT05`).
- **`H2` (`[(inv_propR - pyr_propR) - (inv_fixedR - pyr_fixedR)]`, `nats`, static `s = 0` fresh `#25 H1` replication):** mean **`+0.704137` nats** (median `+0.407687`, `13/4/0`, `p_raw = 0.003174`, **`p_Holm(3) = 0.006348`**, **REJECT H0**; `17/17` LOLO `≤ 0.05`, `tok_coll G=14 p_Holm = 0.0212`, though split separately `continuity_11` is NS `p_Holm = 0.0625` and `new_p24_6` is NS `p_Holm = 0.1875`).
- **`H3` (`mean log(T_splitk_S8 / T_1cta_fused)` at `K = 4096`, `log_latency_ratio` [negative = Split-K faster], *isolated single-layer `(H_q, H_kv, D)` FP16 kernel only — NOT E2E speedup*):** mean **`-0.485839`** (`geomean = 0.615×`, median `-0.493299`, `0/17/0`, `p_raw = 0.000015`, **`p_Holm(3) = 0.000046`**, **REJECT H0**; `17/17` LOLO `≤ 0.05`). Across `K ∈ {512, 1024, 2048, 4096}`, **fixed `S = 8` yields negative replay-mean log latency ratios in `K=512: 1/17, K=1024: 14/17, K=2048: 17/17, K=4096: 17/17` lineages** (`K = 1024` 4-decimal rounded lineage-level `10k` percentile bootstrap `95% CI [0.8765, 1.0005]` borderline crosses `1.000`), while **post-hoc descriptive median-latency-optimal `S*(K)` beats 1-CTA in `K=512: 1/17, K=1024: 13/17, K=2048: 17/17, K=4096: 17/17` lineages**. **Conversely, full-model median E2E sequential decode (`S_cap = 8`) shows NO crossover at `K = 502` (`1.033×` vs 1-CTA, `1.139×` vs SDPA) or `K = 1024` (`n = 16/17`, non-random low-VRAM skip `olmo1_7b`: `low_free_vram_185MiB` at launch; median `1.040×` vs 1-CTA, `1.187×` vs SDPA, `min` vs SDPA `0.994×`)** — consistent with dispatch and other full-model overheads offsetting isolated kernel gains.

---

## 1. External Pre-Registration, Exact Equations, Stage-2 `den_safe` & Dual `13`-Gram Audit

### 1.1 Exact Verbatim Reconstruction Equations (From Frozen `v1.3.1` Source)
- **PyramidKV Schedules (`pyramid_kv_schedule`):** `For L > 1, k_mean=502, S=4, R_base=249, A_mean=k_mean-S-R_base=249: K_l = 502 + trunc_0(249 * (L - 1 - 2*l) / (L - 1)) [signed integer truncation toward zero]; K^inv_l = K_{L-1-l}. fixed_R: R_l = 249, A_l = K_l - 253. propR: R_l = ceil((K_l - 4) / 2) = ((K_l - 4) + 1) // 2 >= 125, A_l = floor((K_l - 4) / 2) = (K_l - 4) // 2 >= 124 (0 blackout layers). fixA (exploratory): A_l = floor((min(K) - 4) / 2) = 124, R_l = K_l - 128 >= 125. Tie-break for middle top-A_l: (-avg_pool1d_zero_pad_5(sum_m s_{m, S:T-R_l})[u], +u).`
- **Consensus (`consensus_lam075_w32_avg5_502`):** `Given raw w32 attention-mass matrix s_kvh in R^{H_kv x T} on middle pool U=[4, T-249): s_tilde_m = AvgPool1D(kernel=5, zero_pad, s_kvh[m, 4:T-249]); N(x) = max(x, 0) / mean_U(max(x, 0)) if mean_U(max(x, 0)) > 1e-15 else 0; s_hat_m = N(s_tilde_m); s_bar = N(mean_m s_hat_m); c_m = (1 - lam) * s_hat_m + lam * s_bar with lam = 0.75 (exact shortcut c_0 = s_hat_0 on H_kv == 1); select top A=249 middle slots per head by (-c_m[u], +u), union S={0..3} and R={T-249..T-1}.`
- **Ada-KV (`adakv_w32_avg5_a25_502`):** `Given raw w32 attention-mass matrix s_kvh in R^{H_kv x T} on U=[4, T-249), A=249, alpha=0.25: s_tilde_m = AvgPool1D(kernel=5, zero_pad, s_kvh[m, 4:T-249]) [RAW, NO mean-normalization]; A_min = min(A, floor(alpha * A)) = floor(0.25 * 249) = 62; reserve each head m's top A_min slots by (-s_tilde_m[u], +u), then allocate remaining H_kv * (A - A_min) slots globally over all leftover (m, u) pairs by (-s_tilde_m[u], +m, +u); exact active-token sum sum_m K_{l,m} == H_kv * 502.`
- **Stage-2 `den_safe` Fix:** `den_safe = tl.where(l_tot > 0.0, l_tot, 1.0); out = tl.where(l_tot > 0.0, acc_tot / den_safe, 0.0) [eliminates eager 0/0 evaluation before tl.where selection].` *(with `ceil(500/16) = 32` tokens/split, a `k_len = 500` row has `0` empty splits [split 15 holds `20` tokens]; empty splits arise strictly from short rows `k_len ∈ {1, 0, 3, 7, 17}`. Verified `0` violations across `20/20` Triton JIT shards: `19/20` exercise trailing empty splits and `17/20` additionally exercise `k_len = 0` [`gemma1_2b` `H_kv=1` tests `[500]`; `qwen25_3b` and `starcoder2_3b_swa` `H_kv=2` test `[500, 1]`; clean-room T4 verify VM also checked `k_len=0` on `hd=64, 128, 256`], plus `2/2` eager-fallback controls `bloomz_3b`, `gemma2_2b_swa`)*
- **Four-Cell `EN × RU` Design & `G1_w1` Competence Gate:** Because `EN × ZH` is omitted uniformly across all `22/22` models, "4-cell" throughout denotes the `2 × 2` `(context_lang × query_script)` factorial: `EN__Lat1`, `EN__Cyr1`, `RU__Lat1`, `RU__Cyr1` (`32` gate prompts/cell = `128`/model; `24` eval prompts/cell = `96`/model; balanced indices `[0,4,8,12,16,20]`/cell = `24` rollout prompts/model). Gate symbols in Table 1: `✓` = all `4` cells `≥ 24/32` (`G1_w1` pass), `~` = all `4` cells `≥ 20/32` with at least one `< 24/32`, `✗` = any cell `< 20/32`. Fixed-`R` (`R_ℓ = 249`) causes endpoint blackout (`A_{L-1} = 0` bottom-heavy, `A_0 = 0` top-mirror), which `propR` eliminates (`R_ℓ ≥ 125, A_ℓ ≥ 124`). Non-primary checkpoints (`5/22`): `amd_olmo_1b` (primary_new_p24, `G1_w1=FAIL ✗ <20/32`), `bloomz_3b` (alibi_control, `G1_w1=BORDERLINE ~ ≥20/<24`), `gemma1_2b` (mqa_control, `G1_w1=BORDERLINE ~ ≥20/<24`), `gemma2_2b_swa` (swa_control, `G1_w1=PASS ✓ ≥24/32`), `starcoder2_3b_swa` (swa_control, `G1_w1=PASS ✓ ≥24/32`).
- **Lemma 1 (4-Cell Parity Verification):** Under deterministic greedy decoding using **identical backend execution within each model** (`20` Triton Split-K `S = 8` + fused-append models; `2` `DynamicCache` eager-fallback controls: `bloomz_3b`, `gemma2_2b_swa`), teacher-forced first mismatch `τ = min(T, 32)` equals free-running exact-prefix match length (verified with `0` violations on **prompt `0` of each of the `4` `EN × RU` cells = `4/96` prompts/model** across `22/22` models; legacy JSON key `mean4_freerun_censored_at_32_frac` records `P(T ≥ 32)` via Lemma 1 equivalence).
- **`32`-Step Rollout & `H3` Estimands:** `KL_roll32 = (1/32) * sum_{s=0}^{31} D_KL_FP64(P_full^(s) || P_arm^(s)) [full-vocab log-softmax, no eps]; KL_drift_late_minus_early = mean(KL_{16:31}) - mean(KL_{0:15}); tau = min{s in 0..31 : argmax P_TF,arm^(s) != y_full_s}, right-censored at 32. log_r(m) = mean_{rep=1..30} log(T_splitk_S8(m, K=4096, rep) / T_1cta_fused(m, K=4096, rep)) on each model's isolated (H_q, H_kv, D) FP16 CUDA geometry [kernel-level scope, NOT E2E]; negative favors Split-K S=8 over 1-CTA fused-append.`

### 1.2 Dual Word + Token `13`-Gram Shingle Prompt Audit (`#22/#23/#24/#25` Comparison)
- Across all `22` audited checkpoints (`17` unique tokenizer-rendered banks; shared groups: `463d5612` (`gemma1_2b`, `gemma2_2b_swa`), `74d7f616` (`amd_olmo_1b`, `olmo1_7b`, `pythia_2p8b`, `stablelm3_3b`), `d737db22` (`kanana15_2b`, `smollm3_3b`)): **exact `0/96` historical collisions and `0/96` within-bank duplicates** *(note: comparison keys `p22_20261231`, `p23_20270123`, `p24_20270224`, `p25_20270325`, and base seed `20270426` are synthetic `YYYYMMDD`-encoded deterministic PRNG seed labels — **not** calendar run dates; Preprints `#22–#25` were all published on CERN Zenodo prior to `#26` pre-registration `2026-12-27T03:49:15Z`)*.
- **Full rendered prompts (`96` prompts/model; per-model maxima across historical banks):** word `13`-gram Jaccard ∈ `[0.0529, 0.0858]` (mean `0.0714`); token-ID `13`-gram Jaccard ∈ `[0.1918, 0.3110]` (mean `0.2618`).
- **Template-stripped ledger bodies (`prefix[96:]`):** word `13`-gram Jaccard ∈ `[0.0149, 0.0509]` (mean `0.0366`); token-ID `13`-gram Jaccard ∈ `[0.1606, 0.2823]` (mean `0.2325`).

### 1.3 Provenance Digests (`64-Hex SHA-256`)
- `prereg_zenodo_doi`: `10.5281/zenodo.25675222` (`2026-12-27T03:49:15Z`) · `prespec`: `d8d383e641494abb3aa0f0c696f96c4ed53b040bfd83ed88b6591b5ef6ee4068` · `design`: `aefa136dcdde63044e488ef3eb5f7c2dc354a4a2338aeea8b16c371ca82c3681`
- `empirical`: `c55de7bae97d527013ec14d29912a0eb6c16c0b51649776ba334ddf40b3d8d62` · `sensitivity`: `4a949c2b9368f76ce96a610c1295f72a27e9a4f5667a840bd787e5db0d0f8c15` · `disjointness`: `eefd6922724df14d28683352666eaed9e76e13dd48fcbc61eef000ab1357b506` · `parent_p25_emp`: `848fa1d2b3412b2f5e803c0a2b7715f157f0d172a4d576daf576903070e8a306`
- `omri_bundle` (`62` modules): `6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724` · `pip_freeze_lines`: `a8937d91e161baf4af3c8911dfbcb43f89fc3ce4fbd47348bbbac741f1933113` · `pip_freeze_file`: `fe2d49cf63f35c72e90f9ab6e967b9014c1d58b5f6e339640dbd658bedbd0733`

---

## 2. Prespecified `22`-Model Cohort, Timestamp Audit & Verification Gates

### Table 1. Cohort, Pre-Reg Timestamp Ordering, `K=500 S=16` `den_safe`, `4`-Cell Lemma 1 & Dual `13`-Gram Summary

| Lineage (`model_id`) | Group (`org` / `arch`) | (`H_q`,`H_kv`,`D`,`L`) | `shard_launch_utc` (`> prereg`) | `den_safe` `K=500,S=16` / `Lemma1(4/4)` | `0`-Coll (`tok:SHA[:8]`, `w13B/t13B`) | `G1_w1 EN×RU` `/32` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `danube3_4b` (`h2oai/h2o-danube3-4b-chat`) | `primary_G_kv [H2O/GQA]` | (32,8,120,24) | `2026-12-27T06:19:22Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`b351f8e8`, `0.046/0.257`) | 32/32/32/32 (`✓`) |
| `deepseek_7b` (`deepseek-ai/deepseek-llm-7b-chat`) | `primary_G_kv [DeepSeek/MHA]` | (32,32,128,30) | `2026-12-27T06:50:11Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`9167a71d`, `0.033/0.214`) | 32/32/32/32 (`✓`) |
| `granite33_2b` (`ibm-granite/granite-3.3-2b-instruct`) | `primary_G_kv [IBM/GQA]` | (32,8,64,40) | `2026-12-27T04:26:31Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`273e011b`, `0.049/0.281`) | 32/32/32/32 (`✓`) |
| `mistral_7b` (`unsloth/mistral-7b-instruct-v0.3`) | `primary_G_kv [Mistral/GQA]` | (32,8,128,32) | `2026-12-27T06:22:29Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`27e32a65`, `0.046/0.256`) | 32/32/32/32 (`✓`) |
| `nemotron4_4b` (`nvidia/Nemotron-Mini-4B-Instruct`) | `primary_G_kv [NVIDIA/GQA]` | (24,8,128,32) | `2026-12-27T03:54:28Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`aa4f5005`, `0.024/0.175`) | 32/32/32/32 (`✓`) |
| `phi4_mini` (`microsoft/Phi-4-mini-instruct`) | `primary_G_kv [Microsoft/GQA]` | (24,8,128,32) | `2026-12-27T04:54:51Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`3f4fe058`, `0.015/0.166`) | 32/32/32/32 (`✓`) |
| `pythia_2p8b` (`EleutherAI/pythia-2.8b-deduped`) | `primary_G_kv [EleutherAI/MHA_GPTNeoX]` | (32,32,80,32) | `2026-12-27T04:49:38Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`74d7f616`, `0.047/0.274`) | 32/30/32/32 (`✓`) |
| `sarashina22_3b` (`sbintuitions/sarashina2.2-3b-instruct-v0.1`) | `primary_G_kv [SBIntuitions/GQA]` | (16,8,160,32) | `2026-12-27T04:44:30Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`6a316d99`, `0.047/0.268`) | 32/32/32/32 (`✓`) |
| `smollm3_3b` (`HuggingFaceTB/SmolLM3-3B`) | `primary_G_kv [HuggingFaceTB/GQA]` | (16,4,128,36) | `2026-12-27T04:20:30Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`d737db22`, `0.024/0.190`) | 31/32/32/32 (`✓`) |
| `stablelm3_3b` (`stabilityai/stablelm-zephyr-3b`) | `primary_G_kv [StabilityAI/MHA]` | (32,32,80,32) | `2026-12-27T05:05:24Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`74d7f616`, `0.047/0.274`) | 31/32/32/29 (`✓`) |
| `yi15_6b` (`01-ai/Yi-1.5-6B-Chat`) | `primary_G_kv [01-AI/GQA]` | (32,4,128,32) | `2026-12-27T04:16:28Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`3abb458f`, `0.051/0.280`) | 32/32/32/30 (`✓`) |
| `amd_olmo_1b` (`amd/AMD-OLMo-1B-SFT-DPO`) | `primary_new_p24 [AI2-OLMo/MHA]` | (16,16,128,16) | `2026-12-27T03:58:25Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`74d7f616`, `0.047/0.274`) | 4/0/3/0 (`✗`) |
| `kanana15_2b` (`kakaocorp/kanana-1.5-2.1b-instruct-2505`) | `primary_new_p24 [Kakao/GQA]` | (24,8,128,32) | `2026-12-27T03:52:39Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`d737db22`, `0.024/0.190`) | 32/32/32/32 (`✓`) |
| `llama2_7b` (`NousResearch/Llama-2-7b-chat-hf`) | `primary_new_p24 [Meta-Llama2/MHA]` | (32,32,128,32) | `2026-12-27T05:23:48Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`a046b8e9`, `0.043/0.239`) | 32/32/32/32 (`✓`) |
| `olmo1_7b` (`allenai/OLMo-7B-0724-Instruct-hf`) | `primary_new_p24 [AI2-OLMo/MHA]` | (32,32,128,32) | `2026-12-27T03:54:26Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`74d7f616`, `0.047/0.274`) | 32/32/32/24 (`✓`) |
| `pleias_3b` (`PleIAs/Pleias-3b-Preview`) | `primary_new_p24 [PleIAs/GQA]` | (32,8,96,22) | `2026-12-27T04:42:09Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`4be28f09`, `0.035/0.230`) | 30/28/30/29 (`✓`) |
| `qwen25_3b` (`Qwen/Qwen2.5-3B-Instruct`) | `primary_new_p24 [Qwen/GQA]` | (16,2,128,36) | `2026-12-27T04:20:14Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`cde21cfc`, `0.030/0.221`) | 32/32/32/32 (`✓`) |
| `salamandra_2b` (`BSC-LT/salamandra-2b-instruct`) | `primary_new_p24 [BSC-LT/MHA]` | (16,16,128,24) | `2026-12-27T03:54:28Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`30ea15b4`, `0.023/0.161`) | 32/28/32/32 (`✓`) |
| `bloomz_3b` (`bigscience/bloomz-3b`) | `alibi_control [BigScience/MHA_ALiBi]` | (32,32,80,30) | `2026-12-27T06:20:50Z` | `eager_fallback:✓` / `✓` | `0/96` (`aff74c9c`, `0.041/0.272`) | 32/32/32/23 (`~`) |
| `gemma1_2b` (`unsloth/gemma-2b-it`) | `mqa_control [Google-Gemma1/MQA]` | (8,1,256,18) | `2026-12-27T04:13:37Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`463d5612`, `0.018/0.169`) | 31/20/31/20 (`~`) |
| `gemma2_2b_swa` (`unsloth/gemma-2-2b-it`) | `swa_control [Google-Gemma2/GQA_Softcap_SWA]` | (8,4,256,26) | `2026-12-27T04:03:31Z` | `eager_fallback:✓` / `✓` | `0/96` (`463d5612`, `0.018/0.169`) | 31/30/32/32 (`✓`) |
| `starcoder2_3b_swa` (`bigcode/starcoder2-3b`) | `swa_control [BigCode/GQA_SWA]` | (24,2,128,30) | `2026-12-27T06:33:00Z` | `triton_splitk_16:✓` / `✓` | `0/96` (`48f998cb`, `0.049/0.282`) | 32/28/32/32 (`✓`) |

---

## 3. Primary Rank-3 `Holm(3)`, Static `12`-Arm & `32`-Step Rollout Tomography

### Table 2. Externally Pre-Registered Rank-3 `EN × RU` `Holm(3)` (`0` Oracle Arms, Exact `2^G` Paired Sign-Flip, `G_min = 14`)

| Externally Pre-Registered Hypothesis (`EN × RU`, `seed = 20270426`, `0` Oracle Arms, `Holm(3)`) | Unit | `G` | Tier | Mean | Median | `SD` | `pos/neg/tie` | `p_raw` (`2^G`) | `p_Holm(3)` | `p_Bonf(3)` | Desc. `10k BCa 95% CI` (**NOT INF.**) | Decision (`α=0.05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1`: `KL_roll32(consensus_lam075) - KL_roll32(adakv_a25)` (`24×32=768` steps/arm) | `nats` | 17 | `CONFIRMATORY_GE14` | **`-0.074218`** | `-0.097447` | `0.1643` | 6/11/0 | `0.080017` | **`0.080017`** | `0.240051` | `[-0.1567, -0.0056]` | **FAIL TO REJECT H0** |
| `H2`: `[(inv_propR-pyr_propR)-(inv_fixedR-pyr_fixedR)]` (static `s=0` `#25 H1` repl.) | `nats` | 17 | `CONFIRMATORY_GE14` | **`+0.704137`** | `+0.407687` | `0.9137` | 13/4/0 | `0.003174` | **`0.006348`** | `0.009521` | `[+0.3409, +1.2044]` | **REJECT H0** |
| `H3`: `mean log(T_splitk_S8 / T_1cta_fused)` at **`K=4096`** *(isolated kernel)* | `log_latency_ratio` | 17 | `CONFIRMATORY_GE14` | **`-0.485839`** (`gm=0.615×`) | `-0.493299` | `0.1744` | 0/17/0 | `0.000015` | **`0.000046`** | `0.000046` | `[-0.5696, -0.4073]` | **REJECT H0** |

*Step-down order:* `H3` (`×3`, `p_raw=0.000015`, `p_Holm(3)=0.000046`, `17/17` LOLO `≤0.05`) → `H2` (`×2`, `p_raw=0.003174`, `p_Holm(3)=0.006348`, `17/17` LOLO `≤0.05`) → `H1` (`×1`, `p_raw=0.080017`, `p_Holm(3)=0.080017`, `2/17` LOLO `≤0.05`). Contrast matrix row rank `= 3` (descending singular values `σ = (2.0000, 1.4142, 1.4142)`, row norms `(√2, 2, √2)`, `0` shared columns — note linear row rank / disjoint column support establishes *algebraic* non-redundancy, **not** statistical independence across the same `G = 17` lineages; exact `2^G` sign-flip validity assumes joint coordinatewise sign-symmetry under `H_0`, while **Holm-Bonferroni step-down controls FWER under arbitrary dependence among `p`-values**). **Heterogeneous units & dual `H3` CIs:** Holm-Bonferroni operates strictly on exact lineage-level two-sided sign-flip `p`-values; `H1`/`H2` effect sizes are in `nats` and `H3` is in `log_latency_ratio` (isolated `K=4096` kernel scope). For `H3`, Table 2 reports the **lineage-level `10,000`-resample `BCa 95% CI`** (`[-0.5696, -0.4073]`), distinct from Table 4a's **lineage-level `10,000`-resample percentile bootstrap `95% CI`** over the `G = 17` per-lineage `mean_log_ratio` values (`mean log [-0.5665, -0.4043]`, `gm [0.5675, 0.6675]`; per-model `2,000`-resample paired block-bootstrap CIs are archived inside the empirical JSON). `10k BCa 95% CI` / Wilcoxon / Sign / HL are strictly descriptive (**`NOT INFERENTIAL`**). *(Discordance note on `H1`: descriptive `10k BCa 95% CI` `[-0.1567, -0.0056]` excludes `0` while exact `2^17` sign-flip fails to reject at `p_Holm = 0.080017` and `LOLO = 2/17`; the two procedures differ in construction and assumptions, and `H1`'s mean is pulled negative by `granite33_2b -0.4480`, `pleias_3b -0.2973`, and `qwen25_3b -0.2951`. `H1` is strictly a **non-rejection**, not positive evidence.)*

### Table 3a. Block-1 Static `s = 0` Deployable `12`-Arm Summary (`EN × RU` Primary `G = 17`)

| Block-1 Static `s = 0` Arm (`96` prompts/model, `G=17` Primary `G1` RoPE) | `Rect. DynamicCache / Nom-502` | Mean `KL_full` (nats) | Mean `ΔNLL_gold` | Mean `4-Cell Acc` | `retain_frac_kvh` | Head Jaccard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`shared_layer_502`** | `1.000×` | `2.6550` | `+2.9507` | `42.89%` | `79.76%` | `1.000` |
| **`per_kv_head_502`** | `1.000×` | `5.8017` | `+6.2999` | `8.39%` | `63.12%` | `0.333` |
| **`consensus_lam025_w32_avg5_502`** | `1.000×` | `5.0141` | `+5.4839` | `14.95%` | `73.78%` | `0.458` |
| **`consensus_lam05_w32_avg5_502`** | `1.000×` | `3.8711` | `+4.2770` | `25.98%` | `78.55%` | `0.588` |
| **`consensus_lam075_w32_avg5_502`** | `1.000×` | `2.9205` | `+3.2461` | `37.07%` | `81.33%` | `0.753` |
| **`pyramid_kv_shared_502`** | `1.000×` | `4.1078` | `+4.4771` | `30.27%` | `69.04%` | `1.000` |
| **`inv_pyramid_kv_shared_502`** | `1.000×` | `3.0158` | `+3.3242` | `38.05%` | `78.35%` | `1.000` |
| **`pyramid_kv_shared_propR_502`** | `1.000×` | `3.1072` | `+3.4256` | `39.58%` | `76.45%` | `1.000` |
| **`inv_pyramid_kv_shared_propR_502`** | `1.000×` | `2.7193` | `+3.0217` | `43.20%` | `79.76%` | `1.000` |
| **`pyramid_kv_shared_fixA_502`** | `1.000×` | `4.3115` | `+4.6920` | `25.00%` | `69.98%` | `1.000` |
| **`adakv_w32_avg5_a25_502`** | `1.806×` | `4.4739` | `+4.9254` | `17.95%` | `56.30%` | `0.243` |
| **`streaming_502`** | `1.000×` | `10.4335` | `+11.0832` | `0.00%` | `0.00%` | `1.000` |

### Table 3b. Support-Aligned `32`-Step Teacher-Forced Rollout & Pooled Kaplan-Meier Survival (`G = 17`)

| `32`-Step Rollout Arm (`24×32=768` steps/arm, `G=17` Primary `G1`, `n=408` pooled) | Mean `KL_roll32` | `s=0` `KL` | `s=31` `KL` | Early `KL_{0:15}` | Late `KL_{16:31}` | Drift `Late-Early` (`p_raw`) | Top-1 Agree | Pooled KM `med T` / `S_T(31)=P(T≥32)` (`Cens@32%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`consensus_lam075_w32_avg5_502`** | **`0.6970`** | `2.8902` | `0.4081` | `0.9275` | `0.4665` | `-0.4611` (`1.53e-05`) | `77.69%` | `0` / `0.0221` (`2.21%`) |
| **`adakv_w32_avg5_a25_502`** | **`0.7712`** | `4.6203` | `0.3910` | `1.0853` | `0.4572` | `-0.6281` (`1.53e-05`) | `75.87%` | `0` / `0.0123` (`1.23%`) |
| **`consensus_lam05_w32_avg5_502`** | **`0.7757`** | `3.8703` | `0.4132` | `1.0664` | `0.4850` | `-0.5814` (`1.53e-05`) | `75.95%` | `0` / `0.0123` (`1.23%`) |
| **`shared_layer_502`** | **`0.6813`** | `2.6295` | `0.4223` | `0.9018` | `0.4608` | `-0.4410` (`3.05e-05`) | `78.43%` | `0` / `0.0343` (`3.43%`) |
| **`pyramid_kv_shared_propR_502`** | **`0.7333`** | `3.1624` | `0.3764` | `0.9829` | `0.4837` | `-0.4992` (`4.58e-05`) | `78.30%` | `0` / `0.0343` (`3.43%`) |
| **`pyramid_kv_shared_502`** | **`0.8038`** | `4.1396` | `0.4006` | `1.1053` | `0.5024` | `-0.6029` (`3.05e-05`) | `77.51%` | `0` / `0.0294` (`2.94%`) |

*Synthesis:* At `32` teacher-forced continuation steps (`768` steps/arm/model), **`shared_layer_502` attains the lowest overall `KL_roll32` (`0.6813` nats)**, ahead of `consensus_lam075` (`0.6970`, drift `-0.4611`), `adakv_a25` (`0.7712`, drift `-0.6281`), and `consensus_lam05` (`0.7757`). Under static `s = 0` `2×2` PyramidKV decomposition, `inv_fixedR - pyr_fixedR = -1.0920` (`p_raw = 0.0416`), `inv_propR - pyr_propR = -0.3878` (`p_raw = 0.3097`), `pyr_propR - pyr_fixedR = -1.0006` (`p_raw = 4.58e-05`), and `inv_propR - inv_fixedR = -0.2965` (`p_raw = 0.0016`). **Survival notation (latent `T`):** Define latent first-disagreement step $T$, observed $\tau = \min(T, 32)$, and event indicator $\delta = \mathbf{1}[T < 32]$; Table 3b reports discrete Kaplan-Meier survival at the horizon **`S_T(31) = P(T ≥ 32)`** (= exact right-censored fraction at step `32`; pooled `n = 408 = 17 × 24` trajectories without lineage clustering). Pooled `median T = 0` indicates that **`≥ 50%`** of trajectories diverge on step `0` (concentrated early mass), **not** that every lineage fails at step `0` (for example, on `nemotron4_4b`: `consensus_lam075` has `km_median_tau = 12` [`cens32 = 0.3333`], while `shared_layer_502` has `km_median_tau = null` (median not reached by horizon; survival `> 0.5` through step `31`, `cens32 = 0.5417`). Complete `t = 0..31` survival curves are archived in `omri_paper26_sensitivity_and_stats.json`.

---

## 4. 2D Long-Context Split-K Crossover Map (`K ∈ {512, 1024, 2048, 4096} × S ∈ {1, 2, 4, 8, 16}`), Separate-Pass Profiler & E2E Decode Link

### Table 4a. Isolated `(H_q, H_kv, D)` FP16 CUDA 2D Split-K Crossover (`G = 17` Primary `G1` Models; All `OK` `n = 22` Archived in JSON)

*Aggregate `95% CI` column in Table 4a is computed via a **lineage-level `10,000`-resample percentile bootstrap** over the `G = 17` per-lineage `mean_log_ratio` values (`_bootstrap_mean_ci95(n_boot=10000)` in `omri_p26_02b_aggregate.py`), distinct from the per-model `2,000`-resample paired block bootstrap noted in the crossover JSON `scope` string.*

| `K` (`1`-Layer Isolated `(H_q,H_kv,D)` FP16 CUDA, `30` Replays/Model, `10k` Lineage Pct Boot CI, `G=17`) | `1cta_fused` `ms` | `S=1` `gm×` | `S=2` `gm×` | `S=4` `gm×` | **`S=8` `gm×` (`95% CI`)** | `S=16` `gm×` | `native_sdpa` `ms` | Desc. `S*(K)` Histogram | `# S* Beat 1CTA / SDPA` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`K=512`** | `0.258` | `1.189×` | `1.108×` | `1.108×` | **`1.112×`** (`[1.0450,1.1669]`) | `1.116×` | `0.325` | `S=1:1`, `S=2:3`, `S=4:6`, `S=8:4`, `S=16:3` | `1/17` / `10/17` |
| **`K=1024`** | `0.303` | `1.241×` | `1.034×` | `0.950×` | **`0.945×`** (`[0.8765,1.0005]`) | `0.955×` | `0.431` | `S=4:7`, `S=8:6`, `S=16:4` | `13/17` / `14/17` |
| **`K=2048`** | `0.407` | `1.340×` | `0.970×` | `0.788×` | **`0.741×`** (`[0.6847,0.7941]`) | `0.747×` | `0.690` | `S=4:2`, `S=8:10`, `S=16:5` | `17/17` / `17/17` |
| **`K=4096`** | `0.611` | `1.432×` | `0.940×` | `0.695×` | **`0.615×`** (`[0.5675,0.6675]`) | `0.613×` | `1.087` | `S=4:1`, `S=8:8`, `S=16:8` | `17/17` / `17/17` |

### Table 4b. Separate-Pass Untimed Custom Triton `torch.profiler` Kernel Breakdown (`K = 4096, S = 8`, `5` iters)

| Separate-Pass Untimed `torch.profiler` Kernel (`K=4096, S=8`, **`5`-iter cumulative `cuda_us_total`**, not comparable to Table 4a ms, `17/17` Primary `G1` Models) | Models Seen | Median `µs` (sum of `5` iters; `÷5` ≈/iter) | Mean `µs` (sum of `5` iters) |
| :--- | :---: | :---: | :---: |
| `_splitk_ragged_gqa_stage1_kernel` | `17` | `683.1` (`136.6`/iter) | `827.2` |
| `_splitk_ragged_gqa_stage2_kernel` | `17` | `20.5` (`4.1`/iter) | `19.9` |
| `Memcpy DtoD (Device -> Device)` | `17` | `15.0` (`3.0`/iter) | `14.7` |
| `_fused_ragged_scatter_append_kernel` | `17` | `14.1` (`2.8`/iter) | `13.8` |

*Full-Model E2E `16`-Token Interleaved Decode Link (`K = 502` vs `K = 1024`, `5` warmups + `20` replays at `K=502` / `15` replays at `K=1024`, `S_cap = 8`, Independent Per-Model Permutation Seeds):*
- **`K = 502` (`n = 17` primary `G1`):** `fused_append / v130_pyappend` median **`0.761×`**, `splitk_S8 / 1cta_fused` median **`1.033×`**, `splitk_S8 / native_sdpa` median **`1.139×`**, `adakv / shared` median **`1.0061×`**. *(Note: Table 5 displays `med(v131_splitk_fused_append_shared) / med(native_dynamic_cache_sdpa_shared)` across both primary and non-primary rows; `S_cap = 8` for all `v131_splitk_*` runs.)*
- **`K = 1024` (`n = 16/17` executed; 1 non-random low-VRAM skip at launch: `olmo1_7b` (`low_free_vram_185MiB`)):** `splitk_S8 / 1cta_fused` median **`1.040×`**, `splitk_S8 / native_sdpa` median **`1.187×`** (`min = 0.994×`; E2E reports medians, whereas isolated kernel `K = 1024` Table 4a `S = 8` lineage-level `10k` percentile bootstrap `95% CI` is `[0.8765, 1.0005]` — **borderline crosses `1.000`**).
- **5-Way Backing Storage (`S_cap = 8`, primary `G = 17`):** `1.000×` live KV payload (`17.65–251.00 MiB`) vs mean `1.0427×` total backing storage.

### Table 5. Per-Lineage Vectors Across All `22/22` Completed `OK` Checkpoints

| `family_id` (`grp` [`cont`=`primary_G_kv`]/`org`/`G1` [`ng`=non-primary]/`scorer`) | `H1` `Roll32 C075-Ada` | `H2` `Static 2×2 DiD` | `H3` `K=4K log(S8/1CTA)` *(kernel only; neg=faster, `gm×`)* | `S*(4096)` *(kernel `r/1CTA`)* | `Expl Roll32 C05-Ada` | `Expl Roll32 PyrPR-FixR` | `E2E K=502` `med(S8)/med(SDPA)` *(full model, `S_cap=8`)* | `E2E K=1024` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `amd_olmo_1b` (`new24/AI2-OLMo/ng/eager`) | **`+0.0922`** | **`+0.4886`** | **`-0.5189`** (`0.595×`) | `S=16` (`0.591×`) | `+0.1428` | `-0.0514` | `1.243×` | `✓` |
| `bloomz_3b` (`alibi/BigScience/ng/eager`) | **`+0.0274`** | **`+0.7024`** | **`-0.4860`** (`0.615×`) | `S=8` (`0.610×`) | `+0.0274` | `-0.0247` | skip | `skip` |
| `danube3_4b` (`cont/H2O/G1/eager`) | **`+0.1524`** | **`+1.5636`** | **`-0.8394`** (`0.432×`) | `S=16` (`0.387×`) | `+0.1708` | `-0.1115` | `0.733×` | `✓` |
| `deepseek_7b` (`cont/DeepSeek/G1/eager`) | **`+0.0452`** | **`+0.2800`** | **`-0.2064`** (`0.813×`) | `S=8` (`0.816×`) | `+0.1058` | `-0.0380` | `0.967×` | `✓` |
| `gemma1_2b` (`mqa/Google-Gemma1/ng/eager`) | **`+0.0000`** | **`+3.5308`** | **`-0.7271`** (`0.483×`) | `S=16` (`0.461×`) | `+0.0000` | `-0.3417` | `1.246×` | `✓` |
| `gemma2_2b_swa` (`swa/Google-Gemma2/G1/eager`) | **`-0.1683`** | **`+0.9856`** | **`-0.8734`** (`0.418×`) | `S=16` (`0.406×`) | `-0.1248` | `-0.1170` | skip | `skip` |
| `granite33_2b` (`cont/IBM/G1/eager`) | **`-0.4480`** | **`-0.1807`** | **`-0.4191`** (`0.658×`) | `S=16` (`0.624×`) | `-0.3036` | `-0.0588` | `1.132×` | `✓` |
| `kanana15_2b` (`new24/Kakao/G1/eager`) | **`-0.1034`** | **`+2.4254`** | **`-0.5277`** (`0.590×`) | `S=8` (`0.584×`) | `+0.0063` | `-0.1414` | `1.196×` | `✓` |
| `llama2_7b` (`new24/Meta-Llama2/G1/eager`) | **`-0.0062`** | **`-0.3231`** | **`-0.1895`** (`0.827×`) | `S=4` (`0.803×`) | `+0.1399` | `-0.0101` | `0.994×` | `✓` |
| `mistral_7b` (`cont/Mistral/G1/eager`) | **`+0.0232`** | **`+1.9981`** | **`-0.4197`** (`0.657×`) | `S=8` (`0.639×`) | `+0.0967` | `-0.1108` | `0.955×` | `✓` |
| `nemotron4_4b` (`cont/NVIDIA/G1/eager_fp32_attn`) | **`-0.0012`** | **`+1.3134`** | **`-0.4913`** (`0.612×`) | `S=16` (`0.599×`) | `+0.0226` | `-0.0372` | `1.303×` | `✓` |
| `olmo1_7b` (`new24/AI2-OLMo/G1/eager`) | **`-0.1028`** | **`+0.2612`** | **`-0.2325`** (`0.793×`) | `S=8` (`0.781×`) | `-0.0075` | `-0.1007` | `0.963×` | `skip` |
| `phi4_mini` (`cont/Microsoft/G1/eager`) | **`+0.0281`** | **`-0.2603`** | **`-0.5045`** (`0.604×`) | `S=16` (`0.587×`) | `+0.0328` | `+0.0009` | `1.129×` | `✓` |
| `pleias_3b` (`new24/PleIAs/G1/eager`) | **`-0.2973`** | **`+0.6452`** | **`-0.5575`** (`0.573×`) | `S=16` (`0.528×`) | `-0.1569` | `-0.0177` | `1.198×` | `✓` |
| `pythia_2p8b` (`cont/EleutherAI/G1/eager_fp32_attn`) | **`+0.1666`** | **`-0.3177`** | **`-0.4899`** (`0.613×`) | `S=8` (`0.610×`) | `+0.2803` | `+0.0077` | `1.273×` | `✓` |
| `qwen25_3b` (`new24/Qwen/G1/eager`) | **`-0.2951`** | **`+2.4191`** | **`-0.5271`** (`0.590×`) | `S=16` (`0.533×`) | `-0.2870` | `-0.1824` | `1.139×` | `✓` |
| `salamandra_2b` (`new24/BSC-LT/G1/eager`) | **`+0.0749`** | **`+0.4077`** | **`-0.4933`** (`0.611×`) | `S=16` (`0.576×`) | `+0.2733` | `-0.0834` | `1.262×` | `✓` |
| `sarashina22_3b` (`cont/SBIntuitions/G1/eager`) | **`-0.1008`** | **`+0.6375`** | **`-0.7935`** (`0.452×`) | `S=8` (`0.433×`) | `-0.0454` | `-0.0239` | `1.150×` | `✓` |
| `smollm3_3b` (`cont/HuggingFaceTB/G1/eager`) | **`-0.0974`** | **`+0.5348`** | **`-0.5788`** (`0.561×`) | `S=16` (`0.534×`) | `-0.0211` | `-0.0859` | `1.157×` | `✓` |
| `stablelm3_3b` (`cont/StabilityAI/G1/eager`) | **`-0.1915`** | **`+0.2542`** | **`-0.5665`** (`0.567×`) | `S=8` (`0.559×`) | `-0.1410` | `-0.0918` | `1.221×` | `✓` |
| `starcoder2_3b_swa` (`swa/BigCode/G1/eager`) | **`+0.0068`** | **`+0.3635`** | **`-0.4453`** (`0.641×`) | `S=16` (`0.615×`) | `+0.0230` | `-0.1010` | `0.961×` | `✓` |
| `yi15_6b` (`cont/01-AI/G1/eager`) | **`-0.1083`** | **`+0.3121`** | **`-0.4226`** (`0.655×`) | `S=8` (`0.641×`) | `-0.0903` | `-0.1143` | `1.011×` | `✓` |

---

## 5. Sensitivity Strata (Including `tokenizer_bank_collapsed_G1_rope` `G = 14` & `collapse_identical_shapes` `G = 12`)

### Table 6. Exploratory Sensitivity Strata (**Non-Confirmatory, Outside Primary `Holm(3)`**)

> **Exploratory Governance Legend:** Confirmatory status (`CONFIRMATORY_GE14`) applies **exclusively** to the single prespecified primary `G = 17` `G1_w1` RoPE cohort (Table 2, where `H2 p_Holm = 0.006348` and `H3 p_Holm = 4.58e-05` remain confirmed). Across **all `12` rows in Table 6** — including identical-membership no-ops (`zero_same_org_dedup_G1_rope`, `include_alibi_bloomz_G1_non_mqa`) and `tokenizer_bank_collapsed_G1_rope` (`G = 14`) — the JSON fields `confirmatory_tier = EXPLORATORY_NON_CONFIRMATORY` and `reject_holm3 = false` suppress confirmatory rejection by design (this is a stratum-tier flag, **not** a failed replication of Table 2); `EXPL-UNCORR-LT05` flags **within-stratum `p_Holm(3) ≤ 0.05`** (uncorrected across the `12` strata). Note `collapse_identical_shapes_G1_rope` (`G = 12`) groups on KV shape `(H_kv, D, L)` rather than kernel geometry `(H_q, H_kv, D)` (shared `(H_q, H_kv, D)` groups in primary `17`: `24x8x128` (`kanana15_2b`, `nemotron4_4b`, `phi4_mini`), `32x32x128` (`deepseek_7b`, `llama2_7b`, `olmo1_7b`), `32x32x80` (`pythia_2p8b`, `stablelm3_3b`)).

| Exploratory Sensitivity Stratum (**Non-Confirmatory, Outside Primary `Holm(3)`; Within-Stratum `p_Holm(3)`**) | `G` | `H1` `Roll32 C075-Ada` (`p_Holm`, Flag) | `H2` `Static 2×2 DiD` (`p_Holm`, Flag) | `H3` `K=4K logS8/1CTA` (`p_Holm`, Flag) |
| :--- | :---: | :---: | :---: | :---: |
| `tokenizer_bank_collapsed_G1_rope` | `14` | `-0.0621` (`0.2205`, `EXPL-NS`) | `+0.7800` (`0.0212`, `EXPL-UNCORR-LT05`) | `-0.4915` (`3.66e-04`, `EXPL-UNCORR-LT05`) |
| `collapse_identical_shapes_G1_rope` | `12` | `-0.0962` (`0.0835`, `EXPL-NS`) | `+0.6605` (`0.0078`, `EXPL-UNCORR-LT05`) | `-0.5052` (`0.0015`, `EXPL-UNCORR-LT05`) |
| `zero_same_org_dedup_G1_rope` | `17` | `-0.0742` (`0.0800`, `EXPL-NS`) | `+0.7041` (`0.0063`, `EXPL-UNCORR-LT05`) | `-0.4858` (`4.58e-05`, `EXPL-UNCORR-LT05`) |
| `drop_ai2_olmo_cluster_G1_rope` | `16` | `-0.0724` (`0.1081`, `EXPL-NS`) | `+0.7318` (`0.0090`, `EXPL-UNCORR-LT05`) | `-0.5017` (`9.16e-05`, `EXPL-UNCORR-LT05`) |
| `only_unmodified_fp16_eager_G1_rope` | `15` | `-0.0951` (`0.0352`, `EXPL-UNCORR-LT05`) | `+0.7316` (`0.0063`, `EXPL-UNCORR-LT05`) | `-0.4852` (`1.83e-04`, `EXPL-UNCORR-LT05`) |
| `continuity_11_G1_rope` | `11` | `-0.0483` (`0.4053`, `EXPL-NS`) | `+0.5577` (`0.0625`, `EXPL-NS`) | `-0.5211` (`0.0029`, `EXPL-UNCORR-LT05`) |
| `new_p24_candidates_only_G1_rope` | `6` | `-0.1217` (`0.1875`, `EXPL-NS`) | `+0.9726` (`0.1875`, `EXPL-NS`) | `-0.4213` (`0.0938`, `EXPL-NS`) |
| `include_alibi_bloomz_G1_non_mqa` | `17` | `-0.0742` (`0.0800`, `EXPL-NS`) | `+0.7041` (`0.0063`, `EXPL-UNCORR-LT05`) | `-0.4858` (`4.58e-05`, `EXPL-UNCORR-LT05`) |
| `include_alibi_bloomz_ungated_finite_non_mqa` | `18` | `-0.0686` (`0.0881`, `EXPL-NS`) | `+0.7040` (`0.0033`, `EXPL-UNCORR-LT05`) | `-0.4858` (`2.29e-05`, `EXPL-UNCORR-LT05`) |
| `include_swa_controls_G1_rope` | `19` | `-0.0749` (`0.0510`, `EXPL-NS`) | `+0.7010` (`0.0020`, `EXPL-UNCORR-LT05`) | `-0.5041` (`1.14e-05`, `EXPL-UNCORR-LT05`) |
| `all_finite_primary_rope_non_mqa` | `18` | `-0.0650` (`0.1122`, `EXPL-NS`) | `+0.6922` (`0.0037`, `EXPL-UNCORR-LT05`) | `-0.4877` (`2.29e-05`, `EXPL-UNCORR-LT05`) |
| `all_finite_primary_zero_same_org_dedup_rope` | `17` | `-0.0627` (`0.1472`, `EXPL-NS`) | `+0.7175` (`0.0053`, `EXPL-UNCORR-LT05`) | `-0.5027` (`4.58e-05`, `EXPL-UNCORR-LT05`) |

*Key sensitivity checks:* Collapsing shared tokenizer-rendered prompt banks (`dropped: ['olmo1_7b', 'smollm3_3b', 'stablelm3_3b']`) yields `G = 14` (`H1 = -0.0621, p_Holm = 0.2205`; `H2 = +0.7800, p_Holm = 0.0212`; `H3 = -0.4915, p_Holm = 3.66e-04`). Collapsing identical `(H_kv, D, L)` shapes (`G = 12 < 14`) yields `-0.0962 / +0.6605 / -0.5052`. Continuity-`11` vs new-`6` split: `H1 = -0.0483/-0.1217`, **`H2 = +0.5577 (p_Holm = 0.0625 NS) / +0.9726 (p_Holm = 0.1875 NS)`** (highlighting pooling dependence!), `H3 = -0.5211/-0.4213`. Unmodified `FP16` `eager`-only (`G = 15`): `H1 = -0.0951 (p_Holm = 0.0352, EXPL-UNCORR-LT05)`.

---

## 6. Limitations & Governance
1. **Isolated Kernel-Level Scope of `H3`:** `H3` measures single-layer isolated `(H_q, H_kv, D)` FP16 CUDA decode kernels at `K = 4096` (to avoid `T = 4096` eager prefill OOM on 7B models inside `14.56 GiB` VRAM); it must **not** be overstated as full-model E2E serving speedup or extrapolated to multi-batch Ampere/Hopper engines (`FlashInfer`, `vLLM`, `SGLang`).
2. **Uniform `EN × RU` Scope & Sequential Release Numbering:** `EN × ZH` was omitted uniformly across all `22/22` checkpoints to eliminate hardware-conditioned selection bias. Release numbering follows sequential project convention `1.3.1 → 1.3.2` (conventional SemVer 2.0.0 would alternatively label the new additive instrument `1.4.0`).
3. **Preprint Governance & Reproduction CLI:** Self-deposited on CERN Zenodo (`CC-BY-4.0` paper/data, `Apache-2.0` software); **not peer-reviewed**. External pre-registration DOI: [`10.5281/zenodo.25675222`](https://doi.org/10.5281/zenodo.25675222) (`2026-12-27T03:49:15Z`). Author declaration: zero touches to external Arkon repositories (enforced by post-publish audit checks). Repro CLI: `pip install "omri[scan]==1.3.2" && omri --model Qwen/Qwen2.5-3B-Instruct --dtype float16 --longctx-splitk-mri --out mri.json`. *(Note: `H3` LOLO fold `p_Holm(3) = 9.155e-05` reflects `G - 1 = 16` sign-flip floor `3 × 2/2^16` vs primary `G = 17` floor `3 × 2/2^17 = 4.578e-05`.)*

---

## Appendix A. Leave-One-Lineage-Out (`LOLO`) Robustness (`EN × RU` Primary `Holm(3)`)

- **`H1`:** `2/17` folds `p_Holm(3) ≤ 0.05` (`[0.034882, 0.159668]`).
- **`H2`:** `17/17` folds `p_Holm(3) ≤ 0.05` (`[0.003174, 0.012695]`).
- **`H3`:** `17/17` folds `p_Holm(3) ≤ 0.05` (`[0.000092, 0.000092]`).

| Hypothesis | Dropped `family_id` | `G - 1` | `pos/neg/tie` | Mean | Median | `p_raw` | `p_Holm(3)` | Flag |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1` | `danube3_4b` | 16 | 5/11/0 | `-0.088383` | `-0.099115` | `0.039154` | `0.039154` | `EXPL-UNCORR-LT05` |
| `H1` | `deepseek_7b` | 16 | 5/11/0 | `-0.081680` | `-0.099115` | `0.068176` | `0.068176` | `EXPL-NS` |
| `H1` | `granite33_2b` | 16 | 6/10/0 | `-0.050856` | `-0.051825` | `0.159668` | `0.159668` | `EXPL-NS` |
| `H1` | `kanana15_2b` | 16 | 6/10/0 | `-0.072392` | `-0.051825` | `0.108307` | `0.108307` | `EXPL-NS` |
| `H1` | `llama2_7b` | 16 | 6/10/0 | `-0.078469` | `-0.099115` | `0.081512` | `0.081512` | `EXPL-NS` |
| `H1` | `mistral_7b` | 16 | 5/11/0 | `-0.080304` | `-0.099115` | `0.073486` | `0.073486` | `EXPL-NS` |
| `H1` | `nemotron4_4b` | 16 | 6/10/0 | `-0.078780` | `-0.099115` | `0.080353` | `0.080353` | `EXPL-NS` |
| `H1` | `olmo1_7b` | 16 | 6/10/0 | `-0.072430` | `-0.051825` | `0.108093` | `0.108093` | `EXPL-NS` |
| `H1` | `phi4_mini` | 16 | 5/11/0 | `-0.080613` | `-0.099115` | `0.072418` | `0.072418` | `EXPL-NS` |
| `H1` | `pleias_3b` | 16 | 6/10/0 | `-0.060275` | `-0.051825` | `0.152588` | `0.152588` | `EXPL-NS` |
| `H1` | `pythia_2p8b` | 16 | 5/11/0 | `-0.089270` | `-0.099115` | `0.034882` | `0.034882` | `EXPL-UNCORR-LT05` |
| `H1` | `qwen25_3b` | 16 | 6/10/0 | `-0.060414` | `-0.051825` | `0.152496` | `0.152496` | `EXPL-NS` |
| `H1` | `salamandra_2b` | 16 | 5/11/0 | `-0.083536` | `-0.099115` | `0.059326` | `0.059326` | `EXPL-NS` |
| `H1` | `sarashina22_3b` | 16 | 6/10/0 | `-0.072557` | `-0.051825` | `0.107635` | `0.107635` | `EXPL-NS` |
| `H1` | `smollm3_3b` | 16 | 6/10/0 | `-0.072766` | `-0.053494` | `0.106995` | `0.106995` | `EXPL-NS` |
| `H1` | `stablelm3_3b` | 16 | 6/10/0 | `-0.066889` | `-0.051825` | `0.131744` | `0.131744` | `EXPL-NS` |
| `H1` | `yi15_6b` | 16 | 6/10/0 | `-0.072085` | `-0.051825` | `0.109039` | `0.109039` | `EXPL-NS` |
| `H2` | `danube3_4b` | 16 | 12/4/0 | `+0.650419` | `+0.359908` | `0.006348` | `0.012695` | `EXPL-UNCORR-LT05` |
| `H2` | `deepseek_7b` | 16 | 12/4/0 | `+0.730644` | `+0.471253` | `0.004608` | `0.009216` | `EXPL-UNCORR-LT05` |
| `H2` | `granite33_2b` | 16 | 13/3/0 | `+0.759438` | `+0.471253` | `0.002472` | `0.004944` | `EXPL-UNCORR-LT05` |
| `H2` | `kanana15_2b` | 16 | 12/4/0 | `+0.596560` | `+0.359908` | `0.006348` | `0.012695` | `EXPL-UNCORR-LT05` |
| `H2` | `llama2_7b` | 16 | 13/3/0 | `+0.768338` | `+0.471253` | `0.001587` | `0.003174` | `EXPL-UNCORR-LT05` |
| `H2` | `mistral_7b` | 16 | 12/4/0 | `+0.623262` | `+0.359908` | `0.006348` | `0.012695` | `EXPL-UNCORR-LT05` |
| `H2` | `nemotron4_4b` | 16 | 12/4/0 | `+0.666059` | `+0.359908` | `0.006348` | `0.012695` | `EXPL-UNCORR-LT05` |
| `H2` | `olmo1_7b` | 16 | 12/4/0 | `+0.731823` | `+0.471253` | `0.004517` | `0.009033` | `EXPL-UNCORR-LT05` |
| `H2` | `phi4_mini` | 16 | 13/3/0 | `+0.764416` | `+0.471253` | `0.001862` | `0.003723` | `EXPL-UNCORR-LT05` |
| `H2` | `pleias_3b` | 16 | 12/4/0 | `+0.707823` | `+0.359908` | `0.006012` | `0.012024` | `EXPL-UNCORR-LT05` |
| `H2` | `pythia_2p8b` | 16 | 13/3/0 | `+0.768004` | `+0.471253` | `0.001587` | `0.003174` | `EXPL-UNCORR-LT05` |
| `H2` | `qwen25_3b` | 16 | 12/4/0 | `+0.596954` | `+0.359908` | `0.006348` | `0.012695` | `EXPL-UNCORR-LT05` |
| `H2` | `salamandra_2b` | 16 | 12/4/0 | `+0.722665` | `+0.423473` | `0.005127` | `0.010254` | `EXPL-UNCORR-LT05` |
| `H2` | `sarashina22_3b` | 16 | 12/4/0 | `+0.708302` | `+0.359908` | `0.005951` | `0.011902` | `EXPL-UNCORR-LT05` |
| `H2` | `smollm3_3b` | 16 | 12/4/0 | `+0.714719` | `+0.359908` | `0.005646` | `0.011292` | `EXPL-UNCORR-LT05` |
| `H2` | `stablelm3_3b` | 16 | 12/4/0 | `+0.732261` | `+0.471253` | `0.004456` | `0.008911` | `EXPL-UNCORR-LT05` |
| `H2` | `yi15_6b` | 16 | 12/4/0 | `+0.728637` | `+0.471253` | `0.004730` | `0.009460` | `EXPL-UNCORR-LT05` |
| `H3` | `danube3_4b` | 16 | 0/16/0 | `-0.463743` | `-0.492275` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `deepseek_7b` | 16 | 0/16/0 | `-0.503301` | `-0.498889` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `granite33_2b` | 16 | 0/16/0 | `-0.490012` | `-0.498889` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `kanana15_2b` | 16 | 0/16/0 | `-0.483223` | `-0.492275` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `llama2_7b` | 16 | 0/16/0 | `-0.504359` | `-0.498889` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `mistral_7b` | 16 | 0/16/0 | `-0.489972` | `-0.498889` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `nemotron4_4b` | 16 | 0/16/0 | `-0.485501` | `-0.498889` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `olmo1_7b` | 16 | 0/16/0 | `-0.501675` | `-0.498889` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `phi4_mini` | 16 | 0/16/0 | `-0.484674` | `-0.492275` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `pleias_3b` | 16 | 0/16/0 | `-0.481363` | `-0.492275` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `pythia_2p8b` | 16 | 0/16/0 | `-0.485584` | `-0.498889` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `qwen25_3b` | 16 | 0/16/0 | `-0.483257` | `-0.492275` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `salamandra_2b` | 16 | 0/16/0 | `-0.485373` | `-0.497865` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `sarashina22_3b` | 16 | 0/16/0 | `-0.466612` | `-0.492275` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `smollm3_3b` | 16 | 0/16/0 | `-0.480026` | `-0.492275` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `stablelm3_3b` | 16 | 0/16/0 | `-0.480795` | `-0.492275` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |
| `H3` | `yi15_6b` | 16 | 0/16/0 | `-0.489794` | `-0.498889` | `0.000031` | `0.000092` | `EXPL-UNCORR-LT05` |

---

*Released with `OMRI v1.3.2` (`Apache-2.0` software, `CC-BY-4.0` paper/data; Preprint #26).*

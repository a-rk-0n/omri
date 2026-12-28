# OMRI Preprint #29 (`OMRI-TF4K-LLR-ROLLOUT`): Pilot-Calibrated `16`-Way `LLR`-Gated Template-Free `4K` Static & `16`-Step Rollout `2×2` PyramidKV Confirmation Using Frozen `OMRI v1.3.2`

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Frozen Software Under Test:** `OMRI v1.3.2` ([`10.5281/zenodo.25680366`](https://doi.org/10.5281/zenodo.25680366), `omri_bundle_sha256: 6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724`, **`0` modifications to `omri/` package code**; `Apache-2.0` software, `CC-BY-4.0` paper/data)  
**External Pre-Registration DOI (Published *Strictly Before* Any Locked-Cohort `#29` Experimental GPU Forward Pass; Excluding Disclosed Unregistered Pilot):** [`10.5281/zenodo.25718175`](https://doi.org/10.5281/zenodo.25718175) (Concept [`10.5281/zenodo.25718174`](https://doi.org/10.5281/zenodo.25718174), UTC **`2026-12-28T13:34:58Z`**, `prespec SHA-256: f9be84a3a14aa147cb21622418f79879aed373e68f7e397fbec988f658d3971c`, **`prereg_timestamp_violations = 0`**, first locked-cohort shard launch **`2026-12-28T13:42:23Z` [`+445 s` post-DOI]**, last launch `2026-12-28T21:04:38Z`)  
**Parent Study Disclosed:** **Same-cohort, fresh-prompt-seed follow-up** to Preprint `#28` ([`10.5281/zenodo.25714462`](https://doi.org/10.5281/zenodo.25714462); pre-reg [`10.5281/zenodo.25709684`](https://doi.org/10.5281/zenodo.25709684)) — **NOT** a fresh-model-lineage replication!  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status Disclosure:** Self-deposited CERN Zenodo scientific preprint; **not** peer-reviewed by an academic journal or conference. Multi-model LLM consilium reviews document internal methodological/arithmetic audits only. **`22/22` locked `[1.0B–4.5B]` pure-Transformer RoPE checkpoints (`10 MHA + 12 GQA`, FP16 parameter footprint `2.38–8.06 GiB`, peak VRAM `4.52–11.84 GiB`)** completed across `22` distinct ephemeral free-tier Google Colab **`1× Tesla T4 (sm_75, NO FlashAttention-2)`** sessions (`torch 2.14.1+cu130`, `CUDA 13.0`, pinned `transformers 5.20.2`, **`1` shared `pip_freeze_lines_sha256` `5355dd276fc2772a...`** [file w/ trailing LF: `f3f86bb413dc6941...`], backends: `eager`: `22`, **`0` layers / `0 B` CPU offload**, **`trust_remote_code = False`**, `max rollout16 step-0 static-vs-rollout KL diff = 0.00e+00`).

---

## Abstract

Preprint `#28` (`10.5281/zenodo.25714462`) transferred a `4`-shot exact first-token `argmax` retrieval gate (legacy `≥ 15/24 & ≥ 4/8` per genre) unpiloted onto template-free zero-shot `4K` prompts across `21/22` `OK` checkpoints (`1` Colab attrition on `qwen15_4b`, leaving `1/21` passing `raw_argmax`), rendering its confirmatory `Holm(2)` tests fail-closed `UNTESTABLE`. Here we execute an externally pre-registered (`10.5281/zenodo.25718175`, `0` timestamp violations; excluding the disclosed unregistered pilot), **same-cohort, fresh-prompt-seed re-test** (`seed_gate = 20290029`, `seed_eval = 20290129`) on strictly frozen unmodified **`OMRI v1.3.2`** (`10.5281/zenodo.25680366`, recovering `qwen15_4b` for **`22/22 OK`**) with three upgrades: (i) a **disjoint-checkpoint unregistered `6`-model outcome-blind pilot** (`5/6` attempted completed; `5/5` evaluable passed, `0` exact checkpoint overlap, `4/5` shared model-family ancestry disclosed in §1, `0` compressed arms) calibrating a **`16`-way symmetric-distractor `LLR_lse` gate (`G1_llr4k`, `M = 15` background-scrubbed distractors; `≥ 18/24`, `≥ 5/8` per genre, `LLR_lse ≥ 2.0` nats)**; (ii) a **full-rank-3 confirmatory `Holm(3)` family** (`α_FWER = 0.05`, `G_min = 14`, exact `2^G` two-sided sign-flip + directional concordance on `bank4k_sha256` clusters); and (iii) a new **`16`-step teacher-forced autoregressive rollout endpoint (`KL_roll16`, `max_total_len ≤ 4012 ≤ 4096`, `K = 1004` kept KV slots does not add to token length)** reusing Static `4K` prefills (`0` RoPE extrapolation).

- **Terms:** `pyr` = PyramidKV (front-heavy layer budget), `inv` = inverted PyramidKV (back-heavy layer budget), `fixedR` = constant recent window `R = 500`, `propR` = proportional recent window `R_l = ceil((K_l − 4)/2)`, `DiD = (inv_propR − pyr_propR) − (inv_fixedR − pyr_fixedR)`.

1. **Pilot & Cohort Delimiter-Competition Confirmation:** In the disjoint pilot (`Table 1`), `raw_argmax` averaged `11.4/24` with **`9.2/24` pure delimiter/whitespace top-1 failures** (`p_delim_top5 = 0.2609`), yet `P_16way > 0.50` averaged **`22.6/24`** (model-level `mean LLR_lse` range `+4.64..+8.88` nats; `mean LLR_mean = +10.39` nats). In the locked cohort (`22/22` `OK`), **`20/22` models passed primary `G1_llr4k`** (`12/22` strict) vs only **`1/22` under `#28`'s legacy `raw_argmax` gate** (`raw_argmax` mean `10.09/24`, `top1_delim_or_ws` mean `10.14/24`, `P_16way > 0.50` mean `20.50/24`, `mean LLR_lse = +5.95` nats). Collapsing the `2` Qwen checkpoints (`qwen3_4b` + `qwen15_4b`, shared `bank4k_sha256 = 72d20f3f`) yields **`G = 19` equally weighted clusters** (Tables 3–4; `n = 20` un-collapsed models in Table 5).
2. **Primary Full-Rank-3 Confirmatory `Holm(3)` (`3/3` Rejections at `α_FWER = 0.05`, `G = 19`):**
   - **`H1` (Static `4K`, `T = 3968, K = 1004 [25.30%]`, `2×2` DiD):** mean **`+0.344313` nats** (`16/3/0`, exact `2^19` `p_2s = 0.001453`, **`p_Holm(3) = 0.001999`** [monotone clip from `0.001453`]) — **`CONFIRMED_POSITIVE_STATIC_4K_PYR2X2_DID`**.
   - **`H2` (Static `4K`, `pyr_propR − pyr_fixedR`):** mean **`-0.417518` nats** (`1/18/0`, exact `2^19` `p_2s = 7.63e-06`, **`p_Holm(3) = 2.29e-05`**) — **`CONFIRMED_NEGATIVE_PROPR_REDUCES_KL_VS_FIXEDR`**.
   - **`H3` (Teacher-Forced `Rollout-16`, `12` prompts/model, `2×2` DiD):** mean **`+0.065168` nats** (approx. `5.25%` cross-weighted vs `n=20` `pyr_fixedR` `KL_roll16 = 1.2414`; `14/5/0`, binomial sign `p = 0.063568`, exact `2^19` `p_2s = 9.99e-04`, **`p_Holm(3) = 0.001999`**) — **`CONFIRMED_POSITIVE_ROLL16_4K_PYR2X2_DID`**. On the un-gated `all_OK` sensitivity (`G = 21`), results are directionally consistent (`H1 = +0.3092`, `H2 = -0.3768`, `H3 = +0.0594`, nominal `p_Holm(3) ≤ 0.001751`; **strictly non-confirmatory by lock, `reject_holm3 = False`**).
3. **Exploratory `10`-Test Family (`E1–E6b`), A-Priori `TOST` (`E8`) & Architecture Contrasts:** Only `E3a` (`roll16 pyr_propR − pyr_fixedR = -0.0621`, `p_Holm(10) = 0.001167`) and `E5 (CODE)` (`+0.5633`, `p_Holm(10) = 8.01e-04`) survive `Holm(10)`. At primary a-priori absolute `TOST` margin `±0.15` nats (`~4%` of static `KL` vs `~12%` of rollout `KL` — *not* scale-normalized), **Rollout-16 `inv_propR − pyr_propR` (`E3b`) achieves exploratory equivalence (`p_TOST = 0.009626`)**, whereas **Static `E1` does NOT (`p_TOST = 0.154961`, passing only secondary `±0.25`)**. On pure gated `10 × 6` clusters, observational `GQA − MHA` gives `E6a` static `+0.3094` (`p = 0.114261`) and `E6b` roll16 `+0.0131` (`p = 0.779845`) — **`INCONCLUSIVE — EQUIVALENCE NOT ESTABLISHED` (no `TOST` run on `E6`)**.

---

## 1. Pre-Registration Governance, Same-Cohort Provenance & Contamination Audits

- **Same-Cohort, Fresh-Prompt-Seed Design, Prior-Info Disclosure & Chronology:** Preprint `#29` evaluates the **same `22` locked `[1.0B–4.5B]` checkpoints** as Preprint `#28` (`10.5281/zenodo.25714462`), **NOT** unseen model lineages; `#28`'s exploratory `propR − fixedR` observation on these checkpoints informed `#29`'s choice of `H2`, so `#29` is a pre-registered **same-cohort re-test** with fresh prompt seeds (`gate = 20290029`, `eval = 20290129`; `BCa` bootstrap RNG base = `20290129` + `n`). All `6` pilot checkpoints (`HuggingFaceTB/SmolLM3-3B, Qwen/Qwen2.5-3B-Instruct, allenai/OLMo-1B-0724-hf, kakaocorp/kanana-1.5-2.1b-instruct-2505, stabilityai/stable-code-3b, stabilityai/stablelm-3b-4e1t`) have zero exact checkpoint overlap with Table 2 and were excluded from all downstream analyses; **however, `4/5` completed pilot models share organizational/family ancestry with Table 2** (`OLMo`, `StableLM`, `Qwen`, `SmolLM` — checkpoint-disjoint, *not* lineage-independent). The unregistered pilot ran prior to registration (timestamp `2026-12-28T13:25:28Z`), then `omri_paper29_prespec.json` was frozen and published as `10.5281/zenodo.25718175` (`2026-12-28T13:34:58Z`), `+445 s` strictly before the first locked-cohort experimental GPU shard launch (`2026-12-28T13:42:23Z`). Symmetric `M = 15` distractor scrubbing verified `0` distractor token-ID leaks in `prefix_ids + query_ids`.
- **Shingle & Pretraining-Contamination Audits:** Word `13`-gram Jaccard vs `#22–#27` ledgers is `0.0000–0.0000` (mean `0.0000`); within-bank pairwise mean is `0.00151` (`max = 0.0261`). Sampling `PROSE` from the same pinned `1,774`-paragraph `Salesforce/wikitext` `wikitext-2-raw-v1` `test/0.parquet` split (`SHA-256: 5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`) yields cross-study word `13`-gram Jaccard vs `#28`: bank-maximum range **`0.0455–0.0761`** (mean-of-max `0.0593`, mean-of-means `0.0181`; pilot bank-max vs `#28`: `0.0371–0.0535`). `WikiText-2` test text is widely present in LLM pretraining corpora; `0.0000` vs `#22–#27` ledgers does *not* certify pretraining decontamination.
- **Pre-GPU Step-Down `Holm(3)` Monte Carlo Power Table (`2,500` draws, locked in `10.5281/zenodo.25718175`):**

| `G` (`bank4k_sha256`) | Assumed `(d_H1, d_H2, d_H3)` | `H1` Power (`Holm(3)`) | `H2` Power (`Holm(3)`) | `H3` Power (`Holm(3)`) |
| :---: | :---: | :---: | :---: | :---: |
| `21` | `[0.6, 0.9, 0.6]` | `0.690` | `0.952` | `0.681` |
| `18` | `[0.6, 0.9, 0.6]` | `0.602` | `0.892` | `0.604` |
| `16` | `[0.6, 0.9, 0.6]` | `0.508` | `0.846` | `0.524` |
| `14` | `[0.6, 0.9, 0.6]` | `0.433` | `0.752` | `0.421` |
| `21` | `[0.75, 0.9, 0.75]` | `0.880` | `0.961` | `0.879` |

- **Provenance Digests (`SHA-256`):** `prespec = f9be84a3a14aa147cb21622418f79879aed373e68f7e397fbec988f658d3971c` · `pilot = 2ac995a3e4ef8313f40fce70a2b4f0b5945e331cfba4c48fbb276d2e8c8556ee` · `prereg_doi = 10.5281/zenodo.25718175` · `omri_bundle = 6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724` · `wikitext2_parquet = 5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` · `empirical = ab883b11fa18b0e00b7017118b158761e47ec7bab680c3a2666958beeea7ed25` · `sensitivity = 9c7b24c215f18973a81a8846c5729d6abbaa585f068221914e8fe7ab39776645` · `verifier_py = 5911d629c2ded0bc43eaf45ff471a48e6406bf811e991404209af720185c0bc1` · `pip_freeze_lines = 5355dd276fc2772ad89617063f4d92590ee6f0a3e45533a99d8d83deabbb9c93` · `pip_freeze_file = f3f86bb413dc69410117c84285d01fae0f3959453112339f029e3453de2ff242`

---

## 2. Disjoint Unregistered Pilot & Locked Cohort Roster (`raw_argmax` vs `G1_llr4k`)

### Table 1. Disjoint Unregistered Outcome-Blind Pilot (`5/6` Attempted Completed; `5/5` Evaluable Passed `G1_llr4k`; `0` Compressed Arms)

| Disjoint Unregistered Pilot Model (`seed = 20290001`, `0` Compressed Arms) | Group | `raw_argmax /24` (`#28` legacy) | `16-way rank-1 /24` | `P_16way > 0.50 /24` (`P/C/J`) | `top1_delim_or_ws /24` | `p_delim_top5` | `mean LLR_lse` (nats) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen25_3b` (`Qwen/Qwen2.5-3B-Instruct`) | `GQA` | `12/24` | `22/24` | **`22/24`** (`7/7/8`) | `7/24` | `0.2913` | `+8.8812` |
| `smollm3_3b` (`HuggingFaceTB/SmolLM3-3B`) | `GQA` | `9/24` | `23/24` | **`22/24`** (`6/8/8`) | `10/24` | `0.3217` | `+6.2460` |
| `olmo_1b_0724` (`allenai/OLMo-1B-0724-hf`) | `MHA` | `9/24` | `23/24` | **`22/24`** (`7/8/7`) | `13/24` | `0.2424` | `+4.6422` |
| `stable_code_3b` (`stabilityai/stable-code-3b`) | `MHA` | `11/24` | `23/24` | **`23/24`** (`8/8/7`) | `10/24` | `0.2144` | `+5.3868` |
| `stablelm_3b_4e1t` (`stabilityai/stablelm-3b-4e1t`) | `MHA` | `16/24` | `24/24` | **`24/24`** (`8/8/8`) | `6/24` | `0.2345` | `+6.4258` |
| `kanana15_2b` (`kakaocorp/kanana-1.5-2.1b-instruct-2505`) | `GQA` | `—` | `—` | `ERROR` | `—` | `—` | `transformers 5.20.2 strict head-size validation (1792 % 24 != 0)` |

### Table 2. Locked `22`-Model Cohort: `G1_llr4k` vs Legacy `raw_argmax`, Delimiter Failures & `H1 / H2 / H3`

| `family_id` (`model_id`) | Org / Group (`H2` Role) | (`H_q`,`H_kv`,`D`,`L`) `GiB` | `bank4k[:8]` / `be` | `G1_llr4k` (`P_16>0.5`, `LLR_lse`, raw, delim) | `H1` Static `4K DiD` | `H2` `pyr_propR−fixedR` | `H3` `Roll16 DiD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `danube3_4b` (`h2oai/h2o-danube3-4b-chat`) | `H2Oai` / **`GQA`** (`Pure`) | (32,8,120,24) `7.38` | `4f404230` / `eager` | `24/24` (`+7.47`, raw `14`, delim `8`, `✓S`) | **`+0.6682`** | `-0.6580` | `-0.0272` |
| `exaone40_1p2b` (`LGAI-EXAONE/EXAONE-4.0-1.2B`) | `LGAI` / **`GQA`** (`Pure`) | (32,8,64,30) `2.38` | `f753a519` / `eager` | `20/24` (`+5.07`, raw `9`, delim `11`, `✓`) | **`+0.6106`** | `-0.5163` | `+0.1742` |
| `falcon3_3b` (`tiiuae/Falcon3-3B-Instruct`) | `TII_UAE` / **`GQA`** (`Pure`) | (12,4,256,22) `6.01` | `ec709e19` / `eager` | `22/24` (`+6.94`, raw `12`, delim `11`, `✓S`) | **`+0.9762`** | `-0.9558` | `+0.0635` |
| `glm_edge_4b` (`THUDM/glm-edge-4b-chat`) | `ZhipuAI` / **`GQA`** (`Pure`) | (24,6,128,40) `8.06` | `dbf8e93d` / `eager` | `24/24` (`+9.01`, raw `11`, delim `7`, `✓S`) | **`+0.9728`** | `-1.0044` | `+0.1339` |
| `granite33_2b` (`ibm-granite/granite-3.3-2b-instruct`) | `IBM` / **`GQA`** (`Pure`) | (32,8,64,40) `4.72` | `115522aa` / `eager` | `24/24` (`+8.51`, raw `11`, delim `9`, `✓S`) | **`+0.0195`** | `-0.2944` | `+0.0737` |
| `hunyuan_4b` (`tencent/Hunyuan-4B-Instruct`) | `Tencent` / **`GQA`** (`Pure`) | (32,8,128,36) `7.86` | `3b19a5ba` / `eager` | `22/24` (`+6.89`, raw `8`, delim `15`, `✓S`) | **`+0.0063`** | `+0.0149` | `-0.0125` |
| `llama32_3b` (`unsloth/Llama-3.2-3B-Instruct`) | `Meta` / **`GQA`** (`Pure`) | (24,8,128,28) `5.98` | `4c132918` / `eager` | `23/24` (`+7.55`, raw `13`, delim `8`, `✓S`) | **`+0.5246`** | `-0.6057` | `+0.0626` |
| `phi4_mini` (`microsoft/Phi-4-mini-instruct`) | `Microsoft` / **`GQA`** (`Pair`) | (24,8,128,32) `7.14` | `7e86fd26` / `eager` | `24/24` (`+8.65`, raw `17`, delim `6`, `✓SR`) | **`-0.3400`** | `-0.2010` | `+0.0392` |
| `pleias_3b` (`PleIAs/Pleias-3b-Preview`) | `PleIAs` / **`GQA`** (`Pure`) | (32,8,96,22) `5.98` | `20c5f781` / `eager` | `19/24` (`+2.17`, raw `3`, delim `18`, `✓`) | **`+0.0443`** | `-0.0491` | `+0.0472` |
| `qwen3_4b` (`Qwen/Qwen3-4B`) | `Alibaba` / **`GQA`** (`Pair`) | (32,8,128,36) `7.49` | `72d20f3f` / `eager` | `24/24` (`+9.76`, raw `11`, delim `8`, `✓S`) | **`+1.4310`** | `-1.3930` | `+0.1367` |
| `sarashina22_3b` (`sbintuitions/sarashina2.2-3b-instruct-v0.1`) | `SBIntuitions` / **`GQA`** (`Pure`) | (16,8,160,32) `6.25` | `80572139` / `eager` | `24/24` (`+8.39`, raw `14`, delim `9`, `✓S`) | **`+0.8141`** | `-0.7147` | `+0.1253` |
| `to_fox1_1p6b` (`tensoropera/Fox-1-1.6B-Instruct-v0.1`) | `TensorOpera` / **`GQA`** (`Pure`) | (16,4,128,32) `3.10` | `515522ef` / `eager` | `19/24` (`+4.15`, raw `7`, delim `13`, `✓`) | **`+0.0176`** | `-0.1177` | `+0.0788` |
| `ds_coder_1p3b` (`deepseek-ai/deepseek-coder-1.3b-instruct`) | `DeepSeek` / **`MHA`** (`Pure`) | (16,16,128,24) `2.51` | `142d4dfb` / `eager` | `16/24` (`+3.28`, raw `6`, delim `11`, `✗`) | **`-0.0486`** | `+0.0216` | `+0.0082` |
| `llmjp3_3p7b` (`llm-jp/llm-jp-3-3.7b-instruct`) | `NII_LLMJP` / **`MHA`** (`Pure`) | (24,24,128,28) `7.05` | `f32b6268` / `eager` | `23/24` (`+5.59`, raw `9`, delim `7`, `✓S`) | **`-0.0461`** | `-0.0505` | `-0.0311` |
| `mellum_4b_py` (`JetBrains/Mellum-4b-sft-python`) | `JetBrains` / **`MHA`** (`Pure`) | (24,24,128,30) `7.49` | `da7ef88c` / `eager` | `20/24` (`+4.38`, raw `7`, delim `16`, `✓`) | **`-0.1265`** | `-0.0177` | `-0.0478` |
| `minichat_3b` (`GeneZC/MiniChat-3B`) | `GeneZC` / **`MHA`** (`Pure`) | (24,24,128,24) `5.63` | `0e8ee65c` / `eager` | `0/24` (`-3.57`, raw `0`, delim `21`, `✗`) | **`+0.0005`** | `-0.0007` | `+0.0002` |
| `olmo2_1b` (`allenai/OLMo-2-0425-1B-Instruct`) | `AI2` / **`MHA`** (`Pure`) | (16,16,128,16) `2.77` | `6fe8b9ac` / `eager` | `24/24` (`+8.31`, raw `13`, delim `8`, `✓S`) | **`+0.4445`** | `-0.4466` | `+0.2672` |
| `phi35_mini` (`microsoft/Phi-3.5-mini-instruct`) | `Microsoft` / **`MHA`** (`Pair`) | (32,32,96,32) `7.12` | `c03ef1ef` / `eager` | `19/24` (`+6.19`, raw `14`, delim `5`, `✓`) | **`+0.4358`** | `-0.6314` | `+0.0501` |
| `qwen15_4b` (`Qwen/Qwen1.5-4B-Chat`) | `Alibaba` / **`MHA`** (`Pair`) | (20,20,128,40) `7.36` | `72d20f3f` / `eager` | `20/24` (`+6.30`, raw `12`, delim `4`, `✓`) | **`+0.2810`** | `-0.5541` | `+0.0157` |
| `salamandra_2b` (`BSC-LT/salamandra-2b-instruct`) | `BSC` / **`MHA`** (`Pure`) | (16,16,128,24) `4.20` | `c3899938` / `eager` | `22/24` (`+5.13`, raw `10`, delim `10`, `✓S`) | **`+0.1100`** | `-0.1783` | `-0.0038` |
| `smollm2_1p7b` (`HuggingFaceTB/SmolLM2-1.7B-Instruct`) | `HuggingFaceTB` / **`MHA`** (`Pure`) | (32,32,64,24) `3.19` | `69e9adc0` / `eager` | `18/24` (`+4.83`, raw `12`, delim `9`, `✓`) | **`+0.4875`** | `-0.4356` | `+0.1288` |
| `stablelm2_1p6b` (`stabilityai/stablelm-2-1_6b-chat`) | `StabilityAI` / **`MHA`** (`Pure`) | (32,32,64,24) `3.06` | `3f5eed9f` / `eager` | `20/24` (`+5.97`, raw `9`, delim `9`, `✓`) | **`+0.0665`** | `-0.0969` | `+0.0399` |

*Table 2 Legend:* Gate badge shows `P_16way > 0.50` count `/24` (`mean LLR_lse` in nats, legacy `#28` `raw_argmax /24`, `top1_delim_or_ws /24`, flags: `✓` passes primary `G1_llr4k` [`≥ 18/24`, `≥ 5/8` each genre, `LLR_lse ≥ 2.0`], `S` strict [`≥ 21/24 & ≥ 6/8 & LLR_lse ≥ 4.0`], `R` legacy `#28` `raw_argmax ≥ 15/24 & ≥ 4/8`). `H2 Role = Pure` denotes the `18` strictly architecture-pure models (`1:1` bijection across `model_id`, `bank4k_sha256`, `tokenizer_sha256`, `canonical_org`; `Pair` marks cross-architecture pairs `Microsoft` and `Alibaba`). Because `G1_llr4k` removes `2` low-retrieval checkpoints (`ds_coder_1p3b 16/24`, `minichat_3b 0/24`), **`n = 20` models pass**; collapsing the mixed-architecture Alibaba pair sharing `bank4k_sha256 = 72d20f3f` (`qwen3_4b [GQA, H1=+1.4310]` + `qwen15_4b [MHA, H1=+0.2810]`, cluster mean `+0.8560`) yields **`G = 19` equally weighted clusters**. Note `hunyuan_4b` (`+0.0149`) is the sole `1/18` positive `H2` exception among passing clusters. Across all `n = 22` `OK` models, `Spearman ρ(LLR_lse, H1) = 0.491` (`p = 0.021920`), flagging potential gate-selection inflation; un-gated `all_OK` (`G = 21`) in Table 6 mitigates this concern.

---

## 3. Primary Full-Rank-3 Confirmatory `Holm(3)` Results (`G1_llr4k`-Passing Clusters)

### Table 3. Primary Confirmatory Readout (`α_FWER = 0.05`, `G_min = 14`, Sole Clustering Key `bank4k_sha256`)

| Primary Confirmatory Hypothesis (`Full-Rank Holm(3)`, `α_FWER = 0.05`, `G_min = 14`, `bank4k_sha256`) | Units | Mean (nats) | Med (`SD`) | `pos/neg/tie` (sign `p`) | Exact `2^G` `p_2s` | **`p_Holm(3)`** | Seeded `BCa 95% CI` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`H1`: Static `4K` `2×2` PyramidKV DiD** (`exp > 0`) | `G = 19` | `+0.344313` | `+0.4358` (`0.4024`) | 16/3/0 (`0.004425`) | `0.001453` (`762/524,288`) | **`0.001999`** | `[+0.1655, +0.5231]` | **`CONFIRMED_POSITIVE_STATIC_4K_PYR2X2_DID`** |
| **`H2`: Static `4K` `pyr_propR − pyr_fixedR`** (`exp < 0`) | `G = 19` | `-0.417518` | `-0.4356` (`0.3424`) | 1/18/0 (`7.63e-05`) | `7.63e-06` (`4/524,288`) | **`2.29e-05`** | `[-0.5796, -0.2787]` | **`CONFIRMED_NEGATIVE_PROPR_REDUCES_KL_VS_FIXEDR`** |
| **`H3`: Rollout-16 `4K` `2×2` PyramidKV DiD** (`exp > 0`) | `G = 19` | `+0.065168` | `+0.0626` (`0.0777`) | 14/5/0 (`0.063568`) | `9.99e-04` (`524/524,288`) | **`0.001999`** | `[+0.0349, +0.1044]` | **`CONFIRMED_POSITIVE_ROLL16_4K_PYR2X2_DID`** |

*Table 3 Estimands, Exact Step-Down Fractions & Assumptions:* Post-hoc algebraic identity check (outside `Holm(3)`): `H1 = E1 − E2 = (+0.010460) − (-0.333853) = +0.344313` nats. Contrast matrix has full row rank `3` across `8` disjoint endpoint columns (`0` oracle arms; full row rank does *not* imply statistical independence across `H1`, `H2`, `H3`). Exact step-down `Holm(3)` fractions (`2^19 = 524,288`, two-sided exact `p` + required directional sign concordance): (1) `H2`: `3 × 4 / 524,288 = 12 / 524,288 = 2.29e-05`; (2) `H3`: `max(12, 2 × 524) / 524,288 = 1,048 / 524,288 = 0.001999`; (3) `H1`: `max(1,048, 762) / 524,288 = 1,048 / 524,288 = 0.001999` (monotone clip raises `H1` from `762/524,288 = 0.001453`). Exact sign-flip tests require invariance under **independent clusterwise sign reversals** under the null (shared training ancestry remains a potential dependence source despite distinct prompt-bank hashes; prompts are fixed, so inference targets model variation only). Note `H3` is a modest `+0.0652` nats (cross-weighted `~5.25%` of `n=20` `pyr_fixedR` `KL_roll16`) with exact binomial sign `p = 0.063568` (`14/5/0`; magnitude-driven rejection, `5` negative clusters). `LOLO` (**Leave-One-Cluster-Out** dependent jackknife influence checks): `H1`: `19/19` folds unadj. `p ≤ 0.05`, mean `[+0.3092, +0.3823]`, max `p = 0.002907`; `H2`: `19/19` folds unadj. `p ≤ 0.05`, mean `[-0.4415, -0.3849]`, max `p = 1.53e-05`; `H3`: `19/19` folds unadj. `p ≤ 0.05`, mean `[+0.0539, +0.0714]`, max `p = 0.001999`.

---

## 4. Locked `10`-Test Exploratory Family (`E1–E6b`) & A-Priori `TOST` (`E8`)

### Table 4a. Locked Non-Confirmatory `10`-Test Family (`G1_llr4k`-Passing Units; `BH-FDR` & Step-Down `Holm(10)`)

| Pre-Specified Exploratory Test (*NON-CONFIRMATORY*, `G1_llr4k`-Passing Units) | Units | Est. (nats) | Med / `g` | `pos/neg/tie` or `num/den` | Exact `p_2s` | `10`-Test `q_BH` / `p_Holm(10)` | `95% CI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1`: Static `inv_propR − pyr_propR` | `G = 19` | `+0.010460` | `-0.1140` | 8/11/0 | `0.938335` | `0.938335` / `1.000000` | `[-0.2351, +0.2755]` |
| `E2`: Static `inv_fixedR − pyr_fixedR` | `G = 19` | `-0.333853` | `-0.4036` | 4/15/0 | `0.087112` | `0.174225` / `0.522675` | `[-0.6574, +0.0488]` |
| `E3a`: Rollout-16 `pyr_propR − pyr_fixedR` | `G = 19` | `-0.062072` | `-0.0669` | 2/17/0 | `1.30e-04` | `6.48e-04` / `0.001167` | `[-0.0898, -0.0394]` |
| `E3b`: Rollout-16 `inv_propR − pyr_propR` | `G = 19` | `+0.023001` | `+0.0125` | 11/8/0 | `0.649117` | `0.927309` / `1.000000` | `[-0.0561, +0.1356]` |
| `E4`: Static `consensus_0.75 − shared_layer` | `G = 19` | `-0.004400` | `+0.0197` | 10/9/0 | `0.929482` | `0.938335` / `1.000000` | `[-0.0830, +0.1010]` |
| `E5 (PROSE)`: Static `4K DiD` | `G = 19` | `+0.307088` | `+0.0443` | 12/7/0 | `0.056797` | `0.141993` / `0.397579` | `[+0.0417, +0.6227]` |
| `E5 (CODE)`: Static `4K DiD` | `G = 19` | `+0.563341` | `+0.5619` | 16/3/0 | `8.01e-05` | `6.48e-04` / `8.01e-04` | `[+0.3483, +0.7661]` |
| `E5 (JSONLOG)`: Static `4K DiD` | `G = 19` | `+0.162509` | `+0.1637` | 13/6/0 | `0.033463` | `0.111542` / `0.267700` | `[+0.0266, +0.2936]` |
| `E6a`: Pure `GQA − MHA` on `H1` Static DiD | `10×6` | `+0.309442` | `g=0.812` | `915/8,008` | `0.114261` | `0.190435` / `0.571304` | `[+0.0126, +0.6061]` |
| `E6b`: Pure `GQA − MHA` on `H3` Rollout-16 DiD | `10×6` | `+0.013071` | `g=0.141` | `6,245/8,008` | `0.779845` | `0.938335` / `1.000000` | `[-0.0839, +0.0985]` |

### Table 4b. Pre-Registered `E8` A-Priori Shifted Exact Sign-Flip `TOST` Equivalence (Primary Margin `±0.15` nats)

| A-Priori `E8` Shifted Exact Sign-Flip `TOST` (*Primary Margin Locked Pre-GPU: `±0.15` nats; Exploratory, Separate from `10`-Test Family*) | `G` | Mean (nats) | `90% Boot CI` | `±0.10` (sec.) | **`±0.15` (primary)** | `±0.25` (sec.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1`: Static `inv_propR − pyr_propR` | `19` | `+0.01046` | `[-0.2017, +0.2257]` | `0.255678` (`NO`) | **`0.154961` (`NO`)** | `0.044607` (`EQ`) |
| `E3b`: Rollout-16 `inv_propR − pyr_propR` | `19` | `+0.02300` | `[-0.0528, +0.1043]` | `0.065607` (`NO`) | **`0.009626` (`EQ`)** | `2.48e-04` (`EQ`) |

*Table 4 Note on Observational Architecture & `TOST` Tests:* `E8` computes shifted exact one-sided sign-flip tails `p_low = P_flip(sum(X+b) ≥ obs)` and `p_high = P_flip(sum(b−X) ≥ obs)`, taking `max(p_low, p_high)` (assuming independent clusterwise sign symmetry at each boundary; separate exploratory check outside `Holm(10)`, fixed in absolute nats rather than scaled to baseline `KL`). On `E6a` (`10×6` gated pure clusters, `C(16,10) = 8,008` permutations), the governing exact permutation gives `p = 0.114261` (the bootstrap `95% CI` is descriptive only and not a test–CI dual of the permutation test; no `TOST` was run on `E6`, **`INCONCLUSIVE — EQUIVALENCE NOT ESTABLISHED`**). **Sensitivity disclosure:** on un-gated `all_OK` pure `10 × 8` clusters (`C(18,10) = 43,758`), `E6a` yields `+0.3544` nats (`p_2s = 0.042895` [`1,877/43,758`]), which **fails `10`-test correction** (`q_BH = 0.107238`, `p_Holm(10) = 0.342606`). In `E6c` on gated `10×6` pure clusters, size-stratified `< 5.0` vs `≥ 5.0 GiB` exact permutations give `H1` `weighted Δ = +0.3437` (`p = 0.138095`), `H3` `weighted Δ = +0.0541` (`p = 0.222222`); continuous FP16-size-adjusted OLS gives `H1 β_GQA = +0.3145 ± 0.2016` (`p = 0.132777`), `H3 β_GQA = +0.0447 ± 0.0383` (`p = 0.267115`); continuous `log2(H_q/H_kv)` **Spearman rank correlations** across `n = 20` gated models (noting `MHA` ties at `0`) are `H1 ρ = 0.209` (`p = 0.375232`) and `H3 ρ = 0.268` (`p = 0.247015`).

---

## 5. Static `4K` (`6` Arms) & Teacher-Forced `Rollout-16` (`5` Arms + Pooled `KM P(τ ≥ 16)`)

### Table 5a. Static `s = 0` `4K` (`T = 3968, K = 1004`) Arm Panel (`n = 20` Un-Collapsed `G1_llr4k`-Passing Models)

| Static `s = 0` Arm (`n = 20` `G1_llr4k`-Passing Models, Un-Collapsed; `T = 3968, K = 1004 [25.30%]`) | Mean `KL` (nats) | Med `KL` | Mean `ΔNLL_gold` | Raw Acc | `P_16way > 0.50` | `Ret (kvh)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Full FP16 Cache Ref (`K = T`, gated `n = 20` mean; un-gated `n = 22`: `41.54%` / `83.08%`)* | `0.0000` | `0.0000` | `0.0000` | `44.44%` | `87.22%` | `100.00%` |
| **`pyramid_kv_shared`** | `4.1080` | `3.7825` | `+8.6726` | `2.78%` | `15.56%` | `30.39%` |
| **`inv_pyramid_kv_shared`** | `3.7599` | `3.5475` | `+7.8243` | `3.75%` | `21.39%` | `34.64%` |
| **`pyramid_kv_shared_propR`** | `3.6627` | `3.5156` | `+7.7598` | `5.56%` | `22.64%` | `34.32%` |
| **`inv_pyramid_kv_shared_propR`** | `3.6844` | `3.5682` | `+7.7132` | `3.89%` | `23.33%` | `34.99%` |
| **`shared_layer`** | `3.6252` | `3.5311` | `+7.5623` | `4.58%` | `24.58%` | `34.74%` |
| **`consensus_lam075_w32_avg5`** | `3.6319` | `3.4535` | `+7.5767` | `3.61%` | `24.58%` | `32.64%` |

*Table 5a Weighting Note:* Table 5a averages equally across `n = 20` un-collapsed models (so `pyr_propR − pyr_fixedR = -0.4453` nats), whereas primary Table 3 averages equally across `G = 19` `bank4k_sha256` clusters after merging the Qwen pair (`H2 = -0.417518` nats).

### Table 5b. Teacher-Forced `16`-Step Rollout (`s = 0..15`, Reused Static `4K` Prefills, `max_step0_kl_diff = 0.00e+00`)

| Rollout-16 Arm (`12` prompts/model, `n = 20` `G1_llr4k`-Passing Models; `s = 0..15`) | `KL_s0` (12p) | `KL_roll16` (med) | `KL_early (0:7)` | `KL_late (8:15)` | `ΔDrift (late−early)` | `TF top-1` | `P(τ ≥ 16)` (`surv/240`) | `S(0,4,8,12,15)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pyramid_kv_shared`** | `4.5776` | `1.2414` (`1.0999`) | `1.6112` | `0.8716` | `-0.7396` | `67.32%` | `0.046` (`11/240`) | `0.3000, 0.1083, 0.0958, 0.0667, 0.0458` |
| **`inv_pyramid_kv_shared`** | `4.2545` | `1.1999` (`1.2438`) | `1.5606` | `0.8391` | `-0.7215` | `67.42%` | `0.017` (`4/240`) | `0.3208, 0.0875, 0.0625, 0.0333, 0.0167` |
| **`pyramid_kv_shared_propR`** | `4.1576` | `1.1791` (`1.0683`) | `1.5088` | `0.8494` | `-0.6595` | `68.05%` | `0.046` (`11/240`) | `0.3125, 0.1125, 0.0917, 0.0667, 0.0458` |
| **`inv_pyramid_kv_shared_propR`** | `4.2561` | `1.2033` (`1.2382`) | `1.5671` | `0.8395` | `-0.7276` | `67.45%` | `0.017` (`4/240`) | `0.3292, 0.0917, 0.0625, 0.0333, 0.0167` |
| **`shared_layer`** | `4.1545` | `1.1457` (`1.0750`) | `1.4718` | `0.8197` | `-0.6522` | `68.28%` | `0.029` (`7/240`) | `0.3208, 0.1000, 0.0708, 0.0458, 0.0292` |

*Table 5b Note:* `KL_s0 (12p)` reports step-`0` `KL` on the **exact `12`-prompt rollout subset** (identical bit-for-bit to the corresponding static pass; differs from Table 5a because Table 5a averages all `36` prompts/model). `KL_early (0:7)` and `KL_late (8:15)` are arithmetic means across steps `0–7` and `8–15`. **All five arms exhibit negative `ΔDrift = KL_late − KL_early` (`-0.65` to `-0.74` nats):** `KL` peaks sharply at `s = 0` on the scrubbed target token and **decays** over steps `1–15` as full-cache greedy reference tokens are teacher-forced back in (consistent with — though not causally isolating — attenuation of the rollout-averaged `H3` interaction relative to `H1`, e.g. vs `s = 0` spike dilution). `P(τ ≥ 16) = P(τ > 15)` reports exact `16`-step mismatch-free survival across `12 × 20 = 240` teacher-forced trajectories per arm (right-censored at `τ = 16`; no 17th comparison observed). Because `S(0) ≈ 0.30–0.33` and `median τ = 0` in every arm (`~67%–70%` mismatch immediately at step `0`), this survival endpoint largely reflects step-`0` argmax agreement plus short-horizon persistence (whereas `H3` operates on mean per-step `KL` rather than `τ`).

---

## 6. Sensitivity Strata (`E7`), Limitations & 1-Click Pure-NumPy Verification

### Table 6. Pre-Specified `E7` Gate & Clustering Sensitivity Strata (*Strictly Non-Confirmatory Reference*)

| Sensitivity Stratum (`E7`, *Non-Confirmatory Reference*; exact `2^G` sign-flip & `Holm(3)`) | `G` (`≥14`?) | `H1` Static DiD (`p_Holm3`) | `H2` `pyr_propR−fixedR` (`p_Holm3`) | `H3` Roll16 DiD (`p_Holm3`) |
| :--- | :---: | :---: | :---: | :---: |
| `all_OK_bank4k_collapsed` | `21` (`yes`) | `+0.3092` (`0.001751`) | `-0.3768` (`3.15e-05`) | `+0.0594` (`0.001751`) |
| `G1_llr_strict_bank4k_collapsed` | `12` (`NO (inelig.)`) | `+0.4651` (`0.020508`) | `-0.5406` (`0.002930`) | `+0.0690` (`0.020508`) |
| `legacy_p28_raw_argmax_bank4k_collapsed` | `1` (`NO (inelig.)`) | `-0.3400` (`—`) | `-0.2010` (`—`) | `+0.0392` (`—`) |
| `G1_llr4k_canonical_org_collapsed` | `18` (`yes`) | `+0.3608` (`0.001907`) | `-0.4176` (`4.58e-05`) | `+0.0663` (`0.001907`) |
| `G1_llr4k_tokenizer_sha256_collapsed` | `20` (`yes`) | `+0.3699` (`0.001537`) | `-0.4453` (`1.14e-05`) | `+0.0657` (`0.001537`) |
| `all_OK_canonical_org_collapsed` | `20` (`yes`) | `+0.3223` (`0.002571`) | `-0.3748` (`6.29e-05`) | `+0.0601` (`0.002571`) |
| `all_OK_tokenizer_sha256_collapsed` | `22` (`yes`) | `+0.3341` (`0.001358`) | `-0.4039` (`1.57e-05`) | `+0.0601` (`0.001358`) |

*Table 6 Governance Note:* All rows in Table 6 are strictly non-confirmatory (`reject_holm3 = False` by design); `G < 14` rows (`G1_llr_strict`, `legacy_p28_raw_argmax` [`phi4_mini`]) are explicitly marked ineligible (`NO`) under the locked evaluability floor.

### Limitations & Reproducibility
1. **Same-Cohort Follow-Up, Pretraining Exposure & Gate Selection:** Re-evaluates `#28`'s `22` checkpoints on fresh seeds (`20290029`, `20290129`) rather than unseen lineages; `PROSE` uses `WikiText-2` test (bank-max overlap vs `#28`: `0.0455–0.0761`, mean-of-means `0.0181`, likely pretraining exposure). Gate selection correlates with `H1` (`ρ = 0.491`), mitigated by un-gated `all_OK` (`G = 21`).
2. **Observational Confounding & Teacher-Forced Scope:** Primary gated pure `GQA` vs `MHA` comparisons are **`10 × 6`** (`C(16,10) = 8,008` exact permutations; un-gated sensitivity is `10 × 8`, `C(18,10) = 43,758`), assuming label exchangeability without removing observational confounding (`no significant difference; equivalence untested`). Rollout uses teacher-forced `16`-step continuation (conditioned on full-cache greedy tokens `y_full[0:15]`, `max_total_len ≤ 4012`), not free-running multi-hundred-token generation.
3. **1-Click Verifier (`0` GPU, `0` Internet):** `verify_paper29_numbers.py` (`SHA-256: 5911d629c2ded0bc43eaf45ff471a48e6406bf811e991404209af720185c0bc1`, Python stdlib + NumPy `1.x/2.x`) recomputes SHA-256 chains, timestamps, `H1/H2/H3` closure, exact `2^G` sign flips + step-down `Holm(3)`, exact `C(G_GQA+G_MHA, G_GQA)` permutations (`E6a/b`), and exact shifted sign-flip `TOST` (`E8`). Zero edits to `omri/` (`OMRI v1.3.2`, `10.5281/zenodo.25680366`).

---

*Released as Standalone Preprint `#29` on CERN Zenodo (`CC-BY-4.0` paper/data; frozen `OMRI v1.3.2` `Apache-2.0` software).*

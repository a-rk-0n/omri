# OMRI Preprint #30 (`OMRI-TF4K-FRESH-LINEAGE-EXT`): `model_id`-Fresh Balanced `GQA`/`MHA` Replication on a 2026 Non-`WikiText-2` Corpus with Gate-Robust Conjunction (`IUT`) & Stepwise `Rollout-16` `DiD(s)` Using Frozen `OMRI v1.3.2`

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Frozen Software Under Test:** `OMRI v1.3.2` ([`10.5281/zenodo.25680366`](https://doi.org/10.5281/zenodo.25680366), `omri_bundle_sha256: 6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724`, **`0` modifications to `omri/` package code**; `Apache-2.0` software, `CC-BY-4.0` paper/data)  
**External Pre-Registration DOI (Published *Strictly Before* Any `#30` GPU Forward Pass):** [`10.5281/zenodo.25733260`](https://doi.org/10.5281/zenodo.25733260) (Concept [`10.5281/zenodo.25733259`](https://doi.org/10.5281/zenodo.25733259), UTC **`2026-12-28T23:33:46Z`**, `prespec SHA-256: b8ef66e694c215327fea235c82acfb2e155c202fd020d3a39008becd8df77b3a`, `corpus_2026 SHA-256: b7cdbc75a7b05aff885f3a38f9e8ef9eb7910feedcac34ccb03be23c17fae155`, **`prereg_timestamp_violations = 0`**, first shard launch **`2026-12-28T23:49:19Z` [`+933 s` post-DOI]**, last launch `2026-12-29T02:00:56Z`)  
**Parent Studies:** Direct `model_id`-fresh follow-up to Preprint `#29` ([`10.5281/zenodo.25730779`](https://doi.org/10.5281/zenodo.25730779); pre-reg [`10.5281/zenodo.25718175`](https://doi.org/10.5281/zenodo.25718175)) and Preprint `#28` ([`10.5281/zenodo.25714462`](https://doi.org/10.5281/zenodo.25714462)) — **`0` exact checkpoint overlap with `#28/#29` or `#29` pilot**, `0%` `WikiText-2`  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status Disclosure:** Self-deposited CERN Zenodo scientific preprint; **not** peer-reviewed by an academic journal or conference. **`22/22` locked `[1.0B–4.5B]` pure-Transformer RoPE checkpoints (`11 GQA + 11 MHA`, peak VRAM `4.20–10.48 GiB`)** completed across `22` distinct ephemeral free-tier Google Colab **`1× Tesla T4 (sm_75, NO FlashAttention-2)`** sessions (`torch 2.14.1+cu130`, `CUDA 13.0`, pinned `transformers 5.20.2`, **`1` shared `pip_freeze_lines_sha256` `ea81e69621bbd0fd...`** [file w/ LF: `c8cf03c0e3d78e30...`], backends: `eager`: `21`, `eager_fp32_attn`: `1`, **`0` layers / `0 B` CPU offload**, **`trust_remote_code = False`**, `max rollout16 step-0 static-vs-rollout KL diff = 0.00e+00`).

---

## Abstract

Preprint `#29` (`10.5281/zenodo.25730779`) reported three confirmatory `Holm(3)` rejections using a `16`-way `LLR_lse` gate (`G1_llr4k`), yet faced four methodological critiques: (i) it re-tested the same `22` checkpoints as `#28`, (ii) its `PROSE` split sampled `WikiText-2` (`0.0455–0.0761` bank-max `13`-gram overlap vs `#28`), (iii) gate selection correlated with `H1` (`#29 ρ = +0.491`), and (iv) teacher-forced `KL` decay did not separate `s = 0` spike dilution from multi-step attenuation. Here we execute an externally pre-registered (`10.5281/zenodo.25733260`, `0` timestamp violations) **`model_id`-fresh balanced replication (`22/22` completed, `11 GQA + 11 MHA`, `0` exact checkpoint overlap with `#28/#29` or `#29`'s pilot; `11/22` unseen organizations, `7` truly unseen base-model orgs on the 22-model roster [`G = 6` pass `G1_llr4k`], `7` sharing exact `tokenizer_sha256[:12]` with `#28/#29` plus `2` Qwen-family models sharing `bank4k` hash `c6230945` with `qwen15_1p8b`, disclosed in §2)** on strictly frozen unmodified **`OMRI v1.3.2`** (`10.5281/zenodo.25680366`) using a **frozen 2026 non-`WikiText-2`, non-synthetic corpus** (`PROSE`: `278` 2026 `arXiv` abstracts; `CODE`: `140` post-`2026-06` `GitHub` Apache-2.0 source files; `JSONLOG`: `173` post-`2026-06` `Crossref+OpenAlex` public metadata JSON records; `0.0000` cross-genre `13`-gram Jaccard) and `#29`'s **unchanged `G1_llr4k` threshold** (zero re-tuning).

1. **Gate Transferability on 2026 Corpus (`0` Re-Calibration):** Across `22` `OK` checkpoints, **`17/22` passed `G1_llr4k`** (`12/22` strict) vs **`1/22` under `#28`'s legacy `raw_argmax` gate** (`raw_argmax` mean `9.50/24`, `top1_delim_or_ws` mean `9.41/24`, `P_16way > 0.50` mean `18.91/24`, `mean LLR_lse = +4.51` nats). Gate-outcome correlation across all `22` `OK` models is higher in this `#30` cohort (`Spearman ρ(LLR_lse, H1) = 0.5901`, `p = 0.0044`; no cross-cohort test vs `#29`'s `0.491`), consistent with higher gated `H1` (`+0.1171`) than un-gated `all_OK` `H1` (`+0.0808`): selection-on-outcome correlation is NOT eliminated inside the gated estimand and is addressed only partially via the nested gate-robust conjunction below.
2. **Primary Full-Rank-3 `Holm(3)` + Pre-Registered Gate-Robust Conjunction (`IUT`, `2/3` Gated Rejections, `G = 14` `bank4k_sha256` clusters):**
   - **`H1` (Static `4K` `2×2` DiD):** mean **`+0.117067` nats** (`12/2/0`, exact `p_2s = 0.001221`, **`p_Holm(3) = 0.002441`**; nested `all_OK` `G = 19` nominal `p_Holm(3) = 0.012093`) — **`CONFIRMED_POSITIVE_STATIC_4K_PYR2X2_DID` | Conjunction: `GATE_ROBUST_CONJUNCTION_PASS`**.
   - **`H2` (Static `4K` `pyr_propR − pyr_fixedR`):** mean **`-0.173772` nats** (`2/12/0`, exact `p_2s = 4.88e-04`, **`p_Holm(3) = 0.001465`**; nested `all_OK` `G = 19` nominal `p_Holm(3) = 8.47e-04`) — **`CONFIRMED_NEGATIVE_PROPR_REDUCES_KL_VS_FIXEDR` | Conjunction: `GATE_ROBUST_CONJUNCTION_PASS`**.
   - **`H3` (Rollout-16 `4K` `2×2` DiD):** mean **`+0.023440` nats** (descriptive null estimate: `1.89%` of matched cluster-weighted `pyramid_kv_shared` [`fixedR`] `KL_roll16 = 1.2420`; `11/3/0`, exact `p_2s = 0.105835`, **`p_Holm(3) = 0.105835`**; realized `G = 14` MC power `0.430` at `d = 0.60`, observed `d_z = 0.46`) — **`FAIL_TO_REJECT_HOLM3` | Conjunction: `NON_REPLICATED_LOW_POWER_NS` (low-power non-rejection, NOT evidence of absence)**.
3. **Stepwise `DiD(s)`, `TOST` & `GQA − MHA`:** On the **`12`-prompt rollout subset** (`vs` all `36` static prompts in `H1`), stepwise `DiD(s)` averages `+0.0520` (`s = 0`), `+0.0389` (`s = 1..7`, `p = 0.067871`), and `+0.0063` (`s = 8..15`, `p = 0.579224`); paired `(s=1..7) − (s=8..15)` is `+0.0326` (`p = 0.113770` — attenuation *not* statistically established). Static `E1` fails `±0.15` nats (`p = 0.162292`) and `±5%` paired-ratio `TOST` (`p = 0.151001`), passing only `±0.25` / `±10%`; Rollout `E3b` passes paired-ratio `±5%` (`p = 0.037476`) and absolute bounds `≤ 0.002747` (note `±0.10–0.15` are coarse vs `H3 = +0.0234`). Org-collapsed `GQA − MHA` (`11×5`, `< 6×6` ineligible) reverses sign on `all_OK` (`-0.0595` vs `+0.0381`), disqualifying directional architecture claims.

---

## 1. Pre-Registration Governance, 2026 Corpus Provenance & Decontamination Audits

- **Corpus Provenance (`zero_wikitext2 = True`, `zero_synthetic_distractors = True`):** `omri_paper30_corpus_2026.json` (`SHA-256: b7cdbc75a7b05aff885f3a38f9e8ef9eb7910feedcac34ccb03be23c17fae155`) bundles `278` real 2026 `arXiv` abstracts (`cs.LG, cs.CL, cs.SE, cs.DC, stat.ML, quant-ph`), `140` real post-`2026-06-01` `GitHub` `Apache-2.0` source files (`35` each: `python, rust, go, typescript`; license headers stripped), and `173` real post-`2026-06-01` `Crossref` (`113`) + `OpenAlex` (`60`) public metadata JSON records (`0` OMRI/Arkon records). Cross-genre `13`-gram Jaccard = `0.00000000` across all 3 pairs.
- **Fresh-Bank `13`-Gram Shingle Audits (Across `22` `OK` Models):** vs `#22–#27` ledgers: `0.0000–0.0000 (mean 0.0000)` · within-bank duplicates: `0` · within-bank mean pairwise: `0.0019–0.0135 (mean 0.0081)` (max `0.0472–0.7878 (mean 0.3762)`) · vs `#28` 4K bank max: `0.0000–0.0000 (mean 0.0000)` · vs `#29` 4K bank max: `0.0000–0.0000 (mean 0.0000)` · vs `WikiText-2` parquet max: `0.0000–0.0000 (mean 0.0000)` (mean `0.0000–0.0000 (mean 0.0000)`).
- **Standalone Statistical Specification (Locked in `10.5281/zenodo.25733260`):** Let `KL_arm` be full-vocab `FP64` `KL(full || arm)` (`no_eps`). For `2×2` arms (`pyr = pyramid_kv_shared`, `inv = inv_pyramid_kv_shared`, `fixedR`: `R = 500`, `propR`: `R_l = ceil((K_l - 4)/2)` at `K_mean = 1004, S = 4, T = 3968`), `H1 = (KL_inv_propR - KL_pyr_propR) - (KL_inv_fixedR - KL_pyr_fixedR)` (static, 36 prompts), `H2 = KL_pyr_propR - KL_pyr_fixedR` (static), `H3` = same `2×2` `DiD` on `16`-step teacher-forced mean `KL` (12 prompts). Contrast matrix has row rank `3` across `8` disjoint endpoint columns (rank `3` does *not* imply statistical independence). Inference aggregates equally across `bank4k_sha256` clusters (`G = 14` passing, `G = 19` `all_OK`) using exact `2^G` two-sided sign-flip tests (assuming independent clusterwise sign symmetry) + required expected-sign concordance + monotone step-down `Holm(3)` (`α_FWER = 0.05`, `G_min = 14`). **Gate-robust conjunction rule (`IUT`):** pre-registered `max(p_G1_Holm3, p_allOK_Holm3) <= 0.05` with matching sign across nested `G1_llr4k` (`G = 14`) and un-gated `all_OK` (`G = 19`; `reject_holm3=False` is kept on `all_OK` purely to prevent double-counting `all_OK` as a separate confirmatory family; this conjunction does *not* remove correlation inside the gated estimand). `RMST(16) = E[min(τ, 16)]` measures mean mismatch-free steps (`τ ∈ {0..15}` event; `τ >= 16` right-censored).
- **Pre-GPU Step-Down `Holm(3)` Monte Carlo Power Table (`2,500` draws, MC SE `≈ ±0.01`, locked in `10.5281/zenodo.25733260`):**

| `G` (`bank4k_sha256`) | Assumed `(d_H1, d_H2, d_H3)` | `H1` Power (`Holm(3)`) | `H2` Power (`Holm(3)`) | `H3` Power (`Holm(3)`) |
| :---: | :---: | :---: | :---: | :---: |
| `22` | `[0.6, 0.9, 0.6]` | `0.711` | `0.962` | `0.735` |
| `20` | `[0.6, 0.9, 0.6]` | `0.654` | `0.936` | `0.665` |
| `18` | `[0.6, 0.9, 0.6]` | `0.584` | `0.894` | `0.574` |
| `14` | `[0.6, 0.9, 0.6]` | `0.418` | `0.748` | `0.430` |
| `20` | `[0.85, 1.15, 0.8]` | `0.934` | `0.998` | `0.915` |
| `18` | `[0.85, 1.15, 0.8]` | `0.898` | `0.990` | `0.877` |

- **Provenance Digests (`SHA-256`):** `prespec = b8ef66e694c215327fea235c82acfb2e155c202fd020d3a39008becd8df77b3a` · `corpus_2026 = b7cdbc75a7b05aff885f3a38f9e8ef9eb7910feedcac34ccb03be23c17fae155` · `omri_bundle = 6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724` · `empirical = 7557564dc34b27c3ca23b9f5d1a2f6d17203705b2c5c18f3efe6824f16d18740` · `sensitivity = ac36ca903f67e9ef911094cb8997450f580205ee5a8b07c90830966dc6547c33` · `verifier_py = 1e770dd2e7edf291010d1c87e9c81970a7be7a9ce80e295219c314127ebe8550` · `pip_freeze_lines = ea81e69621bbd0fd0b994f7255bb311befe89181d575e052918ceb197b9a53b7` · `pip_freeze_file = c8cf03c0e3d78e3078572a8f8c0023ad79b94c4692e6155f1c33619d57c7f11a`

---

## 2. Fresh `22`-Model Balanced Cohort Roster (`0` Overlap w/ `#28/#29`)

### Table 1. Locked `22`-Model Cohort (`11 GQA + 11 MHA`): Novelty, Unchanged `G1_llr4k` & `H1 / H2 / H3`

| `family_id` (`model_id`) | Org / Grp (`Novelty`, `tokOL`) | (`H_q`,`H_kv`,`D`,`L`) `FP16 GiB` | `bank4k[:8]` / `be` | `G1_llr4k` (`P_16>0.5`, `LLR_lse`, raw, delim) | `H1` Static DiD | `H2` `propR−fixedR` | `H3` `Roll16 DiD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eurollm_1p7b_2512` (`utter-project/EuroLLM-1.7B-Instruct-2512`) | `EuroLLM` / **`GQA`** (`UNSEEN_ORG_2026`, `freshTok`) | (16,8,128,24) `3.09` | `12009df8` / `eager` | `20/24` (`+3.21`, raw `5`, delim `17`, `✓`) | **`+0.0701`** | `-0.0571` | `+0.0479` |
| `falcon3_1b` (`tiiuae/Falcon3-1B-Instruct`) | `TII_UAE` / **`GQA`** (`SAME_ORG_NEW_SCALE`, `tokOL`) | (8,4,256,18) `3.11` | `d3dd6a71` / `eager` | `21/24` (`+5.50`, raw `8`, delim `15`, `✓S`) | **`+0.0276`** | `-0.0751` | `+0.0174` |
| `granite32_2b` (`ibm-granite/granite-3.2-2b-instruct`) | `IBM` / **`GQA`** (`SAME_ORG_NEW_GEN`, `freshTok`) | (32,8,64,40) `4.72` | `ccb0788a` / `eager` | `23/24` (`+9.51`, raw `12`, delim `11`, `✓S`) | **`+0.1294`** | `-0.2779` | `+0.0140` |
| `hermes3_l32_3b` (`NousResearch/Hermes-3-Llama-3.2-3B`) | `NousResearch` / **`GQA`** (`NEW_ORG_DERIV_LLAMA32`, `freshTok`) | (24,8,128,28) `5.98` | `c80815c6` / `eager` | `24/24` (`+7.62`, raw `19`, delim `4`, `✓SR`) | **`-0.0300`** | `-0.3639` | `-0.0065` |
| `midm20_mini` (`K-intelligence/Midm-2.0-Mini-Instruct`) | `KT_Corp` / **`GQA`** (`UNSEEN_ORG_2025`, `freshTok`) | (32,8,128,48) `4.29` | `13c947bd` / `eager` | `23/24` (`+6.56`, raw `13`, delim `3`, `✓S`) | **`+0.1061`** | `-0.1329` | `-0.0653` |
| `minicpm5_2b` (`openbmb/MiniCPM5-2B`) | `OpenBMB` / **`GQA`** (`UNSEEN_ORG_2026`, `freshTok`) | (16,2,128,42) `4.69` | `80648cd8` / `eager` | `24/24` (`+8.32`, raw `15`, delim `5`, `✓S`) | **`+0.1519`** | `-0.3496` | `+0.0706` |
| `rakutenai2_mini` (`Rakuten/RakutenAI-2.0-mini`) | `Rakuten` / **`GQA`** (`UNSEEN_ORG_2025`, `freshTok`) | (32,8,64,22) `2.86` | `1b81574e` / `eager` | `20/24` (`+2.81`, raw `8`, delim `11`, `✓`) | **`-0.0128`** | `+0.0002` | `+0.0087` |
| `seallms3_1p5b` (`SeaLLMs/SeaLLMs-v3-1.5B-Chat`) | `SeaLLMs` / **`GQA`** (`NEW_ORG_DERIV_QWEN2`, `freshTok`) | (12,2,128,28) `2.88` | `c6230945` / `eager_fp32_attn` | `21/24` (`+5.34`, raw `12`, delim `9`, `✓`) | **`+0.0136`** | `-0.0340` | `-0.0342` |
| `starcoder2_3b` (`bigcode/starcoder2-3b`) | `BigCode` / **`GQA`** (`UNSEEN_ORG_2023`, `freshTok`) | (24,2,128,30) `5.64` | `6d632ebf` / `eager` | `21/24` (`+4.66`, raw `11`, delim `6`, `✓S`) | **`+0.0652`** | `-0.1065` | `+0.0220` |
| `vikhr_l32_1b` (`Vikhrmodels/Vikhr-Llama-3.2-1B-Instruct`) | `VikhrModels` / **`GQA`** (`NEW_ORG_DERIV_LLAMA32`, `freshTok`) | (32,8,64,16) `2.30` | `c80815c6` / `eager` | `22/24` (`+5.62`, raw `11`, delim `9`, `✓S`) | **`+0.1406`** | `-0.1255` | `+0.0769` |
| `xlam2_3b_fcr` (`Salesforce/xLAM-2-3b-fc-r`) | `Salesforce` / **`GQA`** (`NEW_ORG_DERIV_QWEN25`, `freshTok`) | (16,2,128,36) `5.75` | `c6230945` / `eager` | `24/24` (`+10.15`, raw `13`, delim `7`, `✓S`) | **`+0.6022`** | `-0.6590` | `+0.0948` |
| `llmjp31_1p8b` (`llm-jp/llm-jp-3.1-1.8b-instruct4`) | `NII_LLMJP` / **`MHA`** (`SAME_ORG_NEW_GEN_SCALE`, `tokOL`) | (16,16,128,24) `3.48` | `19cdcf41` / `eager` | `16/24` (`+3.10`, raw `9`, delim `9`, `✗`) | **`+0.0250`** | `-0.0283` | `+0.0244` |
| `mellum_4b_all` (`JetBrains/Mellum-4b-sft-all`) | `JetBrains` / **`MHA`** (`SAME_ORG_NEW_SFT`, `freshTok`) | (24,24,128,30) `7.49` | `710a33f0` / `eager` | `9/24` (`-0.15`, raw `0`, delim `17`, `✗`) | **`-0.0716`** | `-0.0289` | `-0.2108` |
| `minichat2_3b` (`GeneZC/MiniChat-2-3B`) | `GeneZC` / **`MHA`** (`SAME_ORG_NEW_GEN`, `tokOL`) | (24,24,128,24) `5.63` | `9ffe39ef` / `eager` | `1/24` (`-4.06`, raw `0`, delim `4`, `✗`) | **`-0.0000`** | `-0.0013` | `-0.0035` |
| `olmo2_1b_base` (`allenai/OLMo-2-0425-1B`) | `AI2` / **`MHA`** (`SAME_ORG_BASE_CHECKPOINT`, `tokOL`) | (16,16,128,16) `2.77` | `354dcc0d` / `eager` | `23/24` (`+5.12`, raw `12`, delim `8`, `✓S`) | **`+0.2849`** | `-0.3208` | `+0.0643` |
| `opencoder_1p5b` (`infly/OpenCoder-1.5B-Instruct`) | `Infly` / **`MHA`** (`UNSEEN_ORG_2024`, `freshTok`) | (14,14,160,24) `3.55` | `93e91386` / `eager` | `17/24` (`+3.56`, raw `9`, delim `10`, `✗`) | **`-0.0609`** | `+0.0433` | `-0.0259` |
| `qwen15_1p8b` (`Qwen/Qwen1.5-1.8B-Chat`) | `Alibaba` / **`MHA`** (`SAME_ORG_NEW_SCALE`, `tokOL`) | (16,16,128,24) `3.42` | `c6230945` / `eager` | `22/24` (`+6.67`, raw `11`, delim `8`, `✓S`) | **`+0.0274`** | `-0.1459` | `-0.0301` |
| `salamandrata_2b` (`BSC-LT/salamandraTA-2b-instruct`) | `BSC` / **`MHA`** (`SAME_ORG_NEW_FT`, `tokOL`) | (16,16,128,24) `4.20` | `f2356069` / `eager` | `1/24` (`-3.75`, raw `0`, delim `19`, `✗`) | **`+0.0033`** | `-0.0062` | `-0.0048` |
| `smollm2_1p7b_b` (`HuggingFaceTB/SmolLM2-1.7B`) | `HuggingFaceTB` / **`MHA`** (`SAME_ORG_BASE_CHECKPOINT`, `tokOL`) | (32,32,64,24) `3.19` | `00e5265c` / `eager` | `21/24` (`+4.34`, raw `13`, delim `4`, `✓S`) | **`+0.2312`** | `-0.2188` | `-0.0232` |
| `stablecode_a_3b` (`stabilityai/stablecode-completion-alpha-3b-4k`) | `StabilityAI` / **`MHA`** (`SAME_ORG_NEW_ARCH_GPTNEOX`, `freshTok`) | (32,32,80,32) `5.16` | `b616d6f5` / `eager` | `19/24` (`+3.56`, raw `7`, delim `10`, `✓`) | **`-0.0516`** | `+0.0181` | `-0.0541` |
| `stablecode_i_3b` (`stabilityai/stable-code-instruct-3b`) | `StabilityAI` / **`MHA`** (`SAME_ORG_NEW_FAM`, `freshTok`) | (32,32,80,32) `5.21` | `04e6261f` / `eager` | `20/24` (`+5.07`, raw `8`, delim `14`, `✓`) | **`+0.0262`** | `-0.0539` | `+0.0493` |
| `yi_coder_1p5b` (`01-ai/Yi-Coder-1.5B-Chat`) | `01AI` / **`MHA`** (`UNSEEN_ORG_2024`, `freshTok`) | (16,16,128,24) `2.75` | `a888f6ba` / `eager` | `24/24` (`+6.45`, raw `13`, delim `7`, `✓S`) | **`+0.3411`** | `-0.3342` | `+0.1313` |

*Table 1 Legend:* **`GiB` = FP16 parameter footprint** (runtime peak VRAM: `4.20–10.48 GiB`). Flags: `✓` passes unchanged `#29` `G1_llr4k` (`≥18/24`, `≥5/8` per genre, `LLR_lse ≥ 2.0`), `S` strict (`≥21/24 & ≥6/8 & ≥4.0`), `R` legacy `#28` `raw_argmax`. All `22` models report **per-model individual** `H1/H2/H3` values and have **`22` distinct `tokenizer_sha256` file bytes inside `#30`**; however, **`bank4k_sha256` collapses `22` models to `19` unique prompt banks** (`c6230945`: `qwen15_1p8b [MHA, tokOL]` + `seallms3_1p5b [GQA]` + `xlam2_3b_fcr [GQA]`; `c80815c6`: `hermes3_l32_3b [GQA]` + `vikhr_l32_1b [GQA]`). Thus `seallms3_1p5b` and `xlam2_3b_fcr` share Qwen BPE tokenization outputs with `qwen15_1p8b` (`tokOL`); see Table 6 `no_p28_p29_shared_bank_vocab_G1_bank4k`. Runtime attrition: `0` (backend note: `1` model `seallms3_1p5b` used `eager_fp32_attn` due to FP16 overflow).

---

## 3. Primary Full-Rank-3 Confirmatory `Holm(3)` & Gate-Robust Conjunction (`IUT`) Verdicts

### Table 2. Primary Confirmatory Readout (`α_FWER = 0.05`, `G_min = 14`, Sole Key `bank4k_sha256`)

| Hypothesis (`Full-Rank Holm(3)` + `IUT`) | `G` | Mean (nats) | Med / `10%`-Trim (`SD`) | `pos/neg/tie` (sign `p`) | Exact `2^G` `p_2s` | **`p_Holm(3)`** | `BCa 95% CI` | Verdict / **`IUT`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`H1`**: Static `4K` `2×2` DiD (`exp > 0`) | `14` | `+0.117067` | `+0.0881` / `+0.1125` (`0.1152`) | 12/2/0 (`0.012939`) | `0.001221` (`20/16384`) | **`0.002441`** | `[+0.0639, +0.1826]` | `CONFIRMED_POSITIVE_STATIC_4K_PYR2X2_DID` / **`GATE_ROBUST_CONJUNCTION_PASS`** |
| **`H2`**: Static `4K` `pyr_propR − pyr_fixedR` (`exp < 0`) | `14` | `-0.173772` | `-0.1758` / `-0.1751` (`0.1296`) | 2/12/0 (`0.012939`) | `4.88e-04` (`8/16384`) | **`0.001465`** | `[-0.2393, -0.1062]` | `CONFIRMED_NEGATIVE_PROPR_REDUCES_KL_VS_FIXEDR` / **`GATE_ROBUST_CONJUNCTION_PASS`** |
| **`H3`**: Rollout-16 `4K` `2×2` DiD (`exp > 0`) | `14` | `+0.023440` | `+0.0197` / `+0.0219` (`0.0508`) | 11/3/0 (`0.057373`) | `0.105835` (`1734/16384`) | **`0.105835`** | `[-0.0019, +0.0498]` | `FAIL_TO_REJECT_HOLM3` / **`NON_REPLICATED_LOW_POWER_NS`** |

*Table 2 Robustness & `LOLO`:* Non-parametric location checks — `H1` Wilcoxon `p = 0.001221`, Hodges-Lehmann `+0.1092`; `H2` Wilcoxon `p = 6.10e-04`, HL `-0.1747`; `H3` Wilcoxon `p = 0.135254`, HL `+0.0237`. Matched cluster-weighted `H3 / pyramid_kv_shared (fixedR)` baseline = `1.89%` (`+0.0234 / 1.2420`). Note `BCa 95% CIs` are descriptive (exact `2^G` sign-flip governs inference; `G_min = 14` gives `0.418–0.430` MC power at `d = 0.60`, so `H3` non-rejection is *not* evidence of absence). Conjunction rule (`max(p_G1_Holm3, p_allOK_Holm3) ≤ 0.05` + matching sign) was locked in `b8ef66e6...` under an earlier label (renamed post-R1); applying `Holm(3)` across the three conjunction maxima preserves identical decisions (`0.012093, 0.001465, 0.742828`). `LOLO` unadjusted diagnostic jackknife (below `G_min = 14` eligibility floor): `H1`: `14/14` (max `p = 0.002441`); `H2`: `14/14` (max `p = 9.77e-04`); `H3`: `2/14` folds dip to unadjusted `p ≤ 0.05` (max `p = 0.210938`; full sample `p = 0.1058` NS).

---

## 4. Stepwise `Rollout-16` `DiD(s)` Mechanism, Exploratory `10`-Test Family & Scale-Normalized `TOST`

### Table 3. Direct Stepwise `DiD(s)` Decomposition (`s = 0` Dilution vs Post-`s = 0` Attenuation)

| Slice | `G` | Mean `DiD` (nats) | Med (`SD`) | `pos/neg/tie` | Exact `2^G` `p_2s` | `BCa 95% CI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `s = 0` (`12p` rollout subset; ≠ `36p` `H1`) | `14` | `+0.052034` | `+0.0357` (`0.1861`) | 9/5/0 | `0.342285` | `[-0.0226, +0.1778]` |
| `s = 1..7` (early post-target TF) | `14` | `+0.038917` | `+0.0485` (`0.0722`) | 11/3/0 | `0.067871` | `[-0.0033, +0.0708]` |
| `s = 8..15` (late post-target TF) | `14` | `+0.006323` | `+0.0055` (`0.0413`) | 7/7/0 | `0.579224` | `[-0.0148, +0.0273]` |
| **Paired `(s=1..7) − (s=8..15)` test** | `14` | `+0.032594` | `+0.0402` (`0.0723`) | 10/4/0 | `0.113770` | `[-0.0010, +0.0726]` |
| `s = 0..15` (full 16-step mean = `H3`) | `14` | `+0.023440` | `+0.0197` (`0.0508`) | 11/3/0 | `0.105835` | `[-0.0019, +0.0498]` |

*Table 3 Note:* `s = 0` averages the exact `12`-prompt rollout subset (`kl_s0_12p`), whereas Table 2 `H1` averages all `36` static prompts — hence `DiD(s=0) = +0.0520` differs from `H1 = +0.1171` (with `max_rollout16_step0_kl_diff = 0.00e+00` on matched prompts). Mean `DiD(s)` per step (`s = 0..15`): `[0.052034, 0.027984, 0.048388, 0.054373, -0.015935, 0.049241, 0.048918, 0.059452, 0.002045, -0.033374, 0.039743, 0.027654, 0.00688, 0.014974, -0.010489, 0.003151]`

### Table 4a. Locked Non-Confirmatory `10`-Test Exploratory Family (`BH-FDR` & `Holm(10)`)

| Exploratory Test (*NON-CONFIRMATORY*) | Units | Est. (nats) | Med / `g` | `pos/neg` or `num/den` | Exact `p_2s` | `q_BH` / `p_Holm(10)` | `95% CI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1`: Static `inv_propR − pyr_propR` | `G=14` | `-0.097330` | `-0.0791` | 4/10/0 | `0.082153` | `0.164307` / `0.492920` | `[-0.2113, -0.0112]` |
| `E2`: Static `inv_fixedR − pyr_fixedR` | `G=14` | `-0.214398` | `-0.1981` | 2/12/0 | `0.005981` | `0.029907` / `0.053833` | `[-0.3474, -0.0920]` |
| `E3a`: Roll16 `pyr_propR − pyr_fixedR` | `G=14` | `-0.042224` | `-0.0478` | 3/11/0 | `0.003662` | `0.029907` / `0.036621` | `[-0.0615, -0.0196]` |
| `E3b`: Roll16 `inv_propR − pyr_propR` | `G=14` | `-0.006633` | `-0.0136` | 7/7/0 | `0.839355` | `0.853709` / `1.000000` | `[-0.0542, +0.0626]` |
| `E4`: Static `consensus_0.75 − shared` | `G=14` | `-0.025963` | `-0.0313` | 4/10/0 | `0.349365` | `0.499093` / `1.000000` | `[-0.0706, +0.0325]` |
| `E5 (PROSE)`: Static DiD (`arXiv 2026`) | `G=14` | `+0.095379` | `+0.0200` | 8/6/0 | `0.118042` | `0.196737` / `0.590210` | `[+0.0015, +0.2184]` |
| `E5 (CODE)`: Static DiD (`GitHub 2026`) | `G=14` | `+0.134798` | `+0.0799` | 9/5/0 | `0.024780` | `0.082601` / `0.198242` | `[+0.0449, +0.2495]` |
| `E5 (JSONLOG)`: Static DiD (`Crossref/OA 2026`) | `G=14` | `+0.121025` | `+0.1008` | 9/5/0 | `0.067871` | `0.164307` / `0.475098` | `[+0.0169, +0.2502]` |
| `E6a`: `GQA − MHA` on `H1` (org-coll., *inelig. `<6×6`*) | `11×5` | `-0.059500` | `g=-0.333` | `2402/4368` | `0.549908` | `0.687386` / `1.000000` | `[-0.2086, +0.1036]` |
| `E6b`: `GQA − MHA` on `H3` (org-coll., *inelig. `<6×6`*) | `11×5` | `-0.005584` | `g=-0.096` | `3729/4368` | `0.853709` | `0.853709` / `1.000000` | `[-0.0692, +0.0499]` |

### Table 4b. Absolute, Plug-In & Exact Paired-Ratio `TOST` (`E1`, `E3b`; Base = `pyramid_kv_shared_propR`) and Exploratory `E6` `TOST`

| Contrast | Units | Mean | `±0.10` abs | `±0.15` abs (prim.) | `±0.25` abs | `±5%` paired-ratio | `±10%` paired-ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1`: Static `inv_propR − pyr_propR` | `G=14` | `-0.0973` | `0.480347` (NO) | **`0.162292` (NO)** | `0.006775` (EQ) | `0.151001` (NO) | `8.54e-04` (EQ) |
| `E3b`: Roll16 `inv_propR − pyr_propR` | `G=14` | `-0.0066` | `0.002747` (EQ) | **`4.27e-04` (EQ)** | `1.22e-04` (EQ) | `0.037476` (EQ) | `0.001770` (EQ) |
| `E6a`: `GQA − MHA` (`H1`, *inelig.*) | `11×5` | `-0.0595` | `—` | `0.159112` (NO) | `0.016026` (EQ) | `—` | `—` |
| `E6b`: `GQA − MHA` (`H3`, *inelig.*) | `11×5` | `-0.0056` | `—` | `6.87e-04` (EQ) | `2.29e-04` (EQ) | `—` | `—` |

*Table 4 Note:* Plug-in relative bounds anchored to matched cluster-weighted `pyramid_kv_shared_propR` (`static = 2.9839` nats; `roll16 = 1.1997` nats) give `E1 ±5% p = 0.164856` / `±10% p = 0.001648`, `E3b ±5% p = 0.044006` / `±10% p = 0.001099`; **post-R1 exact paired-ratio `D_i ± δB_i` `TOST`** incorporates denominator variability through paired cluster-level boundary contrasts (assuming sign symmetry at boundaries; *not* locked in `b8ef66e6...`). **Note on `E6` (`11×5`, `< 6×6` ineligible):** org-collapsed `E6a` and `E6b` fail the `6×6` formal eligibility rule and split `c6230945` across arms; verdicts are **`INELIGIBLE_LT_6x6 (G_GQA=11, G_MHA=5; exploratory diff p=0.5499; shifted-perm TOST shown separately)`** and **`INELIGIBLE_LT_6x6 (G_GQA=11, G_MHA=5; exploratory diff p=0.8537; shifted-perm TOST shown separately)`** (shifted-perm `TOST` requires exchangeability under location shift; no `H3`-scaled margin such as `±0.025` was run for `E6b`, and `±0.25` exceeds `H1 = +0.1171`). **Post-R1 pure `bank4k`-collapsed `E6` excluding cross-arm `c6230945`:** `E6a` `8×5` `-0.0923` (`p = 0.177933`, `±0.15` `p_TOST = 0.186480`, `±0.25` `p_TOST = 0.020979`), `E6b` `8×5` `-0.0147` (`p = 0.647242`, `±0.15` `p_TOST = 0.001554`, `±0.25` `p_TOST = 7.77e-04`). Un-gated `all_OK` org-collapsed `E6a` (`11×10`): `+0.0381` (`p = 0.627139`, sign reversal).

---

## 5. Static `4K` (`6` Arms) & Teacher-Forced `Rollout-16` (`RMST(16)` + Pooled `KM`)

### Table 5a. Static `s = 0` `4K` (`T = 3968, K = 1004`) Arm Panel (`n = 17` Un-Collapsed Models × `36` Prompts = `612` Queries; Not Same Weighting as `G = 14` Table 2)

| Static `s = 0` Arm | Mean `KL` | Med `KL` | Mean `ΔNLL_gold` | Raw Acc | `P_16way > 0.50` | `Ret (kvh)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Full FP16 Cache Ref (`K = T`, gated `n = 17`)* | `0.0000` | `0.0000` | `0.0000` | `42.32%` | `88.07%` | `100.00%` |
| **`pyramid_kv_shared`** | `3.3847` | `3.4906` | `+8.4916` | `2.29%` | `14.05%` | `28.18%` |
| **`inv_pyramid_kv_shared`** | `3.1237` | `3.2053` | `+7.9025` | `1.96%` | `17.16%` | `30.84%` |
| **`pyramid_kv_shared_propR`** | `3.1943` | `3.3983` | `+7.9309` | `2.94%` | `17.97%` | `31.12%` |
| **`inv_pyramid_kv_shared_propR`** | `3.0581` | `3.2204` | `+7.7337` | `2.94%` | `18.95%` | `31.11%` |
| **`shared_layer`** | `3.0758` | `3.2165` | `+7.6878` | `3.10%` | `19.44%` | `30.75%` |
| **`consensus_lam075_w32_avg5`** | `3.0426` | `3.1053` | `+7.6136` | `3.27%` | `19.28%` | `30.07%` |

### Table 5b. Teacher-Forced `Rollout-16` Panel (*Pooled Descriptive, Cluster-Unadjusted, `17×12 = 204` Trajectories, No CIs*; `S(s) = P(τ > s)`)

| Rollout-16 Arm | `KL_s0` (12p) | `KL_roll16` | `KL_early (0:7)` | `KL_late (8:15)` | `ΔDrift` | `TF top-1` | **`RMST(16)`** | `P(τ ≥ 16)` (`surv/N`) | `S(0,4,8,12,15)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pyramid_kv_shared`** | `3.4075` | `1.2598` | `1.6824` | `0.8372` | `-0.8453` | `68.29%` | **`1.0539`** | `0.0049` (`1/204`) | `0.3725, 0.0735, 0.0343, 0.0098, 0.0049` |
| **`inv_pyramid_kv_shared`** | `3.1557` | `1.2204` | `1.6128` | `0.8280` | `-0.7848` | `67.71%` | **`0.9167`** | `0.0049` (`1/204`) | `0.3725, 0.0539, 0.0245, 0.0098, 0.0049` |
| **`pyramid_kv_shared_propR`** | `3.2913` | `1.2158` | `1.6200` | `0.8116` | `-0.8084` | `68.60%` | **`0.9559`** | `0.0098` (`2/204`) | `0.3627, 0.0588, 0.0294, 0.0098, 0.0098` |
| **`inv_pyramid_kv_shared_propR`** | `3.1090` | `1.1989` | `1.5906` | `0.8072` | `-0.7835` | `68.08%` | **`1.0833`** | `0.0098` (`2/204`) | `0.3922, 0.0686, 0.0343, 0.0147, 0.0098` |
| **`shared_layer`** | `3.1223` | `1.1780` | `1.5711` | `0.7849` | `-0.7861` | `68.63%` | **`1.0686`** | `0.0147` (`3/204`) | `0.3725, 0.0588, 0.0392, 0.0196, 0.0147` |

---

## 6. Sensitivity Strata (`E7`), Limitations & 1-Click Verification

### Table 6. Pre-Registered `E7` Sensitivity Strata (*Strictly Non-Confirmatory Reference*)

| Sensitivity Stratum (`E7`) | `G` (`≥14`?) | `H1` (`p_Holm3`) | `H2` (`p_Holm3`) | `H3` (`p_Holm3`) |
| :--- | :---: | :---: | :---: | :---: |
| `all_OK_bank4k_collapsed` | `19` (`yes`) | `+0.0808` (`0.012093`) | `-0.1292` (`8.47e-04`) | `+0.0057` (`0.742828`) |
| `G1_llr_strict_bank4k_collapsed` | `10` (`NO (inelig.)`) | `+0.1707` (`—`) | `-0.2463` (`—`) | `+0.0299` (`—`) |
| `legacy_p28_raw_argmax_bank4k_collapsed` | `1` (`NO (inelig.)`) | `-0.0300` (`—`) | `-0.3639` (`—`) | `-0.0065` (`—`) |
| `no_p28_p29_tok12_overlap_G1_bank4k` | `11` (`NO (inelig.)`) | `+0.1081` (`—`) | `-0.1714` (`—`) | `+0.0263` (`—`) |
| `no_p28_p29_shared_bank_vocab_G1_bank4k` | `10` (`NO (inelig.)`) | `+0.0881` (`—`) | `-0.1538` (`—`) | `+0.0259` (`—`) |
| `truly_unseen_org_base_G1_bank4k` | `6` (`NO (inelig.)`) | `+0.1203` (`—`) | `-0.1634` (`—`) | `+0.0358` (`—`) |
| `new_org_vs_p28_p29_G1_bank4k` | `8` (`NO (inelig.)`) | `+0.1356` (`—`) | `-0.1964` (`—`) | `+0.0351` (`—`) |
| `G1_llr4k_canonical_org_collapsed` | `16` (`yes`) | `+0.1335` (`0.001709`) | `-0.2012` (`1.83e-04`) | `+0.0241` (`0.089142`) |
| `G1_llr4k_base_lineage_collapsed` | `17` (`yes`) | `+0.1249` (`0.002258`) | `-0.1904` (`1.83e-04`) | `+0.0226` (`0.109268`) |

### Limitations & Reproducibility
1. **Lineage, Tokenizer & Within-Bank Shingle Disclosures:** Zero exact `model_id` overlap with `#28/#29` or `#29` pilot; `11/22` belong to unseen organizations vs `#28/#29` (`7` truly unseen base-model orgs on roster — `OpenBMB, KT_Corp, EuroLLM, Rakuten, BigCode, 01AI, Infly` — of which **`G = 6` pass `G1_llr4k`** because **`opencoder_1p5b` [`Infly`] fails at `17/24`**), while `7/22` share exact `tokenizer_sha256[:12]` with `#28/#29` (`tokOL`) and `11/22` belong to previously represented orgs (`NEW_ORG_DERIV_*` entries share base architectures). Within-bank `13`-gram duplicates = `0` and mean pairwise Jaccard = `0.0081`, but **max pairwise Jaccard reaches `0.7878` (mean-of-max `0.3762`)** from shared template/genre-doc pairs, reducing effective prompt diversity. Note `paired-ratio TOST`, `pure-bank E6 (8×5)`, `paired (s=1..7) − (s=8..15)`, and `no_p28_p29_shared_bank_vocab` are **post-R1 robustness additions** outside prespec `b8ef66e6...`.
2. **Observational Architecture & Teacher-Forced Scope:** `GQA − MHA` contrasts remain observational (`label exchangeability` assumed, moderate power). Rollout-16 is teacher-forced on full-cache greedy tokens (`max_total_len ≤ 4012 ≤ 4096`, `0` RoPE extrapolation), not free-running multi-hundred-token generation.
3. **1-Click Pure-NumPy Verifier (`0` GPU, `0` Internet):** Run `python verify_paper30_numbers.py` (`SHA-256: 1e770dd2e7edf291010d1c87e9c81970a7be7a9ce80e295219c314127ebe8550`) in the Zenodo deposit directory to check digests, timestamps, closure, exact `2^G` sign-flip + `Holm(3)` (gated & `all_OK`), `IUT` conjunction verdicts, exact `E6a/b` permutations, and `TOST`. Zero edits to `omri/` (`OMRI v1.3.2`, `10.5281/zenodo.25680366`).

---

*Released as Standalone Preprint `#30` on CERN Zenodo (`CC-BY-4.0` paper/data; frozen `OMRI v1.3.2` `Apache-2.0` software).*
